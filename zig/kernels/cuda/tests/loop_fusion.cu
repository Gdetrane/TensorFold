// nvcc -std=c++20 -O3 --fmad=false --ftz=false -arch=sm_75 loop_fusion.cu -o loop_fusion
// Times are median microseconds per graph replay, reference/candidate.
// q-forced exercises small tiles below the production dispatch threshold.
#include "../dsv41_loop.cu"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); std::exit(1); } } while (0)

static std::mt19937 rng(1701);
static bool check_only = false;

template<class T> struct Buffer {
    T *dev;
    std::vector<T> host;
    explicit Buffer(size_t size, float amplitude = 0.f) : host(size) {
        if (amplitude) {
            std::uniform_real_distribution<float> dist(-amplitude, amplitude);
            for (auto &v : host) v = T(dist(rng));
        }
        CHECK(cudaMalloc(&dev, size * sizeof(T)));
        reset();
    }
    void reset() { CHECK(cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    void read() { CHECK(cudaMemcpy(host.data(), dev, host.size() * sizeof(T), cudaMemcpyDeviceToHost)); }
    ~Buffer() { CHECK(cudaFree(dev)); }
};

struct Graph {
    cudaGraphExec_t exec;
    size_t nodes = 0;
    template<class Launch> Graph(cudaStream_t s, Launch launch) {
        cudaGraph_t graph;
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        launch();
        CHECK(cudaGetLastError());
        CHECK(cudaStreamEndCapture(s, &graph));
        CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
        CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CHECK(cudaGraphDestroy(graph));
    }
    void run(cudaStream_t s) { CHECK(cudaGraphLaunch(exec, s)); }
    ~Graph() { CHECK(cudaGraphExecDestroy(exec)); }
};

static float elapsed(Graph &graph, cudaStream_t s, int iters) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start, s));
    for (int i = 0; i < iters; ++i) graph.run(s);
    CHECK(cudaEventRecord(stop, s));
    CHECK(cudaEventSynchronize(stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return ms * 1000 / iters;
}

template<class T> void compare(const char *site, int rows, cudaStream_t s, Graph &ref, Graph &fused,
                               Buffer<T> &a, Buffer<T> &b) {
    // A second replay also checks the FP32 in-place addition to a nonzero result.
    double err = 0, cosine = 1;
    for (int replay = 0; replay < 2; ++replay) {
        ref.run(s);
        fused.run(s);
        CHECK(cudaStreamSynchronize(s));
        a.read();
        b.read();
        double ab = 0, aa = 0, bb = 0;
        for (size_t j = 0; j < a.host.size(); ++j) {
            double x = float(a.host[j]), y = float(b.host[j]);
            if (!std::isfinite(x) || !std::isfinite(y) ||
                std::memcmp(&a.host[j], &b.host[j], sizeof(T)) != 0) {
                std::fprintf(stderr, "%s rows=%d at %zu: %.9g != %.9g\n", site, rows, j, x, y);
                std::exit(1);
            }
            err = std::max(err, std::abs(x-y));
            ab += x*y; aa += x*x; bb += y*y;
        }
        if (aa == 0 || bb == 0) std::exit(1);
        cosine = std::min(cosine, ab / (std::sqrt(aa)*std::sqrt(bb)));
    }
    if (check_only) {
        std::printf("%-10s M=%3d max_abs=%.9g cos=%.12f\n", site, rows, err, cosine);
        return;
    }
    float baseline[5], candidate[5];
    int iters = rows <= 16 ? 50 : 2;
    for (int i = 0; i < 5; ++i) {
        if (i % 2) {
            candidate[i] = elapsed(fused, s, iters);
            baseline[i] = elapsed(ref, s, iters);
        } else {
            baseline[i] = elapsed(ref, s, iters);
            candidate[i] = elapsed(fused, s, iters);
        }
    }
    std::sort(baseline, baseline+5);
    std::sort(candidate, candidate+5);
    std::printf("%-10s M=%3d max_abs=%.9g cos=%.12f graph_nodes=%zu/%zu us=%.3f/%.3f\n",
                site, rows, err, cosine, ref.nodes, fused.nodes, baseline[2], candidate[2]);
    std::fflush(stdout);
}

static void entry(int rows, cudaStream_t s, bool copy_exact = false) {
    int streams = rows * HC, parts = rows <= 16 || copy_exact ? 40 : 1;
    Buffer<bf16> anchor(streams*D, .75f), state(streams*D, 1.f);
    Buffer<float> stats(streams*3), mid(streams*parts*ER, .125f);
    Buffer<float> gs(HC*D, .5f), gm(HC*D, .5f), b(ER*D, .125f);
    for (float &v : stats.host) v = std::uniform_real_distribution<float>(.2f, 1.8f)(rng);
    stats.reset();
    Buffer<bf16> ref(streams*D), fused(streams*D);
    bool tile_hc = rows > 1 && rows <= 16 && !copy_exact;
    int threads = tile_hc ? 128 : 256;
    Graph before(s, [&] {
        tf_dsv41_loop_entry_bf16<<<dim3(D/threads, tile_hc ? rows : streams), threads, 0, s>>>(
            anchor.dev, state.dev, gs.dev, gm.dev, b.dev, stats.dev, mid.dev, ref.dev, parts);
    });
    Graph after(s, [&] {
        int tile = parts == 1 && streams % 16 == 0 ? 16 : 4;
        int cols = parts == 1 ? 256 : 512;
        tf_dsv41_entry_rows<<<dim3(D/cols, streams/tile), dim3(cols/tile, tile),0,s>>>(
            anchor.dev, state.dev, gs.dev, gm.dev, b.dev, stats.dev, mid.dev, fused.dev, parts);
    });
    compare(copy_exact ? "copy-entry" : "entry-B", rows, s, before, after, ref, fused);
}

// Rotate through all 16 adapted layers as well as replaying one set of
// weights. Sixteen A/B pairs exceed the RTX 2070 SUPER's L2 capacity.
static void down(int layers, cudaStream_t s) {
    constexpr int k = 1152, parts = (k+255)/256;
    Buffer<bf16> act(layers*k, .875f);
    Buffer<float> a(layers*k*16, .08f), b(layers*16*D, .08f), mid(parts*16);
    Buffer<float> ref(layers*D, .25f), fused(layers*D);
    fused.host = ref.host;
    fused.reset();
    Graph before(s, [&] {
        for (int l = 0; l < layers; ++l) {
            tf_dsv41_lora_project<<<parts,128,0,s>>>(
                act.dev+l*k, a.dev+l*k*16, mid.dev, 1, k, k, k, 0, parts);
            tf_dsv41_lora_add<<<D/256,256,0,s>>>(
                mid.dev, b.dev+l*16*D, ref.dev+l*D, D, D, D, 1, parts, .75f);
        }
    });
    Graph after(s, [&] {
        for (int l = 0; l < layers; ++l)
            tf_dsv41_shared_down<<<D/512,640,0,s>>>(
                act.dev+l*k, a.dev+l*k*16, b.dev+l*16*D, fused.dev+l*D, .75f);
    });
    compare(layers == 1 ? "down" : "down-16L", 1, s, before, after, ref, fused);
}

static void query(int rows, cudaStream_t s, bool copy_exact = false) {
    constexpr int n = 16384, hd = 512, rd = 64;
    int parts = rows <= 16 || copy_exact ? 5 : 1;
    Buffer<float> mid(rows*parts*16, .21f), b(16*n, .18f);
    Buffer<bf16> ref(rows*n, .5f), fused(rows*n);
    fused.host = ref.host;
    fused.reset();
    Buffer<float> cs(rows*rd/2), sn(rows*rd/2);
    for (size_t j = 0; j < cs.host.size(); ++j) {
        float angle = std::uniform_real_distribution<float>(-3.f, 3.f)(rng);
        cs.host[j] = std::cos(angle);
        sn.host[j] = std::sin(angle);
    }
    cs.reset();
    sn.reset();
    Buffer<int64_t> pos(rows);
    for (int i = 0; i < rows; ++i) pos.host[i] = rows-1-i;
    pos.reset();
    Graph before(s, [&] {
        if (parts == 5) {
            tf_dsv41_q_add_rope<<<dim3(n/128, rows),128,0,s>>>(
                mid.dev, b.dev, ref.dev, cs.dev, sn.dev, pos.dev, .75f);
        } else {
            tf_dsv41_lora_add<<<dim3(n/256, rows),256,0,s>>>(
                mid.dev, b.dev, ref.dev, n, n, n, 0, parts, .75f);
            tf_dsv41_loop_rope<<<dim3(n/hd, rows),rd/2,0,s>>>(ref.dev, cs.dev, sn.dev, pos.dev, hd, rd);
        }
    });
    Graph after(s, [&] {
        tf_dsv41_q_rows<<<dim3(n/128, (rows+3)/4),128,0,s>>>(
            mid.dev, b.dev, fused.dev, cs.dev, sn.dev, pos.dev, .75f, rows, parts);
    });
    compare(copy_exact ? "copy-q" : (rows < 3 ? "q-forced" : "q-B+RoPE"), rows, s, before, after, ref, fused);
}

int main(int argc, char **argv) {
    if (argc == 2 && std::strcmp(argv[1], "--check-only") == 0) check_only = true;
    else if (argc != 1) {
        std::fprintf(stderr, "usage: loop_fusion [--check-only]\n");
        return 2;
    }
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    down(1, s);
    down(16, s);
    for (int rows : {1, 2, 3, 4, 8, 16, 19, 512}) {
        entry(rows, s);
        query(rows, s);
    }
    entry(19, s, true);
    query(19, s, true);
    CHECK(cudaStreamDestroy(s));
}
