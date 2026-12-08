// Build with nvcc -O3 -std=c++17 -arch=sm_75 parity.cu ../dsv41_torch.cu -lcuda -o parity.
// parity IMAGE_DIR REFERENCE_DIR (reference.py emits the r24 Triton cubins).
#include <cuda.h>
#include "mhc_tail.cuh"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

extern "C" __global__ void tf_ds_hc_mean4_kernel(const bf16 *, bf16 *, long long, int, int);

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
static void check(CUresult e) {
    if (e != CUDA_SUCCESS) {
        const char *s;
        cuGetErrorString(e, &s);
        fprintf(stderr, "%s\n", s);
        std::exit(1);
    }
}
struct Kernel {
    CUfunction f;
    int nt, shared;

    template <class... Ts> void run(cudaStream_t s, dim3 grid, Ts... values) const {
        // Triton adds global/profile scratch parameters (both unused). CUDA reads only
        // the declared parameters of an entry, so the same launcher serves both images.
        void *scratch = nullptr;
        void *params[] = {&values..., &scratch, &scratch};
        check(cuLaunchKernel(f, grid.x, grid.y, grid.z, nt, 1, 1, shared, s, params, nullptr));
    }
};
struct Images {
    std::map<std::string, Kernel> kernels;
    std::vector<CUmodule> modules;

    void load(std::string key, std::string file, std::string symbol, int threads, int shared, bool opt_in = false) {
        CUmodule m;
        check(cuModuleLoad(&m, file.c_str()));
        modules.push_back(m);
        auto &k = kernels[key];
        check(cuModuleGetFunction(&k.f, m, symbol.c_str()));
        if (opt_in)
            check(cuFuncSetAttribute(k.f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared));
        k.nt = threads;
        k.shared = shared;
    }
    ~Images() {
        for (auto m : modules)
            check(cuModuleUnload(m));
    }
};

__device__ float sample(unsigned i, unsigned seed) {
    unsigned v = i + 0x9e3779b9u * seed;
    v ^= v >> 16;
    v *= 0x21f0aaadu;
    v ^= v >> 15;
    v *= 0x735a2d97u;
    v ^= v >> 15;
    return static_cast<float>(static_cast<int>(v >> 8) - (1 << 23)) * 0x1p-23f;
}
template <class T> __global__ void init(T *dst, int n, unsigned seed, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = T(scale * sample(i, seed));
}
__global__ void cancel_pair(bf16 *x, float *pre) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < 4 * D)
        x[i] = __float2bfloat16_rn(i % D == D - 1 ? -0.f : 1.5078125f);
    if (i < 4)
        pre[i] = i == 0 ? 1.234567f : i == 1 ? -1.234567f : 0.f;
}

struct Buffers {
    std::vector<void *> ptrs;
    template <class T> T *make(int n, unsigned seed = 0, float scale = 1) {
        T *p;
        check(cudaMalloc(&p, n * sizeof(T)));
        ptrs.push_back(p);
        if (seed)
            init<<<(n + 255) / 256, 256>>>(p, n, seed, scale);
        else
            check(cudaMemset(p, 0, n * sizeof(T)));
        return p;
    }
    ~Buffers() {
        for (void *p : ptrs)
            check(cudaFree(p));
    }
};

struct Errors {
    unsigned count, max_abs, nonfinite;
};
template <class T> __global__ void compare(const T *x, const T *ref, int n, Errors *e, bool partial) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (partial && i % 32 >= 25))
        return;
    if (!isfinite(float(x[i])) || !isfinite(float(ref[i]))) atomicAdd(&e->nonfinite, 1);
    using Bits = typename std::conditional<sizeof(T) == 2, unsigned short, unsigned>::type;
    if (reinterpret_cast<const Bits *>(x)[i] != reinterpret_cast<const Bits *>(ref)[i]) {
        atomicAdd(&e->count, 1);
        atomicMax(&e->max_abs, __float_as_uint(fabsf(float(x[i]) - float(ref[i]))));
    }
}
template <class T>
unsigned mismatches(const char *name, const T *x, const T *ref, int n, Errors *dev, bool partial = false) {
    check(cudaMemset(dev, 0, sizeof(Errors)));
    compare<<<(n + 255) / 256, 256>>>(x, ref, n, dev, partial);
    Errors e;
    check(cudaMemcpy(&e, dev, sizeof(e), cudaMemcpyDeviceToHost));
    float max_abs;
    std::memcpy(&max_abs, &e.max_abs, 4);
    if (e.count)
        printf(" %s=%u(max_abs=%g)", name, e.count, max_abs);
    if (e.nonfinite) printf(" %s_nonfinite=%u", name, e.nonfinite);
    return e.count + e.nonfinite;
}

struct Streams {
    cudaStream_t main, side;
    cudaEvent_t fork, join;
    Streams() {
        check(cudaStreamCreateWithFlags(&main, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
    }
    void start_side() {
        check(cudaEventRecord(fork, main));
        check(cudaStreamWaitEvent(side, fork));
    }
    void end_side() {
        check(cudaEventRecord(join, side));
        check(cudaStreamWaitEvent(main, join));
    }
    ~Streams() {
        check(cudaEventDestroy(fork));
        check(cudaEventDestroy(join));
        check(cudaStreamDestroy(main));
        check(cudaStreamDestroy(side));
    }
};

enum class Site { native, triton, v2, v3, v3b, v4 };

static void boundary(Images &images, Streams &s, Args a, Site site, bool side_stream, bool force_pf) {
    const int r = a.rows, stride = r * D;
    const bool pf = force_pf || r > 16;
    auto &k = images.kernels;
    if (site != Site::triton) {
        if (site == Site::v4) {
            k.at("prefill_site_v4").run(s.main, (r + 7) / 8, a);
            return;
        }
        if (site == Site::v3b) {
            k.at("prefill_site_v3b").run(s.main, (r + 1) / 2, a);
            return;
        }
        if (site == Site::v3) {
            k.at("prefill_site_v3").run(s.main, (r + 3) / 4, a);
            return;
        }
        if (site == Site::v2) {
            k.at("prefill_tile_v2").run(s.main, {unsigned((r + 7) / 8), 10u}, a);
            k.at("prefill_finish_v2").run(s.main, r, a);
            return;
        }
        const unsigned bm = pf ? 8 : r >= 8 ? 2 : 1;
        k.at(pf ? "prefill_kernel" : "boundary_kernel").run(s.main, {pf ? 48u : 40 + 8 * bm, (r + bm - 1) / bm}, a);
        if (a.defer_coef) {
            s.start_side();
            k.at("coef_kernel").run(s.side, r, a);
            s.end_side();
        }
        return;
    }
    const bf16 *src = a.g ? a.xout : a.x;
    const bool post_first = a.g && (!pf || a.tap);
    if (post_first) {
        if (pf)
            k.at("_hc_post").run(s.main, {unsigned(r), 5}, a.g, stride, a.x, a.xout, a.post, a.comb);
        else
            k.at("_hc_post_only").run(s.main, {unsigned(r), 40}, a.x, a.xout, a.g, stride, a.post, a.comb);
    }
    auto finish = [&](std::string key, bool split) {
        auto &f = k.at(key);
        if (split)
            f.run(s.main, {unsigned(r), 1u}, src, a.part, a.base, a.scale, a.pre, a.nw, a.out, a.opre, a.post,
                  a.comb, a.eps, a.hc_eps, a.out, a.out, a.out, a.out, a.out, a.out, a.out, a.out);
        else
            f.run(s.main, r, src, a.part, a.base, a.scale, a.pre, a.nw, a.out, a.opre, a.post, a.comb, a.eps,
                  a.hc_eps);
    };
    if (pf) {
        if (a.tap)
            tf_ds_hc_mean4_kernel<<<std::min(4096, (r * D + 255) / 256), 256, 0, s.main>>>(src, a.tap, a.ts, r, D);
        if (a.g && !post_first)
            k.at("_hc_mix_pf")
                .run(s.main, 40 * ((r + 7) / 8), a.x, a.xout, a.g, stride, a.post, a.comb, a.fn, a.part, r);
        else
            k.at("_hc_partial").run(s.main, {unsigned(r), 40}, src, a.fn, a.part);
        finish("_hc_finish", false);
    } else {
        const int small[] = {1, 2, 3, 2, 3, 2, 4, 4};
        const int rb = r <= 8 ? small[r - 1] : r <= 12 ? 4 : 8;
        auto mix = [&](cudaStream_t stream) {
            k.at("mix" + std::to_string(rb))
                .run(stream, {unsigned((r + rb - 1) / rb), 40, 3}, src, src, src, 0, a.post, a.comb, a.fn, a.part,
                     r);
        };
        if (!post_first)
            mix(s.main);
        if (post_first)
            finish("_hc_finish_s", true);
        // round.mix supplies a Sink even when its stream aliases the main stream.
        const auto sink = side_stream ? s.side : s.main;
        check(cudaEventRecord(s.fork, s.main));
        check(cudaStreamWaitEvent(sink, s.fork));
        if (post_first)
            mix(sink);
        k.at("_hc_sinkhorn").run(sink, r, a.part, a.base, a.scale, a.opre, a.post, a.comb, a.eps, a.hc_eps);
        if (!post_first)
            finish("_hc_finish_s", true);
        if (a.tap)
            k.at("_tap").run(s.main, {unsigned(r), 5}, src, a.tap, a.ts);
        if (side_stream)
            s.end_side();
        return;
    }
}

struct Graph {
    cudaGraphExec_t exec;
    Graph(Images &images, Streams &s, Args a, Site site, bool force_pf, bool side_stream = false) {
        cudaGraph_t graph;
        check(cudaStreamBeginCapture(s.main, cudaStreamCaptureModeGlobal));
        boundary(images, s, a, site, side_stream, force_pf);
        check(cudaStreamEndCapture(s.main, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        check(cudaGraphDestroy(graph));
    }
    ~Graph() { check(cudaGraphExecDestroy(exec)); }
    float timed(cudaStream_t s, int reps) {
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        check(cudaEventRecord(start, s));
        for (int i = 0; i < reps; ++i)
            check(cudaGraphLaunch(exec, s));
        check(cudaEventRecord(end, s));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        return ms * 1000 / reps;
    }
};

static unsigned cell(Images &images, Streams &streams, int r, bool post, bool tapped, bool defer, bool bench, Site site, Site ref_site) {
    Buffers b;
    Args a{};
    a.rows = r;
    a.ts = r >= 256 ? D : 3 * D;
    a.iters = 20;
    a.defer_coef = defer;
    a.eps = 1e-20f;
    a.hc_eps = 1e-6f;
    auto *x = b.make<bf16>(r * 4 * D, 1);
    auto *pre = b.make<float>(r * 4, 2);
    if (!post)
        cancel_pair<<<80, 256>>>(x, pre);
    a.x = x;
    a.pre = pre;
    a.g = post ? b.make<float>(2 * r * D, 3) : nullptr;
    a.fn = b.make<float>(24 * 4 * D, 4, 0.01f);
    a.nw = b.make<bf16>(D, 5);
    a.scale = b.make<float>(3, 6);
    a.base = b.make<float>(24, 7);
    Args ref = a, prior_version = a;
    const bool compare_three = bench && site == Site::v3b && ref_site == Site::v2;
    const int tap_count = r * a.ts + 2 * D;
    const int counters = 3 * (r >= 256 ? (r + 7) / 8 : r);
    for (auto *p : {&a, &ref, &prior_version}) {
        if (p == &prior_version && !compare_three)
            continue;
        p->xout = b.make<bf16>(r * 4 * D);
        p->out = b.make<bf16>(r * D);
        p->opre = b.make<float>(r * 4);
        p->post = b.make<float>(r * 4, 8);
        p->comb = b.make<float>(r * 16, 9);
        p->part = b.make<float>(r * 40 * 32);
        p->tap = tapped ? b.make<bf16>(tap_count, 10) + D : nullptr;
        p->cnt = b.make<unsigned>(counters);
    }
    auto *errors = reinterpret_cast<Errors *>(b.make<unsigned>(sizeof(Errors) / sizeof(unsigned))); // zeroed scratch for bitwise comparisons
    check(cudaDeviceSynchronize());
    const bool full_site = site == Site::v3 || site == Site::v3b || site == Site::v4;
    const bool force_pf = full_site || site == Site::v2;
    // The full-row kernel keeps the partials within the CTA. A null pointer
    // also makes an accidental spill into the old global scratch detectable.
    if (full_site)
        a.part = nullptr;
    Graph candidate(images, streams, a, site, force_pf), baseline(images, streams, ref, ref_site, force_pf);
    printf("R=%d post=%d tap=%d defer=%d", r, post, tapped, defer);
    unsigned diff = 0;
    for (int replay = 1; replay <= 3; ++replay) {
        check(cudaGraphLaunch(candidate.exec, streams.main));
        check(cudaGraphLaunch(baseline.exec, streams.main));
        if (replay == 2)
            continue;
        check(cudaStreamSynchronize(streams.main));
#define CMP(field, n) diff += mismatches(#field, a.field, ref.field, n, errors)
        CMP(xout, r * 4 * D);
        CMP(out, r * D);
        CMP(opre, r * 4);
        CMP(post, r * 4);
        CMP(comb, r * 16);
        CMP(cnt, counters);
#undef CMP
        if (!full_site)
            diff += mismatches("part", a.part, ref.part, r * NB * 32, errors, true);
        if (tapped)
            diff += mismatches("tap+guards", a.tap - D, ref.tap - D, tap_count, errors);
    }
    printf(" bit_mismatches=%u", diff);
    if (compare_three && !diff) {
        prior_version.part = nullptr;
        Graph v3(images, streams, prior_version, Site::v3, true);
        std::array<Graph *, 3> paths = {&baseline, &v3, &candidate};
        std::array<std::vector<float>, 3> samples;
        // Give each path the same starting coefficients and three replay history.
        for (int i = 0; i < 3; ++i)
            check(cudaGraphLaunch(v3.exec, streams.main));
        for (auto *path : paths)
            path->timed(streams.main, 3);
        for (int round = 0; round < 15; ++round) {
            for (int slot = 0; slot < 3; ++slot) {
                const int i = (round + slot) % 3;
                samples[i].push_back(paths[i]->timed(streams.main, 3));
            }
        }
        for (auto &sample : samples)
            std::sort(sample.begin(), sample.end());
        printf(" v2_us=%.3f v3_us=%.3f v3b_us=%.3f", samples[0][7], samples[1][7], samples[2][7]);
    } else if (bench && !diff) {
        Graph side_baseline(images, streams, ref, ref_site, force_pf, true);
        if ((r == 1 || r == 128) && !tapped && !defer) {
            // Bring the workstation GPU out of idle before collecting the first timings.
            const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            do {
                candidate.timed(streams.main, 32);
                baseline.timed(streams.main, 32);
            } while (std::chrono::steady_clock::now() < until);
        }
        const int reps = r >= 256 ? 3 : 32;
        std::vector<float> us, ref_us, side_us;
        for (int i = 0; i < 11; ++i) {
            if (i % 2 == 0)
                us.push_back(candidate.timed(streams.main, reps));
            ref_us.push_back(baseline.timed(streams.main, reps));
            if (!force_pf && r <= 16)
                side_us.push_back(side_baseline.timed(streams.main, reps));
            if (i % 2)
                us.push_back(candidate.timed(streams.main, reps));
        }
        std::sort(us.begin(), us.end());
        std::sort(ref_us.begin(), ref_us.end());
        std::sort(side_us.begin(), side_us.end());
        printf(" fused_us=%.3f %s_us=%.3f speedup=%.3f", us[5], ref_site == Site::v2 ? "v2" : "triton",
               ref_us[5], ref_us[5] / us[5]);
        if (!side_us.empty())
            printf(" triton_side_us=%.3f side_speedup=%.3f", side_us[5], side_us[5] / us[5]);
    }
    puts("");
    fflush(stdout);
    return diff;
}

int main(int argc, char **argv) {
    bool check_only = argc == 4 && std::strcmp(argv[3], "--check-only") == 0;
    bool v2 = argc == 4 && std::strcmp(argv[3], "--v2") == 0;
    const bool v3 = argc >= 4 && std::strcmp(argv[3], "--v3") == 0;
    const bool v3b = argc >= 4 && std::strcmp(argv[3], "--v3b") == 0;
    const bool v4 = argc >= 4 && std::strcmp(argv[3], "--v4") == 0;
    const bool small = v4 && argc == 5 && std::strcmp(argv[4], "--quick") == 0;
    const bool paired = (v3 || v3b || v4) && argc == 5 && std::strcmp(argv[4], "--compare-v2") == 0;
    if (argc != 3 && !check_only && !v2 && !((v3 || v3b || v4) && (argc == 4 || paired || small))) {
        fprintf(stderr, "usage: parity IMAGE_DIR REFERENCE_DIR [--check-only|--v2|--v3|--v3b [--compare-v2]|--v4 [--compare-v2|--quick]]\n");
        return 2;
    }
    check(cudaFree(nullptr));
    Images im;
    const std::string bin = argv[1], ref = argv[2];
    std::string key, symbol;
    int nt, shared;
    std::ifstream manifest(ref + "/manifest");
    if (!manifest)
        return 2;
    while (manifest >> key >> symbol >> nt >> shared)
        im.load(key, ref + "/" + key + ".cubin", symbol, nt, shared);
    im.load("boundary_kernel", bin + "/dsv41_mhc.fatbin", "boundary_kernel", NT, 0);
    im.load("coef_kernel", bin + "/dsv41_mhc.fatbin", "coef_kernel", 32, 0);
    im.load("prefill_kernel", bin + "/dsv41_mhc_pf.fatbin", "prefill_kernel", NT, 0);
    if (v2 || v3 || v3b || v4) {
        for (auto name : {"prefill_tile_v2", "prefill_finish_v2"})
            im.load(name, bin + "/dsv41_mhc_pf_v2.fatbin", name, NT, 0);
    }
    if (v3 || (v3b && paired))
        im.load("prefill_site_v3", bin + "/dsv41_mhc_pf_v3.fatbin", "prefill_site_v3", 512, 4 * D * sizeof(bf16), true);
    if (v3b)
        im.load("prefill_site_v3b", bin + "/dsv41_mhc_pf_v3b.fatbin", "prefill_site_v3b", 256, 0);
    if (v4)
        im.load("prefill_site_v4", bin + "/dsv41_mhc_pf_v4.fatbin", "prefill_site_v4", 512, 65280, true);
    Streams streams;
    unsigned failed = 0, cells = 0;
    if (v4) {
        const std::vector<int> sizes = small ? std::vector<int>{9} : std::vector<int>{1, 8, 9, 257, 2048, 2049};
        for (int r : sizes)
            for (bool post : {false, true})
                for (bool tap : {false, true}) {
                    failed += cell(im, streams, r, post, tap, false, false, Site::v4, paired ? Site::v2 : Site::triton) != 0;
                    ++cells;
                }
    } else if (v3 || v3b) {
        for (int r : {1, 16, 128, 256, 257, 512, 1024, 1536, 2048})
            for (bool post : {false, true})
                for (bool tap : {false, true}) {
                    const bool time = paired && r != 257 && (post || r == 2048);
                    failed += cell(im, streams, r, post, tap, false, time, v3b ? Site::v3b : Site::v3, paired ? Site::v2 : Site::triton) != 0;
                    ++cells;
                }
    } else {
        for (int r : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 128, 256, 257, 512, 2048})
            for (bool post : {false, true})
                for (bool tap : {false, true})
                    for (bool defer : {false, true}) {
                        if ((r > 16 && defer) || (r == 128 && !v2) || (v2 && r <= 16))
                            continue;
                        failed += cell(im, streams, r, post, tap, defer,
                                       !check_only && post &&
                                           (r == 1 || r == 2 || r == 4 || r == 6 || r == 8 || r == 12 || r == 16 ||
                                            r == 128 || r == 256 || r == 512 || r == 2048),
                                       v2 ? Site::v2 : Site::native, Site::triton) != 0;
                        ++cells;
                    }
    }
    printf("%u/%u cells passed\n", cells - failed, cells);
    return failed != 0;
}
