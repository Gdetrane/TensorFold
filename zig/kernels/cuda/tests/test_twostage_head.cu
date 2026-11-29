// nvcc -O3 --ftz=false -arch=sm_75 -D__CUDA_NO_BFLOAT16_CONVERSIONS__ test_twostage_head.cu
// Use -DDFLY_HEAD_BENCH_BLOCKS=48 for the alternate grid. Each grid needs its own
// FP64 gold records: the top two rows of each CTA determine the rescore pool and LSE.
#include "../dsv41_twostage_head.cu"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

using namespace twostage;
#define CHECK(c)                                                                                             \
    do {                                                                                                     \
        cudaError_t e = (c);                                                                                 \
        if (e != cudaSuccess) {                                                                              \
            fprintf(stderr, "%s: %s\n", #c, cudaGetErrorString(e));                                          \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
static void require(bool ok, const char *msg) {
    if (!ok) {
        fprintf(stderr, "%s\n", msg);
        exit(1);
    }
}
template <class T> struct Buffer {
    T *p = nullptr;
    size_t count;
    explicit Buffer(size_t n) : count(n) {
        if (n) CHECK(cudaMalloc(&p, n * sizeof(T)));
    }
    Buffer(const Buffer &) = delete;
    ~Buffer() {
        if (p) CHECK(cudaFree(p));
    }
    void put(const void *src) {
        if (count) CHECK(cudaMemcpy(p, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() {
        std::vector<T> a(count);
        CHECK(cudaMemcpy(a.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return a;
    }
    void read(std::istream &f) {
        std::vector<T> chunk(std::min(count, size_t(1 << 20)));
        for (size_t i = 0; i < count; i += chunk.size()) {
            size_t len = std::min(chunk.size(), count - i) * sizeof(T);
            require(bool(f.read(reinterpret_cast<char *>(chunk.data()), len)), "short tensor");
            CHECK(cudaMemcpy(p + i, chunk.data(), len, cudaMemcpyHostToDevice));
        }
    }
};

constexpr auto scan_kernel = std::array{tf_dfly_head_stage1_m1, tf_dfly_head_stage1_m2,
                                        tf_dfly_head_stage1_m3, tf_dfly_head_stage1_m4};

struct Head {
    int n, bits, k, base;
    bool w8;
    Buffer<uint4> low;
    Buffer<uint2> high;
    Buffer<__half> scale;
    Buffer<uint8_t> fine;
    Buffer<float> rescale;
    Buffer<Partial> partial{4 * blocks};
    Buffer<Top1> out{4};
    Head(int n, int bits, int k, int base, bool w8)
        : n(n), bits(bits), k(k), base(base), w8(w8), low(n * hidden / 64),
          high(bits == 3 ? n * hidden / 64 : 0), scale(n * hidden / (bits == 3 ? 32 : 64)),
          fine(size_t(n) * hidden * (w8 ? 1 : 2)), rescale(w8 ? n * hidden / 128 : 0) {}
    void launch(const __nv_bfloat16 *x, int m, cudaStream_t s) {
        scan_kernel[m - 1]<<<blocks, 256, 0, s>>>(x, low.p, high.p, scale.p, partial.p, n, bits);
        tf_dfly_head_rescore_top1_kernel<<<m, 256, 0, s>>>(x, fine.p, rescale.p, partial.p, out.p, base, k);
        CHECK(cudaGetLastError());
    }
};

struct Errors {
    double maximum = 0, lse = 0, dot = 0, xx = 0, yy = 0;
    int rows = 0;
    void check(Top1 got, Top1 ref) {
        if (got.global_id != ref.global_id || got.pad != 0 ||
            !(fabsf(got.maximum - ref.maximum) <= 0.0001f && fabsf(got.lse - ref.lse) <= 0.0001f)) {
            fprintf(stderr, "row %d GPU (%d, %.9g, %.9g) ref (%d, %.9g, %.9g)\n", rows, got.global_id,
                    got.maximum, got.lse, ref.global_id, ref.maximum, ref.lse);
            exit(1);
        }
        maximum = std::max(maximum, double(fabsf(got.maximum - ref.maximum)));
        lse = std::max(lse, double(fabsf(got.lse - ref.lse)));
        dot += double(got.maximum) * ref.maximum;
        xx += double(got.maximum) * got.maximum;
        yy += double(ref.maximum) * ref.maximum;
        ++rows;
    }
    void report() {
        printf("rows=%d max_abs=%.9g lse_max_abs=%.9g cosine(max)=%.15f batch_ULP=0\n", rows, maximum, lse,
               dot / std::sqrt(xx * yy));
    }
};

void check_batch(Head &h, const __nv_bfloat16 *x, const Top1 *gold, int m, Errors &err, cudaStream_t s) {
    h.launch(x, m, s);
    CHECK(cudaStreamSynchronize(s));
    auto got = h.out.get();
    for (int i = 0; i < m; ++i) {
        h.launch(x + i * hidden, 1, s);
        CHECK(cudaStreamSynchronize(s));
        auto one = h.out.get();
        require(memcmp(&one[0], &got[i], 16) == 0, "solo and batch differ");
        err.check(got[i], gold[i]);
    }
}

void synthetic(int bits, bool w8, int k, bool ties, cudaStream_t s, Errors &err) {
    constexpr int n = 2071; // partial stripe, padding and multiple stripes per CTA
    Head h(n, bits, k, 314, w8);
    std::mt19937 rng(219);
    std::vector<uint8_t> low(n * hidden / 4), high(n * hidden / 8);
    std::vector<__half> scale(h.scale.count);
    std::vector<__nv_bfloat16> x(4 * hidden), bf(n * hidden);
    std::vector<int8_t> q(n * hidden);
    std::vector<float> rescale(h.rescale.count);
    for (auto &v : low)
        v = rng();
    for (auto &v : high)
        v = rng();
    for (auto &v : scale)
        v = __float2half((1 + rng() % 4) / 256.f);
    for (auto &v : rescale)
        v = (1 + rng() % 8) / 512.f;
    for (auto &v : x)
        v = __float2bfloat16_rn(ties ? 0.f : (int(rng() % 65) - 32) / 16.f);
    for (auto &v : bf)
        v = __float2bfloat16_rn((int(rng() % 65) - 32) / 128.f);
    for (auto &v : q)
        v = int(rng() % 65) - 32;
    if (k == 64) {
        // The approximate distribution puts essentially all mass on row 0.
        // Rescoring it must recover the tail even after exp subtraction would round to zero.
        std::fill_n(x.begin(), hidden, __float2bfloat16_rn(1.f));
        std::fill_n(low.begin(), hidden / 4, 255);
        std::fill_n(high.begin(), hidden / 8, 255);
        std::fill_n(scale.begin(), hidden / (bits == 3 ? 32 : 64), __float2half(1.f));
    }
    h.low.put(low.data());
    h.high.put(high.data());
    h.scale.put(scale.data());
    h.fine.put(w8 ? static_cast<const void *>(q.data()) : bf.data());
    h.rescale.put(rescale.data());
    Buffer<__nv_bfloat16> dx(x.size());
    dx.put(x.data());
    Top1 refs[4];
    for (int m = 0; m < 4; ++m) {
        std::vector<double> logits(n);
        std::vector<int> local[blocks], pool;
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < hidden; ++col) {
                int idx = row * hidden + col;
                int c = (low[idx / 4] >> (2 * (idx % 4))) & 3;
                if (bits == 3) {
                    int packet = idx / 8;
                    uint32_t v = low[2 * packet] | (low[2 * packet + 1] << 8) | (high[packet] << 16);
                    c = (v >> (3 * (idx % 8))) & 7;
                }
                double w =
                    (2 * c - ((1 << bits) - 1)) * double(__half2float(scale[idx / (bits == 3 ? 32 : 64)]));
                logits[row] += w * __bfloat162float(x[m * hidden + col]);
            }
            local[row / 16 % blocks].push_back(row);
        }
        auto order = [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };
        for (auto &part : local) {
            std::sort(part.begin(), part.end(), order);
            pool.insert(pool.end(), part.begin(), part.begin() + std::min(part.size(), size_t(keep)));
        }
        std::sort(pool.begin(), pool.end(), order);
        pool.resize(k);
        for (int row : pool) {
            logits[row] = 0;
            for (int col = 0; col < hidden; ++col) {
                int idx = row * hidden + col;
                double w = w8 ? double(q[idx]) * rescale[idx / 128] : __bfloat162float(bf[idx]);
                logits[row] += w * __bfloat162float(x[m * hidden + col]);
            }
        }
        int win = *std::min_element(pool.begin(), pool.end(), order);
        double peak = *std::max_element(logits.begin(), logits.end()), sum = 0;
        for (double v : logits)
            sum += std::exp(v - peak);
        refs[m] = {float(logits[win]), h.base + win, float(peak + std::log(sum)), 0};
    }
    for (int m = 1; m <= 4; ++m)
        check_batch(h, dx.p, refs, m, err, s);
}

template <class F> float median_us(F launch, cudaStream_t s) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < 128; ++i)
        launch();
    std::vector<float> times(25);
    for (auto &us : times) {
        CHECK(cudaEventRecord(start, s));
        for (int rep = 0; rep < 4; ++rep)
            launch();
        CHECK(cudaEventRecord(stop, s));
        CHECK(cudaEventSynchronize(stop));
        CHECK(cudaEventElapsedTime(&us, start, stop));
        us *= 250.f;
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

__global__ void read_floor(const uint4 *data, uint32_t *sink, int n) {
    uint32_t sum = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint4 v = __ldcs(data + i);
        sum ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    sink[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

float read_floor_us(cudaStream_t s) {
    constexpr int bytes = 248217600;
    Buffer<uint4> src(bytes / 16);
    Buffer<uint32_t> sink(1024 * 256);
    CHECK(cudaMemset(src.p, 73, bytes));
    float floor = median_us([&] { read_floor<<<1024, 256, 0, s>>>(src.p, sink.p, bytes / 16); }, s);
    printf("EXL3 %d-byte read floor %.2f us %.2f GB/s\n", bytes, floor, bytes / (1000.f * floor));
    return floor;
}

void check_graph(Head &h, const __nv_bfloat16 *x, cudaStream_t s, bool benchmark) {
    float floor = benchmark ? read_floor_us(s) : 0.f;
    for (int m = 1; m <= 4; ++m) {
        h.launch(x, m, s);
        CHECK(cudaStreamSynchronize(s));
        auto eager = h.out.get();
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        h.launch(x, m, s);
        CHECK(cudaStreamEndCapture(s, &graph));
        size_t nodes;
        CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
        require(nodes == 2, "expected scan and rescore graph nodes");
        CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CHECK(cudaMemsetAsync(h.out.p, 0xff, m * sizeof(Top1), s));
        CHECK(cudaGraphLaunch(exec, s));
        CHECK(cudaStreamSynchronize(s));
        auto replay = h.out.get();
        require(memcmp(eager.data(), replay.data(), m * sizeof(Top1)) == 0, "graph replay differs");
        int active = 0, stage2 = 0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, scan_kernel[m - 1], 256, 0));
        CHECK(
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&stage2, tf_dfly_head_rescore_top1_kernel, 256, 0));
        require(active >= 2, "scan residency below two CTAs per SM");
        if (benchmark && (m == 1 || m == 4)) {
            float us = median_us([&] { CHECK(cudaGraphLaunch(exec, s)); }, s);
            double traffic = 16 * h.low.count + 8 * h.high.count + 2 * h.scale.count +
                             double(m * h.k * hidden) * (h.w8 ? 1. + 4. / 128 : 2.);
            printf("CTAs=%d bits=%d K=%d %s M=%d %.2f us %.2f GB/s %.2fx read floor blocks/SM=%d,%d\n",
                   blocks, h.bits, h.k, h.w8 ? "w8" : "bf16", m, us, traffic / (1000 * us), us / floor,
                   active, stage2);
        }
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(graph));
    }
}

int main(int argc, char **argv) {
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Errors errors;
    if (argc == 1) {
        for (int bits : {2, 3})
            for (bool w8 : {false, true})
                for (int k : {16, 32, 64})
                    synthetic(bits, w8, k, k == 16, s, errors);
    } else {
        require((argc == 9 || (argc == 10 && std::string(argv[9]) == "--check-only")) &&
                    std::string(argv[1]) == "--real",
                "--real head_rankN.safetensors rank bits K w8|bf16 hidden.bf16 rankN.gold [--check-only]");
        constexpr int n = 64640, m = 60;
        Head h(n, atoi(argv[4]), atoi(argv[5]), atoi(argv[3]) * n, std::string(argv[6]) == "w8");
        std::ifstream shard(argv[2], std::ios::binary), hidden_file(argv[7], std::ios::binary),
            gold_file(argv[8], std::ios::binary);
        uint64_t header;
        require(bool(shard.read(reinterpret_cast<char *>(&header), 8)), "shard header");
        shard.seekg(8 + header);
        h.low.read(shard);
        h.scale.read(shard);
        h.high.read(shard);
        h.fine.read(shard);
        h.rescale.read(shard);
        require(shard.peek() == EOF, "shard extent");
        Buffer<__nv_bfloat16> dx(m * hidden);
        dx.read(hidden_file);
        std::vector<Top1> refs(m);
        require(bool(gold_file.read(reinterpret_cast<char *>(refs.data()), refs.size() * sizeof(Top1))),
                "gold file");
        for (int i = 0; i < m; i += 4)
            check_batch(h, dx.p + i * hidden, refs.data() + i, 4, errors, s);
        check_graph(h, dx.p, s, argc == 9);
    }
    errors.report();
    CHECK(cudaStreamDestroy(s));
}
