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
#include <string>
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
    void zero() {
        if (count) CHECK(cudaMemset(p, 0, count * sizeof(T)));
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
                                        tf_dfly_head_stage1_m3, tf_dfly_head_stage1_m4,
                                        tf_dfly_head_stage1_m5};

static int default_rescore_ctas(int k) { return k < 16 ? k : 16; }

struct Head {
    int n, bits, k, base, rescore_ctas;
    bool w8, has_token_ids;
    float skip_margin = 0.f;
    Buffer<uint4> low;
    Buffer<uint2> high;
    Buffer<__half> scale;
    Buffer<uint8_t> fine;
    Buffer<float> rescale;
    Buffer<int32_t> token_ids;
    Buffer<Partial> partial{5 * blocks};
    Buffer<float> scratch_scores{5 * max_rescore_k};
    Buffer<uint32_t> arrive_count{5};
    Buffer<Top1> out{5};
    Buffer<Top1> out_topk{4};

    Head(int n, int bits, int k, int base, bool w8, bool has_token_ids = false, int ctas = 0)
        : n(n), bits(bits), k(k), base(base), rescore_ctas(ctas > 0 ? ctas : default_rescore_ctas(k)),
          w8(w8), has_token_ids(has_token_ids), low(size_t(n) * hidden / 64),
          high(bits == 3 ? size_t(n) * hidden / 64 : 0), scale(size_t(n) * hidden / (bits == 3 ? 32 : 64)),
          fine(size_t(n) * hidden * (w8 ? 1 : 2)), rescale(w8 ? size_t(n) * hidden / 128 : 0),
          token_ids(has_token_ids ? n : 0) {
        arrive_count.zero();
    }

    void launch_legacy(const __nv_bfloat16 *x, int m, cudaStream_t s) {
        scan_kernel[m - 1]<<<blocks, 256, 0, s>>>(x, low.p, high.p, scale.p, partial.p, n, bits);
        tf_dfly_head_rescore_top1_kernel<<<m, 256, 0, s>>>(x, fine.p, rescale.p, partial.p, out.p, base, k);
        CHECK(cudaGetLastError());
    }

    void launch(const __nv_bfloat16 *x, int m, cudaStream_t s, int topk_stream = -1, int top_k = 0,
                bool null_rescore_weights = false) {
        scan_kernel[m - 1]<<<blocks, 256, 0, s>>>(x, low.p, high.p, scale.p, partial.p, n, bits);
        dim3 grid(rescore_ctas, m, 1);
        const void *w_ptr = null_rescore_weights ? nullptr : static_cast<const void *>(fine.p);
        const float *sc_ptr = null_rescore_weights ? nullptr : rescale.p;
        tf_dfly_head_rescore_top1_v2_kernel<<<grid, 256, 0, s>>>(
            x, w_ptr, sc_ptr, partial.p, has_token_ids ? token_ids.p : nullptr, scratch_scores.p,
            arrive_count.p, out.p, top_k > 0 ? out_topk.p : nullptr, base, k, skip_margin, topk_stream,
            top_k);
        CHECK(cudaGetLastError());
    }

    void launch_topk_only(const __nv_bfloat16 *x_row, int top_k, cudaStream_t s) {
        scan_kernel[0]<<<blocks, 256, 0, s>>>(x_row, low.p, high.p, scale.p, partial.p, n, bits);
        dim3 grid(rescore_ctas, 1, 1);
        tf_dfly_head_rescore_top1_v2_kernel<<<grid, 256, 0, s>>>(
            x_row, fine.p, rescale.p, partial.p, has_token_ids ? token_ids.p : nullptr, scratch_scores.p,
            arrive_count.p, nullptr, out_topk.p, base, k, skip_margin, 0, top_k);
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

struct SynthRef {
    Top1 top1[5];
    Top1 stage1_only[5];
    std::vector<Top1> topk[5];
    float margin[5];
};

SynthRef compute_synth_ref(int n, int bits, bool w8, int k, int base, const std::vector<int32_t> &tok_ids,
                           const std::vector<uint8_t> &low, const std::vector<uint8_t> &high,
                           const std::vector<__half> &scale, const std::vector<__nv_bfloat16> &x,
                           const std::vector<__nv_bfloat16> &bf, const std::vector<int8_t> &q,
                           const std::vector<float> &rescale) {
    SynthRef ref;
    auto map_id = [&](int row) -> int { return tok_ids.empty() ? (base + row) : tok_ids[row]; };
    for (int m = 0; m < 5; ++m) {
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
        ref.margin[m] = pool.size() >= 2 ? float(logits[pool[0]] - logits[pool[1]]) : 1e30f;
        {
            double peak1 = *std::max_element(logits.begin(), logits.end()), sum1 = 0;
            for (double v : logits)
                sum1 += std::exp(v - peak1);
            ref.stage1_only[m] = {float(logits[pool[0]]), map_id(pool[0]), float(peak1 + std::log(sum1)), 0};
        }
        pool.resize(std::min(pool.size(), size_t(k)));
        for (int row : pool) {
            logits[row] = 0;
            for (int col = 0; col < hidden; ++col) {
                int idx = row * hidden + col;
                double w = w8 ? double(q[idx]) * rescale[idx / 128] : __bfloat162float(bf[idx]);
                logits[row] += w * __bfloat162float(x[m * hidden + col]);
            }
        }
        std::sort(pool.begin(), pool.end(), order);
        double peak = *std::max_element(logits.begin(), logits.end()), sum = 0;
        for (double v : logits)
            sum += std::exp(v - peak);
        float lse = float(peak + std::log(sum));
        ref.top1[m] = {float(logits[pool[0]]), map_id(pool[0]), lse, 0};
        ref.topk[m].clear();
        for (int j = 0; j < 4 && j < int(pool.size()); ++j)
            ref.topk[m].push_back({float(logits[pool[j]]), map_id(pool[j]), lse, 0});
    }
    return ref;
}

void synthetic(int bits, bool w8, int k, bool ties, bool use_v2_ids, int ctas, cudaStream_t s, Errors &err) {
    constexpr int n = 2071; // partial stripe, padding and multiple stripes per CTA
    Head h(n, bits, k, 314, w8, use_v2_ids, ctas);
    std::mt19937 rng(219 + (use_v2_ids ? 77 : 0) + ctas);
    std::vector<uint8_t> low(n * hidden / 4), high(n * hidden / 8);
    std::vector<__half> scale(h.scale.count);
    std::vector<__nv_bfloat16> x(5 * hidden), bf(n * hidden);
    std::vector<int8_t> q(n * hidden);
    std::vector<float> rescale(h.rescale.count);
    std::vector<int32_t> tok_ids;
    if (use_v2_ids) {
        tok_ids.resize(n);
        for (int i = 0; i < n; ++i)
            tok_ids[i] = 128999 - i * 37; // non-monotonic high global IDs
        h.token_ids.put(tok_ids.data());
    }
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
    SynthRef ref = compute_synth_ref(n, bits, w8, k, h.base, tok_ids, low, high, scale, x, bf, q, rescale);

    // 1. Check M=1..5 batch exactness & solo==batch bit-exactness.
    for (int m = 1; m <= 5; ++m)
        check_batch(h, dx.p, ref.top1, m, err, s);

    // 2. Check legacy kernel matches v1 output (within fp tolerance).
    if (!use_v2_ids && ctas == default_rescore_ctas(k)) {
        h.launch_legacy(dx.p, 5, s);
        CHECK(cudaStreamSynchronize(s));
        auto leg = h.out.get();
        for (int i = 0; i < 5; ++i)
            err.check(leg[i], ref.top1[i]);
    }

    // 3. Check evalTopK and evalTop1WithRow1TopK for top_k in {1, 2, 3, 4}.
    for (int tk = 1; tk <= 4; ++tk) {
        h.launch_topk_only(dx.p + hidden, tk, s);
        CHECK(cudaStreamSynchronize(s));
        auto got_tk = h.out_topk.get();
        for (int j = 0; j < tk; ++j)
            err.check(got_tk[j], ref.topk[1][j]);

        h.launch(dx.p, 5, s, 1, tk);
        CHECK(cudaStreamSynchronize(s));
        auto got_top1 = h.out.get();
        auto got_r1 = h.out_topk.get();
        for (int i = 0; i < 5; ++i)
            err.check(got_top1[i], ref.top1[i]);
        require(memcmp(&got_r1[0], &got_top1[1], 16) == 0, "row1 topk[0] differs from top1[1]");
        for (int j = 0; j < tk; ++j)
            err.check(got_r1[j], ref.topk[1][j]);
    }

    // 4. Check Stage-1 Margin Early-Accept (k == 64 has row 0 with huge stage-1 margin on stream 0!).
    if (k == 64 && !ties) {
        float thresh = std::max(ref.margin[1], ref.margin[2]) + 10.f;
        require(ref.margin[0] > thresh, "expected huge margin on stream 0 relative to streams 1..2");
        // Stream 0 triggers early-accept: pass NULL rescore weights to PROVE zero stage-2 DRAM reads!
        h.skip_margin = thresh;
        h.launch(dx.p, 1, s, -1, 0, /*null_rescore_weights=*/true);
        CHECK(cudaStreamSynchronize(s));
        auto ea = h.out.get();
        err.check(ea[0], ref.stage1_only[0]);

        // Mixed batch (M=3): stream 0 early-accepts, streams 1..2 fall back to exact stage-2 rescore!
        h.launch(dx.p, 3, s);
        CHECK(cudaStreamSynchronize(s));
        auto mixed = h.out.get();
        err.check(mixed[0], ref.stage1_only[0]);
        err.check(mixed[1], ref.top1[1]);
        err.check(mixed[2], ref.top1[2]);

        // Threshold above margin[0]: forces exact stage-2 rescore on stream 0.
        h.skip_margin = ref.margin[0] + 100.f;
        h.launch(dx.p, 1, s);
        CHECK(cudaStreamSynchronize(s));
        auto fallback = h.out.get();
        err.check(fallback[0], ref.top1[0]);
        h.skip_margin = 0.f;
    }
}

template <class F> float median_us(F launch, cudaStream_t s) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < 64; ++i)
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
    for (int m = 1; m <= 5; ++m) {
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
        // Replay 8 times to prove arrive_count self-resets cleanly across repeated graph launches!
        for (int rep = 0; rep < 8; ++rep) {
            CHECK(cudaMemsetAsync(h.out.p, 0xff, m * sizeof(Top1), s));
            CHECK(cudaGraphLaunch(exec, s));
            CHECK(cudaStreamSynchronize(s));
            auto replay = h.out.get();
            require(memcmp(eager.data(), replay.data(), m * sizeof(Top1)) == 0, "graph replay differs");
        }
        int active = 0, stage2 = 0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, scan_kernel[m - 1], 256, 0));
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&stage2, tf_dfly_head_rescore_top1_v2_kernel, 256,
                                                            0));
        if (blocks == 96) require(active >= 2, "scan residency below two CTAs per SM");
        if (benchmark && (m == 1 || m == 4 || m == 5)) {
            float us = median_us([&] { CHECK(cudaGraphLaunch(exec, s)); }, s);
            double traffic = 16 * h.low.count + 8 * h.high.count + 2 * h.scale.count +
                             double(m * h.k * hidden) * (h.w8 ? 1. + 4. / 128 : 2.);
            printf("CTAs=%d/%d bits=%d K=%d %s vocab=%d M=%d %.2f us %.2f GB/s %.2fx read floor "
                   "blocks/SM=%d,%d\n",
                   blocks, h.rescore_ctas, h.bits, h.k, h.w8 ? "w8" : "bf16", h.n, m, us,
                   traffic / (1000 * us), us / floor, active, stage2);
        }
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(graph));
    }
}

void run_microbench(cudaStream_t s) {
    printf("=== Standalone Microbench (2b + w8, local GPU) ===\n");
    Buffer<__nv_bfloat16> dx(5 * hidden);
    std::mt19937 rng(42);
    std::vector<__nv_bfloat16> x(5 * hidden);
    for (auto &v : x)
        v = __float2bfloat16_rn((int(rng() % 65) - 32) / 32.f);
    dx.put(x.data());

    // Warm up GPU clocks before timing.
    {
        Head warm(16384, 2, 64, 0, true, true, 16);
        CHECK(cudaMemset(warm.low.p, 0x55, warm.low.count * sizeof(uint4)));
        CHECK(cudaMemset(warm.scale.p, 0x3c, warm.scale.count * sizeof(__half)));
        for (int i = 0; i < 128; ++i)
            scan_kernel[0]<<<blocks, 256, 0, s>>>(dx.p, warm.low.p, warm.high.p, warm.scale.p, warm.partial.p,
                                                  16384, 2);
        CHECK(cudaStreamSynchronize(s));
    }

    for (int vocab_rank : {16384, 24576, 32768, 64640}) {
        Head h(vocab_rank, 2, 64, 0, true, true, 32);
        CHECK(cudaMemset(h.low.p, 0x55, h.low.count * sizeof(uint4)));
        CHECK(cudaMemset(h.scale.p, 0x3c, h.scale.count * sizeof(__half)));
        CHECK(cudaMemset(h.fine.p, 0x11, h.fine.count));
        CHECK(cudaMemset(h.rescale.p, 0x3b, h.rescale.count * sizeof(float)));
        std::vector<int32_t> tids(vocab_rank);
        for (int i = 0; i < vocab_rank; ++i)
            tids[i] = i * 2;
        h.token_ids.put(tids.data());

        for (int m : {1, 3, 4, 5}) {
            float s1_us = median_us(
                [&] {
                    scan_kernel[m - 1]<<<blocks, 256, 0, s>>>(dx.p, h.low.p, h.high.p, h.scale.p, h.partial.p,
                                                              vocab_rank, 2);
                },
                s);
            double s1_mb = (16.0 * h.low.count + 2.0 * h.scale.count) / 1e6;
            printf("vocab_rank=%5d M=%d | stage1: %6.1f us (%5.1f GB/s)", vocab_rank, m, s1_us,
                   (s1_mb * 1000.0) / s1_us);

            for (int k : {16, 32, 64}) {
                h.k = k;
                float s2_1 = median_us(
                    [&] {
                        tf_dfly_head_rescore_top1_kernel<<<m, 256, 0, s>>>(dx.p, h.fine.p, h.rescale.p,
                                                                           h.partial.p, h.out.p, 0, k);
                    },
                    s);
                int g16 = std::min(k, 16);
                float s2_16 = median_us(
                    [&] {
                        tf_dfly_head_rescore_top1_v2_kernel<<<dim3(g16, m, 1), 256, 0, s>>>(
                            dx.p, h.fine.p, h.rescale.p, h.partial.p, h.token_ids.p, h.scratch_scores.p,
                            h.arrive_count.p, h.out.p, nullptr, 0, k, 0.f, -1, 0);
                    },
                    s);
                int g32 = std::min(k, 32);
                float s2_32 = median_us(
                    [&] {
                        tf_dfly_head_rescore_top1_v2_kernel<<<dim3(g32, m, 1), 256, 0, s>>>(
                            dx.p, h.fine.p, h.rescale.p, h.partial.p, h.token_ids.p, h.scratch_scores.p,
                            h.arrive_count.p, h.out.p, nullptr, 0, k, 0.f, -1, 0);
                    },
                    s);
                printf(" | K=%2d s2(1/16/32)=%5.1f/%4.1f/%4.1f us", k, s2_1, s2_16, s2_32);
            }
            printf("\n");
        }
    }
}

int main(int argc, char **argv) {
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Errors errors;
    if (argc == 1) {
        for (int bits : {2, 3})
            for (bool w8 : {false, true})
                for (int k : {16, 32, 64}) {
                    synthetic(bits, w8, k, k == 16, /*use_v2_ids=*/false, default_rescore_ctas(k), s, errors);
                    synthetic(bits, w8, k, false, /*use_v2_ids=*/true, std::min(k, 16), s, errors);
                }
        // Graph multi-replay check on shortlist size (16384) with v2 token_ids!
        Head gh(16384, 2, 32, 0, true, true, 32);
        CHECK(cudaMemset(gh.low.p, 0x5a, gh.low.count * sizeof(uint4)));
        CHECK(cudaMemset(gh.scale.p, 0x38, gh.scale.count * sizeof(__half)));
        CHECK(cudaMemset(gh.fine.p, 0x07, gh.fine.count));
        CHECK(cudaMemset(gh.rescale.p, 0x3b, gh.rescale.count * sizeof(float)));
        std::vector<int32_t> tids(16384);
        for (int i = 0; i < 16384; ++i)
            tids[i] = i * 2 + 1;
        gh.token_ids.put(tids.data());
        Buffer<__nv_bfloat16> gx(5 * hidden);
        CHECK(cudaMemset(gx.p, 0x3f, 5 * hidden * sizeof(__nv_bfloat16)));
        check_graph(gh, gx.p, s, false);
    } else if (argc == 2 && std::string(argv[1]) == "--bench") {
        run_microbench(s);
        CHECK(cudaStreamDestroy(s));
        return 0;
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
        for (int i = 0; i < m; i += 5)
            check_batch(h, dx.p + i * hidden, refs.data() + i, 5, errors, s);
        check_graph(h, dx.p, s, argc == 9);
    }
    errors.report();
    CHECK(cudaStreamDestroy(s));
}
