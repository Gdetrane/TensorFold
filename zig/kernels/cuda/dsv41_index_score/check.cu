// Independent CPU oracle, real Triton writer/scorer round-trip, and the shipping TopK-512.
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {
using std::vector;
using u16 = uint16_t;
using u8 = uint8_t;
constexpr int H = 32, D = 128, K = 512;

void check(CUresult status, const char *call) {
    if (status == CUDA_SUCCESS)
        return;
    const char *reason = nullptr;
    cuGetErrorString(status, &reason);
    std::fprintf(stderr, "%s: %s\n", call, reason);
    std::exit(2);
}
#define CU(call) check((call), #call)
[[noreturn]] void fail(const char *what, int row, int col, int64_t got, int64_t want) {
    std::fprintf(stderr, "%s row=%d col=%d got=%016llx want=%016llx\n", what, row, col,
                 (unsigned long long)got, (unsigned long long)want);
    std::exit(1);
}
struct Buffer {
    CUdeviceptr ptr;
    explicit Buffer(size_t bytes) { CU(cuMemAlloc(&ptr, bytes)); }
    template <class T> explicit Buffer(const vector<T> &data) : Buffer(data.size() * sizeof(T)) {
        CU(cuMemcpyHtoD(ptr, data.data(), data.size() * sizeof(T)));
    }
    template <class T> void read(vector<T> &dst) const {
        CU(cuMemcpyDtoH(dst.data(), ptr, dst.size() * sizeof(T)));
    }
    ~Buffer() { CU(cuMemFree(ptr)); }
    Buffer(const Buffer &) = delete;
};
struct Kernel {
    CUmodule mod;
    CUfunction fn;
    Kernel(const char *path, const char *name) {
        CU(cuModuleLoad(&mod, path));
        CU(cuModuleGetFunction(&fn, mod, name));
    }
    ~Kernel() { CU(cuModuleUnload(mod)); }
    void launch(int x, int y, int threads, int shared, void **args) const {
        CU(cuLaunchKernel(fn, x, y, 1, threads, 1, 1, shared, nullptr, args, nullptr));
    }
};
uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
uint32_t bits(float x) {
    uint32_t v;
    std::memcpy(&v, &x, 4);
    return v;
}
u16 bf(float x) {
    uint32_t v = bits(x);
    return (v + 0x7fff + ((v >> 16) & 1)) >> 16;
}
float fp(u16 b) {
    uint32_t v = uint32_t(b) << 16;
    float x;
    std::memcpy(&x, &v, 4);
    return x;
}
constexpr float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
u8 quantize(float x) {
    float a = std::fabs(x);
    int best = 0;
    for (int i = 1; i < 8; i++) {
        float e = std::fabs(a - mag[i]), prev = std::fabs(a - mag[best]);
        if (e < prev || (e == prev && !(i & 1)))
            best = i;
    }
    return best | ((best && x < 0) ? 8 : 0);
}
int64_t key(float sc, int col) {
    uint32_t v = sc == 0 ? 0 : bits(sc);
    uint32_t ordered = v >> 31 ? v ^ 0x7fffffffu : v;
    return int64_t((uint64_t(ordered) << 32) | (UINT32_MAX - uint32_t(col)));
}

struct Fixture {
    // At scale, distinct row and key profiles repeat at permuted positions. Compute their
    // dense dot products once on CPU, then check every physical row, column and tile.
    int rows, n, qr, kr;
    vector<u16> q, w, input;
    vector<u8> codes, scales;
    vector<int64_t> vis, scatter;
    vector<int> qi, ki;
    vector<float> table;
    Fixture(int rows, int n, bool full, bool wide, bool exact_weights)
        : rows(rows), n(n), qr(std::min(rows, 73)), kr(std::min(n, 521)), q(size_t(rows) * H * D),
          w(rows * H), input(n * D), codes(n * D / 2), scales(n * 4), vis(rows), scatter(n), qi(rows), ki(n),
          table(qr * kr) {
        vector<float> decoded(kr * D), query(qr * H * D), weights(qr * H);
        vector<u8> nib(kr * D), sb(kr * 4);
        vector<u16> source(kr * D);
        constexpr float levels[] = {0, .25f, .5f, .75f, 1, 1.25f, 1.5f, 1.75f, 2, 2.5f, 3, 3.5f, 4, 5, 6};
        for (int k = 0; k < kr; k++)
            for (int g = 0; g < 4; g++) {
                float peak = 0;
                int exponent = int(mix(k * 4 + g) % (wide ? 25 : 6)) - (wide ? 13 : 4);
                for (int d = 0; d < 32; d++) {
                    uint32_t seed = mix(k * D + g * 32 + d);
                    float x = (seed & 1 ? -1.f : 1.f) * std::ldexp(levels[(seed >> 8) % 15], exponent);
                    if (k == 0 || (g == 1 && k % 19 == 0))
                        x = 0;
                    source[k * D + g * 32 + d] = bf(x);
                    peak = std::max(peak, std::fabs(x));
                }
                float scale = std::exp2(std::ceil(std::log2(std::max(peak, std::ldexp(6.f, -126)) / 6.f)));
                sb[k * 4 + g] = std::ilogb(scale) + 127;
                for (int d = 0; d < 32; d++) {
                    int i = k * D + g * 32 + d;
                    u8 c = quantize(fp(source[i]) / scale);
                    nib[i] = c;
                    decoded[i] = (c & 8 ? -scale : scale) * mag[c & 7];
                }
            }
        for (int c = 0; c < n; c++) {
            int k = c < kr ? c : int(mix(c) % kr);
            ki[c] = k;
            scatter[n - 1 - c] = c;
            std::copy_n(&source[k * D], D, &input[(n - 1 - c) * D]);
            std::copy_n(&sb[k * 4], 4, &scales[c * 4]);
            for (int j = 0; j < D / 2; j++)
                codes[c * 64 + j] = nib[k * D + j] | (nib[k * D + 64 + j] << 4);
        }
        for (int r = 0; r < qr; r++)
            for (int h = 0; h < H; h++) {
                uint32_t z = mix(r * H + h + 7411);
                float weight =
                    exact_weights ? 1.f : std::ldexp(float(128 + int(z % 128)), int(z >> 24) % 23 - 18);
                weights[r * H + h] = r == 0 ? 0 : (z & 128 ? -weight : weight);
                for (int d = 0; d < D; d++) {
                    int i = (r * H + h) * D + d;
                    uint32_t v = mix(i + 653);
                    int ex = int(mix(i / 32 + 771) % (wide ? 23 : 5)) - (wide ? 13 : 3);
                    query[i] = std::ldexp(mag[v % 8] * (v & 8 ? -1.f : 1.f), ex);
                }
            }
        for (int r = 0; r < rows; r++) {
            int i = r < qr ? r : int(mix(r) % qr);
            qi[r] = i;
            std::transform(&query[i * H * D], &query[i * H * D] + H * D, &q[r * H * D], bf);
            std::transform(&weights[i * H], &weights[i * H] + H, &w[r * H], bf);
            // Nonmonotone rows catch dead-block shortcuts that inspect only the last VIS.
            const int64_t boundary[] = {
                0, 1, 63, 64, 65, 511, 512, 513, n - 1, n, int64_t(n) + 9, int64_t(1) << 35};
            vis[r] = full              ? n
                     : r / 16 % 5 == 1 ? 0
                     : r % 3 == 0      ? boundary[(r / 3) % 12]
                                       : int64_t(mix(r) % n);
        }
        // Per 32-D scale ranges in ordinary fixtures keep every dot exactly representable
        // in FP32. Weights stress FP32 rounding in the contracted h/h+8 pair and tree.
        if (wide)
            return; // target differential compares machine MMA directly in this mode
        for (int r = 0; r < qr; r++)
            for (int k = 0; k < kr; k++) {
                float dots[32];
                for (int h = 0; h < H; h++) {
                    float dot = 0;
                    for (int d = 0; d < D; d++)
                        dot += query[(r * H + h) * D + d] * decoded[k * D + d];
                    dots[h] = std::max(dot, 0.f);
                }
                float halves[2];
                for (int i = 0; i < 2; i++) {
                    float x[8];
                    for (int j = 0; j < 8; j++) {
                        int h = 16 * i + j;
                        x[j] = std::fma(weights[r * H + h], dots[h], weights[r * H + h + 8] * dots[h + 8]);
                    }
                    for (int step = 4; step; step /= 2)
                        for (int j = 0; j < step; j++)
                            x[j] += x[j + step];
                    halves[i] = x[0];
                }
                table[r * kr + k] = halves[0] + halves[1];
            }
    }
    int64_t want(int r, int c) const { return key(c < vis[r] ? table[qi[r] * kr + ki[c]] : -INFINITY, c); }
};

float time_ms(const std::function<void()> &run, CUevent start, CUevent stop) {
    CU(cuEventRecord(start, nullptr));
    run();
    CU(cuEventRecord(stop, nullptr));
    CU(cuEventSynchronize(stop));
    float ms;
    CU(cuEventElapsedTime(&ms, start, stop));
    return ms;
}

void run(const Kernel &native, const Kernel &writer, const Kernel &top, const Kernel &aot, int rows, int n,
         bool bench, bool diff, bool wide, bool exact_weights, int reference_shared) {
    Fixture f(rows, n, bench, wide, exact_weights);
    Buffer q(f.q), w(f.w), v(f.vis), input(f.input), scatter(f.scatter), codes(f.codes.size()),
        scales(f.scales.size());
    int stride = D, nt = (n + 63) / 64;
    CUdeviceptr null = 0;
    void *pack[] = {&input.ptr, &stride, &codes.ptr, &scales.ptr, &scatter.ptr, &null, &null};
    writer.launch(n, 1, 128, 2048, pack);
    vector<u8> cb(f.codes.size()), sb(f.scales.size());
    codes.read(cb);
    scales.read(sb);
    if (cb != f.codes || sb != f.scales)
        fail("FP4 writer", 0, 0, 0, 1);

    Buffer out(size_t(rows) * n * 8), tm(size_t(rows) * nt * 8);
    CUdeviceptr maxptr = tm.ptr;
    void *args[] = {&q.ptr, &codes.ptr, &scales.ptr, &w.ptr, &v.ptr, &out.ptr, &maxptr, &rows, &n};
    auto launch = [&] { native.launch(nt, (rows + 15) / 16, 256, 0, args); };
    void *baseline[] = {&q.ptr, &codes.ptr, &scales.ptr, &w.ptr, &v.ptr, &out.ptr,
                        &n,     &rows,      &tm.ptr,     &nt,    &null,  &null};
    if (nt == 1) baseline[9] = &null;
    auto reference = [&] { aot.launch(rows, nt, 32, reference_shared, baseline); };

    if (bench) {
        CUevent a, b;
        CU(cuEventCreate(&a, 0));
        CU(cuEventCreate(&b, 0));
        vector<float> t, s;
        launch();
        reference();
        CU(cuCtxSynchronize());
        for (int rep = 0; rep < 7; rep++) {
            if (rep % 2)
                t.push_back(time_ms(launch, a, b));
            s.push_back(time_ms(reference, a, b));
            if (!(rep % 2))
                t.push_back(time_ms(launch, a, b));
        }
        std::sort(t.begin(), t.end());
        std::sort(s.begin(), s.end());
        std::printf("R=%d n=%d all visible AOT=%.3f ms [%.3f,%.3f] native=%.3f ms [%.3f,%.3f] ratio=%.2fx\n",
                    rows, n, s[3], s.front(), s.back(), t[3], t.front(), t.back(), s[3] / t[3]);
        CU(cuEventDestroy(a));
        CU(cuEventDestroy(b));
        return;
    }

    vector<int64_t> got(size_t(rows) * n), mx(rows * nt);
    if (diff) {
        vector<int64_t> ref(got.size()), refmax(mx.size());
        reference();
        out.read(ref);
        tm.read(refmax);
        CU(cuMemsetD8(out.ptr, 0xa5, got.size() * 8));
        CU(cuMemsetD8(tm.ptr, 0xa5, mx.size() * 8));
        launch();
        out.read(got);
        tm.read(mx);
        for (size_t i = 0; i < got.size(); i++)
            if (got[i] != ref[i])
                fail("AOT key", i / n, i % n, got[i], ref[i]);
        for (size_t i = 0; i < mx.size(); i++)
            if (mx[i] != refmax[i])
                fail("AOT maximum", i / nt, i % nt, mx[i], refmax[i]);
        std::printf("AOT differential R=%d n=%d keys=%zu maxima=%zu wide=%d\n", rows, n, got.size(),
                    mx.size(), int(wide));
        if (wide)
            return;
    }
    for (bool maxima : {false, true}) {
        maxptr = maxima ? tm.ptr : 0;
        CU(cuMemsetD8(out.ptr, 0xa5, got.size() * 8));
        CU(cuMemsetD8(tm.ptr, 0xa5, mx.size() * 8));
        launch();
        out.read(got);
        tm.read(mx);
        vector<int64_t> selected;
        if (n >= K && n <= 32768) {
            Buffer chosen(size_t(rows) * K * 8);
            int64_t ks = n;
            void *args_top[] = {&out.ptr, &ks, &n, &chosen.ptr};
            top.launch(rows, 1, 1024, 0, args_top);
            selected.resize(rows * K);
            chosen.read(selected);
        }
        vector<int64_t> expected(n);
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < n; c++) {
                int64_t expect = f.want(r, c);
                int64_t value = got[size_t(r) * n + c];
                if (value != expect)
                    fail("CPU key", r, c, value, expect);
                expected[c] = expect;
            }
            for (int t = 0; t < nt; t++) {
                int64_t expect = maxima ? *std::max_element(expected.begin() + 64 * t,
                                                            expected.begin() + std::min(n, 64 * t + 64))
                                        : int64_t(0xa5a5a5a5a5a5a5a5ull);
                if (expect != mx[r * nt + t])
                    fail("CPU maximum", r, t, mx[r * nt + t], expect);
            }
            if (!selected.empty()) {
                std::partial_sort(expected.begin(), expected.begin() + K, expected.end(),
                                  std::greater<int64_t>());
                auto it = selected.begin() + r * K;
                std::sort(it, it + K, std::greater<int64_t>());
                for (int j = 0; j < K; j++)
                    if (it[j] != expected[j])
                        fail("GPU top512", r, j, it[j], expected[j]);
            }
        }
        std::printf("R=%d n=%d tmax=%d keys=%zu maxima=%zu topk=%zu writer_bytes=%zu\n", rows, n, int(maxima),
                    got.size(), maxima ? mx.size() : 0, selected.size(), cb.size() + sb.size());
        std::fflush(stdout);
    }
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 7 && !(argc == 9 && std::string(argv[1]) == "wide")) {
        std::fprintf(stderr, "usage: check quick|parity|bench|wide|exact SCORE_FATBIN FP4_STORE_CUBIN "
                             "TOPK_FATBIN AOT_SCORE_CUBIN AOT_SHARED_BYTES [wide_ROWS wide_N]\n");
        return 2;
    }
    CU(cuInit(0));
    CUdevice d;
    CUcontext ctx;
    CU(cuDeviceGet(&d, 0));
    CU(cuDevicePrimaryCtxRetain(&ctx, d));
    CU(cuCtxSetCurrent(ctx));
    int shared = std::stoi(argv[6]);
    std::string mode(argv[1]);
    {
        Kernel native(argv[2], "dsv41_index_score"), writer(argv[3], "_fp4_store"),
            top(argv[4], "dsv41_prefill_topk512"), aot(argv[5], "_index_score_rows");
        auto test = [&](int r, int n, bool diff = false) {
            run(native, writer, top, aot, r, n, mode == "bench", diff, mode == "wide", mode == "exact",
                shared);
        };
        if (mode == "quick") {
            test(67, 1000);
            test(64, 1024, true);
        } else if (mode == "wide" || mode == "exact")
            test(argc == 9 ? std::stoi(argv[7]) : 64, argc == 9 ? std::stoi(argv[8]) : 1024, true);
        else if (mode == "bench") {
            test(64, 1024);
            test(320, 25600);
            test(640, 32768);
        } else if (mode == "parity") {
            test(67, 1001);
            test(64, 1024, true);
            for (int r : {64, 256, 320, 640, 2048})
                for (int n : {64, 1000, 25600, 32768})
                    test(r, n);
        } else
            return 2;
    }
    CU(cuDevicePrimaryCtxRelease(d));
}
