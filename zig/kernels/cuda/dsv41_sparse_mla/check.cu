// Driver-API test of the on-disk image. The CPU oracle uses a single FP32 softmax,
// with no MMA fragments, tile recurrence, rounded probabilities or device helper code.
#include <cuda.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
constexpr int H = 32, D = 512, W = 128, K = 512;
using u16 = uint16_t;
using u8 = uint8_t;
using std::vector;

void check(CUresult status, const char* call) {
    if (status == CUDA_SUCCESS)
        return;
    const char* reason = nullptr;
    cuGetErrorString(status, &reason);
    std::fprintf(stderr, "%s: %s\n", call, reason);
    std::exit(2);
}
#define CU(call) check((call), #call)

struct Kernel {
    CUfunction function;
    bool all_heads;

    void launch(int rows, void** args) const {
        CU(cuLaunchKernel(function, rows, all_heads ? 1 : 2, 1, all_heads ? 512 : 256,
                          1, 1, all_heads ? 65536 : 0, nullptr, args, nullptr));
    }
};

Kernel load(CUmodule module, const char* name, bool all_heads) {
    Kernel k{nullptr, all_heads};
    CU(cuModuleGetFunction(&k.function, module, name));
    if (all_heads)
        CU(cuFuncSetAttribute(k.function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536));
    return k;
}

struct Device {
    CUdeviceptr ptr;
    template <class T> explicit Device(const vector<T>& data) {
        CU(cuMemAlloc(&ptr, data.size() * sizeof(T)));
        CU(cuMemcpyHtoD(ptr, data.data(), data.size() * sizeof(T)));
    }
    ~Device() { CU(cuMemFree(ptr)); }
    Device(const Device&) = delete;
};

u16 bf(float f) {
    uint32_t v;
    std::memcpy(&v, &f, 4);
    return (v + 0x7fffu + ((v >> 16) & 1)) >> 16;
}
float fp(u16 b) {
    uint32_t v = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}
uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
float noise(uint32_t x) { return (int(mix(x) >> 16) - 32768) / 32768.f; }

constexpr float magnitude[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
float scale_value(int code) {
    int e = code >> 3, m = code & 7;
    return std::ldexp(float(e ? 8 + m : m), e ? e - 10 : -9);
}

// Nearest representable finite positive E4M3, ties to even. Exhaustive search is
// independent of the Triton writer's float-bit rounding expression.
u8 scale_code(float x) {
    int lo = 1, hi = 126;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (scale_value(mid) < x)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo == 1)
        return 1;
    float left = x - scale_value(lo - 1), right = scale_value(lo) - x;
    return left < right || (left == right && (lo & 1)) ? lo - 1 : lo;
}
u8 fp4_code(float x) {
    float a = std::fabs(x);
    int best = 0;
    for (int i = 1; i < 8; ++i) {
        float old = std::fabs(a - magnitude[best]), next = std::fabs(a - magnitude[i]);
        if (next < old || (next == old && !(i & 1)))
            best = i;
    }
    return best | ((x < 0 && best) ? 8 : 0);
}

struct Cache {
    vector<u8> codes, scales;
    vector<float> decoded;
    explicit Cache(int n) : codes(n * D / 2), scales(n * D / 16), decoded(n * D) {
        // Keep the *unpacked* quantized values from the writer for the CPU attention.
        // A transposed nibble or scale in the kernel therefore fails the end-to-end test.
        for (int r = 0; r < n; ++r) {
            for (int g = 0; g < D / 16; ++g) {
                float x[16], peak = 0;
                for (int i = 0; i < 16; ++i) {
                    x[i] = fp(bf(noise((r * D + g * 16 + i) ^ 0xfaa1u) *
                                 std::ldexp(1.f, -int(mix(r * 32 + g) % 7))));
                    peak = std::max(peak, std::fabs(x[i]));
                }
                u8 s = scale_code(std::max(peak, 6.f / 512) / 6);
                scales[r * 32 + g] = s;
                for (int i = 0; i < 16; ++i) {
                    int d = g * 16 + i;
                    u8 c = fp4_code(x[i] / scale_value(s));
                    codes[r * 256 + d % 256] |= c << (d >= 256 ? 4 : 0);
                    decoded[r * D + d] = (c & 8 ? -1.f : 1.f) * magnitude[c & 7] * scale_value(s);
                }
            }
        }
    }
};

// Run the actual D=512, BLOCK=16, E4M3 Triton writer, then attend to its device bytes.
// Its leading five parameters and two null scratch pointers are the captured AOT ABI.
void roundtrip(Kernel kernel, const char* writer_path) {
    constexpr int rows = 126;
    vector<u16> input(rows * D), q(rows * H * D), win(D), output(q.size(), 0x7fc0);
    vector<int64_t> scatter(rows), idx(rows * K), pos(rows), floor{1};
    vector<u8> codes(rows * D / 2), scales(rows * D / 16);
    vector<float> expected(rows * D), sink(H, -INFINITY);
    constexpr float levels[] = {0, .25f, .5f, .75f, 1, 1.25f, 1.5f, 1.75f, 2, 2.5f, 3, 3.5f, 4, 5, 6};
    for (int r = 0; r < rows; ++r) {
        const int dest = rows - 1 - r;
        scatter[r] = dest;
        std::fill_n(&idx[r * K], K, dest);
        for (int g = 0; g < 32; ++g) {
            u8 sb = 1 + (r + 7 * g) % 126;
            float sc = scale_value(sb);
            scales[dest * 32 + g] = sb;
            for (int k = 0; k < 16; ++k) {
                int d = 16 * g + k;
                float val = sc * (k == 15 ? 6.f : levels[(r + k + g) % 15]);
                input[r * D + d] = bf((r + d) % 2 ? -val : val);
                u8 c = fp4_code(fp(input[r * D + d]) / sc);
                codes[dest * 256 + d % 256] |= c << (d >= 256 ? 4 : 0);
                expected[r * D + d] = (c & 8 ? -sc : sc) * magnitude[c & 7];
            }
        }
    }
    Device dx(input), dsct(scatter), dc(vector<u8>(codes.size(), 0xff)), ds(vector<u8>(scales.size(), 0xff));
    CUmodule writer;
    CUfunction store;
    CU(cuModuleLoad(&writer, writer_path));
    CU(cuModuleGetFunction(&store, writer, "_fp4_store"));
    int stride = D;
    CUdeviceptr scratch = 0;
    void* store_args[] = {&dx.ptr, &stride, &dc.ptr, &ds.ptr, &dsct.ptr, &scratch, &scratch};
    // The local sm_75 specialization uses 32 B; the pinned sm_121 writer uses 2048 B.
    CU(cuLaunchKernel(store, rows, 1, 1, 128, 1, 1, 2048, nullptr, store_args, nullptr));
    vector<u8> got_codes(codes.size()), got_scales(scales.size());
    CU(cuMemcpyDtoH(got_codes.data(), dc.ptr, got_codes.size()));
    CU(cuMemcpyDtoH(got_scales.data(), ds.ptr, got_scales.size()));
    if (got_codes != codes || got_scales != scales) {
        std::fprintf(stderr, "_fp4_store bytes differ from nearest-even CPU oracle\n");
        std::exit(1);
    }
    Device dq(q), dw(win), dl(floor), di(idx), dp(pos), dk(sink), dout(output);
    int ring = 0;
    void* args[] = {&dq.ptr, &dw.ptr, &dl.ptr, &dc.ptr, &ds.ptr, &di.ptr, &dp.ptr, &dk.ptr, &dout.ptr, &ring};
    kernel.launch(rows, args);
    CU(cuMemcpyDtoH(output.data(), dout.ptr, output.size() * sizeof(u16)));
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) {
                if (output[(r * H + h) * D + d] != bf(expected[r * D + d])) {
                    std::fprintf(stderr, "_fp4_store roundtrip mismatch at (%d,%d,%d)\n", r, h, d);
                    std::exit(1);
                }
            }
    CU(cuModuleUnload(writer));
    std::printf("_fp4_store: %zu code bytes, %zu scale bytes, %zu BF16 outputs bit-exact\n", codes.size(),
                scales.size(), output.size());
}

float dot(const float* q, const float* k) {
    float stripes[16] = {};
    for (int d = 0; d < D; ++d)
        stripes[d % 16] += q[d] * k[d];
    float sum = 0;
    for (float v : stripes)
        sum += v;
    return sum;
}

struct Error {
    float absolute = 0;
    double cosine = 1;
    int bad = 0;
};

Error oracle(const float* qr, const u16* output, const vector<float>& window, const Cache& cache,
             const int64_t* idx, int64_t pos, int64_t lo, int ring, const vector<float>& sink) {
    const float* keys[K + W];
    int count = 0;
    for (int64_t p = pos - W + 1; p <= pos; ++p) {
        if (p < 0 || (!ring && p < lo))
            continue;
        keys[count++] = &window[(ring ? p % ring : p - lo) * D];
    }
    for (int j = 0; j < K; ++j)
        if (idx[j] >= 0)
            keys[count++] = &cache.decoded[idx[j] * D];
    Error err;
    for (int h = 0; h < H; ++h) {
        float logits[K + W], m = sink[h], acc[D] = {};
        for (int j = 0; j < count; ++j) {
            logits[j] = dot(qr + h * D, keys[j]) * 0x1.6a09e6p-5f;
            m = std::max(m, logits[j]);
        }
        float den = std::exp(sink[h] - m);
        for (int j = 0; j < count; ++j) {
            float p = std::exp(logits[j] - m);
            den += p;
            for (int d = 0; d < D; ++d)
                acc[d] += p * keys[j][d];
        }
        double xx = 0, yy = 0, xy = 0;
        for (int d = 0; d < D; ++d) {
            float x = acc[d] / den, y = fp(output[h * D + d]);
            if (!std::isfinite(y) || !std::isfinite(x))
                ++err.bad;
            err.absolute = std::max(err.absolute, std::fabs(x - y));
            xx += double(x) * x;
            yy += double(y) * y;
            xy += double(x) * y;
        }
        double cos = xx && yy ? xy / std::sqrt(xx * yy) : (xx == yy ? 1. : 0.);
        err.cosine = std::min(err.cosine, cos);
    }
    return err;
}

void run(Kernel kernel, Kernel baseline, int rows, bool ring, int start, bool bench, int ncache) {
    const int ring_size = ring ? 144 : 0;
    // A replay-floor truncation at 51K exercises masking at positive positions.
    const int64_t lo = ring ? 0 : std::max(0, start - (start == 51200 ? 13 : W - 1));
    int wrows = ring ? ring_size : start + rows - lo;
    vector<u16> q(size_t(rows) * H * D), win(wrows * D), out(q.size(), 0x7fc0);
    vector<float> w(win.size()), sink(H);
    vector<int64_t> pos(rows), idx(size_t(rows) * K), floor{lo};
    Cache cache(ncache);
    for (size_t i = 0; i < win.size(); ++i)
        w[i] = fp(win[i] = bf(noise(i ^ 0x1357u)));
    for (int h = 0; h < H; ++h)
        sink[h] = h == 0 ? 1000 : h == 1 ? 18 : noise(h) * 2;
    for (int r = 0; r < rows; ++r) {
        pos[r] = start + r;
        for (int j = 0; j < K; ++j) {
            int k = mix(r * K + j) % ncache;
            if (!bench)
                switch (r % 5) {
                case 1:
                    if (j >= 137)
                        k = -1;
                    break;
                case 2:
                    k = -1;
                    break;
                case 3:
                    k = (j / 19) % 7;
                    break;
                case 4:
                    if (j % 3 == 0)
                        k = -1;
                    break;
                }
            idx[r * K + j] = k;
        }
        const float* current = &w[(ring ? pos[r] % ring_size : pos[r] - lo) * D];
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) {
                size_t i = (size_t(r) * H + h) * D + d;
                q[i] = bf(h == 2 ? current[d] * 32 : noise(i ^ 0x73cu) * 2);
            }
    }
    Device dq(q), dw(win), dl(floor), dc(cache.codes), ds(cache.scales), di(idx), dp(pos), dk(sink),
        dout(out);
    int ring_arg = ring_size;
    void* args[] = {&dq.ptr, &dw.ptr, &dl.ptr, &dc.ptr,   &ds.ptr,
                    &di.ptr, &dp.ptr, &dk.ptr, &dout.ptr, &ring_arg};
    auto launch = [&] { kernel.launch(rows, args); };
    launch();
    CU(cuMemcpyDtoH(out.data(), dout.ptr, out.size() * sizeof(u16)));
    if (bench) {
        CUevent begin, end;
        CU(cuEventCreate(&begin, 0));
        CU(cuEventCreate(&end, 0));
        vector<float> times;
        for (int rep = 0; rep < 11; ++rep) {
            CU(cuEventRecord(begin, nullptr));
            launch();
            CU(cuEventRecord(end, nullptr));
            CU(cuEventSynchronize(end));
            float ms;
            CU(cuEventElapsedTime(&ms, begin, end));
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        std::printf("bench M=%d cache=%d full picks median_ms=%.4f min_ms=%.4f max_ms=%.4f launches=11\n",
                    rows, ncache, times[5], times.front(), times.back());
        CU(cuEventDestroy(begin));
        CU(cuEventDestroy(end));
        return;
    }
    if (kernel.all_heads) {
        baseline.launch(rows, args);
        vector<u16> prior(out.size());
        CU(cuMemcpyDtoH(prior.data(), dout.ptr, prior.size() * sizeof(u16)));
        if (prior != out) {
            std::fprintf(stderr, "H32 bit mismatch at M=%d ring=%d\n", rows, int(ring));
            std::exit(1);
        }
    }
    std::atomic<int> next{0};
    vector<Error> errors(rows);
    vector<std::thread> pool;
    for (int i = 0; i < std::min(rows, 8); ++i)
        pool.emplace_back([&] {
            vector<float> qr(H * D);
            int r;
            while ((r = next.fetch_add(1)) < rows) {
                size_t offset = size_t(r) * H * D;
                for (int j = 0; j < H * D; ++j)
                    qr[j] = fp(q[offset + j]);
                errors[r] =
                    oracle(qr.data(), &out[offset], w, cache, &idx[r * K], pos[r], lo, ring_size, sink);
            }
        });
    for (auto& t : pool)
        t.join();
    Error worst;
    for (Error e : errors) {
        worst.absolute = std::max(worst.absolute, e.absolute);
        worst.cosine = std::min(worst.cosine, e.cosine);
        worst.bad += e.bad;
    }
    std::printf("M=%d ring=%d start=%d outputs=%zu max_abs=%.8g min_head_cos=%.9f nonfinite=%d\n", rows,
                int(ring), start, out.size(), worst.absolute, worst.cosine, worst.bad);
    std::fflush(stdout);
    if (!(worst.absolute <= .01f && worst.cosine > .99999 && !worst.bad))
        std::exit(1);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fprintf(stderr, "usage: check FATBIN parity|quick|bench|roundtrip [FP4_STORE_CUBIN]\n");
        return 2;
    }
    CU(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    CUmodule module;
    CU(cuDeviceGet(&dev, 0));
    CU(cuDevicePrimaryCtxRetain(&ctx, dev));
    CU(cuCtxSetCurrent(ctx));
    CU(cuModuleLoad(&module, argv[1]));
    const char* flag = std::getenv("TF_DS_SPARSE_MLA_V2");
    const bool v2 = flag && !std::strcmp(flag, "1");
    const Kernel kernel = load(module, v2 ? "dsv41_sparse_mla_pf_v2" : "dsv41_sparse_mla_pf", v2);
    const Kernel baseline = v2 ? load(module, "dsv41_sparse_mla_pf_h32", true) : kernel;
    const bool quick = !std::strcmp(argv[2], "quick"), bench = !std::strcmp(argv[2], "bench");
    if (argc == 4 && !std::strcmp(argv[2], "roundtrip"))
        roundtrip(kernel, argv[3]);
    else if (argc != 3)
        return 2;
    else if (bench) {
        run(kernel, baseline, 2048, false, 51200, true, 25600);
        run(kernel, baseline, 2048, false, 102400, true, 51200);
        run(kernel, baseline, 2048, false, 102400, true, 102400);
    } else {
        if (!quick && std::strcmp(argv[2], "parity"))
            return 2;
        for (bool ring : {false, true}) {
            if (quick) {
                run(kernel, baseline, 5, ring, 0, false, 517);
                run(kernel, baseline, 17, ring, 51200, false, 1031);
            } else
                for (int rows : {1, 17, 256, 512, 2048})
                    run(kernel, baseline, rows, ring, rows < 18 ? 0 : rows == 512 ? 102400 : 51200, false, 1031);
        }
    }
    CU(cuModuleUnload(module));
    CU(cuDevicePrimaryCtxRelease(dev));
}
