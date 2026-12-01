// Pass --bench previous.cubin to compare an independently built baseline on the same inputs.
// nvcc -O3 --ftz=false -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -arch=sm_75 test_w8a16.cu -lcublas -o /tmp/test_w8a16
#include "../dsv41_w8a16.cu"
#include "../dsv41_dfly2.cu"
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#define CUDA(call) do { auto err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); std::exit(1); } } while (0)
#define BLAS(call) do { auto err = (call); if (err != CUBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "%s: %s\n", #call, cublasGetStatusString(err)); std::exit(1); } } while (0)

template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t count) { CUDA(cudaMalloc(&p, count * sizeof(T))); }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
        CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { CUDA(cudaFree(p)); }
};

enum Op { Linear, Add, Grouped };

constexpr bool conflict_free_tile() {
    for (int row = 0; row < 12; ++row) {
        for (int pair = 0; pair < 8; ++pair) {
            for (int half_warp_pair = 0; half_warp_pair < 2; ++half_warp_pair) {
                uint32_t store_banks = 0, load_banks = 0;
                for (int lane = 0; lane < 32; ++lane) {
                    int packet = half_warp_pair * 16 + lane / 2;
                    int dst = w8a16::activation_word(row, (lane % 2) * 4 + pair % 4, packet);
                    int src = w8a16::activation_word(row, pair, lane);
                    if (dst / 256 != row || src / 256 != row) return false;
                    store_banks |= 1u << (dst % 32);
                    load_banks |= 1u << (src % 32);
                }
                if (store_banks != UINT32_MAX || load_banks != UINT32_MAX) return false;
            }
        }
    }
    return true;
}
static_assert(conflict_free_tile(), "each BF16 pair load/store must visit all 32 banks");

void launch_scalar(Op op, const __nv_bfloat16* x, const int8_t* w, const float* s, const float* pre,
            void* y, int k, int n, int m, int group, int stride, bool fp32) {
    const bool wide = m > 4;
    const int tile = wide ? 12 : 4;
    dim3 grid((n + 15) / 16, (m + tile - 1) / tile, op == Grouped ? 4 : 1);
    if (op == Grouped) {
        auto kernel = wide ? tf_w8a16_wo_a_strided_wide_kernel : tf_w8a16_wo_a_strided_kernel;
        kernel<<<grid,256>>>(x, w, s, y, k, n, m, group, fp32);
    } else if (op == Add) {
        auto kernel = wide ? tf_w8a16_linear_add_wide_kernel : tf_w8a16_linear_add_kernel;
        kernel<<<grid,256>>>(x, w, s, pre, y, k, n, m, group, stride, fp32);
    } else {
        auto kernel = wide ? tf_w8a16_linear_wide_kernel : tf_w8a16_linear_kernel;
        kernel<<<grid,256>>>(x, w, s, y, k, n, m, group, fp32);
    }
}

// Independent inverse PTX fragment map. The RTX executes the production
// ldmatrix, weight conversion and epilogue. Only the MMA instruction is
// replaced. FP32 FMA models the product, not hardware-specific MMA rounding.
struct FragmentMma {
    __device__ static __noinline__ void apply(float (&d)[4], uint4 a, uint2 b) {
        const int lane = threadIdx.x % 32;
        for (int k = 0; k < 16; ++k) {
            int owner_k = (k % 8) / 2;
            uint32_t upper = __shfl_sync(~0u, k < 8 ? a.x : a.z, (lane/4)*4 + owner_k);
            uint32_t lower = __shfl_sync(~0u, k < 8 ? a.y : a.w, (lane/4)*4 + owner_k);
            uint32_t left = __shfl_sync(~0u, k < 8 ? b.x : b.y, (2*(lane%4))*4 + owner_k);
            uint32_t right = __shfl_sync(~0u, k < 8 ? b.x : b.y, (2*(lane%4)+1)*4 + owner_k);
            auto element = [k](uint32_t p) {
                return __bfloat162float(__ushort_as_bfloat16(uint16_t(p >> (16*(k%2)))));
            };
            d[0] = fmaf(element(upper), element(left), d[0]);
            d[1] = fmaf(element(upper), element(right), d[1]);
            d[2] = fmaf(element(lower), element(left), d[2]);
            d[3] = fmaf(element(lower), element(right), d[3]);
        }
    }
};

constexpr bool tc_banks() {
    for (int stride : {32,64}) for (int r = 0; r < 32; ++r) {
        uint64_t visited = 0;
        for (int c = 0; c < stride; ++c) {
            int word = w8a16::tc_word(r, c, stride);
            if (word / stride != r) return false;
            uint64_t bit = uint64_t(1) << (word % stride);
            if (visited & bit) return false;
            visited |= bit;
        }
        for (int start = 0; start < stride; start += 32) {
            uint32_t banks = 0;
            for (int c = 0; c < 32; ++c)
                banks |= 1u << (w8a16::tc_word(r, start+c, stride) % 32);
            if (banks != UINT32_MAX) return false;  // 128B packet stores
        }
    }
    for (int step = 0; step < 8; ++step) for (int half = 0; half < 2; ++half) {
        uint32_t a = 0, b = 0;
        for (int r = 0; r < 8; ++r) {
            for (int t = 0; t < 4; ++t)
                a |= 1u << (w8a16::tc_word(r, step*8 + half*4 + t, 64) % 32);
            // Two lanes broadcast each INT8 word.
            for (int t = 0; t < 2; ++t) {
                uint32_t bit = 1u << (w8a16::tc_word(r, step*4 + half*2 + t, 32) % 32);
                if (b & bit) return false;
                b |= bit;
            }
        }
        if (a != UINT32_MAX) return false;
    }
    return true;
}
static_assert(tc_banks());

struct Fragments { uint4 a; uint2 b; };

__global__ void read_fragments(Fragments* out) {
    __shared__ __align__(16) uint32_t a[32*64], b[32*32];
    for (int i = threadIdx.x; i < 32*64; i += blockDim.x)
        a[w8a16::tc_word(i/64, i%64, 64)] = (2*i) | ((2*i+1) << 16);
    for (int i = threadIdx.x; i < 32*32; i += blockDim.x) {
        uint32_t packed = 0;
        for (int j = 0; j < 4; ++j)
            packed |= uint32_t(uint8_t((i/32)*17 + (i%32)*4 + j)) << (8*j);
        b[w8a16::tc_word(i/32, i%32, 32)] = packed;
    }
    __syncthreads();
    int tid = threadIdx.x, lane = tid%32, step = blockIdx.x, m = blockIdx.y;
    int c = (tid/32)*8 + lane/4;
    out[(m*8+step)*128+tid] = {w8a16::tc_a(a, m, step, lane),
        {w8a16::tc_b_pair(b, c, step, lane%4, 0), w8a16::tc_b_pair(b, c, step, lane%4, 1)}};
}

void check_fragments() {
    std::vector<Fragments> got(2*8*128);
    Buffer<Fragments> device(got.size());
    read_fragments<<<dim3(8,2),128>>>(device.p);
    CUDA(cudaMemcpy(got.data(), device.p, got.size()*sizeof(Fragments), cudaMemcpyDeviceToHost));
    for (int row = 0; row < 32; ++row) for (int k = 0; k < 128; ++k) {
        int lane = (row%8)*4 + (k%8)/2;
        for (int warp = 0; warp < 4; ++warp) {
            auto a = got[((row/16)*8+k/16)*128 + warp*32+lane].a;
            uint32_t regs[] = {a.x, a.y, a.z, a.w};
            uint16_t bits = regs[((k/8)%2)*2+(row/8)%2] >> (16*(k%2));
            if (bits != row*128+k) {
                std::fprintf(stderr, "A fragment row=%d k=%d warp=%d\n", row, k, warp);
                std::exit(1);
            }
        }
        auto b = got[(k/16)*128 + (row/8)*32+lane].b;
        uint16_t bits = ((k/8)%2 ? b.y : b.x) >> (16*(k%2));
        if (__bfloat162float(__ushort_as_bfloat16(bits)) != int8_t(row*17+k)) {
            std::fprintf(stderr, "B fragment channel=%d k=%d\n", row, k);
            std::exit(1);
        }
    }
}

template<Op op>
__global__ void fragment_project(const __nv_bfloat16* x, const int8_t* w, const float* s,
        const float* pre, void* y, int k, int n, int rows, int stride, bool fp32) {
    w8a16::tc<op == Add, op == Grouped ? 4 : 1, FragmentMma>(x, w, s, pre, y, k, n, rows, stride, fp32);
}

// A single-SM Turing test binary has no host stubs for the native entries.
constexpr bool built_with_mma() {
    for (int arch : {__CUDA_ARCH_LIST__}) if (arch >= 800) return true;
    return false;
}

bool native_mma() {
    static const bool supported = [] {
        cudaDeviceProp gpu;
        CUDA(cudaGetDeviceProperties(&gpu, 0));
        return gpu.major >= 8 && built_with_mma();
    }();
    return supported;
}

void launch_tc(Op op, const __nv_bfloat16* x, const int8_t* w, const float* s, const float* pre,
        void* y, int k, int n, int rows, int stride, bool fp32, bool model) {
    const int tile = rows <= 16 ? 16 : 32;
    dim3 grid((n+31)/32, (rows+tile-1)/tile, op == Grouped ? 4 : 1);
    const int shared = (tile*2+32)*128;
    if (model) {
        auto kernel = op == Linear ? fragment_project<Linear> : op == Add ? fragment_project<Add> : fragment_project<Grouped>;
        kernel<<<grid,128,shared>>>(x, w, s, pre, y, k, n, rows, stride, fp32);
    }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    else if constexpr (built_with_mma()) {
        if (op == Add)
            tf_w8a16_linear_add_tc_kernel<<<grid,128,shared>>>(x, w, s, pre, y, k, n, rows, 128, stride, fp32);
        else {
            auto kernel = op == Grouped ? tf_w8a16_wo_a_strided_tc_kernel : tf_w8a16_linear_tc_kernel;
            kernel<<<grid,128,shared>>>(x, w, s, y, k, n, rows, 128, fp32);
        }
    }
#endif
    CUDA(cudaGetLastError());
}

void launch(Op op, const __nv_bfloat16* x, const int8_t* w, const float* s, const float* pre,
        void* y, int k, int n, int rows, int group, int stride, bool fp32, bool scalar = false) {
    if (!scalar && rows >= 6 && group == 128 && k % 128 == 0 && native_mma())
        launch_tc(op, x, w, s, pre, y, k, n, rows, stride, fp32, false);
    else launch_scalar(op, x, w, s, pre, y, k, n, rows, group, stride, fp32);
}

// Dyadic inputs keep every partial representable in FP32. Non-dyadic scales
// exercise rounding against an independent host FP64 dot.
void correctness(Op op, int group, bool dyadic, int stride, int k = 640, bool null_pre = false) {
    constexpr int n = 19, rows = 30;
    const int groups = op == Grouped ? 4 : 1, ns = group ? k/group : 1;
    std::mt19937 rng(230621);
    std::vector<__nv_bfloat16> x(rows*groups*k);
    std::vector<int8_t> w(groups*n*k);
    std::vector<float> s(groups*n*ns), pre(rows*(n+3));
    for (auto& v : x) v = __float2bfloat16_rn((int(rng()%65)-32) / 16.f);
    // Exercise a wide exponent packet alongside ordinary BF16 magnitudes.
    if (!dyadic) for (size_t i=0; i<x.size(); i+=97)
        x[i] = __float2bfloat16_rn(std::ldexp(1.125f, -20));
    for (auto& q : w) q = int(rng()%255)-127;
    for (auto& v : s) v = (1 + rng()%8) / (dyadic ? 256.f : 273.f);
    for (auto& v : pre) v = (int(rng()%65)-32) / 16.f;
    Buffer<__nv_bfloat16> dx(x);
    Buffer<int8_t> dw(w);
    Buffer<float> ds(s), dp(pre), out((rows+1)*groups*n), solo(rows*groups*n);
    std::vector<double> reference(rows*groups*n);
    for (int r=0; r<rows; ++r) for (int g=0; g<groups; ++g) for (int j=0; j<n; ++j) {
        int channel = g*n+j;
        double sum = 0;
        for (int c=0; c<k; ++c)
            sum += double(__bfloat162float(x[(r*groups+g)*k+c])) * w[channel*k+c]
                * s[channel*ns+(group ? c/group : 0)];
        if (op == Add && !null_pre) sum += pre[r*stride+j];
        reference[(r*groups+g)*n+j] = sum;
    }
    std::vector<float> fp32_solo(reference.size());
    for (bool fp32 : {true,false}) {
        size_t width = fp32 ? 4 : 2;
        for (int r=0; r<rows; ++r)
            launch_scalar(op, dx.p+r*groups*k, dw.p, ds.p, null_pre ? nullptr : dp.p+r*stride,
                   (char*)solo.p+r*groups*n*width, k, n, 1, group, stride, fp32);
        std::vector<unsigned char> one(reference.size()*width);
        CUDA(cudaMemcpy(one.data(), solo.p, one.size(), cudaMemcpyDeviceToHost));
        if (fp32) {
            std::memcpy(fp32_solo.data(), one.data(), one.size());
            for (int r=0; r<rows*groups; ++r) {
                double dot = 0, norm = 0, ref_norm = 0;
                for (int j=0; j<n; ++j) {
                    double v = fp32_solo[r*n+j], gold = reference[r*n+j];
                    if (!(std::abs(v-gold) <= (dyadic ? 0.0 : 1e-4))) {
                        std::fprintf(stderr, "FP32 error %.9g op=%d group=%d row=%d col=%d\n",
                                     v-gold, op, group, r, j);
                        std::exit(1);
                    }
                    dot += v * gold;
                    norm += v * v;
                    ref_norm += gold * gold;
                }
                if (!(dot / std::sqrt(norm * ref_norm) >= 0.999999)) {
                    std::fprintf(stderr, "FP32 cosine below threshold op=%d group=%d row=%d\n", op, group, r);
                    std::exit(1);
                }
            }
        } else {
            for (size_t i=0; i<fp32_solo.size(); ++i) {
                __nv_bfloat16 rounded = __float2bfloat16_rn(fp32_solo[i]);
                if (std::memcmp(one.data()+i*width, &rounded, width)) {
                    std::fprintf(stderr, "BF16 rounding mismatch op=%d group=%d idx=%zu\n", op, group, i);
                    std::exit(1);
                }
            }
        }
        for (int m=1; m<=rows; ++m) {
            CUDA(cudaMemset(out.p, 0xff, (m+1)*groups*n*width));
            launch_scalar(op, dx.p, dw.p, ds.p, null_pre ? nullptr : dp.p, out.p, k, n, m, group, stride, fp32);
            size_t used = m*groups*n*width;
            std::vector<unsigned char> actual(used + groups*n*width);
            CUDA(cudaMemcpy(actual.data(), out.p, actual.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(one.data(), actual.data(), used) ||
                !std::all_of(actual.begin()+used, actual.end(), [](unsigned char v) { return v == 0xff; })) {
                std::fprintf(stderr, "batch mismatch op=%d group=%d M=%d f32=%d\n", op, group, m, fp32);
                std::exit(1);
            }
        }
    }
}

float tc_correctness(Op op, int n, int stride, bool model) {
    constexpr int rows = 36, k = 640;
    const int groups = op == Grouped ? 4 : 1, row_width = groups*n;
    std::mt19937 rng(121);
    std::vector<__nv_bfloat16> x(rows*groups*k);
    std::vector<int8_t> w(groups*n*k);
    std::vector<float> s(groups*n*(k/128)), pre(rows*(n+3));
    for (auto& v : x) v = __float2bfloat16_rn(std::ldexp(float(int(rng()%513)-256), -8-int(rng()%14)));
    for (auto& q : w) q = int(rng()%256)-128;
    for (auto& v : s) v = (1+rng()%97)/25921.f;
    for (auto& v : pre) v = (int(rng()%93)-46)/37.f;
    Buffer<__nv_bfloat16> dx(x);
    Buffer<int8_t> dw(w);
    Buffer<float> ds(s), dp(pre), out((rows+1)*row_width), solo(rows*row_width);
    float worst = 0;
    for (int m : {6,12,16,17,24,32,36}) {
        const int count = m * row_width;
        auto* residual = stride < 0 ? nullptr : dp.p;
        launch_scalar(op, dx.p, dw.p, ds.p, residual, out.p, k, n, m, 128, stride, true);
        std::vector<float> scalar(count), values(count);
        CUDA(cudaMemcpy(scalar.data(), out.p, count*sizeof(float), cudaMemcpyDeviceToHost));
        for (bool fp32 : {true,false}) {
            const int bytes = fp32 ? 4 : 2;
            CUDA(cudaMemset(out.p, 0xff, (count+row_width)*bytes));
            launch_tc(op, dx.p, dw.p, ds.p, residual, out.p, k, n, m, stride, fp32, model);
            std::vector<unsigned char> full((count+row_width)*bytes), split(count*bytes);
            CUDA(cudaMemcpy(full.data(), out.p, full.size(), cudaMemcpyDeviceToHost));
            for (int r = 0; r < m; r += 6)
                launch_tc(op, dx.p+r*groups*k, dw.p, ds.p, residual ? residual+r*stride : nullptr,
                          (char*)solo.p+r*row_width*bytes, k, n, std::min(6, m-r), stride, fp32, model);
            CUDA(cudaMemcpy(split.data(), solo.p, split.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(split.data(), full.data(), split.size()) ||
                !std::all_of(full.begin()+split.size(), full.end(), [](auto v) { return v == 0xff; })) {
                std::fprintf(stderr, "TC six-row parity/output guard op=%d n=%d m=%d fp32=%d\n", op,n,m,fp32);
                std::exit(1);
            }
            if (fp32) std::memcpy(values.data(), full.data(), count*bytes);
            for (int i = 0; i < count; ++i) {
                const float diff = std::abs(values[i]-scalar[i]);
                const auto rounded = __float2bfloat16_rn(values[i]);
                if (!(diff <= 1e-4f) || (!fp32 && std::memcmp(&rounded, full.data()+i*2, 2))) {
                    std::fprintf(stderr, "TC scalar/rounding op=%d n=%d m=%d idx=%d diff=%g\n", op,n,m,i,diff);
                    std::exit(1);
                }
                worst = std::max(diff, worst);
            }
        }
    }
    return worst;
}

// Interleave all three implementations on the same allocations and events.
// Time every ordering twice to balance predecessor and position effects.
template<class Launch>
std::array<float,3> median_ms(Launch launch, bool have_bf16) {
    cudaEvent_t start, end;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&end));
    std::array<std::vector<float>,3> samples;
    constexpr int orders[][3] = {{0,1,2},{1,2,0},{2,0,1},{2,1,0},{1,0,2},{0,2,1}};
    for (int round=0; round<18; ++round) for (int pos=0; pos<3; ++pos) {
        const int impl = orders[round%6][pos];
        if (impl == 2 && !have_bf16) continue;
        CUDA(cudaEventRecord(start));
        for (int i=0; i<10; ++i) launch(impl);
        CUDA(cudaEventRecord(end));
        CUDA(cudaEventSynchronize(end));
        float elapsed;
        CUDA(cudaEventElapsedTime(&elapsed, start, end));
        if (round >= 6) samples[impl].push_back(elapsed/10);
    }
    CUDA(cudaEventDestroy(end));
    CUDA(cudaEventDestroy(start));
    std::array<float,3> result;
    for (int i=0; i<3; ++i) {
        auto& v = samples[i];
        std::sort(v.begin(), v.end());
        result[i] = v.empty() ? std::numeric_limits<float>::quiet_NaN() : (v[5]+v[6])*0.5f;
    }
    return result;
}

// The Python test supplies real fixture rows and a packed checkpoint
// projection on stdin and checks both output dtypes against PyTorch FP64.
template<class T> std::vector<T> read_vector(size_t count) {
    std::vector<T> data(count);
    if (std::fread(data.data(), sizeof(T), count, stdin) != count) std::exit(1);
    return data;
}

void projection(int n, int k, int group, int rows, bool model) {
    Buffer<__nv_bfloat16> x(read_vector<__nv_bfloat16>(rows*k));
    Buffer<int8_t> w(read_vector<int8_t>(n*k));
    Buffer<float> s(read_vector<float>(n*(group ? k/group : 1))), y(rows*n);
    const bool tc = group == 128 && k%128 == 0 && rows >= 6 && (model || native_mma());
    auto run = [&](int r, int m, void* dest, bool fp32) {
        if (tc) launch_tc(Linear, x.p+r*k, w.p, s.p, nullptr, dest, k, n, m, 0, fp32, model);
        else launch_scalar(Linear, x.p+r*k, w.p, s.p, nullptr, dest, k, n, m, group, 0, fp32);
    };
    for (bool fp32 : {true,false}) {
        run(0, rows, y.p, fp32);
        size_t row_bytes = n * (fp32 ? sizeof(float) : sizeof(__nv_bfloat16));
        std::vector<unsigned char> bytes(rows*row_bytes), solo(bytes.size());
        CUDA(cudaMemcpy(bytes.data(), y.p, bytes.size(), cudaMemcpyDeviceToHost));
        const int stream_rows = tc ? 6 : 1;
        for (int r=0; r<rows; r+=stream_rows)
            run(r, std::min(stream_rows, rows-r), (char*)y.p+r*row_bytes, fp32);
        CUDA(cudaMemcpy(solo.data(), y.p, solo.size(), cudaMemcpyDeviceToHost));
        if (solo != bytes) {
            std::fprintf(stderr, "real projection solo/batch mismatch G=%d f32=%d\n", group, fp32);
            std::exit(1);
        }
        if (std::fwrite(bytes.data(), 1, bytes.size(), stdout) != bytes.size()) std::exit(1);
    }
}

struct Shape {
    int k, n, groups = 1, layer_calls = 0;
    bool out_f32 = false;
};

void benchmark(cublasHandle_t blas, cudaLibrary_t previous, Shape shape, double (&backbone)[5][3]) {
    const auto [k, n, groups, layer_calls, fp32] = shape;
    // G128 files contain complete scale groups. Pad only the W8 operands for K=576.
    const int ns = (k+127)/128, packed_k = ns*128;
    cudaKernel_t baseline = nullptr, wide = nullptr;
    if (previous) {
        CUDA(cudaLibraryGetKernel(&baseline, previous, groups == 1
            ? "tf_w8a16_linear_kernel" : "tf_w8a16_wo_a_strided_kernel"));
        auto found = cudaLibraryGetKernel(&wide, previous, groups == 1
            ? "tf_w8a16_linear_wide_kernel" : "tf_w8a16_wo_a_strided_wide_kernel");
        if (found == cudaErrorSymbolNotFound) cudaGetLastError();
        else CUDA(found);
    }
    std::mt19937 rng(23);
    std::vector<int8_t> w(groups*n*packed_k);
    std::vector<__nv_bfloat16> bf(groups*n*k), x(24*groups*k), padded_x(24*groups*packed_k);
    std::vector<float> scale(groups*n*ns);
    for (auto& v : scale) v = (1 + rng()%127)/32768.f;
    for (int j=0; j<groups*n; ++j) for (int c=0; c<k; ++c) {
        int8_t code = int(rng()%255)-127;
        w[j*packed_k+c] = code;
        bf[j*k+c] = __float2bfloat16_rn(code * scale[j*ns+c/128]);
    }
    std::normal_distribution<float> normal;
    for (int r=0; r<24*groups; ++r) for (int c=0; c<k; ++c)
        padded_x[r*packed_k+c] = x[r*k+c] = __float2bfloat16_rn(normal(rng));
    Buffer<int8_t> dw(w);
    Buffer<__nv_bfloat16> db(bf), dx(x), dpadded(padded_x);
    Buffer<float> ds(scale), dy(24*groups*n);
    // Bring the desktop GPU up from idle after the host generates each matrix.
    auto start = std::chrono::steady_clock::now();
    do {
        for (int i=0; i<32; ++i)
            launch(groups == 1 ? Linear : Grouped, dpadded.p, dw.p, ds.p, nullptr, dy.p,
                   packed_k, n, 4, 128, 0, fp32);
        CUDA(cudaDeviceSynchronize());
    } while (std::chrono::steady_clock::now() - start < std::chrono::milliseconds(500));
    int cell = 0;
    for (int m : {1,4,6,12,24}) {
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
        auto run = [&](int impl) {
            if (impl == 0 && baseline) {
                int width=packed_k, channels=n, rows=m, group=128, out_f32=fp32;
                void* args[] = {&dpadded.p, &dw.p, &ds.p, &dy.p, &width, &channels, &rows, &group, &out_f32};
                const int tile = m > 4 && wide ? 12 : 4;
                CUDA(cudaLaunchKernel(tile == 12 ? wide : baseline, dim3((n+15)/16, (m+tile-1)/tile, groups),
                                      256, args, 0, nullptr));
                return;
            }
            if (impl < 2) {
                launch(groups == 1 ? Linear : Grouped, dpadded.p, dw.p, ds.p, nullptr, dy.p,
                       packed_k, n, m, 128, 0, fp32, impl == 0);
                return;
            }
            float alpha=1, beta=0;
            cudaDataType_t out_type = fp32 ? CUDA_R_32F : CUDA_R_16BF;
            if (groups == 1)
                status = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                    &alpha, db.p, CUDA_R_16BF, k, dx.p, CUDA_R_16BF, k, &beta, dy.p, out_type, n,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            else
                status = cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                    &alpha, db.p, CUDA_R_16BF, k, n*k, dx.p, CUDA_R_16BF, groups*k, k,
                    &beta, dy.p, out_type, groups*n, n, groups, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        };
        for (int impl=0; impl<3; ++impl) {
            run(impl);
            if (impl == 2 && (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH)) {
                std::printf("K=%d N=%d M=%d BF16=%s\n", k,n,m,cublasGetStatusString(status));
                continue;
            }
            BLAS(status);
            for (int g=0; g<groups; ++g) for (int j : {0, n/2, n-1}) {
                int channel = g*n+j, row = (m-1)*groups+g, index = row*n+j;
                float actual;
                if (fp32) CUDA(cudaMemcpy(&actual, dy.p+index, 4, cudaMemcpyDeviceToHost));
                else {
                    __nv_bfloat16 value;
                    CUDA(cudaMemcpy(&value, reinterpret_cast<__nv_bfloat16*>(dy.p)+index, 2, cudaMemcpyDeviceToHost));
                    actual = __bfloat162float(value);
                }
                double ref = 0;
                for (int c=0; c<k; ++c) {
                    float weight = impl == 2 ? __bfloat162float(bf[channel*k+c])
                        : w[channel*packed_k+c] * scale[channel*ns+c/128];
                    ref += double(weight) * __bfloat162float(x[row*k+c]);
                }
                if (!(std::abs(actual-ref) <= (fp32 ? 1e-4 : .005)*std::abs(ref)+1e-4)) {
                    std::fprintf(stderr, "benchmark error K=%d N=%d M=%d impl=%d actual=%g ref=%g\n",
                                 k,n,m,impl,actual,ref);
                    std::exit(1);
                }
            }
        }
        auto ms = median_ms([&](int impl) {
            run(impl);
            if (impl == 2) BLAS(status);
        }, status == CUBLAS_STATUS_SUCCESS);
        size_t out_bytes = size_t(m)*groups*n*(fp32 ? 4 : 2);
        size_t w8_bytes = w.size()+4*scale.size()+2ull*m*groups*packed_k+out_bytes;
        size_t bf_bytes = 2*bf.size()+2ull*m*groups*k+out_bytes;
        std::printf("K=%d N=%d groups=%d packed_K=%d M=%d f32=%d layer_calls=%d", k,n,groups,packed_k,m,fp32,layer_calls);
        const char* names[] = {"old","new","bf16"};
        for (int i=0; i<3; ++i) {
            std::printf(" %s_us=%.3f %s_GBs=%.3f", names[i],ms[i]*1000,names[i],(i==2 ? bf_bytes : w8_bytes)/(ms[i]*1e6));
            if (layer_calls) backbone[cell][i] += 3.0 * layer_calls * ms[i];
        }
        std::puts("");
        ++cell;
    }
}

__global__ void fragment_gate_up(const __nv_bfloat16* x, const int8_t* wg, const float* sg,
        const int8_t* wu, const float* su, const float* gh, const float* uh,
        __nv_bfloat16* out, int k, int n, int rows, int, int bounded) {
    w8a16::tc_gate_up<FragmentMma>(x,wg,sg,wu,su,gh,uh,out,k,n,rows,bounded);
}

void gate_up_case(int k, int n, int rows, int group, bool bench, bool tc = false, bool model = false) {
    std::mt19937 rng(121);
    std::vector<__nv_bfloat16> x(rows*k);
    std::vector<int8_t> weights(2*n*k);
    std::vector<float> scales(2*n*(group ? k/group : 1)), pre(2*n*rows);
    for (auto& v : x) v = __float2bfloat16_rn((int(rng()%513)-256)/137.f);
    for (auto& v : weights) v = int(rng()%256)-128;
    for (auto& v : scales) v = (1+rng()%127)/8271.f;
    for (auto& v : pre) v = (int(rng()%257)-128)/37.f;
    Buffer<__nv_bfloat16> dx(x), g(rows*n), u(rows*n), act((rows+1)*n);
    Buffer<int8_t> dw(weights);
    Buffer<float> ds(scales), dp(pre);
    const auto* wg = dw.p; const auto* wu = dw.p + n*k;
    const auto* sg = ds.p; const auto* su = ds.p + scales.size()/2;
    for (bool residual : {false,true}) for (bool bounded : {false,true}) {
        if (bench && (residual != (n == 2560) || bounded == residual)) continue;
        auto launch_pair = [&](bool fused, int r, int m) {
            const float* gh = residual ? dp.p + r*n : nullptr;
            const float* uh = residual ? dp.p + rows*n + r*n : nullptr;
            auto* dest = act.p + r*n;
            if (fused) {
                auto kernel = m > 4 ? tf_w8a16_gate_up_silu_wide_kernel : tf_w8a16_gate_up_silu_kernel;
                if (tc) {
                    kernel = fragment_gate_up;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
                    if constexpr (built_with_mma()) if (!model) kernel = tf_w8a16_gate_up_silu_tc_kernel;
#endif
                }
                int cols = tc ? 32 : 8, tile = tc ? 16 : m > 4 ? 6 : 4;
                kernel<<<dim3((n+cols-1)/cols,(m+tile-1)/tile),tc ? 128 : 256>>>(
                    dx.p+r*k,wg,sg,wu,su,gh,uh,dest,k,n,m,group,bounded);
            } else {
                auto project = [&](const int8_t* w, const float* s, const float* h, __nv_bfloat16* y) {
                    if (tc) launch_tc(residual ? Add : Linear, dx.p+r*k,w,s,h,y,k,n,m,n,false,model);
                    else launch_scalar(residual ? Add : Linear, dx.p+r*k,w,s,h,y,k,n,m,group,n,false);
                };
                project(wg,sg,gh,g.p); project(wu,su,uh,u.p);
                tf_dfly_silu_mul_add_kernel<<<dim3((n+255)/256,m),256>>>(g.p,u.p,nullptr,nullptr,dest,n,0,bounded,0);
            }
        };
        std::vector<uint16_t> expected(rows*n), got((rows+1)*n);
        launch_pair(false,0,rows);
        CUDA(cudaMemcpy(expected.data(),act.p,expected.size()*2,cudaMemcpyDeviceToHost));
        // Poison before both launches: missing stores, missing rows and writes past the tail all fail.
        for (bool solo : {false,true}) {
            CUDA(cudaMemset(act.p,0xff,got.size()*2));
            if (solo) for (int r=0;r<rows;++r) launch_pair(true,r,1);
            else launch_pair(true,0,rows);
            CUDA(cudaMemcpy(got.data(),act.p,got.size()*2,cudaMemcpyDeviceToHost));
            if (!std::equal(expected.begin(),expected.end(),got.begin()) ||
                !std::all_of(got.begin()+rows*n,got.end(),[](uint16_t v){ return v==0xffff; })) {
                std::fprintf(stderr,"gate/up mismatch M=%d N=%d G=%d res=%d bounded=%d tc=%d solo=%d\n",
                             rows,n,group,residual,bounded,tc,solo);
                std::exit(1);
            }
        }
        if (bench) {
            const auto start = std::chrono::steady_clock::now();
            do {
                for (int i = 0; i < 10; ++i) {
                    launch_pair(false,0,rows);
                    launch_pair(true,0,rows);
                }
                CUDA(cudaDeviceSynchronize());
            } while (std::chrono::steady_clock::now() - start < std::chrono::milliseconds(500));
            auto ms = median_ms([&](int impl) { launch_pair(impl!=0,0,rows); },false);
            std::printf("gate/up K=%d N=%d M=%d unfused_us=%.3f fused_us=%.3f\n",k,n,rows,ms[0]*1000,ms[1]*1000);
        }
    }
}

void check_gate_up() {
    for (int group : {0,32,128}) for (int m : {1,2,3,4,5,6,12,24})
        gate_up_case(640,35,m,group,false);
    for (int n : {1152,2560}) for (int group : {32,128}) for (int m : {1,2,3,4,5,6})
        gate_up_case(5120,n,m,group,false);
    for (int m : {12,16,24,33}) {
        gate_up_case(640,35,m,128,false,true,true);
        if (native_mma()) gate_up_case(640,35,m,128,false,true,false);
    }
    std::puts("PASS gate/up vs separate projections and SiLU, BF16 bitwise exact, solo/batch and output guards");
}

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--gate-bench")) {
        for (int n : {2560,1152}) for (int m : {1,4}) gate_up_case(5120,n,m,128,true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--gate-check")) {
        check_gate_up();
        return 0;
    }
    if ((argc == 5 || argc == 6) && (!std::strcmp(argv[1], "--projection") || !std::strcmp(argv[1], "--projection-model"))) {
        projection(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), argc == 6 ? std::atoi(argv[5]) : 4,
                   !std::strcmp(argv[1], "--projection-model"));
        return 0;
    }
    cudaDeviceProp gpu;
    CUDA(cudaGetDeviceProperties(&gpu, 0));
    int active, wide_active;
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, tf_w8a16_linear_kernel, 256, 0));
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&wide_active, tf_w8a16_linear_wide_kernel, 256, 0));
    std::printf("%s sm_%d%d: narrow/wide %d/%d resident blocks per SM, %d maximum warps\n",
                gpu.name, gpu.major, gpu.minor, active, wide_active, gpu.maxThreadsPerMultiProcessor/32);
    for (auto op : {Linear,Add,Grouped}) for (int g : {0,32,128}) for (bool exact : {true,false}) {
        correctness(op, g, exact, 22);
        if (!g) correctness(op, g, exact, 22, 519);
        if (op == Add) {
            correctness(op, g, exact, 0);
            correctness(op, g, exact, 19);
        }
        if (op == Add) correctness(op, g, exact, 22, 640, true);
    }
    std::puts("PASS FP64 oracle (dyadic exact, FP32 max_abs <= 1e-4, cos >= .999999), BF16 rounding, "
              "and bitwise solo/batch M=1..30, all three scales and kernels");
    check_gate_up();
    check_fragments();
    for (bool model : {true,false}) {
        if (!model && !native_mma()) continue;
        float worst = 0;
        for (int n : {1,19,32,35}) {
            for (Op op : {Linear, Grouped}) worst = std::max(worst, tc_correctness(op, n, 0, model));
            for (int stride : {-1,0,n,n+3}) worst = std::max(worst, tc_correctness(Add, n, stride, model));
        }
        std::printf("PASS TC %s fragments, FP32 scalar max_abs=%.9g, BF16 rounding, six-row parity 0 ULP, tail guards\n",
                    model ? "model" : "native", worst);
    }
    if ((argc == 2 || argc == 3) && std::strcmp(argv[1], "--bench") == 0) {
        cudaLibrary_t previous = nullptr;
        if (argc == 3) CUDA(cudaLibraryLoadFromFile(&previous, argv[2], nullptr, nullptr, 0, nullptr, nullptr, 0));
        std::printf("scalar baseline=%s\n", previous ? argv[2] : "narrow/wide entries in this build");
        cublasHandle_t blas;
        BLAS(cublasCreate(&blas));
        double backbone[5][3] = {};
        // layer_calls counts only projections in Drafter.backbone on one TP2 rank.
        for (Shape shape : {Shape{5120,4096}, {5120,1024}, {5120,3072}, {5120,5120},
                {4096,5120,1,1,true}, {1536,5120}, {5120,576}, {576,5120}, {5120,128,4},
                {5120,1280,1,1}, {1280,16384,1,1}, {5120,512,1,1}, {4096,1024,4,1},
                {5120,1152,1,2}, {1152,5120,1,1,true}, {10240,2560}, {5120,2560}, {2560,5120,1,0,true}})
            benchmark(blas, previous, shape, backbone);
        const int rows[] = {1,4,6,12,24};
        for (int c=0; c<5; ++c)
            std::printf("three_layer_dense M=%d old_ms=%.4f new_ms=%.4f bf16_ms=%.4f\n",
                        rows[c], backbone[c][0], backbone[c][1], backbone[c][2]);
        BLAS(cublasDestroy(blas));
        if (previous) CUDA(cudaLibraryUnload(previous));
    }
}
