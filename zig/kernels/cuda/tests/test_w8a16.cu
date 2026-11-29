// nvcc -O3 --ftz=false -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -arch=sm_75 test_w8a16.cu -lcublas -o /tmp/test_w8a16
#include "../dsv41_w8a16.cu"
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    for (int warp = 0; warp < 8; ++warp) {
        for (int pair = 0; pair < 8; ++pair) {
            uint32_t store_banks = 0, load_banks = 0;
            for (int lane = 0; lane < 32; ++lane) {
                int tid = warp * 32 + lane;
                int dst = w8a16::activation_word(tid / 64, (tid % 2) * 4, (tid % 64) / 2)
                        + (pair % 4) * 32;
                int src = w8a16::activation_word(warp / 2, pair, lane);
                if (dst >= 1024 || src >= 1024) return false;
                store_banks |= 1u << (dst % 32);
                load_banks |= 1u << (src % 32);
            }
            if (store_banks != UINT32_MAX || load_banks != UINT32_MAX) return false;
        }
    }
    return true;
}
static_assert(conflict_free_tile(), "each BF16 pair load/store must visit all 32 banks");

void launch(Op op, const __nv_bfloat16* x, const int8_t* w, const float* s, const float* pre,
            void* y, int k, int n, int m, int group, int stride, bool fp32) {
    dim3 grid((n + 15) / 16, (m + 3) / 4, op == Grouped ? 4 : 1);
    if (op == Grouped)
        tf_w8a16_wo_a_strided_kernel<<<grid,256>>>(x, w, s, y, k, n, m, group, fp32);
    else if (op == Add)
        tf_w8a16_linear_add_kernel<<<grid,256>>>(x, w, s, pre, y, k, n, m, group, stride, fp32);
    else
        tf_w8a16_linear_kernel<<<grid,256>>>(x, w, s, y, k, n, m, group, fp32);
}

// Dyadic inputs keep every partial representable in FP32. Non-dyadic scales
// exercise rounding against an independent host FP64 dot.
void correctness(Op op, int group, bool dyadic, int stride, int k = 640, bool null_pre = false) {
    constexpr int n = 19, rows = 24;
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
    Buffer<float> ds(s), dp(pre), out(rows*groups*n), solo(rows*groups*n);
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
            launch(op, dx.p+r*groups*k, dw.p, ds.p, null_pre ? nullptr : dp.p+r*stride,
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
            launch(op, dx.p, dw.p, ds.p, null_pre ? nullptr : dp.p, out.p, k, n, m, group, stride, fp32);
            std::vector<unsigned char> actual(m*groups*n*width);
            CUDA(cudaMemcpy(actual.data(), out.p, actual.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(one.data(), actual.data(), actual.size())) {
                std::fprintf(stderr, "batch mismatch op=%d group=%d M=%d f32=%d\n", op, group, m, fp32);
                std::exit(1);
            }
        }
    }
}

template<class W8, class BF16>
std::pair<float,float> median_ms(W8 w8, BF16 bf16, bool have_bf16) {
    cudaEvent_t start, end;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&end));
    auto time_batch = [&](auto work) {
        CUDA(cudaEventRecord(start));
        for (int i=0; i<10; ++i) work();
        CUDA(cudaEventRecord(end));
        CUDA(cudaEventSynchronize(end));
        float elapsed;
        CUDA(cudaEventElapsedTime(&elapsed, start, end));
        return elapsed/10;
    };
    for (int i=0; i<5; ++i) {
        w8();
        if (have_bf16) bf16();
    }
    // Adjacent samples share desktop clock and load conditions. Alternate
    // which kernel goes first so neither systematically follows the other.
    std::vector<float> w8_ms, bf16_ms;
    for (int i=0; i<11; ++i) {
        if (have_bf16 && i%2) bf16_ms.push_back(time_batch(bf16));
        w8_ms.push_back(time_batch(w8));
        if (have_bf16 && !(i%2)) bf16_ms.push_back(time_batch(bf16));
    }
    CUDA(cudaEventDestroy(end));
    CUDA(cudaEventDestroy(start));
    std::sort(w8_ms.begin(), w8_ms.end());
    std::sort(bf16_ms.begin(), bf16_ms.end());
    return {w8_ms[w8_ms.size()/2], have_bf16 ? bf16_ms[bf16_ms.size()/2] : 0.f};
}

// The Python test supplies four real fixture rows and a packed checkpoint
// projection on stdin and checks both output dtypes against PyTorch FP64.
template<class T> std::vector<T> read_vector(size_t count) {
    std::vector<T> data(count);
    if (std::fread(data.data(), sizeof(T), count, stdin) != count) std::exit(1);
    return data;
}

void projection(int n, int k, int group) {
    Buffer<__nv_bfloat16> x(read_vector<__nv_bfloat16>(4*k));
    Buffer<int8_t> w(read_vector<int8_t>(n*k));
    Buffer<float> s(read_vector<float>(n*(group ? k/group : 1))), y(4*n);
    for (bool fp32 : {true,false}) {
        launch(Linear, x.p, w.p, s.p, nullptr, y.p, k, n, 4, group, 0, fp32);
        size_t row_bytes = n * (fp32 ? sizeof(float) : sizeof(__nv_bfloat16));
        std::vector<unsigned char> bytes(4*row_bytes), solo(bytes.size());
        CUDA(cudaMemcpy(bytes.data(), y.p, bytes.size(), cudaMemcpyDeviceToHost));
        for (int r=0; r<4; ++r)
            launch(Linear, x.p+r*k, w.p, s.p, nullptr, (char*)y.p+r*row_bytes,
                   k, n, 1, group, 0, fp32);
        CUDA(cudaMemcpy(solo.data(), y.p, solo.size(), cudaMemcpyDeviceToHost));
        if (solo != bytes) {
            std::fprintf(stderr, "real projection solo/batch mismatch G=%d f32=%d\n", group, fp32);
            std::exit(1);
        }
        if (std::fwrite(bytes.data(), 1, bytes.size(), stdout) != bytes.size()) std::exit(1);
    }
}

void benchmark(cublasHandle_t blas, int n, int k, int group) {
    const int ns = group ? k/group : 1;
    std::mt19937 rng(23);
    std::vector<int8_t> w(n*k);
    std::vector<__nv_bfloat16> bf(n*k), x(24*k);
    std::vector<float> s(n*ns);
    for (auto& v : s) v = (1 + rng()%127)/32768.f;
    for (int i=0; i<n*k; ++i) {
        w[i] = int(rng()%255)-127;
        bf[i] = __float2bfloat16_rn(w[i] * s[(i/k)*ns+(group ? (i%k)/group : 0)]);
    }
    std::normal_distribution<float> normal;
    for (auto& v : x) v = __float2bfloat16_rn(normal(rng));
    Buffer<int8_t> dw(w);
    Buffer<__nv_bfloat16> db(bf), dx(x), dy(24*n);
    Buffer<float> ds(s);
    // Let the desktop GPU leave its idle clock state before timing short GEMVs.
    auto start = std::chrono::steady_clock::now();
    do {
        for (int i=0; i<32; ++i)
            launch(Linear, dx.p, dw.p, ds.p, nullptr, dy.p, k, n, 24, group, 0, false);
        CUDA(cudaDeviceSynchronize());
    } while (std::chrono::steady_clock::now() - start < std::chrono::seconds(1));
    for (int m : {1,4,6,24}) {
        auto w8 = [&] { launch(Linear, dx.p, dw.p, ds.p, nullptr, dy.p, k, n, m, group, 0, false); };
        float alpha=1, beta=0;
        auto gemm = [&] { return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
            &alpha, db.p, CUDA_R_16BF, k, dx.p, CUDA_R_16BF, k, &beta, dy.p, CUDA_R_16BF, n,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT); };
        auto check_sample = [&](bool bf16_weight) {
            for (int j : {0, n/2, n-1}) {
                __nv_bfloat16 actual;
                CUDA(cudaMemcpy(&actual, dy.p+(m-1)*n+j, sizeof(actual), cudaMemcpyDeviceToHost));
                double ref = 0;
                for (int c=0; c<k; ++c) {
                    float v = bf16_weight ? __bfloat162float(bf[j*k+c])
                                          : w[j*k+c] * s[j*ns+(group ? c/group : 0)];
                    ref += double(v) * __bfloat162float(x[(m-1)*k+c]);
                }
                if (!(std::abs(__bfloat162float(actual)-ref) <= 0.005*std::abs(ref)+1e-4)) {
                    std::fprintf(stderr, "benchmark reference mismatch N=%d K=%d M=%d BF16=%d\n", n,k,m,bf16_weight);
                    std::exit(1);
                }
            }
        };
        w8();
        check_sample(false);
        auto status = gemm();
        bool have_bf16 = status == CUBLAS_STATUS_SUCCESS;
        if (have_bf16) check_sample(true);
        else if (status != CUBLAS_STATUS_NOT_SUPPORTED && status != CUBLAS_STATUS_ARCH_MISMATCH)
            BLAS(status);
        auto [ms, bms] = median_ms(w8, [&] { BLAS(gemm()); }, have_bf16);
        size_t io = 2ull*m*(k+n);
        std::printf("N=%d K=%d M=%d G=%d W8_us=%.3f W8_GB/s=%.3f ", n,k,m,group,ms*1000,
                    (w.size()+4*s.size()+io)/(ms*1e6));
        if (have_bf16) {
            std::printf("BF16_us=%.3f BF16_GB/s=%.3f speedup=%.3f\n", bms*1000,
                        (2*bf.size()+io)/(bms*1e6), bms/ms);
        } else {
            std::printf("BF16=%s\n", cublasGetStatusString(status));
        }
    }
}

int main(int argc, char** argv) {
    if (argc == 5 && std::strcmp(argv[1], "--projection") == 0) {
        projection(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]));
        return 0;
    }
    cudaDeviceProp gpu;
    CUDA(cudaGetDeviceProperties(&gpu, 0));
    int active;
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, tf_w8a16_linear_kernel, 256, 0));
    std::printf("%s sm_%d%d: %d resident blocks/SM, %d/%d warps\n", gpu.name, gpu.major, gpu.minor,
                active, active*8, gpu.maxThreadsPerMultiProcessor/32);
    for (auto op : {Linear,Add,Grouped}) for (int g : {0,32,128}) for (bool exact : {true,false}) {
        correctness(op, g, exact, 22);
        if (!g) correctness(op, g, exact, 22, 519);
        if (op == Add) correctness(op, g, exact, 0);
        if (op == Add) correctness(op, g, exact, 22, 640, true);
    }
    std::puts("PASS FP64 oracle (dyadic exact, FP32 max_abs <= 1e-4, cos >= .999999), BF16 rounding, "
              "and bitwise solo/batch M=1..24, all three scales and kernels");
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        cublasHandle_t blas;
        BLAS(cublasCreate(&blas));
        for (auto shape : {std::pair{16384,1280}, {5120,4096}, {2560,10240}})
            benchmark(blas, shape.first, shape.second, 128);
        BLAS(cublasDestroy(blas));
    }
}
