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

// Dyadic inputs keep the exact dot and every partial representable in FP32.
// Non-dyadic scales separately stress 0-ULP invariance across launch geometries.
void correctness(Op op, int group, bool dyadic, int stride, int k = 640) {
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
        if (op == Add) sum += pre[r*stride+j];
        reference[(r*groups+g)*n+j] = sum;
    }
    for (bool fp32 : {false,true}) {
        size_t width = fp32 ? 4 : 2;
        for (int r=0; r<rows; ++r)
            launch(op, dx.p+r*groups*k, dw.p, ds.p, dp.p+r*stride,
                   (char*)solo.p+r*groups*n*width, k, n, 1, group, stride, fp32);
        std::vector<unsigned char> one(reference.size()*width);
        CUDA(cudaMemcpy(one.data(), solo.p, one.size(), cudaMemcpyDeviceToHost));
        for (int m=1; m<=rows; ++m) {
            launch(op, dx.p, dw.p, ds.p, dp.p, out.p, k, n, m, group, stride, fp32);
            std::vector<unsigned char> actual(m*groups*n*width);
            CUDA(cudaMemcpy(actual.data(), out.p, actual.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(one.data(), actual.data(), actual.size())) {
                std::fprintf(stderr, "batch mismatch op=%d group=%d M=%d f32=%d\n", op, group, m, fp32);
                std::exit(1);
            }
            for (int i=0; i<m*groups*n; ++i) {
                float gold = reference[i];
                __nv_bfloat16 rounded = __double2bfloat16(reference[i]);
                const void* expected = fp32 ? (void*)&gold : (void*)&rounded;
                if (std::memcmp(actual.data()+i*width, expected, width)) {
                    std::fprintf(stderr, "FP64 mismatch op=%d group=%d M=%d idx=%d f32=%d\n", op, group, m, i, fp32);
                    std::exit(1);
                }
            }
        }
    }
}

template<class F> float median_ms(F work) {
    cudaEvent_t start, end;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&end));
    for (int i=0; i<5; ++i) work();
    std::vector<float> times;
    for (int sample=0; sample<11; ++sample) {
        CUDA(cudaEventRecord(start));
        for (int i=0; i<10; ++i) work();
        CUDA(cudaEventRecord(end));
        CUDA(cudaEventSynchronize(end));
        float elapsed;
        CUDA(cudaEventElapsedTime(&elapsed, start, end));
        times.push_back(elapsed/10);
    }
    std::sort(times.begin(), times.end());
    CUDA(cudaEventDestroy(end));
    CUDA(cudaEventDestroy(start));
    return times[times.size()/2];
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
        std::vector<unsigned char> bytes(4*n*(fp32 ? 4 : 2));
        CUDA(cudaMemcpy(bytes.data(), y.p, bytes.size(), cudaMemcpyDeviceToHost));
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
        float ms = median_ms(w8);
        check_sample(false);
        size_t io = 2ull*m*(k+n);
        std::printf("N=%d K=%d M=%d G=%d W8_us=%.3f W8_GB/s=%.3f ", n,k,m,group,ms*1000,
                    (w.size()+4*s.size()+io)/(ms*1e6));
        auto status = gemm();
        if (status == CUBLAS_STATUS_SUCCESS) {
            float bms = median_ms([&] { BLAS(gemm()); });
            check_sample(true);
            std::printf("BF16_us=%.3f BF16_GB/s=%.3f speedup=%.3f\n", bms*1000,
                        (2*bf.size()+io)/(bms*1e6), bms/ms);
        } else if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH) {
            std::printf("BF16=%s\n", cublasGetStatusString(status));
        } else {
            BLAS(status);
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
    }
    std::puts("PASS rounded FP64 reference and bitwise solo/batch, M=1..24, F32/BF16, all three scales and kernels");
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        cublasHandle_t blas;
        BLAS(cublasCreate(&blas));
        for (auto shape : {std::pair{16384,1280}, {5120,4096}, {2560,10240}})
            benchmark(blas, shape.first, shape.second, 128);
        BLAS(cublasDestroy(blas));
    }
}
