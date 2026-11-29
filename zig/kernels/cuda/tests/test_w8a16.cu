// Pass --bench previous.cubin to compare an independently built baseline on the same inputs.
// nvcc -O3 --ftz=false -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -arch=sm_75 test_w8a16.cu -lcublas -o /tmp/test_w8a16
#include "../dsv41_w8a16.cu"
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

void launch(Op op, const __nv_bfloat16* x, const int8_t* w, const float* s, const float* pre,
            void* y, int k, int n, int m, int group, int stride, bool fp32, bool legacy = false) {
    const bool wide = m > 4 && !legacy;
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
            CUDA(cudaMemset(out.p, 0xff, (m+1)*groups*n*width));
            launch(op, dx.p, dw.p, ds.p, null_pre ? nullptr : dp.p, out.p, k, n, m, group, stride, fp32);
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

void projection(int n, int k, int group, int rows) {
    Buffer<__nv_bfloat16> x(read_vector<__nv_bfloat16>(rows*k));
    Buffer<int8_t> w(read_vector<int8_t>(n*k));
    Buffer<float> s(read_vector<float>(n*(group ? k/group : 1))), y(rows*n);
    for (bool fp32 : {true,false}) {
        launch(Linear, x.p, w.p, s.p, nullptr, y.p, k, n, rows, group, 0, fp32);
        size_t row_bytes = n * (fp32 ? sizeof(float) : sizeof(__nv_bfloat16));
        std::vector<unsigned char> bytes(rows*row_bytes), solo(bytes.size());
        CUDA(cudaMemcpy(bytes.data(), y.p, bytes.size(), cudaMemcpyDeviceToHost));
        for (int r=0; r<rows; ++r)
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

struct Shape {
    int k, n, groups = 1, layer_calls = 0;
    bool out_f32 = false;
};

void benchmark(cublasHandle_t blas, cudaLibrary_t previous, Shape shape, double (&backbone)[5][3]) {
    const auto [k, n, groups, layer_calls, fp32] = shape;
    // G128 files contain complete scale groups. Pad only the W8 operands for K=576.
    const int ns = (k+127)/128, packed_k = ns*128;
    cudaKernel_t baseline = nullptr;
    if (previous) CUDA(cudaLibraryGetKernel(&baseline, previous, groups == 1
        ? "tf_w8a16_linear_kernel" : "tf_w8a16_wo_a_strided_kernel"));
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
                CUDA(cudaLaunchKernel(baseline, dim3((n+15)/16, (m+3)/4, groups), 256, args, 0, nullptr));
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

int main(int argc, char** argv) {
    if ((argc == 5 || argc == 6) && std::strcmp(argv[1], "--projection") == 0) {
        projection(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), argc == 6 ? std::atoi(argv[5]) : 4);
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
    if ((argc == 2 || argc == 3) && std::strcmp(argv[1], "--bench") == 0) {
        cudaLibrary_t previous = nullptr;
        if (argc == 3) CUDA(cudaLibraryLoadFromFile(&previous, argv[2], nullptr, nullptr, 0, nullptr, nullptr, 0));
        std::printf("baseline=%s\n", previous ? argv[2] : "four-row entries in this build");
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
