// Device-only differential against the shipping add2 kernel and the kit gate.
// Arguments: candidate.fatbin ops.fatbin oracle.cubin [all|quick|san|bench].
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define RT(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); exit(1); } } while (0)
#define DR(call) do { CUresult e = (call); if (e != CUDA_SUCCESS) { const char *why; \
    cuGetErrorString(e, &why); fprintf(stderr, "%s: %s\n", #call, why); exit(1); } } while (0)

constexpr int D = 5120, width = 5 * D, hidden = 4 * D;
constexpr int block = 256;
template<class T> T* device(size_t count) {
    T* p;
    RT(cudaMalloc(&p, count * sizeof(T)));
    return p;
}

__device__ uint32_t mix(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352d;
    x = (x ^ (x >> 15)) * 0x846ca68b;
    return x ^ (x >> 16);
}

__device__ float sample(uint32_t x) {
    return float(int(mix(x) & 0x1ffff) - 65536) * 0x1p-15f;
}

__global__ void init(float* a, float* b, __nv_bfloat16* h, float* w, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int row = i / width, col = i % width;
    // Repeat projection rows across distant positions, with row-dependent residuals.
    const int key = (row % 257) * width + col;
    const float p = sample(key);
    a[i] = p;
    b[i] = (row % 5 == 0) ? -p + sample(key + 433) * 0x1p-12f : sample(key + 17);
    if (row % 19 == 0) { // BF16 midpoints, ties to odd and even high words
        a[i] = __uint_as_float(0x3f800000u | ((col & 31) << 16));
        b[i] = (col & 63) ? 0x1p-8f : -a[i];
    }
    if (i < hidden) w[i] = sample(i + 73) * 3.f;
    if (col < hidden) {
        const float noise = sample(i + 27);
        const float q = sample(col + 73) * 3.f;
        const float residual = (row % 3 == 0 ? q : -q) * (a[i] + b[i]) + noise * 0.125f;
        h[row * hidden + col] = __float2bfloat16_rn(row % 71 == 0 ? 0.f : residual);
    }
}

__global__ void compare(const unsigned short* reference, const unsigned short* result, int n,
                        unsigned long long* mismatches) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && (reference[i] != result[i] || (reference[i] & 0x7f80) == 0x7f80)) {
        if (atomicAdd(mismatches, 1ULL) == 0)
            printf("first failure i=%d ref=0x%x got=0x%x\n", i, reference[i], result[i]);
    }
}

CUfunction load(const char* path, const char* symbol) {
    CUmodule mod;
    CUfunction fn;
    DR(cuModuleLoad(&mod, path));
    DR(cuModuleGetFunction(&fn, mod, symbol));
    return fn;
}

template<class Launch> float time_ms(Launch launch) {
    cudaEvent_t begin, end;
    RT(cudaEventCreate(&begin)); RT(cudaEventCreate(&end));
    RT(cudaEventRecord(begin));
    for (int i = 0; i < 10; ++i) launch();
    RT(cudaEventRecord(end)); RT(cudaEventSynchronize(end));
    float ms;
    RT(cudaEventElapsedTime(&ms, begin, end));
    RT(cudaEventDestroy(begin)); RT(cudaEventDestroy(end));
    return ms / 10;
}

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const bool all = !strcmp(argv[4], "all"), san = !strcmp(argv[4], "san");
    const bool bench = !strcmp(argv[4], "bench");
    if (!all && !san && !bench && strcmp(argv[4], "quick")) return 2;
    RT(cudaSetDevice(0));
    const auto candidate = load(argv[1], "dsv41_engram_pf");
    const auto add = load(argv[2], "tf_ds_add2_bf16_kernel");
    const auto oracle = load(argv[3], "_engram_gate");
    const int rows = san ? 129 : 2048;
    auto a = device<float>(rows * width), b = device<float>(rows * width);
    auto h = device<__nv_bfloat16>(rows * hidden), kv = device<__nv_bfloat16>(rows * width);
    auto ref = device<unsigned short>(rows * hidden), out = device<unsigned short>(rows * hidden);
    auto w = device<float>(hidden);
    auto errors = device<unsigned long long>(1);
    RT(cudaMemset(errors, 0, sizeof(unsigned long long)));
    init<<<(rows * width + block - 1) / block, block>>>(a, b, h, w, rows);
    RT(cudaGetLastError());
    float eps = 1.e-20f;
    CUdeviceptr unused = 0;
    uint64_t count = uint64_t(rows) * width;
    void* sum_args[] = {&a, &b, &kv, &count};
    void* gate_args[] = {&h, &kv, &w, &ref, &eps, &unused, &unused};
    void* fused_args[] = {&a, &b, &h, &w, &out, &eps};
    auto baseline = [&] {
        const unsigned sum_blocks = min(65535ULL, (unsigned long long)((count + block - 1) / block));
        DR(cuLaunchKernel(add, sum_blocks, 1, 1, block, 1, 1, 0, nullptr, sum_args, nullptr));
        DR(cuLaunchKernel(oracle, rows, 4, 1, 128, 1, 1, 16, nullptr, gate_args, nullptr));
    };
    auto fused = [&](int n) {
        DR(cuLaunchKernel(candidate, n, 1, 1, 512, 1, 1, 0, nullptr, fused_args, nullptr));
    };
    baseline();
    uint64_t compared = 0;
    for (int n = 1; n <= rows; ++n) {
        if (!all && n != 1 && n != 127 && n != 128 && n != 129 && n != 2047 && n != rows) continue;
        fused(n);
        compare<<<(n * hidden + block - 1) / block, block>>>(ref, out, n * hidden, errors);
        RT(cudaGetLastError());
        compared += uint64_t(n) * hidden;
    }
    unsigned long long mismatch_count;
    RT(cudaMemcpy(&mismatch_count, errors, sizeof(mismatch_count), cudaMemcpyDeviceToHost));
    printf("M<=%d compared=%llu mismatches=%llu\n", rows, (unsigned long long)compared, mismatch_count);
    if (mismatch_count) return 1;
    printf("max_abs=0 RMSE=0 rel_L2=0 cosine=1\n");
    if (bench) {
        for (int i = 0; i < 12; ++i) { baseline(); fused(rows); }
        RT(cudaDeviceSynchronize());
        for (int pass = 0; pass < 6; ++pass) {
            float base, opt;
            auto opt_launch = [&]{ fused(rows); };
            if (pass % 2) { opt = time_ms(opt_launch); base = time_ms(baseline); }
            else { base = time_ms(baseline); opt = time_ms(opt_launch); }
            printf("M=%d baseline_ms=%.4f fused_ms=%.4f\n", rows, base, opt);
        }
    }
    RT(cudaDeviceReset());
    return 0;
}
