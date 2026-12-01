// nvcc -O3 -std=c++17 -arch=sm_75 check_pfdense_v2.cu -o check_pfdense_v2
// check_pfdense_v2 V1.fatbin V2.fatbin
#include "pfdense_args.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace dsv41_pfd;

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(result));
        exit(1);
    }
}

template <typename T> struct Buffer {
    T *p;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { check(cudaFree(p)); }
};

// All bit strings are valid lane-packed trellises. check_lanes.py also checks
// checkpoint packing against dense3::unpack. Here each activation row differs.
__global__ void init_words(uint32_t *p, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        unsigned v = (i ^ 0x7db7639bu) * 0x21f0aaadu;
        p[i] = (v ^ (v >> 15)) * 0x735a2d97u;
    }
}
__global__ void init_half(half *p, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) p[i] = float(int((unsigned(i) * 2654435761u) >> 24) - 128) / 128.f;
}

template <typename T>
__global__ void compare(const T *v1, const T *v2, int rows, int n, int stride, unsigned *errors) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= (rows + 1) * stride) return;
    const bool guard = i >= rows * stride || i % stride >= n;
    // Different initial fills also catch a pair of kernels missing the same output.
    bool bad = guard ? (v1[i] != T(0xa5a5a5a5u) || v2[i] != T(0x5a5a5a5au)) : v1[i] != v2[i];
    if (bad) atomicAdd(errors, 1);
}

struct Kernel {
    cudaKernel_t fn;
    int bm, smem;

    Kernel(cudaLibrary_t lib, std::string symbol, int k2, int tile) {
        check(cudaLibraryGetKernel(&fn, lib, (symbol + std::to_string(k2)).c_str()));
        bm = tile == 1 ? 64 : 128;
        smem = tile == 0 ? 40960 + 768 * k2 : tile == 1 ? 16384 + 1024 * k2
                                                         : std::max(32768, 24576 + 768 * k2);
        if (smem > 48 * 1024) check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
    void run(Args a) const {
        void *params[] = {&a};
        check(cudaLaunchKernel(fn, (a.N / 128) * ((a.M + bm - 1) / bm), 256, params, smem, nullptr));
    }
};

static void shape(cudaLibrary_t legacy, cudaLibrary_t direct, int k, int n, int k2) {
    constexpr int max_rows = 2048;
    const int stride = n + 4, words = k * n * k2 / 64;
    Buffer<half> x(max_rows * k), sv(n);
    Buffer<uint32_t> trellis(words), out1((max_rows + 1) * stride), out2((max_rows + 1) * stride);
    Buffer<unsigned> errors(1);
    init_half<<<(max_rows * k + 255) / 256, 256>>>(x.p, max_rows * k);
    init_half<<<(n + 255) / 256, 256>>>(sv.p, n);
    init_words<<<(words + 255) / 256, 256>>>(trellis.p, words);
    const Kernel v1(legacy, "dsv41_pfdense_lanes_k", k2, 0);
    const bool narrow = n <= 1280;
    const Kernel v2(direct, narrow ? "dsv41_pfdense_narrow_k" : "dsv41_pfdense_wide_k", k2, narrow ? 1 : 2);
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (int rows : {128, 257, 512, 1025, 2048}) {
        for (int ty : {OUT_BF16, OUT_F32}) {
            Args a{x.p, trellis.p, 32 * k2, (k / 16) * 32 * k2, sv.p, nullptr, out1.p, stride, rows, k, n, 8, ty};
            Args b = a;
            b.out = out2.p;
            const int count = (rows + 1) * stride;
            size_t bytes = size_t(count) * (ty == OUT_F32 ? 4 : 2);
            check(cudaMemset(a.out, 0xa5, bytes));
            check(cudaMemset(b.out, 0x5a, bytes));
            check(cudaMemset(errors.p, 0, sizeof(unsigned)));
            v1.run(a);
            v2.run(b);
            if (ty == OUT_F32)
                compare<<<(count + 255) / 256, 256>>>(out1.p, out2.p, rows, n, stride, errors.p);
            else
                compare<<<(count + 255) / 256, 256>>>((uint16_t *)out1.p, (uint16_t *)out2.p, rows, n, stride, errors.p);
            unsigned bad;
            check(cudaMemcpy(&bad, errors.p, sizeof(bad), cudaMemcpyDeviceToHost));
            printf("M=%d K=%d N=%d K2=%d type=%d bit_mismatches=%u", rows, k, n, k2, ty, bad);
            if (bad) { puts(""); exit(1); }
            if (rows == max_rows && ty == OUT_BF16) {
                float ms[2][5];
                for (int i = 0; i < 5; ++i) {
                    for (int j = 0; j < 2; ++j) {
                        const int v = (i + j) % 2;
                        check(cudaEventRecord(start));
                        (v ? v2 : v1).run(v ? b : a);
                        check(cudaEventRecord(end));
                        check(cudaEventSynchronize(end));
                        check(cudaEventElapsedTime(&ms[v][i], start, end));
                    }
                }
                for (auto &samples : ms) std::sort(samples, samples + 5);
                printf(" v1_ms=%.3f v2_ms=%.3f speedup=%.3f", ms[0][2], ms[1][2], ms[0][2] / ms[1][2]);
            }
            puts("");
            fflush(stdout);
        }
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: check_pfdense_v2 V1.fatbin V2.fatbin\n"); return 2; }
    cudaLibrary_t images[2];
    for (int i = 0; i < 2; ++i)
        check(cudaLibraryLoadFromFile(&images[i], argv[i + 1], nullptr, nullptr, 0, nullptr, nullptr, 0));
    const int dims[][2] = {{5120, 512}, {4096, 1024}, {5120, 1280}, {4096, 5120}, {1280, 16384}};
    for (const auto &d : dims)
        for (int k2 : {6, 8, 10, 12, 16}) shape(images[0], images[1], d[0], d[1], k2);
    for (auto image : images) check(cudaLibraryUnload(image));
}
