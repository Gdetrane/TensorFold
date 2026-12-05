#pragma once
#include "pfdense_args.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace dsv41_pfd;

namespace pfdense_check {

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

} // namespace pfdense_check
