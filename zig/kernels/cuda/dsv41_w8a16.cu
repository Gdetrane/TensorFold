// DFly2 W8A16. Launch 256 threads, grid (ceil(n/16), ceil(rows/4), groups).
// n and k are per group; wo_a uses 4 groups, the other entries use 1.
// x [rows,groups,k], w [groups,n,k], out [rows,groups,n]. Block scales
// require k divisible by group_size. pre_stride is in floats (0 broadcasts).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace w8a16 {
constexpr int warps = 8;
constexpr int tile = 512;
#if __CUDA_ARCH__ >= 1200
constexpr int resident_blocks = 6;
#else
constexpr int resident_blocks = 4;
#endif

__device__ __forceinline__ uint32_t tail_word(const int8_t* row, int col, int k) {
    uint32_t word = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (col + i < k) word |= uint32_t(uint8_t(row[col+i])) << (8*i);
    return word;
}

__device__ __forceinline__ uint4 load_packet(const int8_t* row, int col, int k) {
    if ((uintptr_t(row) & 15) == 0 && col + 16 <= k)
        return *reinterpret_cast<const uint4*>(row + col);
    return make_uint4(tail_word(row, col, k), tail_word(row, col+4, k),
                      tail_word(row, col+8, k), tail_word(row, col+12, k));
}

// Each warp computes two output channels. Stage one activation tile per CTA
// and reuse each weight for every stream in the tile. Keep each stream's
// FMA order and warp reduction identical for all M specializations.
template<int M, bool Add, int Groups>
__device__ __forceinline__ void project(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre_h, void* out, int k, int n, int rows,
        int group_size, int pre_stride, int out_f32, float* act) {
    const int lane = threadIdx.x % 32, channel = blockIdx.x * (2 * warps) + threadIdx.x / 32;
    const int first = blockIdx.y * 4, group = blockIdx.z;
    const int weight_row = group * n + channel;
    const int shift = group_size == 32 ? 5 : 7;
    const int scales_per_row = group_size ? (k >> shift) : 1;
    float total[2][M] = {};

    for (int base = 0; base < k; base += tile) {
        for (int i = threadIdx.x; i < M * tile; i += warps * 32) {
            int m = i / tile, col = i % tile;
            float v = 0;
            if (first + m < rows && base + col < k)
                v = __bfloat162float(x[((first + m) * Groups + group) * k + base + col]);
            act[m * 32 * 17 + (col / 16) * 17 + col % 16] = v;
        }
        __syncthreads();
        const int col = base + lane * 16;
        if (channel < n && col < k) {
            uint4 packed[2];
            float scales[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int idx = weight_row + h * warps;
                packed[h] = make_uint4(0, 0, 0, 0);
                scales[h] = 1.f;
                if (channel + h * warps < n) {
                    packed[h] = load_packet(w + (size_t)idx * k, col, k);
                    scales[h] = scale[idx * scales_per_row + (group_size ? col >> shift : 0)];
                }
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint4 v = packed[h];
                    uint32_t word = j < 4 ? v.x : j < 8 ? v.y : j < 12 ? v.z : v.w;
                    float weight = float((int8_t)(word >> (8 * (j % 4)))) * scales[h];
#pragma unroll
                    for (int m = 0; m < M; ++m)
                        total[h][m] = fmaf(weight, act[m * 32 * 17 + lane * 17 + j], total[h][m]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        int c = channel + h * warps;
        if (c >= n) return;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = total[h][m];
#pragma unroll
            for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
            if (lane == 0 && first + m < rows) {
                if (Add) v = __fadd_rn(v, pre_h[(first + m) * pre_stride + c]);
                int idx = ((first + m) * Groups + group) * n + c;
                if (out_f32) static_cast<float*>(out)[idx] = v;
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(v);
            }
        }
    }
}

template<bool Add, int Groups>
__device__ __forceinline__ void linear(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre_h, void* out, int k, int n, int rows,
        int group_size, int pre_stride, int out_f32) {
    __shared__ __align__(16) float act[4 * 32 * 17];
    if (rows - 4 * (int)blockIdx.y == 1)
        project<1, Add, Groups>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act);
    else if (rows - 4 * (int)blockIdx.y == 2)
        project<2, Add, Groups>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act);
    else
        project<4, Add, Groups>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act);
}
} // namespace w8a16

extern "C" __global__ void __launch_bounds__(256, w8a16::resident_blocks)
tf_w8a16_linear_kernel(const __nv_bfloat16* x, const int8_t* w, const float* scale,
        void* out, int32_t k, int32_t n, int32_t rows, int32_t group_size, int32_t out_f32) {
    w8a16::linear<false, 1>(x, w, scale, nullptr, out, k, n, rows, group_size, 0, out_f32);
}

extern "C" __global__ void __launch_bounds__(256, w8a16::resident_blocks)
tf_w8a16_linear_add_kernel(const __nv_bfloat16* x, const int8_t* w, const float* scale,
        const float* pre_h, void* out, int32_t k, int32_t n, int32_t rows, int32_t group_size,
        int32_t pre_stride, int32_t out_f32) {
    w8a16::linear<true, 1>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32);
}

extern "C" __global__ void __launch_bounds__(256, w8a16::resident_blocks)
tf_w8a16_wo_a_strided_kernel(const __nv_bfloat16* x, const int8_t* w, const float* scale,
        void* out, int32_t k, int32_t n, int32_t rows, int32_t group_size, int32_t out_f32) {
    w8a16::linear<false, 4>(x, w, scale, nullptr, out, k, n, rows, group_size, 0, out_f32);
}
