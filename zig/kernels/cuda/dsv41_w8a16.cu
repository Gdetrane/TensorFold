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
constexpr int resident_blocks = 3;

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

// Align each 16-value BF16 packet to a common binary point. With 20 bits of
// magnitude, 16 signed INT8 products sum to less than 2^31. The aligned
// integer has unit 2^(peak - 146): BF16's unit is 2^(exponent - 134)
// and the largest mantissa shifts left 12 bits. Mark any value that would
// lose a bit so its original BF16 contribution can be added separately.
template<int M>
__device__ __forceinline__ void stage(float x, int col, int m, int* act, int* powers) {
    unsigned bits = __float_as_uint(x);
    int biased = (bits >> 23) & 255;
    int exponent = max(1, biased);
    int peak = exponent;
#pragma unroll
    for (int d = 8; d; d >>= 1) peak = max(peak, __shfl_xor_sync(0xffffffff, peak, d, 16));
    int mantissa = int((bits >> 16) & 127) + (biased ? 128 : 0);
    int shift = 12 - (peak - exponent);
    int rshift = min(max(-shift, 0), 8);
    bool discarded = (mantissa & ((1 << rshift) - 1)) != 0;
    unsigned slow = __ballot_sync(0xffffffff, discarded || biased == 255);
    int mask = (slow >> (threadIdx.x & 16)) & 0xffffu;
    int aligned = (mantissa << max(shift, 0)) >> rshift;
    int index = ((col / 16) * 17 + col % 16) * M + m;
    act[index] = (discarded || biased == 255) ? 0 : ((bits >> 31) ? -aligned : aligned);
    if (col % 16 == 0) powers[(col/16) * M + m] = (peak << 16) | mask;
}

__device__ __forceinline__ int code(uint4 v, int j) {
    uint32_t word = j < 4 ? v.x : j < 8 ? v.y : j < 12 ? v.z : v.w;
    return (int8_t)(word >> (8 * (j % 4)));
}

// Each warp reuses the same activations for two output channels. Stage one
// K tile per CTA, padding each 16-element packet for conflict-free warp reads.
template<int M, bool Add, int Groups>
__device__ __forceinline__ void project(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre_h, void* out, int k, int n, int rows,
        int group_size, int pre_stride, int out_f32, int* act, int* powers) {
    const int lane = threadIdx.x % 32, channel = blockIdx.x * (2 * warps) + threadIdx.x / 32;
    const int first = blockIdx.y * 4, group = blockIdx.z;
    const int weight_row = group * n + channel;
    const int shift = group_size == 32 ? 5 : 7;
    const int scales_per_row = group_size ? (k >> shift) : 1;
    double total[2][M] = {};

    for (int base = 0; base < k; base += tile) {
        for (int i = threadIdx.x; i < M * tile; i += warps * 32) {
            int m = i / tile, col = i % tile;
            float v = 0;
            if (first + m < rows && base + col < k)
                v = __bfloat162float(x[((first + m) * Groups + group) * k + base + col]);
            stage<M>(v, col, m, act, powers);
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
            int partial[2][M] = {};
#pragma unroll
            for (int j = 0; j < 16; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int q = code(packed[h], j);
#pragma unroll
                    for (int m = 0; m < M; ++m)
                        partial[h][m] += q * act[(lane*17+j)*M+m];
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                int packet = powers[lane*M+m];
                double unit = __hiloint2double(((packet >> 16) - 146 + 1023) << 20, 0);
                double dot[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) dot[h] = partial[h][m] * unit;
                for (unsigned mask = packet & 0xffff; mask; mask &= mask-1) {
                    int j = __ffs(mask)-1;
                    double a = __bfloat162float(x[((first+m)*Groups+group)*k + col+j]);
#pragma unroll
                    for (int h = 0; h < 2; ++h) dot[h] = fma(a, double(code(packed[h], j)), dot[h]);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) total[h][m] = fma(dot[h], double(scales[h]), total[h][m]);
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
            double v = total[h][m];
#pragma unroll
            for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
            if (lane == 0 && first + m < rows) {
                if (Add) v += double(pre_h[(first + m) * pre_stride + c]);
                int idx = ((first + m) * Groups + group) * n + c;
                if (out_f32) static_cast<float*>(out)[idx] = v;
                else static_cast<__nv_bfloat16*>(out)[idx] = __double2bfloat16(v);
            }
        }
    }
}

template<bool Add, int Groups>
__device__ __forceinline__ void linear(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre_h, void* out, int k, int n, int rows,
        int group_size, int pre_stride, int out_f32) {
    __shared__ __align__(16) int act[4 * 32 * 17];
    __shared__ int powers[4 * 32];
    if (rows - 4 * (int)blockIdx.y == 1)
        project<1, Add, Groups>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act, powers);
    else if (rows - 4 * (int)blockIdx.y == 2)
        project<2, Add, Groups>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act, powers);
    else
        project<4, Add, Groups>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act, powers);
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
