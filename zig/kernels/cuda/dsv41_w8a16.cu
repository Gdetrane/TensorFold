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

__device__ __forceinline__ uint32_t tail_word(const int8_t* row, int col, int k) {
    uint32_t word = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (col + i < k) word |= uint32_t(uint8_t(row[col+i])) << (8*i);
    return word;
}

__device__ __forceinline__ uint4 load_packet(const int8_t* row, int col, int k) {
    if ((uintptr_t(row) & 15) == 0 && col + 16 <= k)
        return __ldcs(reinterpret_cast<const uint4*>(row + col));
    return make_uint4(tail_word(row, col, k), tail_word(row, col+4, k),
                      tail_word(row, col+8, k), tail_word(row, col+12, k));
}

// One lane loads eight adjacent BF16 values. The two halves of each packet
// write to opposite banks (XOR 16), so a warp's 32 word stores are distinct.
// In the dot product all lanes read the same pair plane, also a permutation
// of the 32 banks. Four streams occupy exactly 4 * 256 words.
__host__ __device__ constexpr int activation_word(int stream, int pair, int packet) {
    return stream * (tile / 2) + pair * 32 + (packet ^ ((pair / 4) * 16));
}

__device__ __forceinline__ uint4 activation_half(const __nv_bfloat16* x, int left) {
    if ((uintptr_t(x) & 15) == 0 && left >= 8)
        return *reinterpret_cast<const uint4*>(x);
    auto pair = [&](int i) {
        uint32_t lo = i < left ? __bfloat16_as_ushort(x[i]) : 0;
        uint32_t hi = i + 1 < left ? __bfloat16_as_ushort(x[i + 1]) : 0;
        return lo | (hi << 16);
    };
    return make_uint4(pair(0), pair(2), pair(4), pair(6));
}

// Each warp computes two output channels. Stage one activation tile per CTA
// and reuse each weight for every stream in the tile. Keep each stream's
// FMA order and warp reduction identical for all M specializations.
template<int M, bool Add, int Groups>
__device__ __forceinline__ void project(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre_h, void* out, int k, int n, int rows,
        int group_size, int pre_stride, int out_f32, uint32_t* act) {
    const int lane = threadIdx.x % 32, channel = blockIdx.x * (2 * warps) + threadIdx.x / 32;
    const int first = blockIdx.y * 4, group = blockIdx.z;
    const int weight_row = group * n + channel;
    const int shift = group_size == 32 ? 5 : 7;
    const int scales_per_row = group_size ? (k >> shift) : 1;
    float total[2][M] = {};

    for (int base = 0; base < k; base += tile) {
        const int m_stage = threadIdx.x / 64;
        if (m_stage < M) {
            const int half = threadIdx.x % 2, packet = (threadIdx.x % 64) / 2;
            const int col = base + packet * 16 + half * 8;
            uint4 v = {};
            if (first + m_stage < rows && col < k)
                v = activation_half(x + ((first + m_stage) * Groups + group) * k + col, k - col);
            uint32_t* dst = act + activation_word(m_stage, half * 4, packet);
            dst[0] = v.x;
            dst[32] = v.y;
            dst[64] = v.z;
            dst[96] = v.w;
        }
        __syncthreads();
        const int col = base + lane * 16;
        if (channel < n && col < k) {
            uint4 packed[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int idx = weight_row + h * warps;
                packed[h] = make_uint4(0, 0, 0, 0);
                if (channel + h * warps < n) {
                    packed[h] = load_packet(w + (size_t)idx * k, col, k);
                }
            }
            float subtotal[2][M] = {};
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                float q0[2], q1[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint4 v = packed[h];
                    uint32_t word = p < 2 ? v.x : p < 4 ? v.y : p < 6 ? v.z : v.w;
                    word >>= 16 * (p % 2);
                    q0[h] = float(int8_t(word));
                    q1[h] = float(int8_t(word >> 8));
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    uint32_t pair = act[activation_word(m, p, lane)];
                    float a0 = __bfloat162float(__ushort_as_bfloat16(uint16_t(pair)));
                    float a1 = __bfloat162float(__ushort_as_bfloat16(uint16_t(pair >> 16)));
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        subtotal[h][m] = fmaf(q1[h], a1, fmaf(q0[h], a0, subtotal[h][m]));
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (channel + h * warps < n) {
                    int idx = weight_row + h * warps;
                    float sf = scale[idx * scales_per_row + (group_size ? col >> shift : 0)];
#pragma unroll
                    for (int m = 0; m < M; ++m)
                        total[h][m] = fmaf(subtotal[h][m], sf, total[h][m]);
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
                if (Add && pre_h) v = __fadd_rn(v, pre_h[(first + m) * pre_stride + c]);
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
    __shared__ __align__(16) uint32_t act[4 * tile / 2];
    if (rows - 4 * (int)blockIdx.y == 1)
        project<1, Add, Groups>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act);
    else if (rows - 4 * (int)blockIdx.y == 2)
        project<2, Add, Groups>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act);
    else
        project<4, Add, Groups>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act);
}
} // namespace w8a16

extern "C" __global__ void __launch_bounds__(256, 4) __local_maxnreg__(48)
tf_w8a16_linear_kernel(const __nv_bfloat16* x, const int8_t* w, const float* scale,
        void* out, int32_t k, int32_t n, int32_t rows, int32_t group_size, int32_t out_f32) {
    w8a16::linear<false, 1>(x, w, scale, nullptr, out, k, n, rows, group_size, 0, out_f32);
}

extern "C" __global__ void __launch_bounds__(256, 4) __local_maxnreg__(48)
tf_w8a16_linear_add_kernel(const __nv_bfloat16* x, const int8_t* w, const float* scale,
        const float* pre_h, void* out, int32_t k, int32_t n, int32_t rows, int32_t group_size,
        int32_t pre_stride, int32_t out_f32) {
    w8a16::linear<true, 1>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32);
}

extern "C" __global__ void __launch_bounds__(256, 4) __local_maxnreg__(48)
tf_w8a16_wo_a_strided_kernel(const __nv_bfloat16* x, const int8_t* w, const float* scale,
        void* out, int32_t k, int32_t n, int32_t rows, int32_t group_size, int32_t out_f32) {
    w8a16::linear<false, 4>(x, w, scale, nullptr, out, k, n, rows, group_size, 0, out_f32);
}
