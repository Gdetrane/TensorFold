// Scalar W8A16 entries use 256 threads, grid (ceil(n/16), ceil(rows/M), groups).
// M=4 for the original entries, M=12 for the wide entries (six-row tail).
// n and k are per group; wo_a uses 4 groups, the other entries use 1.
// x [rows,groups,k], w [groups,n,k], out [rows,groups,n]. Block scales
// require k divisible by group_size. pre_stride is in floats (0 broadcasts).
// TC entries require complete G128 groups and 16-byte aligned x/w. They use
// 128 threads, tiles of 32 columns by M rows, and (2*M+32)*128 shared bytes.
#include <cuda_bf16.h>
#include <cuda_pipeline_primitives.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace w8a16 {
constexpr int warps = 8;
constexpr int tile = 512;
// Back the few wide-tile accumulators that exceed 64 registers with shared
// memory. Turing fits four CTAs per SM with a 16 KiB tile.
#if __CUDA_ARCH__ >= 1200
constexpr int shared_sums = 12;
#else
constexpr int shared_sums = 4;
#endif

__device__ __forceinline__ float bf16_lo(uint32_t pair) {
    return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float bf16_hi(uint32_t pair) {
    return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ uint32_t tail_word(const int8_t* row, int col, int k) {
    uint32_t word = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (col + i < k) word |= uint32_t(uint8_t(row[col+i])) << (8*i);
    return word;
}

template<bool Cache>
__device__ __forceinline__ uint4 load_u4(const int8_t* ptr) {
    const auto* p = reinterpret_cast<const uint4*>(ptr);
    if constexpr (Cache) return __ldg(p);
    else return __ldcs(p);
}

template<bool Cache>
__device__ __forceinline__ uint4 load_packet(const int8_t* row, int col, int k) {
    if ((uintptr_t(row) & 15) == 0 && col + 16 <= k)
        return load_u4<Cache>(row + col);
    return make_uint4(tail_word(row, col, k), tail_word(row, col+4, k),
                      tail_word(row, col+8, k), tail_word(row, col+12, k));
}

// One lane loads eight adjacent BF16 values. The two halves of each packet
// write to opposite banks (XOR 16), so a warp's 32 word stores are distinct.
// In the dot product all lanes read the same pair plane, also a permutation
// of the 32 banks. Each stream occupies 256 words.
__host__ __device__ constexpr int activation_word(int stream, int pair, int packet) {
    return stream * (tile / 2) + pair * 32 + (packet ^ ((pair / 4) * 16));
}

__device__ __forceinline__ uint4 activation_half(const __nv_bfloat16* x, int left) {
    if ((uintptr_t(x) & 15) == 0 && left >= 8)
        return __ldg(reinterpret_cast<const uint4*>(x));
    auto pair = [&](int i) {
        uint32_t lo = i < left ? __bfloat16_as_ushort(x[i]) : 0;
        uint32_t hi = i + 1 < left ? __bfloat16_as_ushort(x[i + 1]) : 0;
        return lo | (hi << 16);
    };
    return make_uint4(pair(0), pair(2), pair(4), pair(6));
}

template<int Groups, bool Aligned16>
__device__ __forceinline__ void stage_row(const __nv_bfloat16* x, int first, int group,
        int k, int rows, int base, uint32_t* act, int m_stage) {
    const int half = threadIdx.x % 2, packet = (threadIdx.x % 64) / 2;
    const int col = base + packet * 16 + half * 8;
    uint4 v = {};
    if (first + m_stage < rows && col < k) {
        const __nv_bfloat16* ptr = x + ((first + m_stage) * Groups + group) * k + col;
        if constexpr (Aligned16) v = __ldg(reinterpret_cast<const uint4*>(ptr));
        else v = activation_half(ptr, k - col);
    }
    uint32_t* dst = act + activation_word(m_stage, half * 4, packet);
    dst[0] = v.x;
    dst[32] = v.y;
    dst[64] = v.z;
    dst[96] = v.w;
}

template<int M, int Groups, bool Aligned16>
__device__ __forceinline__ void stage_tile(const __nv_bfloat16* x, int first, int group,
        int k, int rows, int base, uint32_t* act) {
    const int m_stage = threadIdx.x / 64;
    if (m_stage < M) stage_row<Groups, Aligned16>(x, first, group, k, rows, base, act, m_stage);
#pragma unroll
    for (int offset = 4; offset < M; offset += 4)
        if (offset + m_stage < M) stage_row<Groups, Aligned16>(x, first, group, k, rows, base, act, offset + m_stage);
}

__device__ __forceinline__ void fma_word_pair(uint32_t v0, uint32_t v1, uint32_t pair,
        float& sub0, float& sub1) {
    const float a0 = bf16_lo(pair);
    const float a1 = bf16_hi(pair);
    sub0 = fmaf(float(int8_t(v0 >> 8)), a1, fmaf(float(int8_t(v0)), a0, sub0));
    sub1 = fmaf(float(int8_t(v1 >> 8)), a1, fmaf(float(int8_t(v1)), a0, sub1));
}

// Barrier-free, 1-step K-pipelined fast path for M=1 (x1 hidden_correction & eh_proj).
// Each warp runs independently with direct L1-cached uint4 loads of x[0] and zero CTA barriers.
template<bool Add, int Groups>
__device__ __forceinline__ void project_m1(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre_h, void* out, int k, int n, int rows,
        int group_size, int pre_stride, int out_f32) {
    const int lane = threadIdx.x % 32, channel = blockIdx.x * (2 * warps) + threadIdx.x / 32;
    if (channel >= n) return;
    const int first = blockIdx.y * 4, group = blockIdx.z;
    const int weight_row = group * n + channel;
    const bool has_h1 = (channel + warps) < n;
    const int shift = group_size == 32 ? 5 : 7;
    const int scales_per_row = group_size ? (k >> shift) : 1;
    const __nv_bfloat16* x_row = x + (size_t(first) * Groups + group) * k;
    const int8_t* w0 = w + size_t(weight_row) * k;
    const int8_t* w1 = has_h1 ? (w + size_t(weight_row + warps) * k) : w0;
    const float* s0 = scale + size_t(weight_row) * scales_per_row;
    const float* s1 = has_h1 ? (scale + size_t(weight_row + warps) * scales_per_row) : s0;

    float total0 = 0.f, total1 = 0.f;
    const bool aligned16 = (((uintptr_t(x) | uintptr_t(w)) & 15) == 0) && ((k & 15) == 0);
    int col = lane * 16;
    if (col < k) {
        if (aligned16) {
            uint4 cur_w0 = load_u4<false>(w0 + col);
            uint4 cur_w1 = has_h1 ? load_u4<false>(w1 + col) : make_uint4(0, 0, 0, 0);
            float cur_s0 = __ldg(s0 + (group_size ? (col >> shift) : 0));
            float cur_s1 = has_h1 ? __ldg(s1 + (group_size ? (col >> shift) : 0)) : 0.f;
            for (; col < k; ) {
                const int next_col = col + tile;
                uint4 nxt_w0 = {}, nxt_w1 = {};
                float nxt_s0 = 0.f, nxt_s1 = 0.f;
                if (next_col < k) {
                    nxt_w0 = load_u4<false>(w0 + next_col);
                    if (has_h1) nxt_w1 = load_u4<false>(w1 + next_col);
                    nxt_s0 = __ldg(s0 + (group_size ? (next_col >> shift) : 0));
                    if (has_h1) nxt_s1 = __ldg(s1 + (group_size ? (next_col >> shift) : 0));
                }
                const auto* xp = reinterpret_cast<const uint4*>(x_row + col);
                float sub0 = 0.f, sub1 = 0.f;
                {
                    const uint4 a = __ldg(xp);
                    fma_word_pair(cur_w0.x, cur_w1.x, a.x, sub0, sub1);
                    fma_word_pair(cur_w0.x >> 16, cur_w1.x >> 16, a.y, sub0, sub1);
                    fma_word_pair(cur_w0.y, cur_w1.y, a.z, sub0, sub1);
                    fma_word_pair(cur_w0.y >> 16, cur_w1.y >> 16, a.w, sub0, sub1);
                }
                {
                    const uint4 a = __ldg(xp + 1);
                    fma_word_pair(cur_w0.z, cur_w1.z, a.x, sub0, sub1);
                    fma_word_pair(cur_w0.z >> 16, cur_w1.z >> 16, a.y, sub0, sub1);
                    fma_word_pair(cur_w0.w, cur_w1.w, a.z, sub0, sub1);
                    fma_word_pair(cur_w0.w >> 16, cur_w1.w >> 16, a.w, sub0, sub1);
                }
                total0 = fmaf(sub0, cur_s0, total0);
                if (has_h1) total1 = fmaf(sub1, cur_s1, total1);
                col = next_col;
                cur_w0 = nxt_w0; cur_w1 = nxt_w1;
                cur_s0 = nxt_s0; cur_s1 = nxt_s1;
            }
        } else {
            for (; col < k; col += tile) {
                const uint4 cur_w0 = load_packet<false>(w0, col, k);
                const uint4 cur_w1 = has_h1 ? load_packet<false>(w1, col, k) : make_uint4(0, 0, 0, 0);
                const float cur_s0 = __ldg(s0 + (group_size ? (col >> shift) : 0));
                const float cur_s1 = has_h1 ? __ldg(s1 + (group_size ? (col >> shift) : 0)) : 0.f;
                const uint4 a0 = activation_half(x_row + col, k - col);
                const uint4 a1 = activation_half(x_row + col + 8, k - col - 8);
                float sub0 = 0.f, sub1 = 0.f;
                fma_word_pair(cur_w0.x, cur_w1.x, a0.x, sub0, sub1);
                fma_word_pair(cur_w0.x >> 16, cur_w1.x >> 16, a0.y, sub0, sub1);
                fma_word_pair(cur_w0.y, cur_w1.y, a0.z, sub0, sub1);
                fma_word_pair(cur_w0.y >> 16, cur_w1.y >> 16, a0.w, sub0, sub1);
                fma_word_pair(cur_w0.z, cur_w1.z, a1.x, sub0, sub1);
                fma_word_pair(cur_w0.z >> 16, cur_w1.z >> 16, a1.y, sub0, sub1);
                fma_word_pair(cur_w0.w, cur_w1.w, a1.z, sub0, sub1);
                fma_word_pair(cur_w0.w >> 16, cur_w1.w >> 16, a1.w, sub0, sub1);
                total0 = fmaf(sub0, cur_s0, total0);
                if (has_h1) total1 = fmaf(sub1, cur_s1, total1);
            }
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        total0 += __shfl_down_sync(0xffffffff, total0, d);
        total1 += __shfl_down_sync(0xffffffff, total1, d);
    }
    if (lane == 0 && first < rows) {
        auto store = [&](int c, float v) {
            if (Add && pre_h) v = __fadd_rn(v, pre_h[first * pre_stride + c]);
            int idx = (first * Groups + group) * n + c;
            if (out_f32) static_cast<float*>(out)[idx] = v;
            else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(v);
        };
        store(channel, total0);
        if (has_h1) store(channel + warps, total1);
    }
}

template<int M, bool CacheW, bool Aligned16, int SharedRows>
__device__ __forceinline__ void compute_smem_tile(const int8_t* w, const float* scale,
        const uint32_t* cur_act, int base, int lane, int channel, int weight_row,
        int k, int n, int group_size, int shift, int scales_per_row,
        float (&total)[2][M], volatile float* shared_total) {
    const int col = base + lane * 16;
    if (channel < n && col < k) {
        uint4 packed[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int idx = weight_row + h * warps;
            packed[h] = make_uint4(0, 0, 0, 0);
            if (channel + h * warps < n) {
                packed[h] = Aligned16 ? load_u4<CacheW>(w + (size_t)idx * k + col)
                                      : load_packet<CacheW>(w + (size_t)idx * k, col, k);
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
                uint32_t pair = cur_act[activation_word(m, p, lane)];
                float a0 = bf16_lo(pair);
                float a1 = bf16_hi(pair);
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
                for (int m = 0; m < M; ++m) {
                    if (h == 1 && m < SharedRows) {
                        volatile float& sum = shared_total[m * 256 + threadIdx.x];
                        sum = fmaf(subtotal[h][m], sf, sum);
                    } else total[h][m] = fmaf(subtotal[h][m], sf, total[h][m]);
                }
            }
        }
    }
}

// Each warp computes two output channels. Stage one activation tile per CTA
// (double-buffered when ActStride>0 to halve CTA barriers and overlap loads)
// and reuse each weight for every stream in the tile. Keep each stream's FMA
// order and warp reduction identical across all M specializations.
template<int M, bool Add, int Groups, bool CacheW, int ActStride, bool Aligned16>
__device__ __forceinline__ void project_smem(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre_h, void* out, int k, int n, int rows,
        int group_size, int pre_stride, int out_f32, uint32_t* act,
        volatile float* shared_total = nullptr) {
    const int lane = threadIdx.x % 32, channel = blockIdx.x * (2 * warps) + threadIdx.x / 32;
    const int first = blockIdx.y * (M <= 4 ? 4 : 12), group = blockIdx.z;
    const int weight_row = group * n + channel;
    const int shift = group_size == 32 ? 5 : 7;
    const int scales_per_row = group_size ? (k >> shift) : 1;
    float total[2][M] = {};

    constexpr bool DoubleBuf = ActStride > 0;
    constexpr int shared_rows = M == 12 ? shared_sums : 0;
#pragma unroll
    for (int m = 0; m < shared_rows; ++m) shared_total[m * 256 + threadIdx.x] = 0.f;

    if constexpr (DoubleBuf) {
        if (k > 0) stage_tile<M, Groups, Aligned16>(x, first, group, k, rows, 0, act);
#if __CUDA_ARCH__ >= 1200
        for (int base = 0; base < k; base += 2 * tile) {
            __syncthreads();
            compute_smem_tile<M, CacheW, Aligned16, shared_rows>(
                w, scale, act, base, lane, channel, weight_row, k, n, group_size, shift, scales_per_row, total, shared_total);
            if (base + tile < k) {
                stage_tile<M, Groups, Aligned16>(x, first, group, k, rows, base + tile, act + ActStride);
                __syncthreads();
                compute_smem_tile<M, CacheW, Aligned16, shared_rows>(
                    w, scale, act + ActStride, base + tile, lane, channel, weight_row, k, n, group_size, shift, scales_per_row, total, shared_total);
                if (base + 2 * tile < k)
                    stage_tile<M, Groups, Aligned16>(x, first, group, k, rows, base + 2 * tile, act);
            }
        }
#else
        int stage_off = 0;
        for (int base = 0; base < k; base += tile) {
            __syncthreads();
            compute_smem_tile<M, CacheW, Aligned16, shared_rows>(
                w, scale, act + stage_off, base, lane, channel, weight_row, k, n, group_size, shift, scales_per_row, total, shared_total);
            stage_off ^= ActStride;
            if (base + tile < k)
                stage_tile<M, Groups, Aligned16>(x, first, group, k, rows, base + tile, act + stage_off);
        }
#endif
    } else {
        for (int base = 0; base < k; base += tile) {
            stage_tile<M, Groups, Aligned16>(x, first, group, k, rows, base, act);
            __syncthreads();
            compute_smem_tile<M, CacheW, Aligned16, shared_rows>(
                w, scale, act, base, lane, channel, weight_row, k, n, group_size, shift, scales_per_row, total, shared_total);
            __syncthreads();
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        int c = channel + h * warps;
        if (c >= n) return;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = h == 1 && m < shared_rows ? float(shared_total[m * 256 + threadIdx.x]) : total[h][m];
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

template<int M, bool Add, int Groups, bool CacheW, int ActStride>
__device__ __forceinline__ void project(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre_h, void* out, int k, int n, int rows,
        int group_size, int pre_stride, int out_f32, uint32_t* act,
        volatile float* shared_total = nullptr) {
    if ((((uintptr_t(x) | uintptr_t(w)) & 15) == 0) && ((k & 15) == 0))
        project_smem<M, Add, Groups, CacheW, ActStride, true>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act, shared_total);
    else
        project_smem<M, Add, Groups, CacheW, ActStride, false>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act, shared_total);
}

template<bool Add, int Groups>
__device__ __forceinline__ void linear(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre_h, void* out, int k, int n, int rows,
        int group_size, int pre_stride, int out_f32) {
    __shared__ __align__(16) uint32_t act[2 * 4 * tile / 2];
    const int rem = rows - 4 * int(blockIdx.y);
    if (rem == 1)
        project_m1<Add, Groups>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32);
    else if (rem == 2)
        project<2, Add, Groups, false, 4 * tile / 2>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act);
    else if (rem == 3)
        project<3, Add, Groups, false, 4 * tile / 2>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act);
    else
        project<4, Add, Groups, false, 4 * tile / 2>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act);
}

template<bool Add, int Groups>
__device__ __forceinline__ void wide(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre_h, void* out, int k, int n, int rows,
        int group_size, int pre_stride, int out_f32) {
    __shared__ __align__(16) uint32_t act[12 * tile / 2];
    __shared__ float shared_total[shared_sums * 256];
    const int rem = rows - 12 * int(blockIdx.y);
    if (rem <= 5)
        project<5, Add, Groups, false, 6 * tile / 2>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act);
    else if (rem == 6)
        project<6, Add, Groups, false, 6 * tile / 2>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act);
    else
        project_smem<12, Add, Groups, true, 0, false>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act, shared_total);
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

extern "C" __global__ void __launch_bounds__(256, 4) __local_maxnreg__(64)
tf_w8a16_linear_wide_kernel(const __nv_bfloat16* x, const int8_t* w, const float* scale,
        void* out, int32_t k, int32_t n, int32_t rows, int32_t group_size, int32_t out_f32) {
    w8a16::wide<false, 1>(x, w, scale, nullptr, out, k, n, rows, group_size, 0, out_f32);
}

extern "C" __global__ void __launch_bounds__(256, 4) __local_maxnreg__(64)
tf_w8a16_linear_add_wide_kernel(const __nv_bfloat16* x, const int8_t* w, const float* scale,
        const float* pre_h, void* out, int32_t k, int32_t n, int32_t rows, int32_t group_size,
        int32_t pre_stride, int32_t out_f32) {
    w8a16::wide<true, 1>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32);
}

extern "C" __global__ void __launch_bounds__(256, 4) __local_maxnreg__(64)
tf_w8a16_wo_a_strided_wide_kernel(const __nv_bfloat16* x, const int8_t* w, const float* scale,
        void* out, int32_t k, int32_t n, int32_t rows, int32_t group_size, int32_t out_f32) {
    w8a16::wide<false, 4>(x, w, scale, nullptr, out, k, n, rows, group_size, 0, out_f32);
}

namespace w8a16 {
// Four warps cover 32 output columns. Each 16-byte copy stays contiguous in
// global memory. XOR the packet index with the low row bits so the eight
// rows of an MMA fragment land in distinct groups of four shared banks.
enum { tc_threads = 128, tc_cols = 32 };
__host__ __device__ constexpr int tc_word(int row, int word, int stride) {
    return row * stride + (word ^ ((row & 7) * 4));
}

__device__ __forceinline__ uint4 tc_a(const uint32_t* act, int m, int step, int lane) {
    // Each octet supplies the eight row addresses of one 8x8 quadrant,
    // in PTX A-register order: top left, bottom left, top right, bottom right.
    const auto* addr = act + tc_word(16 * m + lane % 16, step * 8 + (lane / 16) * 4, 64);
    uint4 a;
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
        : "r"(uint32_t(__cvta_generic_to_shared(addr))) : "memory");
    return a;
}

__device__ __forceinline__ uint32_t tc_b_pair(const uint32_t* weight, int channel, int step, int t, int half) {
    const int word = tc_word(channel, step * 4 + half * 2 + t / 2, 32);
    const uint32_t bytes = weight[word] >> ((t % 2) * 16);
    __nv_bfloat162 pair = __floats2bfloat162_rn(float(int8_t(bytes)), float(int8_t(bytes >> 8)));
    uint32_t packed;
    memcpy(&packed, &pair, sizeof(packed));
    return packed;
}

__device__ __forceinline__ void async_copy16(void* dst, const void* src, bool valid) {
    if (valid) __pipeline_memcpy_async(dst, src, 16);
    else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
}

template<int M, bool Add, int Groups, class Mma>
__device__ __forceinline__ void tc_project(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre, void* out, int k, int n, int rows,
        int pre_stride, int out_f32, uint32_t* stage1_buf) {
    extern __shared__ uint4 tc_shared[];
    uint32_t* stage0_buf = reinterpret_cast<uint32_t*>(tc_shared);
    const int lane = threadIdx.x % 32, quad = lane / 4, t = lane % 4;
    const int group = blockIdx.z, first = blockIdx.y * M, first_col = blockIdx.x * tc_cols;
    const int warp_col = (threadIdx.x / 32) * 8;
    const int col = first_col + warp_col + 2*t;
    const int num_tiles = k / 128;

    auto issue = [&](uint32_t* act, int base) {
        uint32_t* weight = act + M * 64;
#pragma unroll
        for (int i = threadIdx.x; i < M * 16; i += tc_threads) {
            const int r = i / 16, packet = i % 16;
            const bool valid = first + r < rows;
            const auto* src = valid ? x + (size_t(first + r) * Groups + group) * k + base + 8 * packet : x;
            async_copy16(act + tc_word(r, packet * 4, 64), src, valid);
        }
#pragma unroll
        for (int i = threadIdx.x; i < tc_cols * 8; i += tc_threads) {
            const int c = i / 8, packet = i % 8;
            const bool valid = first_col + c < n;
            const auto* src = valid ? w + (size_t(group) * n + first_col + c) * k + base + 16 * packet : w;
            async_copy16(weight + tc_word(c, packet * 4, 32), src, valid);
        }
        __pipeline_commit();
    };

    if (num_tiles > 0) issue(stage0_buf, 0);
    if (num_tiles > 1) issue(stage1_buf, 128);

    float total[M/16][4] = {};
    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        if (tile_idx + 1 < num_tiles) __pipeline_wait_prior(1);
        else __pipeline_wait_prior(0);
        __syncthreads();

        uint32_t* act = (tile_idx & 1) ? stage1_buf : stage0_buf;
        const uint32_t* weight = act + M * 64;
        float sf[2];
#pragma unroll
        for (int j = 0; j < 2; ++j)
            sf[j] = col + j < n ? __ldg(scale + (size_t(group) * n + col + j) * num_tiles + tile_idx) : 0.f;

        float acc[M/16][4] = {};
#pragma unroll 4
        for (int step = 0; step < 8; ++step) {
            const uint2 b = {tc_b_pair(weight, warp_col+quad, step, t, 0),
                             tc_b_pair(weight, warp_col+quad, step, t, 1)};
#pragma unroll
            for (int m = 0; m < M/16; ++m)
                Mma::apply(acc[m], tc_a(act, m, step, lane), b);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int m = 0; m < M/16; ++m) {
                total[m][j] = fmaf(acc[m][j], sf[j], total[m][j]);
                total[m][j+2] = fmaf(acc[m][j+2], sf[j], total[m][j+2]);
            }
        }
        if (tile_idx + 2 < num_tiles) {
            __syncthreads();
            issue(act, (tile_idx + 2) * 128);
        }
    }
#pragma unroll
    for (int m = 0; m < M/16; ++m) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = first + 16 * m + quad + (i / 2) * 8, c = col + i % 2;
            if (r < rows && c < n) {
                float v = total[m][i];
                if (Add && pre) v = __fadd_rn(v, pre[size_t(r) * pre_stride + c]);
                size_t idx = (size_t(r) * Groups + group) * n + c;
                if (out_f32) static_cast<float*>(out)[idx] = v;
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(v);
            }
        }
    }
}

template<bool Add, int Groups, class Mma>
__device__ __forceinline__ void tc(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre, void* out, int k, int n, int rows,
        int pre_stride, int out_f32) {
    __shared__ __align__(16) uint32_t stage1_buf[32 * 64 + tc_cols * 32];
    if (rows <= 16)
        tc_project<16, Add, Groups, Mma>(x, w, scale, pre, out, k, n, rows, pre_stride, out_f32, stage1_buf);
    else
        tc_project<32, Add, Groups, Mma>(x, w, scale, pre, out, k, n, rows, pre_stride, out_f32, stage1_buf);
}
} // namespace w8a16

// The driver only sees TC symbols in images with a native BF16 MMA.
#if __CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__)
namespace w8a16 {
struct NativeMma {
    __device__ static __forceinline__ void apply(float (&d)[4], uint4 a, uint2 b) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    }
};
} // namespace w8a16

extern "C" __global__ void __launch_bounds__(128, 4) __local_maxnreg__(64)
tf_w8a16_linear_tc_kernel(const __nv_bfloat16* x, const int8_t* w, const float* scale,
        void* out, int32_t k, int32_t n, int32_t rows, int32_t, int32_t out_f32) {
    w8a16::tc<false, 1, w8a16::NativeMma>(x, w, scale, nullptr, out, k, n, rows, 0, out_f32);
}

extern "C" __global__ void __launch_bounds__(128, 4) __local_maxnreg__(64)
tf_w8a16_linear_add_tc_kernel(const __nv_bfloat16* x, const int8_t* w, const float* scale,
        const float* pre, void* out, int32_t k, int32_t n, int32_t rows, int32_t,
        int32_t pre_stride, int32_t out_f32) {
    w8a16::tc<true, 1, w8a16::NativeMma>(x, w, scale, pre, out, k, n, rows, pre_stride, out_f32);
}

extern "C" __global__ void __launch_bounds__(128, 4) __local_maxnreg__(64)
tf_w8a16_wo_a_strided_tc_kernel(const __nv_bfloat16* x, const int8_t* w, const float* scale,
        void* out, int32_t k, int32_t n, int32_t rows, int32_t, int32_t out_f32) {
    w8a16::tc<false, 4, w8a16::NativeMma>(x, w, scale, nullptr, out, k, n, rows, 0, out_f32);
}
#endif

namespace w8a16 {
// Keep all three BF16 rounding points of the separate projections and silu_mul.
__device__ __forceinline__ void store_swiglu(float g, float u, const float* gate_h,
        const float* up_h, __nv_bfloat16* out, int i, int bounded) {
    if (gate_h) g = __fadd_rn(g, gate_h[i]);
    if (up_h) u = __fadd_rn(u, up_h[i]);
    g = __bfloat162float(__float2bfloat16_rn(g));
    u = __bfloat162float(__float2bfloat16_rn(u));
    if (bounded) {
        if (g > 10.f) g = 10.f;
        if (u > 10.f) u = 10.f;
        if (u < -10.f) u = -10.f;
    }
    float silu = g / (1.f + expf(-g));
    out[i] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(silu)) * u);
}

// Barrier-free, 1-step K-pipelined fast path for M=1 gate_up_silu.
__device__ __forceinline__ void gate_up_m1(const __nv_bfloat16* x, const int8_t* wg,
        const float* sg, const int8_t* wu, const float* su, const float* gate_h,
        const float* up_h, __nv_bfloat16* out, int k, int n, int rows, int group, int bounded) {
    const int lane = threadIdx.x % 32, c = blockIdx.x * warps + threadIdx.x / 32;
    if (c >= n) return;
    const int first = blockIdx.y * 4;
    const int shift = group == 32 ? 5 : 7, scales = group ? k >> shift : 1;
    const __nv_bfloat16* x_row = x + size_t(first) * k;
    const int8_t* wg_row = wg + size_t(c) * k;
    const int8_t* wu_row = wu + size_t(c) * k;
    const float* sg_row = sg + size_t(c) * scales;
    const float* su_row = su + size_t(c) * scales;
    const bool x_aligned = ((uintptr_t(x) & 15) == 0);

    float gate_sum = 0.f, up_sum = 0.f;
    int col = lane * 16;
    if (col < k) {
        uint4 cur_g = __ldcs(reinterpret_cast<const uint4*>(wg_row + col));
        uint4 cur_u = __ldcs(reinterpret_cast<const uint4*>(wu_row + col));
        float cur_sg = __ldg(sg_row + (group ? (col >> shift) : 0));
        float cur_su = __ldg(su_row + (group ? (col >> shift) : 0));
        for (; col < k; ) {
            const int next_col = col + tile;
            uint4 nxt_g = {}, nxt_u = {};
            float nxt_sg = 0.f, nxt_su = 0.f;
            if (next_col < k) {
                nxt_g = __ldcs(reinterpret_cast<const uint4*>(wg_row + next_col));
                nxt_u = __ldcs(reinterpret_cast<const uint4*>(wu_row + next_col));
                nxt_sg = __ldg(sg_row + (group ? (next_col >> shift) : 0));
                nxt_su = __ldg(su_row + (group ? (next_col >> shift) : 0));
            }
            uint4 a0, a1;
            if (x_aligned) {
                const auto* xp = reinterpret_cast<const uint4*>(x_row + col);
                a0 = __ldg(xp);
                a1 = __ldg(xp + 1);
            } else {
                a0 = activation_half(x_row + col, k - col);
                a1 = activation_half(x_row + col + 8, k - col - 8);
            }
            float dg = 0.f, du = 0.f;
            fma_word_pair(cur_g.x, cur_u.x, a0.x, dg, du);
            fma_word_pair(cur_g.x >> 16, cur_u.x >> 16, a0.y, dg, du);
            fma_word_pair(cur_g.y, cur_u.y, a0.z, dg, du);
            fma_word_pair(cur_g.y >> 16, cur_u.y >> 16, a0.w, dg, du);
            fma_word_pair(cur_g.z, cur_u.z, a1.x, dg, du);
            fma_word_pair(cur_g.z >> 16, cur_u.z >> 16, a1.y, dg, du);
            fma_word_pair(cur_g.w, cur_u.w, a1.z, dg, du);
            fma_word_pair(cur_g.w >> 16, cur_u.w >> 16, a1.w, dg, du);
            gate_sum = fmaf(dg, cur_sg, gate_sum);
            up_sum = fmaf(du, cur_su, up_sum);
            col = next_col;
            cur_g = nxt_g; cur_u = nxt_u;
            cur_sg = nxt_sg; cur_su = nxt_su;
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        gate_sum += __shfl_down_sync(~0u, gate_sum, d);
        up_sum += __shfl_down_sync(~0u, up_sum, d);
    }
    if (lane == 0 && first < rows)
        store_swiglu(gate_sum, up_sum, gate_h, up_h, out, first * n + c, bounded);
}

// A warp owns both projections of one channel with double-buffered shared
// activation staging (1 CTA barrier per 512-col tile) and hoisted scale loads.
template<int M, bool Aligned16>
__device__ __forceinline__ void gate_up_smem(const __nv_bfloat16* x, const int8_t* wg,
        const float* sg, const int8_t* wu, const float* su, const float* gate_h,
        const float* up_h, __nv_bfloat16* out, int k, int n, int rows, int group, int bounded,
        uint32_t* act0, uint32_t* act1) {
    const int lane = threadIdx.x % 32, c = blockIdx.x * warps + threadIdx.x / 32;
    const int first = blockIdx.y * (M <= 4 ? 4 : 6);
    const int shift = group == 32 ? 5 : 7, scales = group ? k >> shift : 1;
    float gates[M] = {}, ups[M] = {};

    if (k > 0) stage_tile<M, 1, Aligned16>(x, first, 0, k, rows, 0, act0);

    int stage = 0;
    for (int base = 0; base < k; base += tile) {
        __syncthreads();
        uint32_t* cur_act = stage == 0 ? act0 : act1;
        const int col = base + lane * 16;
        if (c < n && col < k) {
            const size_t at = size_t(c) * k + col;
            const uint4 g = __ldcs(reinterpret_cast<const uint4*>(wg + at));
            const uint4 u = __ldcs(reinterpret_cast<const uint4*>(wu + at));
            const int s_idx = c * scales + (group ? col >> shift : 0);
            const float sfg = __ldg(sg + s_idx);
            const float sfu = __ldg(su + s_idx);
            float dg[M] = {}, du[M] = {};
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t gw = (p < 2 ? g.x : p < 4 ? g.y : p < 6 ? g.z : g.w) >> (16 * (p % 2));
                const uint32_t uw = (p < 2 ? u.x : p < 4 ? u.y : p < 6 ? u.z : u.w) >> (16 * (p % 2));
                const float g0 = float(int8_t(gw)), g1 = float(int8_t(gw >> 8));
                const float u0 = float(int8_t(uw)), u1 = float(int8_t(uw >> 8));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint32_t pair = cur_act[activation_word(m, p, lane)];
                    const float a = bf16_lo(pair);
                    const float b = bf16_hi(pair);
                    dg[m] = fmaf(g1, b, fmaf(g0, a, dg[m]));
                    du[m] = fmaf(u1, b, fmaf(u0, a, du[m]));
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                gates[m] = fmaf(dg[m], sfg, gates[m]);
                ups[m] = fmaf(du[m], sfu, ups[m]);
            }
        }
        if (base + tile < k) {
            uint32_t* nxt_act = stage == 0 ? act1 : act0;
            stage_tile<M, 1, Aligned16>(x, first, 0, k, rows, base + tile, nxt_act);
        }
        stage ^= 1;
    }
    if (c >= n) return;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float g = gates[m], u = ups[m];
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            g += __shfl_down_sync(~0u, g, d);
            u += __shfl_down_sync(~0u, u, d);
        }
        if (lane == 0 && first + m < rows)
            store_swiglu(g, u, gate_h, up_h, out, (first + m) * n + c, bounded);
    }
}

template<int M>
__device__ __forceinline__ void gate_up(const __nv_bfloat16* x, const int8_t* wg,
        const float* sg, const int8_t* wu, const float* su, const float* gate_h,
        const float* up_h, __nv_bfloat16* out, int k, int n, int rows, int group, int bounded,
        uint32_t* act0, uint32_t* act1) {
    if ((uintptr_t(x) & 15) == 0)
        gate_up_smem<M, true>(x, wg, sg, wu, su, gate_h, up_h, out, k, n, rows, group, bounded, act0, act1);
    else
        gate_up_smem<M, false>(x, wg, sg, wu, su, gate_h, up_h, out, k, n, rows, group, bounded, act0, act1);
}

// Use the same ordered eight MMA instructions per G128 as tc_project, with
// 2-stage cp.async double buffering overlapping global loads and MMA compute.
template<class Mma>
__device__ __forceinline__ void tc_gate_up(const __nv_bfloat16* x, const int8_t* wg,
        const float* sg, const int8_t* wu, const float* su, const float* gate_h,
        const float* up_h, __nv_bfloat16* out, int k, int n, int rows, int bounded) {
    __shared__ __align__(16) uint32_t act[2][16 * 64], weights[2][2][tc_cols * 32];
    const int lane = threadIdx.x % 32, t = lane % 4, quad = lane / 4;
    const int first = blockIdx.y * 16, first_col = blockIdx.x * tc_cols;
    const int warp_col = (threadIdx.x / 32) * 8, col = first_col + warp_col + 2*t;
    const int num_tiles = k / 128;

    auto issue = [&](int stage, int base) {
#pragma unroll
        for (int i = threadIdx.x; i < 256; i += tc_threads) {
            const int r = i / 16, p = i % 16;
            const bool valid_x = first + r < rows;
            const auto* src_x = valid_x ? x + size_t(first+r)*k + base + p*8 : x;
            async_copy16(act[stage] + tc_word(r, p*4, 64), src_x, valid_x);
            const int c = i / 8, packet = i % 8;
            const bool valid_w = first_col + c < n;
            const size_t at = valid_w ? size_t(first_col+c)*k + base + packet*16 : 0;
            const int dst = tc_word(c, packet*4, 32);
            async_copy16(weights[stage][0] + dst, wg + at, valid_w);
            async_copy16(weights[stage][1] + dst, wu + at, valid_w);
        }
        __pipeline_commit();
    };

    if (num_tiles > 0) issue(0, 0);
    if (num_tiles > 1) issue(1, 128);

    float total[2][4] = {};
    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        if (tile_idx + 1 < num_tiles) __pipeline_wait_prior(1);
        else __pipeline_wait_prior(0);
        __syncthreads();

        const int s = tile_idx & 1;
        float sfg[2], sfu[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (col + j < n) {
                const int idx = (col + j) * num_tiles + tile_idx;
                sfg[j] = __ldg(sg + idx);
                sfu[j] = __ldg(su + idx);
            } else {
                sfg[j] = 0.f;
                sfu[j] = 0.f;
            }
        }
        float acc[2][4] = {};
#pragma unroll 4
        for (int step = 0; step < 8; ++step) {
            auto a = tc_a(act[s], 0, step, lane);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint2 b = {tc_b_pair(weights[s][h], warp_col+quad, step, t, 0),
                           tc_b_pair(weights[s][h], warp_col+quad, step, t, 1)};
                Mma::apply(acc[h], a, b);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            total[0][j] = fmaf(acc[0][j], sfg[j], total[0][j]);
            total[0][j+2] = fmaf(acc[0][j+2], sfg[j], total[0][j+2]);
            total[1][j] = fmaf(acc[1][j], sfu[j], total[1][j]);
            total[1][j+2] = fmaf(acc[1][j+2], sfu[j], total[1][j+2]);
        }
        if (tile_idx + 2 < num_tiles) {
            __syncthreads();
            issue(s, (tile_idx + 2) * 128);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = first + quad + (i/2)*8, c = col + i%2;
        if (r < rows && c < n)
            store_swiglu(total[0][i], total[1][i], gate_h, up_h, out, r*n+c, bounded);
    }
}
} // namespace w8a16

extern "C" __global__ void __launch_bounds__(256, 4) __local_maxnreg__(48)
tf_w8a16_gate_up_silu_kernel(const __nv_bfloat16* x, const int8_t* wg, const float* sg,
        const int8_t* wu, const float* su, const float* gate_h, const float* up_h,
        __nv_bfloat16* out, int k, int n, int rows, int group, int bounded) {
    __shared__ __align__(16) uint32_t act[2][4 * w8a16::tile / 2];
    const int rem = rows - 4 * int(blockIdx.y);
    if (rem == 1)
        w8a16::gate_up_m1(x,wg,sg,wu,su,gate_h,up_h,out,k,n,rows,group,bounded);
    else if (rem == 2)
        w8a16::gate_up<2>(x,wg,sg,wu,su,gate_h,up_h,out,k,n,rows,group,bounded,act[0],act[1]);
    else if (rem == 3)
        w8a16::gate_up<3>(x,wg,sg,wu,su,gate_h,up_h,out,k,n,rows,group,bounded,act[0],act[1]);
    else
        w8a16::gate_up<4>(x,wg,sg,wu,su,gate_h,up_h,out,k,n,rows,group,bounded,act[0],act[1]);
}

extern "C" __global__ void __launch_bounds__(256, 4) __local_maxnreg__(64)
tf_w8a16_gate_up_silu_wide_kernel(const __nv_bfloat16* x, const int8_t* wg, const float* sg,
        const int8_t* wu, const float* su, const float* gate_h, const float* up_h,
        __nv_bfloat16* out, int k, int n, int rows, int group, int bounded) {
    __shared__ __align__(16) uint32_t act[2][6 * w8a16::tile / 2];
    const int rem = rows - 6 * int(blockIdx.y);
    if (rem <= 5)
        w8a16::gate_up<5>(x,wg,sg,wu,su,gate_h,up_h,out,k,n,rows,group,bounded,act[0],act[1]);
    else
        w8a16::gate_up<6>(x,wg,sg,wu,su,gate_h,up_h,out,k,n,rows,group,bounded,act[0],act[1]);
}

#if __CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__)
extern "C" __global__ void __launch_bounds__(128, 4) __local_maxnreg__(64)
tf_w8a16_gate_up_silu_tc_kernel(const __nv_bfloat16* x, const int8_t* wg, const float* sg,
        const int8_t* wu, const float* su, const float* gate_h, const float* up_h,
        __nv_bfloat16* out, int k, int n, int rows, int, int bounded) {
    w8a16::tc_gate_up<w8a16::NativeMma>(x,wg,sg,wu,su,gate_h,up_h,out,k,n,rows,bounded);
}
#endif
