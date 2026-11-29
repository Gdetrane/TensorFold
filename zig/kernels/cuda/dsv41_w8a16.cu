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

__device__ __forceinline__ uint32_t tail_word(const int8_t* row, int col, int k) {
    uint32_t word = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (col + i < k) word |= uint32_t(uint8_t(row[col+i])) << (8*i);
    return word;
}

template<bool Cache>
__device__ __forceinline__ uint4 load_packet(const int8_t* row, int col, int k) {
    if ((uintptr_t(row) & 15) == 0 && col + 16 <= k) {
        const auto* ptr = reinterpret_cast<const uint4*>(row + col);
        if constexpr (Cache) return __ldg(ptr);
        else return __ldcs(ptr);
    }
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
        return *reinterpret_cast<const uint4*>(x);
    auto pair = [&](int i) {
        uint32_t lo = i < left ? __bfloat16_as_ushort(x[i]) : 0;
        uint32_t hi = i + 1 < left ? __bfloat16_as_ushort(x[i + 1]) : 0;
        return lo | (hi << 16);
    };
    return make_uint4(pair(0), pair(2), pair(4), pair(6));
}

template<int Groups>
__device__ __forceinline__ void stage_row(const __nv_bfloat16* x, int first, int group,
        int k, int rows, int base, uint32_t* act, int m_stage) {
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

// Each warp computes two output channels. Stage one activation tile per CTA
// and reuse each weight for every stream in the tile. Keep each stream's
// FMA order and warp reduction identical for all M specializations.
template<int M, bool Add, int Groups>
__device__ __forceinline__ void project(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre_h, void* out, int k, int n, int rows,
        int group_size, int pre_stride, int out_f32, uint32_t* act,
        volatile float* shared_total = nullptr) {
    const int lane = threadIdx.x % 32, channel = blockIdx.x * (2 * warps) + threadIdx.x / 32;
    const int first = blockIdx.y * (M <= 4 ? 4 : 12), group = blockIdx.z;
    const int weight_row = group * n + channel;
    const int shift = group_size == 32 ? 5 : 7;
    const int scales_per_row = group_size ? (k >> shift) : 1;
    float total[2][M] = {};

    // Each lane owns its sums. A warp accesses 32 consecutive banks.
    constexpr int shared_rows = M == 12 ? shared_sums : 0;
#pragma unroll
    for (int m = 0; m < shared_rows; ++m) shared_total[m * 256 + threadIdx.x] = 0.f;

    for (int base = 0; base < k; base += tile) {
        const int m_stage = threadIdx.x / 64;
        if (m_stage < M) stage_row<Groups>(x, first, group, k, rows, base, act, m_stage);
#pragma unroll
        for (int offset = 4; offset < M; offset += 4)
            if (offset + m_stage < M) stage_row<Groups>(x, first, group, k, rows, base, act, offset + m_stage);
        __syncthreads();
        const int col = base + lane * 16;
        if (channel < n && col < k) {
            uint4 packed[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int idx = weight_row + h * warps;
                packed[h] = make_uint4(0, 0, 0, 0);
                if (channel + h * warps < n) {
                    packed[h] = load_packet<(M > 4)>(w + (size_t)idx * k, col, k);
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
                    for (int m = 0; m < M; ++m) {
                        if (h == 1 && m < shared_rows) {
                            volatile float& sum = shared_total[m * 256 + threadIdx.x];
                            sum = fmaf(subtotal[h][m], sf, sum);
                        } else total[h][m] = fmaf(subtotal[h][m], sf, total[h][m]);
                    }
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

template<bool Add, int Groups>
__device__ __forceinline__ void wide(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre_h, void* out, int k, int n, int rows,
        int group_size, int pre_stride, int out_f32) {
    __shared__ __align__(16) uint32_t act[12 * tile / 2];
    __shared__ float shared_total[shared_sums * 256];
    if (rows - 12 * int(blockIdx.y) <= 6)
        project<6, Add, Groups>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act);
    else
        project<12, Add, Groups>(x, w, scale, pre_h, out, k, n, rows, group_size, pre_stride, out_f32, act, shared_total);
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

template<int M, bool Add, int Groups, class Mma>
__device__ __forceinline__ void tc_project(const __nv_bfloat16* x, const int8_t* w,
        const float* scale, const float* pre, void* out, int k, int n, int rows,
        int pre_stride, int out_f32) {
    extern __shared__ uint4 tc_shared[];
    auto* act = reinterpret_cast<uint32_t*>(tc_shared);
    auto* weight = act + M * 64;
    const int lane = threadIdx.x % 32, quad = lane / 4, t = lane % 4;
    const int group = blockIdx.z, first = blockIdx.y * M, first_col = blockIdx.x * tc_cols;
    const int warp_col = (threadIdx.x / 32) * 8;
    const int col = first_col + warp_col + 2*t;
    float total[M/16][4] = {};
    for (int base = 0; base < k; base += 128) {
#pragma unroll
        for (int i = threadIdx.x; i < M * 16; i += tc_threads) {
            int r = i / 16, packet = i % 16;
            bool valid = first + r < rows;
            const auto* src = valid ? x + (size_t(first + r) * Groups + group) * k + base + 8 * packet : x;
            __pipeline_memcpy_async(act + tc_word(r, packet * 4, 64), src, 16, valid ? 0 : 16);
        }
#pragma unroll
        for (int i = threadIdx.x; i < tc_cols * 8; i += tc_threads) {
            int c = i / 8, packet = i % 8;
            bool valid = first_col + c < n;
            const auto* src = valid ? w + (size_t(group) * n + first_col + c) * k + base + 16 * packet : w;
            __pipeline_memcpy_async(weight + tc_word(c, packet * 4, 32), src, 16, valid ? 0 : 16);
        }
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();

        float acc[M/16][4] = {};
#pragma unroll 4
        for (int step = 0; step < 8; ++step) {
            // B is column-major. Each lane takes a pair at K=2*t and
            // another at K=8+2*t in the same output channel.
            const uint2 b = {tc_b_pair(weight, warp_col+quad, step, t, 0),
                             tc_b_pair(weight, warp_col+quad, step, t, 1)};
#pragma unroll
            for (int m = 0; m < M/16; ++m)
                Mma::apply(acc[m], tc_a(act, m, step, lane), b);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float sf = col + j < n ? scale[(size_t(group) * n + col + j) * (k / 128) + base / 128] : 0.f;
#pragma unroll
            for (int m = 0; m < M/16; ++m) {
                total[m][j] = fmaf(acc[m][j], sf, total[m][j]);
                total[m][j+2] = fmaf(acc[m][j+2], sf, total[m][j+2]);
            }
        }
        __syncthreads();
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
    if (rows <= 16)
        tc_project<16, Add, Groups, Mma>(x, w, scale, pre, out, k, n, rows, pre_stride, out_f32);
    else
        tc_project<32, Add, Groups, Mma>(x, w, scale, pre, out, k, n, rows, pre_stride, out_f32);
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

// A warp owns both projections of one channel. Aligned packets of 16 INT8s
// and the 512-element subtotal boundaries match project()'s lane assignment.
template<int M>
__device__ __forceinline__ void gate_up(const __nv_bfloat16* x, const int8_t* wg,
        const float* sg, const int8_t* wu, const float* su, const float* gate_h,
        const float* up_h, __nv_bfloat16* out, int k, int n, int rows, int group, int bounded,
        uint32_t* act) {
    const int lane = threadIdx.x % 32, c = blockIdx.x * warps + threadIdx.x / 32;
    const int first = blockIdx.y * M;
    const int shift = group == 32 ? 5 : 7, scales = group ? k >> shift : 1;
    float gates[M] = {}, ups[M] = {};
    for (int base = 0; base < k; base += tile) {
#pragma unroll
        for (int offset = 0; offset < M; offset += 4) {
            int m = offset + threadIdx.x / 64;
            if (m < M) stage_row<1>(x, first, 0, k, rows, base, act, m);
        }
        __syncthreads();
        int col = base + lane * 16;
        if (c < n && col < k) {
            size_t at = size_t(c) * k + col;
            uint4 g = __ldcs(reinterpret_cast<const uint4*>(wg + at));
            uint4 u = __ldcs(reinterpret_cast<const uint4*>(wu + at));
            float dg[M] = {}, du[M] = {};
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t gw = (p < 2 ? g.x : p < 4 ? g.y : p < 6 ? g.z : g.w) >> (16 * (p % 2));
                uint32_t uw = (p < 2 ? u.x : p < 4 ? u.y : p < 6 ? u.z : u.w) >> (16 * (p % 2));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    uint32_t pair = act[activation_word(m, p, lane)];
                    float a = __bfloat162float(__ushort_as_bfloat16(uint16_t(pair)));
                    float b = __bfloat162float(__ushort_as_bfloat16(uint16_t(pair >> 16)));
                    dg[m] = fmaf(float(int8_t(gw >> 8)), b, fmaf(float(int8_t(gw)), a, dg[m]));
                    du[m] = fmaf(float(int8_t(uw >> 8)), b, fmaf(float(int8_t(uw)), a, du[m]));
                }
            }
            int scale = c * scales + (group ? col >> shift : 0);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                gates[m] = fmaf(dg[m], sg[scale], gates[m]);
                ups[m] = fmaf(du[m], su[scale], ups[m]);
            }
        }
        __syncthreads();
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

// Use the same ordered eight MMA instructions per G128 as tc_project. A
// 16-row tile suffices even for M=24: no partial sum crosses a row tile.
template<class Mma>
__device__ __forceinline__ void tc_gate_up(const __nv_bfloat16* x, const int8_t* wg,
        const float* sg, const int8_t* wu, const float* su, const float* gate_h,
        const float* up_h, __nv_bfloat16* out, int k, int n, int rows, int bounded) {
    __shared__ __align__(16) uint32_t act[16 * 64], weights[2][tc_cols * 32];
    int lane = threadIdx.x % 32, t = lane % 4, quad = lane / 4;
    int first = blockIdx.y * 16, first_col = blockIdx.x * tc_cols;
    int warp_col = (threadIdx.x / 32) * 8, col = first_col + warp_col + 2*t;
    float total[2][4] = {};
    for (int base = 0; base < k; base += 128) {
#pragma unroll
        for (int i = threadIdx.x; i < 256; i += tc_threads) {
            int r = i / 16, p = i % 16;
            bool valid = first + r < rows;
            const auto* src = valid ? x + size_t(first+r)*k + base + p*8 : x;
            __pipeline_memcpy_async(act + tc_word(r,p*4,64), src, 16, valid ? 0 : 16);
            int c = i / 8, packet = i % 8;
            valid = first_col + c < n;
            size_t at = valid ? size_t(first_col+c)*k + base + packet*16 : 0;
            int dst = tc_word(c,packet*4,32);
            __pipeline_memcpy_async(weights[0]+dst, wg+at, 16, valid ? 0 : 16);
            __pipeline_memcpy_async(weights[1]+dst, wu+at, 16, valid ? 0 : 16);
        }
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();
        float acc[2][4] = {};
#pragma unroll 4
        for (int step = 0; step < 8; ++step) {
            auto a = tc_a(act, 0, step, lane);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint2 b = {tc_b_pair(weights[h], warp_col+quad, step, t, 0),
                           tc_b_pair(weights[h], warp_col+quad, step, t, 1)};
                Mma::apply(acc[h], a, b);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (col+j < n) {
                int i = (col+j) * (k/128) + base/128;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float scale = h ? su[i] : sg[i];
                    total[h][j] = fmaf(acc[h][j], scale, total[h][j]);
                    total[h][j+2] = fmaf(acc[h][j+2], scale, total[h][j+2]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = first + quad + (i/2)*8, c = col + i%2;
        if (r < rows && c < n)
            store_swiglu(total[0][i], total[1][i], gate_h, up_h, out, r*n+c, bounded);
    }
}
} // namespace w8a16

extern "C" __global__ void __launch_bounds__(256)
tf_w8a16_gate_up_silu_kernel(const __nv_bfloat16* x, const int8_t* wg, const float* sg,
        const int8_t* wu, const float* su, const float* gate_h, const float* up_h,
        __nv_bfloat16* out, int k, int n, int rows, int group, int bounded) {
    __shared__ __align__(16) uint32_t act[4 * w8a16::tile / 2];
    if (rows == 1)
        w8a16::gate_up<1>(x,wg,sg,wu,su,gate_h,up_h,out,k,n,rows,group,bounded,act);
    else if (rows == 2)
        w8a16::gate_up<2>(x,wg,sg,wu,su,gate_h,up_h,out,k,n,rows,group,bounded,act);
    else
        w8a16::gate_up<4>(x,wg,sg,wu,su,gate_h,up_h,out,k,n,rows,group,bounded,act);
}

extern "C" __global__ void __launch_bounds__(256)
tf_w8a16_gate_up_silu_wide_kernel(const __nv_bfloat16* x, const int8_t* wg, const float* sg,
        const int8_t* wu, const float* su, const float* gate_h, const float* up_h,
        __nv_bfloat16* out, int k, int n, int rows, int group, int bounded) {
    __shared__ __align__(16) uint32_t act[6 * w8a16::tile / 2];
    w8a16::gate_up<6>(x,wg,sg,wu,su,gate_h,up_h,out,k,n,rows,group,bounded,act);
}

#if __CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__)
extern "C" __global__ void __launch_bounds__(128)
tf_w8a16_gate_up_silu_tc_kernel(const __nv_bfloat16* x, const int8_t* wg, const float* sg,
        const int8_t* wu, const float* su, const float* gate_h, const float* up_h,
        __nv_bfloat16* out, int k, int n, int rows, int, int bounded) {
    w8a16::tc_gate_up<w8a16::NativeMma>(x,wg,sg,wu,su,gate_h,up_h,out,k,n,rows,bounded);
}
#endif
