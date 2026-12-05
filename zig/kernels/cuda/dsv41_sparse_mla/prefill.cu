// One CTA owns 16 heads of one query. Eight warps cover (2 depth halves x 4 key groups)
// for QK, then eight disjoint 64-column slices for PV. The gathered K tile serves both.
#include "../qmm_frag.cuh"
#include <cuda_fp8.h>

namespace {

using u16 = uint16_t;
using u32 = uint32_t;
constexpr unsigned mask = 0xffffffffu;
constexpr int dim = 512, heads = 32, window = 128, picks = 512;

struct Tile {
    uint4 keys[32][dim / 8];
    // QK reads all queries. Between QK and PV, the first eight query heads lend
    // their memory to softmax. Each thread retains just two uint4s to restore them.
    union {
        uint4 lower[8][64];
        struct {
            float dot[2][16][32];
            alignas(16) u16 prob[16][32];
            float factor[16], inverse_sum[16];
        } softmax;
    };
    uint4 upper[8][64];
};

__device__ __forceinline__ uint4* vec(Tile& s, int row, int col8) { return &s.keys[row][col8 ^ (row & 7)]; }

__device__ __forceinline__ u16 bf16(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }

// On Turing the MMA operands are half. Inputs and probabilities still round to BF16 first.
__device__ __forceinline__ u16 operand(u16 x) {
#if __CUDA_ARCH__ >= 800
    return x;
#else
    return __half_as_ushort(__float2half_rn(__uint_as_float(u32(x) << 16)));
#endif
}

__device__ __forceinline__ uint4 operands(uint4 x) {
#if __CUDA_ARCH__ < 800
    auto half_pair = [](u32 p) { return operand(p) | (u32(operand(p >> 16)) << 16); };
    return make_uint4(half_pair(x.x), half_pair(x.y), half_pair(x.z), half_pair(x.w));
#else
    return x;
#endif
}

__device__ __forceinline__ u32 scales_pair(u16 s) {
    auto h = __nv_cvt_fp8x2_to_halfraw2(s, __NV_E4M3);
#if __CUDA_ARCH__ >= 800
    return bf16(__half2float(__ushort_as_half(h.x))) | (u32(bf16(__half2float(__ushort_as_half(h.y)))) << 16);
#else
    return h.x | (u32(h.y) << 16);
#endif
}

__device__ __forceinline__ u32 unpack_pair(uint8_t code, u32 scale) {
    // PRMT selects the BF16 high and low bytes for both E2M1 magnitudes in registers.
    u32 select = code & 0x77;
    u32 lo = __byte_perm(0xc0800000u, 0xc0804000u, select);
    u32 hi = __byte_perm(0x3f3f3f00u, 0x40404040u, select);
    u32 v = __byte_perm(lo, hi, 0x5140) | (u32(code & 8) << 12) | (u32(code & 128) << 24);
#if __CUDA_ARCH__ >= 800
    asm("mul.rn.bf16x2 %0,%0,%1;" : "+r"(v) : "r"(scale));
#else
    v = operand(v) | (u32(operand(v >> 16)) << 16);
    asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(v) : "r"(scale));
#endif
    return v; // E2M1 times E4M3 is exactly representable in both half and BF16.
}

__device__ __forceinline__ void expand8(Tile& s, int row, int col8, uint2 code, u32 scale) {
    u32 lo[4], hi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        u32 word = j < 2 ? code.x : code.y;
        word >>= (j % 2) * 16;
        u32 x = unpack_pair(word, scale), y = unpack_pair(word >> 8, scale);
        lo[j] = __byte_perm(x, y, 0x5410);
        hi[j] = __byte_perm(x, y, 0x7632);
    }
    *vec(s, row, col8) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    *vec(s, row, col8 + 32) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
}

__device__ __forceinline__ void mma(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
#if __CUDA_ARCH__ >= 800
    qmm_frag::mma(d, a, b0, b1);
#else
#pragma unroll
    for (int half = 0; half < 2; ++half)
        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[2 * half]), "r"(a[2 * half + 1]), "r"(half ? b1 : b0));
#endif
}

__device__ __forceinline__ void load_trans(u32 (&v)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                 : "r"(qmm_frag::smem(p)));
}

#if __CUDA_ARCH__ == 750
constexpr int min_blocks = 1; // The local GPU has 64 KiB of shared memory per SM.
#else
constexpr int min_blocks = 2;
#endif
} // namespace

extern "C" __global__ __launch_bounds__(256, min_blocks) void dsv41_sparse_mla_pf(
    const u16* __restrict__ q, const u16* __restrict__ win, const int64_t* wlo,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, const int64_t* __restrict__ idx,
    const int64_t* pos, const float* sink, u16* __restrict__ out, int ring_size) {
    __shared__ Tile s;
    qmm_frag::grid_wait();
    qmm_frag::grid_launch();
    const int row = blockIdx.x, head = blockIdx.y * 16;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4;
    const int64_t base = (int64_t(row) * heads + head) * dim;
    const int64_t last = pos[row], floor = ring_size ? 0 : *wlo;
    uint4 saved[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int h = i * 4 + tid / 64, col8 = tid % 64;
        const uint4* src = reinterpret_cast<const uint4*>(q + base) + h * 64 + col8;
        saved[i] = operands(*src);
        s.upper[h][col8 ^ (h & 7)] = operands(src[8 * 64]);
    }
    float output[8][4] = {};
    float maximum[2] = {-1e30f, -1e30f}, sum[2] = {};
    for (int tile = 0; tile < (window + picks) / 32; ++tile) {
        __syncthreads(); // PV (or the initial query load) has released the key tile.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int h = i * 4 + tid / 64;
            s.lower[h][(tid % 64) ^ (h & 7)] = saved[i];
        }
        int64_t source;
        if (tile < window / 32) {
            const int64_t wp = last - (window - 1) + tile * 32 + lane;
            source = wp < 0 || wp < floor ? -1 : ring_size ? wp % ring_size : wp - floor;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int key = warp + (j / 2) * 8, col = (j % 2) * 32 + lane;
                const int64_t r = __shfl_sync(mask, source, key);
                *vec(s, key, col) =
                    r < 0 ? uint4{} : operands(reinterpret_cast<const uint4*>(win)[r * 64 + col]);
            }
        } else {
            source = idx[int64_t(row) * picks + (tile - window / 32) * 32 + lane];
#pragma unroll 1
            for (int j = 0; j < 2; ++j) {
                const int key = 16 * j + warp * 2 + lane / 16, group = lane % 16;
                const int64_t r = __shfl_sync(mask, source, key);
                uint4 v = {};
                u16 scale = 0;
                if (r >= 0) {
                    v = reinterpret_cast<const uint4*>(codes)[r * 16 + group];
                    const uint8_t* block = scales + r * 32 + group;
                    scale = block[0] | (u16(block[16]) << 8);
                }
                u32 pair = scales_pair(scale);
                expand8(s, key, group * 2, make_uint2(v.x, v.y), pair);
                expand8(s, key, group * 2 + 1, make_uint2(v.z, v.w), pair);
            }
        }
        __syncthreads();

        float dot[4] = {};
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            u32 b[2];
            qmm_frag::ldmatrix2(b,
                                vec(s, (warp % 4) * 8 + lane % 8, (warp / 4) * 32 + k * 2 + (lane / 8) % 2));
            u32 frag[4];
            const int col8 = (warp / 4) * 32 + k * 2 + lane / 16;
            const auto* query_rows = (lane & 8) ? s.upper : s.lower;
            qmm_frag::ldmatrix4(frag, &query_rows[lane % 8][col8 ^ (lane & 7)]);
            mma(dot, frag, b[0], b[1]);
        }
        __syncthreads();
        const int col = (warp % 4) * 8 + 2 * (lane % 4);
        *reinterpret_cast<float2*>(&s.softmax.dot[warp / 4][g][col]) = make_float2(dot[0], dot[1]);
        *reinterpret_cast<float2*>(&s.softmax.dot[warp / 4][g + 8][col]) = make_float2(dot[2], dot[3]);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = 2 * warp + j;
            const float score = source < 0 ? -INFINITY
                                           : (s.softmax.dot[0][h][lane] + s.softmax.dot[1][h][lane]) *
                                                 __uint_as_float(0x3d3504f3);
            float m = fmaxf(maximum[j], score);
#pragma unroll
            for (int off = 16; off; off /= 2)
                m = fmaxf(m, __shfl_xor_sync(mask, m, off));
            const float alpha = __expf(maximum[j] - m), p = __expf(score - m);
            float tile_sum = p;
#pragma unroll
            for (int off = 16; off; off /= 2)
                tile_sum += __shfl_xor_sync(mask, tile_sum, off);
            maximum[j] = m;
            sum[j] = fmaf(sum[j], alpha, tile_sum);
            s.softmax.prob[h][lane] = operand(bf16(p));
            if (lane == 0) {
                s.softmax.factor[h] = alpha;
                if (tile == (window + picks) / 32 - 1) {
                    const float den = sum[j] + __expf(sink[head + h] - m);
                    s.softmax.inverse_sum[h] = 1.f / den;
                }
            }
        }
        __syncthreads();
        u32 p[2][4];
#pragma unroll
        for (int k = 0; k < 2; ++k)
            qmm_frag::ldmatrix4(p[k], &s.softmax.prob[lane % 16][k * 16 + (lane / 16) * 8]);
        const float a0 = s.softmax.factor[g], a1 = s.softmax.factor[g + 8];
#pragma unroll
        for (int n = 0; n < 8; n += 2) {
            float pv[2][4] = {};
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                u32 v[4];
                load_trans(v, vec(s, k * 16 + lane % 16, warp * 8 + n + lane / 16));
                mma(pv[0], p[k], v[0], v[1]);
                mma(pv[1], p[k], v[2], v[3]);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    output[n + i][j] = fmaf(output[n + i][j], j < 2 ? a0 : a1, pv[i][j]);
        }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col = warp * 64 + n * 8 + 2 * (lane % 4);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = g + 8 * j;
            const float inv = s.softmax.inverse_sum[h];
            u32 pair = bf16(output[n][2 * j] * inv) | (u32(bf16(output[n][2 * j + 1] * inv)) << 16);
            *reinterpret_cast<u32*>(out + base + h * dim + col) = pair;
        }
    }
}
