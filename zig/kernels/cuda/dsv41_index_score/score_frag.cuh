#pragma once
#include "../qmm_frag.cuh"

namespace {
using u16 = uint16_t;
using u32 = uint32_t;
constexpr unsigned mask = 0xffffffffu;
template <class Tile>
__device__ __forceinline__ uint4 *vec(Tile &s, int row, int col8) { return &s.data[row][col8 ^ (row & 7)]; }

// The pinned Triton dot operand has kWidth=4. In each 32-D group the first
// k16 MMA consumes pairs 0,2,...,14 and the second consumes 1,3,...,15.
// This permutation matters at FP32 rounding boundaries, even for FP4 inputs.
template <class Tile>
__device__ __forceinline__ void stage(Tile &s, int row, int group, uint4 v) {
    const int base = (group & ~3) + (group % 4) / 2;
    reinterpret_cast<uint2 *>(vec(s, row, base))[group % 2] = make_uint2(v.x, v.z);
    reinterpret_cast<uint2 *>(vec(s, row, base + 2))[group % 2] = make_uint2(v.y, v.w);
}

#if __CUDA_ARCH__ < 800
__device__ __forceinline__ u32 half_pair(float a, float b) {
    return __half_as_ushort(__float2half_rn(a)) | (u32(__half_as_ushort(__float2half_rn(b))) << 16);
}
#endif

__device__ __forceinline__ uint4 query(uint4 v) {
#if __CUDA_ARCH__ < 800
    auto convert = [](u32 p) {
        return half_pair(__uint_as_float(p << 16), __uint_as_float(p & 0xffff0000u));
    };
    return make_uint4(convert(v.x), convert(v.y), convert(v.z), convert(v.w));
#else
    return v;
#endif
}

// Two adjacent codes from the SAME half of the 128-dimensional key, little endian.
// Reconstruct the E2M1 magnitude bytes (.0, .5, 1, 1.5, 2, 3, 4, 6) by PRMT.
__device__ __forceinline__ u32 unpack(u32 codes, u32 sb) {
    u32 select = (codes & 7) | ((codes >> 4) & 0x70);
    u32 lo = __byte_perm(0xc0800000u, 0xc0804000u, select);
    u32 hi = __byte_perm(0x3f3f3f00u, 0x40404040u, select);
    u32 v = __byte_perm(lo, hi, 0x5140) | ((codes & 8) << 12) | ((codes & 0x800) << 20);
#if __CUDA_ARCH__ >= 800
    const u32 scale = (sb << 7) | (sb << 23);
    asm("mul.rn.bf16x2 %0,%0,%1;" : "+r"(v) : "r"(scale));
    return v;
#else
    float scale = __uint_as_float(sb << 23);
    return half_pair(__uint_as_float(v << 16) * scale, __uint_as_float(v & 0xffff0000u) * scale);
#endif
}

__device__ __forceinline__ uint4 expand(uint2 codes, unsigned scale) {
    return make_uint4(unpack(codes.x, scale), unpack(codes.x >> 16, scale), unpack(codes.y, scale),
                      unpack(codes.y >> 16, scale));
}

__device__ __forceinline__ void mma(float (&d)[4], const u32 (&a)[4], const u32 (&b)[2]) {
#if __CUDA_ARCH__ >= 800
    qmm_frag::mma(d, a, b[0], b[1]);
#else
#pragma unroll
    for (int i = 0; i < 2; ++i)
        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[2 * i]), "r"(a[2 * i + 1]), "r"(b[i]));
#endif
}

__device__ __forceinline__ float fp(u16 b) { return __uint_as_float(u32(b) << 16); }

__device__ __forceinline__ int64_t key(float score, int col) {
    u32 bits = score == 0.f ? 0u : __float_as_uint(score);
    if (bits >> 31)
        bits ^= 0x7fffffffu;
    return int64_t((uint64_t(bits) << 32) | ~u32(col));
}

// Keep the full signed maximum for tile selection. The compact stream omits
// the column and biases the sign bit for direct unsigned radix comparison.
__device__ __forceinline__ void store_score(int64_t* out, int64_t value) {
    *out = value;
}

__device__ __forceinline__ void store_score(u32* out, int64_t value) {
    const u32 high = u32(uint64_t(value) >> 32) ^ 0x80000000u;
#if __CUDA_ARCH__ >= 800
    asm volatile("{ .reg .b64 policy; createpolicy.fractional.L2::evict_first.b64 policy, 1.0; "
                 "st.global.L1::evict_first.L2::cache_hint.u32 [%0], %1, policy; }"
                 :: "l"(out), "r"(high) : "memory");
#else
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(out), "r"(high) : "memory");
#endif
}

// Preserve the pinned TP2 weighting and shuffle tree in either key tile layout.
__device__ __forceinline__ void add_heads(float (&total)[2][2], const float (&dot)[2][4],
                                          const u16 *weights, int lane, int half) {
    const float w0 = fp(weights[0]), w8 = fp(weights[8]);
#pragma unroll
    for (int g = 0; g < 2; ++g)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            // Pinned AOT: h+8 rounds at FMUL, then h enters the FFMA.
            float x = fmaf(fmaxf(0.f, dot[g][j]), w0, __fmul_rn(fmaxf(0.f, dot[g][j + 2]), w8));
#pragma unroll
            for (int d = 16; d >= 4; d /= 2)
                x += __shfl_xor_sync(mask, x, d);
            total[g][j] = half == 0 ? x : total[g][j] + x;
        }
}
} // namespace
