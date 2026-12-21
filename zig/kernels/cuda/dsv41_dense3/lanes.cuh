// Lanes load geometry from TensorFold v1.3.7 dense3.cu (after antirez/ds4).
#pragma once
#include "decode.cuh"

namespace dense3 {
using namespace tf_exl3;
// k steps a load group and a lane's words of a group (whole 16-byte chunks); K2=16 uses one step
__host__ __device__ constexpr int group_steps(int K2) { return K2 == 16 ? 1 : 2; }
template <int K2>
__host__ __device__ constexpr int gwords() { return group_steps(K2) * K2; }

// Bits [bo, bo + n) (MSB first) of words R[wi], R[wi + 1] as the low n bits of a 64-bit value (bo + n <= 64)
template <int GW>
__device__ __forceinline__ uint64_t take_bits(const uint32_t (&R)[GW], int p, int n) {
    const int wi = p >> 5, bo = p & 31;
    const uint64_t x = ((uint64_t)R[wi] << 32) | (wi + 1 < GW ? (uint64_t)R[wi + 1] : 0ull);
    return n == 64 ? x : (x << bo) >> (64 - n);
}

// B fragments of tiles j, j + 1 of step g from group words R: own bits + 16 prefix bits of lane - 1 (one shuffle)
template <int K2, int CB>
__device__ __forceinline__ void pair_frags(const uint32_t (&R)[gwords<K2>()], int g, int j, int lane,
                                           uint32_t (&b)[2][2][2]) {
    constexpr int n = 4 * K2;
    const uint64_t o0 = take_bits(R, (g * 8 + j) * n, n), o1 = take_bits(R, (g * 8 + j + 1) * n, n);
    const uint32_t tails = (uint32_t)(o0 & 0xffffu) | ((uint32_t)(o1 & 0xffffu) << 16);
    const uint32_t pre = __shfl_sync(0xffffffffu, tails, (lane + 31) & 31);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint64_t o = h ? o1 : o0;
        const uint64_t p = h ? (pre >> 16) : (pre & 0xffffu);
        uint32_t s[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int sh = (7 - v) * K2 / 2;                 // the window of value 8 lane + v: bits [sh, sh + 16)
            uint64_t w = o >> sh;
            if (n - sh < 16) w |= p << (n - sh);
            s[v] = (uint32_t)(w & 0xffffu);
        }
        b[h][0][0] = decode2<CB>(s[0], s[1]);
        b[h][0][1] = decode2<CB>(s[2], s[3]);
        b[h][1][0] = decode2<CB>(s[4], s[5]);
        b[h][1][1] = decode2<CB>(s[6], s[7]);
    }
}

// Only the immutable trellis stream uses this policy. SASS .EF is the L1
// hint; the L2 hint is encoded in the load's uniform descriptor.
template <bool EF, class T>
__device__ __forceinline__ T weight_load(const T* p) {
#if __CUDA_ARCH__ >= 800
    if constexpr (EF) {
        uint64_t policy;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        T v;
        if constexpr (sizeof(T) == 16)
            asm("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(policy));
        else
            asm("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;"
                : "=r"(v) : "l"(p), "l"(policy));
        return v;
    }
#endif
    return __ldg(p);
}

// a lane's chunks of one group: GW / 4 coalesced 16-byte loads (warp: 512 contiguous bytes each)
template <bool EF = false, int GW>
__device__ __forceinline__ void load_group(const uint32_t* lane_base, uint32_t (&R)[GW]) {
#pragma unroll
    for (int c = 0; c < GW / 4; ++c) {
        const uint4 u = weight_load<EF>(reinterpret_cast<const uint4*>(lane_base + c * 128));
        R[4 * c] = u.x; R[4 * c + 1] = u.y; R[4 * c + 2] = u.z; R[4 * c + 3] = u.w;
    }
}

__device__ __forceinline__ void load_a(const half* x0, const half* x1, int kt, int t, uint32_t (&a)[4]) {
    a[0] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
    a[1] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t));
    a[2] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
    a[3] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t + 8));
}

// W_q [K, N] fp16 from the lanes layout (upstream unpack_kernel's values): one warp a (16-column tile, k step)
template <int K2, int CB>
__device__ __forceinline__ void unpack(const uint32_t* __restrict__ T, half* __restrict__ W, int N,
                                                          int64_t stride_k, int64_t stride_nb) {
    constexpr int G = group_steps(K2), GW = gwords<K2>();
    const int kt = blockIdx.y, nt = blockIdx.x, lane = threadIdx.x, j = nt & 6;
    uint32_t R[GW];
    load_group(T + (nt >> 3) * stride_nb + (size_t)(kt / G) * G * stride_k + 4 * lane, R);
    uint32_t b[2][2][2];
    pair_frags<K2, CB>(R, kt % G, j, lane, b);
    const int h = nt & 1;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const uint32_t x = b[h][v >> 2][(v >> 1) & 1];
        const unsigned short u = (v & 1) ? (unsigned short)(x >> 16) : (unsigned short)(x & 0xffffu);
        W[(size_t)(kt * 16 + value_row(lane, v)) * N + nt * 16 + value_col(lane, v)] = __ushort_as_half(u);
    }
}

}  // namespace dense3
