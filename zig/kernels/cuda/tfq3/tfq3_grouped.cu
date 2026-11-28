// Grouped (expert-major) prefill path for TFQ3 r23 (2/3/4/5-bit + down_bits).
#include "tfq3.cu"

struct Tfq3Tile {
    uint32_t expert, p0, nb, pad;
};

template <int MS>
struct Tfq3gSmem {
    union {
        struct { __half a[MS * 16 * 136]; __half b[8][16 * 24]; } ab;
        float f[16 * 128];
    } u;
};
template <int MS>
struct Tfq3gSmemGU : Tfq3gSmem<MS> {
    __nv_bfloat16 gate[MS * 16 * 128];
};

extern "C" {

__global__ void __launch_bounds__(1024) tf_tfq3g_group(
    const int32_t* __restrict__ picks, uint32_t rows, uint32_t top_k, uint32_t pick_stride, uint32_t experts,
    uint32_t bm, uint32_t* __restrict__ pair_src, uint32_t* __restrict__ expert_off, Tfq3Tile* __restrict__ tiles,
    uint32_t* __restrict__ n_tiles
) {
    __shared__ uint32_t cnt[1024], cur[1024], wc[32], wt[32];
    uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    cnt[tid] = 0u; cur[tid] = 0u;
    __syncthreads();
    uint32_t n = rows * top_k;
    for (uint32_t p = tid; p < n; p += 1024u) {
        uint32_t r = p / top_k, s = p - r * top_k;
        int32_t e = picks[static_cast<uint64_t>(r) * pick_stride + s];
        if (e >= 0 && static_cast<uint32_t>(e) < experts) atomicAdd(&cnt[e], 1u);
    }
    __syncthreads();
    uint32_t c = tid < experts ? cnt[tid] : 0u, t = (c + bm - 1u) / bm;
    uint32_t ic = c, it = t;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        uint32_t oc = __shfl_up_sync(0xFFFFFFFFu, ic, d), ot = __shfl_up_sync(0xFFFFFFFFu, it, d);
        if (lane >= d) { ic += oc; it += ot; }
    }
    if (lane == 31u) { wc[warp] = ic; wt[warp] = it; }
    __syncthreads();
    if (warp == 0u) {
        uint32_t a = wc[lane], b = wt[lane];
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1) {
            uint32_t oa = __shfl_up_sync(0xFFFFFFFFu, a, d), ob = __shfl_up_sync(0xFFFFFFFFu, b, d);
            if (lane >= d) { a += oa; b += ob; }
        }
        wc[lane] = a - wc[lane]; wt[lane] = b - wt[lane];
    }
    __syncthreads();
    uint32_t off = wc[warp] + ic - c, toff = wt[warp] + it - t;
    if (tid < experts) expert_off[tid] = off;
    if (tid == 1023u) { expert_off[experts] = off + c; n_tiles[0] = toff + t; }
    __syncthreads();
    cnt[tid] = off;
    __syncthreads();
    for (uint32_t p = tid; p < n; p += 1024u) {
        uint32_t r = p / top_k, s = p - r * top_k;
        int32_t e = picks[static_cast<uint64_t>(r) * pick_stride + s];
        if (e >= 0 && static_cast<uint32_t>(e) < experts) pair_src[cnt[e] + atomicAdd(&cur[e], 1u)] = p;
    }
    if (tid < experts) {
        for (uint32_t i = 0u; i < t; ++i) {
            Tfq3Tile tl; tl.expert = tid; tl.p0 = off + i * bm; tl.nb = min(bm, c - i * bm); tl.pad = 0u;
            tiles[toff + i] = tl;
        }
    }
}

} // extern "C"

template <int MS>
__device__ __forceinline__ void tfq3g_park(const float (&acc)[MS][8], int ms, uint32_t sg, uint32_t lane, float* f) {
    uint32_t g = lane >> 2, t = (lane & 3u) << 1, col = sg * 16u + t;
    *reinterpret_cast<float2*>(f + g * 128u + col) = make_float2(acc[ms][0], acc[ms][1]);
    *reinterpret_cast<float2*>(f + g * 128u + col + 8u) = make_float2(acc[ms][4], acc[ms][5]);
    *reinterpret_cast<float2*>(f + (g + 8u) * 128u + col) = make_float2(acc[ms][2], acc[ms][3]);
    *reinterpret_cast<float2*>(f + (g + 8u) * 128u + col + 8u) = make_float2(acc[ms][6], acc[ms][7]);
}

#include "common/cp_async.cuh"

__device__ __forceinline__ void tfq3s_q8_2b(uint32_t& st, uint32_t m16, const uint32_t* lut, const uint2* c64,
                                            __half2& q0a, __half2& q0b, __half2& q1a, __half2& q1b) {
    uint32_t h0 = st * 0x9E3779B1u;
    uint2 cs0 = c64[(h0 >> 16) & 63u];
    __half2 s0 = tfq3_u32_to_h2(cs0.x), t0 = tfq3_u32_to_h2(cs0.y);
    uint32_t sym0 = (m16 >> 12) & 15u;
    q0a = __hfma2(tfq3_u32_to_h2(lut[((sym0 << 4) ^ (h0 >> 24)) & 255u]), s0, t0);
    st = (st << 4) | sym0;
    uint32_t h1 = st * 0x9E3779B1u;
    uint32_t sym1 = (m16 >> 8) & 15u;
    q0b = __hfma2(tfq3_u32_to_h2(lut[((sym1 << 4) ^ (h1 >> 24)) & 255u]), s0, t0);
    st = (st << 4) | sym1;
    uint32_t h2 = st * 0x9E3779B1u;
    uint2 cs2 = c64[(h2 >> 16) & 63u];
    __half2 s2 = tfq3_u32_to_h2(cs2.x), t2 = tfq3_u32_to_h2(cs2.y);
    uint32_t sym2 = (m16 >> 4) & 15u;
    q1a = __hfma2(tfq3_u32_to_h2(lut[((sym2 << 4) ^ (h2 >> 24)) & 255u]), s2, t2);
    st = (st << 4) | sym2;
    uint32_t h3 = st * 0x9E3779B1u;
    uint32_t sym3 = m16 & 15u;
    q1b = __hfma2(tfq3_u32_to_h2(lut[((sym3 << 4) ^ (h3 >> 24)) & 255u]), s2, t2);
    st = (st << 4) | sym3;
}
__device__ __forceinline__ void tfq3s_q8_4b(uint32_t& st, uint32_t wc, const uint32_t* lut, const uint2* c64,
                                            __half2& q0a, __half2& q0b, __half2& q1a, __half2& q1b) {
    uint32_t h0 = st * 0x9E3779B1u;
    uint2 cs0 = c64[(h0 >> 16) & 63u];
    __half2 s0 = tfq3_u32_to_h2(cs0.x), t0 = tfq3_u32_to_h2(cs0.y);
    uint32_t hl0 = h0 >> 22, c0 = hl0 & 3u, x0 = (hl0 >> 2) & 255u;
    uint32_t sym0 = wc >> 24;
    q0a = __hfma2(tfq3_u32_to_h2(lut[((sym0 ^ x0) << 2) | c0]), s0, t0);
    st = (st << 8) | sym0;
    uint32_t hl1 = (st * 0x9E3779B1u) >> 22, c1 = hl1 & 3u, x1 = (hl1 >> 2) & 255u;
    uint32_t sym1 = (wc >> 16) & 255u;
    q0b = __hfma2(tfq3_u32_to_h2(lut[((sym1 ^ x1) << 2) | c1]), s0, t0);
    st = (st << 8) | sym1;
    uint32_t h2 = st * 0x9E3779B1u;
    uint2 cs2 = c64[(h2 >> 16) & 63u];
    __half2 s2 = tfq3_u32_to_h2(cs2.x), t2 = tfq3_u32_to_h2(cs2.y);
    uint32_t hl2 = h2 >> 22, c2 = hl2 & 3u, x2 = (hl2 >> 2) & 255u;
    uint32_t sym2 = (wc >> 8) & 255u;
    q1a = __hfma2(tfq3_u32_to_h2(lut[((sym2 ^ x2) << 2) | c2]), s2, t2);
    st = (st << 8) | sym2;
    uint32_t hl3 = (st * 0x9E3779B1u) >> 22, c3 = hl3 & 3u, x3 = (hl3 >> 2) & 255u;
    uint32_t sym3 = wc & 255u;
    q1b = __hfma2(tfq3_u32_to_h2(lut[((sym3 ^ x3) << 2) | c3]), s2, t2);
    st = (st << 8) | sym3;
}
__device__ __forceinline__ void tfq3s_q8_3b(uint32_t& st, uint32_t m24, const uint32_t* lut, const uint2* c64,
                                            __half2& q0a, __half2& q0b, __half2& q1a, __half2& q1b) {
    uint32_t h0 = st * 0x9E3779B1u;
    uint2 cs0 = c64[(h0 >> 16) & 63u];
    __half2 s0 = tfq3_u32_to_h2(cs0.x), t0 = tfq3_u32_to_h2(cs0.y);
    uint32_t hl0 = h0 >> 24, c0 = hl0 & 3u, x0 = (hl0 >> 2) & 63u;
    uint32_t sym0 = (m24 >> 18) & 63u;
    q0a = __hfma2(tfq3_u32_to_h2(lut[((sym0 ^ x0) << 2) | c0]), s0, t0);
    st = (st << 6) | sym0;
    uint32_t hl1 = (st * 0x9E3779B1u) >> 24, c1 = hl1 & 3u, x1 = (hl1 >> 2) & 63u;
    uint32_t sym1 = (m24 >> 12) & 63u;
    q0b = __hfma2(tfq3_u32_to_h2(lut[((sym1 ^ x1) << 2) | c1]), s0, t0);
    st = (st << 6) | sym1;
    uint32_t h2 = st * 0x9E3779B1u;
    uint2 cs2 = c64[(h2 >> 16) & 63u];
    __half2 s2 = tfq3_u32_to_h2(cs2.x), t2 = tfq3_u32_to_h2(cs2.y);
    uint32_t hl2 = h2 >> 24, c2 = hl2 & 3u, x2 = (hl2 >> 2) & 63u;
    uint32_t sym2 = (m24 >> 6) & 63u;
    q1a = __hfma2(tfq3_u32_to_h2(lut[((sym2 ^ x2) << 2) | c2]), s2, t2);
    st = (st << 6) | sym2;
    uint32_t hl3 = (st * 0x9E3779B1u) >> 24, c3 = hl3 & 3u, x3 = (hl3 >> 2) & 63u;
    uint32_t sym3 = m24 & 63u;
    q1b = __hfma2(tfq3_u32_to_h2(lut[((sym3 ^ x3) << 2) | c3]), s2, t2);
    st = (st << 6) | sym3;
}
__device__ __forceinline__ void tfq3s_q8_5b(uint32_t& st, uint32_t hi8, uint32_t lo32, const uint32_t* lut, const uint2* c64,
                                            __half2& q0a, __half2& q0b, __half2& q1a, __half2& q1b) {
    uint32_t h0 = st * 0x9E3779B1u;
    uint2 cs0 = c64[(h0 >> 16) & 63u];
    __half2 s0 = tfq3_u32_to_h2(cs0.x), t0 = tfq3_u32_to_h2(cs0.y);
    uint32_t sym0 = (hi8 << 2) | (lo32 >> 30);
    q0a = __hfma2(tfq3_u32_to_h2(lut[(sym0 ^ (h0 >> 22)) & 1023u]), s0, t0);
    st = (st << 10) | sym0;
    uint32_t h1 = st * 0x9E3779B1u;
    uint32_t sym1 = (lo32 >> 20) & 1023u;
    q0b = __hfma2(tfq3_u32_to_h2(lut[(sym1 ^ (h1 >> 22)) & 1023u]), s0, t0);
    st = (st << 10) | sym1;
    uint32_t h2 = st * 0x9E3779B1u;
    uint2 cs2 = c64[(h2 >> 16) & 63u];
    __half2 s2 = tfq3_u32_to_h2(cs2.x), t2 = tfq3_u32_to_h2(cs2.y);
    uint32_t sym2 = (lo32 >> 10) & 1023u;
    q1a = __hfma2(tfq3_u32_to_h2(lut[(sym2 ^ (h2 >> 22)) & 1023u]), s2, t2);
    st = (st << 10) | sym2;
    uint32_t h3 = st * 0x9E3779B1u;
    uint32_t sym3 = lo32 & 1023u;
    q1b = __hfma2(tfq3_u32_to_h2(lut[(sym3 ^ (h3 >> 22)) & 1023u]), s2, t2);
    st = (st << 10) | sym3;
}

struct Tfq3Tab {
    const Tfq3Tables* T;
    const uint32_t* lut;
    const uint2* c64;
};
template <uint32_t BITS>
__device__ __forceinline__ void tfq3t_q8(const Tfq3Tab& tb, uint32_t& st, uint32_t a, uint32_t b,
                                         __half2& q0a, __half2& q0b, __half2& q1a, __half2& q1b) {
    if constexpr (BITS == 2u) { if (tb.lut) tfq3s_q8_2b(st, a, tb.lut, tb.c64, q0a, q0b, q1a, q1b); else tfq3_q8_2b(st, a, tb.T, q0a, q0b, q1a, q1b); }
    else if constexpr (BITS == 3u) { if (tb.lut) tfq3s_q8_3b(st, a, tb.lut, tb.c64, q0a, q0b, q1a, q1b); else tfq3_q8_3b(st, a, tb.T, q0a, q0b, q1a, q1b); }
    else if constexpr (BITS == 4u) { if (tb.lut) tfq3s_q8_4b(st, a, tb.lut, tb.c64, q0a, q0b, q1a, q1b); else tfq3_q8_4b(st, a, tb.T, q0a, q0b, q1a, q1b); }
    else { if (tb.lut) tfq3s_q8_5b(st, a, b, tb.lut, tb.c64, q0a, q0b, q1a, q1b); else tfq3_q8_5b(st, a, b, tb.T, q0a, q0b, q1a, q1b); }
}

template <uint32_t BITS>
__device__ __forceinline__ void tfq3t_load(const Tfq3Tables* __restrict__ T, uint32_t* lut, uint2* c64, uint32_t tid) {
    const uint32_t* src = BITS == 2u ? T->lut2_u32 : (BITS == 3u ? T->lut3_u32 : (BITS == 4u ? T->lut4_u32 : T->lut5_u32));
    const uint2* csrc = BITS == 2u ? T->c64_2 : (BITS == 3u ? T->c64_3 : (BITS == 4u ? T->c64_4 : T->c64_5));
    constexpr uint32_t n = (BITS == 2u || BITS == 3u) ? 256u : 1024u;
    for (uint32_t i = tid; i < n; i += 256u) lut[i] = src[i];
    if (tid < 64u) c64[tid] = csrc[tid];
}

template <uint32_t BITS>
__device__ __forceinline__ void tfq3g_ldw(const uint32_t* __restrict__ w_s, uint32_t bc, uint32_t lane, uint32_t (&w)[BITS * 2u]) {
    if constexpr (BITS == 2u) {
        const uint4* p = reinterpret_cast<const uint4*>(w_s + static_cast<uint64_t>(bc) * 4ull * 32ull);
        uint4 v = __ldg(&p[lane]);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
    } else if constexpr (BITS == 4u) {
        const uint4* p = reinterpret_cast<const uint4*>(w_s + static_cast<uint64_t>(bc) * 8ull * 32ull);
        uint4 v0 = __ldg(&p[lane]), v1 = __ldg(&p[32u + lane]);
        w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w; w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
    } else {
        const uint32_t* p = w_s + static_cast<uint64_t>(bc) * (BITS * 2u) * 32ull + lane;
        #pragma unroll
        for (uint32_t i = 0u; i < BITS * 2u; ++i) w[i] = __ldg(&p[i * 32u]);
    }
}

template <uint32_t BITS, int MS, int ABL = 0>
__device__ __forceinline__ void tfq3g_bc_w(
    const uint32_t (&w)[BITS * 2u], const __half* __restrict__ sc0, uint32_t bc, const Tfq3Tab& T,
    uint32_t& st, uint32_t lane, int2 home, const __half* __restrict__ sm_a, __half* __restrict__ sm_b, uint32_t nb,
    float (&acc)[MS][8]
) {
    float b0[MS][8];
    #pragma unroll
    for (int ms = 0; ms < MS; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
    }
    __half2 q0a, q0b, q1a, q1b;
    #pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        int kb = static_cast<int>(h * 4u);
        if constexpr (BITS == 2u) {
            uint32_t a0 = w[h * 2u], a1 = w[h * 2u + 1u];
            uint32_t mv[4] = {a0 >> 16, a0 & 0xFFFFu, a1 >> 16, a1 & 0xFFFFu};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                tfq3t_q8<2u>(T, st, mv[j], 0u, q0a, q0b, q1a, q1b);
                tfq3_stage_b24(sm_b, q0a, q0b, q1a, q1b, home);
                __syncwarp();
                #pragma unroll
                for (int ms = 0; ms < MS; ++ms) if (ms * 16u < nb && ABL != 1 && ABL != 3) tfq3_mma_f16_16x16x16(b0[ms], sm_a + ms * 16u * 136u, kb + j, sm_b, lane);
            }
        } else if constexpr (BITS == 4u) {
            uint32_t uv[4] = {w[h * 4u], w[h * 4u + 1u], w[h * 4u + 2u], w[h * 4u + 3u]};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                tfq3t_q8<4u>(T, st, uv[j], 0u, q0a, q0b, q1a, q1b);
                tfq3_stage_b24(sm_b, q0a, q0b, q1a, q1b, home);
                __syncwarp();
                #pragma unroll
                for (int ms = 0; ms < MS; ++ms) if (ms * 16u < nb && ABL != 1 && ABL != 3) tfq3_mma_f16_16x16x16(b0[ms], sm_a + ms * 16u * 136u, kb + j, sm_b, lane);
            }
        } else if constexpr (BITS == 3u) {
            uint32_t a0 = w[h * 3u], a1 = w[h * 3u + 1u], a2 = w[h * 3u + 2u];
            uint32_t mv[4] = {a0 >> 8, ((a0 << 16) | (a1 >> 16)) & 0xFFFFFFu, ((a1 << 8) | (a2 >> 24)) & 0xFFFFFFu, a2 & 0xFFFFFFu};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                tfq3t_q8<3u>(T, st, mv[j], 0u, q0a, q0b, q1a, q1b);
                tfq3_stage_b24(sm_b, q0a, q0b, q1a, q1b, home);
                __syncwarp();
                #pragma unroll
                for (int ms = 0; ms < MS; ++ms) if (ms * 16u < nb && ABL != 1 && ABL != 3) tfq3_mma_f16_16x16x16(b0[ms], sm_a + ms * 16u * 136u, kb + j, sm_b, lane);
            }
        } else {
            uint32_t w0 = w[h * 5u], w1 = w[h * 5u + 1u], w2 = w[h * 5u + 2u], w3 = w[h * 5u + 3u], w4 = w[h * 5u + 4u];
            uint32_t hv[4] = {w0 >> 24, (w1 >> 16) & 255u, (w2 >> 8) & 255u, w3 & 255u};
            uint32_t lv[4] = {(w0 << 8) | (w1 >> 24), (w1 << 16) | (w2 >> 16), (w2 << 24) | (w3 >> 8), w4};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                tfq3t_q8<5u>(T, st, hv[j], lv[j], q0a, q0b, q1a, q1b);
                tfq3_stage_b24(sm_b, q0a, q0b, q1a, q1b, home);
                __syncwarp();
                #pragma unroll
                for (int ms = 0; ms < MS; ++ms) if (ms * 16u < nb && ABL != 1 && ABL != 3) tfq3_mma_f16_16x16x16(b0[ms], sm_a + ms * 16u * 136u, kb + j, sm_b, lane);
            }
        }
    }
    float fsv = __half2float(__ldg(&sc0[bc]));
    #pragma unroll
    for (int ms = 0; ms < MS; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = fmaf(b0[ms][i], fsv, acc[ms][i]);
    }
}

template <int MS>
__device__ __forceinline__ void tfq3gp_issue_a(const __half* const (&src)[MS], const __half* base, uint32_t bc, uint32_t tid, __half* buf) {
    #pragma unroll
    for (int u = 0; u < MS; ++u) {
        uint32_t idx = tid + static_cast<uint32_t>(u) * 256u, rl = idx >> 4, cl = (idx & 15u) << 3;
        tf_common::cp16z(buf + rl * 136u + cl, src[u] ? src[u] + (bc << 7) : base, src[u] != nullptr);
    }
}

template <uint32_t BITS, int MS, int ABL = 0>
__device__ __forceinline__ void tfq3gp_kloop(
    const uint32_t* __restrict__ w_s, const __half* __restrict__ sc0, uint32_t n_bc, const Tfq3Tab& T,
    const __half* const (&src)[MS], const __half* base, uint32_t tid, uint32_t lane, int2 home, __half* a0, __half* a1,
    __half* sm_b, uint32_t nb, float (&acc)[MS][8]
) {
    uint32_t st = tfq3_init_st<BITS>(w_s, 0u, lane);
    #pragma unroll
    for (int ms = 0; ms < MS; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }
    uint32_t wc[BITS * 2u], wn[BITS * 2u];
    tfq3gp_issue_a<MS>(src, base, 0u, tid, a0);
    tf_common::cp_commit();
    tfq3g_ldw<BITS>(w_s, 0u, lane, wc);
    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        __half* cur = (bc & 1u) ? a1 : a0;
        if (bc + 1u < n_bc) {
            tfq3gp_issue_a<MS>(src, base, bc + 1u, tid, (bc & 1u) ? a0 : a1);
            tfq3g_ldw<BITS>(w_s, bc + 1u, lane, wn);
        }
        tf_common::cp_commit();
        tf_common::cp_wait<1>();
        __syncthreads();
        tfq3g_bc_w<BITS, MS, ABL>(wc, sc0, bc, T, st, lane, home, cur, sm_b, nb, acc);
        __syncthreads();
        #pragma unroll
        for (uint32_t i = 0u; i < BITS * 2u; ++i) wc[i] = wn[i];
    }
}

constexpr uint32_t TFQ3T_BYTES = 1024u * 4u + 64u * 8u;
template <int MS> __host__ __device__ constexpr uint32_t tfq3gp_smem_bytes(bool gate, bool smt) {
    return 2u * MS * 16u * 136u * 2u + 8u * 16u * 24u * 2u + (gate ? MS * 16u * 128u * 2u : 0u) + (smt ? TFQ3T_BYTES : 0u);
}

template <uint32_t BITS, int MS, int ABL = 0>
__device__ void tfq3gp_gu_impl(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta& em,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile& tl, __half* __restrict__ act_rot, uint32_t dims, uint32_t inter, uint32_t top_k, float lim,
    uint32_t act_mode, unsigned char* smem, bool smt
) {
    __half* a0 = reinterpret_cast<__half*>(smem);
    __half* a1 = a0 + MS * 16 * 136;
    __half* sb = a1 + MS * 16 * 136;
    __nv_bfloat16* gate = reinterpret_cast<__nv_bfloat16*>(sb + 8 * 16 * 24);
    float* f = reinterpret_cast<float*>(smem);
    uint32_t rb = blockIdx.x, r0 = rb * 128u, n_bc = dims >> 7, nb = tl.nb;
    uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, strip = rb * 8u + sg;
    Tfq3Tab tab{T, nullptr, nullptr};
    if (smt) {
        uint32_t* lut = reinterpret_cast<uint32_t*>(gate + MS * 16 * 128);
        uint2* c64 = reinterpret_cast<uint2*>(lut + 1024);
        tfq3t_load<BITS>(T, lut, c64, tid);
        tab.lut = lut; tab.c64 = c64;
    }
    int2 home = tfq3_frag_home(lane);
    const __half* src[MS];
    #pragma unroll
    for (int u = 0; u < MS; ++u) {
        uint32_t idx = tid + static_cast<uint32_t>(u) * 256u, rl = idx >> 4, cl = (idx & 15u) << 3;
        src[u] = rl < nb ? X_rot + static_cast<uint64_t>(pair_src[tl.p0 + rl] / top_k) * dims + cl : nullptr;
    }
    float acc[MS][8];
    #pragma unroll 1
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        uint64_t woff = pass == 0u ? em.gate_word_off : em.up_word_off;
        uint32_t soff = pass == 0u ? em.gate_sc_off : em.up_sc_off;
        const uint32_t* w_s = W + woff + static_cast<uint64_t>(strip) * n_bc * (BITS * 2u) * 32ull;
        const __half* sc0 = scales + soff + static_cast<uint64_t>(rb) * n_bc;
        tfq3gp_kloop<BITS, MS, ABL>(w_s, sc0, n_bc, tab, src, X_rot, tid, lane, home, a0, a1, sb + sg * 16 * 24, nb, acc);
        #pragma unroll
        for (int ms = 0; ms < MS; ++ms) {
            if (ms * 16u >= nb) break;
            tfq3g_park<MS>(acc, ms, sg, lane, f);
            __syncthreads();
            for (uint32_t m = sg; m < 16u; m += 8u) {
                uint32_t mm = ms * 16u + m;
                if (mm >= nb) break;
                const float* ys = f + m * 128u;
                float4 v = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
                tfq3_fwht128_simd4(v, lane);
                v.x *= tfq3_sgn(0x9E3779B9u, r0 + lane +  0u); v.y *= tfq3_sgn(0x9E3779B9u, r0 + lane + 32u);
                v.z *= tfq3_sgn(0x9E3779B9u, r0 + lane + 64u); v.w *= tfq3_sgn(0x9E3779B9u, r0 + lane + 96u);
                __nv_bfloat16* gp = gate + mm * 128u;
                if (pass == 0u) {
                    gp[lane] = __float2bfloat16(v.x); gp[lane + 32u] = __float2bfloat16(v.y);
                    gp[lane + 64u] = __float2bfloat16(v.z); gp[lane + 96u] = __float2bfloat16(v.w);
                } else {
                    float4 z;
                    z.x = tfq3_glu(__bfloat162float(gp[lane +  0u]), v.x, lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane +  0u);
                    z.y = tfq3_glu(__bfloat162float(gp[lane + 32u]), v.y, lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 32u);
                    z.z = tfq3_glu(__bfloat162float(gp[lane + 64u]), v.z, lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 64u);
                    z.w = tfq3_glu(__bfloat162float(gp[lane + 96u]), v.w, lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 96u);
                    tfq3_fwht128_simd4(z, lane);
                    __half* dst = act_rot + static_cast<uint64_t>(tl.p0 + mm) * inter + r0;
                    dst[lane +  0u] = __float2half(z.x); dst[lane + 32u] = __float2half(z.y);
                    dst[lane + 64u] = __float2half(z.z); dst[lane + 96u] = __float2half(z.w);
                }
            }
            __syncthreads();
        }
    }
}

template <uint32_t BITS, int MS, int ABL = 0>
__device__ void tfq3gp_down_impl(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta& em,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile& tl, void* __restrict__ ey, uint32_t dims, uint32_t inter, uint32_t top_k,
    uint32_t out_slot_stride, uint32_t out_f32, unsigned char* smem, bool smt
) {
    __half* a0 = reinterpret_cast<__half*>(smem);
    __half* a1 = a0 + MS * 16 * 136;
    __half* sb = a1 + MS * 16 * 136;
    float* f = reinterpret_cast<float*>(smem);
    uint32_t rb = blockIdx.x, r0 = rb * 128u, n_bc = inter >> 7, nb = tl.nb;
    uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, strip = rb * 8u + sg;
    Tfq3Tab tab{T, nullptr, nullptr};
    if (smt) {
        uint32_t* lut = reinterpret_cast<uint32_t*>(sb + 8 * 16 * 24);
        uint2* c64 = reinterpret_cast<uint2*>(lut + 1024);
        tfq3t_load<BITS>(T, lut, c64, tid);
        tab.lut = lut; tab.c64 = c64;
    }
    int2 home = tfq3_frag_home(lane);
    const __half* src[MS];
    #pragma unroll
    for (int u = 0; u < MS; ++u) {
        uint32_t idx = tid + static_cast<uint32_t>(u) * 256u, rl = idx >> 4, cl = (idx & 15u) << 3;
        src[u] = rl < nb ? act_rot + static_cast<uint64_t>(tl.p0 + rl) * inter + cl : nullptr;
    }
    const uint32_t* w_s = W + em.down_word_off + static_cast<uint64_t>(strip) * n_bc * (BITS * 2u) * 32ull;
    const __half* sc0 = scales + em.down_sc_off + static_cast<uint64_t>(rb) * n_bc;
    float acc[MS][8];
    tfq3gp_kloop<BITS, MS, ABL>(w_s, sc0, n_bc, tab, src, act_rot, tid, lane, home, a0, a1, sb + sg * 16 * 24, nb, acc);
    #pragma unroll
    for (int ms = 0; ms < MS; ++ms) {
        if (ms * 16u >= nb) break;
        tfq3g_park<MS>(acc, ms, sg, lane, f);
        __syncthreads();
        for (uint32_t m = sg; m < 16u; m += 8u) {
            uint32_t mm = ms * 16u + m;
            if (mm >= nb) break;
            const float* ys = f + m * 128u;
            float4 v = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq3_fwht128_simd4(v, lane);
            uint32_t p = pair_src[tl.p0 + mm], row = p / top_k, s = p - row * top_k;
            uint64_t base = (static_cast<uint64_t>(row) * out_slot_stride + s) * dims + r0;
            tfq3_store(ey, base + lane +  0u, v.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), out_f32);
            tfq3_store(ey, base + lane + 32u, v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), out_f32);
            tfq3_store(ey, base + lane + 64u, v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), out_f32);
            tfq3_store(ey, base + lane + 96u, v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), out_f32);
        }
        __syncthreads();
    }
}

#ifndef TFQ3GP_MINB
#define TFQ3GP_MINB 2
#endif
