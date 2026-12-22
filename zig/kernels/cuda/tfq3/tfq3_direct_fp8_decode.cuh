#pragma once
// r33 3-PDL Direct-E4M3-LUT Decode-Window Kernels (`dwFused` & `dwFusedAdapted`).
// Routed experts 0..routed_experts-1 use DirectFp8Tables (8 KiB SMEM LUT, ZERO c64, native Blackwell QMMA.16832:
// 4 MMAs per K128 instead of 8 FP16 MMAs!). Fused shared expert `routed_experts` (idx=384) stays bit-identical
// on stock PWV3 4b/5b via Tfq3Tables + FP16 X_rot/act_rot inside the exact same 3-PDL launch chain.

#include "tfq3_direct_fp8.cuh"

namespace tfq3d_fp8 {

template <uint32_t Bits>
__device__ __forceinline__ const uint16_t* stage_lut_8k(const DirectFp8Tables* F, uint16_t* lut16, uint32_t tid, uint32_t lane) {
    constexpr uint32_t lut_total = tfq3_direct_fp8::kLutSize<Bits> * tfq3_direct_fp8::kCopies<Bits>;
    const uint16_t* src = tfq3_direct_fp8::lut_src_ptr<Bits>(F);
    for (uint32_t i = tid; i < lut_total; i += 256u) {
        lut16[i] = src[i >> tfq3_direct_fp8::kCopiesShift<Bits>];
    }
    return lut16 + (lane & (tfq3_direct_fp8::kCopies<Bits> - 1u));
}

template <uint32_t Bits, bool DoubleBuf>
__device__ __forceinline__ void mv_fp8(
    const uint32_t* __restrict__ w_base,
    const __half* __restrict__ sc_base,
    uint32_t bc0, uint32_t bc1,
    const uint16_t* __restrict__ lut_lane_ptr,
    float inv_alpha,
    const uint8_t* __restrict__ xm_fp8,
    const float* __restrict__ xm_sc,
    uint32_t lane,
    const uint32_t (&w0)[Bits * 2u],
    uint32_t st0,
    float (&acc)[4]
) {
    constexpr uint32_t NW = Bits * 2u;
    const uint32_t packed = tfq3_packed_lane(lane);
    const uint32_t t = lane & 3u;
    const uint32_t t_off = t * 4u;
    const uint32_t src_lane0 = (2u * t) * 4u;
    const uint32_t src_lane1 = (2u * t + 1u) * 4u;

    uint32_t st = st0;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    uint32_t wc[NW];
#pragma unroll
    for (uint32_t i = 0u; i < NW; ++i) wc[i] = w0[i];

    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        uint32_t wn[DoubleBuf ? NW : 1u];
        if constexpr (DoubleBuf) {
            if (bc + 1u < bc1) tfq3_direct_fp8::load_packed_k128<Bits>(w_base + static_cast<uint64_t>(bc + 1u) * (NW * 32u), packed, wn);
        } else {
            if (bc > bc0) tfq3_direct_fp8::load_packed_k128<Bits>(w_base + static_cast<uint64_t>(bc) * (NW * 32u), packed, wc);
        }

        const float my_xsc = xm_sc ? __ldg(&xm_sc[bc]) : 0.0f;
        const float xsc0 = __shfl_sync(0xFFFFFFFFu, my_xsc, src_lane0);
        const float xsc1 = __shfl_sync(0xFFFFFFFFu, my_xsc, src_lane1);
        const float wsc = __half2float(__ldg(&sc_base[bc])) * inv_alpha;
        const float s0 = wsc * xsc0;
        const float s1 = wsc * xsc1;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint8_t* x_bc = xm_fp8 ? (xm_fp8 + static_cast<uint64_t>(bc) * 128ull) : nullptr;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t lo0, hi0, lo1, hi1;
            if constexpr (DoubleBuf && Bits >= 3) {
                lo0 = tfq3_direct_fp8::decode_pair<Bits>(lut_lane_ptr, wc, st, 4*j);
                hi0 = tfq3_direct_fp8::decode_pair<Bits>(lut_lane_ptr, wc, st, 4*j+1);
                lo1 = tfq3_direct_fp8::decode_pair<Bits>(lut_lane_ptr, wc, st, 4*j+2);
                hi1 = tfq3_direct_fp8::decode_pair<Bits>(lut_lane_ptr, wc, st, 4*j+3);
            } else {
                tfq3_direct_fp8::decode16_k32_8k<Bits>(lut_lane_ptr, wc, st, j, lo0, hi0, lo1, hi1);
            }
            uint32_t b0 = 0u, b1 = 0u;
            if (x_bc) {
                const uint32_t k0 = j * 32u + t_off;
                b0 = *reinterpret_cast<const uint32_t*>(x_bc + k0);
                b1 = *reinterpret_cast<const uint32_t*>(x_bc + k0 + 16u);
            }
            tfq3_direct_fp8::qmma_e4m3(d, make_uint4(lo0, hi0, lo1, hi1), b0, b1);
        }
        st = wc[NW - 1u];

        acc[0] = fmaf(d[0], s0, acc[0]);
        acc[1] = fmaf(d[1], s1, acc[1]);
        acc[2] = fmaf(d[2], s0, acc[2]);
        acc[3] = fmaf(d[3], s1, acc[3]);

        if constexpr (DoubleBuf) {
#pragma unroll
            for (uint32_t i = 0u; i < NW; ++i) wc[i] = wn[i];
        }
    }
}

template <uint32_t Bits, bool DoubleBuf, bool Reload = false>
__device__ __forceinline__ void gu_stage_fp8(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta& em,
    const DirectFp8Tables* __restrict__ F, const uint8_t* __restrict__ X_fp8, const float* __restrict__ X_scales,
    uint32_t cnt, const uint32_t* __restrict__ mem, uint32_t slot_stride, float* __restrict__ raw,
    uint32_t dims, uint32_t inter, uint32_t strip, uint32_t br, uint32_t sg, uint32_t mat,
    uint32_t lane, uint32_t ks, uint32_t sl,
    float (&part)[tfq3d::kGuSPB][tfq3d::kGuKP][4][32], uint16_t* s_lut16
) {
    constexpr int KS = tfq3d::kGuKS;
    constexpr uint32_t wpb = Bits * 2u;
    const uint32_t n_bc = dims >> 7, kp = (n_bc + KS - 1) / KS;
    const uint32_t bc0 = min(ks * kp, n_bc), bc1 = min(bc0 + kp, n_bc);
    const uint32_t* w = W + (mat ? em.up_word_off : em.gate_word_off) + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const __half* scp = scales + (mat ? em.up_sc_off : em.gate_sc_off) + static_cast<uint64_t>(br) * n_bc;
    const uint16_t* lut_lane = stage_lut_8k<Bits>(F, s_lut16, threadIdx.x, lane);
    const float inv_alpha = F->inv_alpha;
    const uint32_t packed = tfq3_packed_lane(lane);
    uint32_t w0[wpb];
    // Reloading the first tile inside c0 for wide pipelines avoids retaining
    // both w0 and the rotating wc/wn pair through every K iteration.
    constexpr bool reload = Reload && DoubleBuf && Bits >= 3;
    if (!reload && bc0 < bc1) tfq3_direct_fp8::load_packed_k128<Bits>(w + static_cast<uint64_t>(bc0) * (wpb * 32u), packed, w0);
    const uint32_t st0 = tfq3_init_st<Bits>(w, bc0, packed);
    tfq3d::l2_prefetch<wpb>(w, bc0 + 1u, bc1, lane);
    __syncthreads();
    const uint32_t g = lane >> 2, t = lane & 3u;
    for (uint32_t c0 = 0; c0 < cnt; c0 += tfq3d::kMMA) {
        const uint32_t mc = min(static_cast<uint32_t>(tfq3d::kMMA), cnt - c0);
        const uint32_t row_g = g < mc ? (mem[c0 + g] / slot_stride) : 0u;
        const uint8_t* xm_fp8 = g < mc ? (X_fp8 + static_cast<uint64_t>(row_g) * dims) : nullptr;
        const float*   xm_sc  = g < mc ? (X_scales + static_cast<uint64_t>(row_g) * n_bc) : nullptr;
        float acc[4];
        if (reload && bc0 < bc1) tfq3_direct_fp8::load_packed_k128<Bits>(w + static_cast<uint64_t>(bc0) * (wpb * 32u), packed, w0);
        mv_fp8<Bits, DoubleBuf>(w, scp, bc0, bc1, lut_lane, inv_alpha, xm_fp8, xm_sc, lane, w0, st0, acc);
        if (ks != 0u) {
#pragma unroll
            for (int i = 0; i < 4; ++i) part[sl][ks - 1][i][lane] = acc[i];
        }
        __syncthreads();
        if (ks == 0u) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int k = 0; k < KS - 1; ++k) acc[i] += part[sl][k][i][lane];
            }
#pragma unroll
            for (uint32_t j = 0; j < 2u; ++j) {
                const uint32_t m = 2u * t + j;
                if (m < mc) {
                    float* o = raw + (static_cast<uint64_t>(mem[c0 + m]) * 2u + mat) * inter + br * 128u + sg * 16u + g;
                    o[0] = acc[j];
                    o[8] = acc[2 + j];
                }
            }
        }
        __syncthreads();
    }
}

template <bool Adapted = false, bool Pipe = false>
__device__ __forceinline__ void gu_fused_fp8_impl(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const DirectFp8Tables* __restrict__ F,
    const __half* __restrict__ X_rot, const uint8_t* __restrict__ X_fp8, const float* __restrict__ X_scales,
    const uint32_t* __restrict__ place_expert, const uint32_t* __restrict__ place_count,
    const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t slot_stride, uint32_t routed_experts,
    float* __restrict__ raw, __half* __restrict__ act_rot, uint8_t* __restrict__ act_fp8, float* __restrict__ act_scales,
    uint32_t* __restrict__ ready, uint32_t dims, uint32_t inter, float lim, uint32_t act_mode,
    const __nv_bfloat16* __restrict__ delta = nullptr, __nv_bfloat16* __restrict__ shared_act = nullptr
) {
    using namespace tfq3d;
    constexpr int KS = kGuKS, SPB = kGuSPB;
    __shared__ float part[SPB][kGuKP][4][32];
    __shared__ __align__(16) union {
        uint16_t fp8_lut[4096];
        struct {
            uint32_t lut[1024];
            uint2    c64[64];
        } pwv3;
    } tbl;
    __shared__ uint32_t s_last;

    pdl_wait();
    uint32_t place, mat, sp;
    gu_block(place, mat, sp);
    if (place >= n_places[0]) return;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, ks = warp % KS, sl = warp / KS;
    const uint32_t strip = sp * SPB + sl, br = strip >> 3, sg = strip & 7u;
    const uint32_t eid = place_expert[place];
    const Tfq3ExpertMeta em = metas[eid];
    const uint32_t cnt = place_count[place];
    const uint32_t* mem = place_members + static_cast<uint64_t>(place) * mstride;
    const bool is_shared = (eid == routed_experts);

    if (is_shared) {
        if (em.b_bits == 4u) {
            gu_stage<4u, false, false>(W, scales, em, T, X_rot, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, warp, lane, ks, sl, part, tbl.pwv3.lut, tbl.pwv3.c64);
        } else if (em.b_bits == 5u) {
            gu_stage<5u, false, false>(W, scales, em, T, X_rot, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, warp, lane, ks, sl, part, tbl.pwv3.lut, tbl.pwv3.c64);
        } else if (em.b_bits == 3u) {
            gu_stage<3u, false, false>(W, scales, em, T, X_rot, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, warp, lane, ks, sl, part, tbl.pwv3.lut, tbl.pwv3.c64);
        } else {
            gu_stage<2u, TFQ3D_2B_DBUF_GU != 0, false>(W, scales, em, T, X_rot, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, warp, lane, ks, sl, part, tbl.pwv3.lut, tbl.pwv3.c64);
        }
    } else {
        if (em.b_bits == 2u) {
            gu_stage_fp8<2u, TFQ3D_2B_DBUF_GU != 0>(W, scales, em, F, X_fp8, X_scales, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, lane, ks, sl, part, tbl.fp8_lut);
        } else if (em.b_bits == 3u) {
            gu_stage_fp8<3u, Pipe, !Adapted>(W, scales, em, F, X_fp8, X_scales, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, lane, ks, sl, part, tbl.fp8_lut);
        } else if (em.b_bits == 4u) {
            gu_stage_fp8<4u, Pipe, !Adapted>(W, scales, em, F, X_fp8, X_scales, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, lane, ks, sl, part, tbl.fp8_lut);
        }
    }

    // Avoid keeping per-thread br live across the entire MMA dispatch.
    // gu_block packs both projections of every band into 2*(8/SPB) grid rows.
    uint32_t band = br;
    if constexpr (Pipe) {
        asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(band));
        band /= 2u * (8u / SPB);
    }
    const uint32_t nbands = inter >> 7, arrivals = 2u * 8u / SPB;
    ticket_lane_fence();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t* c = ready + static_cast<uint64_t>(place) * nbands + band;
        const uint32_t old = ticket(c);
        s_last = old == arrivals - 1u;
        if (s_last) ticket_reset(c);
    }
    __syncthreads();
    if (!s_last) return;
    ticket_lane_fence();

    const uint32_t r0 = band * 128u, nw = blockDim.x >> 5;
    for (uint32_t m = warp; m < cnt; m += nw) {
        const uint32_t p = mem[m];
        const float* tg_g = raw + (static_cast<uint64_t>(p) * 2u + 0u) * inter + r0;
        const float* tg_u = raw + (static_cast<uint64_t>(p) * 2u + 1u) * inter + r0;
        float4 gv = make_float4(__ldcg(tg_g + lane), __ldcg(tg_g + lane + 32u), __ldcg(tg_g + lane + 64u), __ldcg(tg_g + lane + 96u));
        float4 uv = make_float4(__ldcg(tg_u + lane), __ldcg(tg_u + lane + 32u), __ldcg(tg_u + lane + 64u), __ldcg(tg_u + lane + 96u));
        tfq3_fwht128_simd4(gv, lane);
        tfq3_fwht128_simd4(uv, lane);
        float4 z;
        if (Adapted && is_shared) {
            const uint32_t row = p / slot_stride;
            const auto* dg = delta + static_cast<uint64_t>(row) * 2u * inter;
            auto* act = shared_act + static_cast<uint64_t>(row) * inter;
            z.x = shared_lora_glu(gv.x, uv.x, r0 + lane + 0u, dg, act, inter, lim, act_mode);
            z.y = shared_lora_glu(gv.y, uv.y, r0 + lane + 32u, dg, act, inter, lim, act_mode);
            z.z = shared_lora_glu(gv.z, uv.z, r0 + lane + 64u, dg, act, inter, lim, act_mode);
            z.w = shared_lora_glu(gv.w, uv.w, r0 + lane + 96u, dg, act, inter, lim, act_mode);
        } else {
            z.x = tfq3_glu(gv.x * tfq3_sgn(0x9E3779B9u, r0 + lane + 0u), uv.x * tfq3_sgn(0x9E3779B9u, r0 + lane + 0u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 0u);
            z.y = tfq3_glu(gv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), uv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 32u);
            z.z = tfq3_glu(gv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), uv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 64u);
            z.w = tfq3_glu(gv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), uv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 96u);
        }
        tfq3_fwht128_simd4(z, lane);
        if (is_shared) {
            __half* dst = act_rot + static_cast<uint64_t>(p) * inter + r0;
            dst[lane + 0u]  = __float2half(z.x);
            dst[lane + 32u] = __float2half(z.y);
            dst[lane + 64u] = __float2half(z.z);
            dst[lane + 96u] = __float2half(z.w);
        } else {
            float peak = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, d));
            const float sc  = peak > 1e-30f ? (peak * (1.0f / 448.0f)) : 1.0f;
            const float inv = __frcp_rn(sc);
            const uint16_t p01 = tfq3_direct_fp8::pack2_e4m3(z.x * inv, z.y * inv);
            const uint16_t p23 = tfq3_direct_fp8::pack2_e4m3(z.z * inv, z.w * inv);
            uint8_t* dst = act_fp8 + static_cast<uint64_t>(p) * inter + r0;
            dst[lane + 0u]  = static_cast<uint8_t>(p01 & 0xffu);
            dst[lane + 32u] = static_cast<uint8_t>(p01 >> 8);
            dst[lane + 64u] = static_cast<uint8_t>(p23 & 0xffu);
            dst[lane + 96u] = static_cast<uint8_t>(p23 >> 8);
            if (lane == 0u) {
                act_scales[static_cast<uint64_t>(p) * nbands + band] = sc;
            }
        }
    }
}

template <uint32_t Bits, bool DoubleBuf>
__device__ __forceinline__ void down_stage_fp8(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta& em,
    const DirectFp8Tables* __restrict__ F, const uint8_t* __restrict__ act_fp8, const float* __restrict__ act_scales,
    uint32_t cnt, const uint32_t* __restrict__ mem, uint32_t top_k, uint32_t slot_stride, uint32_t shared_fused,
    float* __restrict__ ey, uint32_t dims, uint32_t inter, const int32_t* __restrict__ picks,
    const float* __restrict__ wts, uint32_t pick_stride, uint32_t routed_experts, float* __restrict__ shared,
    float* __restrict__ out, uint32_t* __restrict__ ready, const uint32_t* __restrict__ row_need,
    uint32_t br0, uint32_t br1, uint32_t nbands, uint32_t warp, uint32_t lane, uint32_t ks, uint32_t sg,
    float (&part)[8][tfq3d::kDnKP][4][32], float (&tg_y)[tfq3d::kMMA][128], uint16_t* s_lut16, uint32_t* s_done
) {
    using namespace tfq3d;
    constexpr int KS = kDnKS;
    constexpr uint32_t wpb = Bits * 2u;
    const uint32_t n_bc = inter >> 7, kp = (n_bc + KS - 1) / KS;
    const uint32_t bc0 = min(ks * kp, n_bc), bc1 = min(bc0 + kp, n_bc);
    const uint32_t* wd = W + em.down_word_off + static_cast<uint64_t>(sg) * n_bc * wpb * 32ull;
    const uint64_t band_words = 8ull * n_bc * wpb * 32ull;
    const uint16_t* lut_lane = stage_lut_8k<Bits>(F, s_lut16, threadIdx.x, lane);
    const float inv_alpha = F->inv_alpha;
    const uint32_t packed = tfq3_packed_lane(lane);
    uint32_t w0[wpb];
    if (bc0 < bc1) tfq3_direct_fp8::load_packed_k128<Bits>(wd + br0 * band_words + static_cast<uint64_t>(bc0) * (wpb * 32u), packed, w0);
    uint32_t st0 = tfq3_init_st<Bits>(wd + br0 * band_words, bc0, packed);
    l2_prefetch<wpb>(wd + br0 * band_words, bc0 + 1u, bc1, lane);
    for (uint32_t br = br0 + 1u; br < br1; ++br) l2_prefetch<wpb>(wd + br * band_words, bc0, bc1, lane);
    __syncthreads();
    const uint32_t g = lane >> 2, t = lane & 3u;
    for (uint32_t br = br0; br < br1; ++br) {
        const uint32_t r0 = br * 128u;
        const uint32_t* w = wd + br * band_words;
        const __half* scp = scales + em.down_sc_off + static_cast<uint64_t>(br) * n_bc;
        if (br != br0) {
            if (bc0 < bc1) tfq3_direct_fp8::load_packed_k128<Bits>(w + static_cast<uint64_t>(bc0) * (wpb * 32u), packed, w0);
            st0 = tfq3_init_st<Bits>(w, bc0, packed);
        }
        for (uint32_t c0 = 0; c0 < cnt; c0 += kMMA) {
            const uint32_t mc = min(static_cast<uint32_t>(kMMA), cnt - c0);
            const uint32_t mem_g = g < mc ? mem[c0 + g] : 0u;
            const uint8_t* xm_fp8 = g < mc ? (act_fp8 + static_cast<uint64_t>(mem_g) * inter) : nullptr;
            const float*   xm_sc  = g < mc ? (act_scales + static_cast<uint64_t>(mem_g) * n_bc) : nullptr;
            float acc[4];
            mv_fp8<Bits, DoubleBuf>(w, scp, bc0, bc1, lut_lane, inv_alpha, xm_fp8, xm_sc, lane, w0, st0, acc);
            if (ks != 0u) {
#pragma unroll
                for (int i = 0; i < 4; ++i) part[sg][ks - 1][i][lane] = acc[i];
            }
            if constexpr (KS > 1) __syncthreads();
            if (ks == 0u) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int k = 0; k < KS - 1; ++k) acc[i] += part[sg][k][i][lane];
                }
#pragma unroll
                for (uint32_t j = 0; j < 2u; ++j) {
                    const uint32_t m = 2u * t + j;
                    if (m < mc) { tg_y[m][sg * 16u + g] = acc[j]; tg_y[m][sg * 16u + g + 8u] = acc[2 + j]; }
                }
            }
            __syncthreads();
            for (uint32_t m = warp; m < mc; m += 8u * KS) {
                float4 v = make_float4(tg_y[m][lane], tg_y[m][lane + 32u], tg_y[m][lane + 64u], tg_y[m][lane + 96u]);
                tfq3_fwht128_simd4(v, lane);
                const uint32_t pr = mem[c0 + m], row = pr / slot_stride, s = pr - row * slot_stride;
                float* base = (s < top_k)
                    ? (ey + (static_cast<uint64_t>(row) * top_k + s) * dims + r0)
                    : (shared + static_cast<uint64_t>(row) * dims + r0);
                if (s < top_k || (shared_fused && shared)) {
                    base[lane + 0u]  = v.x * tfq3_sgn(0x9E3779B9u, r0 + lane + 0u);
                    base[lane + 32u] = v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u);
                    base[lane + 64u] = v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u);
                    base[lane + 96u] = v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u);
                }
            }
            ticket_lane_fence();
            __syncthreads();
            if (threadIdx.x < mc) {
                const uint32_t row = mem[c0 + threadIdx.x] / slot_stride, need = row_need[row];
                uint32_t* c = ready + static_cast<uint64_t>(row) * nbands + br;
                const uint32_t old = ticket(c);
                s_done[threadIdx.x] = old == need - 1u;
                if (old == need - 1u) ticket_reset(c);
            }
            __syncthreads();
            for (uint32_t m = warp; m < mc; m += 8u * KS) {
                if (!s_done[m]) continue;
                ticket_lane_fence();
                const uint32_t row = mem[c0 + m] / slot_stride;
                const float* wr = wts + static_cast<uint64_t>(row) * pick_stride;
                const int32_t* pk = picks + static_cast<uint64_t>(row) * pick_stride;
                combine_band(ey, shared, out, pk, wr, row, top_k, routed_experts, dims, r0, lane);
            }
            __syncthreads();
        }
    }
}

}  // namespace tfq3d_fp8

extern "C" {

__global__ void __launch_bounds__(256) tf_tfq3d_prep_v3_fp8(
    const __nv_bfloat16* __restrict__ x, uint32_t ldx,
    __half* __restrict__ x_rot, uint8_t* __restrict__ x_fp8, float* __restrict__ x_scales,
    uint32_t dims, const int32_t* __restrict__ picks,
    uint32_t rows, uint32_t routed_slots, uint32_t pick_stride, uint32_t routed_experts, uint32_t shared_fused, uint32_t mstride,
    uint32_t* __restrict__ place_expert, uint32_t* __restrict__ place_count, uint32_t* __restrict__ place_members,
    uint32_t* __restrict__ n_places, uint32_t* __restrict__ row_need, uint32_t* __restrict__ ready_gu, uint32_t n_gu,
    uint32_t* __restrict__ ready_dn, uint32_t n_dn
) {
    tfq3d::pdl_wait();
#if TFQ3D_PREP_ZERO
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, n = gridDim.x * blockDim.x; i < n_gu + n_dn; i += n) {
        if (i < n_gu) ready_gu[i] = 0u;
        else ready_dn[i - n_gu] = 0u;
    }
#endif
    if (blockIdx.x > 0) {
        const uint32_t nb = dims >> 7, idx = (blockIdx.x - 1u) * 8u + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
        if (idx >= nb * rows) return;
        const uint32_t r = idx / nb, bc = idx - r * nb, c0 = bc * 128u;
        const __nv_bfloat16* src = x + static_cast<uint64_t>(r) * ldx + c0;
        float4 v = make_float4(
            __bfloat162float(src[lane + 0u])  * tfq3_sgn(0x12345678u, c0 + lane + 0u),
            __bfloat162float(src[lane + 32u]) * tfq3_sgn(0x12345678u, c0 + lane + 32u),
            __bfloat162float(src[lane + 64u]) * tfq3_sgn(0x12345678u, c0 + lane + 64u),
            __bfloat162float(src[lane + 96u]) * tfq3_sgn(0x12345678u, c0 + lane + 96u));
        tfq3_fwht128_simd4(v, lane);
        __half* dst_h = x_rot + static_cast<uint64_t>(r) * dims + c0;
        dst_h[lane + 0u]  = __float2half(v.x);
        dst_h[lane + 32u] = __float2half(v.y);
        dst_h[lane + 64u] = __float2half(v.z);
        dst_h[lane + 96u] = __float2half(v.w);

        float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, d));
        const float sc  = peak > 1e-30f ? (peak * (1.0f / 448.0f)) : 1.0f;
        const float inv = __frcp_rn(sc);
        const uint16_t p01 = tfq3_direct_fp8::pack2_e4m3(v.x * inv, v.y * inv);
        const uint16_t p23 = tfq3_direct_fp8::pack2_e4m3(v.z * inv, v.w * inv);
        uint8_t* dst_8 = x_fp8 + static_cast<uint64_t>(r) * dims + c0;
        dst_8[lane + 0u]  = static_cast<uint8_t>(p01 & 0xffu);
        dst_8[lane + 32u] = static_cast<uint8_t>(p01 >> 8);
        dst_8[lane + 64u] = static_cast<uint8_t>(p23 & 0xffu);
        dst_8[lane + 96u] = static_cast<uint8_t>(p23 >> 8);
        if (lane == 0u) {
            x_scales[static_cast<uint64_t>(r) * nb + bc] = sc;
        }
        return;
    }
    const uint32_t total_experts = routed_experts + (shared_fused ? 1u : 0u);
    __shared__ uint32_t seen[1024], place_of[1024];
    for (uint32_t e = threadIdx.x; e < total_experts; e += blockDim.x) seen[e] = 0u;
    for (uint32_t r = threadIdx.x; r < rows; r += blockDim.x) {
        const int32_t* pk = picks + static_cast<uint64_t>(r) * pick_stride;
        uint32_t n = shared_fused ? 1u : 0u;
        for (uint32_t q = 0; q < routed_slots; ++q) n += pk[q] >= 0 && static_cast<uint32_t>(pk[q]) < routed_experts;
        row_need[r] = n;
    }
    __syncthreads();
    if (threadIdx.x >= 32u) return;
    const uint32_t lane = threadIdx.x, lt = (1u << lane) - 1u;
    const uint32_t slots_total = routed_slots + (shared_fused ? 1u : 0u), P = rows * slots_total;
    uint32_t np = 0;
    for (uint32_t p0 = 0; p0 < P; p0 += 32u) {
        const uint32_t p = p0 + lane;
        int32_t e = -1;
        if (p < P) {
            const uint32_t r = p / slots_total, s = p - r * slots_total;
            if (s < routed_slots) {
                const int32_t v = picks[static_cast<uint64_t>(r) * pick_stride + s];
                if (v >= 0 && static_cast<uint32_t>(v) < routed_experts) e = v;
            } else {
                e = static_cast<int32_t>(routed_experts);
            }
        }
        const uint32_t peers = __match_any_sync(0xFFFFFFFFu, e);
        const uint32_t rank = e >= 0 ? seen[e] + __popc(peers & lt) : 0u;
        const bool lead = e >= 0 && rank == 0u;
        const uint32_t leads = __ballot_sync(0xFFFFFFFFu, lead);
        if (lead) {
            const uint32_t pl = np + __popc(leads & lt);
            place_of[e] = pl;
            place_expert[pl] = static_cast<uint32_t>(e);
        }
        np += __popc(leads);
        __syncwarp();
        if (e >= 0) {
            place_members[static_cast<uint64_t>(place_of[e]) * mstride + rank] = p;
            if ((peers >> lane) == 1u) seen[e] += __popc(peers);
        }
        __syncwarp();
    }
    for (uint32_t e = lane; e < total_experts; e += 32u)
        if (seen[e]) place_count[place_of[e]] = seen[e];
    if (lane == 0) n_places[0] = np;
}

__global__ void __launch_bounds__(256, TFQ3D_GU_MINB) tf_tfq3d_direct_fp8_gu_fused(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const DirectFp8Tables* __restrict__ F,
    const __half* __restrict__ X_rot, const uint8_t* __restrict__ X_fp8, const float* __restrict__ X_scales,
    const uint32_t* __restrict__ place_expert, const uint32_t* __restrict__ place_count,
    const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t slot_stride, uint32_t routed_experts,
    float* __restrict__ raw, __half* __restrict__ act_rot, uint8_t* __restrict__ act_fp8, float* __restrict__ act_scales,
    uint32_t* __restrict__ ready, uint32_t dims, uint32_t inter, float lim, uint32_t act_mode
) {
    tfq3d_fp8::gu_fused_fp8_impl<false>(
        W, scales, metas, T, F, X_rot, X_fp8, X_scales, place_expert, place_count, place_members, n_places,
        mstride, slot_stride, routed_experts, raw, act_rot, act_fp8, act_scales, ready, dims, inter, lim, act_mode);
}

__global__ void __launch_bounds__(256, TFQ3D_GU_MINB) tf_tfq3d_direct_fp8_gu_fused_adapted(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const DirectFp8Tables* __restrict__ F,
    const __half* __restrict__ X_rot, const uint8_t* __restrict__ X_fp8, const float* __restrict__ X_scales,
    const uint32_t* __restrict__ place_expert, const uint32_t* __restrict__ place_count,
    const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t slot_stride, uint32_t routed_experts,
    float* __restrict__ raw, __half* __restrict__ act_rot, uint8_t* __restrict__ act_fp8, float* __restrict__ act_scales,
    uint32_t* __restrict__ ready, uint32_t dims, uint32_t inter, float lim, uint32_t act_mode,
    const __nv_bfloat16* __restrict__ delta, __nv_bfloat16* __restrict__ shared_act
) {
    tfq3d_fp8::gu_fused_fp8_impl<true>(
        W, scales, metas, T, F, X_rot, X_fp8, X_scales, place_expert, place_count, place_members, n_places,
        mstride, slot_stride, routed_experts, raw, act_rot, act_fp8, act_scales, ready, dims, inter, lim, act_mode,
        delta, shared_act);
}

__global__ void __launch_bounds__(256, 3) tf_tfq3d_direct_fp8_gu_fused_dw_opt(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const DirectFp8Tables* __restrict__ F,
    const __half* __restrict__ X_rot, const uint8_t* __restrict__ X_fp8, const float* __restrict__ X_scales,
    const uint32_t* __restrict__ place_expert, const uint32_t* __restrict__ place_count,
    const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t slot_stride, uint32_t routed_experts,
    float* __restrict__ raw, __half* __restrict__ act_rot, uint8_t* __restrict__ act_fp8, float* __restrict__ act_scales,
    uint32_t* __restrict__ ready, uint32_t dims, uint32_t inter, float lim, uint32_t act_mode
) {
    tfq3d_fp8::gu_fused_fp8_impl<false, true>(
        W, scales, metas, T, F, X_rot, X_fp8, X_scales, place_expert, place_count, place_members, n_places,
        mstride, slot_stride, routed_experts, raw, act_rot, act_fp8, act_scales, ready, dims, inter, lim, act_mode);
}

__global__ void __launch_bounds__(256, 3) tf_tfq3d_direct_fp8_gu_fused_adapted_dw_opt(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const DirectFp8Tables* __restrict__ F,
    const __half* __restrict__ X_rot, const uint8_t* __restrict__ X_fp8, const float* __restrict__ X_scales,
    const uint32_t* __restrict__ place_expert, const uint32_t* __restrict__ place_count,
    const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t slot_stride, uint32_t routed_experts,
    float* __restrict__ raw, __half* __restrict__ act_rot, uint8_t* __restrict__ act_fp8, float* __restrict__ act_scales,
    uint32_t* __restrict__ ready, uint32_t dims, uint32_t inter, float lim, uint32_t act_mode,
    const __nv_bfloat16* __restrict__ delta, __nv_bfloat16* __restrict__ shared_act
) {
    tfq3d_fp8::gu_fused_fp8_impl<true, true>(
        W, scales, metas, T, F, X_rot, X_fp8, X_scales, place_expert, place_count, place_members, n_places,
        mstride, slot_stride, routed_experts, raw, act_rot, act_fp8, act_scales, ready, dims, inter, lim, act_mode,
        delta, shared_act);
}

__global__ void __launch_bounds__(TFQ3D_DN_THREADS, TFQ3D_DN_MINB) tf_tfq3d_direct_fp8_down_k1_fused(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const DirectFp8Tables* __restrict__ F,
    const __half* __restrict__ act_rot, const uint8_t* __restrict__ act_fp8, const float* __restrict__ act_scales,
    const uint32_t* __restrict__ place_expert, const uint32_t* __restrict__ place_count,
    const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, uint32_t slot_stride, uint32_t shared_fused,
    float* __restrict__ ey, uint32_t dims, uint32_t inter, const int32_t* __restrict__ picks,
    const float* __restrict__ wts, uint32_t pick_stride, uint32_t routed_experts, float* __restrict__ shared,
    float* __restrict__ out, uint32_t* __restrict__ ready, uint32_t rows, const uint32_t* __restrict__ row_need,
    uint32_t first
) {
    using namespace tfq3d;
    constexpr int KS = kDnKS;
    constexpr uint32_t BPB = TFQ3D_DN_BPB;
    __shared__ float part[8][kDnKP][4][32];
    __shared__ float tg_y[kMMA][128];
    __shared__ __align__(16) union {
        uint16_t fp8_lut[4096];
        struct {
            uint32_t lut[1024];
            uint2    c64[64];
        } pwv3;
    } tbl;
    __shared__ uint32_t s_done[kMMA];

    uint32_t place, band;
    down_block(place, band);
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, ks = warp % KS, sg = warp / KS, nbands = dims >> 7;
    const uint32_t br0 = band * BPB, br1 = min(br0 + BPB, nbands);
    pdl_wait();
    if (!shared_fused && first && place < rows && row_need[place] == 0u) {
        const float w6 = wts[static_cast<uint64_t>(place) * pick_stride + top_k];
        for (uint32_t br = br0; br < br1; ++br)
            for (uint32_t c = threadIdx.x; c < 128u; c += blockDim.x) {
                const uint64_t o = static_cast<uint64_t>(place) * dims + br * 128u + c;
                out[o] = __fmaf_rn(w6, shared ? shared[o] : 0.0f, 0.0f);
            }
    }
    if (place >= n_places[0]) return;
    const uint32_t eid = place_expert[place];
    const Tfq3ExpertMeta em = metas[eid];
    const uint32_t cnt = place_count[place];
    const uint32_t* mem = place_members + static_cast<uint64_t>(place) * mstride;
    const uint32_t db = tfq3_down_bits(em);
    if (eid == routed_experts) {
        if (db == 4u) {
            down_stage<4u, false, false>(W, scales, em, T, act_rot, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, tbl.pwv3.lut, tbl.pwv3.c64, s_done);
        } else if (db == 5u) {
            down_stage<5u, false, false>(W, scales, em, T, act_rot, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, tbl.pwv3.lut, tbl.pwv3.c64, s_done);
        } else if (db == 3u) {
            down_stage<3u, false, false>(W, scales, em, T, act_rot, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, tbl.pwv3.lut, tbl.pwv3.c64, s_done);
        } else {
            down_stage<2u, TFQ3D_2B_DBUF_DN != 0, false>(W, scales, em, T, act_rot, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, tbl.pwv3.lut, tbl.pwv3.c64, s_done);
        }
    } else {
        if (db == 2u) {
            tfq3d_fp8::down_stage_fp8<2u, TFQ3D_2B_DBUF_DN != 0>(W, scales, em, F, act_fp8, act_scales, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, tbl.fp8_lut, s_done);
        } else if (db == 3u) {
            tfq3d_fp8::down_stage_fp8<3u, false>(W, scales, em, F, act_fp8, act_scales, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, tbl.fp8_lut, s_done);
        } else if (db == 4u) {
            tfq3d_fp8::down_stage_fp8<4u, false>(W, scales, em, F, act_fp8, act_scales, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, tbl.fp8_lut, s_done);
        }
    }
}
}  // extern "C"
