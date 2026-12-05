// TFQ3 decode window for DeepSeek-V4.1 r23 (2/3/4/5-bit + per-expert down_bits via reserved[0]).
#include "tfq3_common.cuh"
#include "common/cp_async.cuh"

namespace tfq3d {

#ifndef TFQ3D_DN_KS
#define TFQ3D_DN_KS 1
#endif
#define TFQ3D_CAT3(a, b, c) a##b##c
#define TFQ3D_XCAT3(a, b, c) TFQ3D_CAT3(a, b, c)
#define TFQ3D_DN_NAME(bits) TFQ3D_XCAT3(tf_tfq3d_down_k, TFQ3D_DN_KS, _b##bits)
#define TFQ3D_DN_FUSED_NAME TFQ3D_XCAT3(tf_tfq3d_down_k, TFQ3D_DN_KS, _fused)
#ifndef TFQ3D_DN_MINB
#define TFQ3D_DN_MINB (TFQ3D_DN_KS == 1 ? 3 : 1)
#endif
#define TFQ3D_DN_THREADS (256 * TFQ3D_DN_KS)
#ifndef TFQ3D_GU_KS
#define TFQ3D_GU_KS 4
#endif
#define TFQ3D_GU_SPB (8 / TFQ3D_GU_KS)
constexpr int kGuKS = TFQ3D_GU_KS, kGuSPB = TFQ3D_GU_SPB, kDnKS = TFQ3D_DN_KS;
constexpr int kGuKP = kGuKS > 1 ? kGuKS - 1 : 1, kDnKP = kDnKS > 1 ? kDnKS - 1 : 1;
constexpr int kMMA = 8;

#ifndef TFQ3D_L2PF
#define TFQ3D_L2PF 0
#endif
#ifndef TFQ3D_DN_BPB
#define TFQ3D_DN_BPB 1
#endif
#ifndef TFQ3D_PREP_ZERO
#define TFQ3D_PREP_ZERO 1
#endif
#ifndef TFQ3D_GU_MINB
#define TFQ3D_GU_MINB 2
#endif
#ifndef TFQ3D_2B_DBUF_GU
#define TFQ3D_2B_DBUF_GU 1
#endif
#ifndef TFQ3D_2B_DBUF_DN
#define TFQ3D_2B_DBUF_DN 1
#endif

template <uint32_t NW>
__device__ __forceinline__ void l2_prefetch(const uint32_t* w, uint32_t bc0, uint32_t bc1, uint32_t lane) {
#if TFQ3D_L2PF
    if (bc1 <= bc0) return;
    for (uint32_t i = lane; i < (bc1 - bc0) * NW; i += 32u)
        asm volatile("prefetch.global.L2 [%0];\n" ::"l"(w + (static_cast<uint64_t>(bc0) * NW + i) * 32ull));
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t ticket(uint32_t* c) {
    uint32_t old;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("atom.acq_rel.gpu.add.u32 %0, [%1], 1;\n" : "=r"(old) : "l"(c) : "memory");
#else
    __threadfence();
    old = atomicAdd(c, 1u);
    __threadfence();
#endif
    return old;
}

__device__ __forceinline__ void ticket_reset(uint32_t* c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.gpu.u32 [%0], 0;\n" ::"l"(c) : "memory");
#else
    atomicExch(c, 0u);
#endif
}

__device__ __forceinline__ void sq8_4b(uint32_t& st, uint32_t wc, const uint32_t* lut, const uint2* c64,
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

__device__ __forceinline__ void sq8_5b(uint32_t& st, uint32_t hi8, uint32_t lo32, const uint32_t* lut, const uint2* c64,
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

// The CTA barriers surrounding each acq_rel GPU ticket publish all producer
// lanes to the issuing lane and distribute the last arriver's acquire to its
// consumers. With that hand-off the per-lane device fences are redundant.
__device__ __forceinline__ void ticket_lane_fence() {
#if !TFQ3_V4_DW || __CUDA_ARCH__ < 700
    __threadfence();
#endif
}

// These small tables are shared by every CTA. Let the async copies hit L1 as well as L2.
__device__ __forceinline__ void copy_table_chunk(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(tf_common::smem(dst)), "l"(src) : "memory");
#else
    tf_common::cp16(dst, src);
#endif
}

template <uint32_t BITS>
__device__ __forceinline__ void load_tables(const Tfq3Tables* __restrict__ T, uint32_t* lut, uint2* c64, uint32_t tid) {
    const uint32_t* src = BITS == 2u ? T->lut2_u32 : (BITS == 3u ? T->lut3_u32 : (BITS == 4u ? T->lut4_u32 : T->lut5_u32));
    const uint2* csrc = BITS == 2u ? T->c64_2 : (BITS == 3u ? T->c64_3 : (BITS == 4u ? T->c64_4 : T->c64_5));
    constexpr uint32_t n = (BITS == 2u || BITS == 3u) ? 256u : 1024u;
    // All launch shapes have at least 256 threads, enough for the 1024-entry LUT.
    if (tid < n / 4u) copy_table_chunk(lut + 4u * tid, src + 4u * tid);
    if (tid < 32u) copy_table_chunk(c64 + 2u * tid, csrc + 2u * tid);
    tf_common::cp_commit();
}

// Keep the low-bit codebooks below the shared-memory budget for three CTAs.
// Vector stores populate adjacent replicas; lanes choose a replica once per strip.
constexpr unsigned centroid_replicas = 16, affine_replicas = 8;

template <uint32_t Bits, bool Replicated>
__device__ __forceinline__ void stage_decode_tables(const Tfq3Tables* T, uint32_t*& lut, uint2*& affine) {
    if constexpr (Replicated && Bits <= 3) {
        const unsigned tid = threadIdx.x;
        auto* dst = reinterpret_cast<uint4*>(lut);
        // Consecutive threads fill consecutive vectors, including across warp boundaries.
        for (unsigned i = tid; i < 256 * centroid_replicas / 4; i += 256) {
            const unsigned entry = i / (centroid_replicas / 4);
            const uint32_t c = (Bits == 2 ? T->lut2_u32 : T->lut3_u32)[entry];
            dst[i] = make_uint4(c, c, c, c);
        }
        for (unsigned i = tid; i < 64 * affine_replicas / 2; i += 256) {
            const uint2 a = (Bits == 2 ? T->c64_2 : T->c64_3)[i / (affine_replicas / 2)];
            reinterpret_cast<uint4*>(affine)[i] = make_uint4(a.x, a.y, a.x, a.y);
        }
        lut += tid % centroid_replicas;
        affine += tid % affine_replicas;
    } else {
        load_tables<Bits>(T, lut, affine, threadIdx.x);
    }
}

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a2), "r"(a3), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

template <uint32_t BITS, bool DOUBLE_BUF = true, bool Replicated = false>
__device__ __forceinline__ void mv(const uint32_t* __restrict__ w_base, const __half* __restrict__ sc_base, uint32_t bc0,
                                    uint32_t bc1, const uint32_t* lut, const uint2* c64, const __half* __restrict__ xm,
                                    uint32_t lane, const uint32_t (&w0)[BITS * 2u], uint32_t st0, float (&acc)[4]) {
    constexpr uint32_t NW = BITS * 2u;
    const uint32_t boff = (lane & 3u) * 4u;
    uint32_t st = st0;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    uint32_t wc[NW];
#pragma unroll
    for (uint32_t i = 0u; i < NW; ++i) wc[i] = w0[i];
    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        uint32_t wn[DOUBLE_BUF ? NW : 1u];
        if constexpr (DOUBLE_BUF) {
            if (bc + 1u < bc1) tfq3_load_words<BITS>(w_base, bc + 1u, tfq3_packed_lane(lane), wn);
        } else {
            if (bc > bc0) tfq3_load_words<BITS>(w_base, bc, tfq3_packed_lane(lane), wc);
        }
        const float sc = __half2float(__ldg(&sc_base[bc]));
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        __half2 q0a, q0b, q1a, q1b;
#define TFQ3DW_MMA(k0)                                                                                     \
    {                                                                                                      \
        const uint32_t a0 = h2u(q0a), a1 = h2u(q1a);                                                       \
        const uint32_t a2 = h2u(q0b), a3 = h2u(q1b);                                                       \
        uint2 bx = make_uint2(0u, 0u);                                                                     \
        if (xm) bx = *reinterpret_cast<const uint2*>(xm + (k0) + boff);                                    \
        mma16816(d, a0, a1, a2, a3, bx.x, bx.y);                                                           \
    }
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t kb = (bc << 7) + (h << 6);
            if constexpr (BITS <= 3u) {
#pragma unroll
                for (uint32_t j = 0; j < 4; ++j) {
                    tfq3_decode_mma<BITS, false, Replicated ? centroid_replicas : 1, Replicated ? affine_replicas : 1>(wc, st, h * 4 + j, lut, c64, q0a, q0b, q1a, q1b);
                    TFQ3DW_MMA(kb + 16u * j)
                }
            } else if constexpr (BITS == 4u) {
                sq8_4b(st, wc[h * 4u + 0u], lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 0u)
                sq8_4b(st, wc[h * 4u + 1u], lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 16u)
                sq8_4b(st, wc[h * 4u + 2u], lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 32u)
                sq8_4b(st, wc[h * 4u + 3u], lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 48u)
            } else {
                const uint32_t w0 = wc[h * 5u], w1 = wc[h * 5u + 1u], w2 = wc[h * 5u + 2u], w3 = wc[h * 5u + 3u], w4 = wc[h * 5u + 4u];
                sq8_5b(st, w0 >> 24, (w0 << 8) | (w1 >> 24), lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 0u)
                sq8_5b(st, (w1 >> 16) & 255u, (w1 << 16) | (w2 >> 16), lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 16u)
                sq8_5b(st, (w2 >> 8) & 255u, (w2 << 24) | (w3 >> 8), lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 32u)
                sq8_5b(st, w3 & 255u, w4, lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 48u)
            }
        }
        if constexpr (BITS <= 3u) st = wc[NW - 1u];
#undef TFQ3DW_MMA
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = fmaf(d[i], sc, acc[i]);
        if constexpr (DOUBLE_BUF) {
#pragma unroll
            for (uint32_t i = 0u; i < NW; ++i) wc[i] = wn[i];
        }
    }
}

// Schedule the gate and up strips of one expert band consecutively. These
// CTAs share a completion ticket and the last one consumes both projections.
__device__ __forceinline__ void gu_block(uint32_t& place, uint32_t& mat, uint32_t& sp) {
    constexpr uint32_t strips = 8 / kGuSPB;
    const uint32_t group = (blockIdx.y % (2 * strips)) * gridDim.x + blockIdx.x;
    place = group / (2 * strips);
    mat = (group / strips) & 1u;
    sp = (blockIdx.y / (2 * strips)) * strips + group % strips;
}

template <uint32_t BITS>
__device__ __forceinline__ void gu_impl(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, float* __restrict__ raw, __half* __restrict__ act_rot, uint32_t* __restrict__ ready,
    uint32_t dims, uint32_t inter, float lim, uint32_t act_mode) {
    using namespace tfq3d;
    constexpr int KS = kGuKS, SPB = kGuSPB;
    __shared__ float part[SPB][kGuKP][4][32];
    __shared__ __align__(16) uint32_t s_lut[1024];
    __shared__ __align__(16) uint2 s_c64[64];
    __shared__ uint32_t s_last;
    pdl_wait();
    uint32_t place, mat, sp;
    gu_block(place, mat, sp);
    if (place >= n_places[0]) return;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, ks = warp % KS, sl = warp / KS;
    const uint32_t strip = sp * SPB + sl, br = strip >> 3, sg = strip & 7u;
    const Tfq3ExpertMeta em = metas[place_expert[place]];
    if (em.b_bits != BITS) return;
    constexpr uint32_t wpb = BITS * 2u;
    const uint32_t n_bc = dims >> 7, kp = (n_bc + KS - 1) / KS;
    const uint32_t bc0 = min(ks * kp, n_bc), bc1 = min(bc0 + kp, n_bc);
    const uint32_t* w = W + (mat ? em.up_word_off : em.gate_word_off) + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const __half* scp = scales + (mat ? em.up_sc_off : em.gate_sc_off) + static_cast<uint64_t>(br) * n_bc;
    const uint32_t cnt = place_count[place];
    const uint32_t* mem = place_members + static_cast<uint64_t>(place) * mstride;
    load_tables<BITS>(T, s_lut, s_c64, threadIdx.x);
    uint32_t w0[wpb];
    if (bc0 < bc1) tfq3_load_words<BITS>(w, bc0, tfq3_packed_lane(lane), w0);
    const uint32_t st0 = tfq3_init_st<BITS>(w, bc0, tfq3_packed_lane(lane));
    l2_prefetch<wpb>(w, bc0 + 1u, bc1, lane);
    tf_common::cp_wait<0>();
    __syncthreads();
    const uint32_t g = lane >> 2, t = lane & 3u;
    for (uint32_t c0 = 0; c0 < cnt; c0 += kMMA) {
        const uint32_t mc = min(static_cast<uint32_t>(kMMA), cnt - c0);
        const __half* xm = g < mc ? X_rot + static_cast<uint64_t>(mem[c0 + g] / top_k) * dims : nullptr;
        float acc[4];
        mv<BITS>(w, scp, bc0, bc1, s_lut, s_c64, xm, lane, w0, st0, acc);
        if (ks != 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) part[sl][ks - 1][i][lane] = acc[i];
        }
        __syncthreads();
        if (ks == 0) {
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
    const uint32_t nbands = inter >> 7, arrivals = 2u * 8u / SPB;
    ticket_lane_fence();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t* c = ready + static_cast<uint64_t>(place) * nbands + br;
        const uint32_t old = ticket(c);
        s_last = old == arrivals - 1u;
        if (s_last) ticket_reset(c);
    }
    __syncthreads();
    if (!s_last) return;
    ticket_lane_fence();
    const uint32_t r0 = br * 128u, nw = blockDim.x >> 5;
    for (uint32_t m = warp; m < cnt; m += nw) {
        const uint32_t p = mem[m];
        const float* tg_g = raw + (static_cast<uint64_t>(p) * 2u + 0u) * inter + r0;
        const float* tg_u = raw + (static_cast<uint64_t>(p) * 2u + 1u) * inter + r0;
        float4 gv = make_float4(__ldcg(tg_g + lane), __ldcg(tg_g + lane + 32u), __ldcg(tg_g + lane + 64u), __ldcg(tg_g + lane + 96u));
        float4 uv = make_float4(__ldcg(tg_u + lane), __ldcg(tg_u + lane + 32u), __ldcg(tg_u + lane + 64u), __ldcg(tg_u + lane + 96u));
        tfq3_fwht128_simd4(gv, lane);
        tfq3_fwht128_simd4(uv, lane);
        float4 z;
        z.x = tfq3_glu(gv.x * tfq3_sgn(0x9E3779B9u, r0 + lane + 0u), uv.x * tfq3_sgn(0x9E3779B9u, r0 + lane + 0u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 0u);
        z.y = tfq3_glu(gv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), uv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 32u);
        z.z = tfq3_glu(gv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), uv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 64u);
        z.w = tfq3_glu(gv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), uv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 96u);
        tfq3_fwht128_simd4(z, lane);
        __half* dst = act_rot + static_cast<uint64_t>(p) * inter + r0;
        dst[lane + 0u] = __float2half(z.x);
        dst[lane + 32u] = __float2half(z.y);
        dst[lane + 64u] = __float2half(z.z);
        dst[lane + 96u] = __float2half(z.w);
    }
}

// Each warp combines a 128-column band. dims and band offsets are multiples
// of 128, so four adjacent columns per lane form aligned 16-byte accesses.
__device__ __forceinline__ void combine_band(const float* ey, const float* shared, float* out,
                                             const int32_t* picks, const float* weights, uint32_t row,
                                             uint32_t top_k, uint32_t experts, uint32_t dims,
                                             uint32_t r0, uint32_t lane) {
    const uint32_t col = r0 + 4u * lane;
    const uint64_t offset = static_cast<uint64_t>(row) * dims + col;
    const float* slots = ey + static_cast<uint64_t>(row) * top_k * dims + col;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    // Issue adjacent slot loads together while retaining their FMA order.
#pragma unroll 2
    for (uint32_t q = 0; q < top_k; ++q) {
        if (static_cast<uint32_t>(picks[q]) >= experts) continue;
        const float4 y = __ldcg(reinterpret_cast<const float4*>(slots + static_cast<uint64_t>(q) * dims));
        const float w = weights[q];
        acc.x = __fmaf_rn(w, y.x, acc.x);
        acc.y = __fmaf_rn(w, y.y, acc.y);
        acc.z = __fmaf_rn(w, y.z, acc.z);
        acc.w = __fmaf_rn(w, y.w, acc.w);
    }
    const float4 sh = shared ? __ldcg(reinterpret_cast<const float4*>(shared + offset)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float w = weights[top_k];
    *reinterpret_cast<float4*>(out + offset) = make_float4(
        __fmaf_rn(w, sh.x, acc.x), __fmaf_rn(w, sh.y, acc.y),
        __fmaf_rn(w, sh.z, acc.z), __fmaf_rn(w, sh.w, acc.w));
}

// Consecutive down CTAs for one expert reuse its member list and activations.
// Transpose complete groups of four bands without changing the launch shape.
__device__ __forceinline__ void down_block(uint32_t& place, uint32_t& band) {
    place = blockIdx.x;
    band = blockIdx.y;
    if ((gridDim.y & 3u) == 0u) {
        const uint32_t group = (band & 3u) * gridDim.x + place;
        place = group >> 2;
        band = (band & ~3u) + (group & 3u);
    }
}

template <uint32_t BITS>
__device__ __forceinline__ void down_impl(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, float* __restrict__ ey, uint32_t dims, uint32_t inter, const int32_t* __restrict__ picks,
    const float* __restrict__ wts, uint32_t pick_stride, uint32_t experts, const float* __restrict__ shared,
    float* __restrict__ out, uint32_t* __restrict__ ready, uint32_t rows, const uint32_t* __restrict__ row_need, uint32_t first) {
    using namespace tfq3d;
    constexpr int KS = kDnKS;
    constexpr uint32_t BPB = TFQ3D_DN_BPB;
    __shared__ float part[8][kDnKP][4][32];
    __shared__ float tg_y[kMMA][128];
    __shared__ __align__(16) uint32_t s_lut[1024];
    __shared__ __align__(16) uint2 s_c64[64];
    __shared__ uint32_t s_done[kMMA];
    uint32_t place, band;
    down_block(place, band);
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, ks = warp % KS, sg = warp / KS, nbands = dims >> 7;
    const uint32_t br0 = band * BPB, br1 = min(br0 + BPB, nbands);
    pdl_wait();
    if (first && place < rows && row_need[place] == 0u) {
        const float w6 = wts[static_cast<uint64_t>(place) * pick_stride + top_k];
        for (uint32_t br = br0; br < br1; ++br)
            for (uint32_t c = threadIdx.x; c < 128u; c += blockDim.x) {
                const uint64_t o = static_cast<uint64_t>(place) * dims + br * 128u + c;
                out[o] = __fmaf_rn(w6, shared ? shared[o] : 0.0f, 0.0f);
            }
    }
    if (place >= n_places[0]) return;
    const Tfq3ExpertMeta em = metas[place_expert[place]];
    if (tfq3_down_bits(em) != BITS) return;
    constexpr uint32_t wpb = BITS * 2u;
    const uint32_t n_bc = inter >> 7, kp = (n_bc + KS - 1) / KS;
    const uint32_t bc0 = min(ks * kp, n_bc), bc1 = min(bc0 + kp, n_bc);
    const uint32_t* wd = W + em.down_word_off + static_cast<uint64_t>(sg) * n_bc * wpb * 32ull;
    const uint64_t band_words = 8ull * n_bc * wpb * 32ull;
    const uint32_t cnt = place_count[place];
    const uint32_t* mem = place_members + static_cast<uint64_t>(place) * mstride;
    load_tables<BITS>(T, s_lut, s_c64, threadIdx.x);
    uint32_t w0[wpb];
    if (bc0 < bc1) tfq3_load_words<BITS>(wd + br0 * band_words, bc0, tfq3_packed_lane(lane), w0);
    uint32_t st0 = tfq3_init_st<BITS>(wd + br0 * band_words, bc0, tfq3_packed_lane(lane));
    l2_prefetch<wpb>(wd + br0 * band_words, bc0 + 1u, bc1, lane);
    for (uint32_t br = br0 + 1u; br < br1; ++br) l2_prefetch<wpb>(wd + br * band_words, bc0, bc1, lane);
    tf_common::cp_wait<0>();
    __syncthreads();
    const uint32_t g = lane >> 2, t = lane & 3u;
    for (uint32_t br = br0; br < br1; ++br) {
        const uint32_t r0 = br * 128u;
        const uint32_t* w = wd + br * band_words;
        const __half* scp = scales + em.down_sc_off + static_cast<uint64_t>(br) * n_bc;
        if (br != br0) {
            if (bc0 < bc1) tfq3_load_words<BITS>(w, bc0, tfq3_packed_lane(lane), w0);
            st0 = tfq3_init_st<BITS>(w, bc0, tfq3_packed_lane(lane));
        }
        for (uint32_t c0 = 0; c0 < cnt; c0 += kMMA) {
            const uint32_t mc = min(static_cast<uint32_t>(kMMA), cnt - c0);
            const __half* xm = g < mc ? act_rot + static_cast<uint64_t>(mem[c0 + g]) * inter : nullptr;
            float acc[4];
            mv<BITS>(w, scp, bc0, bc1, s_lut, s_c64, xm, lane, w0, st0, acc);
            if (ks != 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) part[sg][ks - 1][i][lane] = acc[i];
            }
            if constexpr (KS > 1) __syncthreads();  // cross-warp partial sums
            if (ks == 0) {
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
                const uint32_t pr = mem[c0 + m], row = pr / top_k, s = pr - row * top_k;
                float* base = ey + (static_cast<uint64_t>(row) * top_k + s) * dims + r0;
                base[lane + 0u] = v.x * tfq3_sgn(0x9E3779B9u, r0 + lane + 0u);
                base[lane + 32u] = v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u);
                base[lane + 64u] = v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u);
                base[lane + 96u] = v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u);
            }
            ticket_lane_fence();
            __syncthreads();
            if (threadIdx.x < mc) {
                const uint32_t row = mem[c0 + threadIdx.x] / top_k, need = row_need[row];
                uint32_t* c = ready + static_cast<uint64_t>(row) * nbands + br;
                const uint32_t old = ticket(c);
                s_done[threadIdx.x] = old == need - 1u;
                if (old == need - 1u) ticket_reset(c);
            }
            __syncthreads();
            for (uint32_t m = warp; m < mc; m += 8u * KS) {
                if (!s_done[m]) continue;
                ticket_lane_fence();
                const uint32_t row = mem[c0 + m] / top_k;
                const float* wr = wts + static_cast<uint64_t>(row) * pick_stride;
                const int32_t* pk = picks + static_cast<uint64_t>(row) * pick_stride;
                combine_band(ey, shared, out, pk, wr, row, top_k, experts, dims, r0, lane);
            }
            __syncthreads();
        }
    }
}

template <uint32_t BITS, bool DOUBLE_BUF, bool Replicated>
__device__ __forceinline__ void gu_stage(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta& em,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, uint32_t cnt,
    const uint32_t* __restrict__ mem, uint32_t slot_stride, float* __restrict__ raw,
    uint32_t dims, uint32_t inter, uint32_t strip, uint32_t br, uint32_t sg, uint32_t mat,
    uint32_t warp, uint32_t lane, uint32_t ks, uint32_t sl,
    float (&part)[kGuSPB][kGuKP][4][32], uint32_t* s_lut, uint2* s_c64) {
    constexpr int KS = kGuKS;
    constexpr uint32_t wpb = BITS * 2u;
    const uint32_t n_bc = dims >> 7, kp = (n_bc + KS - 1) / KS;
    const uint32_t bc0 = min(ks * kp, n_bc), bc1 = min(bc0 + kp, n_bc);
    const uint32_t* w = W + (mat ? em.up_word_off : em.gate_word_off) + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const __half* scp = scales + (mat ? em.up_sc_off : em.gate_sc_off) + static_cast<uint64_t>(br) * n_bc;
    stage_decode_tables<BITS, Replicated>(T, s_lut, s_c64);
    uint32_t w0[wpb];
    if (bc0 < bc1) tfq3_load_words<BITS>(w, bc0, tfq3_packed_lane(lane), w0);
    const uint32_t st0 = tfq3_init_st<BITS>(w, bc0, tfq3_packed_lane(lane));
    l2_prefetch<wpb>(w, bc0 + 1u, bc1, lane);
    tf_common::cp_wait<0>();
    __syncthreads();
    const uint32_t g = lane >> 2, t = lane & 3u;
    for (uint32_t c0 = 0; c0 < cnt; c0 += kMMA) {
        const uint32_t mc = min(static_cast<uint32_t>(kMMA), cnt - c0);
        const __half* xm = g < mc ? X_rot + static_cast<uint64_t>(mem[c0 + g] / slot_stride) * dims : nullptr;
        float acc[4];
        mv<BITS, DOUBLE_BUF, Replicated>(w, scp, bc0, bc1, s_lut, s_c64, xm, lane, w0, st0, acc);
        if (ks != 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) part[sl][ks - 1][i][lane] = acc[i];
        }
        __syncthreads();
        if (ks == 0) {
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

// The dense adapted path rounds each inverse-FWHT base and each LoRA delta
// to BF16 before adding. tfq3_glu rounds the sum, clamps and rounds SwiGLU.
__device__ __forceinline__ float shared_lora_glu(float g, float u, uint32_t col,
        const __nv_bfloat16* delta, __nv_bfloat16* act, uint32_t inter, float lim, uint32_t mode) {
    const float sign = tfq3_sgn(0x9E3779B9u, col);
    g = __bfloat162float(__float2bfloat16_rn(g * sign)) + __bfloat162float(delta[col]);
    u = __bfloat162float(__float2bfloat16_rn(u * sign)) + __bfloat162float(delta[inter + col]);
    const float z = tfq3_glu(g, u, lim, mode);
    act[col] = __float2bfloat16_rn(z);
    return z * tfq3_sgn(0x12345678u, col);
}

template<bool Adapted = false, bool Replicated = false>
__device__ __forceinline__ void gu_fused_impl(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t slot_stride, float* __restrict__ raw, __half* __restrict__ act_rot, uint32_t* __restrict__ ready,
    uint32_t dims, uint32_t inter, float lim, uint32_t act_mode, uint32_t shared_expert = 0,
    const __nv_bfloat16* __restrict__ delta = nullptr, __nv_bfloat16* __restrict__ shared_act = nullptr) {
    using namespace tfq3d;
    constexpr int KS = kGuKS, SPB = kGuSPB;
    __shared__ float part[SPB][kGuKP][4][32];
    __shared__ __align__(16) uint32_t s_lut[Replicated ? 256 * centroid_replicas : 1024];
    __shared__ __align__(16) uint2 s_c64[Replicated ? 64 * affine_replicas : 64];
    __shared__ uint32_t s_last;
    pdl_wait();
    uint32_t place, mat, sp;
    gu_block(place, mat, sp);
    if (place >= n_places[0]) return;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, ks = warp % KS, sl = warp / KS;
    const uint32_t strip = sp * SPB + sl, br = strip >> 3, sg = strip & 7u;
    const Tfq3ExpertMeta em = metas[place_expert[place]];
    const uint32_t cnt = place_count[place];
    const uint32_t* mem = place_members + static_cast<uint64_t>(place) * mstride;
    if (em.b_bits == 2u) {
        gu_stage<2u, TFQ3D_2B_DBUF_GU != 0, Replicated>(W, scales, em, T, X_rot, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, warp, lane, ks, sl, part, s_lut, s_c64);
    } else if (em.b_bits == 3u) {
        gu_stage<3u, false, Replicated>(W, scales, em, T, X_rot, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, warp, lane, ks, sl, part, s_lut, s_c64);
    } else if (em.b_bits == 4u) {
        gu_stage<4u, false, Replicated>(W, scales, em, T, X_rot, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, warp, lane, ks, sl, part, s_lut, s_c64);
    } else {
        gu_stage<5u, false, Replicated>(W, scales, em, T, X_rot, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, warp, lane, ks, sl, part, s_lut, s_c64);
    }
    const uint32_t nbands = inter >> 7, arrivals = 2u * 8u / SPB;
    ticket_lane_fence();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t* c = ready + static_cast<uint64_t>(place) * nbands + br;
        const uint32_t old = ticket(c);
        s_last = old == arrivals - 1u;
        if (s_last) ticket_reset(c);
    }
    __syncthreads();
    if (!s_last) return;
    ticket_lane_fence();
    const uint32_t r0 = br * 128u, nw = blockDim.x >> 5;
    for (uint32_t m = warp; m < cnt; m += nw) {
        const uint32_t p = mem[m];
        const float* tg_g = raw + (static_cast<uint64_t>(p) * 2u + 0u) * inter + r0;
        const float* tg_u = raw + (static_cast<uint64_t>(p) * 2u + 1u) * inter + r0;
        float4 gv = make_float4(__ldcg(tg_g + lane), __ldcg(tg_g + lane + 32u), __ldcg(tg_g + lane + 64u), __ldcg(tg_g + lane + 96u));
        float4 uv = make_float4(__ldcg(tg_u + lane), __ldcg(tg_u + lane + 32u), __ldcg(tg_u + lane + 64u), __ldcg(tg_u + lane + 96u));
        tfq3_fwht128_simd4(gv, lane);
        tfq3_fwht128_simd4(uv, lane);
        float4 z;
        if (Adapted && place_expert[place] == shared_expert) {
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
        __half* dst = act_rot + static_cast<uint64_t>(p) * inter + r0;
        dst[lane + 0u] = __float2half(z.x);
        dst[lane + 32u] = __float2half(z.y);
        dst[lane + 64u] = __float2half(z.z);
        dst[lane + 96u] = __float2half(z.w);
    }
}

template <uint32_t BITS, bool DOUBLE_BUF, bool Replicated>
__device__ __forceinline__ void down_stage(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta& em,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, uint32_t cnt,
    const uint32_t* __restrict__ mem, uint32_t top_k, uint32_t slot_stride, uint32_t shared_fused,
    float* __restrict__ ey, uint32_t dims, uint32_t inter, const int32_t* __restrict__ picks,
    const float* __restrict__ wts, uint32_t pick_stride, uint32_t routed_experts, float* __restrict__ shared,
    float* __restrict__ out, uint32_t* __restrict__ ready, const uint32_t* __restrict__ row_need,
    uint32_t br0, uint32_t br1, uint32_t nbands, uint32_t warp, uint32_t lane, uint32_t ks, uint32_t sg,
    float (&part)[8][kDnKP][4][32], float (&tg_y)[kMMA][128], uint32_t* s_lut, uint2* s_c64, uint32_t* s_done) {
    constexpr int KS = kDnKS;
    constexpr uint32_t wpb = BITS * 2u;
    const uint32_t n_bc = inter >> 7, kp = (n_bc + KS - 1) / KS;
    const uint32_t bc0 = min(ks * kp, n_bc), bc1 = min(bc0 + kp, n_bc);
    const uint32_t* wd = W + em.down_word_off + static_cast<uint64_t>(sg) * n_bc * wpb * 32ull;
    const uint64_t band_words = 8ull * n_bc * wpb * 32ull;
    stage_decode_tables<BITS, Replicated>(T, s_lut, s_c64);
    uint32_t w0[wpb];
    if (bc0 < bc1) tfq3_load_words<BITS>(wd + br0 * band_words, bc0, tfq3_packed_lane(lane), w0);
    uint32_t st0 = tfq3_init_st<BITS>(wd + br0 * band_words, bc0, tfq3_packed_lane(lane));
    l2_prefetch<wpb>(wd + br0 * band_words, bc0 + 1u, bc1, lane);
    for (uint32_t br = br0 + 1u; br < br1; ++br) l2_prefetch<wpb>(wd + br * band_words, bc0, bc1, lane);
    tf_common::cp_wait<0>();
    __syncthreads();
    const uint32_t g = lane >> 2, t = lane & 3u;
    for (uint32_t br = br0; br < br1; ++br) {
        const uint32_t r0 = br * 128u;
        const uint32_t* w = wd + br * band_words;
        const __half* scp = scales + em.down_sc_off + static_cast<uint64_t>(br) * n_bc;
        if (br != br0) {
            if (bc0 < bc1) tfq3_load_words<BITS>(w, bc0, tfq3_packed_lane(lane), w0);
            st0 = tfq3_init_st<BITS>(w, bc0, tfq3_packed_lane(lane));
        }
        for (uint32_t c0 = 0; c0 < cnt; c0 += kMMA) {
            const uint32_t mc = min(static_cast<uint32_t>(kMMA), cnt - c0);
            const __half* xm = g < mc ? act_rot + static_cast<uint64_t>(mem[c0 + g]) * inter : nullptr;
            float acc[4];
            mv<BITS, DOUBLE_BUF, Replicated>(w, scp, bc0, bc1, s_lut, s_c64, xm, lane, w0, st0, acc);
            if (ks != 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) part[sg][ks - 1][i][lane] = acc[i];
            }
            if constexpr (KS > 1) __syncthreads();  // cross-warp partial sums
            if (ks == 0) {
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
                    base[lane + 0u] = v.x * tfq3_sgn(0x9E3779B9u, r0 + lane + 0u);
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

template <bool Replicated = false>
__device__ __forceinline__ void down_fused_impl(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, uint32_t slot_stride, uint32_t shared_fused, float* __restrict__ ey, uint32_t dims,
    uint32_t inter, const int32_t* __restrict__ picks, const float* __restrict__ wts, uint32_t pick_stride,
    uint32_t routed_experts, float* __restrict__ shared, float* __restrict__ out, uint32_t* __restrict__ ready,
    uint32_t rows, const uint32_t* __restrict__ row_need, uint32_t first) {
    using namespace tfq3d;
    constexpr int KS = kDnKS;
    constexpr uint32_t BPB = TFQ3D_DN_BPB;
    __shared__ float part[8][kDnKP][4][32];
    __shared__ float tg_y[kMMA][128];
    __shared__ __align__(16) uint32_t s_lut[Replicated ? 256 * centroid_replicas : 1024];
    __shared__ __align__(16) uint2 s_c64[Replicated ? 64 * affine_replicas : 64];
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
    const Tfq3ExpertMeta em = metas[place_expert[place]];
    const uint32_t cnt = place_count[place];
    const uint32_t* mem = place_members + static_cast<uint64_t>(place) * mstride;
    const uint32_t db = tfq3_down_bits(em);
    if (db == 2u) {
        down_stage<2u, TFQ3D_2B_DBUF_DN != 0, Replicated>(W, scales, em, T, act_rot, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, s_lut, s_c64, s_done);
    } else if (db == 3u) {
        down_stage<3u, false, Replicated>(W, scales, em, T, act_rot, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, s_lut, s_c64, s_done);
    } else if (db == 4u) {
        down_stage<4u, false, Replicated>(W, scales, em, T, act_rot, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, s_lut, s_c64, s_done);
    } else {
        down_stage<5u, false, Replicated>(W, scales, em, T, act_rot, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, s_lut, s_c64, s_done);
    }
}

}  // namespace tfq3d

extern "C" {

__global__ void __launch_bounds__(256) tf_tfq3d_prep_v2(
    const __nv_bfloat16* __restrict__ x, uint32_t ldx, __half* __restrict__ x_rot, uint32_t dims, const int32_t* __restrict__ picks,
    uint32_t rows, uint32_t top_k, uint32_t pick_stride, uint32_t experts, uint32_t mstride, uint32_t* __restrict__ place_expert,
    uint32_t* __restrict__ place_count, uint32_t* __restrict__ place_members, uint32_t* __restrict__ n_places,
    uint32_t* __restrict__ row_need, uint32_t* __restrict__ ready_gu, uint32_t n_gu, uint32_t* __restrict__ ready_dn,
    uint32_t n_dn) {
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
            __bfloat162float(src[lane + 0u]) * tfq3_sgn(0x12345678u, c0 + lane + 0u),
            __bfloat162float(src[lane + 32u]) * tfq3_sgn(0x12345678u, c0 + lane + 32u),
            __bfloat162float(src[lane + 64u]) * tfq3_sgn(0x12345678u, c0 + lane + 64u),
            __bfloat162float(src[lane + 96u]) * tfq3_sgn(0x12345678u, c0 + lane + 96u));
        tfq3_fwht128_simd4(v, lane);
        __half* dst = x_rot + static_cast<uint64_t>(r) * dims + c0;
        dst[lane + 0u] = __float2half(v.x); dst[lane + 32u] = __float2half(v.y);
        dst[lane + 64u] = __float2half(v.z); dst[lane + 96u] = __float2half(v.w);
        return;
    }
    __shared__ uint32_t seen[1024], place_of[1024];
    for (uint32_t e = threadIdx.x; e < experts; e += blockDim.x) seen[e] = 0u;
    for (uint32_t r = threadIdx.x; r < rows; r += blockDim.x) {
        const int32_t* pk = picks + static_cast<uint64_t>(r) * pick_stride;
        uint32_t n = 0;
        for (uint32_t q = 0; q < top_k; ++q) n += pk[q] >= 0 && static_cast<uint32_t>(pk[q]) < experts;
        row_need[r] = n;
    }
    __syncthreads();
    if (threadIdx.x >= 32u) return;
    const uint32_t lane = threadIdx.x, lt = (1u << lane) - 1u, P = rows * top_k;
    uint32_t np = 0;
    for (uint32_t p0 = 0; p0 < P; p0 += 32u) {
        const uint32_t p = p0 + lane;
        int32_t e = -1;
        if (p < P) {
            const uint32_t r = p / top_k, s = p - r * top_k;
            const int32_t v = picks[static_cast<uint64_t>(r) * pick_stride + s];
            if (v >= 0 && static_cast<uint32_t>(v) < experts) e = v;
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
    for (uint32_t e = lane; e < experts; e += 32u)
        if (seen[e]) place_count[place_of[e]] = seen[e];
    if (lane == 0) n_places[0] = np;
}

__global__ void __launch_bounds__(256, TFQ3D_GU_MINB) tf_tfq3d_gu_b2(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, float* __restrict__ raw, __half* __restrict__ act_rot, uint32_t* __restrict__ ready,
    uint32_t dims, uint32_t inter, float lim, uint32_t act_mode) {
    tfq3d::gu_impl<2u>(W, scales, metas, T, X_rot, place_expert, place_count, place_members, n_places, mstride, top_k, raw, act_rot, ready, dims, inter, lim, act_mode);
}

__global__ void __launch_bounds__(256, TFQ3D_GU_MINB) tf_tfq3d_gu_b3(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, float* __restrict__ raw, __half* __restrict__ act_rot, uint32_t* __restrict__ ready,
    uint32_t dims, uint32_t inter, float lim, uint32_t act_mode) {
    tfq3d::gu_impl<3u>(W, scales, metas, T, X_rot, place_expert, place_count, place_members, n_places, mstride, top_k, raw, act_rot, ready, dims, inter, lim, act_mode);
}

__global__ void __launch_bounds__(256, TFQ3D_GU_MINB) tf_tfq3d_gu_b4(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, float* __restrict__ raw, __half* __restrict__ act_rot, uint32_t* __restrict__ ready,
    uint32_t dims, uint32_t inter, float lim, uint32_t act_mode) {
    tfq3d::gu_impl<4u>(W, scales, metas, T, X_rot, place_expert, place_count, place_members, n_places, mstride, top_k, raw, act_rot, ready, dims, inter, lim, act_mode);
}

__global__ void __launch_bounds__(256, TFQ3D_GU_MINB) tf_tfq3d_gu_b5(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, float* __restrict__ raw, __half* __restrict__ act_rot, uint32_t* __restrict__ ready,
    uint32_t dims, uint32_t inter, float lim, uint32_t act_mode) {
    tfq3d::gu_impl<5u>(W, scales, metas, T, X_rot, place_expert, place_count, place_members, n_places, mstride, top_k, raw, act_rot, ready, dims, inter, lim, act_mode);
}

__global__ void __launch_bounds__(TFQ3D_DN_THREADS, TFQ3D_DN_MINB) TFQ3D_DN_NAME(2)(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, float* __restrict__ ey, uint32_t dims, uint32_t inter, const int32_t* __restrict__ picks,
    const float* __restrict__ wts, uint32_t pick_stride, uint32_t experts, const float* __restrict__ shared,
    float* __restrict__ out, uint32_t* __restrict__ ready, uint32_t rows, const uint32_t* __restrict__ row_need, uint32_t first) {
    tfq3d::down_impl<2u>(W, scales, metas, T, act_rot, place_expert, place_count, place_members, n_places, mstride, top_k, ey, dims, inter, picks, wts, pick_stride, experts, shared, out, ready, rows, row_need, first);
}

__global__ void __launch_bounds__(TFQ3D_DN_THREADS, TFQ3D_DN_MINB) TFQ3D_DN_NAME(3)(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, float* __restrict__ ey, uint32_t dims, uint32_t inter, const int32_t* __restrict__ picks,
    const float* __restrict__ wts, uint32_t pick_stride, uint32_t experts, const float* __restrict__ shared,
    float* __restrict__ out, uint32_t* __restrict__ ready, uint32_t rows, const uint32_t* __restrict__ row_need, uint32_t first) {
    tfq3d::down_impl<3u>(W, scales, metas, T, act_rot, place_expert, place_count, place_members, n_places, mstride, top_k, ey, dims, inter, picks, wts, pick_stride, experts, shared, out, ready, rows, row_need, first);
}

__global__ void __launch_bounds__(TFQ3D_DN_THREADS, TFQ3D_DN_MINB) TFQ3D_DN_NAME(4)(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, float* __restrict__ ey, uint32_t dims, uint32_t inter, const int32_t* __restrict__ picks,
    const float* __restrict__ wts, uint32_t pick_stride, uint32_t experts, const float* __restrict__ shared,
    float* __restrict__ out, uint32_t* __restrict__ ready, uint32_t rows, const uint32_t* __restrict__ row_need, uint32_t first) {
    tfq3d::down_impl<4u>(W, scales, metas, T, act_rot, place_expert, place_count, place_members, n_places, mstride, top_k, ey, dims, inter, picks, wts, pick_stride, experts, shared, out, ready, rows, row_need, first);
}

__global__ void __launch_bounds__(TFQ3D_DN_THREADS, TFQ3D_DN_MINB) TFQ3D_DN_NAME(5)(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, float* __restrict__ ey, uint32_t dims, uint32_t inter, const int32_t* __restrict__ picks,
    const float* __restrict__ wts, uint32_t pick_stride, uint32_t experts, const float* __restrict__ shared,
    float* __restrict__ out, uint32_t* __restrict__ ready, uint32_t rows, const uint32_t* __restrict__ row_need, uint32_t first) {
    tfq3d::down_impl<5u>(W, scales, metas, T, act_rot, place_expert, place_count, place_members, n_places, mstride, top_k, ey, dims, inter, picks, wts, pick_stride, experts, shared, out, ready, rows, row_need, first);
}

__global__ void __launch_bounds__(256) tf_tfq3d_prep_v3(
    const __nv_bfloat16* __restrict__ x, uint32_t ldx, __half* __restrict__ x_rot, uint32_t dims, const int32_t* __restrict__ picks,
    uint32_t rows, uint32_t routed_slots, uint32_t pick_stride, uint32_t routed_experts, uint32_t shared_fused, uint32_t mstride,
    uint32_t* __restrict__ place_expert, uint32_t* __restrict__ place_count, uint32_t* __restrict__ place_members,
    uint32_t* __restrict__ n_places, uint32_t* __restrict__ row_need, uint32_t* __restrict__ ready_gu, uint32_t n_gu,
    uint32_t* __restrict__ ready_dn, uint32_t n_dn) {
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
            __bfloat162float(src[lane + 0u]) * tfq3_sgn(0x12345678u, c0 + lane + 0u),
            __bfloat162float(src[lane + 32u]) * tfq3_sgn(0x12345678u, c0 + lane + 32u),
            __bfloat162float(src[lane + 64u]) * tfq3_sgn(0x12345678u, c0 + lane + 64u),
            __bfloat162float(src[lane + 96u]) * tfq3_sgn(0x12345678u, c0 + lane + 96u));
        tfq3_fwht128_simd4(v, lane);
        __half* dst = x_rot + static_cast<uint64_t>(r) * dims + c0;
        dst[lane + 0u] = __float2half(v.x); dst[lane + 32u] = __float2half(v.y);
        dst[lane + 64u] = __float2half(v.z); dst[lane + 96u] = __float2half(v.w);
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

__global__ void __launch_bounds__(256, TFQ3D_GU_MINB) tf_tfq3d_gu_fused(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t slot_stride, float* __restrict__ raw, __half* __restrict__ act_rot, uint32_t* __restrict__ ready,
    uint32_t dims, uint32_t inter, float lim, uint32_t act_mode) {
    tfq3d::gu_fused_impl(W, scales, metas, T, X_rot, place_expert, place_count, place_members, n_places, mstride, slot_stride, raw, act_rot, ready, dims, inter, lim, act_mode);
}

__global__ void __launch_bounds__(256, TFQ3D_GU_MINB) tf_tfq3d_gu_fused_adapted(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t slot_stride, float* __restrict__ raw, __half* __restrict__ act_rot, uint32_t* __restrict__ ready,
    uint32_t dims, uint32_t inter, float lim, uint32_t act_mode, uint32_t shared_expert,
    const __nv_bfloat16* __restrict__ delta, __nv_bfloat16* __restrict__ shared_act) {
    tfq3d::gu_fused_impl<true>(W, scales, metas, T, X_rot, place_expert, place_count, place_members, n_places, mstride, slot_stride, raw, act_rot, ready, dims, inter, lim, act_mode, shared_expert, delta, shared_act);
}

__global__ void __launch_bounds__(TFQ3D_DN_THREADS, TFQ3D_DN_MINB) TFQ3D_DN_FUSED_NAME(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, uint32_t slot_stride, uint32_t shared_fused, float* __restrict__ ey, uint32_t dims,
    uint32_t inter, const int32_t* __restrict__ picks, const float* __restrict__ wts, uint32_t pick_stride,
    uint32_t routed_experts, float* __restrict__ shared, float* __restrict__ out, uint32_t* __restrict__ ready,
    uint32_t rows, const uint32_t* __restrict__ row_need, uint32_t first) {
    tfq3d::down_fused_impl(W, scales, metas, T, act_rot, place_expert, place_count, place_members, n_places, mstride, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, rows, row_need, first);
}

#if defined(TFQ3_DW_V8) && TFQ3_DW_V8
// The TP2 decoder shape. The host checks both dimensions before using these
// entries. Routed and fused windows use the same per-place bit dispatch.
static_assert(tfq3d::kGuKS == 4 && tfq3d::kDnKS == 1 && TFQ3D_DN_BPB == 1, "V8 launch geometry");
__global__ void __launch_bounds__(256, 3) tf_tfq3d_gu_v8(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t slot_stride, float* __restrict__ raw, __half* __restrict__ act_rot, uint32_t* __restrict__ ready,
    uint32_t dims, uint32_t inter, float lim, uint32_t act_mode) {
    tfq3d::gu_fused_impl<false, true>(W, scales, metas, T, X_rot, place_expert, place_count, place_members, n_places, mstride, slot_stride, raw, act_rot, ready, 5120u, 1152u, lim, act_mode);
}

__global__ void __launch_bounds__(256, 3) tf_tfq3d_gu_adapted_v8(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t slot_stride, float* __restrict__ raw, __half* __restrict__ act_rot, uint32_t* __restrict__ ready,
    uint32_t dims, uint32_t inter, float lim, uint32_t act_mode, uint32_t shared_expert,
    const __nv_bfloat16* __restrict__ delta, __nv_bfloat16* __restrict__ shared_act) {
    tfq3d::gu_fused_impl<true, true>(W, scales, metas, T, X_rot, place_expert, place_count, place_members, n_places, mstride, slot_stride, raw, act_rot, ready, 5120u, 1152u, lim, act_mode, shared_expert, delta, shared_act);
}

__global__ void __launch_bounds__(TFQ3D_DN_THREADS, TFQ3D_DN_MINB) tf_tfq3d_down_k1_v8(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t top_k, uint32_t slot_stride, uint32_t shared_fused, float* __restrict__ ey, uint32_t dims,
    uint32_t inter, const int32_t* __restrict__ picks, const float* __restrict__ wts, uint32_t pick_stride,
    uint32_t routed_experts, float* __restrict__ shared, float* __restrict__ out, uint32_t* __restrict__ ready,
    uint32_t rows, const uint32_t* __restrict__ row_need, uint32_t first) {
    tfq3d::down_fused_impl<true>(W, scales, metas, T, act_rot, place_expert, place_count, place_members, n_places, mstride, 6u, slot_stride, shared_fused, ey, 5120u, 1152u, picks, wts, 7u, routed_experts, shared, out, ready, rows, row_need, first);
}

#endif

}  // extern "C"
