// TFQ3 decode window for DeepSeek-V4.1 (s6-decode v6, 2026-11-26): a decode round's routed experts in three launches,
// each distinct expert's weights decoded once a pass of up to 8 member rows (more members: one more pass, the weights
// again from L2 / DRAM). Arithmetic as the bench file results/s6-decode/kernels/tfq3_dw.cu's v4 / v5 (bench_dw and
// tests/dw_check.cu check this file against them and against PR #4986's per-(row, slot) kernels).
//
//   tf_tfq3d_prep_v2       every block first zeroes the call's ready counters; block 0 groups the round's (row, slot)
//                          pairs by expert, one warp in pair order: places in
//                          the order of each expert's first pair, members in pair order (a row may name an expert
//                          twice: both pairs are members), and each row's valid picks into row_need [R]; blocks 1..
//                          rotate x (tf_tfq3_fwht_x's arithmetic). E <= 1024.
//                          grid 1 + ceil(D/128 * R / 8), block 256
//   tf_tfq3d_gu_b{3,4,5}   gate / up of the places whose expert has that bit width: 2 strips x 4 K-parts a block,
//                          8 members a pass on tensor cores (mma.m16n8k16), the K-parts summed in a fixed order; the
//                          last block of a (place, 128-row band) runs the SwiGLU epilogue for every member
//                          grid (U = min(6R, E), 2 matrices x I/16 strips / 2 a block = I/16), block 256
//   tf_tfq3d_down_k1_b{3,4,5} down (8 strips, each walking all 9 K tiles: round 21, v7; v6 split them over 3 warps
//                          in 768-thread blocks, one an SM, whose serial tail left the SM idle: 1-row down ~160 GB/s),
//                          inverse FWHT into ey fp32 [R, 6, D]; the last block to finish
//                          a (row, band) writes out fp32 [R, D] = fma chain of w_q * ey_q (valid q = 0..5) then
//                          + w_6 * shared (dsv41_tfq3.cu's tf_dsv41_tfq3_combine, bit for bit). In the first instance
//                          launched (first = 1), block (r, y) writes out = fma(w_6, shared, 0) on its bands for a row r
//                          without a valid pick (no member arrives for it).
//                          grid (max(U, R), ceil(D/128 / TFQ3D_DN_BPB)), block 256 (TFQ3D_DN_THREADS)
// Shapes: D, I multiples of 128 with every K part nonempty (gate / up: 3 * ceil(D/512) < D/128; down:
// 2 * ceil(I/384) < I/128), I/16 even; the host checks them. place_members has a stride of mstride >= the most pairs
// one expert can take (6R covers any picks).
// A layer's instances run in the order 3, 4, 5 bits, each width of the layer exactly once a stage. Every kernel waits for
// its predecessor (griddepcontrol.wait) before reading anything: launch them as programmatic dependents, the shared
// expert between the gate / up and down stages on the same stream. Ready counters (uint32 [U, I/128] and [R, D/128])
// take device-scope acq_rel tickets. prep zeroes the call's ranges of both (n_gu = U * I/128, n_dn = R * D/128) before
// anything else, so a chain cut short (an error between launches, round 18) leaves nothing for the next call; the last
// arriver also resets its counter (relaxed atomic store), so a call that completes leaves them zero.
// The _v2 suffix (round 19): prep took four more arguments in round 18 under the same name, and an image from before
// would load and ignore them; the engine resolves only tf_tfq3d_prep_v2, so such an image fails to load in DW mode.
// A row's result depends only on its own x, picks and weights (fixed K split, members on separate mma columns):
// batched == solo bit for bit (tests/dw_check.cu checks it).
#include "tfq3_common.cuh"

namespace tfq3d {

#ifndef TFQ3D_DN_KS
#define TFQ3D_DN_KS 1    // down: K parts a strip (9 K tiles: 1 -> 1 x 9, 256 threads a block, 3 blocks an SM; v6: 3)
#endif
// the down kernels' names carry the split (tf_tfq3d_down_k1_b3, ...): the block size follows from it, so a host that
// launches 256-thread blocks resolves only an image built with KS 1, and an image of v6 (768 threads) fails to load
#define TFQ3D_CAT3(a, b, c) a##b##c
#define TFQ3D_XCAT3(a, b, c) TFQ3D_CAT3(a, b, c)
#define TFQ3D_DN_NAME(bits) TFQ3D_XCAT3(tf_tfq3d_down_k, TFQ3D_DN_KS, _b##bits)
#define TFQ3D_DN_FUSED_NAME TFQ3D_XCAT3(tf_tfq3d_down_k, TFQ3D_DN_KS, _fused)
#ifndef TFQ3D_DN_MINB
#define TFQ3D_DN_MINB (TFQ3D_DN_KS == 1 ? 3 : 1)   // down blocks an SM the registers must allow
#endif
#define TFQ3D_DN_THREADS (256 * TFQ3D_DN_KS)
#ifndef TFQ3D_GU_KS
#define TFQ3D_GU_KS 4    // gate / up: K parts a strip (40 K tiles: 4 -> 4 x 10); strips a block 8 / KS (256 threads)
#endif
#define TFQ3D_GU_SPB (8 / TFQ3D_GU_KS)
constexpr int kGuKS = TFQ3D_GU_KS, kGuSPB = TFQ3D_GU_SPB, kDnKS = TFQ3D_DN_KS;
constexpr int kGuKP = kGuKS > 1 ? kGuKS - 1 : 1, kDnKP = kDnKS > 1 ? kDnKS - 1 : 1;   // partial slots (array sizes)
constexpr int kMMA = 8;                           // members a pass (mma N)

#ifndef TFQ3D_L2PF
#define TFQ3D_L2PF 0     // 1: each warp asks L2 for its whole K range of weight words at the start (GB10: 6 % slower)
#endif
#ifndef TFQ3D_DN_BPB
#define TFQ3D_DN_BPB 1   // down: 128-row bands a block (5: a 1-row call is one wave of 48 blocks)
#endif
#ifndef TFQ3D_PREP_ZERO
#define TFQ3D_PREP_ZERO 1  // 0 only for tests/dw_check.cu's negative control (the interrupted-chain check must fail)
#endif
#ifndef TFQ3D_GU_MINB
#define TFQ3D_GU_MINB 2  // gate / up blocks an SM (2: 119 registers, the fastest on GB10)
#endif

// L2 prefetch of a warp's K tiles [bc0, bc1) of one strip: line i = word (bc0 * NW + i) * 32 (32 lanes' words)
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

// A ready counter's ticket: a device-scope acq_rel increment. Each arriver's block wrote its part, met at a CTA barrier
// and then takes the ticket (release, cumulative over the barrier); the last arriver's ticket reads the end of the
// increments' chain (acquire), and the barrier after it passes those writes on to the block's readers.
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

// the last arriver's reset: an atomic store (the next call's arrivals come after this grid's end)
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
__device__ __forceinline__ void sq8_3b(uint32_t& st, uint32_t m24, const uint32_t* lut, const uint2* c64,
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

// tile bc's words of this lane: w[h * BITS + i] = word i of half h (mv_part's blk[i * 32] / uint4 v of half h)
template <uint32_t BITS>
__device__ __forceinline__ void ldw(const uint32_t* __restrict__ w_s, uint32_t bc, uint32_t lane, uint32_t (&w)[BITS * 2u]) {
    if constexpr (BITS == 4u) {
        const uint4* p = reinterpret_cast<const uint4*>(w_s + static_cast<uint64_t>(bc) * 8ull * 32ull);
        uint4 v0 = __ldg(&p[lane]), v1 = __ldg(&p[32u + lane]);
        w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w; w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
    } else {
        const uint32_t* p = w_s + static_cast<uint64_t>(bc) * (BITS * 2u) * 32ull + lane;
#pragma unroll
        for (uint32_t i = 0u; i < BITS * 2u; ++i) w[i] = __ldg(&p[i * 32u]);
    }
}

// the block's codebook for BITS (lut: 256 or 1024 words, c64: 64 uint2), visible after the next __syncthreads
template <uint32_t BITS>
__device__ __forceinline__ void load_tables(const Tfq3Tables* __restrict__ T, uint32_t* lut, uint2* c64, uint32_t tid, uint32_t nthr) {
    const uint32_t* src = BITS == 3u ? T->lut3_u32 : (BITS == 4u ? T->lut4_u32 : T->lut5_u32);
    const uint2* csrc = BITS == 3u ? T->c64_3 : (BITS == 4u ? T->c64_4 : T->c64_5);
    constexpr uint32_t n = BITS == 3u ? 256u : 1024u;
    for (uint32_t i = tid; i < n; i += nthr) lut[i] = src[i];
    for (uint32_t i = tid; i < 64u; i += nthr) c64[i] = csrc[i];
}

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else   // sm_75 (the workstation's kernel tests): the same product as two k8 halves
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a2), "r"(a3), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// the source lane of mma lane (g = lane >> 2, t = lane & 3): y(src) = g, x(src) = 4 t
__device__ __forceinline__ uint32_t mma_src(uint32_t lane) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    return (t & 1u) | ((g & 3u) << 1) | ((t >> 1) << 3) | ((g >> 2) << 4);
}

template <uint32_t BITS, bool DOUBLE_BUF = true>
__device__ __forceinline__ void mv(const uint32_t* __restrict__ w_base, const __half* __restrict__ sc_base, uint32_t bc0,
                                    uint32_t bc1, const uint32_t* lut, const uint2* c64, const __half* __restrict__ xm,
                                    uint32_t lane, const uint32_t (&w0)[BITS * 2u], uint32_t st0, float (&acc)[4]) {
    // w0 / st0: tile bc0's words and the trellis state entering it, loaded by the caller before its table copy
    constexpr uint32_t NW = BITS * 2u;
    const uint32_t src = mma_src(lane), boff = (lane & 3u) * 4u;
    uint32_t st = st0;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    uint32_t wc[NW];
#pragma unroll
    for (uint32_t i = 0u; i < NW; ++i) wc[i] = w0[i];
    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        uint32_t wn[DOUBLE_BUF ? NW : 1u];
        if constexpr (DOUBLE_BUF) {
            if (bc + 1u < bc1) ldw<BITS>(w_base, bc + 1u, lane, wn);
        } else {
            if (bc > bc0) ldw<BITS>(w_base, bc, lane, wc);
        }
        const float sc = __half2float(__ldg(&sc_base[bc]));
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        __half2 q0a, q0b, q1a, q1b;
#define TFQ3DW_MMA(k0)                                                                                     \
    {                                                                                                      \
        const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, h2u(q0a), src), a1 = __shfl_sync(0xFFFFFFFFu, h2u(q1a), src); \
        const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, h2u(q0b), src), a3 = __shfl_sync(0xFFFFFFFFu, h2u(q1b), src); \
        uint2 bx = make_uint2(0u, 0u);                                                                     \
        if (xm) bx = *reinterpret_cast<const uint2*>(xm + (k0) + boff);                                    \
        mma16816(d, a0, a1, a2, a3, bx.x, bx.y);                                                           \
    }
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t kb = (bc << 7) + (h << 6);
            if constexpr (BITS == 4u) {
                sq8_4b(st, wc[h * 4u + 0u], lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 0u)
                sq8_4b(st, wc[h * 4u + 1u], lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 16u)
                sq8_4b(st, wc[h * 4u + 2u], lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 32u)
                sq8_4b(st, wc[h * 4u + 3u], lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 48u)
            } else if constexpr (BITS == 3u) {
                const uint32_t a0 = wc[h * 3u], a1 = wc[h * 3u + 1u], a2 = wc[h * 3u + 2u];
                sq8_3b(st, a0 >> 8, lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 0u)
                sq8_3b(st, ((a0 << 16) | (a1 >> 16)) & 0xFFFFFFu, lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 16u)
                sq8_3b(st, ((a1 << 8) | (a2 >> 24)) & 0xFFFFFFu, lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 32u)
                sq8_3b(st, a2 & 0xFFFFFFu, lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 48u)
            } else {
                const uint32_t w0 = wc[h * 5u], w1 = wc[h * 5u + 1u], w2 = wc[h * 5u + 2u], w3 = wc[h * 5u + 3u], w4 = wc[h * 5u + 4u];
                sq8_5b(st, w0 >> 24, (w0 << 8) | (w1 >> 24), lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 0u)
                sq8_5b(st, (w1 >> 16) & 255u, (w1 << 16) | (w2 >> 16), lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 16u)
                sq8_5b(st, (w2 >> 8) & 255u, (w2 << 24) | (w3 >> 8), lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 32u)
                sq8_5b(st, w3 & 255u, w4, lut, c64, q0a, q0b, q1a, q1b); TFQ3DW_MMA(kb + 48u)
            }
        }
#undef TFQ3DW_MMA
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = fmaf(d[i], sc, acc[i]);
        if constexpr (DOUBLE_BUF) {
#pragma unroll
            for (uint32_t i = 0u; i < NW; ++i) wc[i] = wn[i];
        }
    }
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
    __shared__ uint32_t s_lut[1024];
    __shared__ uint2 s_c64[64];
    __shared__ uint32_t s_last;
    pdl_wait();
    const uint32_t place = blockIdx.x;
    if (place >= n_places[0]) return;
    const uint32_t per_mat = (inter >> 4) / SPB, mat = blockIdx.y / per_mat, sp = blockIdx.y - mat * per_mat;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, ks = warp % KS, sl = warp / KS;
    const uint32_t strip = sp * SPB + sl, br = strip >> 3, sg = strip & 7u;
    const Tfq3ExpertMeta em = metas[place_expert[place]];
    if (em.b_bits != BITS) return;   // another instance's expert
    constexpr uint32_t wpb = BITS * 2u;
    const uint32_t n_bc = dims >> 7, kp = (n_bc + KS - 1) / KS;
    const uint32_t bc0 = min(ks * kp, n_bc), bc1 = min(bc0 + kp, n_bc);
    const uint32_t* w = W + (mat ? em.up_word_off : em.gate_word_off) + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const __half* scp = scales + (mat ? em.up_sc_off : em.gate_sc_off) + static_cast<uint64_t>(br) * n_bc;
    const uint32_t cnt = place_count[place];
    const uint32_t* mem = place_members + static_cast<uint64_t>(place) * mstride;
    uint32_t w0[wpb];   // the first tile's words and state in flight during the table copy
    if (bc0 < bc1) ldw<BITS>(w, bc0, lane, w0);
    const uint32_t st0 = tfq3_init_st<BITS>(w, bc0, lane);
    l2_prefetch<wpb>(w, bc0 + 1u, bc1, lane);
    load_tables<BITS>(T, s_lut, s_c64, threadIdx.x, blockDim.x);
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
    // the band's last block runs the SwiGLU epilogue for every member
    const uint32_t nbands = inter >> 7, arrivals = 2u * 8u / SPB;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t* c = ready + static_cast<uint64_t>(place) * nbands + br;
        const uint32_t old = ticket(c);
        s_last = old == arrivals - 1u;
        if (s_last) ticket_reset(c);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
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
    __shared__ uint32_t s_lut[1024];
    __shared__ uint2 s_c64[64];
    __shared__ uint32_t s_done[kMMA];
    const uint32_t place = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, ks = warp % KS, sg = warp / KS, nbands = dims >> 7;
    const uint32_t br0 = blockIdx.y * BPB, br1 = min(br0 + BPB, nbands);
    pdl_wait();
    if (first && place < rows && row_need[place] == 0u) {
        // row `place` has no valid routed pick: no member arrives for it, so this block writes its bands of the
        // combine's result, fma(w_6, shared, +0) (the shared expert ran before this launch)
        const float w6 = wts[static_cast<uint64_t>(place) * pick_stride + top_k];
        for (uint32_t br = br0; br < br1; ++br)
            for (uint32_t c = threadIdx.x; c < 128u; c += blockDim.x) {
                const uint64_t o = static_cast<uint64_t>(place) * dims + br * 128u + c;
                out[o] = __fmaf_rn(w6, shared ? shared[o] : 0.0f, 0.0f);
            }
    }
    if (place >= n_places[0]) return;
    const Tfq3ExpertMeta em = metas[place_expert[place]];
    if (em.b_bits != BITS) return;   // another instance's expert
    constexpr uint32_t wpb = BITS * 2u;
    const uint32_t n_bc = inter >> 7, kp = (n_bc + KS - 1) / KS;
    const uint32_t bc0 = min(ks * kp, n_bc), bc1 = min(bc0 + kp, n_bc);
    const uint32_t* wd = W + em.down_word_off + static_cast<uint64_t>(sg) * n_bc * wpb * 32ull;   // band br: + br * 8 strips
    const uint64_t band_words = 8ull * n_bc * wpb * 32ull;
    const uint32_t cnt = place_count[place];
    const uint32_t* mem = place_members + static_cast<uint64_t>(place) * mstride;
    uint32_t w0[wpb];   // the first band's first tile and state in flight during the table copy; later bands from L2
    if (bc0 < bc1) ldw<BITS>(wd + br0 * band_words, bc0, lane, w0);
    uint32_t st0 = tfq3_init_st<BITS>(wd + br0 * band_words, bc0, lane);
    l2_prefetch<wpb>(wd + br0 * band_words, bc0 + 1u, bc1, lane);
    for (uint32_t br = br0 + 1u; br < br1; ++br) l2_prefetch<wpb>(wd + br * band_words, bc0, bc1, lane);
    load_tables<BITS>(T, s_lut, s_c64, threadIdx.x, blockDim.x);
    __syncthreads();
    const uint32_t g = lane >> 2, t = lane & 3u;
    for (uint32_t br = br0; br < br1; ++br) {
        const uint32_t r0 = br * 128u;
        const uint32_t* w = wd + br * band_words;
        const __half* scp = scales + em.down_sc_off + static_cast<uint64_t>(br) * n_bc;
        if (br != br0) {
            if (bc0 < bc1) ldw<BITS>(w, bc0, lane, w0);
            st0 = tfq3_init_st<BITS>(w, bc0, lane);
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
            __syncthreads();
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
            __syncthreads();
            // this pass's members are in ey: count each member's (row, band); the row's last slot combines it
            __threadfence();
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
                __threadfence();
                const uint32_t row = mem[c0 + m] / top_k;
                const float* wr = wts + static_cast<uint64_t>(row) * pick_stride;
                const int32_t* pk = picks + static_cast<uint64_t>(row) * pick_stride;
                float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t q = 0; q < top_k; ++q) {
                    if (!(pk[q] >= 0 && static_cast<uint32_t>(pk[q]) < experts)) continue;
                    const float* y = ey + (static_cast<uint64_t>(row) * top_k + q) * dims + r0 + lane;
                    const float wq = wr[q];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = __fmaf_rn(wq, __ldcg(y + 32 * i), a[i]);
                }
                float* o = out + static_cast<uint64_t>(row) * dims + r0 + lane;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float sh = shared ? shared[static_cast<uint64_t>(row) * dims + r0 + lane + 32 * i] : 0.0f;
                    o[32 * i] = __fmaf_rn(wr[top_k], sh, a[i]);
                }
            }
            __syncthreads();
        }
    }
}

template <uint32_t BITS, bool DOUBLE_BUF>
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
    uint32_t w0[wpb];
    if (bc0 < bc1) ldw<BITS>(w, bc0, lane, w0);
    const uint32_t st0 = tfq3_init_st<BITS>(w, bc0, lane);
    l2_prefetch<wpb>(w, bc0 + 1u, bc1, lane);
    load_tables<BITS>(T, s_lut, s_c64, threadIdx.x, blockDim.x);
    __syncthreads();
    const uint32_t g = lane >> 2, t = lane & 3u;
    for (uint32_t c0 = 0; c0 < cnt; c0 += kMMA) {
        const uint32_t mc = min(static_cast<uint32_t>(kMMA), cnt - c0);
        const __half* xm = g < mc ? X_rot + static_cast<uint64_t>(mem[c0 + g] / slot_stride) * dims : nullptr;
        float acc[4];
        mv<BITS, DOUBLE_BUF>(w, scp, bc0, bc1, s_lut, s_c64, xm, lane, w0, st0, acc);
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

__device__ __forceinline__ void gu_fused_impl(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ place_expert,
    const uint32_t* __restrict__ place_count, const uint32_t* __restrict__ place_members, const uint32_t* __restrict__ n_places,
    uint32_t mstride, uint32_t slot_stride, float* __restrict__ raw, __half* __restrict__ act_rot, uint32_t* __restrict__ ready,
    uint32_t dims, uint32_t inter, float lim, uint32_t act_mode) {
    using namespace tfq3d;
    constexpr int KS = kGuKS, SPB = kGuSPB;
    __shared__ float part[SPB][kGuKP][4][32];
    __shared__ uint32_t s_lut[1024];
    __shared__ uint2 s_c64[64];
    __shared__ uint32_t s_last;
    pdl_wait();
    const uint32_t place = blockIdx.x;
    if (place >= n_places[0]) return;
    const uint32_t per_mat = (inter >> 4) / SPB, mat = blockIdx.y / per_mat, sp = blockIdx.y - mat * per_mat;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, ks = warp % KS, sl = warp / KS;
    const uint32_t strip = sp * SPB + sl, br = strip >> 3, sg = strip & 7u;
    const Tfq3ExpertMeta em = metas[place_expert[place]];
    const uint32_t cnt = place_count[place];
    const uint32_t* mem = place_members + static_cast<uint64_t>(place) * mstride;
    if (em.b_bits == 3u) {
        gu_stage<3u, true>(W, scales, em, T, X_rot, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, warp, lane, ks, sl, part, s_lut, s_c64);
    } else if (em.b_bits == 4u) {
        gu_stage<4u, false>(W, scales, em, T, X_rot, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, warp, lane, ks, sl, part, s_lut, s_c64);
    } else {
        gu_stage<5u, false>(W, scales, em, T, X_rot, cnt, mem, slot_stride, raw, dims, inter, strip, br, sg, mat, warp, lane, ks, sl, part, s_lut, s_c64);
    }
    const uint32_t nbands = inter >> 7, arrivals = 2u * 8u / SPB;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t* c = ready + static_cast<uint64_t>(place) * nbands + br;
        const uint32_t old = ticket(c);
        s_last = old == arrivals - 1u;
        if (s_last) ticket_reset(c);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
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

template <uint32_t BITS, bool DOUBLE_BUF>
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
    uint32_t w0[wpb];
    if (bc0 < bc1) ldw<BITS>(wd + br0 * band_words, bc0, lane, w0);
    uint32_t st0 = tfq3_init_st<BITS>(wd + br0 * band_words, bc0, lane);
    l2_prefetch<wpb>(wd + br0 * band_words, bc0 + 1u, bc1, lane);
    for (uint32_t br = br0 + 1u; br < br1; ++br) l2_prefetch<wpb>(wd + br * band_words, bc0, bc1, lane);
    load_tables<BITS>(T, s_lut, s_c64, threadIdx.x, blockDim.x);
    __syncthreads();
    const uint32_t g = lane >> 2, t = lane & 3u;
    for (uint32_t br = br0; br < br1; ++br) {
        const uint32_t r0 = br * 128u;
        const uint32_t* w = wd + br * band_words;
        const __half* scp = scales + em.down_sc_off + static_cast<uint64_t>(br) * n_bc;
        if (br != br0) {
            if (bc0 < bc1) ldw<BITS>(w, bc0, lane, w0);
            st0 = tfq3_init_st<BITS>(w, bc0, lane);
        }
        for (uint32_t c0 = 0; c0 < cnt; c0 += kMMA) {
            const uint32_t mc = min(static_cast<uint32_t>(kMMA), cnt - c0);
            const __half* xm = g < mc ? act_rot + static_cast<uint64_t>(mem[c0 + g]) * inter : nullptr;
            float acc[4];
            mv<BITS, DOUBLE_BUF>(w, scp, bc0, bc1, s_lut, s_c64, xm, lane, w0, st0, acc);
            if (ks != 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) part[sg][ks - 1][i][lane] = acc[i];
            }
            __syncthreads();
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
            __syncthreads();
            __threadfence();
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
                __threadfence();
                const uint32_t row = mem[c0 + m] / slot_stride;
                const float* wr = wts + static_cast<uint64_t>(row) * pick_stride;
                const int32_t* pk = picks + static_cast<uint64_t>(row) * pick_stride;
                float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t q = 0; q < top_k; ++q) {
                    if (!(pk[q] >= 0 && static_cast<uint32_t>(pk[q]) < routed_experts)) continue;
                    const float* y = ey + (static_cast<uint64_t>(row) * top_k + q) * dims + r0 + lane;
                    const float wq = wr[q];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = __fmaf_rn(wq, __ldcg(y + 32 * i), a[i]);
                }
                float* o = out + static_cast<uint64_t>(row) * dims + r0 + lane;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float sh = shared ? __ldcg(shared + static_cast<uint64_t>(row) * dims + r0 + lane + 32 * i) : 0.0f;
                    o[32 * i] = __fmaf_rn(wr[top_k], sh, a[i]);
                }
            }
            __syncthreads();
        }
    }
}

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
    __shared__ uint32_t s_lut[1024];
    __shared__ uint2 s_c64[64];
    __shared__ uint32_t s_done[kMMA];
    const uint32_t place = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, ks = warp % KS, sg = warp / KS, nbands = dims >> 7;
    const uint32_t br0 = blockIdx.y * BPB, br1 = min(br0 + BPB, nbands);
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
    if (em.b_bits == 3u) {
        down_stage<3u, true>(W, scales, em, T, act_rot, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, s_lut, s_c64, s_done);
    } else if (em.b_bits == 4u) {
        down_stage<4u, false>(W, scales, em, T, act_rot, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, s_lut, s_c64, s_done);
    } else {
        down_stage<5u, false>(W, scales, em, T, act_rot, cnt, mem, top_k, slot_stride, shared_fused, ey, dims, inter, picks, wts, pick_stride, routed_experts, shared, out, ready, row_need, br0, br1, nbands, warp, lane, ks, sg, part, tg_y, s_lut, s_c64, s_done);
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
    // this call's ready counters start at zero whatever an earlier call left (gate / up and down wait for this grid)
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
    // block 0: the grouping. seen[e]: pairs of expert e so far (at the end its count); place_of[e]: its place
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
    // one warp walks the pairs in order, 32 at a time: a pair's rank among its expert's pairs is the pairs seen before
    // plus its lower peers in this chunk (__match_any_sync); a rank-0 pair opens the next place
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
            if ((peers >> lane) == 1u) seen[e] += __popc(peers);   // the chunk's last pair of e
        }
        __syncwarp();
    }
    for (uint32_t e = lane; e < experts; e += 32u)
        if (seen[e]) place_count[place_of[e]] = seen[e];
    if (lane == 0) n_places[0] = np;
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

}  // extern "C"
