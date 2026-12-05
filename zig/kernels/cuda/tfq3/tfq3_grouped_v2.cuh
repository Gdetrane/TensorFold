#pragma once
// Unified r23 Large-M Grouped Prefill (exp-010 Opt 1 + exp-009 2-bit/down_bits) & Dense Shared Expert (Opt 2).
// Requires tfq3_grouped.cu (with 2/3/4/5-bit tfq3s_q8_* and tfq3t_load) to be included beforehand.

namespace tfq3_v2 {

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// Load one half-K (64 columns) of weight words for lane `lane`: exactly BITS uint32 words.
// The separate 2-bit path loads both halves as one packed uint4.
template <uint32_t BITS>
__device__ __forceinline__ void ldw_half(const uint32_t* __restrict__ w_s, uint32_t hk, uint32_t lane,
                                         uint32_t (&w)[BITS]) {
    static_assert(BITS >= 3u && BITS <= 5u);
    if constexpr (BITS == 4u) {
        const uint4* p = reinterpret_cast<const uint4*>(w_s + static_cast<uint64_t>(hk) * 4ull * 32ull);
        uint4 v = __ldg(&p[lane]);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
    } else {
        const uint32_t* p = w_s + static_cast<uint64_t>(hk) * BITS * 32ull + lane;
#pragma unroll
        for (uint32_t i = 0u; i < BITS; ++i) w[i] = __ldg(&p[i * 32u]);
    }
}

// XOR-swizzled 64-col half-K async load of BM = 16*MS rows into `buf` (BM x 64 halfs, 16-byte chunks = BM*8).
// For MS=4 (BM=64): 512 chunks / 256 threads = 2 cp16z/thread (skips u=1 completely when nb <= 32!).
// The v2 launch ABI reserves three 64x64 half tiles. Reuse the beginning for
// two activation buffers, then for the 8 KiB FWHT slab even on a 16-row tile.
constexpr uint32_t kArenaHalfs = 3u * 64u * 64u;
// The M48 two-stage ring and the FWHT epilogue slab alias the same arena.
template <int MS>
constexpr int narrow_arena_halfs = MS == 3 ? 2 * 48 * 64 : 4096;

template <int MS>
constexpr int kAChunksPerThread = (MS * 16 * 8 + 255) / 256;

// Four aligned 32-byte sectors per warp. Rows r, r+1, r+8, r+9
// occupy disjoint groups of eight banks in the register-ordered tile.
__device__ __forceinline__ uint32_t fragment_row(uint32_t tid) {
    return ((tid >> 5) & 3) * 2 + ((tid >> 3) & 1) + ((tid >> 4) & 1) * 8;
}

__device__ __forceinline__ uint32_t fragment_word(uint32_t tid) {
    return (tid >> 7) * 8 + (tid & 7);
}

template <int MS, bool Paired = false, bool LaneTables = false>
__device__ __forceinline__ void issue_a_half(const uint32_t (&src_off)[LaneTables ? MS : kAChunksPerThread<MS>],
                                             const __half* base, uint32_t hk, uint32_t tid, __half* buf, uint32_t nb) {
    if constexpr (LaneTables) {
        // Transpose the row+8 and odd-word bits into the four consecutive
        // registers of an MMA A operand, directly at the shared-memory write.
        const uint32_t row = fragment_row(tid), p = fragment_word(tid);
        const uint32_t dst = (p >> 3) * 128 + (row & 7) * 16 + ((p >> 1) & 3) * 4 + (p & 1) * 2 + (row >> 3);
#pragma unroll
        for (int ms = 0; ms < MS; ++ms)
            tf_common::cp4(reinterpret_cast<uint32_t*>(buf) + 512 * ms + dst, base + src_off[ms] + hk * 64);
        return;
    }
    if constexpr (Paired) { if (tid >= 256u) return; }
    constexpr uint32_t total = static_cast<uint32_t>(MS * 16 * 8);
#pragma unroll
    for (int u = 0; u < kAChunksPerThread<MS>; ++u) {
        if (u > 0 && static_cast<uint32_t>(u) * 32u >= nb) break;
        uint32_t idx = tid + static_cast<uint32_t>(u) * 256u;
        if constexpr (total % 256u != 0u) {
            if (idx >= total) break;
        }
        uint32_t rl = idx >> 3;
        uint32_t c = idx & 7u;
        uint32_t c_swz = c ^ ((rl & 3u) << 1);
        auto* dst = buf + rl * 64u + (c_swz << 3);
        const bool ok = src_off[u] != 0xFFFFFFFFu;
        tf_common::cp16z(dst, ok ? base + src_off[u] + (hk << 6) : base, ok);
    }
}

// One K16 MMA across all row subtiles. B is register-direct. The lane-LUT
// layout loads a whole A fragment with one LDS.128.
template <int MS, bool LaneTables = false>
__device__ __forceinline__ void mma_reg_b(float (&b0)[MS][8], const __half* __restrict__ sm_a, int j,
                                          uint32_t g, uint32_t t, uint32_t nb,
                                          const uint32_t (&b_lo)[2], const uint32_t (&b_hi)[2]) {
    const uint32_t c = (static_cast<uint32_t>(j) << 1) | (t >> 1);
    const uint32_t c_swz = c ^ ((g & 3u) << 1);
    const uint32_t col_swz = (c_swz << 3) | ((t & 1u) << 2);
    const __half* a0_base = sm_a + g * 64u + col_swz;
    const __half* a1_base = a0_base + 8u * 64u;
#pragma unroll
    for (int ms = 0; ms < MS; ++ms) {
        if (static_cast<uint32_t>(ms) * 16u < nb) {
            uint4 v;
            if constexpr (LaneTables) {
                v = reinterpret_cast<const uint4*>(sm_a)[(ms * 4 + j) * 32 + g * 4 + t];
            } else {
                const uint2 v0 = *reinterpret_cast<const uint2*>(a0_base + ms * 16u * 64u);
                const uint2 v1 = *reinterpret_cast<const uint2*>(a1_base + ms * 16u * 64u);
                v = make_uint4(v0.x, v1.x, v0.y, v1.y);
            }
            const uint32_t a[4] = {v.x, v.y, v.z, v.w};
            float d0[4] = {b0[ms][0], b0[ms][1], b0[ms][2], b0[ms][3]};
            float d1[4] = {b0[ms][4], b0[ms][5], b0[ms][6], b0[ms][7]};
            qmm_frag::mma_f16_v(d0, a, b_lo);
            qmm_frag::mma_f16_v(d1, a, b_hi);
            b0[ms][0] = d0[0]; b0[ms][1] = d0[1]; b0[ms][2] = d0[2]; b0[ms][3] = d0[3];
            b0[ms][4] = d1[0]; b0[ms][5] = d1[1]; b0[ms][6] = d1[2]; b0[ms][7] = d1[3];
        }
    }
}

// Decode in the consuming MMA lane for one 64-col half-K block (supports 2/3/4/5-bit).
template <uint32_t BITS, int MS, bool LaneTables = false>
__device__ __forceinline__ void bc_half_w(const uint32_t (&w)[BITS], const uint32_t* lut, const uint2* c64,
                                          uint32_t& st, uint32_t g, uint32_t t,
                                          const __half* __restrict__ sm_a, uint32_t nb, float (&b0)[MS][8]) {
    __half2 q0a, q0b, q1a, q1b;
    if constexpr (BITS <= 3u || LaneTables) {
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            tfq3_decode_mma<BITS, LaneTables>(w, st, j, lut, c64, q0a, q0b, q1a, q1b);
            const uint32_t b_lo[2] = {h2u(q0a), h2u(q0b)};
            const uint32_t b_hi[2] = {h2u(q1a), h2u(q1b)};
            mma_reg_b<MS, LaneTables>(b0, sm_a, j, g, t, nb, b_lo, b_hi);
        }
        st = w[BITS - 1u];
    } else if constexpr (BITS == 4u) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            tfq3s_q8_4b(st, w[j], lut, c64, q0a, q0b, q1a, q1b);
            const uint32_t b_lo[2] = {h2u(q0a), h2u(q0b)};
            const uint32_t b_hi[2] = {h2u(q1a), h2u(q1b)};
            mma_reg_b<MS, LaneTables>(b0, sm_a, j, g, t, nb, b_lo, b_hi);
        }
    } else {
        uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
        uint32_t hv[4] = {w0 >> 24, (w1 >> 16) & 255u, (w2 >> 8) & 255u, w3 & 255u};
        uint32_t lv[4] = {(w0 << 8) | (w1 >> 24), (w1 << 16) | (w2 >> 16), (w2 << 24) | (w3 >> 8), w4};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            tfq3s_q8_5b(st, hv[j], lv[j], lut, c64, q0a, q0b, q1a, q1b);
            const uint32_t b_lo[2] = {h2u(q0a), h2u(q0b)};
            const uint32_t b_hi[2] = {h2u(q1a), h2u(q1b)};
            mma_reg_b<MS, LaneTables>(b0, sm_a, j, g, t, nb, b_lo, b_hi);
        }
    }
}

// Zero-register L2 prefetch of one half-K (or full bc for 2b) ahead for cold-DRAM hiding on GB10.
template <uint32_t BITS>
__device__ __forceinline__ void prefetch_w_l2(const uint32_t* __restrict__ w_s, uint32_t hk, uint32_t lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (BITS == 2u) {
        if ((hk & 1u) == 0u && lane < 4u) {
            const uint32_t* p = w_s + (static_cast<uint64_t>(hk >> 1) * 4ull + lane) * 32ull;
            asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p));
        }
    } else {
        if (lane < BITS) {
            const uint32_t* p = w_s + (static_cast<uint64_t>(hk) * BITS + lane) * 32ull;
            asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p));
        }
    }
#else
    (void)w_s; (void)hk; (void)lane;
#endif
}

// R2 reads each packed K128 exactly once. Volatile PTX keeps the following
// block's independent requests ahead of the current block's decode and MMA.
template <uint32_t Bits>
__device__ __forceinline__ void load_packed_k128(const uint32_t* p, uint32_t lane, uint32_t (&w)[2 * Bits]) {
    if constexpr (Bits == 2 || Bits == 4) {
#pragma unroll
        for (int i = 0; i < Bits / 2; ++i) {
            const uint4* src = reinterpret_cast<const uint4*>(p) + i * 32 + lane;
            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(w[4 * i]), "=r"(w[4 * i + 1]), "=r"(w[4 * i + 2]), "=r"(w[4 * i + 3]) : "l"(src));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 2 * Bits; ++i)
            asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(w[i]) : "l"(p + i * 32 + lane));
    }
}

// Double-buffer 64 columns of activations. The CTA barrier protects both the next read and reuse of the other buffer.
template <uint32_t BITS, int MS, bool Paired = false, bool LaneTables = false, bool Lookahead = false>
__device__ __forceinline__ void kloop_v2(const uint32_t* __restrict__ w_s, const __half* __restrict__ sc0,
                                         uint32_t n_bc, const uint32_t* lut, const uint2* c64,
                                         const uint32_t (&src_off)[LaneTables ? MS : kAChunksPerThread<MS>], const __half* base,
                                         uint32_t tid, uint32_t lane, __half* a_ring, uint32_t nb,
                                         float (&acc)[MS][8]) {
    constexpr uint32_t stage_elems = static_cast<uint32_t>(MS * 16 * 64);
    // The epilogue's 16 KiB arena holds two whole K128 stages for <=32 rows.
    constexpr bool full_stage = LaneTables && MS <= 2;
    const uint32_t n_hk = n_bc * 2u;
    const uint32_t packed = tfq3_packed_lane(lane), g = lane >> 2, t = lane & 3u;
    uint32_t st = tfq3_init_st<BITS>(w_s, 0u, packed);
#pragma unroll
    for (int ms = 0; ms < MS; ++ms) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }
    // Start the first activation copy and prefetch the next packed weights.
    issue_a_half<MS, Paired, LaneTables>(src_off, base, 0u, tid, a_ring, nb);
    if constexpr (full_stage)
        issue_a_half<MS, Paired, LaneTables>(src_off, base, 1, tid, a_ring + stage_elems, nb);
    tf_common::cp_commit();
    uint32_t ahead[2 * BITS];
    if constexpr (Lookahead) {
        load_packed_k128<BITS>(w_s, packed, ahead);
    } else {
#pragma unroll
        for (uint32_t pf = 1u; pf <= 4u; ++pf) {
            if (pf < n_hk) prefetch_w_l2<BITS>(w_s, pf, lane);
        }
    }
    float b0[MS][8];
    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        uint32_t current_w[2 * BITS];
        if constexpr (Lookahead) {
#pragma unroll
            for (int i = 0; i < 2 * BITS; ++i) current_w[i] = ahead[i];
            if (bc + 1 < n_bc)
                load_packed_k128<BITS>(w_s + uint64_t(bc + 1) * (2 * BITS * 32), packed, ahead);
        }
#pragma unroll
        for (int ms = 0; ms < MS; ++ms) {
#pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
        }
        __half* current = a_ring;
        if constexpr (full_stage) {
            current += (bc & 1) * 2 * stage_elems;
            __half* next = a_ring + ((bc + 1) & 1) * 2 * stage_elems;
            tf_common::cp_wait<0>();
            __syncthreads();
            if (bc + 1 < n_bc) {
                issue_a_half<MS, Paired, LaneTables>(src_off, base, 2 * bc + 2, tid, next, nb);
                issue_a_half<MS, Paired, LaneTables>(src_off, base, 2 * bc + 3, tid, next + stage_elems, nb);
            }
            tf_common::cp_commit();
        }
        uint4 block2;
        if constexpr (BITS == 2u && !Lookahead) {
            if (bc + 2u < n_bc) prefetch_w_l2<2u>(w_s, (bc + 2u) * 2u, lane);
            block2 = __ldg(reinterpret_cast<const uint4*>(w_s) + static_cast<uint64_t>(bc) * 32u + packed);
        }
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t hk = bc * 2u + h;
            uint32_t words[BITS];
            if constexpr (Lookahead) {
#pragma unroll
                for (int i = 0; i < BITS; ++i) words[i] = current_w[h * BITS + i];
            } else if constexpr (BITS == 2u) {
                words[0] = h ? block2.z : block2.x;
                words[1] = h ? block2.w : block2.y;
            } else {
                if (hk + 4u < n_hk) prefetch_w_l2<BITS>(w_s, hk + 4u, lane);
                ldw_half<BITS>(w_s, hk, packed, words);
            }
            if constexpr (!full_stage) {
                tf_common::cp_wait<0>();
                __syncthreads();
                if (hk + 1u < n_hk)
                    issue_a_half<MS, Paired, LaneTables>(src_off, base, hk + 1u, tid, a_ring + (1u - h) * stage_elems, nb);
                tf_common::cp_commit();
            }
            bc_half_w<BITS, MS, LaneTables>(words, lut, c64, st, g, t, current + h * stage_elems, nb, b0);
        }
        const float fsv = __half2float(__ldg(&sc0[bc]));
#pragma unroll
        for (int ms = 0; ms < MS; ++ms) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = fmaf(b0[ms][i], fsv, acc[ms][i]);
        }
    }
    tf_common::cp_wait<0>();
    __syncthreads();
}

// Dynamic shared memory size for v2 grouped kernels (all < 48 KB -> 2 blocks/SM without extra opt-in):
//   At BM=64 (MS=4):
//     gu_b2 / gu_b3     = 24,576 + 16,384 + 1,536 = 42,496 B (41.5 KB)
//     down_b2 / down_b3 = 24,576 +      0 + 1,536 = 26,112 B (25.5 KB)
//     gu_v2 (2/3/4/5b)  = 24,576 + 16,384 + 4,608 = 45,568 B (44.5 KB)
//     down_v2 (2/3/4/5b)= 24,576 +      0 + 4,608 = 29,184 B (28.5 KB)
template <int MS, bool SMALL_LUT>
__host__ __device__ constexpr uint32_t smem_bytes_v2(bool gate) {
    constexpr uint32_t a_bytes = kArenaHalfs * sizeof(__half);
    const uint32_t g_bytes = gate ? static_cast<uint32_t>(MS) * 16u * 128u * 2u : 0u;
    constexpr uint32_t t_bytes = SMALL_LUT ? (256u * 4u + 64u * 8u) : (1024u * 4u + 64u * 8u);
    return a_bytes + g_bytes + t_bytes;
}

// Constant-index dispatch so `acc[MS][8]` stays 100% in registers (0 B stack) even when epilogue ms loop is not unrolled.
template <int MS>
__device__ __forceinline__ void park_ms_v2(const float (&acc)[MS][8], int ms, uint32_t sg, uint32_t lane, float* f) {
    if (ms == 0) tfq3g_park<MS>(acc, 0, sg, lane, f);
    else if (ms == 1) tfq3g_park<MS>(acc, 1, sg, lane, f);
    else if (ms == 2) tfq3g_park<MS>(acc, 2, sg, lane, f);
    else if constexpr (MS > 3) {
        if (ms == 3) tfq3g_park<MS>(acc, 3, sg, lane, f);
    }
}

template <uint32_t BITS, int MS, bool SMALL_LUT, bool M48 = false>
__device__ void gu_impl_v2(const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta& em,
                           const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot,
                           const uint32_t* __restrict__ pair_src, const Tfq3Tile& tl, __half* __restrict__ act_rot,
                           uint32_t dims, uint32_t inter, uint32_t top_k, float lim, uint32_t act_mode,
                           unsigned char* smem) {
    if constexpr (MS == 4 && SMALL_LUT) {
        if (tl.nb <= 16u)
            return gu_impl_v2<BITS, 1, SMALL_LUT>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, smem);
    } else if constexpr (M48 && MS == 3) {
        if (tl.nb <= 16u)
            return gu_impl_v2<BITS, 1, SMALL_LUT, true>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, smem);
        if (tl.nb <= 32u)
            return gu_impl_v2<BITS, 2, SMALL_LUT, true>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, smem);
    }
    constexpr int arena = M48 ? narrow_arena_halfs<MS> : kArenaHalfs;
    __half* a_ring = reinterpret_cast<__half*>(smem);
    __nv_bfloat16* gate = reinterpret_cast<__nv_bfloat16*>(a_ring + arena);
    uint32_t* lut = reinterpret_cast<uint32_t*>(gate + MS * 16 * 128);
    uint2* c64 = reinterpret_cast<uint2*>(lut + (SMALL_LUT ? 256 : 1024));
    float* f = reinterpret_cast<float*>(smem);  // 8,192 B epilogue slab overlaid on a_ring (24,576 B)
    const uint32_t rb = blockIdx.x, r0 = rb * 128u, n_bc = dims >> 7, nb = tl.nb;
    const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, strip = rb * 8u + sg;
    tfq3t_load<BITS>(T, lut, c64, tid);

    uint32_t src_off[kAChunksPerThread<MS>];
    constexpr uint32_t total = static_cast<uint32_t>(MS * 16 * 8);
#pragma unroll
    for (int u = 0; u < kAChunksPerThread<MS>; ++u) {
        uint32_t idx = tid + static_cast<uint32_t>(u) * 256u;
        if (idx < total) {
            uint32_t rl = idx >> 3, cl = (idx & 7u) << 3;
            src_off[u] = rl < nb ? (pair_src[tl.p0 + rl] / top_k) * dims + cl : 0xFFFFFFFFu;
        } else {
            src_off[u] = 0xFFFFFFFFu;
        }
    }
    float acc[MS][8];
#pragma unroll 1
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        uint64_t woff = pass == 0u ? em.gate_word_off : em.up_word_off;
        uint32_t soff = pass == 0u ? em.gate_sc_off : em.up_sc_off;
        const uint32_t* w_s = W + woff + static_cast<uint64_t>(strip) * n_bc * (BITS * 2u) * 32ull;
        const __half* sc0 = scales + soff + static_cast<uint64_t>(rb) * n_bc;
        kloop_v2<BITS, MS>(w_s, sc0, n_bc, lut, c64, src_off, X_rot, tid, lane, a_ring, M48 ? MS * 16u : nb, acc);
#pragma unroll 1
        for (int ms = 0; ms < MS; ++ms) {
            if (!M48 && static_cast<uint32_t>(ms) * 16u >= nb) break;
            park_ms_v2<MS>(acc, ms, sg, lane, f);
            __syncthreads();
            for (uint32_t m = sg; m < 16u; m += 8u) {
                uint32_t mm = static_cast<uint32_t>(ms) * 16u + m;
                if (mm >= nb) break;
                // Read laneid here to keep the FWHT predicates and sign hashes out
                // of the MMA loop's live register set on sm_121.
                uint32_t ep_lane = lane;
                if constexpr (M48) asm volatile("mov.u32 %0, %%laneid;" : "=r"(ep_lane));
                const float* ys = f + m * 128u;
                float4 v = make_float4(ys[ep_lane], ys[ep_lane + 32u], ys[ep_lane + 64u], ys[ep_lane + 96u]);
                tfq3_fwht128_simd4(v, ep_lane);
                v.x *= tfq3_sgn(0x9E3779B9u, r0 + ep_lane + 0u);  v.y *= tfq3_sgn(0x9E3779B9u, r0 + ep_lane + 32u);
                v.z *= tfq3_sgn(0x9E3779B9u, r0 + ep_lane + 64u); v.w *= tfq3_sgn(0x9E3779B9u, r0 + ep_lane + 96u);
                __nv_bfloat16* gp = gate + mm * 128u;
                if (pass == 0u) {
                    gp[ep_lane] = __float2bfloat16(v.x); gp[ep_lane + 32u] = __float2bfloat16(v.y);
                    gp[ep_lane + 64u] = __float2bfloat16(v.z); gp[ep_lane + 96u] = __float2bfloat16(v.w);
                } else {
                    float4 z;
                    z.x = tfq3_glu(__bfloat162float(gp[ep_lane + 0u]),  v.x, lim, act_mode) * tfq3_sgn(0x12345678u, r0 + ep_lane + 0u);
                    z.y = tfq3_glu(__bfloat162float(gp[ep_lane + 32u]), v.y, lim, act_mode) * tfq3_sgn(0x12345678u, r0 + ep_lane + 32u);
                    z.z = tfq3_glu(__bfloat162float(gp[ep_lane + 64u]), v.z, lim, act_mode) * tfq3_sgn(0x12345678u, r0 + ep_lane + 64u);
                    z.w = tfq3_glu(__bfloat162float(gp[ep_lane + 96u]), v.w, lim, act_mode) * tfq3_sgn(0x12345678u, r0 + ep_lane + 96u);
                    tfq3_fwht128_simd4(z, ep_lane);
                    __half* dst = act_rot + static_cast<uint64_t>(tl.p0 + mm) * inter + r0;
                    dst[ep_lane + 0u] = __float2half(z.x);  dst[ep_lane + 32u] = __float2half(z.y);
                    dst[ep_lane + 64u] = __float2half(z.z); dst[ep_lane + 96u] = __float2half(z.w);
                }
            }
            __syncthreads();
        }
    }
}

template <uint32_t BITS, int MS, bool SMALL_LUT, bool M48 = false, bool ACC = false>
__device__ void down_impl_v2(const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta& em,
                             const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot,
                             const uint32_t* __restrict__ pair_src, const Tfq3Tile& tl, void* __restrict__ ey,
                             uint32_t dims, uint32_t inter, uint32_t top_k, uint32_t out_slot_stride,
                             uint32_t out_f32, unsigned char* smem, const float* wts = nullptr) {
    if constexpr (MS == 4 && SMALL_LUT) {
        if (tl.nb <= 16u)
            return down_impl_v2<BITS, 1, SMALL_LUT, false, ACC>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, smem, wts);
    } else if constexpr (M48 && MS == 3) {
        if (tl.nb <= 16u)
            return down_impl_v2<BITS, 1, SMALL_LUT, true, ACC>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, smem, wts);
        if (tl.nb <= 32u)
            return down_impl_v2<BITS, 2, SMALL_LUT, true, ACC>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, smem, wts);
    }
    constexpr int arena = M48 ? narrow_arena_halfs<MS> : kArenaHalfs;
    __half* a_ring = reinterpret_cast<__half*>(smem);
    uint32_t* lut = reinterpret_cast<uint32_t*>(a_ring + arena);
    uint2* c64 = reinterpret_cast<uint2*>(lut + (SMALL_LUT ? 256 : 1024));
    float* f = reinterpret_cast<float*>(smem);
    const uint32_t rb = blockIdx.x, r0 = rb * 128u, n_bc = inter >> 7, nb = tl.nb;
    const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, strip = rb * 8u + sg;
    tfq3t_load<BITS>(T, lut, c64, tid);

    uint32_t src_off[kAChunksPerThread<MS>];
    constexpr uint32_t total = static_cast<uint32_t>(MS * 16 * 8);
#pragma unroll
    for (int u = 0; u < kAChunksPerThread<MS>; ++u) {
        uint32_t idx = tid + static_cast<uint32_t>(u) * 256u;
        if (idx < total) {
            uint32_t rl = idx >> 3, cl = (idx & 7u) << 3;
            src_off[u] = rl < nb ? (tl.p0 + rl) * inter + cl : 0xFFFFFFFFu;
        } else {
            src_off[u] = 0xFFFFFFFFu;
        }
    }
    const uint32_t* w_s = W + em.down_word_off + static_cast<uint64_t>(strip) * n_bc * (BITS * 2u) * 32ull;
    const __half* sc0 = scales + em.down_sc_off + static_cast<uint64_t>(rb) * n_bc;
    float acc[MS][8];
    kloop_v2<BITS, MS>(w_s, sc0, n_bc, lut, c64, src_off, act_rot, tid, lane, a_ring, M48 ? MS * 16u : nb, acc);
#pragma unroll 1
    for (int ms = 0; ms < MS; ++ms) {
        if (!M48 && static_cast<uint32_t>(ms) * 16u >= nb) break;
        park_ms_v2<MS>(acc, ms, sg, lane, f);
        __syncthreads();
        for (uint32_t m = sg; m < 16u; m += 8u) {
            uint32_t mm = static_cast<uint32_t>(ms) * 16u + m;
            if (mm >= nb) break;
            const float* ys = f + m * 128u;
            float4 v = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq3_fwht128_simd4(v, lane);
            uint32_t p = pair_src[tl.p0 + mm], row = p / top_k, s = p - row * top_k;
            if constexpr (ACC) {
                const float weight = wts[static_cast<uint64_t>(row) * (top_k + 1u) + s];
                float* dst = static_cast<float*>(ey) + static_cast<uint64_t>(row) * dims + r0 + lane;
                atomicAdd(dst + 0, v.x * tfq3_sgn(0x9E3779B9u, r0 + lane + 0u) * weight);
                atomicAdd(dst + 32, v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u) * weight);
                atomicAdd(dst + 64, v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u) * weight);
                atomicAdd(dst + 96, v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u) * weight);
            } else {
                uint64_t base = (static_cast<uint64_t>(row) * out_slot_stride + s) * dims + r0;
                tfq3_store(ey, base + lane + 0u,  v.x * tfq3_sgn(0x9E3779B9u, r0 + lane + 0u),  out_f32);
                tfq3_store(ey, base + lane + 32u, v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), out_f32);
                tfq3_store(ey, base + lane + 64u, v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), out_f32);
                tfq3_store(ey, base + lane + 96u, v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), out_f32);
            }
        }
        __syncthreads();
    }
}

// ---- Opt 2: Fast Dense Shared Expert Dequant-to-FP16 (rotated domain, 64x prescaled) + Fused Epilogues --------

template <uint32_t BITS>
__device__ void dequant_f16_impl(const uint32_t* __restrict__ W, const __half* __restrict__ scales,
                                 const Tfq3Tables* __restrict__ T, __half* __restrict__ dst,
                                 uint32_t rb_in, uint32_t rb_out, uint32_t k_cols,
                                 uint32_t* s_lut, uint2* s_c64, __half (*s_tile)[16 * 16]) {
    const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    tfq3t_load<BITS>(T, s_lut, s_c64, tid);
    __syncthreads();

    const uint32_t strip_in = rb_in * 8u + sg;
    const uint32_t n_bc = k_cols >> 7;
    const uint32_t ks = gridDim.y, kp = blockIdx.y;
    const uint32_t per = (n_bc + ks - 1u) / ks;
    const uint32_t bc0 = min(kp * per, n_bc), bc1 = min(bc0 + per, n_bc);
    if (bc0 >= bc1) return;

    const uint32_t* w_s = W + static_cast<uint64_t>(strip_in) * n_bc * (BITS * 2u) * 32ull;
    const __half* sc0 = scales + static_cast<uint64_t>(rb_in) * n_bc;
    uint32_t st = tfq3_init_st<BITS>(w_s, bc0, lane);
    const int2 home = tfq3_frag_home(lane);
    const uint32_t row_base = (rb_out * 8u + sg) * 16u;

    auto flush16 = [&](__half2 q0a, __half2 q0b, __half2 q1a, __half2 q1b, __half2 sv, uint32_t col) {
#if TFQ3_V4_SHARED
        // Four packed lanes cover a 32-byte sector in each of two output rows.
        // Store their eight bytes directly instead of transposing via shared memory.
        __half* dst0 = dst + static_cast<uint64_t>(row_base + home.y) * k_cols + col + home.x;
        *reinterpret_cast<uint2*>(dst0) = make_uint2(h2u(__hmul2(q0a, sv)), h2u(__hmul2(q0b, sv)));
        *reinterpret_cast<uint2*>(dst0 + 8ull * k_cols) = make_uint2(h2u(__hmul2(q1a, sv)), h2u(__hmul2(q1b, sv)));
#else
        __half* my_tile = s_tile[sg];
        const uint32_t wr_r = lane >> 1, wr_c = (lane & 1u) << 3;
        __half2* p0 = reinterpret_cast<__half2*>(my_tile + home.y * 16 + home.x);
        __half2* p1 = reinterpret_cast<__half2*>(my_tile + (home.y + 8) * 16 + home.x);
        p0[0] = __hmul2(q0a, sv); p0[1] = __hmul2(q0b, sv);
        p1[0] = __hmul2(q1a, sv); p1[1] = __hmul2(q1b, sv);
        __syncwarp();
        uint4 v = *reinterpret_cast<const uint4*>(my_tile + wr_r * 16u + wr_c);
        *reinterpret_cast<uint4*>(dst + static_cast<uint64_t>(row_base + wr_r) * k_cols + col + wr_c) = v;
        __syncwarp();
#endif
    };

    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        const __half2 sv = __float2half2_rn(__half2float(__ldg(&sc0[bc])) * 64.0f);
        __half2 q0a, q0b, q1a, q1b;
        if constexpr (BITS == 2u) {
            const uint4* w4 = reinterpret_cast<const uint4*>(w_s);
            const uint4 v4 = __ldg(&w4[static_cast<uint64_t>(bc) * 32ull + lane]);
            const uint32_t mv[8] = {v4.x >> 16, v4.x & 0xFFFFu, v4.y >> 16, v4.y & 0xFFFFu,
                                    v4.z >> 16, v4.z & 0xFFFFu, v4.w >> 16, v4.w & 0xFFFFu};
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                tfq3s_q8_2b(st, mv[j], s_lut, s_c64, q0a, q0b, q1a, q1b);
                flush16(q0a, q0b, q1a, q1b, sv, (bc << 7) + j * 16u);
            }
        } else {
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                uint32_t w[BITS];
                ldw_half<BITS>(w_s, bc * 2u + h, lane, w);
                const uint32_t col_h = (bc << 7) + (h << 6);
                if constexpr (BITS == 4u) {
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        tfq3s_q8_4b(st, w[j], s_lut, s_c64, q0a, q0b, q1a, q1b);
                        flush16(q0a, q0b, q1a, q1b, sv, col_h + j * 16u);
                    }
                } else if constexpr (BITS == 5u) {
                    uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
                    uint32_t hv[4] = {w0 >> 24, (w1 >> 16) & 255u, (w2 >> 8) & 255u, w3 & 255u};
                    uint32_t lv[4] = {(w0 << 8) | (w1 >> 24), (w1 << 16) | (w2 >> 16), (w2 << 24) | (w3 >> 8), w4};
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        tfq3s_q8_5b(st, hv[j], lv[j], s_lut, s_c64, q0a, q0b, q1a, q1b);
                        flush16(q0a, q0b, q1a, q1b, sv, col_h + j * 16u);
                    }
                } else {
                    uint32_t a0 = w[0], a1 = w[1], a2 = w[2];
                    uint32_t mv[4] = {a0 >> 8, ((a0 << 16) | (a1 >> 16)) & 0xFFFFFFu,
                                      ((a1 << 8) | (a2 >> 24)) & 0xFFFFFFu, a2 & 0xFFFFFFu};
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        tfq3s_q8_3b(st, mv[j], s_lut, s_c64, q0a, q0b, q1a, q1b);
                        flush16(q0a, q0b, q1a, q1b, sv, col_h + j * 16u);
                    }
                }
            }
        }
    }
}

}  // namespace tfq3_v2

extern "C" {

#if TFQ3_V4_GROUPED
// Up to 48 pairs per tile, using only the populated 16-row MMA subtiles.
__global__ void __launch_bounds__(256, 2) tf_dsv41_tfq3_gp_gu_m48(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, __half* __restrict__ act_rot,
    uint32_t dims, uint32_t inter, uint32_t top_k, float lim, uint32_t act_mode
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char sm[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    const uint32_t bits = em.b_bits;
    if (bits == 2u)
        tfq3_v2::gu_impl_v2<2u, 3, true, true>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, sm);
    else if (bits == 3u)
        tfq3_v2::gu_impl_v2<3u, 3, true, true>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, sm);
}

__global__ void __launch_bounds__(256, 2) tf_dsv41_tfq3_gp_down_m48(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t top_k, uint32_t out_slot_stride, uint32_t out_f32
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char sm[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    const uint32_t bits = tfq3_down_bits(em);
    if (bits == 2u)
        tfq3_v2::down_impl_v2<2u, 3, true, true>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, sm);
    else if (bits == 3u)
        tfq3_v2::down_impl_v2<3u, 3, true, true>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, sm);
}

#if TFQ3_PF_ATOMICS
__global__ void __launch_bounds__(256, 2) tf_dsv41_tfq3_gp_down_acc_m48(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, float* __restrict__ out,
    uint32_t dims, uint32_t inter, uint32_t top_k, const float* __restrict__ wts
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char sm[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    const uint32_t bits = tfq3_down_bits(em);
    if (bits == 2u)
        tfq3_v2::down_impl_v2<2u, 3, true, true, true>(W, scales, em, T, act_rot, pair_src, tl, out, dims, inter, top_k, 0, 1, sm, wts);
    else if (bits == 3u)
        tfq3_v2::down_impl_v2<3u, 3, true, true, true>(W, scales, em, T, act_rot, pair_src, tl, out, dims, inter, top_k, 0, 1, sm, wts);
}
#endif
#endif

// Opt 1a: 3-bit specialized BM=64 (MS=4) grouped gate/up (2 blocks/SM, 42,496 B smem).
__global__ void __launch_bounds__(256, 2) tf_dsv41_tfq3_gp_gu_b3(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, __half* __restrict__ act_rot,
    uint32_t dims, uint32_t inter, uint32_t top_k, float lim, uint32_t act_mode
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char sm[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    if (em.b_bits != 3u) return;
    tfq3_v2::gu_impl_v2<3u, 4, true>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, sm);
}

// Opt 1b: 3-bit specialized BM=64 (MS=4) grouped down (2 blocks/SM, 26,112 B smem, down_bits-aware).
__global__ void __launch_bounds__(256, 2) tf_dsv41_tfq3_gp_down_b3(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t top_k, uint32_t out_slot_stride, uint32_t out_f32
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char sm[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    if (tfq3_down_bits(em) != 3u) return;
    tfq3_v2::down_impl_v2<3u, 4, true>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, sm);
}

#if TFQ3_PF_ATOMICS
__global__ void __launch_bounds__(256, 2) tf_dsv41_tfq3_gp_down_acc_b3(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, float* __restrict__ out,
    uint32_t dims, uint32_t inter, uint32_t top_k, const float* __restrict__ wts
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char sm[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    if (tfq3_down_bits(em) != 3u) return;
    tfq3_v2::down_impl_v2<3u, 4, true, false, true>(W, scales, em, T, act_rot, pair_src, tl, out, dims, inter, top_k, 0, 1, sm, wts);
}
#endif

// Opt 1c: 2-bit specialized BM=64 (MS=4) grouped gate/up (2 blocks/SM, 42,496 B smem) for 2b / 2.33b layers.
__global__ void __launch_bounds__(256, 2) tf_dsv41_tfq3_gp_gu_b2(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, __half* __restrict__ act_rot,
    uint32_t dims, uint32_t inter, uint32_t top_k, float lim, uint32_t act_mode
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char sm[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    if (em.b_bits != 2u) return;
    tfq3_v2::gu_impl_v2<2u, 4, true>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, sm);
}

// Opt 1d: 2-bit specialized BM=64 (MS=4) grouped down (2 blocks/SM, 26,112 B smem, down_bits-aware).
__global__ void __launch_bounds__(256, 2) tf_dsv41_tfq3_gp_down_b2(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t top_k, uint32_t out_slot_stride, uint32_t out_f32
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char sm[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    if (tfq3_down_bits(em) != 2u) return;
    tfq3_v2::down_impl_v2<2u, 4, true>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, sm);
}

#if TFQ3_PF_ATOMICS
__global__ void __launch_bounds__(256, 2) tf_dsv41_tfq3_gp_down_acc_b2(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, float* __restrict__ out,
    uint32_t dims, uint32_t inter, uint32_t top_k, const float* __restrict__ wts
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char sm[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    if (tfq3_down_bits(em) != 2u) return;
    tfq3_v2::down_impl_v2<2u, 4, true, false, true>(W, scales, em, T, act_rot, pair_src, tl, out, dims, inter, top_k, 0, 1, sm, wts);
}
#endif

// Opt 1e: Generic 2/3/4/5-bit BM=64 (MS=4) grouped gate/up (2 blocks/SM, 45,568 B smem) for mixed layers.
__global__ void __launch_bounds__(256, 2) tf_dsv41_tfq3_gp_gu_v2(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, __half* __restrict__ act_rot,
    uint32_t dims, uint32_t inter, uint32_t top_k, float lim, uint32_t act_mode
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char sm[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    if (em.b_bits == 2u) tfq3_v2::gu_impl_v2<2u, 4, false>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, sm);
    else if (em.b_bits == 3u) tfq3_v2::gu_impl_v2<3u, 4, false>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, sm);
    else if (em.b_bits == 4u) tfq3_v2::gu_impl_v2<4u, 4, false>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, sm);
    else tfq3_v2::gu_impl_v2<5u, 4, false>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, sm);
}

// Opt 1f: Generic 2/3/4/5-bit BM=64 (MS=4) grouped down (2 blocks/SM, 29,184 B smem, down_bits-aware).
__global__ void __launch_bounds__(256, 2) tf_dsv41_tfq3_gp_down_v2(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t top_k, uint32_t out_slot_stride, uint32_t out_f32
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char sm[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    uint32_t db = tfq3_down_bits(em);
    if (db == 2u) tfq3_v2::down_impl_v2<2u, 4, false>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, sm);
    else if (db == 3u) tfq3_v2::down_impl_v2<3u, 4, false>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, sm);
    else if (db == 4u) tfq3_v2::down_impl_v2<4u, 4, false>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, sm);
    else tfq3_v2::down_impl_v2<5u, 4, false>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, sm);
}

#if TFQ3_PF_ATOMICS
__global__ void __launch_bounds__(256, 2) tf_dsv41_tfq3_gp_down_acc_v2(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, float* __restrict__ out,
    uint32_t dims, uint32_t inter, uint32_t top_k, const float* __restrict__ wts
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char sm[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    uint32_t db = tfq3_down_bits(em);
    if (db == 2u) tfq3_v2::down_impl_v2<2u, 4, false, false, true>(W, scales, em, T, act_rot, pair_src, tl, out, dims, inter, top_k, 0, 1, sm, wts);
    else if (db == 3u) tfq3_v2::down_impl_v2<3u, 4, false, false, true>(W, scales, em, T, act_rot, pair_src, tl, out, dims, inter, top_k, 0, 1, sm, wts);
    else if (db == 4u) tfq3_v2::down_impl_v2<4u, 4, false, false, true>(W, scales, em, T, act_rot, pair_src, tl, out, dims, inter, top_k, 0, 1, sm, wts);
    else tfq3_v2::down_impl_v2<5u, 4, false, false, true>(W, scales, em, T, act_rot, pair_src, tl, out, dims, inter, top_k, 0, 1, sm, wts);
}
#endif

// Opt 2a: Dequantize expert `eid`'s gate|up (which_proj == 0 -> [2*I, D]) or down (which_proj == 1 -> [D, I]) into FP16 (64x prescaled).
__global__ void __launch_bounds__(256) tf_tfq3_dequant_f16(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, uint32_t eid, uint32_t which_proj,
    __half* __restrict__ dst, uint32_t dims, uint32_t inter
) {
    __shared__ uint32_t s_lut[1024];
    __shared__ uint2 s_c64[64];
    __shared__ __align__(16) __half s_tile[8][16 * 16];  // 8,704 B shared across 2b/3b/4b/5b
    const Tfq3ExpertMeta em = metas[eid];
    const uint32_t bits = (which_proj == 0u) ? em.b_bits : tfq3_down_bits(em);
    uint64_t woff;
    uint32_t soff, k_cols, rb_out = blockIdx.x, rb_in = blockIdx.x;
    if (which_proj == 0u) {
        const uint32_t half_bands = inter >> 7;
        const bool is_up = rb_out >= half_bands;
        rb_in = is_up ? (rb_out - half_bands) : rb_out;
        woff = is_up ? em.up_word_off : em.gate_word_off;
        soff = is_up ? em.up_sc_off : em.gate_sc_off;
        k_cols = dims;
    } else {
        woff = em.down_word_off;
        soff = em.down_sc_off;
        k_cols = inter;
    }
    if (bits == 4u) tfq3_v2::dequant_f16_impl<4u>(W + woff, scales + soff, T, dst, rb_in, rb_out, k_cols, s_lut, s_c64, s_tile);
    else if (bits == 5u) tfq3_v2::dequant_f16_impl<5u>(W + woff, scales + soff, T, dst, rb_in, rb_out, k_cols, s_lut, s_c64, s_tile);
    else if (bits == 3u) tfq3_v2::dequant_f16_impl<3u>(W + woff, scales + soff, T, dst, rb_in, rb_out, k_cols, s_lut, s_c64, s_tile);
    else tfq3_v2::dequant_f16_impl<2u>(W + woff, scales + soff, T, dst, rb_in, rb_out, k_cols, s_lut, s_c64, s_tile);
}

// Opt 2b: Fused shared gate|up epilogue: C_gu fp32 [rows, 2*inter] -> inv-FWHT + SwiGLU + fwd-FWHT -> act_rot fp16 [rows, inter].
__global__ void __launch_bounds__(256) tf_tfq3_shared_glu_fwht(
    const float* __restrict__ c_gu, __half* __restrict__ act_rot,
    uint32_t rows, uint32_t inter, float lim, uint32_t act_mode
) {
    const uint32_t rb = blockIdx.x, r0 = rb * 128u;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.y * 8u + warp;
    if (row >= rows) return;
    const uint64_t base_g = static_cast<uint64_t>(row) * (2u * inter) + r0;
    const uint64_t base_u = base_g + inter;
    float4 gv = make_float4(c_gu[base_g + lane], c_gu[base_g + lane + 32u], c_gu[base_g + lane + 64u], c_gu[base_g + lane + 96u]);
    float4 uv = make_float4(c_gu[base_u + lane], c_gu[base_u + lane + 32u], c_gu[base_u + lane + 64u], c_gu[base_u + lane + 96u]);
    tfq3_fwht128_simd4(gv, lane);
    tfq3_fwht128_simd4(uv, lane);
    float4 z;
    z.x = tfq3_glu(gv.x * tfq3_sgn(0x9E3779B9u, r0 + lane + 0u),  uv.x * tfq3_sgn(0x9E3779B9u, r0 + lane + 0u),  lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 0u);
    z.y = tfq3_glu(gv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), uv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 32u);
    z.z = tfq3_glu(gv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), uv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 64u);
    z.w = tfq3_glu(gv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), uv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 96u);
    tfq3_fwht128_simd4(z, lane);
    __half* dst = act_rot + static_cast<uint64_t>(row) * inter + r0;
    dst[lane + 0u] = __float2half(z.x);  dst[lane + 32u] = __float2half(z.y);
    dst[lane + 64u] = __float2half(z.z); dst[lane + 96u] = __float2half(z.w);
}

// Opt 2c: Shared down inv-FWHT + row sign: C_dn fp32 [rows, dims] -> shared fp32 [rows, dims].
__global__ void __launch_bounds__(256) tf_tfq3_shared_down_fwht(
    const float* __restrict__ c_dn, float* __restrict__ shared_out, uint32_t rows, uint32_t dims
) {
    const uint32_t rb = blockIdx.x, r0 = rb * 128u;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.y * 8u + warp;
    if (row >= rows) return;
    const uint64_t off = static_cast<uint64_t>(row) * dims + r0;
    float4 v = make_float4(c_dn[off + lane], c_dn[off + lane + 32u], c_dn[off + lane + 64u], c_dn[off + lane + 96u]);
    tfq3_fwht128_simd4(v, lane);
    shared_out[off + lane + 0u]  = v.x * tfq3_sgn(0x9E3779B9u, r0 + lane + 0u);
    shared_out[off + lane + 32u] = v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u);
    shared_out[off + lane + 64u] = v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u);
    shared_out[off + lane + 96u] = v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u);
}

}  // extern "C"

#include "tfq3_input_reuse.cuh"
