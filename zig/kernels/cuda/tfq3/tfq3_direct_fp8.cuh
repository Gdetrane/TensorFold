#pragma once
// r33 Direct-E4M3-LUT TFQ3-FP8 (8 KiB SMEM LUT, ZERO c64 at runtime, native Blackwell QMMA.16832).
// Loaded strictly opt-in when TF_DS_TFQ3_FP8_DIR is set; stock PWV3 layers remain bit-identical.
// Exports:
//   - tf_tfq3_fwht_x_fp8          (fused BF16 -> FWHT-128 -> FP16 x_rot + E4M3FN x_fp8 + float x_scales)
//   - tf_dsv41_direct_fp8_gp_gu_8k   (grouped prefill Gate+Up + fused SwiGLU + FWHT + E4M3FN pack, 25,088 B SMEM)
//   - tf_dsv41_direct_fp8_gp_down_8k (grouped prefill Down + fused FWHT + sign -> FP32 ey, 25,088 B SMEM)
//   - tf_dsv41_direct_fp8_slot_gu    (per-slot/decode Gate+Up + SwiGLU + FWHT + E4M3FN pack, 8,192 B SMEM)
//   - tf_dsv41_direct_fp8_slot_down  (per-slot/decode Down + FWHT + sign -> FP32 ey, 8,192 B SMEM)

#include "tfq3_common.cuh"

// Exact binary layout of pw_fp8_tables.bin (13,328 bytes)
struct DirectFp8Tables {
    uint32_t magic;       // 0x54385046 ("FP8T")
    uint32_t version;     // 1
    float    alpha;       // 96.0f
    float    inv_alpha;   // 1.0f / 96.0f
    uint16_t lut2[512];   // 2b: 16 syms x 32 sub-cbs
    uint16_t lut3[2048];  // 3b: 64 syms x 32 sub-cbs
    uint16_t lut4[4096];  // 4b: 256 syms x 16 sub-cbs
};

namespace tfq3_direct_fp8 {

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ __half2 u2h2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }

__device__ __forceinline__ void cp4(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(src));
#else
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src);
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

template <uint32_t Bits>
__device__ __forceinline__ void load_packed_k128(const uint32_t* p, uint32_t lane, uint32_t (&w)[2 * Bits]) {
    if constexpr (Bits == 2u || Bits == 4u) {
#pragma unroll
        for (int i = 0; i < static_cast<int>(Bits / 2u); ++i) {
            const uint4* src = reinterpret_cast<const uint4*>(p) + i * 32 + lane;
            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(w[4 * i]), "=r"(w[4 * i + 1]), "=r"(w[4 * i + 2]), "=r"(w[4 * i + 3]) : "l"(src));
        }
    } else {
#pragma unroll
        for (int i = 0; i < static_cast<int>(2u * Bits); ++i) {
            asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(w[i]) : "l"(p + i * 32 + lane));
        }
    }
}

// 8 KiB SMEM LUT geometry (proven live on GB10 to beat 64 KiB LUT by 0.45-0.59 ms/v):
//   2b:  512 pairs x 8 copies x 2B = 8,192 B
//   3b: 2048 pairs x 2 copies x 2B = 8,192 B
//   4b: 4096 pairs x 1 copy   x 2B = 8,192 B
template <uint32_t Bits> constexpr uint32_t kLogLut      = (Bits == 2u) ? 9u : (Bits == 3u) ? 11u : 12u;
template <uint32_t Bits> constexpr uint32_t kLutSize     = 1u << kLogLut<Bits>;
template <uint32_t Bits> constexpr uint32_t kCopiesShift = (Bits == 2u) ? 3u : (Bits == 3u) ? 1u : 0u;
template <uint32_t Bits> constexpr uint32_t kCopies      = 1u << kCopiesShift<Bits>;

template <uint32_t Bits>
__device__ __forceinline__ const uint16_t* lut_src_ptr(const DirectFp8Tables* T) {
    if constexpr (Bits == 2u) return T->lut2;
    else if constexpr (Bits == 3u) return T->lut3;
    else return T->lut4;
}

template <uint32_t Bits>
__device__ __forceinline__ void decode16_k32_8k(
    const uint16_t* __restrict__ lut_lane_ptr,
    const uint32_t (&w)[2 * Bits],
    uint32_t seed,
    uint32_t j,
    uint32_t& lo0, uint32_t& hi0, uint32_t& lo1, uint32_t& hi1
) {
    constexpr uint32_t width = 2u * Bits;
    constexpr uint32_t log_n = kLogLut<Bits>;
    constexpr uint32_t mask  = (1u << log_n) - 1u;
    constexpr uint32_t csh   = kCopiesShift<Bits>;

    uint32_t st[9];
#pragma unroll
    for (uint32_t t = 0u; t < 9u; ++t) {
        st[t] = tfq3_history(w, seed, (8u * j + t) * width);
    }

    uint32_t p[8];
#pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) {
        const uint32_t h   = st[t] * 0x9E3779B1u;
        const uint32_t idx = ((st[t + 1u] << (log_n - width)) ^ (h >> (32u - log_n))) & mask;
        p[t] = static_cast<uint32_t>(lut_lane_ptr[idx << csh]);
    }
    lo0 = p[0] | (p[1] << 16);
    hi0 = p[2] | (p[3] << 16);
    lo1 = p[4] | (p[5] << 16);
    hi1 = p[6] | (p[7] << 16);
}

// Two LUT pairs form one register of the A fragment. Keep a single
// trellis window live per pair while retaining compile-time funnel shifts.
template <uint32_t Bits>
__device__ __forceinline__ uint32_t decode_pair(const uint16_t* lut, const uint32_t (&w)[2 * Bits],
                                                 uint32_t seed, uint32_t pair) {
    constexpr uint32_t width = 2 * Bits, log = kLogLut<Bits>, mask = (1u << log) - 1u;
    const uint32_t pos = 2u * pair * width;
    const uint32_t a = tfq3_history(w, seed, pos);
    const uint32_t b = tfq3_history(w, seed, pos + width);
    const uint32_t c = tfq3_history(w, seed, pos + 2 * width);
    const uint32_t lo = ((b << (log - width)) ^ ((a * 0x9E3779B1u) >> (32 - log))) & mask;
    const uint32_t hi = ((c << (log - width)) ^ ((b * 0x9E3779B1u) >> (32 - log))) & mask;
    return uint32_t(lut[lo << kCopiesShift<Bits>]) | (uint32_t(lut[hi << kCopiesShift<Bits>]) << 16);
}

// Exact OCP E4M3FN pair widening to FP16x2 (bit-exact for all 254 finite E4M3FN normal & subnormal codes).
__device__ __forceinline__ uint32_t widen_pair(uint32_t p) {
    const uint32_t low  = ((p & 0x7fu) << 7) | ((p & 0x80u) << 8);
    const uint32_t high = ((p & 0x7f00u) << 15) | ((p & 0x8000u) << 16);
    const uint32_t bits = h2u(__hmul2(u2h2(low | high), __float2half2_rn(256.f)));
    const uint32_t x = (p & 0x7fu) == 0x7fu ? 0x7fffu : (bits & 0xffffu);
    const uint32_t y = (p & 0x7f00u) == 0x7f00u ? 0x7fff0000u : (bits & 0xffff0000u);
    return x | y;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
__device__ __forceinline__ void mma_f16_k8(float* d, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ uint8_t float_to_e4m3fn_sw(float v) {
    uint32_t bits = __float_as_uint(v);
    uint8_t sign = (bits >> 24) & 0x80u;
    float av = fabsf(v);
    if (isnan(av)) return sign | 0x7fu;
    if (av >= 448.0f) return sign | 0x7eu;
    if (av < 0.015625f) {
        int m = __float2int_rn(av * 512.0f);
        return sign | static_cast<uint8_t>(min(m, 7));
    }
    uint32_t abits = __float_as_uint(av);
    int exp = static_cast<int>((abits >> 23) & 0xffu) - 127 + 7;
    uint32_t frac = abits & 0x7fffffu;
    uint32_t round_bit = (frac >> 19) & 1u;
    uint32_t sticky = (frac & 0x7ffffu) != 0u;
    uint32_t mant = frac >> 20;
    if (round_bit && (sticky || (mant & 1u))) {
        mant += 1u;
        if (mant == 8u) { mant = 0u; exp += 1; }
    }
    if (exp >= 15 && mant >= 7u) return sign | 0x7eu;
    return sign | static_cast<uint8_t>((exp << 3) | (mant & 7u));
}
#endif

__device__ __forceinline__ void qmma_e4m3(float* d, uint4 a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#else
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t x = k ? a.z : a.x, y = k ? a.w : a.y, z = k ? b1 : b0;
        const uint32_t a0 = widen_pair(x),       a1 = widen_pair(y);
        const uint32_t a2 = widen_pair(x >> 16), a3 = widen_pair(y >> 16);
        const uint32_t bv0 = widen_pair(z),      bv1 = widen_pair(z >> 16);
        mma_f16_k8(d, a0, a1, bv0);
        mma_f16_k8(d, a2, a3, bv1);
    }
#endif
}

__device__ __forceinline__ uint16_t pack2_e4m3(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    return static_cast<uint16_t>(float_to_e4m3fn_sw(a)) |
           (static_cast<uint16_t>(float_to_e4m3fn_sw(b)) << 8);
#endif
}

__device__ __forceinline__ float dot4_e4m3(uint32_t w4, uint32_t x4) {
    float2 w0 = __half22float2(u2h2(widen_pair(w4)));
    float2 w1 = __half22float2(u2h2(widen_pair(w4 >> 16)));
    float2 x0 = __half22float2(u2h2(widen_pair(x4)));
    float2 x1 = __half22float2(u2h2(widen_pair(x4 >> 16)));
    return fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, w1.y * x1.y)));
}

__device__ __forceinline__ float4 paired_fwht(const float* row, uint32_t lane) {
    float4 v = make_float4(row[lane], row[lane + 32u], row[lane + 64u], row[lane + 96u]);
    tfq3_fwht128_simd4(v, lane);
    return v;
}

__device__ __forceinline__ float paired_glu(float gate, float up, uint32_t col, float limit, uint32_t mode) {
    const float sign = tfq3_sgn(0x9E3779B9u, col);
    return tfq3_glu(gate * sign, up * sign, limit, mode) * tfq3_sgn(0x12345678u, col);
}

template <int MS>
__device__ __forceinline__ void park_ms(const float (&acc)[MS][8], int ms, uint32_t sg, uint32_t lane, float* slab) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t r0 = g, r1 = g + 8u;
    const uint32_t c0 = sg * 16u + t * 2u;
    const uint32_t c1 = c0 + 8u;
    auto store = [&](const float (&a)[8]) {
        slab[r0 * 128u + c0]      = a[0];
        slab[r0 * 128u + c0 + 1u] = a[1];
        slab[r1 * 128u + c0]      = a[2];
        slab[r1 * 128u + c0 + 1u] = a[3];
        slab[r0 * 128u + c1]      = a[4];
        slab[r0 * 128u + c1 + 1u] = a[5];
        slab[r1 * 128u + c1]      = a[6];
        slab[r1 * 128u + c1 + 1u] = a[7];
    };
    if (ms == 0) store(acc[0]);
    else if constexpr (MS > 1) {
        if (ms == 1) store(acc[1]);
        else if constexpr (MS > 2) {
            if (ms == 2) store(acc[2]);
            else if constexpr (MS > 3) {
                if (ms == 3) store(acc[3]);
            }
        }
    }
}

__device__ __forceinline__ uint32_t a_src_row(uint32_t tid) { return (tid >> 5) & 15u; }
__device__ __forceinline__ uint32_t a_src_w32(uint32_t tid) { return tid & 31u; }

__device__ __forceinline__ uint32_t a_dst_w32(uint32_t tid) {
    const uint32_t row = a_src_row(tid);
    const uint32_t w32 = a_src_w32(tid);
    const uint32_t j   = w32 >> 3;
    const uint32_t ln  = (row & 7u) * 4u + (w32 & 3u);
    const uint32_t rg  = ((w32 >> 2) & 1u) * 2u + (row >> 3);
    return (j * 32u + ln) * 4u + rg;
}

template <int MS>
__device__ __forceinline__ void stage_a_k128(
    const uint64_t (&row_base)[MS],
    const uint8_t* __restrict__ x_fp8,
    uint32_t bc,
    uint32_t dst_off,
    uint32_t* sm_a_stage
) {
#pragma unroll
    for (int ms = 0; ms < MS; ++ms) {
        cp4(sm_a_stage + ms * 512u + dst_off, x_fp8 + row_base[ms] + static_cast<uint64_t>(bc) * 128ull);
    }
}

struct GroupedArgs {
    const uint32_t*        words;
    const __half*          scales;
    const DirectFp8Tables* tables;
    const uint8_t*         x_fp8;
    const float*           x_scales;
    const uint32_t*        pairs;
    void*                  out;
    float*                 out_scales;
    uint32_t               k, n, slots;
    float                  limit;
    uint32_t               act_mode;
    const float*           wts;
};

// One warp owns the 128 signed down outputs of one (row, slot, band).
// Quantize the same BF16 values as the ordered r33b path. A separate FP32
// scale per band bounds each extra rounding error by half a quantization step.
__device__ __forceinline__ void store_ey_i8(const GroupedArgs& a, uint32_t pair, uint32_t col,
                                            uint32_t lane, float4 v) {
    float y[4] = {v.x, v.y, v.z, v.w};
    float peak = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j] = __bfloat162float(__float2bfloat16_rn(y[j] * tfq3_sgn(0x9E3779B9u, col + j * 32)));
        peak = fmaxf(peak, fabsf(y[j]));
    }
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
    // Keep the reciprocal finite even on an all-zero band with FTZ enabled.
    const float scale = fmaxf(peak * (1.f / 127.f), 0x1p-120f);
    const float inv = __frcp_rn(scale);
    const size_t at = size_t(pair) * a.n + col;
    if (lane == 0) a.out_scales[at / 128] = scale;
    auto* dst = static_cast<int8_t*>(a.out) + at;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        dst[j * 32] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(y[j] * inv))));
}

template <uint32_t Bits, int MS, bool Down, bool Lookahead, bool Acc = false, bool EyBf16 = false, bool EyInt8 = false>
__device__ __forceinline__ void project_pair_8k(const GroupedArgs& a, const Tfq3ExpertMeta& em, Tfq3Tile tl, unsigned char* smem) {
    constexpr uint32_t stage_u32     = MS * 512u;
    constexpr uint32_t lut_off_bytes = ((2u * stage_u32 * 4u + 2u * MS * 16u * 4u) + 15u) & ~15u;
    auto* a_ring  = reinterpret_cast<uint32_t*>(smem);
    auto* sc_ring = reinterpret_cast<float*>(smem + 2u * stage_u32 * 4u);
    auto* lut16   = reinterpret_cast<uint16_t*>(smem + lut_off_bytes);

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t packed = tfq3_packed_lane(lane);
    const uint32_t n_bc   = a.k >> 7;
    const uint32_t matrix = warp >> 3;
    const uint32_t band   = Down ? (2u * blockIdx.x + matrix) : blockIdx.x;
    const uint32_t strip  = 8u * band + (warp & 7u);

    constexpr uint32_t lut_total = kLutSize<Bits> * kCopies<Bits>;
    const uint16_t* lut_src = lut_src_ptr<Bits>(a.tables);
    for (uint32_t i = tid; i < lut_total; i += 512u) {
        lut16[i] = lut_src[i >> kCopiesShift<Bits>];
    }
    const uint16_t* lut_lane_ptr = lut16 + (lane & (kCopies<Bits> - 1u));

    uint64_t row_base[MS];
    uint64_t sc_row[MS];
    const uint32_t dst_off = a_dst_w32(tid);
    const uint32_t my_w32  = a_src_w32(tid);
    const uint32_t my_r16  = a_src_row(tid);
#pragma unroll
    for (int ms = 0; ms < MS; ++ms) {
        const uint32_t row       = min(my_r16 + static_cast<uint32_t>(ms) * 16u, tl.nb - 1u);
        const uint32_t member    = tl.p0 + row;
        const uint32_t input_row = Down ? member : (a.pairs[member] / a.slots);
        row_base[ms] = static_cast<uint64_t>(input_row) * a.k + my_w32 * 4u;
        sc_row[ms]   = static_cast<uint64_t>(input_row) * n_bc;
    }

    const uint64_t word_off = Down ? em.down_word_off : (matrix ? em.up_word_off : em.gate_word_off);
    const uint32_t sc_off   = Down ? em.down_sc_off   : (matrix ? em.up_sc_off   : em.gate_sc_off);
    const uint32_t* w_base    = a.words + word_off + static_cast<uint64_t>(strip) * n_bc * (2u * Bits * 32u);
    const __half*   w_sc_base = a.scales + sc_off + static_cast<uint64_t>(band) * n_bc;
    const float inv_alpha = a.tables->inv_alpha;

    float acc[MS][8];
#pragma unroll
    for (int ms = 0; ms < MS; ++ms) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }

    stage_a_k128<MS>(row_base, a.x_fp8, 0u, dst_off, a_ring);
    if (my_w32 == 0u) {
#pragma unroll
        for (int ms = 0; ms < MS; ++ms) {
            sc_ring[ms * 16u + my_r16] = a.x_scales[sc_row[ms]];
        }
    }
    cp_commit();

    uint32_t ahead[Lookahead ? (2 * Bits) : 1];
    if constexpr (Lookahead) {
        load_packed_k128<Bits>(w_base, packed, ahead);
    }

    uint32_t seed = 0x13579BDFu ^ (packed * 0x9E3779B1u);
    const uint32_t sc_lane_lo = lane >> 2;
    const uint32_t sc_lane_hi = (lane >> 2) + 8u;

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        uint32_t cur_w[2 * Bits];
        if constexpr (Lookahead) {
#pragma unroll
            for (int i = 0; i < static_cast<int>(2u * Bits); ++i) cur_w[i] = ahead[i];
            if (bc + 1u < n_bc) {
                load_packed_k128<Bits>(w_base + static_cast<uint64_t>(bc + 1u) * (2u * Bits * 32u), packed, ahead);
            }
        } else {
            load_packed_k128<Bits>(w_base + static_cast<uint64_t>(bc) * (2u * Bits * 32u), packed, cur_w);
        }

        const uint32_t cur_buf = bc & 1u;
        const uint32_t nxt_buf = cur_buf ^ 1u;
        cp_wait<0>();
        __syncthreads();

        if (bc + 1u < n_bc) {
            stage_a_k128<MS>(row_base, a.x_fp8, bc + 1u, dst_off, a_ring + nxt_buf * stage_u32);
            if (my_w32 == 0u) {
#pragma unroll
                for (int ms = 0; ms < MS; ++ms) {
                    sc_ring[nxt_buf * (MS * 16u) + ms * 16u + my_r16] = a.x_scales[sc_row[ms] + bc + 1u];
                }
            }
            cp_commit();
        }

        const uint32_t* sm_a = a_ring + cur_buf * stage_u32;
        float tile_sum[MS][8];
#pragma unroll
        for (int ms = 0; ms < MS; ++ms) {
#pragma unroll
            for (int i = 0; i < 8; ++i) tile_sum[ms][i] = 0.0f;
        }

#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t lo0, hi0, lo1, hi1;
            decode16_k32_8k<Bits>(lut_lane_ptr, cur_w, seed, j, lo0, hi0, lo1, hi1);
#pragma unroll
            for (int ms = 0; ms < MS; ++ms) {
                const uint4 av = *reinterpret_cast<const uint4*>(sm_a + ms * 512u + (j * 32u + lane) * 4u);
                qmma_e4m3(tile_sum[ms],     av, lo0, lo1);
                qmma_e4m3(tile_sum[ms] + 4, av, hi0, hi1);
            }
        }
        seed = cur_w[2u * Bits - 1u];

        const float wscale = __half2float(__ldg(&w_sc_base[bc])) * inv_alpha;
        const float* cur_sc = sc_ring + cur_buf * (MS * 16u);
#pragma unroll
        for (int ms = 0; ms < MS; ++ms) {
            const float s_lo = cur_sc[ms * 16u + sc_lane_lo] * wscale;
            const float s_hi = cur_sc[ms * 16u + sc_lane_hi] * wscale;
            acc[ms][0] = fmaf(tile_sum[ms][0], s_lo, acc[ms][0]);
            acc[ms][1] = fmaf(tile_sum[ms][1], s_lo, acc[ms][1]);
            acc[ms][2] = fmaf(tile_sum[ms][2], s_hi, acc[ms][2]);
            acc[ms][3] = fmaf(tile_sum[ms][3], s_hi, acc[ms][3]);
            acc[ms][4] = fmaf(tile_sum[ms][4], s_lo, acc[ms][4]);
            acc[ms][5] = fmaf(tile_sum[ms][5], s_lo, acc[ms][5]);
            acc[ms][6] = fmaf(tile_sum[ms][6], s_hi, acc[ms][6]);
            acc[ms][7] = fmaf(tile_sum[ms][7], s_hi, acc[ms][7]);
        }
    }
    cp_wait<0>();
    __syncthreads();

    constexpr uint32_t slab_elems = 16u * 128u;
    auto* folded = reinterpret_cast<float*>(smem);

#pragma unroll 1
    for (int ms = 0; ms < MS; ++ms) {
        park_ms<MS>(acc, ms, warp & 7u, lane, folded + matrix * slab_elems);
        __syncthreads();
        if constexpr (Down) {
            for (uint32_t m = warp & 7u; m < 16u; m += 8u) {
                const uint32_t member = static_cast<uint32_t>(ms) * 16u + m;
                if (member >= tl.nb) break;
                const float4 v = paired_fwht(folded + matrix * slab_elems + m * 128u, lane);
                const uint32_t pair = a.pairs[tl.p0 + member];
                const uint32_t col  = band * 128u + lane;
                if constexpr (Acc) {
                    const uint32_t row = pair / a.slots;
                    const uint32_t s   = pair - row * a.slots;
                    const float weight = a.wts[static_cast<uint64_t>(row) * (a.slots + 1u) + s];
                    float* dst = static_cast<float*>(a.out) + static_cast<uint64_t>(row) * a.n + col;
                    atomicAdd(dst +  0, v.x * tfq3_sgn(0x9E3779B9u, col)       * weight);
                    atomicAdd(dst + 32, v.y * tfq3_sgn(0x9E3779B9u, col + 32u) * weight);
                    atomicAdd(dst + 64, v.z * tfq3_sgn(0x9E3779B9u, col + 64u) * weight);
                    atomicAdd(dst + 96, v.w * tfq3_sgn(0x9E3779B9u, col + 96u) * weight);
                } else if constexpr (EyInt8) {
                    store_ey_i8(a, pair, col, lane, v);
                } else if constexpr (EyBf16) {
                    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(a.out) + static_cast<uint64_t>(pair) * a.n + col;
                    dst[0]  = __float2bfloat16_rn(v.x * tfq3_sgn(0x9E3779B9u, col));
                    dst[32] = __float2bfloat16_rn(v.y * tfq3_sgn(0x9E3779B9u, col + 32u));
                    dst[64] = __float2bfloat16_rn(v.z * tfq3_sgn(0x9E3779B9u, col + 64u));
                    dst[96] = __float2bfloat16_rn(v.w * tfq3_sgn(0x9E3779B9u, col + 96u));
                } else {
                    float* dst = static_cast<float*>(a.out) + static_cast<uint64_t>(pair) * a.n + col;
                    dst[0]  = v.x * tfq3_sgn(0x9E3779B9u, col);
                    dst[32] = v.y * tfq3_sgn(0x9E3779B9u, col + 32u);
                    dst[64] = v.z * tfq3_sgn(0x9E3779B9u, col + 64u);
                    dst[96] = v.w * tfq3_sgn(0x9E3779B9u, col + 96u);
                }
            }
        } else if (static_cast<uint32_t>(ms) * 16u + warp < tl.nb) {
            const float* row = folded + warp * 128u;
            const float4 g = paired_fwht(row, lane);
            const float4 u = paired_fwht(row + slab_elems, lane);
            const uint32_t col = band * 128u + lane;
            float4 v = make_float4(
                paired_glu(g.x, u.x, col,       a.limit, a.act_mode),
                paired_glu(g.y, u.y, col + 32u, a.limit, a.act_mode),
                paired_glu(g.z, u.z, col + 64u, a.limit, a.act_mode),
                paired_glu(g.w, u.w, col + 96u, a.limit, a.act_mode)
            );
            tfq3_fwht128_simd4(v, lane);
            float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, d));
            const float sc  = peak > 1e-30f ? (peak * (1.0f / 448.0f)) : 1.0f;
            const float inv = __frcp_rn(sc);
            const uint16_t p01 = pack2_e4m3(v.x * inv, v.y * inv);
            const uint16_t p23 = pack2_e4m3(v.z * inv, v.w * inv);
            const uint64_t out_row = static_cast<uint64_t>(tl.p0 + static_cast<uint32_t>(ms) * 16u + warp);
            uint8_t* dst = static_cast<uint8_t*>(a.out) + out_row * a.n + col;
            dst[0]  = static_cast<uint8_t>(p01 & 0xffu);
            dst[32] = static_cast<uint8_t>(p01 >> 8);
            dst[64] = static_cast<uint8_t>(p23 & 0xffu);
            dst[96] = static_cast<uint8_t>(p23 >> 8);
            if (lane == 0u) {
                a.out_scales[out_row * (a.n >> 7) + band] = sc;
            }
        }
        __syncthreads();
    }
}

template <uint32_t Bits, bool Down, bool Acc = false, bool EyBf16 = false, bool EyInt8 = false>
__device__ __forceinline__ void pair_rows_8k(const GroupedArgs& a, const Tfq3ExpertMeta& em, Tfq3Tile tl, unsigned char* smem) {
    if (tl.nb <= 16u)      project_pair_8k<Bits, 1, Down, true, Acc, EyBf16, EyInt8>(a, em, tl, smem);
    else if (tl.nb <= 32u) project_pair_8k<Bits, 2, Down, true, Acc, EyBf16, EyInt8>(a, em, tl, smem);
    else if (tl.nb <= 48u) project_pair_8k<Bits, 3, Down, false, Acc, EyBf16, EyInt8>(a, em, tl, smem);
    else                   project_pair_8k<Bits, 4, Down, false, Acc, EyBf16, EyInt8>(a, em, tl, smem);
}

template <uint32_t Bits, int Projs>
__device__ __forceinline__ void slot_mv_direct_fp8(
    const uint32_t* const (&w_bases)[Projs],
    const __half* const (&sc_bases)[Projs],
    uint32_t n_bc,
    const DirectFp8Tables* T,
    const uint8_t* x_fp8,
    const float* x_scales,
    uint32_t lane,
    uint16_t* lut16,
    float (&acc)[Projs][2]
) {
    constexpr uint32_t lut_total = kLutSize<Bits> * kCopies<Bits>;
    const uint16_t* lut_src = lut_src_ptr<Bits>(T);
    for (uint32_t i = threadIdx.x; i < lut_total; i += 256u) {
        lut16[i] = lut_src[i >> kCopiesShift<Bits>];
    }
    __syncthreads();
    const uint16_t* lut_lane_ptr = lut16 + (lane & (kCopies<Bits> - 1u));
    const uint32_t packed = tfq3_packed_lane(lane);
    const uint32_t t = lane & 3u;
    const float inv_alpha = T->inv_alpha;

    uint32_t seed[Projs];
#pragma unroll
    for (int p = 0; p < Projs; ++p) {
        seed[p] = 0x13579BDFu ^ (packed * 0x9E3779B1u);
        acc[p][0] = 0.0f;
        acc[p][1] = 0.0f;
    }

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        uint32_t w[Projs][2 * Bits];
        float sum[Projs][2];
#pragma unroll
        for (int p = 0; p < Projs; ++p) {
            load_packed_k128<Bits>(w_bases[p] + static_cast<uint64_t>(bc) * (2u * Bits * 32u), packed, w[p]);
            sum[p][0] = 0.0f;
            sum[p][1] = 0.0f;
        }
        const uint8_t* x_bc = x_fp8 + static_cast<uint64_t>(bc) * 128ull;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t k0 = j * 32u + t * 4u;
            const uint32_t x0 = *reinterpret_cast<const uint32_t*>(x_bc + k0);
            const uint32_t x1 = *reinterpret_cast<const uint32_t*>(x_bc + k0 + 16u);
#pragma unroll
            for (int p = 0; p < Projs; ++p) {
                uint32_t lo0, hi0, lo1, hi1;
                decode16_k32_8k<Bits>(lut_lane_ptr, w[p], seed[p], j, lo0, hi0, lo1, hi1);
                sum[p][0] += dot4_e4m3(lo0, x0) + dot4_e4m3(lo1, x1);
                sum[p][1] += dot4_e4m3(hi0, x0) + dot4_e4m3(hi1, x1);
            }
        }
        const float xs = x_scales[bc] * inv_alpha;
#pragma unroll
        for (int p = 0; p < Projs; ++p) {
            seed[p] = w[p][2u * Bits - 1u];
            const float sc = __half2float(__ldg(&sc_bases[p][bc])) * xs;
            acc[p][0] = fmaf(sum[p][0], sc, acc[p][0]);
            acc[p][1] = fmaf(sum[p][1], sc, acc[p][1]);
        }
    }
#pragma unroll
    for (int p = 0; p < Projs; ++p) {
#pragma unroll
        for (int y = 0; y < 2; ++y) {
            acc[p][y] += __shfl_xor_sync(0xFFFFFFFFu, acc[p][y], 1);
            acc[p][y] += __shfl_xor_sync(0xFFFFFFFFu, acc[p][y], 2);
        }
    }
}

__device__ __forceinline__ void shared_fwht_4(float (&v)[4], uint32_t lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (uint32_t m = 1u; m < 32u; m *= 2u) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? (other - v[j]) : (v[j] + other);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= 0.08838834764831845f;
}

}  // namespace tfq3_direct_fp8

extern "C" {

// Fused BF16 -> FWHT-128 -> both FP16 x_rot (for untouched shared expert) AND E4M3FN x_fp8 + float x_scales.
__global__ void tf_tfq3_fwht_x_fp8(
    const __nv_bfloat16* __restrict__ x,
    __half* __restrict__ x_rot,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    uint32_t k,
    uint32_t ldx
) {
    uint32_t bc = blockIdx.x, r = blockIdx.y, c0 = bc * 128u, lane = threadIdx.x;
    const __nv_bfloat16* src = x + static_cast<uint64_t>(r) * ldx + c0;
    float4 v = make_float4(
        __bfloat162float(src[lane +  0u]) * tfq3_sgn(0x12345678u, c0 + lane +  0u),
        __bfloat162float(src[lane + 32u]) * tfq3_sgn(0x12345678u, c0 + lane + 32u),
        __bfloat162float(src[lane + 64u]) * tfq3_sgn(0x12345678u, c0 + lane + 64u),
        __bfloat162float(src[lane + 96u]) * tfq3_sgn(0x12345678u, c0 + lane + 96u));
    tfq3_fwht128_simd4(v, lane);
    __half* dst_h = x_rot + static_cast<uint64_t>(r) * k + c0;
    dst_h[lane +  0u] = __float2half(v.x);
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
    uint8_t* dst_8 = x_fp8 + static_cast<uint64_t>(r) * k + c0;
    dst_8[lane +  0u] = static_cast<uint8_t>(p01 & 0xffu);
    dst_8[lane + 32u] = static_cast<uint8_t>(p01 >> 8);
    dst_8[lane + 64u] = static_cast<uint8_t>(p23 & 0xffu);
    dst_8[lane + 96u] = static_cast<uint8_t>(p23 >> 8);
    if (lane == 0u) {
        x_scales[static_cast<uint64_t>(r) * (k >> 7) + bc] = sc;
    }
}

__global__ __launch_bounds__(512, 1) void tf_dsv41_direct_fp8_gp_gu_8k(
    const uint32_t* __restrict__ words,
    const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas,
    const DirectFp8Tables* __restrict__ tables,
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ pairs,
    const Tfq3Tile* __restrict__ tiles,
    const uint32_t* __restrict__ n_tiles,
    uint8_t* __restrict__ act_fp8,
    float* __restrict__ act_scales,
    uint32_t dims,
    uint32_t inter,
    uint32_t slots,
    float limit,
    uint32_t act_mode
) {
    if (blockIdx.y >= *n_tiles) return;
    extern __shared__ __align__(16) unsigned char smem[];
    const Tfq3Tile tl = tiles[blockIdx.y];
    const Tfq3ExpertMeta em = metas[tl.expert];
    const tfq3_direct_fp8::GroupedArgs a{words, scales, tables, x_fp8, x_scales, pairs, act_fp8, act_scales, dims, inter, slots, limit, act_mode, nullptr};
    if (em.b_bits == 2u)      tfq3_direct_fp8::pair_rows_8k<2u, false>(a, em, tl, smem);
    else if (em.b_bits == 3u) tfq3_direct_fp8::pair_rows_8k<3u, false>(a, em, tl, smem);
    else if (em.b_bits == 4u) tfq3_direct_fp8::pair_rows_8k<4u, false>(a, em, tl, smem);
}

__global__ __launch_bounds__(512, 1) void tf_dsv41_direct_fp8_gp_down_8k(
    const uint32_t* __restrict__ words,
    const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas,
    const DirectFp8Tables* __restrict__ tables,
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ act_scales,
    const uint32_t* __restrict__ pairs,
    const Tfq3Tile* __restrict__ tiles,
    const uint32_t* __restrict__ n_tiles,
    float* __restrict__ ey,
    uint32_t dims,
    uint32_t inter,
    uint32_t slots
) {
    if (blockIdx.y >= *n_tiles) return;
    extern __shared__ __align__(16) unsigned char smem[];
    const Tfq3Tile tl = tiles[blockIdx.y];
    const Tfq3ExpertMeta em = metas[tl.expert];
    const uint32_t db = tfq3_down_bits(em);
    const tfq3_direct_fp8::GroupedArgs a{words, scales, tables, act_fp8, act_scales, pairs, ey, nullptr, inter, dims, slots, 0.0f, 0u, nullptr};
    if (db == 2u)      tfq3_direct_fp8::pair_rows_8k<2u, true, false>(a, em, tl, smem);
    else if (db == 3u) tfq3_direct_fp8::pair_rows_8k<3u, true, false>(a, em, tl, smem);
    else if (db == 4u) tfq3_direct_fp8::pair_rows_8k<4u, true, false>(a, em, tl, smem);
}

// r33b Hit #1: Direct-FP8 grouped down with weighted FP32 atomicAdd directly into out[row, dims],
// eliminating the 251.7 MB/visit ey[2048, 6, 5120] DRAM write+read roundtrip (~503 MB/visit saved).
__global__ __launch_bounds__(512, 1) void tf_dsv41_direct_fp8_gp_down_8k_acc(
    const uint32_t* __restrict__ words,
    const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas,
    const DirectFp8Tables* __restrict__ tables,
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ act_scales,
    const uint32_t* __restrict__ pairs,
    const Tfq3Tile* __restrict__ tiles,
    const uint32_t* __restrict__ n_tiles,
    float* __restrict__ out,
    uint32_t dims,
    uint32_t inter,
    uint32_t slots,
    const float* __restrict__ wts
) {
    if (blockIdx.y >= *n_tiles) return;
    extern __shared__ __align__(16) unsigned char smem[];
    const Tfq3Tile tl = tiles[blockIdx.y];
    const Tfq3ExpertMeta em = metas[tl.expert];
    const uint32_t db = tfq3_down_bits(em);
    const tfq3_direct_fp8::GroupedArgs a{words, scales, tables, act_fp8, act_scales, pairs, out, nullptr, inter, dims, slots, 0.0f, 0u, wts};
    if (db == 2u)      tfq3_direct_fp8::pair_rows_8k<2u, true, true>(a, em, tl, smem);
    else if (db == 3u) tfq3_direct_fp8::pair_rows_8k<3u, true, true>(a, em, tl, smem);
    else if (db == 4u) tfq3_direct_fp8::pair_rows_8k<4u, true, true>(a, em, tl, smem);
}

// r33b zero-contention Hit #1: Direct-FP8 grouped down writing BF16 ey (halves ey DRAM traffic
// from 503.3 MB/visit to 251.7 MB/visit with zero L2 atomics), paired with dsv41_tf_shared_combine_bf16.
__global__ __launch_bounds__(512, 1) void tf_dsv41_direct_fp8_gp_down_8k_bf16(
    const uint32_t* __restrict__ words,
    const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas,
    const DirectFp8Tables* __restrict__ tables,
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ act_scales,
    const uint32_t* __restrict__ pairs,
    const Tfq3Tile* __restrict__ tiles,
    const uint32_t* __restrict__ n_tiles,
    __nv_bfloat16* __restrict__ ey,
    uint32_t dims,
    uint32_t inter,
    uint32_t slots
) {
    if (blockIdx.y >= *n_tiles) return;
    extern __shared__ __align__(16) unsigned char smem[];
    const Tfq3Tile tl = tiles[blockIdx.y];
    const Tfq3ExpertMeta em = metas[tl.expert];
    const uint32_t db = tfq3_down_bits(em);
    const tfq3_direct_fp8::GroupedArgs a{words, scales, tables, act_fp8, act_scales, pairs, ey, nullptr, inter, dims, slots, 0.0f, 0u, nullptr};
    if (db == 2u)      tfq3_direct_fp8::pair_rows_8k<2u, true, false, true>(a, em, tl, smem);
    else if (db == 3u) tfq3_direct_fp8::pair_rows_8k<3u, true, false, true>(a, em, tl, smem);
    else if (db == 4u) tfq3_direct_fp8::pair_rows_8k<4u, true, false, true>(a, em, tl, smem);
}

__global__ __launch_bounds__(512, 1) void tf_dsv41_direct_fp8_gp_down_8k_i8(
    const uint32_t* words, const __half* scales, const Tfq3ExpertMeta* metas, const DirectFp8Tables* tables,
    const uint8_t* act_fp8, const float* act_scales, const uint32_t* pairs, const Tfq3Tile* tiles,
    const uint32_t* n_tiles, int8_t* ey, uint32_t dims, uint32_t inter, uint32_t slots, float* ey_scales
) {
    if (blockIdx.y >= *n_tiles) return;
    extern __shared__ __align__(16) unsigned char smem[];
    const Tfq3Tile tl = tiles[blockIdx.y];
    const Tfq3ExpertMeta em = metas[tl.expert];
    const tfq3_direct_fp8::GroupedArgs a{words, scales, tables, act_fp8, act_scales, pairs, ey, ey_scales,
                                         inter, dims, slots, 0.f, 0u, nullptr};
    switch (tfq3_down_bits(em)) {
        case 2: return tfq3_direct_fp8::pair_rows_8k<2, true, false, false, true>(a, em, tl, smem);
        case 3: return tfq3_direct_fp8::pair_rows_8k<3, true, false, false, true>(a, em, tl, smem);
        case 4: return tfq3_direct_fp8::pair_rows_8k<4, true, false, false, true>(a, em, tl, smem);
    }
}

// Paired with tf_dsv41_direct_fp8_gp_down_8k_bf16: reads BF16 ey (8B uint2 per 4 elems instead of 16B float4),
// widens to FP32, accumulates routed slots + FWHT'd raw shared down into FP32 out. Grid [D/1024, M].
__global__ __launch_bounds__(256) void dsv41_tf_shared_combine_bf16(
    const __nv_bfloat16* __restrict__ ey,
    const float* __restrict__ raw,
    const float* __restrict__ wts,
    const int* __restrict__ picks,
    float* __restrict__ out,
    unsigned d,
    unsigned routed,
    unsigned stride,
    unsigned experts
) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row = blockIdx.y;
    const unsigned col = blockIdx.x * 1024u + threadIdx.x * 4u;
    const size_t at = static_cast<size_t>(row) * d + col;
    const float4 v = *reinterpret_cast<const float4*>(raw + at);
    float shared[4] = {v.x, v.y, v.z, v.w};
    tfq3_direct_fp8::shared_fwht_4(shared, lane);
    float sum[4] = {};
    for (unsigned q = 0u; q < routed; ++q) {
        if (static_cast<unsigned>(picks[row * stride + q]) >= experts) continue;
        const float wt = wts[row * stride + q];
        const uint2 packed = *reinterpret_cast<const uint2*>(ey + (static_cast<size_t>(row) * routed + q) * d + col);
        const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&packed.x);
        const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&packed.y);
        const float2 y01 = __bfloat1622float2(b01);
        const float2 y23 = __bfloat1622float2(b23);
        sum[0] = __fmaf_rn(wt, y01.x, sum[0]);
        sum[1] = __fmaf_rn(wt, y01.y, sum[1]);
        sum[2] = __fmaf_rn(wt, y23.x, sum[2]);
        sum[3] = __fmaf_rn(wt, y23.y, sum[3]);
    }
    const float wt = wts[row * stride + routed];
#pragma unroll
    for (int j = 0; j < 4; ++j) sum[j] = __fmaf_rn(wt, shared[j] * tfq3_sgn(0x9E3779B9u, col + j), sum[j]);
    *reinterpret_cast<float4*>(out + at) = make_float4(sum[0], sum[1], sum[2], sum[3]);
}

// TF_DS_PF_GATHER_BF16=1: identical FP32 accumulation to dsv41_tf_shared_combine_bf16, storing BF16 partials
// directly into out (halving pm DRAM write and feeding BF16 RoCE AllGather directly). Grid [D/1024, M].
__global__ __launch_bounds__(256) void dsv41_tf_shared_combine_bf16_out_bf16(
    const __nv_bfloat16* __restrict__ ey,
    const float* __restrict__ raw,
    const float* __restrict__ wts,
    const int* __restrict__ picks,
    __nv_bfloat16* __restrict__ out,
    unsigned d,
    unsigned routed,
    unsigned stride,
    unsigned experts
) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row = blockIdx.y;
    const unsigned col = blockIdx.x * 1024u + threadIdx.x * 4u;
    const size_t at = static_cast<size_t>(row) * d + col;
    const float4 v = *reinterpret_cast<const float4*>(raw + at);
    float shared[4] = {v.x, v.y, v.z, v.w};
    tfq3_direct_fp8::shared_fwht_4(shared, lane);
    float sum[4] = {};
    for (unsigned q = 0u; q < routed; ++q) {
        if (static_cast<unsigned>(picks[row * stride + q]) >= experts) continue;
        const float wt = wts[row * stride + q];
        const uint2 packed = *reinterpret_cast<const uint2*>(ey + (static_cast<size_t>(row) * routed + q) * d + col);
        const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&packed.x);
        const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&packed.y);
        const float2 y01 = __bfloat1622float2(b01);
        const float2 y23 = __bfloat1622float2(b23);
        sum[0] = __fmaf_rn(wt, y01.x, sum[0]);
        sum[1] = __fmaf_rn(wt, y01.y, sum[1]);
        sum[2] = __fmaf_rn(wt, y23.x, sum[2]);
        sum[3] = __fmaf_rn(wt, y23.y, sum[3]);
    }
    const float wt = wts[row * stride + routed];
#pragma unroll
    for (int j = 0; j < 4; ++j) sum[j] = __fmaf_rn(wt, shared[j] * tfq3_sgn(0x9E3779B9u, col + j), sum[j]);
    const __nv_bfloat162 o01 = __floats2bfloat162_rn(sum[0], sum[1]);
    const __nv_bfloat162 o23 = __floats2bfloat162_rn(sum[2], sum[3]);
    uint2 out_packed;
    out_packed.x = *reinterpret_cast<const uint32_t*>(&o01);
    out_packed.y = *reinterpret_cast<const uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(out + at) = out_packed;
}

// TF_DS_PF_GATHER_FP16=1: identical FP32 accumulation to dsv41_tf_shared_combine_bf16, storing 1/16-scaled FP16
// partials directly into out (exact power-of-2 exponent shift; extends FP16 range to +-1,048,064 with 10-bit mantissa).
__global__ __launch_bounds__(256) void dsv41_tf_shared_combine_bf16_out_f16_s16(
    const __nv_bfloat16* __restrict__ ey,
    const float* __restrict__ raw,
    const float* __restrict__ wts,
    const int* __restrict__ picks,
    __half* __restrict__ out,
    unsigned d,
    unsigned routed,
    unsigned stride,
    unsigned experts
) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row = blockIdx.y;
    const unsigned col = blockIdx.x * 1024u + threadIdx.x * 4u;
    const size_t at = static_cast<size_t>(row) * d + col;
    const float4 v = *reinterpret_cast<const float4*>(raw + at);
    float shared[4] = {v.x, v.y, v.z, v.w};
    tfq3_direct_fp8::shared_fwht_4(shared, lane);
    float sum[4] = {};
    for (unsigned q = 0u; q < routed; ++q) {
        if (static_cast<unsigned>(picks[row * stride + q]) >= experts) continue;
        const float wt = wts[row * stride + q];
        const uint2 packed = *reinterpret_cast<const uint2*>(ey + (static_cast<size_t>(row) * routed + q) * d + col);
        const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&packed.x);
        const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&packed.y);
        const float2 y01 = __bfloat1622float2(b01);
        const float2 y23 = __bfloat1622float2(b23);
        sum[0] = __fmaf_rn(wt, y01.x, sum[0]);
        sum[1] = __fmaf_rn(wt, y01.y, sum[1]);
        sum[2] = __fmaf_rn(wt, y23.x, sum[2]);
        sum[3] = __fmaf_rn(wt, y23.y, sum[3]);
    }
    const float wt = wts[row * stride + routed];
#pragma unroll
    for (int j = 0; j < 4; ++j) sum[j] = __fmaf_rn(wt, shared[j] * tfq3_sgn(0x9E3779B9u, col + j), sum[j]);
    const __half2 o01 = __floats2half2_rn(__fmul_rn(sum[0], 0.0625f), __fmul_rn(sum[1], 0.0625f));
    const __half2 o23 = __floats2half2_rn(__fmul_rn(sum[2], 0.0625f), __fmul_rn(sum[3], 0.0625f));
    uint2 out_packed;
    out_packed.x = *reinterpret_cast<const uint32_t*>(&o01);
    out_packed.y = *reinterpret_cast<const uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(out + at) = out_packed;
}

__global__ __launch_bounds__(256) void dsv41_tf_shared_combine_i8(
    const int8_t* ey, const float* raw, const float* wts, const int* picks, float* out,
    unsigned d, unsigned routed, unsigned stride, unsigned experts, const float* scales
) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row = blockIdx.y;
    const unsigned col = blockIdx.x * 1024u + threadIdx.x * 4u;
    const size_t at = static_cast<size_t>(row) * d + col;
    const float4 v = *reinterpret_cast<const float4*>(raw + at);
    float shared[4] = {v.x, v.y, v.z, v.w};
    tfq3_direct_fp8::shared_fwht_4(shared, lane);
    float sum[4] = {};
    for (unsigned q = 0u; q < routed; ++q) {
        if (static_cast<unsigned>(picks[row * stride + q]) >= experts) continue;
        const float wt = wts[row * stride + q];
        const size_t at_slot = (size_t(row) * routed + q) * d + col;
        const char4 codes = *reinterpret_cast<const char4*>(ey + at_slot);
        const float scale = scales[at_slot / 128];
        const float4 y = make_float4(codes.x * scale, codes.y * scale, codes.z * scale, codes.w * scale);
        sum[0] = __fmaf_rn(wt, y.x, sum[0]);
        sum[1] = __fmaf_rn(wt, y.y, sum[1]);
        sum[2] = __fmaf_rn(wt, y.z, sum[2]);
        sum[3] = __fmaf_rn(wt, y.w, sum[3]);
    }
    const float wt = wts[row * stride + routed];
#pragma unroll
    for (int j = 0; j < 4; ++j) sum[j] = __fmaf_rn(wt, shared[j] * tfq3_sgn(0x9E3779B9u, col + j), sum[j]);
    *reinterpret_cast<float4*>(out + at) = make_float4(sum[0], sum[1], sum[2], sum[3]);
}

__global__ __launch_bounds__(256) void tf_dsv41_direct_fp8_slot_gu(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas,
    const DirectFp8Tables* __restrict__ T,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ X_scales,
    const int32_t* __restrict__ picks,
    uint8_t* __restrict__ act_fp8,
    float* __restrict__ act_scales,
    uint32_t dims,
    uint32_t inter,
    uint32_t experts,
    uint32_t top_k,
    uint32_t pick_stride,
    float lim,
    uint32_t act_mode
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    Tfq3ExpertMeta em = metas[eid];
    uint32_t bits = em.b_bits, wpb = bits * 2u, n_bc = dims >> 7;
    uint32_t sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t strip = br * 8u + sg, r0 = br * 128u;
    const uint8_t* xr  = X_fp8    + static_cast<uint64_t>(row) * dims;
    const float*   xsc = X_scales + static_cast<uint64_t>(row) * n_bc;
    const uint32_t* w_bases[2] = {
        W + em.gate_word_off + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull,
        W + em.up_word_off   + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull,
    };
    const __half* sc_bases[2] = {
        scales + em.gate_sc_off + static_cast<uint64_t>(br) * n_bc,
        scales + em.up_sc_off   + static_cast<uint64_t>(br) * n_bc,
    };

    extern __shared__ __align__(16) unsigned char smem[];
    auto* lut16 = reinterpret_cast<uint16_t*>(smem);
    __shared__ float tg_g[128], tg_u[128];

    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    if (bits == 2u)      tfq3_direct_fp8::slot_mv_direct_fp8<2u, 2>(w_bases, sc_bases, n_bc, T, xr, xsc, lane, lut16, acc);
    else if (bits == 3u) tfq3_direct_fp8::slot_mv_direct_fp8<3u, 2>(w_bases, sc_bases, n_bc, T, xr, xsc, lane, lut16, acc);
    else if (bits == 4u) tfq3_direct_fp8::slot_mv_direct_fp8<4u, 2>(w_bases, sc_bases, n_bc, T, xr, xsc, lane, lut16, acc);

    if ((lane & 3u) == 0u) {
        uint32_t idx = sg * 16u + (lane >> 2);
        tg_g[idx] = acc[0][0]; tg_g[idx + 8u] = acc[0][1];
        tg_u[idx] = acc[1][0]; tg_u[idx + 8u] = acc[1][1];
    }
    __syncthreads();
    if (sg == 0u) {
        float4 gv = make_float4(tg_g[lane], tg_g[lane + 32u], tg_g[lane + 64u], tg_g[lane + 96u]);
        float4 uv = make_float4(tg_u[lane], tg_u[lane + 32u], tg_u[lane + 64u], tg_u[lane + 96u]);
        tfq3_fwht128_simd4(gv, lane);
        tfq3_fwht128_simd4(uv, lane);
        float4 z;
        z.x = tfq3_glu(gv.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), uv.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane +  0u);
        z.y = tfq3_glu(gv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), uv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 32u);
        z.z = tfq3_glu(gv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), uv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 64u);
        z.w = tfq3_glu(gv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), uv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 96u);
        tfq3_fwht128_simd4(z, lane);
        float peak = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, d));
        const float sc  = peak > 1e-30f ? (peak * (1.0f / 448.0f)) : 1.0f;
        const float inv = __frcp_rn(sc);
        const uint16_t p01 = tfq3_direct_fp8::pack2_e4m3(z.x * inv, z.y * inv);
        const uint16_t p23 = tfq3_direct_fp8::pack2_e4m3(z.z * inv, z.w * inv);
        uint8_t* dst = act_fp8 + static_cast<uint64_t>(slot_flat) * inter + r0;
        dst[lane +  0u] = static_cast<uint8_t>(p01 & 0xffu);
        dst[lane + 32u] = static_cast<uint8_t>(p01 >> 8);
        dst[lane + 64u] = static_cast<uint8_t>(p23 & 0xffu);
        dst[lane + 96u] = static_cast<uint8_t>(p23 >> 8);
        if (lane == 0u) {
            act_scales[static_cast<uint64_t>(slot_flat) * (inter >> 7) + br] = sc;
        }
    }
}

__global__ __launch_bounds__(256) void tf_dsv41_direct_fp8_slot_down(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas,
    const DirectFp8Tables* __restrict__ T,
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ act_scales,
    const int32_t* __restrict__ picks,
    float* __restrict__ ey,
    uint32_t dims,
    uint32_t inter,
    uint32_t experts,
    uint32_t top_k,
    uint32_t pick_stride,
    uint32_t out_slot_stride
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    Tfq3ExpertMeta em = metas[eid];
    uint32_t bits = tfq3_down_bits(em), wpb = bits * 2u, n_bc = inter >> 7;
    uint32_t sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t strip = br * 8u + sg, r0 = br * 128u;
    const uint8_t* ar  = act_fp8    + static_cast<uint64_t>(slot_flat) * inter;
    const float*   asc = act_scales + static_cast<uint64_t>(slot_flat) * n_bc;
    const uint32_t* w_bases[1] = {
        W + em.down_word_off + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull,
    };
    const __half* sc_bases[1] = {
        scales + em.down_sc_off + static_cast<uint64_t>(br) * n_bc,
    };

    extern __shared__ __align__(16) unsigned char smem[];
    auto* lut16 = reinterpret_cast<uint16_t*>(smem);
    __shared__ float tg_y[128];

    float acc[1][2] = {{0.0f, 0.0f}};
    if (bits == 2u)      tfq3_direct_fp8::slot_mv_direct_fp8<2u, 1>(w_bases, sc_bases, n_bc, T, ar, asc, lane, lut16, acc);
    else if (bits == 3u) tfq3_direct_fp8::slot_mv_direct_fp8<3u, 1>(w_bases, sc_bases, n_bc, T, ar, asc, lane, lut16, acc);
    else if (bits == 4u) tfq3_direct_fp8::slot_mv_direct_fp8<4u, 1>(w_bases, sc_bases, n_bc, T, ar, asc, lane, lut16, acc);

    if ((lane & 3u) == 0u) {
        uint32_t idx = sg * 16u + (lane >> 2);
        tg_y[idx] = acc[0][0]; tg_y[idx + 8u] = acc[0][1];
    }
    __syncthreads();
    if (sg == 0u) {
        float4 v = make_float4(tg_y[lane], tg_y[lane + 32u], tg_y[lane + 64u], tg_y[lane + 96u]);
        tfq3_fwht128_simd4(v, lane);
        uint64_t base = (static_cast<uint64_t>(row) * out_slot_stride + s) * dims + r0;
        ey[base + lane +  0u] = v.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u);
        ey[base + lane + 32u] = v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u);
        ey[base + lane + 64u] = v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u);
        ey[base + lane + 96u] = v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u);
    }
}

}  // extern "C"
