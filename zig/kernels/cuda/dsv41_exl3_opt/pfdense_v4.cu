// r33b Hit #3: Five-bit lanes prefill on GB10 using native Blackwell FP8 QMMA.16832 (2x Tensor Core throughput).
// Bundles pfdense_v3 (and r24 + topk) so TF_DS_PFDENSE_V4=0 remains 100% bit-identical.
#include "pfdense_v3.cu"

namespace dsv41_pfd {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
__device__ __forceinline__ uint8_t f32_to_e4m3fn_sw(float v) {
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

__device__ __forceinline__ uint32_t widen_e4m3_pair(uint32_t p) {
    const uint32_t low  = ((p & 0x7fu) << 7) | ((p & 0x80u) << 8);
    const uint32_t high = ((p & 0x7f00u) << 15) | ((p & 0x8000u) << 16);
    const half2 h = __hmul2(*reinterpret_cast<const half2*>(&(const uint32_t&)(low | high)), __float2half2_rn(256.f));
    const uint32_t bits = *reinterpret_cast<const uint32_t*>(&h);
    const uint32_t x = (p & 0x7fu) == 0x7fu ? 0x7fffu : (bits & 0xffffu);
    const uint32_t y = (p & 0x7f00u) == 0x7f00u ? 0x7fff0000u : (bits & 0xffff0000u);
    return x | y;
}

__device__ __forceinline__ void mma_f16_k8_v4(float* d, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
#endif

__device__ __forceinline__ uint16_t pack2_e4m3_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    return uint16_t(f32_to_e4m3fn_sw(a)) | (uint16_t(f32_to_e4m3fn_sw(b)) << 8);
#endif
}

// Exact 2^7 (= 128.0) prescale of MUL1 constants (0x1eee -> 0x3aee, 0xc931 -> 0xe531):
// maps all 65,536 CB_MUL1 values into [-442.0, +428.54] inside E4M3FN [-448, +448] with zero clipping.
__device__ __forceinline__ uint16_t v4_pair_e4m3(uint32_t s, uint32_t t) {
    constexpr uint32_t mul = 0x83dcd12du;
    const uint32_t x = __dp4a((s & 0xffffu) * mul, 0x01010101u, 0x6400u);
    const uint32_t y = __dp4a((t & 0xffffu) * mul, 0x01010101u, 0x6400u);
    const uint32_t h = __byte_perm(x, y, 0x5410);
    const half2 v = __hfma2(*reinterpret_cast<const half2*>(&h), __half2half2(__ushort_as_half(0x3aee)),
                            __half2half2(__ushort_as_half(0xe531)));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    const uint32_t bits = *reinterpret_cast<const uint32_t*>(&v);
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(out) : "r"(bits));
    return out;
#else
    return uint16_t(f32_to_e4m3fn_sw(__low2float(v))) | (uint16_t(f32_to_e4m3fn_sw(__high2float(v))) << 8);
#endif
}

// Decode one K=16 x N=16 5-bit lanes tile directly into two 32-bit E4M3FN quads (n0..7 in .x, n8..15 in .y).
__device__ __forceinline__ uint2 v4_frag_e4m3(const uint32_t* words, int tile, int lane) {
    const unsigned within = unsigned(tile);
    const unsigned w = within * 5 / 4, shift = (within & 3) * 8;
    const uint32_t* p = words + lane;
    const uint32_t hi = p[w * 32];
    const uint32_t lo = p[(w + 1) * 32];
    const uint32_t first = __funnelshift_l(lo, hi, shift);
    const uint32_t last = __funnelshift_lc(lo, hi, shift + 8);
    const uint32_t prev = __shfl_sync(0xffffffffu, last, (lane + 31) & 31);
    const uint32_t prefix = __byte_perm(first, prev, 0x5432);
    const uint32_t n0 = uint32_t(v4_pair_e4m3(prefix >> 11, prefix >> 6)) |
                        (uint32_t(v4_pair_e4m3(prefix >> 1, first >> 12)) << 16);
    const uint32_t n1 = uint32_t(v4_pair_e4m3(first >> 7, first >> 2)) |
                        (uint32_t(v4_pair_e4m3(last >> 5, last)) << 16);
    return make_uint2(n0, n1);
}

// Repack HMMA.16816 K-lane layout (lo16=k[2t..2t+1], hi16=k[8+2t..8+2t+1]) into QMMA.16832 K-lane layout (k[4t..4t+3]).
__device__ __forceinline__ uint32_t repack_k16(uint32_t x, int lane) {
    const int g = lane & ~3, t = lane & 3;
    const uint32_t a = __shfl_sync(0xffffffffu, x, g | ((t & 1) << 1));
    const uint32_t b = __shfl_sync(0xffffffffu, x, g | ((t & 1) << 1) | 1);
    return __byte_perm(a, b, (t < 2) ? 0x5410u : 0x7632u);
}

__device__ __forceinline__ void qmma16832_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t x = k ? a[2] : a[0], y = k ? a[3] : a[1], z = k ? b1 : b0;
        mma_f16_k8_v4(d, widen_e4m3_pair(x),       widen_e4m3_pair(y),       widen_e4m3_pair(z));
        mma_f16_k8_v4(d, widen_e4m3_pair(x >> 16), widen_e4m3_pair(y >> 16), widen_e4m3_pair(z >> 16));
    }
#endif
}

#ifdef DSV41_PFDENSE_V4_EXT
// Materialize one K32 x N128 tile in the native operand order once per
// projection. All M tiles then read it from the stream-local W workspace.
__device__ __forceinline__ uint32_t pack_weight4(uint32_t x, uint32_t y) {
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&y));
    return uint32_t(pack2_e4m3_f32(a.x * 128.f, a.y * 128.f)) |
           (uint32_t(pack2_e4m3_f32(b.x * 128.f, b.y * 128.f)) << 16);
}

template<int K2>
__device__ __forceinline__ void pack_weights(const Args& a, uint4* packed) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t stage = blockIdx.x, pn = blockIdx.y;
    const uint32_t* src = a.T + pn * a.stride_nb + 2 * stage * a.stride_k;
    const uint4 lo = frag_lanes<K2>(src, warp, lane);
    const uint4 hi = frag_lanes<K2>(src, warp + 8, lane);
    packed[(pn * (a.K / 32) + stage) * 256 + tid] = make_uint4(
        repack_k16(pack_weight4(lo.x, lo.y), lane), repack_k16(pack_weight4(hi.x, hi.y), lane),
        repack_k16(pack_weight4(lo.z, lo.w), lane), repack_k16(pack_weight4(hi.z, hi.w), lane));
}
#endif

// Conflict-free swizzle for 32-byte (2 x 16B chunk) rows under ldmatrix.m8n8.x4.
__device__ __forceinline__ int swz2(int r, int c) { return c ^ ((r >> 2) & 1); }

template <int BM, bool Packed = false>
__device__ __forceinline__ void v4_kernel(const Args& a) {
    using C = Cfg<BM, 1, 8, 2, 2>;
    constexpr int A_BYTES = BM * 32;            // 4 KiB (BM=128) or 2 KiB (BM=64)
    constexpr int W_BYTES = 2 * 8 * 40 * 4;     // 2,560 B (K32 x 8 tiles x 40 u32)
    constexpr int STAGE = A_BYTES + (Packed ? 0 : W_BYTES);
    constexpr int EPI = BM * 256;
    static_assert((BM == 64 || BM == 128) && 2 * STAGE <= EPI);
    extern __shared__ __align__(128) unsigned char smem[];
    const unsigned tid = threadIdx.x & 255, warp = tid >> 5, lane = tid & 31;
    const unsigned nm = (a.M + BM - 1) / BM, nb = unsigned(a.N) / 128;
    const unsigned group = a.group, per = group * nb, pid = blockIdx.x;
    const unsigned first = pid / per * group, rows = min(nm - first, group);
    const int m0 = (first + pid % per % rows) * BM, pn = pid % per / rows;

    const uint8_t* x_fp8 = static_cast<const uint8_t*>(a.xh);
    const float* x_scales = reinterpret_cast<const float*>(
        x_fp8 + ((size_t(a.M) * size_t(a.K) + 255ull) & ~255ull));
    const uint32_t* weights = a.T + pn * a.stride_nb;
    const unsigned stages = (unsigned(a.K) / 128) * 4;

    auto copy_a = [&](unsigned s, unsigned slot) {
        uint8_t* base = smem + slot * STAGE;
        if constexpr (BM == 128) {
            const unsigned r = tid >> 1, c = tid & 1;
            const unsigned row = m0 + r;
            const bool valid = row < unsigned(a.M);
            const uint8_t* src = x_fp8 + size_t(valid ? row : 0) * a.K + s * 32 + c * 16;
            cp_async16(base + r * 32 + swz2(r, c) * 16, src, valid);
        } else {
            if (tid < 128) {
                const unsigned r = tid >> 1, c = tid & 1;
                const unsigned row = m0 + r;
                const bool valid = row < unsigned(a.M);
                const uint8_t* src = x_fp8 + size_t(valid ? row : 0) * a.K + s * 32 + c * 16;
                cp_async16(base + r * 32 + swz2(r, c) * 16, src, valid);
            }
        }
        cp_commit();
    };
    auto fetch_w = [&](unsigned s) {
        return *reinterpret_cast<const uint4*>(weights + (2 * s + tid / 80) * a.stride_k + (tid % 80) * 4);
    };
    auto publish_w = [&](uint4 data, unsigned slot) {
        auto* w = reinterpret_cast<uint32_t*>(smem + slot * STAGE + A_BYTES);
        uint32_t* dst = w + (tid / 32) * 128 + tid % 32;
        dst[0] = data.x;
        dst[32] = data.y;
        dst[64] = data.z;
        dst[96] = data.w;
    };

    float acc[C::MT][2][4] = {};
    copy_a(0, 0);
    if constexpr (!Packed) {
        if (tid < 160) publish_w(fetch_w(0), 0);
    }
#pragma unroll 2
    for (unsigned s = 0; s < stages; ++s) {
        cp_wait<0>();
        bar_sync();
        uint4 next;
        const bool load_next = !Packed && s + 1 < stages && tid < 160;
        if (s + 1 < stages) copy_a(s + 1, (s + 1) & 1);
        if (load_next) next = fetch_w(s + 1);
        const uint8_t* A = smem + (s & 1) * STAGE;
        const uint32_t* W = reinterpret_cast<const uint32_t*>(A + A_BYTES);

        uint4 b;
        if constexpr (Packed) {
            b = reinterpret_cast<const uint4*>(a.T)[(size_t(pn) * stages + s) * 256 + tid];
        } else {
            const uint2 f0 = v4_frag_e4m3(W, warp, lane);
            const uint2 f1 = v4_frag_e4m3(W, 8 + warp, lane);
            b = make_uint4(repack_k16(f0.x, lane), repack_k16(f1.x, lane),
                           repack_k16(f0.y, lane), repack_k16(f1.y, lane));
        }
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) {
            const int r = mt * 16 + (lane & 15);
            const int c = lane >> 4;
            uint32_t af[4];
            ldmatrix4(af, A + r * 32 + swz2(r, c) * 16);
            qmma16832_e4m3(acc[mt][0], af, b.x, b.y);
            qmma16832_e4m3(acc[mt][1], af, b.z, b.w);
        }
        if (load_next) publish_w(next, (s + 1) & 1);
    }
    bar_sync();

    // Rescale by per-row activation scale * (1 / 128.0) before the exact r24 ordered Hadamard epilogue.
    const int g = lane >> 2, t = lane & 3;
    constexpr float inv_w_scale = 1.0f / 128.0f;
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt) {
        const int r_lo = m0 + mt * 16 + g;
        const int r_hi = r_lo + 8;
        const float sc_lo = (r_lo < a.M ? x_scales[r_lo] : 0.0f) * inv_w_scale;
        const float sc_hi = (r_hi < a.M ? x_scales[r_hi] : 0.0f) * inv_w_scale;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[mt][j][0] *= sc_lo;
            acc[mt][j][1] *= sc_lo;
            acc[mt][j][2] *= sc_hi;
            acc[mt][j][3] *= sc_hi;
        }
    }

    constexpr int MT = C::MT, NT = C::NT;
    const int M = a.M, wm = 0, wn = warp;
#include "pfdense_epilogue.cuh"
}

} // namespace dsv41_pfd

// Fused per-row FWHT-128 rotation + E4M3FN quantization into ws.xh (xh_fp8 [M, K] + aligned float x_scales [M]).
// Grid: (M, 1, 1), Block: 256 (8 warps), Dynamic SMEM: K * sizeof(float) (<= 20 KiB for K <= 5120).
extern "C" __global__ __launch_bounds__(256, 2) void dsv41_rot_in_fp8(
    const void* __restrict__ x,
    int x_dtype,
    long long ldx,
    const half* __restrict__ suh,
    void* __restrict__ xh_buf,
    int M,
    int K
) {
    extern __shared__ float sm_row[];
    __shared__ float warp_peaks[8];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nblocks = K >> 7;

    float local_peak = 0.0f;
    for (int b = warp; b < nblocks; b += 8) {
        const int col = b * 128 + lane * 4;
        const uint2 su = *reinterpret_cast<const uint2*>(suh + col);
        const half2 s01 = *reinterpret_cast<const half2*>(&su.x);
        const half2 s23 = *reinterpret_cast<const half2*>(&su.y);
        float v[4];
        const size_t at = size_t(row) * size_t(ldx) + col;
        if (x_dtype == 1) { // bf16
            const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(x) + at);
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            v[0] = f01.x * __low2float(s01);
            v[1] = f01.y * __high2float(s01);
            v[2] = f23.x * __low2float(s23);
            v[3] = f23.y * __high2float(s23);
        } else if (x_dtype == 0) { // f16
            const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const half*>(x) + at);
            const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            v[0] = f01.x * __low2float(s01);
            v[1] = f01.y * __high2float(s01);
            v[2] = f23.x * __low2float(s23);
            v[3] = f23.y * __high2float(s23);
        } else { // f32
            const float4 raw = *reinterpret_cast<const float4*>(static_cast<const float*>(x) + at);
            v[0] = raw.x * __low2float(s01);
            v[1] = raw.y * __high2float(s01);
            v[2] = raw.z * __low2float(s23);
            v[3] = raw.w * __high2float(s23);
        }
        tf_exl3::fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] *= tf_exl3::HAD_SCALE;
            local_peak = fmaxf(local_peak, fabsf(v[j]));
        }
        *reinterpret_cast<float4*>(sm_row + col) = make_float4(v[0], v[1], v[2], v[3]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_peak = fmaxf(local_peak, __shfl_xor_sync(0xffffffffu, local_peak, off));
    }
    if (lane == 0) warp_peaks[warp] = local_peak;
    __syncthreads();

    float row_peak = warp_peaks[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) row_peak = fmaxf(row_peak, warp_peaks[w]);
    const float sc = row_peak > 1e-30f ? (row_peak * (1.0f / 448.0f)) : 1.0f;
    const float inv = __frcp_rn(sc);

    uint8_t* dst_fp8 = static_cast<uint8_t*>(xh_buf);
    if (tid == 0) {
        float* x_scales = reinterpret_cast<float*>(dst_fp8 + ((size_t(M) * size_t(K) + 255ull) & ~255ull));
        x_scales[row] = sc;
    }
    for (int b = warp; b < nblocks; b += 8) {
        const int col = b * 128 + lane * 4;
        const float4 v = *reinterpret_cast<const float4*>(sm_row + col);
        const uint16_t p01 = dsv41_pfd::pack2_e4m3_f32(v.x * inv, v.y * inv);
        const uint16_t p23 = dsv41_pfd::pack2_e4m3_f32(v.z * inv, v.w * inv);
        const uint32_t q4 = uint32_t(p01) | (uint32_t(p23) << 16);
        *reinterpret_cast<uint32_t*>(dst_fp8 + size_t(row) * K + col) = q4;
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void dsv41_pfdense_v4_m64_k10(Args a) { dsv41_pfd::v4_kernel<64>(a); }

extern "C" __global__ __launch_bounds__(256, 2)
void dsv41_pfdense_v4_m128_k10(Args a) { dsv41_pfd::v4_kernel<128>(a); }

#ifdef DSV41_PFDENSE_V4_EXT
extern "C" __global__ __launch_bounds__(256)
void dsv41_pfdense_pack_fp8(Args a, uint4* packed, int k2) {
    switch (k2) {
        case 8:  return dsv41_pfd::pack_weights<8>(a, packed);
        case 10: return dsv41_pfd::pack_weights<10>(a, packed);
        case 12: return dsv41_pfd::pack_weights<12>(a, packed);
        case 16: return dsv41_pfd::pack_weights<16>(a, packed);
    }
}
extern "C" __global__ __launch_bounds__(256, 3)
void dsv41_pfdense_packed_m64(Args a) { dsv41_pfd::v4_kernel<64, true>(a); }
extern "C" __global__ __launch_bounds__(256, 2)
void dsv41_pfdense_packed_m128(Args a) { dsv41_pfd::v4_kernel<128, true>(a); }
#endif
