// TensorFold TFQ3 r23 (2/3/4/5-bit + down_bits) Routed MoE CUDA Kernels.
#include "tfq3_common.cuh"

__device__ __forceinline__ void tfq3_mv1_dispatch(
    uint32_t bits, const uint32_t* __restrict__ w_base, const __half* __restrict__ sc_base,
    uint32_t n_bc, const Tfq3Tables* __restrict__ T, const __half* __restrict__ xr,
    uint32_t lane, int2 home, float& a0, float& a1
) {
    if (bits == 2u) {
        tfq3_mv_range1<2u>(w_base, sc_base, 0u, n_bc, T, xr, lane, home, a0, a1);
    } else if (bits == 3u) {
        tfq3_mv_range1<3u>(w_base, sc_base, 0u, n_bc, T, xr, lane, home, a0, a1);
    } else if (bits == 4u) {
        tfq3_mv_range1<4u>(w_base, sc_base, 0u, n_bc, T, xr, lane, home, a0, a1);
    } else {
        tfq3_mv_range1<5u>(w_base, sc_base, 0u, n_bc, T, xr, lane, home, a0, a1);
    }
}

#if TFQ3_V4_SLOT
// Keep v3's scalar FMA and lane-reduction order. Gate and up consume the
// same four activations before advancing, with both codebooks in CTA memory.
template <uint32_t BITS, int PROJS>
__device__ __forceinline__ void slot_mv(const uint32_t* const (&weights)[PROJS],
                                       const __half* const (&scales)[PROJS], uint32_t n_bc,
                                       const Tfq3Tables* tables, const __half* xr, uint32_t lane,
                                       int2 home, float (&acc)[PROJS][2], uint32_t* lut, uint2* c64) {
    tfq3t_load<BITS>(tables, lut, c64, threadIdx.x);
    __syncthreads();
    uint32_t seed[PROJS];
#pragma unroll
    for (int p = 0; p < PROJS; ++p) {
        seed[p] = tfq3_init_st<BITS>(weights[p], 0, lane);
        acc[p][0] = acc[p][1] = 0.f;
    }
    for (uint32_t bc = 0; bc < n_bc; ++bc) {
        uint32_t words[PROJS][BITS * 2];
        float sums[PROJS][2] = {};
#pragma unroll
        for (int p = 0; p < PROJS; ++p)
            tfq3_load_words<BITS>(weights[p], bc, lane, words[p]);
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
#pragma unroll
            for (int p = 0; p < PROJS; ++p) {
                __half2 a, b, c, d;
                tfq3_decode_mma<BITS>(words[p], seed[p], j, lut, c64, a, b, c, d);
                tfq3_dot1_acc(a, b, c, d, xr, bc * 128 + j * 16 + home.x, sums[p][0], sums[p][1]);
            }
        }
#pragma unroll
        for (int p = 0; p < PROJS; ++p) {
            seed[p] = words[p][BITS * 2 - 1];
            const float scale = __half2float(__ldg(scales[p] + bc));
            acc[p][0] = fmaf(sums[p][0], scale, acc[p][0]);
            acc[p][1] = fmaf(sums[p][1], scale, acc[p][1]);
        }
    }
#pragma unroll
    for (int p = 0; p < PROJS; ++p) {
#pragma unroll
        for (int y = 0; y < 2; ++y) {
            acc[p][y] += __shfl_xor_sync(0xffffffffu, acc[p][y], 1);
            acc[p][y] += __shfl_xor_sync(0xffffffffu, acc[p][y], 8);
        }
    }
}
#endif

extern "C" {

__global__ void tf_tfq3_moe_gu_swiglu(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T,
    const __half* __restrict__ X_rot,
    const int32_t* __restrict__ picks,
    __half* __restrict__ act_rot,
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
    int2 home = tfq3_frag_home(lane);
    const __half* xr = X_rot + static_cast<uint64_t>(row) * dims;
    const uint32_t* wg = W + em.gate_word_off + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const uint32_t* wu = W + em.up_word_off   + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const __half* sg_p = scales + em.gate_sc_off + static_cast<uint64_t>(br) * n_bc;
    const __half* su_p = scales + em.up_sc_off   + static_cast<uint64_t>(br) * n_bc;

    __shared__ float tg_g[128], tg_u[128];
    float g0, g1, u0, u1;
#if TFQ3_V4_SLOT
    __shared__ uint32_t lut[256];
    __shared__ uint2 c64[64];
    if (bits == 2 || bits == 3) {
        const uint32_t* w[] = {wg, wu};
        const __half* sc[] = {sg_p, su_p};
        float acc[2][2];
        if (bits == 2) slot_mv<2>(w, sc, n_bc, T, xr, lane, home, acc, lut, c64);
        else slot_mv<3>(w, sc, n_bc, T, xr, lane, home, acc, lut, c64);
        g0 = acc[0][0]; g1 = acc[0][1]; u0 = acc[1][0]; u1 = acc[1][1];
    } else
#endif
    {
        tfq3_mv1_dispatch(bits, wg, sg_p, n_bc, T, xr, lane, home, g0, g1);
        tfq3_mv1_dispatch(bits, wu, su_p, n_bc, T, xr, lane, home, u0, u1);
    }
    if ((lane & 9u) == 0u) {
        uint32_t idx = sg * 16u + home.y;
        tg_g[idx] = g0; tg_g[idx + 8u] = g1;
        tg_u[idx] = u0; tg_u[idx + 8u] = u1;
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
        __half* dst = act_rot + static_cast<uint64_t>(slot_flat) * inter + r0;
        dst[lane +  0u] = __float2half(z.x);
        dst[lane + 32u] = __float2half(z.y);
        dst[lane + 64u] = __float2half(z.z);
        dst[lane + 96u] = __float2half(z.w);
    }
}

__global__ void tf_tfq3_moe_down(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T,
    const __half* __restrict__ act_rot,
    const int32_t* __restrict__ picks,
    void* __restrict__ ey,
    uint32_t dims,
    uint32_t inter,
    uint32_t experts,
    uint32_t top_k,
    uint32_t pick_stride,
    uint32_t out_slot_stride,
    uint32_t out_f32
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    Tfq3ExpertMeta em = metas[eid];
    uint32_t bits = tfq3_down_bits(em), wpb = bits * 2u, n_bc = inter >> 7;
    uint32_t sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t strip = br * 8u + sg, r0 = br * 128u;
    int2 home = tfq3_frag_home(lane);
    const __half* ar = act_rot + static_cast<uint64_t>(slot_flat) * inter;
    const uint32_t* wd = W + em.down_word_off + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const __half* sd_p = scales + em.down_sc_off + static_cast<uint64_t>(br) * n_bc;

    __shared__ float tg_y[128];
    float a0, a1;
#if TFQ3_V4_SLOT
    __shared__ uint32_t lut[256];
    __shared__ uint2 c64[64];
    if (bits == 2 || bits == 3) {
        const uint32_t* w[] = {wd};
        const __half* sc[] = {sd_p};
        float acc[1][2];
        if (bits == 2) slot_mv<2>(w, sc, n_bc, T, ar, lane, home, acc, lut, c64);
        else slot_mv<3>(w, sc, n_bc, T, ar, lane, home, acc, lut, c64);
        a0 = acc[0][0]; a1 = acc[0][1];
    } else
#endif
        tfq3_mv1_dispatch(bits, wd, sd_p, n_bc, T, ar, lane, home, a0, a1);
    if ((lane & 9u) == 0u) {
        uint32_t idx = sg * 16u + home.y;
        tg_y[idx] = a0; tg_y[idx + 8u] = a1;
    }
    __syncthreads();
    if (sg == 0u) {
        float4 v = make_float4(tg_y[lane], tg_y[lane + 32u], tg_y[lane + 64u], tg_y[lane + 96u]);
        tfq3_fwht128_simd4(v, lane);
        uint64_t base = (static_cast<uint64_t>(row) * out_slot_stride + s) * dims + r0;
        tfq3_store(ey, base + lane +  0u, v.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), out_f32);
        tfq3_store(ey, base + lane + 32u, v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), out_f32);
        tfq3_store(ey, base + lane + 64u, v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), out_f32);
        tfq3_store(ey, base + lane + 96u, v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), out_f32);
    }
}

} // extern "C"
