// DeepSeek-V4.1 TFQ3 r23 unified CUDA image:
//   - exp-009: 2/3/4/5-bit PWV3 + per-expert down_bits (reserved[0]) + fused 3-PDL decode (tfq3_decode.cu)
//   - exp-010: Opt 1 register-direct BM=64 grouped prefill (gp_gu/down_{b2,b3,v2}) + Opt 2 dense shared dequant/epilogue
//   - Legacy BM=48 tf_dsv41_tfq3_gp_gu / gp_down + tf_dsv41_tfq3_combine preserved for full backward compatibility.
#include "tfq3/tfq3_grouped.cu"
#include "tfq3/tfq3_moe.cu"
#include "tfq3/tfq3_decode.cu"
#include "tfq3/tfq3_grouped_v2.cuh"
#include "tfq3/tfq3_direct_fp8.cuh"
#include "tfq3/tfq3_direct_fp8_decode.cuh"

extern "C" {

__global__ void __launch_bounds__(256, TFQ3GP_MINB) tf_dsv41_tfq3_gp_gu(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ X_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, __half* __restrict__ act_rot,
    uint32_t dims, uint32_t inter, uint32_t top_k, float lim, uint32_t act_mode
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char tfq3gp_smem[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    if (em.b_bits == 2u) tfq3gp_gu_impl<2u, 3, 0>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, tfq3gp_smem, true);
    else if (em.b_bits == 3u) tfq3gp_gu_impl<3u, 3, 0>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, tfq3gp_smem, true);
    else if (em.b_bits == 4u) tfq3gp_gu_impl<4u, 3, 0>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, tfq3gp_smem, true);
    else tfq3gp_gu_impl<5u, 3, 0>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, tfq3gp_smem, true);
}

__global__ void __launch_bounds__(256, TFQ3GP_MINB) tf_dsv41_tfq3_gp_down(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T, const __half* __restrict__ act_rot, const uint32_t* __restrict__ pair_src,
    const Tfq3Tile* __restrict__ tiles, const uint32_t* __restrict__ n_tiles, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t top_k, uint32_t out_slot_stride, uint32_t out_f32
) {
    if (blockIdx.y >= n_tiles[0]) return;
    extern __shared__ __align__(16) unsigned char tfq3gp_smem[];
    Tfq3Tile tl = tiles[blockIdx.y];
    Tfq3ExpertMeta em = metas[tl.expert];
    uint32_t db = tfq3_down_bits(em);
    if (db == 2u) tfq3gp_down_impl<2u, 3, 0>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, tfq3gp_smem, true);
    else if (db == 3u) tfq3gp_down_impl<3u, 3, 0>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, tfq3gp_smem, true);
    else if (db == 4u) tfq3gp_down_impl<4u, 3, 0>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, tfq3gp_smem, true);
    else tfq3gp_down_impl<5u, 3, 0>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, tfq3gp_smem, true);
}

__global__ void __launch_bounds__(256) tf_dsv41_tfq3_combine(
    const float* __restrict__ ey, const float* __restrict__ shared, const float* __restrict__ wts,
    const int32_t* __restrict__ picks, float* __restrict__ out, uint32_t dims, uint32_t routed,
    uint32_t pick_stride, uint32_t experts
) {
    uint32_t row = blockIdx.y, c = blockIdx.x * 256u + threadIdx.x;
    if (c >= dims) return;
    const float* w = wts + static_cast<uint64_t>(row) * pick_stride;
    const int32_t* p = picks + static_cast<uint64_t>(row) * pick_stride;
    const float* y = ey + static_cast<uint64_t>(row) * routed * dims + c;
    float acc = 0.0f;
    for (uint32_t q = 0u; q < routed; ++q) {
        int32_t e = p[q];
        if (e >= 0 && static_cast<uint32_t>(e) < experts) acc = __fmaf_rn(w[q], y[static_cast<uint64_t>(q) * dims], acc);
    }
    acc = __fmaf_rn(w[routed], shared[static_cast<uint64_t>(row) * dims + c], acc);
    out[static_cast<uint64_t>(row) * dims + c] = acc;
}

// Both inputs have received their LoRA deltas. Keep an unrotated activation for w2.
__global__ void tf_dsv41_loop_shared_glu(const __nv_bfloat16* gu, __nv_bfloat16* act,
                                         uint32_t inter, float limit) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= inter) return;
    const uint64_t row = blockIdx.y;
    const uint64_t base = row * 2 * inter + col;
    act[row * inter + col] = __float2bfloat16_rn(tfq3_glu(
        __bfloat162float(gu[base]), __bfloat162float(gu[base + inter]), limit, 0));
}

__device__ __forceinline__ void add_shared(float* routed, const float* shared,
                                         const float* weights, uint32_t dims, uint32_t slots) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= dims) return;
    const uint64_t row = blockIdx.y;
    const uint64_t i = row * dims + col;
    routed[i] = __fmaf_rn(weights[(row + 1) * slots - 1], shared[i], routed[i]);
}

__global__ void tf_dsv41_loop_add_shared(float* routed, const float* shared,
                                         const float* weights, uint32_t dims, uint32_t slots) {
    add_shared(routed, shared, weights, dims, slots);
}

#if TFQ3_PF_ATOMICS
__global__ void tf_dsv41_tfq3_add_shared(float* routed, const float* shared,
                                         const float* weights, uint32_t dims, uint32_t slots) {
    add_shared(routed, shared, weights, dims, slots);
}
#endif

}  // extern "C"
