// DeepSeek-V4.1 TFQ3 routed experts (arm T): PR #4986's TFPW kernels (tfq3/tfq3.cu, tfq3/tfq3_moe.cu, verbatim at
// 92bdd188) and the grouped prefill path (tfq3/tfq3_grouped.cu, gb10-bench prefill v3), plus the engine's combine and
// the decode-window kernels (tfq3/tfq3_decode.cu, s6-decode v6: tf_tfq3d_*, used under TF_DS_TFQ3_DW=1; built with
// their defaults TFQ3D_DN_BPB = 1 (tfq3.zig's dw_bands_per_block), TFQ3D_L2PF = 0, TFQ3D_GU_MINB = 2).
//
// Not embedded in the server: dsv41/tfq3.zig loads this image from $TF_DS_TFQ3_DIR at run time, so the binary's
// embedded fatbins stay production's and the TFQ3 switch off runs exactly production's kernels.
//
// Build (sm_121 for the Sparks; sm_75 for the workstation's kernel tests):
//   nvcc -fatbin -O3 --use_fast_math -std=c++17 -gencode=arch=compute_121,code=sm_121 -o dsv41_tfq3.fatbin dsv41_tfq3.cu
#include "tfq3/tfq3_grouped.cu"
#include "tfq3/tfq3_moe.cu"
#include "tfq3/tfq3_decode.cu"

extern "C" {

// The grouped path's instances the engine launches (3-bit codebook in shared memory, BM = 48).
// grid = (inter/128, max_tiles), block = 256, dynamic smem = tfq3gp_smem_bytes<3>(true, true) = 49152.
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
    if (em.b_bits == 3u) tfq3gp_gu_impl<3u, 3, 0>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, tfq3gp_smem, true);
    else if (em.b_bits == 4u) tfq3gp_gu_impl<4u, 3, 0>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, tfq3gp_smem, true);
    else tfq3gp_gu_impl<5u, 3, 0>(W, scales, em, T, X_rot, pair_src, tl, act_rot, dims, inter, top_k, lim, act_mode, tfq3gp_smem, true);
}

// grid = (dims/128, max_tiles), block = 256, dynamic smem = tfq3gp_smem_bytes<3>(false, true) = 36864.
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
    if (em.b_bits == 3u) tfq3gp_down_impl<3u, 3, 0>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, tfq3gp_smem, true);
    else if (em.b_bits == 4u) tfq3gp_down_impl<4u, 3, 0>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, tfq3gp_smem, true);
    else tfq3gp_down_impl<5u, 3, 0>(W, scales, em, T, act_rot, pair_src, tl, ey, dims, inter, top_k, out_slot_stride, out_f32, tfq3gp_smem, true);
}

// The rank's MoE partial in the kit's slot order: acc = 0; acc = fma(w_q, y_q, acc) for the routed slots q = 0..5
// (ey, written by the down kernels; a slot whose pick is outside [0, experts) adds nothing), then
// acc = fma(w_6, shared, acc) with the shared expert's output (EXL3, run alone with weight 1, so shared = y_6
// bit for bit). EXL3's down_combine and the decode epilogue sum the same chain from 0 in the same order.
// grid = (ceil(dims/256), rows), block = 256; wts and picks are [rows, pick_stride] (pick_stride = 7).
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

} // extern "C"
