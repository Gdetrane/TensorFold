# DFly2-B6 checkpoint verification

Run `uv run --no-project --python 3.12 scripts/dfly2/inspect_checkpoint.py` on the four local shards. The three prediction layers all use the same shapes. The inspector checks every routed tensor, every offset and the complete HF index.

## 1. Stored MXFP4

| Matrix | Packed dtype and shape | Scale dtype and shape |
|---|---|---|
| w1, w3 | I8 [2304, 2560] | F8_E8M0 [2304, 160] |
| w2 | I8 [5120, 1152] | F8_E8M0 [5120, 72] |

Interpret both as byte streams. Each scale belongs to one output row and 32 consecutive logical K elements. Each byte encodes even K in bits 0–3 and odd K in bits 4–7. Bit 3 of each nibble is sign and magnitudes are [0, .5, 1, 1.5, 2, 3, 4, 6]. Finite E8M0 bytes decode as `ldexp(1, s-127)`, including byte 0. Byte 255 denotes NaN. Layer 0 expert 0 w1 starts with 0x93, scale 0x79. It decodes to [0.0234375, -0.0078125]. The packing convention was independently checked on cachyos against CUDA's host conversion of all 256 byte values through `__nv_fp4x2_e2m1::operator float2()`, including signed zeros. The DeepSeek release converter reinterprets expert weights as `torch.float4_e2m1fn_x2` and its FP4 GEMM declares 1×32 weight groups.

| Header dtype | Tensor count | Payload bytes |
|---|---:|---:|
| I8 | 1152 | 6,794,772,480 |
| F8_E8M0 | 1152 | 424,673,280 |
| BF16 | 57 | 1,615,992,832 |
| F32 | 31 | 11,809,672 |
| Total | 2392 | 8,847,248,264 |

All four whole-file SHA-256 hashes matched the published LFS objects for HF revision `d08e55a6897b1974307ea9771038838de5986e66`. HF index difference **0 B**. File lengths sum to 8,847,525,344 B, including 277,080 B of headers and length fields.

## 2. Router, normalization and clamp

The published DFly2 training recipe selects 3 of 128 routed experts, RMS epsilon 1e-20, mHC balancing epsilon 1e-6 and 20 Sinkhorn iterations. The exported target text config's top-6 is for the target. These constants are supplied by config, and tensor shapes alone cannot identify top-k or epsilon. Routed and shared MoE use an upper clamp of 10 on gate and a two-sided clamp of ±10 on up, before SiLU(gate) × up. The serial hidden correction uses unclamped SwiGLU. Router selection adds the bias to FP32 sqrt(softplus(logits)). Gather the unbiased scores and normalize to a sum of 1.5. Use `ffn.gate.bias` for text. The target family's image-mask branch selects `bias_vl` for image rows. All 128 values differ in each layer's pair of bias vectors. [Draft training config](https://github.com/Tencent/AngelSpec/blob/9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee/angelspec/config/dfly2_dsv41_flash_draft_config.json) · [MoE](https://github.com/Tencent/AngelSpec/blob/9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee/angelspec/models/draft/mtp.py#L1023-L1049)

## 3. Physical correction slots and anchor key

| Column | 0 | 1 | 2 | 3 | 4 | 5 | 6–15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| max abs block_gate_bias | 0 | .1474609375 | .080078125 | .051513671875 | .061767578125 | .06982421875 | 0 |
| max abs block_rel_bias | .38671875 | .3984375 | .255859375 | .2021484375 | .400390625 | .443359375 | 0 |

Every active column has 64/64 nonzero heads. The five outputs use H[:,1:6]. For zero-based proposal step k, index block_gate_bias at physical slot **s=k+1**. Seed the causal key cache with the anchor key derived from H[:,0] and E(anchor), then append the current slot key and read keys **0..s**. The maximum trained backward distance is 5. Physical slots 0 and 1 both use E(anchor) as their predecessor embedding. The LM head runs on slots 1–5 only. The training caller processes whole six-slot blocks and constructs prev_ids = [anchor, labels[:-1]]. [Training caller](https://github.com/Tencent/AngelSpec/blob/9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee/angelspec/models/dflash.py#L2508-L2528) · [Gated prefix](https://github.com/Tencent/AngelSpec/blob/9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee/angelspec/models/draft/dsv41_attentive_correction.py#L82-L105)

## 4. RoPE

Both draft attention and attentive correction rotate channels [448,512) as 32 adjacent real/imaginary pairs, starting with (448,449). Forward rotation applies to queries and block latents. The output rotates by the negative angle before grouped wo_a, then wo_b. The 448-channel prefix passes through unchanged. DFly config specifies theta 160000, original length 65536, factor 16, beta_fast 32 and beta_slow 1. The frequency ramp applies at every sequence position. TensorFold model.zig lines 369–378 load the compressed FP32 cos/sin pair. tri_norm.zig lines 75–78 dispatch _rope_heads, whose kernel indexes HD-RD+2*j and the next element, negating sine for INV. TensorFold generates tables using torch.polar, AngelSpec uses cos and sin. On CPU, against TensorFold rope_cs from af26d42 at positions 0, 1, 47, 2113, 65535, 65536, 65537, 524287, 524288 and 999999, 16/320 cosine values and 11/320 sine values differed by at most 5.960464477539063e-08. The layouts agree, with measurable FP32 trig rounding differences. [AngelSpec rotation and grouped output](https://github.com/Tencent/AngelSpec/blob/9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee/angelspec/models/draft/dsv41_mla.py#L48-L157)

DSV41 uses two context planes. The training key builder retains a visible compressed candidate even when its absolute position is also in the layer-local window. Its two latent vectors can differ. TensorFold round.zig line 703 sets ratio-one visibility to p+1, where the captured target row p is anchor-1. Preserve valid IDs in [0,anchor) and mask -1. [Two-segment key builder](https://github.com/Tencent/AngelSpec/blob/9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee/angelspec/models/dflash.py#L276-L301)
