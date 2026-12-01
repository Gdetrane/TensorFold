# DFly2 TP2 tensor files

`repack_dfly2.py --model HF_DIR --out NEW_DIRECTORY` writes rank0.safetensors and rank1.safetensors. Both ranks must come from the same pack. Each file has **4,529,862,920 payload bytes (4.218764 GiB)**, including **3,609,722,880** routed bytes and **920,140,040** dense bytes. Across both ranks, the extra copy of replicated tensors costs 212,477,576 bytes. Safetensors offsets are relative to the end of its JSON header. The writer aligns the payload start and every packed expert bank to 128 bytes. Device allocations must provide equivalent base alignment.

## Routed expert buffers

For each model.layers.J.ffn.experts prefix, the following U8 arrays are contiguous, little-endian, with the rightmost dimension varying fastest. Expert IDs range from 0 through 127 on **both** ranks.

| Suffix | Rank-local header shape | Content |
|---|---|---|
| gate_up.weight | [128,1152,20,256] | Each 256-byte record is 128 bytes of w1 followed by 128 bytes of w3 at the same K offset |
| gate_up.scale | [128,1152,20,16] | Each record is eight w1 E8M0 bytes followed by eight w3 E8M0 bytes |
| down.weight | [128,5120,576] | Each output row holds four 128-byte stripes and a final 64 bytes |
| down.scale | [128,5120,36] | 36 E8M0 bytes per row, no trailing padding |

For gate/up, local row i is source row rank×1152+i. For logical column c and projection p (gate=0, up=1), the code offset is `(((e*1152+i)*20+c//256)*2+p)*128+(c%256)//2`. The scale offset is `(((e*1152+i)*20+c//256)*2+p)*8+(c%256)//32`. For down, rank r owns columns r×1152 through (r+1)×1152−1. With local column c the byte offsets are `(e*5120+row)*576+c//2` for codes and `(e*5120+row)*36+c//32` for scales. Low nibble is even K. Each scale applies to 32 columns of its row. The weight fixtures expose the logical projection dimension explicitly, giving [E,1152,20,2,128] and [E,1152,20,2,8] with identical byte order.

## Dense tensors

The default pack preserves the original HF names, dtype and matrix orientation [out,in]. Rank 0 takes the first half of each split, rank 1 the second.

| Partition | Tensor suffixes |
|---|---|
| Rows / heads | wq_b.weight, wo_a.weight, attn_sink, block_gate.weight, block_gate_bias, block_rel_bias, block_sink |
| Rows / intermediate channels | shared_experts.w1.weight, shared_experts.w3.weight, hidden_correction.gate_proj.weight, hidden_correction.up_proj.weight |
| Columns | wo_b.weight, shared_experts.w2.weight, hidden_correction.down_proj.weight |
| Replicated | all norms, all hc tensors, wq_a, wkv, correction q_in and kv_in, router weight and both router biases, entire mtp_fusion |

Local attention has 32 heads and four groups. wo_a remains [4096,4096], wo_b is [5120,4096]. Bias arrays with 16 physical slots keep all 16 columns.

The optional `--split-wh-we` pack replaces each of the five correction input projections (gate_proj, up_proj, attention.q_in, attention.kv_in, attention.block_gate) with two entries suffixed `.weight.wh` and `.weight.we`. They store the first and second 5120 input columns after TP partitioning. This format is for a split-aware Track C loader. The unsplit pack matches the B2 loader. Payload size is identical. To reproduce concatenated projection accuracy, keep partials in high precision until after addition. The algebra and measured rounding error are exercised in test_dfly2_ref.py.

## MXFP4 correction format

`--quant-hc bf16` is the default. `--quant-hc mxfp4` writes full experimental shards named `rank{0,1}-hc-mxfp4.safetensors`. It selects the eight dense correction matrices. Use `--hc-matrices gate_proj up_proj down_proj` to select the MLP or pass individual names for an ablation. See the [measured sensitivity and staging decision](C3-VERIFICATION.md).

For each selected rank-local logical matrix `[N,K]`, `.weight` is U8 `[N,K/2]` and `.scale` is U8 `[N,K/32]`. The even K index occupies the low nibble. The scale byte represents `2**(byte-127)`. For split inputs, append `.wh` or `.we` to **both** keys. TP and split boundaries are multiples of 32 along K, so a block always belongs to one rank and one half. The two extra metadata strings are `quant_correction=mxfp4` and `quant_hc_matrices` (comma-separated short names). The engine needs a loader for these names, dtypes and shapes.

The encoder takes the block maximum's binary exponent minus two, clamps to the minimum UE8M0 exponent and rounds each scaled weight to the nearest E2M1 value with ties to even and finite saturation. An all-zero block uses scale byte zero. Negative zero retains its sign. [OCP MX v1.0, §6.3](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

## Fixture use

Each manifest maps a tensor name to a raw C-order little-endian file, dtype, shape, byte count and SHA-256. A zero-sized sparse index tensor is a zero-byte file. The MoE fixture uses four real layer-0 rank-0 experts and FP32 kernel accumulation, with a BF16 activation boundary at the down input. The end-to-end AngelSpec reference uses the upstream BF16 layer boundaries, including its router output and SiLU gates. These are separate comparison points.

In the attention fixture PM, PL and PO hold unsunk, unnormalized context partials in [R,2,8,16,(512)] order. The value accumulator rounds tile probabilities to BF16 as r23b does. `merged` uses an FP64 reduction of the stored partials and block logits. `dense_ideal` includes all keys in one FP32 softmax. Natural-log scores use a scale of 1/sqrt(512). The six block keys share a single softmax with the context and one virtual zero-valued sink. In the correction fixture proposal step k uses physical slot k+1 and reads k+2 keys. Its two batch rows exercise context-present and context-absent reads. In the end-to-end fixtures layer_J_out is the post-FFN collapsed hidden state before the next norm, and corr_step_K_out is the hidden passed to the frozen BF16 target LM head.

## Reproduce on cachyos

With the supplied data paths, running these commands from the worktree root regenerates and verifies the fixtures. Repacking takes a new output directory. Point `DFLY2_TP2` at that directory to test either layout. For the independent model replay, set `ANGELSPEC_SOURCE` to a checkout at `9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee`.

```bash
cpu=(uv run --no-project --python 3.12 --with torch==2.15.0+cpu --with numpy --index https://download.pytorch.org/whl/cpu)
uv run --no-project --python 3.12 scripts/dfly2/inspect_checkpoint.py
"${cpu[@]}" python scripts/dfly2/dump_fixtures.py
uv run --no-project --python 3.12 scripts/dfly2/repack_dfly2.py --out "$DFLY2_TP2"
"${cpu[@]}" python -m unittest discover -s scripts/dfly2 -v
"${cpu[@]}" --with transformers==5.6.0 python scripts/dfly2/verify_angelspec.py --source "$ANGELSPEC_SOURCE"
```

The CPU oracle retains six-slot matrix and reduction shapes for the five serial decisions to reproduce trained BF16 intermediates. Its runtime includes repeated computation of masked future rows. Kernel timing requires the engine implementation. The five end-to-end fixtures use authentic release weights with deterministic synthetic target state. In `B2_L300`, the int64 index tensor has shape [3,2,512]. Each layer contains 300 valid IDs for stream 0 and 299 for stream 1, followed by 212 and 213 copies of `-1`, respectively.

The default rank file SHA-256 values on this checkpoint are `5ca6b0db07a18d2e861d256e9f66594d9f10339b7afcaa57458ad0cb8bdc1d2c` (rank 0) and `dde67e94ab76ce7f4f8efe8a750b4fc4629b8934d60ae62f3d68ab434d1cc187` (rank 1).
