# Calibrating the T=2 DSpark proposal head

This pipeline replays the r29 teacher from cached boundary-20 entries, freezes the complete three-stage DSpark drafter, and fits a rank-8 correction to its Markov head. Training uses 4,096 FP32 parameters (16 KiB). The native export replaces one 63.125 MiB FP16 table on each rank. Inference uses the existing allocations, graph and kernels.

## Run offline

Use the r29 MLX environment for collection and a CUDA PyTorch environment with Triton, NumPy, safetensors, Ninja and nvcc for replay/training. They can run sequentially on one machine. The collector uses the trainer's native checkpoint under `ckpt/step-*/loop`. Its loader verifies the stored loop SHA. The CUDA replay uses the Python kernels that TensorFold ported to Zig. It needs a GPU that can run the EXL3 kernels and hold both TP2 ranks, their shared target weights and scratch space. Use the EXL3 checkpoint's `config.json` and shards 1, 38 and 39 of 39. Those three contain all required globals and DSpark weights. The r29 MXFP4 teacher pack supplies a different set of weights.

The commands below assume the shell variables name local input directories and `WORK` names a new output directory. Set `TRAIN_ROWS` and `VAL_ROWS` to the respective r29 `rows.clean.jsonl` files. Run from this directory. The r29 trainer used for local integration was at `a4b6f83c`. The CUDA reference was at `af26d42b`. [MLX trainer](https://github.com/jasontitus/mlx-stq-trainer/tree/a4b6f83c62a5c49edf80dc323abf4db11513566d) · [TensorFold Python reference](https://github.com/bertholomus/TensorFold/tree/af26d42b1f618e9e653903a6c043448b52729c64)

```bash
for split in train val; do
    rows=$TRAIN_ROWS
    if [ "$split" = val ]; then rows=$VAL_ROWS; fi
    uv run --active --no-project python collect_mtp_t2.py \
        --trainer "$MLX_TRAINER" --pack "$TEACHER_PACK" --entries "$B20_ENTRIES" \
        --checkpoint "$R29_CHECKPOINT" --rows "$rows" --out "$WORK/teacher-$split"
done

# Switch to the CUDA PyTorch environment. Keep the rank-cache setting of any server out of replay.
for split in train val; do
    env -u TF_DS_RANK_CACHE uv run --active --no-project python replay_draft.py \
        --engine "$PY_TENSORFOLD" --model "$EXL3" \
        --teacher "$WORK/teacher-$split" --out "$WORK/replay-$split"
done

uv run --active --no-project python train_mtp_t2.py \
    --engine "$PY_TENSORFOLD" --stock "$EXL3" --train "$WORK/replay-train" \
    --val "$WORK/replay-val" --out "$WORK/fit" --device cuda
uv run --active --no-project python export_mtp_t2.py export \
    "$WORK/fit/best.safetensors" "$WORK/mtp-t2.safetensors"
uv run --active --no-project python export_mtp_t2.py verify \
    "$WORK/mtp-t2.safetensors" --sha256 "$EXPECTED_SHA256"
```

Use the digest printed by export for `EXPECTED_SHA256`. For an ablation, set `TF_DS_MTP_OVERRIDE=/absolute/path/mtp-t2.safetensors` on both ranks to the verified artifact. Unset the variable or set it to `0` for stock. This is a process-wide drafter setting. Use the recipe's existing `TF_DS_ABLATION_ID` for the artifact identity where rank agreement is enabled. The loader accepts exactly one FP16 tensor with the native name and dimensions and uploads it before the bias cache is filled. A bad path, key, shape or dtype fails the load.

### Data and measurements

- One teacher frame contains the final pass's pre-attention taps at L37/L38/L39 from positions `max(0,q−128)..q−1`, post-coda `h_final[5,4,5120]`, carried `pre_final[5,4]`, six consecutive trace IDs, and teacher top-k IDs, raw logits and full-vocabulary log normalizers at `q..q+4`. Slot zero conditions on token `q` and predicts token `q+1`. Standard OpenAI responses lack the three taps. Calling `capture` with an already loaded r29 model uses the same forward pass as the collector CLI.
- By default the collector takes at most four evenly spaced five-token blocks per supervised row. All five labels must be supervised. The skip count includes retention rows and rows too short or too heavily masked for a block. The row, prompt and task grouping checks keep duplicated contexts out of held-out results. The teacher follows recorded tokens. A logit at a supervised position and the actual recorded next token provide distinct soft and hard targets.
- Replay saves the two concatenated FP32 vocabulary halves from the frozen head. Each block costs 2.47 MiB in base logits. Every block checks full-vocabulary stock scores against the engine's TP2 Markov bias and all five recursive proposals against its actual picks. To check a separate Zig recording, pass `--zig-goldens DIR` with the same frame filenames containing `local_rank0` and `local_rank1` from `draft.Probe.local` for the identical token, positions, taps and weights. The limit is strict `max_abs_diff < 1e-3`.
- Training scores teacher-forced previous IDs with the full vocabulary. The loss is CE plus KL on the teacher top-k singleton bins and one bin for the remaining probability mass. The default assigns each term weight 0.5. CUDA uses the inference Markov dot with a straight-through gradient through the FP16 round. CPU provides a small-fixture reference. Stock and candidate validation both feed each predicted token back into the next slot. Best epoch maximizes mean matching prefix, breaking ties by held-out loss. Compare the reported stock and candidate before a hardware ablation.
- The MXFP4 teacher and the serving EXL3/TFQ3 target may produce different activations and logits. Held-out matching prefix measures agreement with logged continuations. First-slot teacher-greedy accuracy compares against the full-vocabulary T=2 argmax on the identical context. Acceptance, wall-clock speed, greedy/seeded output parity, prefix/spill behavior and available memory require matched target runs.

## Serving contract at d1e46251f

**Inputs and attention.** Each tap is the BF16-rounded FP32 mean over four mHC streams at the **input** to the named target layer. Concatenate the three vectors. Absorption computes `main_x = RMS(main_proj(taps), main_norm)`. Every stage applies its own `wkv`, weighted RMSNorm, adjacent-pair RoPE on the last 64 channels and E4M3 quantize/dequantize in groups of 32 with a power-of-two scale. The resulting BF16 key is also the value. RMSNorm uses FP32 mean square and epsilon `1e-20`. [Target tap sites](../../zig/src/families/dsv41/round.zig) · [Absorption and draft pass](../../zig/src/families/dsv41/draft.zig)

**Five queries, three stages.** Replicate the target embedding for `[pending,128799,128799,128799,128799]` into four streams and initialize carried pre-mix to `[1,0,0,0]`. For each attention/FFN sublayer, project the flattened 20,480-wide stream with the 24-row mixing matrix and divide by its RMS. Apply the three learned scales and base terms. The next pre is sigmoid + 1e-6, post is twice sigmoid, and the 4×4 combination uses row softmax + 1e-6 followed by column normalization and 19 alternating row/column normalizations (each denominator adds 1e-6). Collapse with the **incoming** pre, round to BF16, then apply the sublayer RMSNorm. After gathering rank partials, round their sum to BF16 and form stream k as `BF16(post[k] * sum + Σ_j comb[j,k] * h[j])`.

**Sublayers and output.** Queries are `RoPE(wq_b(RMS(wq_a(x),q_norm)))`. Every query sees the last 128 absorbed positions and **all five** block keys. Attention uses `q·k / sqrt(512)` plus a per-head attention sink with zero value. Inverse-rotate the result, project each group with its own `wo_a`, then project with `wo_b`. The FFN selects three of 128 routed experts by descending `sqrt(softplus(gate·x)) + bias` with lowest-index tie breaks. Weight selected experts by their unbiased scores normalized to sum to 1.5, plus the shared expert at weight 1. Each expert computes `w2(SiLU(min(w1(x),10)) * clamp(w3(x),−10,10))` with the engine's EXL3 rotations and partial sums. Collapse the final streams with the carried pre. The target's shared vocabulary head reads the result after the **drafter's** final RMSNorm. The confidence linear reads the pre-norm collapse concatenated with the previous token's Markov embedding. [Forward implementation](../../zig/src/families/dsv41/draft.zig) · [TP2 splitting](../../zig/src/families/dsv41/plan.zig)

**Markov step.** For previous proposal `t`, add `FP32(FP16(dot(W[v], FP16(E[t]))))` to the slot's FP32 base logit. The dot accumulates in FP32. Global argmax breaks ties toward the lowest vocabulary ID. The first 256 frequent previous-token bias rows are cached at load. The correction fits `W' = FP16(W + (W A) B)` with `A[256,8]` and `B[8,256]`. Validation and export use the same already-rounded matrix. [Markov kernels](../../zig/src/families/dsv41/tri_markov.zig) · [2D vocabulary quarters](../../zig/src/families/dsv41/draft2d.zig)

### Weights, sharding and training cost

Here `p=mtp.{0,1,2}`. Matrix shapes below use logical **output × input** dimensions. The audited EAQ EXL3 shards store each draft linear as I16 `.trellis[K/16,N/16,64]` (4 bpw), F16 `.suh[K]` and `.svh[N]`, and an I32 `.mul1` codebook tag. The served projection applies signed/scaled 128-wide Hadamard transforms around the trellis matrix. The shared target head uses 96 halfwords per tile (6 bpw). The loader consumes the planned trellis and two scale entries. The cached rank representation rearranges trellis tiles for the kernels. [Loader](../../zig/src/families/dsv41/weights.zig) · [Checkpoint slicing](../../zig/src/families/dsv41/checkpoint.zig)

| Tensor or prefix | Full shape and storage | TP2 |
|---|---|---|
| `embed.weight`, `head` | [129280,5120] BF16, EXL3 respectively | Embedding replicated, head 64640 output rows per rank |
| `mtp.0.main_proj`, `mtp.0.main_norm.weight` | [5120,15360] EXL3, [5120] BF16 | Replicated |
| `p.hc_{attn,ffn}_{fn,scale,base}` | [24,20480], [3], [24] F32 | Replicated |
| `p.{attn_norm,ffn_norm}.weight`, `p.attn.{q_norm,kv_norm}.weight` | [5120], [5120], [1280], [512] BF16 | Replicated |
| `p.attn.{wq_a,wkv,wq_b}` | [1280,5120], [512,5120], [32768,1280] EXL3 | First two replicated, 32 of 64 Q heads per rank |
| `p.attn.attn_sink`, `p.attn.wo_a.slice.{0..7}`, `p.attn.wo_b` | [64] F32, 8 × [1024,4096] EXL3, [5120,8192] EXL3 | 32 sinks, 4 groups, 4096 input columns per rank |
| `p.ffn.gate.{weight,bias}` | [128,5120] F16, [128] F16 widened to F32 | Replicated |
| `p.ffn.{experts.{0..127},shared_experts}.{w1,w3,w2}` | [2304,5120], [2304,5120], [5120,2304] EXL3 | 1152 intermediate channels per expert per rank |
| `mtp.2.norm.weight`, `mtp.2.confidence_head.proj.weight` | [5120] BF16, [1,5376] F16 | Replicated |
| `mtp.2.markov_head.{embed,head}.weight` | [129280,256] BF16 and F16 respectively | Both tables replicated, each rank scores its vocabulary half |

The 2D configuration keeps TP2 inside each pair for the three blocks and partitions Markov scoring into 128-column segments across four nodes. DSpark has no `eh_proj`, `enorm` or `hnorm` tensor at this revision. TFQ3/MXFP4 target expert formats and FP8 KV rounding are distinct from the draft weight format.

| Audited DSpark subset (all three stages) | Logical parameters | EXL3 checkpoint payload bytes |
|---|---:|---:|
| Dense projections, norms, mHC, router, main projection/norm and final norm | 463,452,130 | 245,711,644 |
| Three shared experts | 106,168,320 | 53,217,828 |
| Routed experts | 13,589,544,960 | 6,811,881,984 |
| Markov embedding and head | 66,191,360 | 132,382,720 |
| Confidence head | 5,376 | 10,752 |
| **Total** | **14,225,362,146** | **7,243,204,928** |

Counts omit target-shared tensors and the unused vision routing bias. Full dense/shared tuning would train 569,620,450 parameters (1,139,240,900 bytes at two bytes each before gradients or optimizer state). A rank-8 adapter on the main projection alone has 163,840 parameters and would require an EXL3 refit or a runtime side projection. The Markov correction costs 4,096 parameters and folds into an existing FP16 table with zero added inference operations. It can correct token-transition preferences. The effect of changing how the backbone consumes the T=2 taps remains a separate experiment.

## Checks

```bash
uv run --active --no-project python -m unittest -v test_mtp_t2.py
```

Set `MTP_TEST_TRAINER` to the r29 trainer checkout to exercise its real layer implementation with MLX CPU, NumPy and pytest. Set `MTP_TEST_ENGINE` to the Python reference checkout and `MTP_TEST_STOCK` to EXL3 shard 39 to run the stock and fitted full-vocabulary CUDA parity and export test. The RTX 2070 SUPER can run the Markov test with `TF_DS_TRITON_PDL=0`. Run the Zig host tests with `TF_DS_MTP_OVERRIDE` pointing to an exported artifact to check device upload and all 66,191,360 bytes read back.
