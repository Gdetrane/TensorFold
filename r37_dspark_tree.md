# DSpark multi-stream tree speculation (`dsv41`, r37 v3 and v4)

Opt-in (`TF_DS_TREE_SPEC=1`, **default OFF**) lossless single- and multi-stream (`conc=1..4`) tree speculative decoding for DeepSeek-V4.1-Flash (`T=1` & `T=2` looped core), reusing DSpark's single parallel block-diffusion forward pass (`base[0..S*5-1, V/2]`) with zero extra drafter forward passes, zero retraining, zero extra host syncs, and zero full-context KV copies.

## v4 joint MVT scheduler

Enable `TF_DS_TREE_SPEC=1 TF_DS_TREE_MVT=1 TF_DS_TREE_MAX_STREAMS=4` on both TP2 ranks. The default `TF_DS_TREE_MVT=0` preserves v3 word 9, wire frames, uniform budgets and the existing fatbin interface. A v4 run needs the matching `dsv41_tree_attn.fatbin`. Bits 52–61 of word 9 encode the marginal cost in units of 10 µs. Zero selects v3. Rank 0 still owns the `TF_DS_TREE_TEMP_ONLY` routing policy.

The optional `TF_DS_TREE_MVT_COSTS` takes one decimal integer, the incremental cost in **microseconds per verify row**, from 10 through 10230 in multiples of 10. Both ranks reject invalid active settings or a mode/cost mismatch. The default 3130 uses the measured low-row slope. The affine calibration is **C(R) = 34.34 + 3.13 (R − 1) ms**. Its intercept at one row comprises 30.14 ms of verify time, 3.50 ms of drafting, and 0.70 ms of tree overhead. Replay evaluation below uses the individual measured times.

One warp selects across streams. The graph retains up to `16 − S` candidates at each depth, subject to each stream's draft cap. A discarded node already has enough higher-priority competitors at that depth to fill its cap or the shared budget. Its descendants have no higher path probability. The first S query lanes compute the primary chains, including for streams whose tree has already stopped. The other lanes carry globally selected parents and their stream IDs. Padding uses a cached token. Query width is at most 16. The rank exchange and end-of-pass readback run at the same points as v3.

After the final depth, the warp merges the retained candidates in descending cumulative binary32 Markov probability. Equal scores prefer shallower nodes, then stream, parent selection order and child rank. Starting with S mandatory roots, it admits a candidate only while its parent is present, its stream has capacity, and `p × C(R) > E(R) × ΔC`. The branch limit also applies to the root. A stream may keep only its root. With the default cap another stream may keep eight drafts. Each stream's requested depth travels in the MVT pass frame and through the existing graph input upload. The maximum tree depth is five. The primary-chain fallback still produces every requested token.

The cross-products use unsigned integers. Every binary32 probability that can pass the supported cost range is at least 2⁻¹² and has an exact Q35 representation. Smaller probabilities fail the rate test for every allowed calibration. The sum and both products fit in 64 bits, so an exact tie stops. The staged wireproof refinement checks this comparison, its overflow bound, the descendant score bound and the constant-cost stopping inequality in addition to the five original claims.

Verification rows remain packed by prefix sum of the actual lengths. Each stream supplies its own Engram history, positions, attention ancestry mask and KV extent. Global packed indices address speculative staging. Commit scatters only the selected ancestry path and packs its taps by committed length. The keyed categorical or greedy target draw and membership walk are shared with v3.

### Full-frame replay

The trained head and embedding matched both SHA-256 digests in the replay manifest. Of 2,400 captured frames, 655 training and 76 validation frames have all five slots. At each S, 731 batches rotate a seeded permutation within each split, giving each frame equal weight at each stream position. Both compiled CUDA builders were compared against independent best-first trees for lengths, tokens, parents, depths, ranks, masks and probabilities. Admission and tree structure agreed in all 5,848 batch-policy cases. The probability tolerance was 2 × 10⁻⁶.

Rates below divide committed tokens by the measured forward-time LUT plus 4.20 ms per batch. For R from 1 through 16 the forward times in ms are `30.14, 33.27, 37.56, 42.41, 43.65, 46.92, 51.40, 55.89, 57.75, 61.48, 65.35, 65.22, 70.40, 71.70, 75.41, 78.08`. Greedy uses the recorded teacher path. At T=0.7 the interval bounds full-softmax expected commits using the captured top-64 logits and T=1 normalizer along that path. An unobserved branch can commit between its root and its longest remaining path. The intervals quantify uncertainty from missing target conditionals under a fixed timing model.

| S | Mean rows v3 → MVT | Greedy tok/s v3 → MVT | Greedy gain | T=0.7 gain interval |
|---:|---:|---:|---:|---:|
| 1 | 6.64 → 6.03 | 103.88 → 106.74 | +2.76% | +2.05% to +3.46% |
| 2 | 13.05 → 10.56 | 151.92 → 154.70 | +1.83% | +3.03% to +3.77% |
| 3 | 14.93 → 14.43 | 183.40 → 183.54 | +0.07% | +2.66% to +2.80% |
| 4 | 15.98 → 15.76 | 191.57 → 192.42 | +0.45% | +3.57% to +3.62% |

The discovery checker prints fixed gains of 16.73%, 27.23%, 15.65% and 12.25%. At S=4 this replay's v3 greedy baseline is 191.57 tok/s. Even perfect target agreement is bounded by `max_R min(R, 6S) / C_measured(R)`, or 194.46 tok/s, a maximum gain of 1.51%. The full-frame filter conditions on unusually long successful drafts. A live mixed-workload comparison is needed to evaluate recovery of the original concurrency-four regression.

### Local reproduction

Use Zig 0.17.0, nvcc, the existing CUDA test environment with PyTorch and Triton, and the stock offline Python kernel module. The replay weights directory is read-only. `OUT` is a local scratch directory. `UV_PY` selects the installed GPU test interpreter.

```bash
CUDA_VISIBLE_DEVICES="" zig build test --summary all
zig fmt --check zig/src/families/dsv41/{tree_spec,tree_gpu,draft,model,lanes,round}.zig
for arch in 75 121; do
  nvcc -O3 -arch=sm_"$arch" -Xptxas=-v -cubin zig/kernels/cuda/dsv41_tree_attn.cu -o "$OUT/tree$arch.cubin"
done
cuobjdump -sass "$OUT/tree121.cubin" > "$OUT/tree121.sass"
suite=(zig/src/families/dsv41/tree_cuda_test.py "$OUT/tree75.cubin" "$STOCK_KERNELS")
uv run --offline --no-project --python "$UV_PY" python -B "${suite[@]}"
uv run --offline --no-project --python "$UV_PY" python -B "${suite[@]}" --replay "$REPLAY" --weights "$MODEL"
uv run --offline --no-project --python "$UV_PY" compute-sanitizer --error-exitcode 86 --tool memcheck "$UV_PY" -B "${suite[@]}"
uv run --offline --no-project --python "$UV_PY" compute-sanitizer --error-exitcode 86 --tool racecheck --kernel-name kns=tf_tree_ --kernel-name kns=_index_score --kernel-name kns=_sparse_attn "$UV_PY" -B "${suite[@]}"
zig build -Dtarget=aarch64-linux-gnu.2.39 -Doptimize=ReleaseFast -Dnvcc=/opt/cuda/bin/nvcc -Dsm=121 --prefix "$OUT/stage"
zig build dsv41-tree-fatbin -Dtarget=aarch64-linux-gnu.2.39 -Doptimize=ReleaseFast -Dtree-nvcc=/opt/cuda/bin/nvcc --prefix "$OUT/stage"
```

All 13 sm_121 entry points use zero stack and zero spill loads/stores. SASS contains zero local loads/stores and zero FP64 arithmetic. The new `mvt_init` and `mvt_step` use 16 and 38 registers, respectively. The step uses 1 KiB of shared memory and launches a single warp for the whole batch. CUDA SDK static occupancy for a saturated grid of this block shape is 24 resident warps/SM (50%). The staged compiler and occupancy reports cover each kernel.

## Feature Flags (All Default OFF -> 100% Invariant When Unset/`0`)
- `TF_DS_TREE_SPEC=1`: master enable (default `0`; disabled handshake words are 100% identical to `1dd47715f`).
- `TF_DS_TREE_TAU=0.15`: cumulative Markov softmax probability threshold $P_{\text{cum}}(v) \ge \tau \in (0, 1)$.
- `TF_DS_TREE_MAX_DRAFT=8`: max draft nodes $B \in [1, 15]$ per stream (auto-clamped at concurrency $S$ to $B_S = \min(B, \lfloor 16/S \rfloor - 1)$ so $R = \sum_s (1 + B_s) \le 16$).
- `TF_DS_TREE_MAX_BRANCH=3`: max children expanded per internal node (root evaluates top-4).
- `TF_DS_TREE_TEMP_ONLY=1`: optional sampled-only gate (default `0`; when `1`, greedy requests `temperature <= 0` stay on exact stock linear decode while sampled requests `temperature > 0` use the adaptive tree).
- `TF_DS_TREE_MAX_STREAMS=1`: max concurrent streams eligible for batched tree speculation (`1..4`, default `1`). Encoded in startup Word 9 bits `48..51` as `max_streams - 1` (`0` when default `1`, preserving v2 Word 9 bit-for-bit; TP2 ranks fail closed with `TreeConfigMismatch` if unequal).
- `TF_DS_TREE_FATBIN=<path>`: optional override path for `dsv41_tree_attn.fatbin` (defaults to `<kit_dir>/dsv41_tree_attn.fatbin`).

## Offline Sensitivity & Multi-Stream Calibration (`2,331` Live GB10 `T=2` Frames)
Evaluated against the measured live GB10 `T=2` `forward_ms(R)` curve (`+3.13 ms/row` slope across `R=2..16`) + `3.50 ms` draft + `0.70 ms` v2 tree overhead:
- **`conc=1`:** Under the real `+3.13 ms/row` slope, `B=6, tau=0.15–0.20, max_branch=2/3` stays inside `dense3.small1` (`R <= 7`) and dominates `B=8..12`:
  - `B=6, tau=0.15, mb=2`: `E[R]=5.72`, `50.87 ms`, greedy `+3.78%` vs linear `K=5`, `temp=0.7` slot-0 coverage `83.6%` vs `74.2%`, est `temp=0.7` `+12.92%`.
  - `B=6, tau=0.20, mb=2`: `E[R]=5.13`, `48.83 ms`, greedy `+5.47%`, est `temp=0.7` `+12.64%`.
- **`conc=2..4` (`TF_DS_TREE_MAX_STREAMS=2..4`):**
  - `conc=2` (`B_s=5, tau=0.15–0.20`, `E[R]=9.90–10.77`): greedy `+5.09%..+6.82%`, est `temp=0.7` **`+13.46%..+13.65%`** vs linear `K=5`.
  - `conc=3` (`B_s=4, tau=0.20`, `E[R]=13.25`): greedy `+2.95%`, est `temp=0.7` **`+8.60%`** vs linear `K=3`.
  - `conc=4` (`B_s=3, tau=0.20`, `E[R]=15.00`): greedy `+2.72%`, est `temp=0.7` **`+7.29%`** vs linear `K=3`.

## Architecture (`r37` v2 Zero-Sync -> v3 Multi-Stream `S=1..4`)
1. **Multi-Stream Zero-Sync On-GPU Tree Builder (`dsv41_tree_attn.cu`, `draft.zig`, `tree_gpu.zig`):**
   - `TreeBuildWork` packs `batch_tokens[16]` at offset 0 (direct input to `tri_markov._bias` with `W_tot = S * w_per <= 16`) followed by `TreeBuildState states[4]`.
   - `Drafter.passTrees` runs all `S = 1..max_streams` streams inside a single CUDA-graph-captured `PassGraphs.Key.tree_pass` (`grid=(S,1,1)` for `tf_tree_build_init`/`tf_tree_build_step`, `(n_tiles, W_tot, 1)` for `tf_tree_markov_tiles_batch`), emitting `S` `PackedOut` trees (`216 B` each) + exact primary chains in `dr.out` + `conf_kernel` in one host sync.
2. **Compacted Private Staging & Zero-Copy Multi-Stream Attention (`dsv41_tree_attn.cu`, `tree_gpu.zig`, `round.zig`):**
   - Each packed tree row `r` (`0..R-1 < 16`) stages its window KV at `wslot[r] = r` (global packed index), eliminating cross-stream `q0 % 144` collisions and shrinking `s.rings[li]`/`s.extra[li]` by 9x (`R_cap` rows instead of `144`).
   - `TreeRow` (`32 B`) carries per-row `(q0, row0, slot_base, extent_base, parent)` and `TreeLeaves` (`224 B`) packs per-stream leaf ranges (`grid=(window + max_depth + 1, max_streams, 1)` with early exit for `blockIdx.y >= num_streams`), keeping CUDA graph shapes invariant.
   - Stock `_index_score`, `_index_score_cand`, `_sparse_attn_part`, and `_sparse_attn_merge_rot2` run directly on live KV caches across all `S` streams; only active tail nodes (`<= 6/row`) are scored/folded via `tf_tree_index_tail*`, `tf_tree_filter_picks`, and `tf_tree_attn_tail_comp`.
3. **Atomic Multi-Stream Commit & Wire Protocol (`lanes.zig`, `model.zig`, `tree_gpu.zig`):**
   - `Model` holds per-slot `proposals[max_streams]` and `retained_bases[max_streams]`.
   - One `tf_tree_commit` launch commits all `S` streams' winning paths (`Ring`, `Raw`, `Compressed1`, `Compressed2`, and contiguous `Taps` via cumulative `tap_offset`), piped directly into one batched `dr.absorbMany` with zero extra host syncs.
   - Wire frames `.tree_verify` (14), `.tree_commit` (15), `.tree_pass` (16), and fused `.tree_commit_pass` (17) carry `1..max_streams` batches with fail-closed bounds/duplicate-slot checks; mixed batches or `sum(len) > r_cap` transition rounds fall back cleanly to linear `verifyGroup`.

## Verification (`cachyos` Tier 0)
- **`sm_121` `ptxas -v` + SASS:** all 11 kernels compile with **`0 B` stack, `0` spill stores/loads, `24–40` regs, `0` `LDL`/`STL`, `0` FP64**.
- **`sm_75` CUDA parity (`tree_cuda_test.py`):** 10 GPU tree-builder configs (`S=1..4`, exact match vs best-first reference + bit-exact `dr_out`), 11 zero-copy indexer modes (`S=1..4`, `max_err = 4.88e-4`), and 48 zero-copy attention+pairs+commit cases (`S=1..4`, `max_abs = 0.001503` vs BF16 floor `0.000976`, `TP2 LSE err = 8.76e-8`).
- **`compute-sanitizer` (`sm_75`, all 11 kernels, `S=1,2,4`):** `memcheck` **`0 errors`**, `racecheck` **`0 hazards (0 errors, 0 warnings)`**.
- **Host tests & AArch64 cross-build:** `zig fmt --check`, `CUDA_VISIBLE_DEVICES="" zig build test` (`683/691` passed, `8` skipped), and `aarch64-linux-gnu.2.39` `ReleaseFast` (`-Dnvcc=/opt/cuda/bin/nvcc -Dsm=121`) clean.
