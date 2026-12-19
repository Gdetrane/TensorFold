# `r37` v3 Multi-Stream Zero-Sync Adaptive-Width DSpark Markov Tree Speculation (`dsv41`)

Opt-in (`TF_DS_TREE_SPEC=1`, **default OFF**) lossless single- and multi-stream (`conc=1..4`) tree speculative decoding for DeepSeek-V4.1-Flash (`T=1` & `T=2` looped core), reusing DSpark's single parallel block-diffusion forward pass (`base[0..S*5-1, V/2]`) with zero extra drafter forward passes, zero retraining, zero extra host syncs, and zero full-context KV copies.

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

## Verification (Local CUDA Dev Host)
- **`sm_121` `ptxas -v` + SASS:** all 11 kernels compile with **`0 B` stack, `0` spill stores/loads, `24–40` regs, `0` `LDL`/`STL`, `0` FP64**.
- **`sm_75` CUDA parity (`tree_cuda_test.py`):** 10 GPU tree-builder configs (`S=1..4`, exact match vs best-first reference + bit-exact `dr_out`), 11 zero-copy indexer modes (`S=1..4`, `max_err = 4.88e-4`), and 48 zero-copy attention+pairs+commit cases (`S=1..4`, `max_abs = 0.001503` vs BF16 floor `0.000976`, `TP2 LSE err = 8.76e-8`).
- **`compute-sanitizer` (`sm_75`, all 11 kernels, `S=1,2,4`):** `memcheck` **`0 errors`**, `racecheck` **`0 hazards (0 errors, 0 warnings)`**.
- **Host tests & AArch64 cross-build:** `zig fmt --check`, `CUDA_VISIBLE_DEVICES="" zig build test` (`683/691` passed, `8` skipped), and `aarch64-linux-gnu.2.39` `ReleaseFast` (`-Dnvcc=/opt/cuda/bin/nvcc -Dsm=121`) clean.
