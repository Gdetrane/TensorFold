# `r37` v2 Zero-Sync Adaptive-Width DSpark Markov Tree Speculation (`dsv41`)

Opt-in (`TF_DS_TREE_SPEC=1`, **default OFF**) lossless tree speculative decoding for DeepSeek-V4.1-Flash (`T=1` & `T=2` looped core), reusing DSpark's single parallel block-diffusion forward pass (`base[0..4, V/2]`) with zero extra drafter forward passes, zero retraining, zero extra host syncs, and zero full-context KV copies.

## Feature Flags (All Default OFF -> 100% Invariant When Unset/`0`)
- `TF_DS_TREE_SPEC=1`: master enable (default `0`; disabled handshake words are 100% identical to `1dd47715f`).
- `TF_DS_TREE_TAU=0.15`: cumulative Markov softmax probability threshold $P_{\text{cum}}(v) \ge \tau \in (0, 1)$.
- `TF_DS_TREE_MAX_DRAFT=8`: max draft nodes $B \in [1, 15]$ ($R = 1 + B \le 16$ total verify rows).
- `TF_DS_TREE_MAX_BRANCH=3`: max children expanded per internal node (root evaluates top-4).
- `TF_DS_TREE_TEMP_ONLY=1`: optional sampled-only gate (default `0`; when `1`, greedy requests `temperature <= 0` stay on exact stock linear decode while sampled requests `temperature > 0` use the adaptive tree).
- `TF_DS_TREE_FATBIN=<path>`: optional override path for `dsv41_tree_attn.fatbin` (defaults to `<kit_dir>/dsv41_tree_attn.fatbin`).

## Root-Cause Audit of `r37` v1's `+14.5–19.4 ms/rd` & v2 Eliminations
1. **`copy_exact = true` forced on tree rounds (`model.zig:1982`, `+5.5–8.0 ms/rd` -> `0.0 ms/rd`):**
   v1 set `m.eng.copy_exact = true` and `loop_state.scratch.copy_exact = true` for `rows.tree != null`, which disabled `TF_DS_DENSE_V4` (`exl3_dense3.zig:11`), split every `mhc_dec` mix into 4-row chunks with extra D2D copies + `joinSide` barriers (`round.zig:1988`), disabled HC-stream tiling in `loop.zig`, and chunked `tfq3` DW. Decode kernels for `R <= 16` (`dense_v4` `small1/2`, `mhc_dec`, `router_narrow`, `tfq3_dw`) are already row-invariant (identical to live prod `R=5..6`). Removed `rows.tree != null` from `exact_rows`.
2. **Full-context `tf_tree_packed` indexer copies (`round.zig:1002`, `+1.5–4.0 ms/rd` -> `~0.05 ms/rd`):**
   v1 copied `R * nb` FP4 index keys+scales (`65–260 MB/rd` across 11–13 index visits, scaling linearly with context length) and allocated up to `160 MB` VRAM per rank. v2 runs unmodified stock `_index_score` / `_index_score_cand` directly on live `cs.idx_codes`/`cs.idx_scales` with `vis = q0 / ratio`, then patches only the `<= 6` tree tail groups via `tf_tree_index_tail` / `tf_tree_index_tail_cand` (handling FP32 `candidate_source`, int64 `indexKeys`, `HAS_CAND`, `HAS_TMAX`, `DEAD_PAD` 64-tile boundaries, and `cblk`).
3. **Per-layer `tf_tree_packed` compressed pick copies (`round.zig:1061`, `+1.5–2.2 ms/rd` -> `~0.25 ms/rd`):**
   v1 scatter-copied `R * 512` FP4 KV rows (`144 MB/rd` across 54 visits). v2 masks the `<= 6` tail picks in-place via `tf_tree_filter_picks`, runs stock `_sparse_attn_part` directly on live `cs.comp_codes`/`cs.comp_scales`, folds the `<= 6` staged tree FP4 keys into split 0 of `(PM, PL, PO)` via `tf_tree_attn_tail_comp`, and runs unmodified stock `_sparse_attn_merge_rot2`.
4. **Per-row `tf_tree_window` ring copies (`round.zig:1069`, `+0.8–1.2 ms/rd` -> `~0.20 ms/rd`):**
   v1 launched `(128, R)` = up to `1,152` CTAs/layer copying `R * 128` BF16 rows. v2 deduplicates tree rows onto their root-to-leaf paths (`assignLeaves`, typically `1..3` leaves vs `R=6..12`) and uses `tf_tree_window_leaves` (`134` CTAs/layer) to read each live history row once from L2 and broadcast to `num_leaves` 144-row views.
5. **Sequential `TreeProvider.expand` + duplicate 5-step linear Markov (`draft.zig:216`, `+3.5–5.0 ms/rd` -> `~0.15 ms/rd`):**
   v1 ran 5 linear Markov steps inside `Drafter.pass`, then ran 6–8 MORE sequential `H2D -> _bias (33 MB/call) -> tiles -> rank -> gatherF32 -> D2H -> synchronize()` round trips in `TreeProvider.expand`. v2 replaces the 5-step linear Markov loop inside CUDA-graph-captured `Drafter.passTree` with a 5-level on-GPU batched tree builder (`tf_tree_build_init`, `tf_tree_markov_tiles_batch`, `tf_tree_markov_rank_batch`, `tf_tree_build_step`): 5 `_bias` launches (batching all active depth nodes per read of `markov_head`), 5 RDMA `gatherF32`, **0 extra host syncs**, while simultaneously writing `dr.out` + running `conf_kernel` for exact linear fallback if a second stream arrives.
6. **Extra commit sync & wire round trip (`lanes.zig:129, 1605`, `+0.4–0.8 ms/rd` -> `~0.05 ms/rd`):**
   Removed the unnecessary `m.stream.synchronize()` in `TreeRound.commit` (all ops stay stream-ordered on `m.eng.s`) and fused `.tree_commit` + `.tree_pass` into `.tree_commit_pass` so the hot loop uses 2 wire frames and 2 host syncs per round (identical to stock linear decode).

## Architecture
- **Zero-Sync On-GPU Tree Builder (`dsv41_tree_attn.cu`, `draft.zig`, `tree_gpu.zig`):** Level-synchronous batched expansion across depths `0..steps-1` inside `PassGraphs.Key.tree_pass` produces mathematically identical trees to greedy best-first `tree_spec.build` (since `P_cum` is monotonic along every root-to-leaf path and keeping top `max_draft` per depth is lossless), returning `PackedOut` (`216 B`) + exact linear `dr.drafts`/`dr.confs` in one sync.
- **Zero-Copy Attention & Private Staging (`dsv41_tree_attn.cu`, `tree_gpu.zig`, `round.zig`, `tri_attn.zig`):** Live `cs.idx_codes` and `cs.comp_codes` are read directly in-place by stock Triton kernels; only active tree nodes (`<= 6` tail keys) are scored/folded from private staging buffers. `tf_tree_pairs` and `tf_tree_commit` preserve exact ratio-2 pairing and atomic path compaction.
- **Lossless Verification (`lanes.zig`, `tree_spec.zig`):** Identical stock keyed sampler walk (`temp == 0` greedy; `temp > 0` exact target distribution); multi-stream rounds (`conc > 1`) automatically fall back to linear chains using the exact `dr.drafts`/`dr.confs` emitted by `passTree`.

## Verification (`cachyos` Tier 0)
- **`sm_121` `ptxas -v` + SASS:** all 11 kernels (`tf_tree_window_leaves`, `tf_tree_index_tail`, `tf_tree_index_tail_cand`, `tf_tree_filter_picks`, `tf_tree_attn_tail_comp`, `tf_tree_build_init`, `tf_tree_markov_tiles_batch`, `tf_tree_markov_rank_batch`, `tf_tree_build_step`, `tf_tree_pairs`, `tf_tree_commit`) compile with **`0 B` stack, `0` spill stores/loads, `16–40` regs, `0` `LDL`/`STL`, `0` FP64**.
- **`sm_75` CUDA parity (`tree_cuda_test.py`):** 5 GPU tree-builder configs (exact match vs best-first reference + bit-exact linear fallback `dr_out`), 7 zero-copy indexer modes (FP32, int64 keys, `HAS_CAND`, `HAS_TMAX`, `DEAD_PAD` at 64-tile boundaries, `cblk` at `nb=32768`; `max_err = 2.44e-4`), and 32 zero-copy attention cases (`max_abs = 0.001338` vs BF16 floor `0.000976`, `TP2 LSE err = 8.05e-8`).
- **Host tests & AArch64 cross-build:** `zig build test` and `aarch64-linux-gnu.2.39` `ReleaseFast` (`install native dsv41-tree-fatbin`) clean.
