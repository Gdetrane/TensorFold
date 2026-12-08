# `r37` Adaptive-Width DSpark Markov Tree Speculation (`dsv41`)

Opt-in (`TF_DS_TREE_SPEC=1`, **default OFF**) lossless tree speculative decoding for DeepSeek-V4.1-Flash (`T=1` & `T=2` looped core), reusing DSpark's single parallel block-diffusion forward pass (`base[0..4, V/2]`) with zero extra drafter forward passes and zero retraining.

## Feature Flags (All Default OFF -> 100% Invariant When Unset/`0`)
- `TF_DS_TREE_SPEC=1`: master enable (default `0`; disabled handshake words are 100% identical to `1dd47715f`).
- `TF_DS_TREE_TAU=0.15`: cumulative Markov softmax probability threshold $P_{\text{cum}}(v) \ge \tau \in (0, 1)$.
- `TF_DS_TREE_MAX_DRAFT=8`: max draft nodes $B \in [1, 15]$ ($R = 1 + B \le 16$ total verify rows).
- `TF_DS_TREE_MAX_BRANCH=3`: max children expanded per internal node (root evaluates top-4).
- `TF_DS_TREE_FATBIN=<path>`: optional override path for `dsv41_tree_attn.fatbin` (defaults to `<kit_dir>/dsv41_tree_attn.fatbin`).

## Architecture
- **Dynamic Frontier Builder (`tree_spec.zig`, `draft.zig`):** `tf_tree_markov_tiles` + `tf_tree_markov_rank` reduce each TP2 rank's half-vocab `base + markov_bias(prev)` to exact Top-4 `(val, id)` + `(maximum, mass)` (`48 B` all-gather; `TP2 LSE error = 6.81e-9`), then greedy best-first expansion builds a topological tree up to `B` nodes ($P_{\text{cum}} \ge \tau$, max depth `5`, `max_commit = 6`).
- **Bit-Exact Attention & Private Staging (`dsv41_tree_attn.cu`, `tree_gpu.zig`, `round.zig`):** All speculative ring/raw/compressed/indexer/extra-loop-ring writes land in private per-node staging buffers. `tf_tree_window`, `tf_tree_pairs`, and `tf_tree_packed` materialize each query's exact ancestor view for the unmodified stock `_sparse_attn_part` + `rot` merge. Engram hashes exact ancestor n-grams (`tree.suffix`).
- **Lossless Verification & Atomic Commit (`lanes.zig`, `tf_tree_commit`):** Single-stream (`active_streams == 1`, no linear suffix proposer) rounds walk the stock keyed sampler draws (`temp == 0` bit-identical greedy; `temp > 0` exact target distribution), then `tf_tree_commit` atomically compacts the `1..6` accepted path rows into live ring/raw/comp1/comp2/extra-loop-ring/taps planes before `absorbMany`. Multi-stream rounds (`conc > 1`) automatically fall back to linear chains.

## Verification (`cachyos` Tier 0)
- **`sm_121` `ptxas -v` + SASS:** all 6 kernels (`tf_tree_window`, `tf_tree_markov_tiles`, `tf_tree_markov_rank`, `tf_tree_pairs`, `tf_tree_packed`, `tf_tree_commit`) compile with **`0 B` stack, `0` spills, `22–38` regs, `0` `LDL`/`STL`**.
- **`sm_75` 32-case CUDA parity (`tree_cuda_test.py`):** **bit-for-bit identical (`torch.equal`)** vs serial stock Triton `_sparse_attn_part` + `rot` merge + `tf_tree_pairs` + `tf_tree_commit` across linear/branching/wrap-around/`ratio=1,2`/`bank=0,1` cases (`max_abs = 0.001356` vs BF16 floor `0.0009765`, `TP2 LSE error = 6.81e-9`).
- **2,331-frame real live Spark `T=2` replay (`tree_replay.py`):** exact 4-decimal match vs `dspark_adaptive_tree_eval.json` (`tau=0.15, B=8`: `E[R] = 5.842 / 6.134`, `E[tok/rd] = 3.4469 (+13.2%) / 3.5700 (+14.4%)`; `tau=0.12, B=11`: `E[R] = 6.663 / 7.039`, `E[tok/rd] = 3.5421 (+16.4%) / 3.6832 (+18.0%)`).
- **Host tests & AArch64 cross-build:** `zig build test` (`25/25` steps, `418/425` pass, `7` skipped, `0` failures) and `aarch64-linux-gnu.2.39` `ReleaseFast` (`install native dsv41-tree-fatbin`) clean.

## Suggested `Tier 2a` GB10 Ablation Flags
- **Arm 0 (Control):** `TF_DS_TREE_SPEC=0` (bit-identical to live `r33c+r34`).
- **Arm 1 (`tau=0.15, B=8`):** `TF_DS_TREE_SPEC=1 TF_DS_TREE_TAU=0.15 TF_DS_TREE_MAX_DRAFT=8 TF_DS_TREE_MAX_BRANCH=3 TF_DS_TREE_FATBIN=<path>/dsv41_tree_attn.fatbin`.
- **Arm 2 (`tau=0.12, B=11`):** `TF_DS_TREE_SPEC=1 TF_DS_TREE_TAU=0.12 TF_DS_TREE_MAX_DRAFT=11 TF_DS_TREE_MAX_BRANCH=3 TF_DS_TREE_FATBIN=<path>/dsv41_tree_attn.fatbin`.
