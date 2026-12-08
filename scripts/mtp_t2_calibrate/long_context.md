# DSpark long-context Tier 0 results

## Drafter window

Set `TF_DS_DRAFT_WINDOW` on both ranks. Unset or `0` selects the checkpoint's 128-key sparse AOT path. `128` selects the new CUDA implementation as a same-width control. `256`, `512` and `1024` select its wider windows. Ranks check the setting before allocating the pool. Training provenance is unavailable. The release configuration and reference inference both specify 128.

The drafter has three BF16 KV planes, one per stage. Keys and values share the same 512 coordinates. The tap projections of layers 37–39, block keys, query projection and inverse output rotation use the absolute-position plain RoPE table (64 rotated coordinates, theta 10,000). Theta 160,000 belongs to compressed target attention. The learned per-head sink contributes a softmax denominator term with zero value.

The stock pick list contains all five same-stream block rows. The recent history is addressed separately through `WSRC`. `pick_pad=16` pads only the block list for the one-split path above 16 query rows. Triton's `WIN` and `NBLK` are compiled into the kit. The opt-in kernel reads up to W materialized history rows followed by the same five block keys. It uses FP32 dot products and softmax with a BF16 output. The stock tensor-core path rounds intermediate probabilities to BF16, which motivates the native 128 control.

Both kinds of absorption retain absolute positions. Prompt projection uses tiles of at most 128 rows with its existing scratch. The target's bounded decoder can materialize only the prompt's final 128 decoder taps. A wider draft window then fills during decode. A full or wider recurrent replay can supply more prompt taps immediately. Reused slots reset their valid range. Paused fills retain theirs. Rejected verify rows can occupy slack, and the next pass reads strictly below the committed pending position. Pass graphs belong to one model and immutable pool. Positions, slot bases and available counts are restaged on every replay.

Pinned prompt tokens and copy-anchor picks need their projected keys. Bounded prefill and snapshot restoration can both omit those taps. The target's compressed index selects a different representation. This prototype exposes only sliding history.

## GB10 projection per rank

For four slots the pool occupies `4 × (W + slack) × 512 × 2 × 3` bytes. A stage shares each ring across five query rows per stream and 32 heads per TP rank. The bandwidth columns below give the modeled **KV read component only** at 273 GB/s for x4. The first assumes one cold fetch per distinct history row per stage. The second charges both passes of every row/head to DRAM. Actual cache residency and L2 bandwidth under competing model weights are unmeasured.

| W | Pool MiB, slack 16 | Pool MiB, copy slack 48 | x4 unique fetch, ms | x4 all reads miss, ms | x4 QK + PV, GFLOP/pass |
|---:|---:|---:|---:|---:|---:|
| 128 | 1.6875 | 2.0625 | 0.0058 | 1.8437 | 0.5230 |
| 256 | 3.1875 | 3.5625 | 0.0115 | 3.6873 | 1.0263 |
| 512 | 6.1875 | 6.5625 | 0.0230 | 7.3746 | 2.0329 |
| 1024 | 12.1875 | 12.5625 | 0.0461 | 14.7492 | 4.0462 |

Divide the last three columns by four for x1. The FLOP count is `4 × streams × 5 × 32 × 512 × (W+5) × 3`. All four-slot pools fit within 24 MiB in isolation. Their wider settings exceed the RTX's 4 MiB L2. Each stage launches 160 CTAs at x1 or 640 at x4. At 40 registers/thread, 256 threads/CTA, 65,536 registers and 48 warps/SM, the estimated ceiling is six CTAs/SM or 100% theoretical warp occupancy. The x1 grid supplies 3.33 CTAs/SM across 48 SMs, and x4 takes at least three waves at that ceiling. For W=512 at x4, fetching the unique keys once and missing L2 on 1% of the remaining KV reads models 0.097 ms of DRAM service across three stages. At a 10% miss rate it costs 0.758 ms. At the replay's x1 k=3 rate, an added 0.5 ms would require about 0.031 more committed tokens per round to break even.

## r34 and copy drafting

The effective depth is chosen for a whole verification window in `lanes.zig:roundWins`. It counts committed emitted tokens and scans for the configured close token. One eligible deep stream keeps other deep-request streams in that batch at T=2. A threshold crossing or close inside a speculative grant takes effect at the next window. On re-entry to T=2, `verifyLoop` seeds dirty extra **target** SWA banks from pass zero. The effective loop tuple goes over the wire and the target graph key includes depth and CD mode. The drafter uses the final-pass taps for looped layers and the downstream taps once. Eager absorption precedes acceptance; absolute addressing handles the rejected suffix. Its history therefore legitimately mixes taps produced at different depths until the earlier rows age out. The audit found no DSpark graph-depth alias. Acceptance at a transition remains unmeasured.

`core/draft_depth.zig` serves Nemotron. DSV4.1 stages logits from `tf_dspark_conf_kernel`, multiplies their conditional sigmoids into prefix survival probabilities and passes those to the lane allocator. `TF_DS_T25_DRAFT_CAL` can already scale those chances by realized acceptance. The lane initializes its cost curve from its configured default loop depth; r34's per-batch effective depth is chosen later.

Indexed solo copy already probes committed token suffixes or a supplied prediction, defers DSpark on a hit, verifies through the first disagreement, and absorbs the verified taps on both ranks. A second active stream, forced window or image bypasses indexed copy. The Dec 4 r30 production record for the 60.22% dsh run explicitly enables `TF_DS_COPY_ROWS=48` and `TF_DS_COPY_PREDICTION=1`; the recorded match length is eight. The local r33b/r34 speed receipt contains benchmark results without the process environment or copy-hit counts. It cannot confirm those flags on that later process or quantify incremental copy opportunities.

## Replay of 2,400 captured T=2 anchors

`replay_depth.py` reproduces the stock autoregressive proposals using the two digest-checked Markov tables and captured pre-Markov logits. All 9,374 recorded proposal IDs match. There are 7,357 valid target slots, 27 sessions and absolute anchor positions 8–391. The logs preserve post-RMSNorm `xn`, while the confidence kernel reads pre-norm `xc`. The online confidence logits, longer-window taps and the 1,024-token transition are absent.

One modeled continuing round emits one correction/bonus plus the length of the matching prefix. A known mismatch settles every deeper depth. An all-matching short grant leaves its unseen tail censored. The output includes all-frame bounds and a common exact cohort of 2,341 anchors. Comparing fixed anchors does not regenerate subsequent rounds, EOS, copy hits, or adaptive-depth transitions. At x4 the model packs four identical-width copies of an anchor and charges one shared pass. There are only three held-out sessions. This is a homogeneous concurrency projection.

The table uses the **272 fully identified held-out anchors**, the engine's `r28_t2_round_ms` curve (R2–6 measured, larger widths extrapolated at 4.1 ms/row), and a 5 ms DSpark pass. Wasted rows count granted draft rows beyond the matching prefix, per logical stream. R=14 extrapolates to 82.3 ms against the recorded 81.9 ms point.

| k | x1 tok/s | x4 aggregate tok/s | Wasted rows |
|---:|---:|---:|---:|
| 1 | 48.2909 | 113.9882 | 58 |
| 2 | 57.5681 | **119.3575** | 174 |
| 3 | **61.6566** | 115.9532 | 335 |
| 4 | 60.4721 | 108.9471 | 531 |
| 5 | 59.6330 | 101.3250 | 748 |

At x4, k=4 and 5 require 20 and 24 verify rows, above the default 16-row budget. The training split selected **k=3 at x1** and **k=2 at x4**. Against fixed k=5 at x1 and fixed k=3 at x4, held-out gains are 2.0236 and 3.4043 modeled tok/s, saving 413 and 161 wasted rows. At 4–6 ms/pass the selected rates span 60.3133–63.0611 and 117.8674–120.8857 tok/s respectively. These comparisons have no deployed-allocator control.

The rolling policy updates a per-session decayed hit/trial count using only visible decisions, always grants the first draft, and retains deeper j while p^j ≥ tau. The training-selected thresholds (0.3 x1, 0.5 x4) produce **60.4926 and 115.4703** held-out tok/s. Fixed depth beats both. The existing `--fix-k` harness and `TF_DS_FIX_K` serving switch already expose the fixed candidates.

## Local checks

The CUDA production entry passed 36 graph cases on sm_75, including one, four and sixteen streams, partial prompt tails, wrapped rings, shared-slot reuse and the native 128 control. All 2,826,240 outputs were finite. Maximum absolute error was 0.00195249418 against unrounded FP64 and 0.0009765625 against BF16-rounded FP64. Memcheck and racecheck reported zero errors. On sm_121 ptxas reports 40 registers/thread, 4,160 static shared bytes, zero stack and zero spill stores/loads. cuobjdump reports 5,184 shared bytes in the ELF resource record. The local AArch64 install/native build also embeds the kernel in the family image.

The host suite passed 672 tests with eight skips. The full cross-build emits an existing CUDA warning about unused `SMEM_MAX` in the separate prefill-attention kernel. The 17 Python tests passed with the real Markov and MLX fixtures enabled. Two complete runs of the replay emitted identical JSON (SHA-256 `88275bd1d84d477301bb791aa62d6eb5dffceed849b59f4137d3af20e7189583`).

## Reproduce locally

From the repository root, use Zig 0.17.0, the local TP2 engine source, and the existing calibration Python environment. Set `REPLAY` to the v2 replay directory, `STOCK` to the frozen Markov table file, and `ENGINE` to the Python reference engine. The MLX and native bias tests also take the existing `MTP_TEST_TRAINER`, `MTP_TEST_ENGINE`, and `MTP_TEST_STOCK` fixtures.

```sh
S=scripts/mtp_t2_calibrate
D=$(mktemp -d)
zig build test --summary all
zig test zig/src/core/draft_depth.zig
zig build -Dtarget=aarch64-linux-gnu.2.39 -Dcpu=cortex_a725 -Dnvcc=/opt/cuda/bin/nvcc -Dsm=121 -Doptimize=fast install native --summary all
/opt/cuda/bin/nvcc -O3 --fmad=false --ftz=false --fatbin -gencode arch=compute_121,code=sm_121 --ptxas-options=-v zig/kernels/cuda/dsv41_dspark_window.cu -o "$D/window.fatbin"
/opt/cuda/bin/cuobjdump --dump-resource-usage "$D/window.fatbin"
/opt/cuda/bin/nvcc -O3 --fmad=false --ftz=false -std=c++17 -lineinfo -arch=sm_75 zig/kernels/cuda/tests/dspark_window.cu -o "$D/test-window"
"$D/test-window"
/opt/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode 99 "$D/test-window"
/opt/cuda/bin/compute-sanitizer --tool racecheck --error-exitcode 99 "$D/test-window"
uv run --offline --no-project --python "$PYTHON" python -m unittest discover -s "$S" -p 'test_*.py' -v
TF_DS_TRITON_PDL=0 uv run --offline --no-project --python "$PYTHON" python "$S/replay_depth.py" --engine "$ENGINE" --stock "$STOCK" --replay "$REPLAY"
```

For Tier 2a, compare stock against native 128, then 256 and 512 on both ranks at identical replay, copy and r34 settings. Test 1024 after measuring the smaller windows. Record per-stream prompt history availability, accepted prefix, pass/verify ms, target token parity and copy hits on long dsh prompts, including cache restores and both depth transitions. For a full 512-tap prompt comparison, use the same `TF_DS_LOOP_REPLAY_CUT=1 TF_DS_LOOP_REPLAY_WINDOW=512` on both Deep arms. Run the fixed-depth ablations separately from the window sweep.
