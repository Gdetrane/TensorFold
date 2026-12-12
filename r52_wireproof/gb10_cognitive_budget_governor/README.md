# r52 cognitive budget governor

Test the reserve alone first. Both controls are off when unset or `0`. Set a switch to `1` to enable it. The native server validates enabled settings as unsigned decimal integers at startup.

| Environment variable | Default | Range |
| --- | ---: | --- |
| `TF_DS_THINK_BUDGET_GUARD` | 0 | 0 or 1 |
| `TF_DS_THINK_RESERVE_MIN` | 512 | 1 through u32 max |
| `TF_DS_THINK_RESERVE_FRAC_BPS` | 1000 | 0 through 10000 |
| `TF_DS_THINK_MIN_MAX_TOKENS` | 1024 | 2 through u32 max |
| `TF_DS_STALL_EXCISION` | 0 | 0 or 1 |
| `TF_DS_STALL_MIN_THINK_TOKENS` | 4096 | 1 through u32 max |
| `TF_DS_STALL_WINDOW` | 512 | 16 through 2048 |
| `TF_DS_STALL_THRESH_PCT` | 80 | 1 through 100 |

Chat, Responses and Messages use the same effective thinking settings. A positive request or server thinking budget takes precedence over both policies. Both require a working end marker and an open thinking block. The ordinary lone driver cannot inject a closing sequence, so eligible guarded calls use the lane engine. The GPU kernels, expert layout and weight storage are unchanged. Measure any throughput impact of this routing on the target.

The reserve is `min(B-1, max(minimum, ceil(B*bps/10000)))`. The last thinking position is **one-based** and includes the end marker. A natural close at that position wins. Otherwise only the marker is forced there, leaving the full reserve for the answer. Earlier stall and loop escapes must fit their whole formatted close before the reserve. The required-call gate sees the actual end token. With either policy on, finished requests update `tensorfold:think_budget_guard_fires` or `tensorfold:stall_excision_fires` at most once.

The stall detector checks every `floor(W/4)` generated tokens after both the configured minimum and two full windows. It counts four-grams already present in the previous window or earlier in the current window. Grams spanning the join are excluded. At defaults, 408 of 509 repeats trigger. Hash collisions require exact token equality. Each stream uses its existing history and any verified suffix, with at most 32 KiB of temporary arrays and no per-token allocation for detection. A speculative hit retains the triggering token, discards the suffix and queues the existing close sequence. The rule catches lexical repetition even without a short period. Semantically equivalent paraphrases can escape it.

## Phase 0.5

Run from the repository root with the approved tool variables. Wireproof reported composition digest `3644ac13eccd95325e14c10bb804df64478bf25abbc93e3622598ceffe6e1eea` and lock digest `59b43f5e65ac3d1d958bd7a15f36a86b6c88ac98fbe45b231937aba331abcf8c`. Raw file SHA-256 values are `d1fbf5c535651cf26cee1c3a90effb2b955f1c338aae25019fe853f0243b0c29` for child.json and `5bc412ad72564acc955e893b788a50696f968ffece6025158fe1941a68123577` for lock.json.

```bash
model=r52_wireproof/gb10_cognitive_budget_governor
"$WIREPROOF" validate "$model/child.json"
"$WIREPROOF" bench-faults "$model/child.json"
"$WIREPROOF" verify "$model/child.json" --lean-file "$model/proofs.lean" --lean "$LEAN"
"$WIREPROOF" test-numeric "$model/numeric/check_spec.json" --composition "$model/child.json"
```

Validation returned zero errors and warnings. Fault detection caught 8/8 with zero false positives. All 12 numeric expectations passed, including 945 grid cases. Lean 4.35.0 verifies three rational statements with standard axioms only. The reserve theorem assumes a feasible minimum and fractional reserve. The integer implementation clamps extreme configurations, covered by the numeric grid. Passivity assumes an on-time natural close with hazard below threshold at all eligible prefixes. Strict expected accuracy and latency improvements require separation, positive stall mass, positive recovery probability, and an answer plus overhead cheaper than the avoided suffix. An answer can use every remaining slot. The proof guarantees room, and actual recovery needs measurement.

## Offline checks

```bash
scratch=$(mktemp -d)
"$ZIG" fmt --check zig/src/core/{engine_api,lane_host}.zig zig/src/core/lanes/{engine,engine_test,governor,stream}.zig zig/src/server/{chat,metrics,openai,serve,server}.zig tools/zig/replay_governor.zig
"$ZIG" build test -j1 --summary all --cache-dir "$scratch/host-release"
"$ZIG" test -lc zig/src/core/lanes/lanes.zig
ZIG="$ZIG" bash zig/tests/server/zig_test.sh
ZIG="$ZIG" uv run --offline --no-project --python 3.12 python -I -B tools/zig/replay_governor.py "$traces" --tokenizer "$tok" \
  --r32 "$history" --r32-t1 "$history/t1_control" \
  --r43-aime "$(dirname "$history")/wave-r43-aer-aime/aime_hard7_plus_2026_30_aer_suffix.jsonl"
```

`traces` contains r51_aime60 and r51_gpqa198. `tok` points to the pinned tokenizer.json. Historical inputs under the r32-ct-rollouts directory (`history`) and its sibling are optional. The Python driver verifies each r51 results digest against its summary and runs the actual Zig tokenizer, reserve and lane preflight. Supply full completion IDs inline as `token_ids` or use `--r51-ids FILE` with a JSON object keyed by receipt ID. Keep IDs private. Length-only mode tests unique and rotated repeating token sequences at each recorded length to bound possible triggers. Neither synthetic sequence counts as an observation. The combined report with all optional historical inputs reproduced SHA-256 `35208d9e76526796081ca53036133861fa2fba4bcdafd8f72af5d72a8063f233` twice.

| r51 control | Last passing close | Deadline | Reserve | Pass interventions | Length interventions | Other wrong stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AIME 60 | 11362 | 14745 | 1639 | 0/56 | 4/4 | none |
| GPQA 198 | 10785 | 11059 | 1229 | 0/158 | 30/30 | 1/10 |

GPQA item gpqa_d_102 closed five tokens past the deadline. The 34 capped items used the entire cap in reasoning. Their mean per-item wall times were 517.573 s and 404.696 s respectively. Using the passing mean answer lengths (438.23 and 206.34 tokens) and linear time per token projects savings per capped item of 1200.77 tokens / 37.93 s and 1022.66 tokens / 33.68 s. These estimates omit queue and throughput changes. Worst-case token savings are zero and latency could increase.

The r51 receipts contain reasoning lengths and answer snippets only. The capped character/token ranges lie inside the passing ranges for each suite. Verification phrases and actual stall decisions cannot be recovered. The possible stall counts span 0–19 of 56 and 0–28 of 158 passes, and 0–4 and 0–30 caps respectively.

## ScientistTwo checks

* A lower repetition threshold introduced collateral on historical GPQA. Across 3096 r32 samples, 60% caught 12/344 caps and interrupted 4/2631 passes. At 70% these counts were 8 and 1. At 80% they were 7 and 0. All seven default hits were GPQA. Both r32 arms informed threshold selection and repeated samples are correlated. An independent set-based implementation agreed at all three thresholds for 1548 rows covering 24657 windows.
* The reserve would also interrupt 25/2631 r32 passes. On a separate r43 AIME set of 37 final attempts it would interrupt 2/31 passes and catch 5/5 caps. The stall rule would hit 0/31 passes and 0/5 caps. Earlier retries are excluded. Retokenizing historical text gave different prefix lengths on 1416/3096 r32 and 28/37 r43 rows. Treat these stall results as proxies.
* Serial, speculative and four-lane fixtures agree, including all 128 splits of the oscillation. The tests cover the 407/408 repeat boundary, high novelty, the maximum window, deadline ties, a stop before a forced marker, a competing period-one cycle and required calls. An offline HTTP fixture with the native LaneHost and a fake target reached length at 64 tokens with both switches off, then stopped at 53 with the reserve and 39 with stall excision using small test windows. Each treatment counted one fire.
* The server refused `TF_DS_STALL_EXCISION=1 TF_DS_STALL_WINDOW=2049` with exit 2. Replay rejected four negative controls covering an incorrect digest, a short completion, a misaligned end marker and mixed ID coverage.
* Fresh host tests completed 25/25 steps with 717 passes and 8 skips. The lane suite passed 74, server 182, engine API 110 and loop 7. Earlier runs saw an intermittent loopback bind failure and a keepalive timing failure. The affected suites passed on rerun.
* `"$ZIG" fmt --check zig/src` flagged the same 32 unrelated files on the base and candidate. The changed-file check passed. The frozen HTTP comparison had 284/319 equal, 8 known differences and 27 unexpected differences on all three builds (base, unset and both zero). Comparing the normalized responses directly, 326/328 matched and the two Prometheus replies matched after removing timing samples. The standalone server build helper omitted the checkpoint CLI dependency. An explicit native build with that dependency reported version 1.0.2.

## Tier 2a handoff for the coordinator

Use the approved isolated launch window. Keep the r51 model, rank topology and arguments in `R51_SERVE_ARGS` including the model path. Keep the shared 385-expert layout and the 5 GiB MemAvailable floor on each rank. Use a fresh private output root and the pinned local benchmark data. Set `ARM` to `control`, `reserve` or `stall` for one run at a time. Leave the tuning variables unset.

```bash
case "$ARM" in
  control) budget=0 && excise=0 ;;
  reserve) budget=1 && excise=0 ;;
  stall)   budget=0 && excise=1 ;;
  *) exit 2 ;;
esac
TF_DS_TFQ3_SHARED_JOIN=1 TF_DS_THINK_BUDGET_GUARD="$budget" TF_DS_STALL_EXCISION="$excise" \
  "$CANDIDATE" serve "${R51_SERVE_ARGS[@]}"
```

Create a private copy of the r51 evaluator once to save complete token IDs for every arm. The original evaluator remains unchanged. This copy was exercised with 258 mock responses offline.

```bash
set -eu
: "${RUN:?private output root}" "${LAB:?spark-recipe-lab root}"
mkdir -p -m 700 "$RUN"
umask 077
sed -e '/^            "stream": False,$/a\            "return_token_ids": True,' \
    -e '/^                "reasoning_chars": len(reasoning or ""),$/a\                "token_ids": resp["tensorfold"]["token_ids"],' \
    "$LAB/scripts/open_bench.py" > "$RUN/bench_ids.py"
grep -q '"return_token_ids": True' "$RUN/bench_ids.py"
grep -q '"token_ids": resp' "$RUN/bench_ids.py"
```

From the coordinator's evaluator shell use the corresponding arm and the isolated endpoint ending in `/v1`. Record the Prometheus counters before and after each suite. Capture the same ID fields on all arms to keep HTTP overhead comparable.

```bash
set -eu
: "${TIER2A_URL:?isolated endpoint}" "${KEY_FILE:?local key file}" "${ARM:?arm name}"
for data in aime_2024.jsonl aime2025-I.jsonl aime2025-II.jsonl gpqa_diamond.csv
do
  test -s "$DATA_DIR/$data"
done
evaluate_governor_arm() {
  uv run --offline --no-project --python 3.12 python -I -B "$RUN/bench_ids.py" \
    --suite "$1" --max-tokens "$2" --endpoint "$TIER2A_URL" --api-key-file "$KEY_FILE" \
    --data-dir "$DATA_DIR" --concurrency 4 --thinking on --temperature 0 --top-p 1 \
    --seed 20261204 --out-dir "$RUN/$ARM/$3"
}
evaluate_governor_arm aime 16384 r51_aime60
evaluate_governor_arm gpqa_diamond 12288 r51_gpqa198
```

For the new control, the two directory names retain the r51 input convention. Keep these data separate from archived r51 results. Replay the control with the same toolchain.

```bash
ZIG="$ZIG" uv run --offline --no-project --python 3.12 python -I -B tools/zig/replay_governor.py "$RUN/control" --tokenizer "$tok"
```

Compare rescued and lost answers by ID, finish reasons, token counts, mean and tail latency, and throughput. Check identical control prefixes at concurrency one and four. Keep both switches disabled pending live evidence.
