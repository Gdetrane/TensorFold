# ScientistTwo · r54 keyed DSpark frontier

**Status** Local prototype only. The best case for Tier 2a is one sampled Deep T=2 stream at temperature 1.0. In the archived replay its projected throughput rises 5.49%, equivalent to 5.21% less time per token. Two streams project 5.11% more throughput, or 4.87% less time per token. At the recipe's 0.7 temperature the projections are below 3%. No new GB10 measurements, model quality scores or production changes were made. Leave `TF_DS_TREE_MVT_KEYED=0` until the coordinator runs the paired gate.

Base `328decdacc14425b2ec6aa283216b59691d68f85` on `r54/open-decode-t2`. The model and extractor are in `51d06da5dae9765bc3d498e6b8d11429c7a6ad6a`, the corrected replay and aggregate data in `58c4ec206f8cbea108973108bc8a11dba78f4105` and the opt-in implementation and tests in `74d73e76a2bd9309e40e5ab8d37db11b5a5428af`.

## Exploration ledger

I checked the lab ledger, research backlog and registry. The cross-domain search returned 4,664 feasible connections among 54 maps. Ranked connection 13 joined `orbgrand_het_shift.E_het` to `gb10_multistream_speedup.E_het`. Its parent composition `gb10_orbgrand_mvt_cuda` has registry digest `193ecc6f4d4c74bb30e7ed9292ffa4c6ee967e87a3702a6894fee8ed5f3ef085`. The idea is to move a scarce verification row to a more reliable path. The new signal is the target's already determined random draw, conditioned on the full Markov distribution, plus the opportunity cost of an entire block of rows.

The archived `track4-r38-profile/r38_frontier_report.md` estimates a 49.5 ms solo deep round near five rows. It assigns 25.4 ms to MoE, 1.0 to routing, 8.8 to dense projections, 2.0 to MLA and indexing, 3.6 to adapters, 1.7 to gathers, 1.1 each to mHC and the head, 0.8 to Engram, 3.5 to DSpark and 2.2 to host work with 1.7 ms overlap. This older profile estimates headroom. It predates the 37-layer control. The r53 budget-guard archive uses streaming character interpolation for phase estimates. Neither substitutes for matched timing.

In `round.zig` recurrent layers 24–35 see different hidden states and KV rings on pass two. Reusing the first pass would change the target. The joined TFQ3 path already groups expert work and uses three PDL launches. Even deleting all 104 modeled RoCE gathers would save about 3.43% here. Changing the tree can remove work from several stages at once. I kept stream limits, depth, draft window and the existing target path sampler fixed.

| Rank | Mechanism | S1 / S2 at 1.0 | S1 / S2 at 0.7 | Decision |
|---|---|---|---|---|
| 1 | Condition paths on the random key and scan pooled prefixes | +5.4908% / +5.1143% | +2.8614% / +2.9931% | Prototype |
| 2 | Reorder and reweight four siblings, keep the old stopping rule | +3.9554% / +3.7086% | +1.6724% / +1.7187% | Below 5% |
| 3 | Keep old scores, scan the nonaffine cost curve | +3.1605% / +1.9631% | +2.6430% / +1.6320% | Below 5% |
| 4 | Fuse scheduling of cold MoE and dense reads without changing bytes | Solo time ceiling 4.44% | Same physical ceiling | Screened out |

The last row uses `(25.4 − 23.9 + 8.8 − 8.1) / 49.5` at 273 GB/s, or 4.65% throughput even at the modeled floors. The other rows compare known token commitments divided by modeled service time. A shorter tree sacrifices some hits. A policy wins only if enough round time disappears.

## Mechanism and limits

The default path loads `tf_tree_mvt_step`. With `TF_DS_TREE_MVT_KEYED=1` both ranks must agree on bit 12 of startup word 9. The feature requires sampled-only pooled MVT, at most two streams, 3130 µs marginal price, threshold 0.15, cap eight, branch three, no adaptive or depth pricing. The tree master must be enabled. Existing MVT exclusions still apply. Every drafting stream must independently need depth two under the r34 rule, with temperature in [0.7, 1.0], top-k 20, top-p 0.95 and min-p zero. Greedy requests stay linear. Mixed cohorts and unsupported sampling use the original decision. Rank 0 logs `r54_keyed_streams` and `r54_keyed_passes` at powers of two, counting eligible draft passes before any later fallback.

1. Reuse the two rank summaries of four IDs, four logits, maximum and partition mass computed after full Markov bias. Merge the best four. No shortlist before bias and no read of a future target logit.
2. For zero-based depth `d` let `z` be the log Markov probability, `g` the centered Gumbel from the high 23 bits of SplitMix64 at `(seed, q0+1+d, token)` and `T` sampling temperature. Score each sibling by `exp((.84−.03d)z + T((.65−.10d)g − .30 max(0,g−2)))`. For residual mass `t` add `exp(.25+.24d+.8(T−.7)) t / max(t,2⁻¹⁰)^.25` before normalizing. This outside option keeps four weak guesses from absorbing all mass. The low-mass segment bounds the slope near a certain token. Constants approximate a five-outcome logistic fit on the training capture, rounded and screened on training data. They are heuristic. The target still uses the original 53-bit uniform and FP64 sampler.
3. Preserve the unmodified rank-zero chain for the confidence kernel and any linear fallback. Feed the best three reweighted children to the existing pooled expansion. Keep ancestor closure and depth, per-stream and global row limits. Scan every feasible prefix including roots. Maximize `100000 E − rate × ticks[rows−1]` with `E = streams + sum(path scores)` and fixed training prices 70 or 105 tokens/s for S1 or S2. Use the first maximum. A losing marginal step can precede a better block, for example when moving through a cost jump. Use the T=2 row times from `tree_depth_replay.py` unchanged, including the 11-to-12 decrease. Both products fit signed 64-bit after Q35 scaling. Truncate each stream by setting its output length.
4. Existing `tree_pass` and `tree_commit_pass` frames grow by 33 or 65 bytes when enabled. The root upload grows by 32 or 64 bytes in existing result storage. Confidence output overwrites that space after expansion. No new graph key, allocation in the decode loop, kernel launch, collective or synchronization. The new symbol uses a 64-byte constant table and 1,024 shared bytes per block. The ON path still sends zero-temperature records on ineligible pooled rounds.

A per-rank working-set estimate at width 16 includes 196,608 B of partials, 768 B of local stats, 1,536 B of gathered stats, 11,200 B of work, 432 B of packed trees, 2,585,600 B of local base logits and up to 2,068,480 B each for staged and currently referenced cached bias. This subset fits in 7 MiB. The full 256-row bias cache alone takes 31.56 MiB, beyond GB10's 24 MiB L2. No assumption of full residency or cross-pass weight reuse enters the estimate. The 385-expert joined layout, layer widths, graph cap and target math are untouched. Cache contention, extra Markov misses from new parents, wire latency and graph shape churn require measurement.

## Formal and numeric receipts

The typed composition is in [child.json](wireproof/models/gb10_keyed_frontier/child.json). [Lean proofs](wireproof/models/gb10_keyed_frontier/proofs.lean) check against the regenerated [statement lock](wireproof/models/gb10_keyed_frontier/lock.json). Wireproof 0.1.0 validated with zero warnings and errors, caught 8/8 injected faults with 0% false positives and accepted an equivalent rewrite. Lean 4.35.0 verified ten locked theorems with only `propext`, `Classical.choice` and `Quot.sound`, no holes. They cover exchange, path ordering, a two-prefix maximum, crossing a local loss, addition of surplus, integer comparison and range, censoring, overhead and rate dominance. These results prove conditional arithmetic. They do not prove the fitted probabilities, the full CUDA program, target equivalence or a hardware speedup.

| SHA-256 subject | Digest |
|---|---|
| Wireproof composition | `e4e26ec4734527d9624e2148b5d07b564eecd9add02cef75fa5d06fb87319832` |
| Wireproof lock | `404c7aa439e0c89a91c192f820dd5b2cad6eed75f99e9e06dd2b0de77c55c239` |
| Literal child file | `7d585e8b500009d29c528af9db6019e1558cda36bd231e740caa0e85ebdf1f2b` |
| Literal lock file | `5da38b667c6ea249a7e0f1e1a59b42b774057bccc5e09dc26c6011a62c194ffe` |
| Held-out aggregate file | `2bdb94dd5f06650ef2f5bcfc76fa40d12b0b295ca15f896e3f0530fded6a292f` |

[Replay](zig/src/families/dsv41/tree_keyed_replay.py) checks the Spark TP2 depth and Markov head and embedding hashes from the capture manifest. It recomputes full-vocabulary Markov conditionals from captured bases and the matching stock shard. The training split has 2,119 frames. The held-out split has 281 frames from three sessions. Each cell below uses seeds 40–71, 8,992 batches, with stream two offset by 140 frames and one seed. The 35,968 batches reuse contexts. They are not independent samples. Validation was inspected during engineering, including the numerical fixes below.

Teacher histories extend only through contiguous recorded positions in the same session. Replay takes top-20 target logits, applies top-p 0.95 with the target key and stops after the first divergent pick or end of available data. Every round has the mandatory root per stream. Let `c,n` be known old and new totals, `l` the sum of maximum extra old hits minus extra new hits on each shared unseen suffix. Searching old descendants suffices because the difference can only increase at a control hit. With old and new times `a,b`, extra hits `x,y` obey `x ≤ y+l`. For `b ≤ a` and `n ≤ c+l`, `n a / ((c+l)b)` bounds the rate ratio from below. This is a fixed-frame bound. A different tree alters the next round's starting state and scheduler. Neither that feedback nor copy proposals, stops, budget cuts or transitions are simulated.

| S | Temp | c / n / l | Mean rows, old → new | Modeled ms, old → new | Lower gain | Lower with 100 µs extra |
|---|---|---|---|---|---|---|
| 1 | 1.0 | 27328 / 25642 / 513 | 5.292 → 3.851 | 49.465 → 43.997 | 3.547% | 3.312% |
| 2 | 1.0 | 50596 / 48598 / 487 | 7.911 → 6.675 | 58.622 → 53.568 | 4.112% | 3.918% |
| 1 | 0.7 | 28420 / 26152 / 415 | 5.292 → 3.924 | 49.465 → 44.251 | 1.381% | 1.152% |
| 2 | 0.7 | 52187 / 49397 / 358 | 7.911 → 6.775 | 58.622 → 53.876 | 2.291% | 2.102% |

The [numeric gate](wireproof/models/gb10_keyed_frontier/numeric/check_spec.json) passed the 5% known-prefix throughput screen at temperature 1.0 and positive charged lower bounds in all four cells. All 7,482 Q35 scans selected an exact optimum on the test grid, including 2,266 recoveries after a local decline. The service model uses r38 ticks plus a common 3.5 ms draft and 0.7 ms tree charge. At temperature 1.0 a further 205.7 µs solo or just 58.3 µs paired erases the 5% throughput margin. Substituting a 6.5 ms draft charge for both S2 arms gives +4.634%. Substituting the old affine cost `3434 + 313(rows−1)` for all service time gives +3.609% / +3.183% at temperature 1.0, and a −0.378% solo lower bound at 0.7. Thus the 5% claim depends on the measured width curve holding up.

## Prototype verification

- Zig 0.17.0 formatting passed. A fresh test cache produced 25/25 steps, 742 passes, eight skips and no failures. The tests cover rank agreement, eligibility, mixed cohorts, stale keys, staging for one through five steps, and the existing paired frames and target path checks. Ruff format and lint passed for the new Python files.
- On RTX 2070 SUPER, [the differential test](zig/src/families/dsv41/tree_keyed_test.py) passed 720 synthetic trees, 1,490 packed rows and 960 graph replays alternating active and inactive inputs. It also passed 843 captured trees and 2,976 rows using real full-vocabulary tile and rank kernels for both shards on one GPU. It checks paths, parents, masks, depth, original rank, probability error below 0.00002, primary fallback and inactive bytes. This emulates the gathered buffers locally. It does not exercise a physical TP2 transport.
- The initial reference lost residual mass with a large FP32 log normalizer. I recomputed that normalizer in FP64. The full tile reduction then exposed a 0.00003084 probability error on a nearly deterministic row. Using the linear segment below 2⁻¹⁰ in both scorer and oracle fixed it without relaxing tolerance. I regenerated the aggregates and reran the numeric gate.
- The existing `tree_cuda_test.py` matched 12,640 OFF bytes against the base checkout in 20 configurations. S1 and S4 matched on 7,077,888 attention, rotation and transformed-input bytes. Twelve indexer modes peaked at 0.000275 error. Sixty-four attention and commit cases reached the BF16 error floor of 0.001557 with TP2 LSE error 1.01e−7. These are local kernel checks. End-to-end token parity remains a hardware gate.
- Compute Sanitizer on `sm_75` checked `tf_tree_` kernels in 60 synthetic trees, 80 graph launches and 12 real-capture trees per tool. Memcheck reported zero errors. Racecheck reported zero hazards, errors or warnings.
- `sm_121` ptxas reported zero stack bytes and spill stores or loads on all 21 kernels. The installed fatbin contains no LDL or STL. Keyed MVT uses 40 registers versus 38 for stock, both with 1,024 shared bytes and a single 32-thread block. All 20 baseline entry points have identical instruction words to the base cubin. All 21 installed entries match the verbose build. No sm_75 timing is extrapolated to GB10.
- The aarch64-linux-gnu.2.39 install, native and tree-fatbin build passed 62/62 steps. The project sets the native HTTP wrapper to ReleaseSafe and compiles lanes and the engine with ReleaseFast. There is an unrelated existing unused `SMEM_MAX` warning in prefill attention.

| Installed AArch64 artifact | SHA-256 |
|---|---|
| `zig-out/bin/tf-dsv41-lanes` | `033da430d79b9d58d55411cb6104c3baae7716d04e422ce05236ec682a4e643c` |
| `zig-out/native/bin/tensorfold-native` | `4a064d148db8045aa3b6b6fd269fc2419a5455ed3720da8de6cdee56a2b3fa03` |
| `zig-out/fatbin/dsv41_tree_attn.fatbin` | `1c7a1af5eae121913d4a1053ec2d13faf766cfcb353d244defcadfbcf8a51f10` |

### Reproduce locally

Run from the worktree root with `ZIG` pointing to the 0.17.0 binary, `CAPTURE` to the archived `p1-mtp-t2/replay` tree, `SHARD` to the matching `model-00039-of-00039.safetensors` and `KERNELS` to the stock PyTorch `deepseek_v41/cuda/kernels.py`. Only full reconstruction and GPU replay need the private capture and matching weights. The checked-in aggregates can be repriced offline without them.

```bash
set -euo pipefail
export UV_OFFLINE=1 OMP_NUM_THREADS=2
D=zig/src/families/dsv41
CU=zig/kernels/cuda/dsv41_tree_attn.cu
M=wireproof/models/gb10_keyed_frontier
T=$(mktemp -d)
py=(uv run --offline --no-project --python /usr/bin/python3 python -B)
wireproof validate "$M/child.json"
wireproof bench-faults "$M/child.json"
wireproof emit-lean "$M/child.json" --out "$T/regen.lean" --manifest "$T/lock.json"
cmp "$M/lock.json" "$T/lock.json"
wireproof verify "$M/child.json" --lean-file "$M/proofs.lean" --lean lean
wireproof test-numeric "$M/numeric/check_spec.json" --composition "$M/child.json"
"$ZIG" fmt --check "$D"/{model,lanes,tree_gpu,tree_spec,draft}.zig
TF_DS_TEST_PF_TBO=1 "$ZIG" build test --cache-dir .zig-cache/r54-validated -j3 --summary all
"$ZIG" build install native dsv41-tree-fatbin -j4 -Dtarget=aarch64-linux-gnu.2.39 \
  -Doptimize=ReleaseFast -Dnvcc=/opt/cuda/bin/nvcc -Dtree-nvcc=/opt/cuda/bin/nvcc -Dsm=121 --summary all
git show "328decdac:$CU" > "$T/base.cu"
for arch in 75 121; do
  nvcc -O3 -arch="sm_$arch" --cubin "$T/base.cu" -o "$T/base$arch.cubin"
  nvcc -O3 -arch="sm_$arch" --cubin --ptxas-options=-v "$CU" -o "$T/tree$arch.cubin" 2>"$T/ptxas$arch"
done
test "$(grep -c '0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' "$T/ptxas121")" -eq 21
cuobjdump -sass zig-out/fatbin/dsv41_tree_attn.fatbin > "$T/tree.sass"
if grep -E '\b(LDL|STL)\b' "$T/tree.sass"; then exit 1; fi
"${py[@]}" "$D/tree_cuda_test.py" "$T/tree75.cubin" "$KERNELS" --r52-cubin "$T/base75.cubin"
"${py[@]}" "$D/tree_keyed_test.py" "$T/tree75.cubin" --capture "$CAPTURE" --shard "$SHARD"
"${py[@]}" "$D/tree_keyed_replay.py" "$CAPTURE" "$SHARD" "$T/heldout.json" --ablate
cmp "$T/heldout.json" "$M/numeric/heldout.json"
for tool in memcheck racecheck; do
  uv run --offline --no-project --python /usr/bin/python3 compute-sanitizer \
    --target-processes application-only --error-exitcode 86 --tool "$tool" --kernel-name kns=tf_tree_ \
    /usr/bin/python3 -B "$D/tree_keyed_test.py" "$T/tree75.cubin" --quick --capture "$CAPTURE" --shard "$SHARD"
done
```

## Tier 2a handoff for the coordinator

Use an exclusive, disposable two-GB10 allocation. Leave the live service, weights and production spill directory alone. Load the existing rank-specific r53 environment including the read-only 37-layer TFQ3 pack, matching adapter and kernel kit, calibrated round curves, pool, pinned Engram and RoCE configuration. Point `BIN_DIR` at the candidate lanes binary directory and `TREE_IMAGE` at its new fatbin on both ranks. Set `AIME_REQUESTS` to the same tokenized lane JSON with the first four requests in AIME I 07, 09, 15, 14 order. `RANK` is 0 or 1. Use a reserved test port, disposable cache and the existing paired launcher to run identical commands in lockstep. Require continuous memory monitoring on both ranks and abort below 5 GiB MemAvailable. The shell check covers startup only. I syntax-checked the commands and exercised all 120 lane invocations per rank against a local stub. This checks fixture generation and comparison plumbing only. Stop both ranks on the first failure.

```bash
set -euo pipefail
: "${BIN_DIR:?}" "${TREE_IMAGE:?}" "${AIME_REQUESTS:?}" "${KIT_DIR:?}" "${MODEL_DIR:?}" "${CACHE_DIR:?}"
: "${RANK:?}" "${MASTER_IP:?}" "${PORT:?}" "${POOL:?}" "${ENGRAM_DIR:?}" "${TOKEN_MAP:?}" "${RDMA_DEVICES:?}"
RUN=$(mktemp -d)
printf 'Results in %s\n' "$RUN"
r54_rank() {
  local arm=$1 streams=$2 temp=$3 depth=$4 limit=$5 hashes=$6 rep=$7
  local stem="$RUN/$rep-s$streams-t$temp-d$depth-n$limit-h$hashes-k$arm-r$RANK"
  awk '/^MemAvailable:/ {ok = ($2 >= 5242880)} END {exit !ok}' /proc/meminfo
  jq -e --argjson n "$streams" --argjson t "$temp" --argjson d "$depth" --argjson len "$limit" '
    if (.requests | length) < $n then error("missing prompts") else
      {requests: [.requests[:$n] | to_entries[] | .key as $i | .value |
        del(.expect_sha) | . + {seed:(9011+$i),temperature:$t,top_k:20,top_p:0.95,
          loop_depth:$d,max_tokens:$len}]}
    end' "$AIME_REQUESTS" > "$stem.in"
  env -u TF_DS_TREE_MVT_T1_BASE -u TF_DS_TREE_MVT_T1_DELTA \
    -u TF_DS_TREE_MVT_T2_BASE -u TF_DS_TREE_MVT_T2_DELTA \
    -u TF_DS_SPILL_DIR -u TF_DS_SPILL_GIB -u TF_DS_MTP_CAPTURE_DIR \
    TF_DS_TREE_SPEC=1 TF_DS_TREE_TEMP_ONLY=1 TF_DS_TREE_MAX_STREAMS=2 \
    TF_DS_TREE_TAU=0.15 TF_DS_TREE_MAX_DRAFT=8 TF_DS_TREE_MAX_BRANCH=3 \
    TF_DS_TREE_MVT=1 TF_DS_TREE_MVT_COSTS=3130 TF_DS_TREE_MVT_ADAPTIVE=0 \
    TF_DS_TREE_MVT_DEPTH=0 TF_DS_TREE_PATH_SAMPLE=1 TF_DS_TREE_FATBIN="$TREE_IMAGE" \
    TF_DS_TREE_MVT_KEYED="$arm" TF_DS_LOOP_THINK_ONLY=1 TF_DS_LOOP_MIN_THINK_TOKENS=1024 \
    TF_DS_THINK_BUDGET_GUARD=1 TF_DS_THINK_RESERVE_FRAC_BPS=500 TF_DS_LOOP_THINK_ESCAPE=1 \
    TF_DS_GRAPH_CAP=384 TF_DS_SAMPLED_CAL=0 TF_DS_DRAFT_TEMP_SCALE=1 TF_DS_MARKOV_TOPK=0 \
    TF_DS_HYBRID_SPARK=0 TF_DS_PF_TBO=0 TF_DS_PF_GATHER_FP16=1 TF_DS_IDX_SPLIT_BALANCED=1 \
    TF_DS_TFQ3_SHARED_JOIN=1 TF_DS_TFQ3_LAYERS=0-19,23-39 TF_DS_TFQ3_PF_SHARED_OVERLAP=1 \
    TF_DS_PREFILL_INTERLEAVE_CHUNK=352 \
    "$BIN_DIR/tf-dsv41-lanes" "$MODEL_DIR" "$CACHE_DIR" "$RANK" 2 "$MASTER_IP" "$PORT" "$KIT_DIR" \
    --requests "$stem.in" --parallel "$streams" --streams 4 --pool "$POOL" --drafts 1 \
    --graphs 1 --graph-cap 384 --engram "$ENGRAM_DIR" --token-map "$TOKEN_MAP" \
    --rdma "$RDMA_DEVICES" --logits-sha "$hashes" >"$stem.jsonl" 2>"$stem.log"
}
r54_pair() {
  local s=$1 t=$2 d=$3 len=$4 hashes=$5 rep=$6 first=$7
  r54_rank "$first" "$s" "$t" "$d" "$len" "$hashes" "$rep"
  r54_rank "$((1-first))" "$s" "$t" "$d" "$len" "$hashes" "$rep"
  if [[ "$RANK" == 0 ]]; then
    local prefix="$RUN/$rep-s$s-t$t-d$d-n$len-h$hashes"
    for arm in 0 1; do
      jq -se --argjson n "$s" '[.[] | select(has("reply")) | {request,reply,reason}] |
        if length == $n then sort_by(.request) else error("missing replies") end' \
        "$prefix-k$arm-r0.jsonl" >"$prefix-k$arm.tokens"
    done
    cmp "$prefix-k0.tokens" "$prefix-k1.tokens"
  fi
}
# Gate parity first. The first request keeps its seed across concurrency.
for s in 1 2 4; do
  for t in 0 0.7 1.0; do r54_pair "$s" "$t" 2 3072 1 parity 0; done
  r54_pair "$s" 1.0 1 1152 1 shallow 0
done
# Paired phase timing, with a discarded warm-up and alternating arm order.
for rep in 0 1 2 3 4 5; do
  for s in 1 2; do
    for t in 1.0 0.7; do
      for len in 1152 3072; do r54_pair "$s" "$t" 2 "$len" 0 "$rep" "$((rep%2))"; done
    done
  done
done
```

The lane harness has no server thinking-budget controller or chat-template close detector. Its fixed-length comparison isolates the deep engine after r34 activation. For each rank-0 timing pair require all streams to reach both limits and identical reply prefixes at 1,152. Use `1920 × streams / (seconds3072 − seconds1152)` with the two final summary records. This subtraction estimates the late window and includes startup and scheduling noise. Also check the full 3,072-token wall time. Compare the first reply across x1, x2 and x4 separately. Skip no unfavorable valid pair. Treat missing activation, early EOS, changing clocks or significant thermal skew as inconclusive. The S4 group can fall back to a smaller cohort as jobs finish.

For the server parity and guard check, use the same isolated launcher with the candidate native binary, matching tree fatbin, separate empty 128 GiB spill allocations, graph cap 384 and the r53 budget guard at 500 bps. Run it twice changing only `TF_DS_TREE_MVT_KEYED` on both ranks. With `R53_SUITE` set to the archived `r53_tier2a/r53_eval_suite.py` and `TEST_URL` the isolated server origin without `/v1`, run this client once per arm. Supply an existing test credential file without displaying its contents.

```bash
r54_guard() {
  uv run --offline --no-project python "$R53_SUITE" --url "$TEST_URL" \
    --api-key-file "$TEST_KEY_FILE" --aime-jsonl "$AIME_JSONL" --label "r54-k$1" \
    --salt r54-matched --run-guard-checks --out "$RUN/server-k$1.json"
}
r54_guard "$ARM"
```

The server suite measures 0 and 0.7 and reports approximate phase rates. Verify the 1.0 lane result in a served run with actual token timestamps and loop-depth logs. Only count still-thinking depth-two intervals with the intended concurrency. Record committed tokens per verify, row histograms, eligible passes, p95 inter-token gaps, stalls over 250 ms, graph evictions, prefill and minimum available memory. Use the matched r53 binary as a third reference for OFF.

### Rejection bars

- Reject any greedy or seeded token mismatch, including a different stop reason, x1/x4 drift, OFF drift from r53, changed lc15 or KL50 bytes, new budget failure, forced-close regression or quality loss. Full reply arrays are stronger than the short token hash. A key-dependent proposal preserves the intended sampling law only when verified target conditionals agree across tree shapes and schedules.
- For a breakthrough require at least 5% median reduction in wall time per token in the solo 1.0 deep window and a win in all five valid paired blocks. Replicate on independent prompts before promotion. Report S2 separately. Require positive median gain at 0.7 for both S1 and S2. Reject a regression above 1% in full-request throughput, prefill, greedy, shallow or S4 controls or above 5% in p95 gap. Reject new stalls over 250 ms attributable to the feature.
- Reject any memory floor violation, graph cap breach, persistent eviction churn, communication failure, CUDA error, layout change or mismatched startup agreement. Revert the isolated test to `TF_DS_TREE_MVT_KEYED=0` on both ranks. No rollout is authorized by this dossier.
