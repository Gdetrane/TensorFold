# r52 joint decode and prefill

Local candidate on top of `9e51f6477`. Keep both features off until the paired GB10 tests below pass.

## Decode

* `TF_DS_TREE_MVT=1` enables the r40 pooled builder from `77459b14d` and `cac38164c`. `TF_DS_TREE_MVT_COSTS` is the marginal row price in microseconds (default 3130, multiples of 10 from 10 to 10230). The builder reserves S roots and admits at most 16 − S extra rows. With K admitted, cost in 10 μs units is 3434 + (S + K − 1) × delta. The next path probability times cost must strictly exceed (S + expected hits) × delta. Binary32 probabilities above the minimum viable threshold fit exactly in Q35.
* `TF_DS_TREE_MVT_ADAPTIVE=1` enables that builder and compares it with v3 uniform and a single-step linear draft. Both switches default to zero and require `TF_DS_TREE_SPEC=1`. The existing temperature gate, stream cap and capture exclusions apply. Set the cap to 4 to test S=3,4. The new image must be available to both ranks. A nonidentity draft scale or nonzero Markov shortlist with MVT fails startup because r42's proposal kernels require uniform parent strides.
* Rank 0 keeps separate prices for S=1 through 4. A complete cohort supplies accepted path lengths, draft pass time and elapsed time from verification to the next draft. Slots, offsets, count and path kind must match. Copy, forced, missing and stale observations are discarded. Commit work inside a pass is billed to that pass, which can skew the first observation after a transition. Rank 1 follows the pass opcode and depth word. Zero depth word in adaptive tree frames means v3 with v3 grant probabilities. Different graph keys separate the builders. Linear decode uses one Markov step and one held draft. A linear prompt opener keeps the requested depth because the core publishes that count directly. Both skip tree construction and verification.
* At startup and after every 128 measured rounds, discard the first valid observation for each arm to exclude transition costs. Compare sums over the most recent eight accepted observations by integer cross products, preferring linear on ties. Prompt openings and partial cohorts use the winner for the number of drafting streams, falling back to pooled until all three arms are calibrated. Only complete decode cohorts record trials. This costs probes, and a short request may end before calibration. The policy has no counterfactual measurement for an idle arm.

## Prefill order and memory

`TF_DS_PF_TBO=1` opts both TP2 ranks into a split after the causal attention work. Startup word 4 includes bit 37, also covered by the Engram gate digest. World 4, adapted layers and chunks under 1024 rows retain their existing schedule. In particular a 352-row interleaved chunk stays intact. The TP2 option rejects plain cuBLAS output projections because changing M can change their reduction.

1. `Model.fillLayerRows` runs the attention mix and DSpark tap. `prompt.attentionImpl` keeps the full ordered KV, index and MLA work, including any ring store, before the fork. The split creates no second append or KV view.
2. A has `floor(n/256) × 128` rows, B the remainder. Both have at least 512 rows, keeping the GEMM path, tile selection and K reduction. On the main stream, project A with the original wo_a and wo_b and the selected FP32, BF16 or scaled FP16 conversion. Its destination is the local rank plane of the existing `ga`.
3. Record A ready. A dedicated nonblocking stream waits, calls grouped NCCL send/receive into the peer plane and records done. Main meanwhile projects B. Its only shared tensor with the exchange is `ga`, with disjoint row ranges. The projection workspace, `u` and optional FP32 conversion buffer `pa` stay main-only. Main waits on done before exchanging B on the same communicator. This replaces a full all-gather with two TP2 exchanges. The small decode ring in `rdma_gather.cu` is separate. The coordinator's NCCL transport must actually use RoCE.
4. The next Engram prefetch and FFN mix follow both exchanges. The mix reads rank 0 then rank 1 as before. Only after consumption may TFQ3 reuse `ga` for shared pre-dequantization. Router, grouped MoE, shared expert overlap, the 384 + 1 join and all expert bitwidths are untouched. The Engram wait precedes the original `gather_m`. No new expert launches or tensor scratch. Splitting adds projection launches and an extra communication group. CUDA stream, event, graph and transport allocations need live measurement. The TBO `a_woa` phase includes the exchange and join, so use a GPU trace to measure overlap.

## Wireproof scope

Validation passed before runtime changes and again after implementation. Wireproof canonical composition SHA-256 `e2ce9055cd47d9da32e5b5fc64f028f415ca71245af3a353c3da99f629f27792`, lock SHA-256 `29a63aa95962ed0ee0a5eb781ced1ffbbc6b27921a5dfb5bdc9907a8f50c8afc`. Raw JSON file SHA-256 values are `5d3ebc3039bfb3f2f1b8d40e8dc95581ef793980867cf93403d54fd5c7b45200` and `381e67897bbc2238e91d6011102676eef2a662ac809860daa0f9cd1544885870` respectively.

Lean 4.35.0 verified seven locked statements using only propext, Classical.choice and Quot.sound. Zero sorry or admit. Validation had zero warnings and errors. Faults 8/8 with 0% false positives. Numeric 5/5, 31,520 comparisons, zero policy, receipt and layout failures and zero overlap residual.

The rate bound assumes comparable known net rates with a cost-free choice. The measured selector can misprice future rounds. The ideal 37-layer saving is 37 × min(A exchange, B projection) for equal layers with independent resources, otherwise sum the layer minima. Startup, contention, smaller GEMMs and the unhidden B exchange affect realized speed. Rank order holds for an arbitrary row operator on identical inputs. The scratch proof assumes 15 GiB available after initializing the communicator and stream. These statements do not certify GPU logits or a live throughput floor.

## ScientistTwo checks

Historical rates read directly from the r40 live JSONs at T=0.7. The last two columns replay one 131-round epoch at those rates, with S tokens per observation, integer nanoseconds and all probes charged. The historical linear run is a proxy for the new one-draft arm. There was no S=3 receipt.

| S | Linear | Uniform | Fixed MVT | After probes | Including probes, tok/s | vs best control |
|---|---:|---:|---:|---|---:|---:|
| 1 | 75.05 | 80.35 | 77.26 | uniform | 79.74 | −0.75% |
| 2 | 86.56 | 94.02 | 90.43 | uniform | 93.21 | −0.86% |
| 4 | 126.91 | 115.16 | 124.89 | linear | 125.89 | −0.81% |

Zero wrong choices in 312 post-calibration decisions on this stationary replay. A synthetic pooled win followed by ties took eight more observations to revert to linear for each S. The first implementation rounded odd token counts when discounting history and used pooled grant semantics on uniform probes. Exact eviction and per-lane arm tracking fix both. The historical G3 MVT run was 89.63/146.14 tok/s with matching slot-0 hash `7db7a8e234998dc4`. Its packed result is distinct from the concurrent T=0.7 experiment.

### r42 draft regression

Concurrent T=0.7 control → trio measured 80.86 → 65.38 at x1, 87.03 → 69.04 at x2 and 126.73 → 110.80 at x4. The strongest mechanism is loss of candidate support. `ProposalPass.select` merges the base logits across TP shards **before** conditional Markov bias. K=1 leaves a singleton. Bias and temperature cannot change the winner, and the normalized tree mass becomes one, so alternate paths disappear. The full selector also stages parameters and runs selection, merge and communication. The fixed verify table has no new price for those operations. `probabilitiesFn` gives a ready v3 tree an all-one head ahead of split calibration. Calibration on ordinary linear windows cannot restore discarded candidates. Hybrid Spark's copy policy needs its own switch and nonzero solo-copy rows. Target verification still samples by absolute position and seed. The bundled run has no per-flag isolation, so no exact causal share can be assigned. Keep the trio and Hybrid Spark off for these tests.

The offline first-step replay includes every valid frame of the local T=2 capture. At T=0.7 it computes the probability assigned to each candidate by the captured target's top 20, nucleus 0.95 and min-p zero. These are fixed historical contexts with only 24 training and three validation prompts.

| Split | Frames | Stock greedy hits | K=1 hits | Lost / rescued | Expected hit at T=0.7, stock → K=1 |
|---|---:|---:|---:|---:|---:|
| train | 2119 | 1648 | 998 | 703 / 53 | 75.01% → 46.64% |
| validation | 281 | 223 | 131 | 99 / 7 | 76.03% → 46.61% |

Full five-slot frames select for earlier successful proposals. On that subset K=1 lost 199/655 and 22/76 first hits. Do not extrapolate new paths beyond a divergence. The full counterfactual tree replay requires external Markov weights and was excluded from the offline run. The separate `r42_idx_r8_speed.json` reports 3563.6 versus control 3574.6 tok/s (−0.31%). The 3576.2 result belongs to `r42_all_stacked_speed.json`.

### Local results

* Zig 0.17.0 ran 726 tests successfully, with 8 skips and 0 failures. The 62/62 AArch64 build produced both tf-dsv41-lanes and tensorfold-native. The focused TP2 TBO binary passed all six tests under CUDA memcheck. The layout probe covered 6,150 combinations of rank, format and row count from 1024 through 2048. The 37-layer asynchronous loopback compared 32,763,648 words with zero stale values. It used real streams and events, row stamps and device copies in place of projection math and network transfers.
* On a GeForce RTX 2070 SUPER (sm_75), the 10 v3 builder cases matched the base image byte for byte over 5,248 bytes. The 20 builder cases included heterogeneous, root-only and full budgets. A seeded CUDA stress run matched scalar search across 1,024 random TP2 frontiers (2,560 trees, 8,807 rows), with thresholds 0.001 through 0.99 and row prices 10 through 10,230 μs. The CUDA graph test checked a one-ULP boundary and a changing depth limit. Twelve indexer modes had maximum error 2.75e−4. The 64 attention/commit cases had maximum error 0.001557 against unrounded FP64, matching the BF16 rounding floor. Worst TP2 log-sum-exp error was 1.01e−7. CUDA memcheck reported zero errors and tree racecheck reported zero hazards before the additional differential asserts.
* Running each packed x4 stream alone on identical inputs matched all 7,077,888 bytes of attention, rotated output and transformed inputs. The separate Zig serial reference matched 49,152 keyed token draws across S=1..4, including ties, ring wrap, 64 seeds and temperatures 0, 0.7 and 2. End-to-end GB10 token parity and lc15 remain open.
* NVCC 13.5.37 compiled 19 sm_121 functions. Each used zero stack bytes and zero spill stores/loads. No LDL or STL in SASS. The Zig-installed and verbose-build disassemblies differ only in the ptxasOptions metadata. Installed fatbin SHA-256 `b2bf56c75d9cef84387864366b0c842bb08d91db79298ca1d57df50f60c21378`.

Static occupancy estimates use 48 warps, 24 blocks, 65,536 registers and 100 KiB shared memory per SM with 1 KiB reserved per CTA. They are upper bounds for the launch geometries, independent of how many CTAs the small batches actually supply.

| tf_tree_ suffixes | Registers in order | Threads | Occupancy |
|---|---|---:|---:|
| mvt_init, mvt_step, build_init, build_step, draft_point | 16, 38, 24, 40, 18 | 32 | 50% |
| draft_select | 46 | 256 | 83.3% |
| markov_tiles_batch, markov_rank_batch, draft_scaled_tiles | 30, 32, 30 | 256 | 100% |
| draft_merge, draft_bias, draft_choose | 18, 37, 38 | 256 | 100% |
| commit, pairs, attn_tail_comp, filter_picks | 30, 32, 40, 26 | 256 | 100% |
| index_tail, index_tail_cand | 40, 36 | 128 | 100% |
| window_leaves | 40 | 64 | 100% |

## Reproduce offline

Use the charter's pinned WIREPROOF, LEAN, ZIG and NVCC. Run in this checkout on a local Linux CUDA host with the existing local captures, stock kernel source and a fresh scratch directory.

```bash
export UV_OFFLINE=1 OMP_NUM_THREADS=2 PATH="/opt/cuda/bin:$PATH"
M=r52_wireproof/gb10_joint_spec_prefill_roofline
D=zig/src/families/dsv41
CU=zig/kernels/cuda/dsv41_tree_attn.cu
T=$(mktemp -d /tmp/r52-track-c.XXXXXX)
K="$HOME/work/spark-tfq3-20261125/ext/fork-py-tp2/src/tensorfold/families/deepseek_v41/cuda/kernels.py"
S="$HOME/.gemini/antigravity-cli/brain/61570494-2c4c-473f-9ec5-f410d33ecbaf/scratch"
R="$S/p1-mtp-t2/replay"
"$WIREPROOF" validate "$M/child.json"
"$WIREPROOF" bench-faults "$M/child.json"
"$WIREPROOF" verify "$M/child.json" --lean-file "$M/proofs.lean" --lean "$LEAN"
"$WIREPROOF" test-numeric "$M/numeric/check_spec.json" --composition "$M/child.json"

"$ZIG" fmt --check "$D"/{draft,lanes,model,round,tree_gpu,tree_spec,engram,exl3_prefill,prompt}.zig
"$ZIG" test -lc "$D/tree_spec.zig"
TF_DS_TEST_PF_TBO=1 "$ZIG" build test --cache-dir .zig-cache/r52-proof -j4 --summary all
"$ZIG" build install native dsv41-tree-fatbin -j4 -Dtarget=aarch64-linux-gnu.2.39 -Doptimize=ReleaseFast -Dnvcc="$NVCC" -Dtree-nvcc="$NVCC" -Dsm=121 --summary all
file zig-out/bin/tf-dsv41-lanes zig-out/native/bin/tensorfold-native

"$NVCC" -O3 --gpu-architecture=sm_121 --ptxas-options=-v --fatbin "$CU" -o "$T/dsv41_tree_attn.fatbin" 2>"$T/ptx121"
"$NVCC" -O3 --gpu-architecture=sm_75 --ptxas-options=-v --cubin "$CU" -o "$T/tree75.cubin" 2>"$T/ptx75"
git show 9e51f6477:"$CU" >"$T/control.cu"
"$NVCC" -O3 --gpu-architecture=sm_75 --cubin "$T/control.cu" -o "$T/control75.cubin"
cuobjdump -sass "$T/dsv41_tree_attn.fatbin" >"$T/sass121"
cuobjdump -sass zig-out/fatbin/dsv41_tree_attn.fatbin >"$T/zig-sass121"
grep -c '0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' "$T/ptx121"
grep -Ec '\b(LDL|STL)\b' "$T/zig-sass121" || true
diff -I '^ptxasOptions' "$T/sass121" "$T/zig-sass121"

run_gpu() {
  uv run --offline --no-project --python /usr/bin/python3 python -B "$D/tree_cuda_test.py" "$T/tree75.cubin" "$K" "$@"
}
run_gpu --baseline-cubin "$T/control75.cubin"
run_gpu --shortlist-replay "$R"
run_gpu --stress-mvt
for tool in memcheck racecheck
do
  filter=()
  if [[ $tool == racecheck ]]
  then
    filter=(--kernel-name kns=tf_tree_)
  fi
  uv run --offline --no-project --python /usr/bin/python3 compute-sanitizer --target-processes application-only --error-exitcode 86 --tool "$tool" "${filter[@]}" /usr/bin/python3 -B "$D/tree_cuda_test.py" "$T/tree75.cubin" "$K"
done

"$ZIG" test --test-filter 'TP2 TBO' --test-no-exec -femit-bin="$T/tbo-check" \
  --dep cuda --dep lanes --dep core --dep engine_api --dep fabric -Mroot="$D/dsv41.zig" \
  --dep kernel_options --dep stagger -Mcuda=zig/src/cuda/root.zig -Mlanes=zig/src/core/lanes/lanes.zig \
  --dep tokenizer -Mcore=zig/src/core/root.zig --dep lanes -Mengine_api=zig/src/core/engine_api.zig \
  -Mfabric=zig/src/fabric/fabric.zig -Mkernel_options=.zig-cache/r52-proof/o/5e0827e0159221944289dcffba02ee16/options.zig \
  -Mstagger=zig/src/core/stagger.zig -Mtokenizer=zig/src/core/tokenizer/tokenizer.zig -lc
TF_DS_TEST_PF_TBO=1 compute-sanitizer --tool memcheck --error-exitcode 86 "$T/tbo-check"
```

## Tier 2a handoff

For the coordinator's isolated TP2 window only. Use both ranks with matching r52 binaries, the updated tree image, r51 weights and unchanged rank-specific paths, RoCE device selection and cache policy. Check MemAvailable ≥15 GiB per rank after initialization and monitor the 5 GiB hard floor. Verify NCCL selected the intended RoCE interface. Run each line as a separate matched pair of rank launches, with an identical request fixture and seed. Supply the existing r51 model, cache, kit, Engram, token map, RDMA list, pool and rank settings in the environment. The command uses the lane harness for token/logit hashes. For the coordinator's speed and lc15 fixtures, apply the same environment overrides to the existing runner on both ranks.

```bash
r52_rank() {
  local cap=$1 adaptive=$2 tbo=$3 fixed=${4:-0} temp_only=${5:-1}
  local -a profile=()
  if [[ -n ${NSYS_OUT:-} ]]
  then
    profile=(nsys profile --trace=cuda,nvtx --output="$NSYS_OUT")
  fi
  env TF_DS_TREE_SPEC=1 TF_DS_TREE_TEMP_ONLY="$temp_only" TF_DS_TREE_MAX_STREAMS="$cap" \
    TF_DS_TREE_FATBIN="$KIT_DIR/dsv41_tree_attn.fatbin" TF_DS_TREE_MVT="$fixed" \
    TF_DS_TREE_MVT_COSTS=3130 TF_DS_TREE_MVT_ADAPTIVE="$adaptive" TF_DS_PF_TBO="$tbo" \
    TF_DS_PF_GATHER_FP16=1 TF_DS_IDX_SPLIT_BALANCED=1 TF_DS_TFQ3_SHARED_JOIN=1 \
    TF_DS_TFQ3_PF_SHARED_OVERLAP=1 TF_DS_PREFILL_INTERLEAVE_CHUNK=352 \
    TF_DS_SAMPLED_CAL=0 TF_DS_DRAFT_TEMP_SCALE=1 TF_DS_MARKOV_TOPK=0 TF_DS_HYBRID_SPARK=0 \
    "${profile[@]}" "$BIN_DIR/tf-dsv41-lanes" "$MODEL_DIR" "$CACHE_DIR" "$RANK" 2 "$MASTER_IP" "$PORT" "$KIT_DIR" \
    --requests "$REQUESTS" --parallel "$PARALLEL" --streams 4 --pool "$POOL" --drafts 1 \
    --graphs 1 --engram "$ENGRAM_DIR" --token-map "$TOKEN_MAP" --rdma "$RDMA_DEVICES" --logits-sha 1
}
# Decode, holding the cap at four for the feature comparison
r52_rank 2 0 0
r52_rank 4 0 0
r52_rank 4 1 0
# Hold fixed MVT on and toggle only adaptive selection
r52_rank 4 0 0 1
r52_rank 4 1 0 1
# With T=0 requests, disable TEMP_ONLY to exercise greedy trees
r52_rank 4 0 0 1 0
r52_rank 4 1 0 1 0
# Prefill, restoring the r51 cap and disabling adaptive decode
r52_rank 2 0 0
r52_rank 2 0 1
# Separate trace runs with unique output names per rank
NSYS_OUT="pf-off-rank-$RANK" r52_rank 2 0 0
NSYS_OUT="pf-tbo-rank-$RANK" r52_rank 2 0 1
```

In the Nsight Systems traces, verify that A’s NCCL exchange overlaps B’s output projection on a separate CUDA stream and finishes before B’s exchange. Check the RoCE transport in the NCCL logs. Use unprofiled runs for throughput.

Repeat decode at parallelism 1, 2, 3 and 4, including T=0 and T=0.7. Compare slot-0 token hashes across widths and controls, total wall rate including probes, and the logged policy transitions. Run lc15 and PF46.5K uncached with full 2048-row chunks, plus a contended interleave control. Reject on any token mismatch, OFF logit difference, ON maximum absolute logit difference above 1e−4, missing RoCE overlap, memory violation or throughput regression. Keep the two changes separate pending these measurements.

For lc15 only, set `REQUESTS` to the same 15 ordered requests and `PARALLEL=1`. On rank 0 use a new dump filename for each invocation because the hook appends. Use the same binary and weight settings on both ranks of each run. Obtain `BASE` once with the r44 control and both new switches unset. Leave the dump hook unset for speed runs.

```bash
TF_DS_DUMP_PROMPT_LOGITS="$OFF" r52_rank 2 0 0
TF_DS_DUMP_PROMPT_LOGITS="$ON" r52_rank 2 0 1
```

On the machine holding the three rank-0 files, run the following check. The checker was exercised locally with the historical r42 control, index and stacked dumps (1,939,200 floats each, zero differences). Those files predate TBO.

```bash
uv run --offline --no-project --python /usr/bin/python3 python - "$BASE" "$OFF" "$ON" <<'PY'
import array, math, sys
from pathlib import Path
base, off, on = [Path(p).read_bytes() for p in sys.argv[1:]]
if len(base) != 15 * 129280 * 4 or off != base or len(on) != len(base):
    raise SystemExit("incomplete lc15 or changed OFF logits")
a, b = array.array("f", off), array.array("f", on)
if not all(map(math.isfinite, a)) or not all(map(math.isfinite, b)):
    raise SystemExit("nonfinite logit")
err = max(abs(x - y) for x, y in zip(a, b))
print("lc15 values", len(a), "max_abs", err, "byte_equal", off == on)
raise SystemExit(int(err > 1e-4))
PY
```
