# r53 · Depth pricing and on-path sampling

Keep the promoted r52c configuration at two tree streams. Test path sampling first. The direction of the price change depends on how accurately the draft probabilities predict hits. There is no live r53 result in this report.

## What changes

* `TF_DS_TREE_MVT_DEPTH=1` selects prices for the next verification batch. It requires the pooled builder, enabled by fixed or adaptive MVT. Unset or zero retains the r52c agreement word, frames, base 3434 and configured marginal price. The production control uses `TF_DS_TREE_MVT_COSTS=3130` µs, i.e. 313 ticks.
* Rank 0 uses the verification downshift predicate, including the opening token before commit, the minimum thinking length, the closing token and any still-active thinker in the drafting cohort. A future cohort change can make the price stale. Verification independently checks the actual windows. The price never changes loop depth.
* Startup word 9 bit 7 selects the extension. When both ranks select it they compare a second, exact 64-bit price word once. All four overrides are integers in **10 µs**. `TF_DS_TREE_MVT_T1_BASE` and `TF_DS_TREE_MVT_T2_BASE` accept 1..4080. `TF_DS_TREE_MVT_T1_DELTA` and `TF_DS_TREE_MVT_T2_DELTA` accept 1..1023. A custom pair can reverse the ratio ordering.
* The first depth nibble reserves bit 3 for T2. Limits remain 1..5 after untagging. Adaptive uniform frames stay zero. Both ranks stage the price in the high 32 bits of the first limit in the existing input upload. The new initializer saves it before the primary overwrites the slot. A stale image lacks the required symbol. No new per-round transfer, allocation, collective or launch is needed.
* `TF_DS_TREE_PATH_SAMPLE=1` independently skips unvisited rows in rank 0's CPU sampler. The seed, absolute position, logit row, token key, stopping limit, branch counts and bonus are unchanged. The full logits transfer still occurs. Both features default off. Neither changes the greedy linear path with `TF_DS_TREE_TEMP_ONLY=1`.
* The proposal graph test alternates T1/T2/T1 for steps 1..5 and S=1..4. There are exactly 10 possible fixed pooled keys through S=2 and 20 through S=4, identical to r52c. The separate verification LRU still keys by rows, context bucket, stretch, mode and loop parameters. Prices add zero dimensions. Different admitted row counts can change which existing keys are visited. The r52c MS2 logs on both ranks report 64 and 128 kept. The r53 live peak and evictions under `GRAPH_CAP=384` require a trace.

## Derivation and limits

Use R = S + K rows and E = S + sum of admitted path probabilities. For candidate gain g, accept iff `g × (base + (R−1) × delta) > E × delta`, subject to tau, depth, parent, per-stream and total caps. This exactly compares the old and new rates under the affine model. At a tie stop. Q35 represents each eligible binary32 gain exactly. Even at base 4080 and delta 1 the threshold exceeds 2⁻¹². Both unsigned products fit under 2⁵⁰. The kernel comparison uses no division or FP64.

The local calibration script `track4-r38-profile/run_r38_grand_slam.sh` supplies both 16-row tables. The current `draft.zig` default and `wave-r39-r37v3/sweep.json` supply 3.5 ms per DSpark pass plus the historical 0.7 ms tree charge. These are assumptions for r53. The older 30.14 ms T2 intercept explains 3434. Adding 4.2 ms to the current 22.8/29.0 ms first rows gives 2700/3320 ticks. Rounding the endpoint slopes gives 275/327. The raw tables include negative adjacent increments. Scoring uses all 16 raw entries separately from the affine decision.

| Price | Base | Delta | First threshold S=1 | S=2 | S=4 |
|---|---:|---:|---:|---:|---:|
| r52c | 3434 | 313 | .091147 | .167067 | .286302 |
| T1 | 2700 | 275 | .101852 | .184874 | .312057 |
| T2 | 3320 | 327 | .098494 | .179325 | .304115 |

S roots already price stream count through both R and E. No independent per-stream overhead measurement was available. For identical ordered gains, lower delta/base lowers every threshold and cannot shorten the accepted prefix. Strict growth needs room and a gain crossing the first T1 stop. A single candidate of mass 0.5 passes both. A mass of 0.1 crosses at S=1 only if tau permits it. The default 0.15 masks that first-row difference. With nonincreasing eligible gains, a failed step cannot be rescued by later smaller gains under affine cost. The proof makes no throughput guarantee for noisy timings, incorrect probabilities or different frontiers.

## Offline falsification

The promotion receipts in `r52_tier2a/promo_gate` give 77.22/92.07/125.93 tok/s at S=1/2/4 after promotion. S=1 sampled trails greedy by 4.67% at T1 and 4.73% at T2. Greedy takes device argmax on the linear path. Sampled tree verification returns every row's logits and previously scanned each vocabulary even for unvisited siblings. Sampling can also miss the proposed chain and change subsequent contexts. The similar gaps and different token histories preclude attributing the difference to T2 pricing alone.

The local replay includes all 2,119 training and 281 validation T2 frames (24 and three prompts). There are 176 scenario records. The stock Markov weights are on network storage and were excluded. The aligned proxy gives the measured base softmax's largest mass to the recorded primary where available. Raw leaves the pre-bias logits unchanged. Both use the captured temperature 0.7, top-20, top-p 0.95 target on known prefixes. Unobserved continuation reward ranges from zero to the longest remaining branch. Paired bounds share retained reward and bound only removed nodes. Frame offsets simulate concurrent streams. T1 reuses T2 contexts with T1 costs. These are conditional sensitivity estimates. They do not measure production gains or supply statistical confidence intervals.

| S | Loop | r52c → priced mean rows | Aligned lower-reward estimate | Aligned paired bounds | Raw paired bounds |
|---:|---|---:|---:|---:|---:|
| 1 | T1 | 3.5587 → 3.4555 | −0.81618% | −0.96082…−0.76828% | +0.36797…+0.62328% |
| 1 | T2 | 3.5587 → 3.4875 | −0.43859% | −0.52257…−0.40910% | +0.37269…+0.52101% |
| 2 | T1 | 5.7616 → 5.5480 | −0.10554% | −0.25643…−0.07441% | +0.25247…+0.58969% |
| 2 | T2 | 5.7616 → 5.6370 | −0.09543% | −0.14322…−0.07454% | +0.39747…+0.41994% |
| 4 | T1 | 9.3203 → 9.0605 | −0.07145% | −0.10789…−0.03945% | +0.38087…+0.53109% |
| 4 | T2 | 9.3203 → 9.1174 | −0.23283% | −0.25195…−0.20982% | +0.06520…+0.16343% |

* The S=4 rows compare against **MS4 fixed MVT**. It needs +4.44555% over 120.57 to beat the measured MS2 125.93 on the promotion mix. Sharpening delta by 25/50/75/100% gave a best held-out T2 upper bound of +3.45674% even with raw logits. Doubling delta at T1 can reach +5.34660% with raw logits but loses at least 2.82394% with aligned primaries. Worst aligned T2 bound was −5.49286%. No robust case for changing MS2 follows. A fully active S=4 batch stays linear under MS2. Smaller opening or draining cohorts can still use trees.
* At T2 S=1, four steps yielded −0.134%/−1.350% for lower/upper reward scenarios, cap 12 yielded −0.282%/−0.342%, and tau 0.10 gave +0.199%/+0.233% but reversed sign with raw proposals. At S=2 four steps gave +0.568%/−0.259%. These compare with r52c, holding pass cost fixed. The full block forward still runs. Adding 2.8 ms to both price intercepts alone nearly reproduced the T2 control. Leave steps, width and tau unchanged.
* Path sampling alone saves an estimated 32.01–34.11% of vocabulary scans at S=1 and 22.67–24.52% at S=2 using the aligned validation proxy. Per **assumed** 100 µs of exposed CPU time per avoided scan, the live-rate sensitivity is +0.362…0.398% T1 and +0.257…0.282% T2 at S=1, +0.330…0.366% T1 and +0.282…0.312% T2 at S=2. This scales the supplied aggregate rate by saved scans per emitted token. Only GB10 timing can establish exposed CPU time.
* Local x86-64 CPU, 129,280 logits, 64 seeds, medians of seven alternating trials. One-row eager/path 97,433/97,202 ns, three rows visiting two 292,865/194,912 ns, seven visiting three 685,462/294,019 ns. Identical hashes in every trial. The unit test covers 1,536 combinations of seeds, temperatures and path limits including ties and branch hits.

## Verification and reproduction

The Wireproof composition digest is `88a291496625222fe6ff47b8c208ce373bc070c8f4352e0e65e12902e7ed38a4`. The statement lock digest is `c6fbcf9ab7918575de1dc3b21f922446baf13c12fc2785913c914109687e536d`. Validation was clean. Lean 4.35.0 verified all 11 statements using only standard axioms. Faults 8/8 with 0% false positives. Numeric 8/8 including 31,520 original and 1,458 depth comparisons, 486 strict threshold crossings and zero errors.

On RTX 2070 SUPER sm_75, 20 r52c control cases matched all 12,640 bytes. Alternating graph replay passed both prices, extremes, equality and one-ULP tests. Across 1,024 seeded frontiers at three prices, 7,680 trees matched scalar search. Varying legacy prices, T1 and T2 gave 8,807/7,853/7,965 rows. T2 expanded 96 frontiers and shortened zero. The 12 indexer and 64 attention/commit cases passed with maxima 2.75e−4 and 0.001557 respectively. The x1/x4 attention check matched all 7,077,888 bytes. Focused graph memcheck and racecheck reported zero errors and hazards.

Zig 0.17.0 passed 25/25 steps, 729/737 tests with eight skips. The AArch64 install passed 62/62. The engine and lanes use ReleaseFast. The project keeps the HTTP wrapper ReleaseSafe. The unrelated prefill attention source warns about an unused SMEM_MAX. Installed and verbose sm_121 SASS match after removing the ptxasOptions metadata. All 20 kernels have zero stack, spills and LDL/STL. MVT init/depth init/step use 16/16/38 registers, 32 threads each, static 50% resident warp ceiling at 24 blocks per SM. One pooled step launches one block. This ceiling is not measured utilization.

From the worktree on a local Linux CUDA host with the pinned Zig and NVCC, use the following commands.

```bash
export UV_OFFLINE=1 OMP_NUM_THREADS=2 PATH="$HOME/.local/bin:/opt/cuda/bin:$PATH"
ZIG="$HOME/work/spark-tfq3-20261125/ext/zig-x86_64-linux-0.17.0.unpack/zig-x86_64-linux-0.17.0/zig"
NVCC=/opt/cuda/bin/nvcc
M=wireproof/models/gb10_joint_spec_prefill_roofline
D=zig/src/families/dsv41
CU=zig/kernels/cuda/dsv41_tree_attn.cu
T=$(mktemp -d /tmp/r53-track-c.XXXXXX)
K="$HOME/work/spark-tfq3-20261125/ext/fork-py-tp2/src/tensorfold/families/deepseek_v41/cuda/kernels.py"
S="$HOME/.gemini/antigravity-cli/brain/61570494-2c4c-473f-9ec5-f410d33ecbaf/scratch"
R="$S/p1-mtp-t2/replay"
wireproof validate "$M/child.json"
wireproof bench-faults "$M/child.json"
wireproof verify "$M/child.json" --lean-file "$M/proofs.lean" --lean lean
wireproof test-numeric "$M/numeric/check_spec.json" --composition "$M/child.json"
"$ZIG" fmt --check "$D"/{draft,lanes,model,tree_gpu,tree_spec,tree_sample_bench}.zig
TF_DS_TEST_PF_TBO=1 "$ZIG" build test --cache-dir .zig-cache/r53-final -j4 --summary all
"$ZIG" build install native dsv41-tree-fatbin -j4 -Dtarget=aarch64-linux-gnu.2.39 -Doptimize=ReleaseFast -Dnvcc="$NVCC" -Dtree-nvcc="$NVCC" -Dsm=121 --summary all
"$NVCC" -O3 --gpu-architecture=sm_121 --ptxas-options=-v --fatbin "$CU" -o "$T/dsv41_tree_attn.fatbin" 2>"$T/ptx121"
cuobjdump -sass zig-out/fatbin/dsv41_tree_attn.fatbin >"$T/install.sass"
git show 8238feda4:"$CU" >"$T/control.cu"
"$NVCC" -O3 --gpu-architecture=sm_75 --cubin "$CU" -o "$T/tree75.cubin"
"$NVCC" -O3 --gpu-architecture=sm_75 --cubin "$T/control.cu" -o "$T/control75.cubin"
uv run --offline --no-project --python /usr/bin/python3 python -B "$D/tree_cuda_test.py" "$T/tree75.cubin" "$K" --r52-cubin "$T/control75.cubin"
uv run --offline --no-project --python /usr/bin/python3 python -B "$D/tree_cuda_test.py" "$T/tree75.cubin" "$K" --stress-mvt
for tool in memcheck racecheck
do
  uv run --offline --no-project --python /usr/bin/python3 compute-sanitizer --target-processes application-only --error-exitcode 86 --tool "$tool" --kernel-name kns=tf_tree_mvt_ /usr/bin/python3 -B -c 'import sys; sys.path.insert(0,sys.argv[1]); import tree_cuda_test as t; d=t.Driver(t.Path(sys.argv[2])); t.test_mvt_graph_boundary(d); t.test_mvt_graph_boundary(d, priced=True)' "$D" "$T/tree75.cubin"
done
"$ZIG" run -OReleaseFast -lc "$D/tree_sample_bench.zig"
uv run --offline --no-project --python /usr/bin/python3 python -B "$D/tree_depth_replay.py" "$R" >"$T/scenarios.jsonl"
```

## Tier 2a single-toggle matrix

Coordinator only, isolated two-rank window. Use matching r53 binaries and tree image on both ranks with the existing r52c weights, adapter, RoCE and pool settings. Hold the 5 GiB hard memory floor. Use the same tokenized AIME I 07/09/15/14 request order, fixed seed, `max_tokens=3072`, `loop_depth=2`, temperature 0.7 then 0, top-k 20 and top-p 0.95. Repeat each pair at parallelism 1, 2 and 4. Include the same first prompt at x1 and x4. Run each line on both ranks in lockstep. Pass in the normal rank-specific paths and request fixture. Keep hashes enabled for parity, then use the same environment with the existing phase-speed harness and hashing disabled.

```bash
r53_rank() {
  env -u TF_DS_TREE_MVT_T1_BASE -u TF_DS_TREE_MVT_T1_DELTA \
    -u TF_DS_TREE_MVT_T2_BASE -u TF_DS_TREE_MVT_T2_DELTA \
    TF_DS_TREE_SPEC=1 TF_DS_TREE_TEMP_ONLY=1 TF_DS_TREE_MAX_STREAMS=2 \
    TF_DS_TREE_MVT=1 TF_DS_TREE_MVT_COSTS=3130 TF_DS_TREE_MVT_ADAPTIVE=0 \
    TF_DS_TREE_MVT_DEPTH="$1" TF_DS_TREE_PATH_SAMPLE="$2" \
    TF_DS_TREE_FATBIN="$KIT_DIR/dsv41_tree_attn.fatbin" \
    TF_DS_LOOP_THINK_ONLY=1 TF_DS_LOOP_MIN_THINK_TOKENS=1024 \
    TF_DS_GRAPH_CAP=384 TF_DS_SAMPLED_CAL=0 TF_DS_DRAFT_TEMP_SCALE=1 \
    TF_DS_MARKOV_TOPK=0 TF_DS_HYBRID_SPARK=0 TF_DS_PF_TBO=0 \
    TF_DS_PF_GATHER_FP16=1 TF_DS_IDX_SPLIT_BALANCED=1 TF_DS_TFQ3_SHARED_JOIN=1 \
    TF_DS_TFQ3_PF_SHARED_OVERLAP=1 TF_DS_PREFILL_INTERLEAVE_CHUNK=352 \
    "$BIN_DIR/tf-dsv41-lanes" "$MODEL_DIR" "$CACHE_DIR" "$RANK" 2 "$MASTER_IP" "$PORT" "$KIT_DIR" \
    --requests "$REQUESTS" --parallel "$PARALLEL" --streams 4 --pool "$POOL" --drafts 1 \
    --graphs 1 --graph-cap 384 --engram "$ENGRAM_DIR" --token-map "$TOKEN_MAP" \
    --rdma "$RDMA_DEVICES" --logits-sha 1
}
r53_rank 0 0
r53_rank 0 1
r53_rank 0 0
r53_rank 1 0
r53_rank 0 0
```

Compare against the promoted binary too. Separate token windows 100..950 and 1150..3072. Report actual loop depth, aggregate and per-stream rates, committed tokens per verify, row histograms, graph evictions and stalls over 250 ms. Require token parity at both temperatures, x1/x4 keyed parity and byte-identical lc15/kl50 before considering promotion. A prompt ending thinking early must be excluded from a pure deep interval. Keep the two switches isolated.

## File and artifact inventory

* `54a828a77` moved the model to `wireproof/models/gb10_joint_spec_prefill_roofline/` and retained `r52_wireproof/gb10_joint_spec_prefill_roofline` as a relative link. The model contains `child.json`, `lock.json`, `proofs.lean`, `numeric/check.py` and `numeric/check_spec.json`.
* `870f3352c` updated `zig/kernels/cuda/dsv41_tree_attn.cu` and the files `draft.zig`, `lanes.zig`, `model.zig`, `tree_gpu.zig`, `tree_spec.zig` and `tree_cuda_test.py` in `zig/src/families/dsv41/`.
* `60809e9b8` updated `zig/src/families/dsv41/lanes.zig` and `zig/src/families/dsv41/tree_spec.zig` and added `zig/src/families/dsv41/tree_sample_bench.zig`.
* `zig/src/families/dsv41/tree_depth_replay.py` reproduces the sensitivity analysis in `r53_joint_spec_prefill.md`.

Local build artifacts remain untracked. SHA-256 values for this build follow.

```text
dbbbf65637975a68529f91831d6a2f3d5ab886ca875c96f8474889679cf53b22  zig-out/bin/tf-dsv41-lanes
35b4dcc0c6a9bb6be8b339ed4d26b7ac6323becf5ee57c32cf8af0c405d548bb  zig-out/native/bin/tensorfold-native
79f7a2262d10c0a5340489b36383aa3ffa299e4767d68beafd3d1d7abbeb4528  zig-out/fatbin/dsv41_tree_attn.fatbin
```
