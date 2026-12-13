# ScientistTwo · r55 mapped tree targets

**Tier 2a candidate, default OFF.** Base `r54/integrated` at `3ec641014d20d1489bf487435a91bfea62ce1030`. Set only `TF_DS_TREE_MAPPED_TOPK=1` for treatment. The testable prediction is at least 5% less time in rank-zero sampled target readout. The central scenario gives **0.50–0.85%** more decode throughput. It clears the subsystem screen only. All speed figures for the new path are projections. The local GPU ran correctness checks only.

## Exploration ledger

The lab backlog, experiment ledger and Wireproof registry motivated a fixed-reward test. The [cross-domain ranking](receipts/ranking.txt) places `gb10_round_latency.T_tree → spec_tree_speedup_ratio.T_tree` third, with guaranteed port containment. The registry grew during the search from 54 maps and 4,664 feasible links to 56 and 5,153. The link kept its rank. I used the timing idea from `gb10_speculative_tree_bridge` and wrote new parents and proofs. No private prompts or weights are needed for the numeric screen.

I left keyed prices alone. The r54 ledger reports 47.47 → 45.95 tokens/s at paired 0.7 over 3K, within the reported ±3.7% A/A2 spread. The supplied 2.77 → 2.08 drafts/round warrants matching proposal counts. Changing prices would confound this comparison. I also excluded r53c depth pricing and the earlier dense variants. The r31b DW_V8 result increased residency while forward time rose from 50.09 to 50.60 ms. DENSE_V4 took 50.13 ms.

For screening, use the [archived r38 breakdown](../../../r54_keyed_frontier.md) at five rows. With fixed work, removing Δ µs from 49,500 µs gives throughput gain Δ/(49,500−Δ). A 2% gain needs 49,500/51 = 970.588 µs, equivalent to 252.696 MiB at 273,000 B/µs. Streaming 1–2 GiB takes at least 3,933–7,866 µs at that rate. A full 18 MiB reservation in 24 MiB L2 can avoid at most 69.137 µs of DRAM service per extra sweep of those bytes at peak bandwidth. The scenarios below assume exposed savings. L2 bandwidth was unavailable, so 1 TB/s is a sensitivity point and infinite L2 bandwidth gives a second bound.

| Rank | Mechanism and assumptions | Screen and falsification threshold |
|---|---|---|
| 1 | GPU bucket maxima and a mapped result buffer replace full FP32 readback and host scans after verification. | Retain for a ≥5% readout test. Kill if the matched readout and 2% throughput tests both fail. See the four cells below. |
| 2 | Persist four complete router matrices, 4 × 384 × 5,120 × 2 B = 15 MiB. Assume one extra hit per byte and 1,000 µs routing. | DRAM 57.614 µs less L2 15.729 µs gives 41.885 µs, 4.19% routing and 0.0847% throughput. Even perfect residency needs >2.0657 TB/s L2 to save 50 µs at this reuse. Infinite L2 gives just 57.614 µs. Defer pending measured reuse and bandwidth. |
| 3 | Expose PDL overlap at four adapter boundaries per recurrent layer (QKV, Q, WO, shared) × 12 layers, assuming 0.8 µs per pair. | 38.4 µs, 1.07% of 3,600 µs adapters and 0.0776% throughput. Reject below 180 µs or 3.75 µs/pair at this coverage. |
| 4 | Replace two captured DSpark result transfers with mapped writes at S2, five steps. Payload 2 × (6 × 8 + 5 × 4 + 216) = 568 B. Allow 3 µs issue cost per copy. | 6 + 1,136/273,000 = 6.004 µs, 0.172% of 3,500 µs draft and 0.0121% throughput. Needs 175 µs. |
| 5 | Stream cold TFQ3 loads with evict-first and protect a 256 × 4 + 64 × 8 B lookup table. Allow even one avoided full refill twice per layer over 52 layers. | 159,744/273,000 = 0.585 µs, 0.00230% of 25,400 µs MoE and 0.00118% throughput. Needs 1,270 µs, about 331 MiB in redundant traffic. No evidence of those repeated misses. |

These are scenario rejections. An actual miss trace or exposed launch gap can change them. The driver header has separate stream and graph-node access-window attributes. The Zig manual graph builder rejects PDL, cluster and cooperative attributes, while draft uses stream capture. I assumed no automatic policy inheritance. Dense3 already uses PDL, the X3LD epilogue signals dependents and TFQ3 waits. The final router CTA publishes results. Changing producer readiness without a proven independent prefix risks consuming incomplete data. The existing BF16 sampler also cannot substitute for the FP32 target and FP64 host chooser.

## Bounded top-k transfer

The [dispatch](../../../zig/src/families/dsv41/lanes.zig) runs after tree verification and before commit. OFF uses the original dense draws and never resolves either new kernel. ON loads the new symbols only on rank zero. The fast path requires path sampling, every active window sampled with 1 ≤ top-k ≤ 20, and 2,560–131,072 vocabulary entries. Greedy still uses the original argmax. Mixed and unsupported batches take the dense path. Use the matching tree image for ON.

1. [Peaks](../../../zig/kernels/cuda/dsv41_tree_attn.cu) partitions a row into 1,024 buckets of 128 adjacent tokens with zero padding keys. Each warp ranks four values per lane. Finite FP32 values use the existing monotone integer transform with canonical zero, followed by complemented global token ID. Two unsigned warp maxima select the high word then the low word among tied lanes. The sm_121 image has two REDUX.MAX instructions. The sm_75 path uses shuffles.
2. One collect CTA per row sorts the 1,024 maxima. The twentieth maximum witnesses twenty distinct qualifying tokens. Every discarded bucket has maximum below that pivot. Rescan the twenty winning buckets, compact all qualifying original bits and IDs in shared memory and publish up to 64 pairs per row. A nonfinite anywhere wins with a reserved sentinel. Invalid counts or overflow discard the **entire** result and run the original dense readout. CUDA errors propagate.
3. [TargetBuffer](../../../zig/src/families/dsv41/tree_gpu.zig) reuses 8,192 B of the dead draft partials per row, within the existing 12,288 B. The two ordinary launches follow verification on the same stream outside capture. A stream synchronization precedes any CPU read. The buffer uses at most 16 × 520 = 8,320 B of lazily allocated mapped host memory, freed at teardown. No host atomics, new graph keys, cache-limit changes, new rank messages or expert layout changes. The 385-entry fused shared-expert layout stays intact.
4. Only realized path rows enter the existing host chooser. Sorting by value then global ID removes any dependency on compaction order. The same FP64 scaling, pairwise normalization, top-p, min-p, seed, absolute position and keyed Gumbel comparison apply. This keeps the original sampling arithmetic.

The [seven Lean statements](proofs.lean) cover packed integer order, bucket pruning, witness count, exact prefix, expected savings and both gates. They assume correctly ordered float words, distinct witnesses forming a sublist of descending keys, correct maxima and the same subsequent choice function. They do not verify CUDA execution, the host math library, hardware timings or end-to-end model outputs. [Wireproof](receipts/formal.txt) validated both parents and the child, detected 8/8 injected faults with zero false positives, regenerated the lock, checked 7/7 proofs with Lean 4.35.0 using standard axioms only, and passed the numeric spec. The exhaustive 9-token analogue covers all 19,683 ternary inputs, including 1,698 overflows.

## Fixed reward renewal

Use µs throughout this table and convert all times together for the SI ports. For N batches, R physical rows and P realized path draws, model the dense copy plus scan as D, attempt as A, mapped service including fallback as M and common draw time as G. With wall time T and unchanged accepted tokens, Δ = D − M. Readout qualifies when 20(M + G) ≤ 19(D + G). Decode qualifies when 51Δ ≥ T for positive times.

```text
D = 2 R × 517120 / 273000 + P × scan
A = R × (517120 + 2 × 8192 + 10240 + 520) / 273000 + N × tax
M = A + (1 − f) × 2 P + f × D
G = 3 P
Δ = (1 − f) × (D − 2 P) − A
```

The two dense transfers in the byte model are the source read and destination write of one copy. The attempt charges cold DRAM even for the partials and rescan. The logical CPU payload on a successful row drops from 517,120 B to at most 520 B (994.46× smaller). The 16-row working set of logits, peak keys and mapped records totals 8,413,312 B. It fits in 24 MiB L2 without requiring any of the 18 MiB persisting allowance. Co-resident tensors can still evict it.

On the specified 48 SMs, 1,536 threads and 65,536 registers per SM permit at most six 256-thread peak blocks per SM at 15 registers/thread. At 16 rows the 2,048 peak blocks need at least eight waves. Collection uses 47 registers/thread, 9,956 B static shared by ptxas (10,980 B reported in the image), below the 101,376 B block limit. Just 1–16 SMs can collect concurrently. Serial radix passes, mapped stores, launch and fence cost all matter. The central 40 µs residual budget per batch is 87,360 clocks at 2,184 MHz.

The central assumptions are 100 µs per exposed host row scan (the r53 path-sampling sensitivity), 2 µs compact preparation, 3 µs common draw and f = 10% fallback with representative batch costs. Real fallback can correlate with row width and logit clustering. A permanent nonfinite mask would force 100% fallback. Adjacent runs of high-scoring vocabulary entries can exceed 64 survivors. Measure the complete path including all retries.

| Streams | Temp | Saved µs/batch | Readout reduction | Decode gain | Max tax for 5% readout, µs |
|---|---|---:|---:|---:|---:|
| 1 | 0.7 | 222.07 | 70.628% | 0.504% | 246.35 |
| 1 | 1.0 | 216.97 | 70.373% | 0.496% | 241.55 |
| 2 | 0.7 | 454.11 | 76.775% | 0.850% | 464.54 |
| 2 | 1.0 | 446.14 | 76.661% | 0.840% | 457.04 |

The [rechecked source hashes](receipts/inputs.sha256) are relative to the worktree root. The [four rows of input](numeric/cells.json) use the [frozen keyed transitions](../gb10_keyed_frontier/numeric/heldout.json) at keys `streams/temp/1/1`. For each tuple (old width, r, count, c, n, loss), sum (count, r × count, n, 10 × (ticks[r−1] + 420) × count) using the [r38 tick vector](../gb10_keyed_frontier/numeric/check.py). Each cell has 8,992 batches. Known commitments n proxy the visited rows, with unknown suffixes censored. The 4.2 ms charge covers draft and tree. The wall proxy predates live r54. The [numeric sweep](receipts/numeric_stdout.txt) crosses scan = 10/25/50/100/200 µs, tax = 10/40/100/300 µs and fallback = 0/10/50/100%. Of 320 scenarios, 160 clear 5% readout and 158 lose time. This sensitivity makes GB10 measurement essential.

## Local evidence

- Zig 0.17.0 format check passed. The [clean test run](receipts/zig-test.txt) enabled the GPU fixture and PF TBO, with 747 passes and nine skips. The CPU test compares 1,280 keyed tree walks varying seed, top-k, temperature, top-p and min-p.
- On RTX 2070 SUPER the production Zig readout consumed 43 rows after eight graph replays which overwrite the shared scratch. Vocabularies included 129,279, 129,280 and 131,072. Every top-20 ID and returned FP32 bit pattern agreed with the dense reference. Draws matched. Signed zero, 20/64/65 survivors, invalid width and nonfinite fallback were checked. An initial test upload used a different stream and intermittently exposed stale logits. Ordering the upload on the tested stream fixed the fixture. Ten repeats and a [ReleaseFast run](receipts/release-sm75.txt) passed. For the latter, use the same focused Zig test command with `-OReleaseFast`. [Memcheck](receipts/memcheck.txt) and [racecheck](receipts/racecheck.txt) reported zero errors and hazards.
- [Control comparison](receipts/control.txt) matched 12,640 packed bytes across 20 builder configurations against the base image. Both MVT graph boundary variants passed. [Keyed replay](receipts/keyed.txt) covered 720 synthetic trees, 1,490 rows and 960 graph launches. These tests exercise graph ordering and existing tree behavior. They cannot establish production graph-cache occupancy.
- [SASS audit](receipts/sass.txt) compares every installed fatbin in this build against a clean archive of the base. The other 23 dumps match byte for byte. All 21 previous tree entries have identical instruction words. Across 24 files that is 144 unchanged entries and two additions. The [ptxas log](receipts/ptxas.txt) and [resource dump](receipts/resources.txt) give zero stack, spills, local bytes and LDL/STL across all 23 tree entries. The standalone verbose cubin and installed tree have matching instruction words.
- The [cross-build record](receipts/cross.txt) covers the AArch64 GNU 2.39 ReleaseFast lane engine and sm_121 fatbins. The build system selects safe optimization for the native wrapper. [Artifact hashes](receipts/artifacts.sha256) name installed files from the repository root and transient test files by their scratch basenames. [SHA256SUMS](receipts/SHA256SUMS) covers the dossier and receipts relative to this directory.

The [second build](receipts/rebuild.txt) reproduced the lane and tree hashes. Five digits in a generated internal symbol in the unchanged qmm_group fatbin varied. Replacing just that symbol makes the two native wrappers byte-identical. The installed SASS audit also passed on this rebuild. Use the same binary on both ranks and both arms.

Run [local.sh](local.sh) from the worktree root on a disposable sm_75 test host with Zig, CUDA, Lean, Wireproof, uv and the system Python installation with CUDA PyTorch. It uses a fresh temporary directory for the baseline, certificate, cubins, build outputs and audit. The script prints that directory for inspection. Verify the archived dossier separately with `(cd wireproof/models/gb10_sm121_decode_mapped_topk && sha256sum -c receipts/SHA256SUMS)`.

## Tier 2a handoff

The coordinator owns this gate on two exclusive, disposable GB10 ranks. No live run or rollout was performed. Use the reviewed bin-r54 environment, same 72.36 GiB r51-r39dropin-ldlq-37L pack with the 385-expert join, matched patch, kernel kit, loop adapter, Engram, pool, sharding, graph replay, RDMA settings and clocks. Use separate disposable caches and test ports. Monitor both ranks continuously and abort below 5 GiB MemAvailable. The script checks available memory at startup only.

First match candidate OFF to the bin-r54 reference on prompts, greedy and seeded output arrays, stops, draft counts and quality checks. Then use **one binary and one tree image** for both arms. The [lane command](tier2a.sh) fixes keyed MVT, MS=2, path sampling, sliced CRC, the r53 guard, loop depth 2, graph cap 384, top-k 20, top-p 0.95 and seeds 9011+i. It disables spill for the isolated lane measurement. Only `TF_DS_TREE_MAPPED_TOPK` changes between arms. Keep price overrides, external captures and profiling clocks unset.

Supply the rank-local `BIN_DIR`, `TREE_IMAGE`, `KIT_DIR`, `MODEL_DIR`, `CACHE_DIR`, `MASTER_IP`, `PORT`, `POOL`, `ENGRAM_DIR`, `TOKEN_MAP`, `RDMA_DEVICES` and `RANK` (0 or 1). Use identical tokenized `REQUESTS` JSON on both ranks with AIME I 07, 09, 15, 14 in order for 0.7, and the archived Deep quadruplet for 1.0. Export `AIME_REQUESTS` and `DEEP_REQUESTS` to point to those files. Use the existing paired launcher to execute this sequence in lockstep on both ranks, stopping both on failure. Every command takes arm, streams, temperature, length, profiling and repetition. Each rank needs a fresh result directory.

```bash
set -euo pipefail
export RUN=$(mktemp -d)
echo "$RUN"
M=wireproof/models/gb10_sm121_decode_mapped_topk
pair() {
    local s=$1 t=$2 len=$3 profile=$4 rep=$5 first=$(($5 % 2))
    export REQUESTS="$AIME_REQUESTS"
    if [[ $t == 1.0 ]]; then export REQUESTS="$DEEP_REQUESTS"; fi
    for arm in "$first" "$((1-first))"; do
        bash "$M/tier2a.sh" "$arm" "$s" "$t" "$len" "$profile" "$rep"
    done
}
for rep in 0 1 2 3 4 5; do
    for s in 1 2 4; do
        pair "$s" 0 3072 0 "$rep"
        pair "$s" 0.7 2048 0 "$rep"
        for t in 0.7 1.0; do
            pair "$s" "$t" 3072 1 "$rep"
            pair "$s" "$t" 3072 0 "$rep"
            if [[ $s != 4 ]]; then pair "$s" "$t" 1152 0 "$rep"; fi
        done
    done
done
```

The script saves input and binary hashes, full reply arrays, reasons, rounds, draft/accept counts and logs. A local stand-in exercised 264 invocations per rank plus injected reply drift, eviction and inactive treatment. Those checks only validate the runner. S4 should bypass tree sampling while all four streams are active. A trailing smaller cohort can qualify.

### Score and reject

1. **Parity first.** Require equal input hashes, both ranks in agreement and exact paired equality of replies, stop reasons, steps, rounds, drafted and accepted counts. Require matching eligible rows and rounds in the profile logs. Check greedy bit equality and keyed x1/x4 prefixes. Inspect the paired 0.7 3K drafts/round explicitly. Reject any policy or quality drift. Run the separate matched lc15 teacher-forced check on baseline, OFF and ON. Require byte-identical 15 × 129,280 × 4 = 7,756,800 bytes of FP32 logits, identical SHA-256 and KL = 0. Compare KL50 as in r54. A lane prompt hash alone is insufficient.
2. **Activation and graphs.** For profile 1 check `r55_graph_rank` on both ranks, cap 384, 1–384 entries and zero evictions. Require no new graph keys, CUDA or communication errors, layout changes, memory-floor violations or rank skew. Report rank-zero `mapped / r55_target_rounds`, with zero OFF and positive ON in each intended S1/S2 cell. Include all retries. Inactive treatment is inconclusive.
3. **Primary endpoint.** Discard rep 0. Within each of the four S1/S2 × 0.7/1.0 cells compute the median of five paired reductions in `readout_ns / r55_target_rounds` at 3,072. This timer includes first allocation, launches, synchronization, fallback, selection and path assembly after verification. Require ≥5% median reduction with at least four wins out of five per cell for a subsystem pass.
4. **Throughput and side effects.** Use profile 0 wall seconds from the rank-zero summary. For still-thinking streams of matched depth and identical prefixes, late throughput is `1920 × S / (seconds3072 − seconds1152)`. Also report full-run and 2,048-token aggregate and per-stream rates. The independent throughput pass is ≥2% median late gain with four of five wins per intended cell. Reject if neither endpoint passes, if any full-run, greedy, S4 or prefill median regresses >1%, if p95 token gaps grow >5%, or if new attributable stalls exceed 250 ms. Report all paired results. Early EOS, mismatched depth or clock drift invalidate the timing comparison.
5. **Served controls.** Use the [r54 isolated server guard procedure](../../../r54_keyed_frontier.md#tier-2a-handoff-for-the-coordinator) with separate empty spill allocations, sliced CRC and keyed MVT kept ON, the candidate native wrapper and matching tree image. Change only the mapped toggle, label logs by arm and keep the same salt. Confirm actual token timestamps and depth, the r53 budget and forced-close behavior, and no new stalls or quality failures. Fixed-length lane runs alone cannot check those conditions. Replicate on independent prompts before any promotion decision. Restore OFF in the test allocation on any failure.
