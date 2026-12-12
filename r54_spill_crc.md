# ScientistTwo · r54 · Faster verification of durable KV hits

**Disposition.** Ready for an isolated two-GB10 trial. Base `328decdac`, branch `r54/open-prefill-kv`. The prototype changes CPU checksum service during disk restores only. The primary local result is **55.36% lower median paired store latency at 45,056 restored tokens**, with identical block and snapshot bytes. No live service was run or changed. Two-rank latency, model KL, decode, power and memory headroom still require measurement.

## Exploration ledger

I ranked 54 registry maps with `wireproof rank-connections ... --cross-domain-only --top 25`. There were 4,664 feasible links out of 16,409. The parallel/serial pipeline and spill rent-or-buy connections suggested separating work saved from time saved when another path can take over. I checked the lab backlog and 68 ledger entries, including the negative TBO, async Engram, mHC, dense, TFQ3 and io_uring results.

The often-quoted 733 ms comes from the lab ledger entry `r31b-roce-mtu-4200`, 77 chunks. Its 733.124 ms includes 324.474 ms MoE, 46.526 + 48.073 ms gathers, 10.29 ms Engram exchange and 15.066 ms Engram reads. The later `r33b-fp8-atomic-acc-eval` reports a post-r33 rank-1 profile over 55 chunks averaging 624.8 ms. MoE used 275.32 ms, attention 170.58 ms (Q 43.39, WOA 52.80, core 53.66, index 18.18), gathers 86.36 ms, mHC 58.35 ms and Engram 33.54 ms. No separate reliable all-reduce or spill interval was available. The profiles predate r38 FP16 gather and r39 balancing. At the supplied 3,541 tok/s, 2,048 tokens correspond to 578.37 ms on average, with no stage attribution. The r44 N=2 record is 222.7 ms max stall.

Source checks covered `prompt.zig` (NCCL prefill gather and index splits), `exl3_prefill.zig` (M tiles), `rdma.zig` (decode rings), the sparse MLA and plane kernels, `spill_state.zig`, `spill_tier.zig` and the core store. No change to RoCE, tensor math, 385-expert layout, layer widths, graph capacity, KV ownership or admission policy.

| Rank | Hypothesis and falsifier | Outcome |
|---|---|---|
| 1 | Bridge the linear IEEE recurrence to the max of restore dependency paths. Shorten both the repeated snapshot scan and the per-block serial dependency. Require ≥5% paired median at 22 and 32 blocks and no byte drift. | Selected. The fastest preliminary standalone scalar scan took 12.694 ms on this host. Pricing the larger of two snapshot scans and total CRC service divided by four workers gave 50.41% minimum *modeled* headroom across the preliminary points. Direct paired results below. |
| 2 | Redistribute six contended cuts to eliminate 128-row tile waste without increasing the 352-row maximum. | Rejected. Although 256/2,304 scheduled rows appear removable, each cut must have ≥2,048 − 5×352 = 288 rows. All six require three tiles. 18 → 18, zero saved. Five cuts cannot cover 2,048. This bound applies to six cuts on an M128 path. |
| 3 | Reuse the snapshot scan alone to save ≥5% of aggregate verification work even for the longest hit. | Rejected. Only 2.1405% of serial CRC bytes at 164 blocks. The independent sliced-reader ablation measured 1.48% median extra time saved there. Retain the reuse for short hits where it matters. |
| 4 | Coalesce just the split indexer scoring passes to save ≥5% of full-chunk time. | Rejected for the profiled mix. Removing all 18.18 ms of index work saves at most 2.91% of 624.8 ms, below 31.24 ms required. This is a screen on the archived mix, not a bound for unprofiled longer contexts. |

## Physical mechanism and certificate

The stock writer persists a whole-snapshot CRC and a section CRC for one exact-span `dsv41.small` section. `TF_DS_SPILL_SLICED_CRC=1` on either rank uses eight read-only 256-entry tables for IEEE CRC-32/ISO-HDLC (reflected polynomial `0xedb88320`) and advances eight bytes per iteration. It checks the whole value, then checks every section value. Only a section with offset zero and length equal to the complete payload reuses the computed result. Partial sections and byte tails are handled independently. The novelty here is combining this exact-range observation with sliced verification in the existing asynchronous reader and testing the resulting two-rank deadline. Slicing-by-eight itself is established.

Unset or `0` preserves the old scalar scans. Invalid flag values fail startup when spill is configured. Writers, fingerprint, persistence format, bytes on disk, slot ownership, failure handling and commit protocol are unchanged. Existing points remain readable by either implementation within a compatible store identity. Keep the genuine build identity when changing binaries. The separate `TF_DS_SPILL_TIMING=1` is a default-off diagnostic in the lanes harness. Its rank-0 `restore_ns` starts after the memory drop and write drain, before the durable probe, and ends after the restore poll, including adoption. It excludes suffix replay, decode and logging.

The Spark Recipe Lab archive `docs/benchmarks/real-world-long-horizon-dsh-baseline.md` §3.1 records 264 O_DIRECT hits, 23,887,872 tokens and a largest hit of 335,872. The replicated geometry in the engine's layout fixture has 890 B/token and a 6,684,672 B snapshot. For this trace the implied 11,664 blocks are 21,260,206,080 B per rank. Verification scans fall from 24,789,712,896 to 23,024,959,488 B, saving 1,764,753,408 B (7.12%). Disk traffic stays fixed. This is a reconstruction from archived counts and r53 code. There is no archived CRC phase timer.

GB10 has 24 MiB GPU L2. A four-block point plus snapshot spans 13.33 MiB, 22 blocks span 44.62 MiB, 32 span 62 MiB, 44 span 82.86 MiB and 164 span 291.45 MiB. The 26 block read slots alone span 45.20 MiB. Only the shortest complete point fits by capacity, and CPU scans give no guarantee of GPU residency. The added CPU table is 8 KiB shared read-only per process. The staging plan stays at 128 MiB, with four pread workers. Unified bandwidth, storage, the slower rank or copies can hide the entire win.

[Wireproof model](wireproof/models/gb10_spill_crc_join/README.md) · [Lean source](wireproof/models/gb10_spill_crc_join/proofs.lean) · [certificate](wireproof/models/gb10_spill_crc_join/certificate.json) · [numeric receipt](wireproof/models/gb10_spill_crc_join/numeric/receipt.json)

| SHA-256 | Value |
|---|---|
| Wireproof canonical composition | `cb31bea176fc4fb7ef4f77671f6608e4751aefcde6dcea065c00320284efcab6` |
| Wireproof canonical statement lock | `f369f95057a85bbe2fccb4d4265eb62caf67a434b76ad1b751600aff526927f3` |
| Raw child.json | `db5cf78752817a7998bdaf6ddaf4b3717e58a7164ba09b6b3fe73441bcfe985b` |
| Raw lock.json | `6f48cfcf5a5fc05f7b765a49f4c997a1e9d18f400d0197f91d099f193935429b` |
| Verified proofs.lean | `3f46839139acb7073311ab10e211f7f712c07c7c7b55f80682d68efc65166958` |

Wireproof 0.1.0 validated with zero warnings. Mutation, emission, locked verification and numeric replay completed. Fault injection caught 8/8 with 0% false positives. Lean 4.35.0 verified nine locked theorems (five rational, one exact-span and three bit-vector), using only standard axioms. The algebra covers linearity, the eight-term expansion and matching both expected checksums. The concrete packing, generated table and tails are differentially tested. The proofs do not establish implementation correctness by extraction or predict target speed.

For scalar and sliced service times A and B, unchanged path work R, competing maxima P and Q, and added overhead H, the deadline is `max(R+B, Q) + H ≤ 0.95 × max(R+A, P)`. Both new paths must meet it. The numeric run passed 15/15 checks with zero errors in 3,081 independent binascii comparisons or 5,184 deadline scenarios, including 270 bottleneck changes and 12 exact threshold ties. Of the scenarios, 4,016 passed the deadline. The grid is a sensitivity test, not a probability distribution.

## Local evidence and reproduction

Ryzen 9 3900X, Linux on NVMe, Zig 0.17 ReleaseFast, O_DIRECT, four pread workers, 26 read slots and one stock-written point per size. Each arm reopened the store, warmed once, then timed beginRead through endRead including CRC, copying into host buffers and the harness's existing 2 ms small-state poll. Every comparison and slot-drain assertion ran outside the clock. Order alternated over ten pairs per size. These are synthetic bytes with checkpoint dimensions, not model inference or GPU timings.

| Restored tokens | Stock median ms | Opt-in median ms | Median paired reduction | Increment from reusing scan |
|---:|---:|---:|---:|---:|
| 8,192 | 33.192 | 9.219 | 73.06% | 30.47% |
| 45,056 | 37.311 | 16.910 | 55.36% | 5.40% |
| 65,536 | 48.389 | 22.657 | 53.70% | 3.97% |
| 90,112 | 62.225 | 29.314 | 52.17% | 3.08% |
| 335,872 | 209.646 | 101.042 | 51.29% | 1.48% |

All 50 primary pairs improved. The smallest individual reduction was 45.66%. The [CSV](wireproof/models/gb10_spill_crc_join/numeric/paired.csv) records the primary experiment and an independent 50-pair ablation with slicing fixed on both sides. Percentages use median(1 − on/off) for matched pairs. Comparing the medians directly or adding the ablation percentage gives a different quantity. The first point is especially sensitive to the snapshot poll.

The Zig tests cover byte lanes and tails, unaligned buffers, the IEEE check vector, partial blocks, multiple sections, independent corruption of expected whole, section and final-block CRCs, config parsing and simulated two-rank restore under both settings. A separate RTX 2070 SUPER test writes through `Model.SpillDev`, reopens twice, poisons device memory, restores through events, commits and downloads all 16 planes and the small state. Both arms matched all 13,975,552 bytes. This uses the engine's actual copy path with fixture weights omitted.

No serving CUDA kernel changed. The separate optional plane kernel's parity harness had two problems. A zero offset meant “absent” to the CPU fixture. After using a valid aligned offset, 4 of 9 repeat runs still showed inconsistent data at varying offsets. A pageable upload preceded a nonblocking stream launch with no ordering edge. The test now completes the initial upload before starting either harness. On sm_121 the plane kernel uses 40 registers, 0 B stack, 0 spill loads/stores, 0 local bytes and no LDL/STL. Its fatbin SHA-256 is `8910d80325d2253a7d79090427977b3158a0df3ee85296fcb3eda2d1a4494a5a`. No speed inference uses sm_75 timings.

The clean-cache Zig run passed all 25 steps with 743 tests passing and eight skipped. Two pre-existing rank-wire tests hit loopback bind failures during an earlier run. Both passed on the clean rerun without edits to those tests. Zig formatting and diff checks passed. The ReleaseFast host benchmark passed 7/7 and the separate reuse experiment passed 5/5. Each GPU harness passed ten unsanitized repeats and both sanitizer runs with zero errors and zero race hazards (6/6 plane cases and 4/4 focused Zig tests per run).

Run from the root with Zig 0.17 selected by `ZIG`, the CUDA toolkit on PATH, and a disposable local NVMe cache. The model README gives the individual proof commands. The workflow re-emits the template into the scratch run.

```bash
set -euo pipefail
export ZIG="${ZIG:-zig}" UV_OFFLINE=1
export PATH="/opt/cuda/bin:$PATH"
mkdir -p .zig-cache
D=$(mktemp -d "$PWD/.zig-cache/r54.XXXXXXXX")
M=wireproof/models/gb10_spill_crc_join
wireproof bench-faults "$M/child.json"
wireproof run "$M/workflow.toml" --lean lean --run-dir "$D/proof"
"$ZIG" fmt --check zig/src/core/spill/{crc32,store,store_test}.zig \
  zig/src/families/dsv41/{native,port_main,spill_tier,spill_tier_test,lanes_main}.zig
TF_SPILL_TEST_DIR="$D" TF_DS_TEST_SPILL_CUDA=1 TF_DS_TEST_PF_TBO=1 \
  "$ZIG" build test --cache-dir "$D/build" -j2 --summary all
tools/dsv41-zig/check_spill_crc_gpu.sh
"$ZIG" build install native dsv41-tree-fatbin -j4 -Dtarget=aarch64-linux-gnu.2.39 \
  -Doptimize=ReleaseFast -Dnvcc=/opt/cuda/bin/nvcc -Dtree-nvcc=/opt/cuda/bin/nvcc -Dsm=121 --summary all

"$ZIG" test -lc -OReleaseFast --dep tokenizer -Mroot=zig/src/core/root.zig \
  -Mtokenizer=zig/src/core/tokenizer/tokenizer.zig --test-filter 'sliced CRC' \
  --test-filter 'spill CRC' --test-no-exec -femit-bin="$D/bench"
TF_SPILL_TEST_SLICED_CRC=1 TF_SPILL_TEST_DIR="$D" "$D/bench" 2>&1 | tee "$D/paired.log"

# Isolate scan reuse in a disposable copy. The OFF arm here also uses slicing.
mkdir "$D/strip"
cp -R zig/src/core/{spill,direct_io.zig,spill_uring.zig} "$D/strip/"
printf '%s\n' 'test { _ = @import("spill/root.zig"); }' >"$D/strip/main.zig"
sed -i 's/return if (s.cfg.sliced_crc) @import("crc32.zig").hash(bytes) else format.crc32(bytes);/_ = s; return @import("crc32.zig").hash(bytes);/' "$D/strip/spill/store.zig"
grep -Fq '_ = s; return @import("crc32.zig").hash(bytes);' "$D/strip/spill/store.zig"
"$ZIG" test -lc -OReleaseFast "$D/strip/main.zig" --test-filter 'sliced CRC direct' \
  --test-no-exec -femit-bin="$D/strip/check"
TF_SPILL_TEST_SLICED_CRC=1 TF_SPILL_TEST_DIR="$D" "$D/strip/check" 2>&1 | tee "$D/reuse.log"
```

### Build receipts

The final `aarch64-linux-gnu.2.39` cross-build completed 62/62 steps after a rebuild of a test source that changed during an earlier compile. The engine and lanes use ReleaseFast. The project keeps the native HTTP frontend at ReleaseSafe. The following SHA-256 values identify the local artifacts. They were built here and have not been executed on GB10.

| Artifact | SHA-256 |
|---|---|
| tf-dsv41-lanes | `e1362a7bf7efa4f6d592ccefb06535ef5929328f7ba660621116c265995eac99` |
| tensorfold-native | `2165ff09c889d7ae6afbddfc06ff097adad968c1603d62477fc105774e829f4f` |
| dsv41_tree_attn.fatbin | `739e9febbbe8e5b17b90c30c6be69778e8263823243152fa66d6ae5ed9903a5f` |
| AArch64 focused restore benchmark | `8187888449adc7cde2d9f0307f21c45e3da7f68298e6794d8e470f2f0d6d8fd0` |

Commits `984f9cd0b` (model and proofs), `9780559ca` (runtime, timer and tests), `725c4accb` (measurements and receipts) and `d20da0705` (GPU harness ordering and repeat checks) precede this handoff. No push or deployment.

## Tier 2a · isolated two-rank handoff

Coordinator only, in an approved standalone window with two free GB10s. No commands below were run against the Sparks. Never launch beside the live server or use its spill directory. On **each** node load the same reviewed r53 environment, including the 37L checkpoint and patch, adapter, Engram, KV ownership, RoCE MTU 4200, pool, sharding, tree and replay settings. Use the same candidate executable and kit for both arms. Set the normal rank-local `BIN_DIR`, `KIT_DIR`, `MODEL_DIR`, `CACHE_DIR`, `ENGRAM_DIR`, `TOKEN_MAP`, `RDMA_DEVICES`, `POOL`, `MASTER_IP`, `PORT` and `RANK` (0 or 1). The pool must admit 336,400 tokens in a single part. Use the real recipe identity and Engram revision plus the rank-cache SHA or model revision. `NVME_SCRATCH` must be a dedicated disposable directory on local NVMe with free space above the reserve. Keep the existing per-node memory watchdog active for the whole run. Stop the experiment if MemAvailable falls below 5 GiB. Never clear system caches.

The fixture uses five independent deterministic token streams, one cold prime then four disk replays each. A 512-token suffix leaves the intended cut beyond the 128-token replay window. Both ranks run the following Bash from the checkout in lockstep. Each invocation gets its own fresh store. The launch uses the embedded RDMA images. If the approved kit uses external RDMA kernels, set `RDMA_KERNELS` to that same image in both arms. The A/B order repeats ABBA three times. Hold hashes and the timer on throughout. The only varied behavior is `TF_DS_SPILL_SLICED_CRC`.

```bash
set -euo pipefail
: "${RANK:?}" "${NVME_SCRATCH:?}" "${TF_DS_RECIPE_PATCHES:?}" "${TF_DS_ENGRAM_REVISION:?}"
test -n "${TF_DS_RANK_CACHE_SHA:-${TF_DS_MODEL_REVISION:-}}"
[[ $RANK == 0 || $RANK == 1 ]]
run=$(mktemp -d "$NVME_SCRATCH/r54-rank$RANK.XXXXXXXX")
printf 'Rank %s evidence directory %s\n' "$RANK" "$run"
exe="$BIN_DIR/tf-dsv41-lanes"
export TF_DS_ENGINE_ID=$(sha256sum "$exe" | cut -d' ' -f1)
uv run --offline --no-project python tools/dsv41-zig/spill_crc_probe.py fixture >"$run/requests.json"
sha256sum "$exe" "$run/requests.json" "$KIT_DIR/dsv41_tree_attn.fatbin"
rdma_args=()
if [[ -n ${RDMA_KERNELS:-} ]]; then rdma_args=(--rdma-kernels "$RDMA_KERNELS"); fi
arms=(0 1 1 0 0 1 1 0 0 1 1 0)
for i in "${!arms[@]}"; do
  awk '/^MemAvailable:/ {ok = $2 >= 5242880} END {exit !ok}' /proc/meminfo
  scratch=$(mktemp -d "$run/spill$i.XXXXXXXX")
  env TF_DS_SPILL_SLICED_CRC="${arms[i]}" TF_DS_SPILL_TIMING=1 \
    TF_DS_SPILL_PROFITABILITY_GATE=1 TF_DS_SPILL_URING=0 \
    TF_DS_PF_TBO=0 TF_DS_PF_GATHER_FP16=1 TF_DS_IDX_SPLIT_BALANCED=1 \
    TF_DS_TFQ3_SHARED_JOIN=1 TF_DS_TFQ3_PF_SHARED_OVERLAP=1 \
    TF_DS_TREE_SPEC=1 TF_DS_TREE_TEMP_ONLY=1 TF_DS_TREE_MAX_STREAMS=2 \
    TF_DS_TREE_MVT=1 TF_DS_TREE_MVT_COSTS=3130 TF_DS_TREE_MVT_ADAPTIVE=0 \
    TF_DS_TREE_PATH_SAMPLE=1 TF_DS_TREE_FATBIN="$KIT_DIR/dsv41_tree_attn.fatbin" \
    TF_DS_LOOP_THINK_ONLY=1 TF_DS_LOOP_MIN_THINK_TOKENS=1024 \
    TF_DS_THINK_BUDGET_GUARD=1 TF_DS_THINK_RESERVE_FRAC_BPS=500 \
    TF_DS_GRAPH_CAP=384 TF_DS_PREFILL_INTERLEAVE_CHUNK=352 \
    "$exe" "$MODEL_DIR" "$CACHE_DIR" "$RANK" 2 "$MASTER_IP" "$PORT" "$KIT_DIR" \
    --requests "$run/requests.json" --parallel 1 --streams 4 --pool "$POOL" --drafts 1 \
    --graphs 1 --graph-cap 384 --engram "$ENGRAM_DIR" --token-map "$TOKEN_MAP" \
    --rdma "$RDMA_DEVICES" "${rdma_args[@]}" --logits-sha 1 --decode-logits-sha 1 \
    --spill-dir "$scratch" --spill-gib 128 --spill-min-free-gib 50 \
    --spill-staging-mib 128 --spill-min-tokens "${TF_DS_SPILL_MIN_TOKENS:-8192}" \
    --prompt-cache-gib 8 >"$run/leg$i.$RANK.jsonl" 2>"$run/leg$i.$RANK.err"
done
```

Collect only the rank JSONL and stderr logs in a single trial directory `LOG_DIR`. The [grader](tools/dsv41-zig/spill_crc_probe.py) reads those files offline. Both commands were exercised against a local stand-in for the rank executable. The two ranks produced identical 25-request fixtures (SHA-256 `1336ce8d4d37f4e52da6a5eb52021d1106e77fb244b2bcd431363cd6ffc969d7`) and correct arm order. Synthetic captures tested rejection of failed adoption, bad prefix length, prompt and decode drift, a failed peer read and p95 regression.

```bash
uv run --offline --no-project python tools/dsv41-zig/spill_crc_probe.py grade "$LOG_DIR"
```

**Falsification bars**

1. Reject missing, refused or partial restores. Require 20 committed disk hits per leg, correct exact cuts, corresponding peer reads, zero read/write failures and no missing hash coverage. Compare cold against restored and OFF against ON using full prompt and reachable decode logit SHA-256, replies and token SHA. A single mismatch fails the zero-drift bar. An incomplete trace cannot establish KL parity.
2. Require ≥5% median paired reduction in rank-0 probe-through-adoption time at **both** 45,056 and 65,536 tokens, 24 pairs each. Require no median regression at the other three sizes and no size with worse nearest-rank p95. The final gate uses wall time across both ranks. Do not substitute CPU throughput or add the two ranks' times.
3. Separately replay the existing r53 cold PF46.5K, greedy and sampled x1/x4, and N=2 contended checks under the same two arms with diagnostic hashing disabled in both. Require zero regression in paired median cold prefill, decode throughput or contended prefill, and a max decode gap strictly below 245 ms. Check the r53 reference binary against the candidate OFF control on the same fixtures before attribution. Any graph eviction at cap 384, memory floor breach, crash, or integrity failure vetoes promotion. The offline grader covers the durable-hit experiment only.
4. Roll back by omitting the new flags or setting both to zero on the next isolated launch. No conversion, production action or weight change is part of this test.
