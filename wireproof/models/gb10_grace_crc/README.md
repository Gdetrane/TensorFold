# ScientistTwo · r55 · Grace spill integrity

**Candidate for an isolated Tier 2a trial.** Base `3ec641014`, branch `r55/hw-grace-arm64`. One local switch, `TF_DS_SPILL_ARM_CRC=1`, covers both directions of the existing spill store. It defaults to zero. The timing claim tested locally is a reduction in durable write latency on x86 using the software fallback. The AArch64 instruction paths were executed under emulation. GB10 speed, contention and model parity remain open. No Spark access, deployment or push.

## Exploration ledger

The lab registry verified 32 entries. The top-20 cross-domain search found 4,664 feasible links among 16,409 pairs of ports on 54 maps, with no reusable certified chain. Parallel/serial overlap (ranks 6–7) and spill rent-or-buy (10–11) suggested pricing the checksum on the path that finishes last. I screened against the 72-entry lab ledger and architecture backlog. The supplied r54 figures are newer than that ledger. Archived phases below are screens on the specified mixes only.

| Rank | Hypothesis, headroom and falsifier | Disposition |
|---|---|---|
| 1 | Advance four IEEE streams concurrently and fold them at the end of each KiB. Replace serial CRC on the writer and sliced CRC on the reader. A 5% restore win needs 429 and 587 µs exposed at 22 and 32 blocks. One 6,684,672-byte scan at 3 vs 12 GB/s saves 1,671 µs of CPU service if fully exposed. | Selected. Require bit parity, a faster scan, ≥10% faster writes and ≥5% faster restores at both sizes on target. |
| 2 | Reuse the writer's exact-span snapshot result and omit the extra CRC that the file writer returns to an uninterested caller. Ignoring IDs, SHA, file CRCs and I/O, removing only the second snapshot scan saves 12.50%, 9.32% and 2.14% of required scalar scan bytes at 22, 32 and 164 blocks. | Included with rank 1. Snapshot reuse alone fails the long-hit 5% screen. No assumption that the optimizer actually retained every discarded file checksum. No separate attribution. |
| 3 | Increase outstanding reads or split a 1,822,720-byte block on the device's 128 KiB boundary. A block already spans at least 14 device requests. Four workers read ahead. If the effective disk ceiling is below 5.740 or 5.829 GB/s, respectively, even free CRC cannot meet the two primary deadlines with unchanged traffic. | Defer until there is a measured gap to the disk ceiling. Retain four pread workers, the same staging plan and existing read-ahead. No new transport. |
| 4 | Move the RDMA proxy from A725 CPU 0 to an X925 with the existing placement option. On the r31 eager mix, charging *all* gather time to the proxy gives 2.79/57.44 = 4.86% of a round. A clock-only scaling from 2.808 to 3.900 GHz would save at most 1.36% there. | Below the 5% screen even with free gathers on that mix. The real r54 fraction is unknown. Keep CPU 0 fixed in the trial. |
| 5 | Vectorize Engram row expansion or lead reads. The r33b profile gives the *whole* stage 33.54/624.8 ms. A host-only change would have to erase 31.24 ms, over 93% of that stage. The r31b read phase alone was 15.066/733.124 ms. | Defer. The pool already overlaps preads, and the ledger records a sharding win erased by gather inflation. No eager decode, Engram or prompt-imprint changes. |

The source audit found the main scalar work in `Store.writeBlock` and `writePoint`, plus recovery of IDs. The manifest trailer is real. The other three cited format locations belong to tests that repair deliberately damaged fixtures. The store also discarded every checksum returned by `fsio.Writer.put`. Its opt-in call now skips that extra calculation. The original returning API remains available.

## Reflected polynomial service

The new switch takes precedence over `TF_DS_SPILL_SLICED_CRC`. Without it, r54's sliced flag still affects only restore payloads, and the all-off control still uses scalar CRC. Invalid switch values fail configured spill startup. The engine resolves a backend once per store before scanning or starting threads. Linux little-endian AArch64 uses the process auxiliary vector. With libc, the actual call is `std.c.getauxval(AT_HWCAP)`. The first experiment using Zig's internal auxiliary vector with libc silently selected the fallback. The final assembly and runtime tests check both dispatch and execution.

| New flag | CPU features | Payload reads | Writes and metadata recovery |
|---|---|---|---|
| 0 | Any | Original scalar or r54 sliced | Original scalar |
| 1 | Linux AArch64, CRC32 and PMULL | Four streams plus serial tail | Same |
| 1 | Linux AArch64, CRC32 only | Serial CRC32X/B | Same |
| 1 | No CRC32, including PMULL alone, or other target | Slicing by eight | Slicing by eight |

The group consists of four **contiguous** 256-byte ranges. Each loop step advances two little-endian 64-bit words per range, 64 bytes total. Only stream zero inherits the entering raw register. The others start at zero. The initial register is all ones and the final complement occurs once. The last 0–1023 bytes use CRC32X and CRC32B without reading across the end. CRC32C is incompatible.

For a zero-bit step T, shift right and xor `0xedb88320` iff bit zero was set. CRC32X with seed zero reduces a 64-bit dividend by T^64. The multiplier for n following bytes is K(n) = T^(8n−64)(1). Its top 32 bits vanish. Each set bit i of a lane contributes K(n) shifted left i, undoing i shifts on reduction. The product fits in 64 bits. Xor the products for n = 768, 512 and 256, reduce once and xor the fourth lane. Zig evaluates the constants at compile time. The numeric check independently obtains `1d6708a0`, `0c30f51d` and `e95c1271`, respectively.

The same-span writer reuses only a section starting at zero and covering every snapshot byte. Every stored expected value is still checked separately. Partial ranges are hashed separately. No checksum covers direct-I/O padding. SHA-256 deduplication, file bytes, manifest version, durability barriers, compatibility calculation, staging ownership and rank protocol are unchanged. Retain genuine engine identities across builds.

## Exposed latency

The scan map charges (w + d)a versus wb seconds for w retained and d redundant eight-byte words at costs a and b. Set d = 0 for r54 sliced restores. The join compares max(rest + service, peer) before and after, with an extra candidate tax outside the maximum. Peer is an unchanged competing path, such as a disk floor or the slower rank. A deadline must accommodate both paths plus tax. If the competitor already dominates, a faster checksum alone cannot reduce elapsed time under these assumptions.

The grid takes the supplied r54 medians as controls. It assumes one exposed snapshot scan at 2, 3 or 4 GB/s, a new rate of 4, 6, 8, 12, 16, 20 or 24 GB/s, disk throughput of 3 through 8 GB/s in integer steps and tax of 0, 50 or 250 µs. Payload bytes are 890 per token plus the snapshot. Reject any floor slower than the observed control. Of 1,134 consistent scenarios, 865 clear 5%, 255 switch to the competing path and 21 miss the deadline from the disk floor plus tax alone. These counts describe the grid. They give no success probability. The control's absolute byte rate is a lower bound on required effective bandwidth, with no credit for metadata, queueing or copies.

## Certificate

| Artifact | SHA-256 |
|---|---|
| Canonical composition | `f5e7289a7ca340fdebdd33d1afdd288bfe7eb4a57ee6a1a4d1da668682644b85` |
| Canonical statement lock | `4eb3a8ecfa30ffc43956e988e5d3d243c04b392d2dc60328c81251d2744d9534` |
| Raw child.json | `ba734f1637b1883bbb33bcf60daec02a0795569f3ec84726c0fadbb15ca042a3` |
| Raw lock.json | `1054e3f141de267287d4f4ef8b9181ee51045654b4dba444e185308ba8d748ab` |
| Verified proofs.lean | `4a2d1183bb24d76775c403204d3a3eaf5a7fbb88e3abca500217412abb93fbb9` |
| Numeric specification | `3998b4574229cebe2a60f813472c31470e8900b605b102985da6eb99c8539ed3` |

Both parents and the child validated with zero errors and warnings. The fault benchmark detected 8/8 structural faults, 0% false positives. Real Lean 4.35.0 verified all [13 locked theorems](proofs.lean) with only standard axioms (see [certificate](certificate.json)). Eight bit-vector results cover linearity, width, shift cancellation, the general multiplier formula and the stream join. Five rational results cover service and deadline bounds. The kernel proof models carryless multiplication as the xor over a list of set bits. The instruction semantics, memory accesses, compiler output and scheduling assumptions remain outside the proof.

The [numeric receipt](numeric/receipt.json) passed 18/18 checks. All 96 basis cases and 132,164 comparisons to Python binascii.crc32 matched. The first 132,160 cases cross lengths 0 through 2,064 with offsets 0 through 63. Both the Zig binary and Python check the SHA-256 of that little-endian result stream against `bf98288f1bca5ab3516b9990beddd8301ce77fd10ff20a64b0b3ac404615deea`. Four more software-model cases cover the real block and snapshot and 128 KiB ± 1. The numeric specification also gates all three measured host write experiments. The stored receipts include timestamps, so use the canonical digests and metric values to compare reruns.

## Local measurements

Ryzen 9 3900X, Linux, Btrfs on local NVMe, Zig 0.17.0 ReleaseFast. The [first run](numeric/paired.csv), [repeat](numeric/repeat.csv) and [final rebuild](numeric/verified.csv) each use ten matched pairs per row, alternating the first arm for writes and restores. The decision statistic is median(1 − on/off) over pairs. The columns in ms are separate arm medians. Each pair uses the same candidate binary and r54 sliced-read flag both ways.

| Run | Tokens | Write off ms | Write on ms | Paired reduction | Wins |
|---|---:|---:|---:|---:|---:|
| First | 45,056 | 465.396 | 341.241 | 21.13% | 10/10 |
| First | 65,536 | 495.961 | 409.730 | 18.62% | 9/10 |
| Repeat | 45,056 | 588.956 | 514.453 | 14.51% | 10/10 |
| Repeat | 65,536 | 862.466 | 697.256 | 17.12% | 10/10 |
| Final | 45,056 | 295.232 | 207.810 | 29.34% | 10/10 |
| Final | 65,536 | 720.813 | 637.925 | 19.47% | 10/10 |

Writes time keep through drain and presence, including staging, hashing, publication and sync. Pre-touch source and staging before timing. Use a fresh directory per arm, require direct writes and the full expected block count, then reopen with the opposite implementation and compare restored bytes. Restores use the same r54-written point on each arm, a direct-open check, four pread workers, a 128 MiB plan and a warmup on each reopen. Time beginRead through endRead, including copies and the harness's small-state poll. Compare all payload bytes and check slot release outside the clock.

Shared-host load was variable. Both x86 readers select slicing, so their differences measure noise. Paired restore reductions at 4/22/32/44/164 blocks were +2.62/−9.53/+6.00/−38.90/−5.28%, +0.29/+3.63/+4.39/−4.97/−6.00% and +15.44/+1.39/+6.46/−9.33/−40.09%. Scan-only differences were −0.35%, +0.07% and −0.84%. The write gate passed in all three runs with 59 wins in 60 pairs. These absolute latencies are poor predictors of the target.

The first two runs used host ELF SHA-256 `d99fada96cb6fa538e04f7485907d6eccf4c42ce7470bf6a9e478c8754383d58`. The first full run under emulation exhausted the staging loop during the untimed 164-block prime. The rebuild increased the staging allowance for this benchmark's restore setup from 5,000 to 30,000 polls. Production limits, timed writes, measurements and gates stayed fixed.

The final clean-cache host run passed 25/25 build steps with 747 tests passed and nine skipped. The RTX 2070 SUPER fixture exercised an opt-in write, three reopens and restoration of 16 planes and the small state. The simulated two-rank test covers committing a good point and aborting on peer damage. Corruption tests cover the whole snapshot, independent sections and the partial final block against both writers and all readers.

During concurrent NVMe benchmarks, one earlier full run timed out at the fourth write in the two-rank control with both CRC switches off. It reported no checksum mismatch. The focused two-rank and CUDA tests then passed five consecutive runs before the successful full rerun. The two-rank timeout is unchanged.

QEMU user mode 11.1.3 ran the GNU AArch64 focused binary with a 2.41 libc sysroot. All nine tests passed in each of four feature configurations. QEMU's default HWCAP selected PMULL and the final full benchmark completed 80 matched rows, including 164-block restores. Only completeness and correctness were evaluated under emulation. A scratch-only getauxval shim reporting 0, 16 or 128 selected slicing, slicing or CRC-only respectively with the timing workload disabled. These masks simulate capability reporting on a CPU that still implements both instructions. The AArch64 lanes binary rejected flag value 2 with BadSpillSetting and accepted both 0 and 1 through to the intentionally invalid one-rank preflight.

## Reproduce from the checkout

Use Zig 0.17, Lean 4.35.0, Wireproof, uv, LLVM objdump and a CUDA toolkit with sm_121. The full command below includes the local CUDA fixture. Omit its enable variable on a GPU-free host. Use a disposable local NVMe directory for the tests.

```bash
set -euo pipefail
export PATH="/opt/cuda/bin:$PATH"
mkdir -p .zig-cache zig-out/bin
D=$(mktemp -d "$PWD/.zig-cache/grace.XXXXXXXX")
M=wireproof/models/gb10_grace_crc
wireproof validate "$M/child.json"
wireproof bench-faults "$M/child.json"
wireproof run "$M/workflow.toml" --lean lean --run-dir "$D/proof"
zig fmt --check zig/src/core/spill/{crc32,format,fsio,store,store_test}.zig \
  zig/src/families/dsv41/{native,spill_tier,spill_tier_test}.zig
TF_SPILL_TEST_DIR="$D" TF_DS_TEST_SPILL_CUDA=1 zig build test --cache-dir "$D/tests" -j2 --summary all
zig build install native dsv41-tree-fatbin -j4 -Dtarget=aarch64-linux-gnu.2.39 \
  -Doptimize=ReleaseFast -Dnvcc=/opt/cuda/bin/nvcc -Dtree-nvcc=/opt/cuda/bin/nvcc -Dsm=121 --summary all
grace_build() {
  zig test -lc -OReleaseFast "$@" --dep tokenizer -Mroot=zig/src/core/root.zig \
    -Mtokenizer=zig/src/core/tokenizer/tokenizer.zig --test-filter 'Grace CRC' \
    --test-filter 'sliced CRC accepts' --test-filter 'spill CRC' \
    --test-filter 'manifest round trip' --test-no-exec
}
grace_build -femit-bin=zig-out/bin/grace-crc-host
grace_build -target aarch64-linux-gnu.2.39 -femit-bin=zig-out/bin/grace-crc-aarch64
TF_SPILL_TEST_DIR="$D" TF_SPILL_TEST_GRACE_CRC=1 zig-out/bin/grace-crc-host 2>&1 | tee "$D/host.log"
uv run --offline --no-project python tools/dsv41-zig/grace_crc_bench.py --host "$D/host.log" --csv "$D/host.csv"
```

For the optional emulation replay, set QEMU to a local qemu-aarch64 executable and SYSROOT to the ARM64 directory containing lib/ld-linux-aarch64.so.1. The shim is confined to these test processes.

```bash
export TF_SPILL_TEST_DIR="$D"
TF_SPILL_TEST_GRACE_CRC=1 "$QEMU" -L "$SYSROOT" zig-out/bin/grace-crc-aarch64
printf '%s\n' 'unsigned long getauxval(unsigned long t) { return t == 16 ? CAPS : 0; }' >"$D/mask.c"
for caps in 0 16 128; do
  zig cc -target aarch64-linux-gnu.2.39 -DCAPS=$caps -fPIC -shared -nostdlib -o "$D/mask.so" "$D/mask.c"
  "$QEMU" -L "$SYSROOT" -E LD_PRELOAD="$D/mask.so" zig-out/bin/grace-crc-aarch64
done
```

## Cross-build receipts

The AArch64 build completed 62/62 steps. The project uses ReleaseFast for lanes and the benchmark and keeps its native frontend at ReleaseSafe. The standalone ELF links only libc.so.6. SHA-256 values identify the locally built files. Rebuilding in a different path or toolchain can change debug metadata. Copy the executable itself and verify its hash on the target.

```text
c2edf457980453edd5bc001fa77312715feaf826152b08e31b79e1ab5391d228  zig-out/bin/tf-dsv41-lanes
ac319d736b84562549a9f0f0d6c2b6cb594e8a36b42805f7a463ac95f8d79994  zig-out/native/bin/tensorfold-native
9d82d2743b2371f66c4188039208a235ac220178fe5d184cb01a41e930378b17  zig-out/fatbin/dsv41_tree_attn.fatbin
ee23fa8e1e48ecfd7c79605cc34d8b3f71e157797e89f3498fce10efeeb8988d  zig-out/bin/grace-crc-aarch64
ed71bd20b4e64de97725c653f79506b6704a2b208bb6d73e9ba2b033072f5959  zig-out/bin/grace-crc-host
f28da1e853084cd9c3e46cb90969528a418f976ef4691a047a53fedca5cd64f3  wireproof/models/gb10_grace_crc/disassembly.txt
```

[LLVM disassembly](disassembly.txt) is scoped to the two guarded CRC functions so instructions in other libraries cannot count toward this check. Each binary contains ten CRC32X sites (eight per 64-byte loop body, one reduction, one serial word loop), one CRC32B site and three PMULL sites. Before the group loop the benchmark loads q0, q1 and q2 from addresses 0x1002590, 0x10023e0 and 0x1002150. The little-endian words there match all three independently computed multipliers.

```bash
for bin in zig-out/bin/grace-crc-aarch64 zig-out/bin/tf-dsv41-lanes zig-out/native/bin/tensorfold-native; do
  llvm-objdump -d --disassemble-symbols=spill.crc32.armHash,spill.crc32.foldGroups "$bin" |
    grep -E 'file format|<spill[.]crc32[.](armHash|foldGroups)>:|[[:space:]](crc32x|crc32b|pmull)[[:space:]]'
done
```

## Tier 2a handoff

For the coordinator in an exclusive, approved GB10 window. No production service, cache, storage setting or network change. Do not clear caches. Use an empty disposable NVMe scratch parent on each rank. Keep the existing memory watchdog running on both ranks and abort the pair below 5 GiB MemAvailable. The launcher's startup check only samples the floor between legs.

### Standalone NVMe and checksum gate

From the checkout on the isolated node, point BIN_DIR at the copied candidate executables. Use the same X925 cluster for both arms. Record the CPU mask and mount. The benchmark selects the arm internally. The host-grading switch must be absent on GB10.

```bash
set -euo pipefail
: "${BIN_DIR:?}" "${NVME_SCRATCH:?}"
bench=$(mktemp -d "$NVME_SCRATCH/grace-bench.XXXXXXXX")
printf '%s  %s\n' ee23fa8e1e48ecfd7c79605cc34d8b3f71e157797e89f3498fce10efeeb8988d \
  "$BIN_DIR/grace-crc-aarch64" | sha256sum --check
findmnt -T "$bench"
TF_SPILL_TEST_DIR="$bench" TF_SPILL_TEST_GRACE_CRC=1 \
  taskset -c 5-9 "$BIN_DIR/grace-crc-aarch64" 2>&1 | tee "$bench/trial.log"
uv run --offline --no-project python tools/dsv41-zig/grace_crc_bench.py \
  "$bench/trial.log" --csv "$bench/trial.csv"
```

Reject incomplete output, wrong backend, corruption escapes or any byte difference. The grader requires ≥50% paired median scan time reduction vs slicing and PMULL median no slower than CRC-only. Require ≥10% lower paired median write time and ≥5% lower paired median restore time at both 45,056 and 65,536 tokens. Require no paired median restore regression at 8,192, 90,112 or 335,872. For every write and restore size, nearest-rank p95 (maximum of ten) may grow by at most 5%. Reject this implementation if it misses the bars. There is no assumed 20 GB/s result.

### Live two-rank RDMA and adopted spill hits

Only after the standalone gate. Use the reviewed bin-r54 environment on both isolated ranks, including the 37L r51-r39dropin-ldlq checkpoint, matching adapter, Engram, RoCE, rank ownership and pool allowing 336,400 tokens in one part. Use candidate binaries from the same build and the matching tree fatbin in KIT_DIR. Set rank-local BIN_DIR, KIT_DIR, MODEL_DIR, CACHE_DIR, ENGRAM_DIR, TOKEN_MAP, RDMA_DEVICES, NVME_SCRATCH, POOL, MASTER_IP, PORT and RANK (0 or 1). Use a reserved test port and the real TF_DS_RECIPE_PATCHES, TF_DS_ENGRAM_REVISION and TF_DS_RANK_CACHE_SHA or TF_DS_MODEL_REVISION. Keep the 50 GiB free-space floor plus room for twelve fresh stores. No production spill directory is reused.

Run the following command on **each** rank in lockstep, stopping both on the first failure. The [launcher](../../../tools/dsv41-zig/grace_crc_trial.sh) hashes the executable for the engine identity, requires an RDMA connection line for every configured rail, and uses the embedded two-rank kernels. Three ABBA blocks keep CPU 0 placement, keyed MVT, path sampling, budget guard, sliced restore, four pread workers, 128 GiB spill, 128 MiB staging and prompt/decode hashes fixed. Only ARM_CRC varies. Each leg starts with a new directory. No data migration is needed for rollback.

```bash
set -euo pipefail
printf '%s  %s\n' c2edf457980453edd5bc001fa77312715feaf826152b08e31b79e1ab5391d228 "$BIN_DIR/tf-dsv41-lanes" | sha256sum --check
printf '%s  %s\n' 9d82d2743b2371f66c4188039208a235ac220178fe5d184cb01a41e930378b17 "$KIT_DIR/dsv41_tree_attn.fatbin" | sha256sum --check
bash tools/dsv41-zig/grace_crc_trial.sh
```

Collect the two evidence directories' leg*.jsonl and leg*.err files together under LOG_DIR. Check the same executable, kit and requests hashes on both ranks. Then run the existing [offline grader](../../../tools/dsv41-zig/spill_crc_probe.py).

```bash
uv run --offline --no-project python tools/dsv41-zig/spill_crc_probe.py grade "${LOG_DIR:?}"
```

The cold prime plus four disk replays per size must yield 20 committed exact-cut hits in each leg and corresponding peer reads. Require zero failures or refusals and identical replies, token SHA, prompt and reachable decode logit SHA across cold, replay and arms. Reject missing coverage. Require ≥5% paired median reduction at both 22 and 32 blocks over 24 pairs each, no other size with median regression and **no** p95 regression anywhere. The metric is rank-0 probe through adoption including peer coordination. Keep suffix replay and write drain outside it. The launcher and grader were exercised locally against two simulated ranks, including a missing-rail rejection. Fixture SHA-256 is `1336ce8d4d37f4e52da6a5eb52021d1106e77fb244b2bcd431363cd6ffc969d7`.

Before promotion, separately compare bin-r54 with candidate OFF, then OFF/ON using the same cold PF46.5K, greedy and sampled x1/x4 and N=2 contended suite with diagnostic hashing disabled. Require no median throughput regression, maximum decode gap below 245 ms, zero graph evictions at cap 384 and no memory, CUDA or transport failure. Those checks and live GB10 results are outside this local certificate. Revert on the next isolated launch by setting `TF_DS_SPILL_ARM_CRC=0` on both ranks.
