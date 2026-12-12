# Single-pass spill integrity and two-rank restore latency

## IEEE CRC work per dependency path

The dsv41 writer stores one full-span section per snapshot. On restore the baseline evaluates CRC-32/ISO-HDLC over that range twice. Both expected values must match. A path with b block words and s snapshot words needs (b + 2s)t seconds of scalar CRC service or (b + s)u with a single sliced scan. Units are counts of eight-byte words and seconds per word. For partial tails charge the residual to the path separately. This model applies to single-section snapshots. A layout with other sections keeps its section checks.

The bit-vector lemmas show linearity of the reflected IEEE step (0xEDB88320), preservation under iteration and the eight-term expansion of the serial recurrence. For a byte advance Z, the byte at offset i contributes Z^(8-i)(byte). The low four bytes absorb the incoming little-endian state because each not-yet-consumed state byte shifts right eight places per advance until it reaches the low byte. Initialize and complement as usual. The exact-span lemma permits reusing a result while checking both metadata fields. These statements cover the algebra. The correspondence of the concrete loads, table construction, state packing and tail loop is checked differentially.

## Restore completion under competing paths

One dependency path finishes at unchanged work plus checksum service. The other input is the maximum of all competing paths, which can include a different rank, I/O saturation, queueing or copies. Charge any extra overhead outside the maximum. The rank-switch bound is conditional on both path improvements. The five percent test is necessary and sufficient in this model even if the bottleneck changes. Summing worker CPU times as wall time would overstate the benefit. The proof gives no unconditional device latency or decode guarantee.

## Numeric inputs

* Spark Recipe Lab, docs/benchmarks/real-world-long-horizon-dsh-baseline.md §3.1, r30, 2026-12-04. 264 O_DIRECT hits, 23,887,872 restored tokens, largest hit 335,872. Replicated payload geometry comes from the TensorFold spill_state layout fixture (2,048 tokens per block, 890 bytes per token, 6,684,672 snapshot bytes). Counts are per rank and exclude metadata. The archive reports 21.26 GB of block reads, consistent with the reconstructed 21,260,206,080 bytes. The two scans are inferred from the r53 reader.
* The host samples are pre-change measurements on a Ryzen 9 3900X from 328decdac, Zig 0.17 ReleaseFast, O_DIRECT, four pread workers, 25 read slots and one 6,684,672-byte section. Seven pairs per block count after warmup. Each pair is [store restore ns, separate scalar snapshot CRC ns]. The store test harness used synthetic data with production byte sizes and a resident host destination. They are separate intervals. The fastest standalone scan prices a local constant-rate headroom proxy, max(two scans, total work divided by four workers). It is neither a measured phase attribution nor a target prediction.
* The deterministic solver checks against Python binascii.crc32 and sweeps integer service costs per 8 KiB (1,024 words), competing path times and overhead. The same scaling is used for both CRC implementations. The sweep includes losing regimes and exact ties. Counts of winning grid points are not probabilities.
* paired.csv records the post-implementation O_DIRECT benchmark on the same host. Each row gives the block count, zero-based round and four nanosecond measurements. The first pair compares stock to sliced CRC with scan reuse. The second pair isolates scan reuse by keeping slicing enabled for both arms in a separate build. Compare within each pair only. Even rounds ran control first. The solver checks that each size has ten complete pairs and grades the median of the per-pair relative time reductions. The byte comparisons run in Zig before the timings are printed.

## Reproduce

From this directory use a fresh run directory outside source control.

```sh
wireproof validate child.json
wireproof bench-faults child.json
wireproof verify child.json --lean-file proofs.lean --lean lean
wireproof test-numeric numeric/check_spec.json --composition child.json
wireproof run workflow.toml --lean lean --run-dir "$(mktemp -d)/run"
```

The two parent compositions and mutation reconstruct the locked child. The acceptance gate for the prototype is at least 5% lower median paired local restore latency on 22- and 32-block points with zero byte differences or corruption escapes. Report short points and bulk stress separately. A local pass only qualifies the change for a two-rank experiment.
