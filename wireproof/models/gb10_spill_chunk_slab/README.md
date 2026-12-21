# GB10 chunk-slab spill protocol

[Composition diagram](diagram.svg) · [Locked claims](mutation.json) · [Lean proofs](proofs.lean) · [Differential checker](numeric/check.py)

These are contracts for a Zig implementation. The proofs cover serialized allocator updates, atomic reader transitions and durable WAL events. Matching those linearization points, preventing counter wrap and enforcing the storage barriers remain implementation obligations.

## Engine mapping

| Zig operation | What the model checks |
| --- | --- |
| `[4]u64`, `@ctz(~word)`, `@popCount` | Word 0 holds bits 0–63 of a `BitVec 256`. `scan_ctz` finds the lowest clear bit or detects a full group. `group_population`, `one_bit_delta`, `alloc_delta` and `free_delta` count both masks and isolate the changed bit. `allocation_exclusion` covers every intervening sequence without a clear of that slot. |
| Atomic extent state and deferred frees | The tuple is `(used, deleted, refs, gen)`. Action codes 0–5 are alloc, pin, unpin, mark deleted, reclaim and overwrite. `pin_trace` rules out reuse while pinned. `pin_balance` accounts for each reader and generation. `deferred_reclaim` constructs acquisition and drain traces for any reader count. |
| Append, verify and replay | `crash_cut` stops at the first missing or mismatched seal. `last_effect` preserves the most recent commit pair or deletion through unrelated updates. `replay_extents` proves slot injectivity and bounds. `commit_origin` and `rebuild_bitmap` rule out invented entries and count the reconstructed mask and its complement. |
| Persist payload, publish, retire, reuse | `durable_publication` projects physical events onto durable records. `crash_linearizable` equates the recovered map to the published map at the cut, with matching payload checksums on disk. |

## Recovery boundary

Replay starts from a consistent checkpoint image. A record is a checkpoint marker (`none`), a delete (`some (key, slot, none)`) or a commit (`some (key, slot, some crc)`). Markers leave that image unchanged. Each delete must name the current slot. A commit must be in bounds and cannot take a different key's slot. The physical trace additionally requires a durable matching payload before publication, and deletion before changing an existing binding. Repeating an identical commit is allowed. Only unowned slots can be written. A compactor must also wait for old readers before reusing a source slot.

The model frame has four little-endian 64-bit words (tag, key, slot, payload CRC) and a 32-bit frame CRC. Tags 0, 1 and 2 mean checkpoint, commit and delete. Unused fields are zero. The reference encoding assumes 64-bit identifiers and slots. It models the reflected IEEE CRC32X recurrence with polynomial `0xedb88320`, initial register `0xffffffff` and final complement. The checker compares it with `binascii.crc32`. Missing seals represent incomplete frames. The crash result assumes a detectable cut and makes no collision-freedom or on-disk ABI claim.

## Capacity and replay cost

At a quiescent publication boundary, occupied bits include retired extents awaiting reclamation. Retired slots must be a subset of occupied slots. `capacity_bounds` compares immediately available bytes with the capacity after those slots drain. `replay_bounds` charges setup, one inspection per frame including the first rejected frame, and one payload verification per surviving slot. Counts are dimensionless, byte capacity uses the custom byte dimension, and service times are seconds. This is a conditional serial cost model without hardware timing claims.

## Reproduce

Run from this directory with Wireproof, Lean 4.35.0, uv and Python 3 on PATH. Use a fresh workflow directory.

```sh
for p in parents/*.json; do wireproof validate "$p" || exit 1; done
wireproof mutate parents/slab.json --with parents/extent.json --with parents/wal.json \
  --op mutation.json --out child.json --diff-out diff.json
wireproof validate child.json
wireproof draw child.json --diff diff.json --out diagram.svg
wireproof bench-faults child.json
wireproof verify child.json --lean-file proofs.lean --lean lean
wireproof test-numeric numeric/check_spec.json --composition child.json
wireproof run workflow.toml --lean lean --run-dir "$(mktemp -d)/run"
```

The check spec uses Wireproof's canonical composition digest. Fixed seeds exercise all singleton holes, overlapping reader handles, compaction, partial frames, corrupt frames followed by a valid orphan commit, and every discrete occupancy/retirement pair. The checker compares replay with pre-crash snapshots and rechecks the bytes for every surviving extent.
