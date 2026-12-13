# Tier 2a · isolated two-rank GB10 experiment

This is a handoff for a coordinator-authorized, disposable test pair. The candidate is OFF by default. Keep production, existing services, shared volumes and network settings untouched. Use the approved r54 model, rank caches, preallocated pool, devices and test endpoints. Reject a run if either rank drops below 5,242,880 kB `MemAvailable`, reports a CUDA or transport error, or loses a request. Sample memory, clocks and temperature at least once per second throughout. Keep paired clock medians within 2% and start temperatures within 3 °C. Repeat an entire invalid quartet.

## Images and controls

Verify SHA-256 on both ranks against [artifacts.sha256](receipts/artifacts.sha256) before launch. The coordinator stages the following outputs in one read-only test kit.

| File in kit | SHA-256 |
|---|---|
| `dsv41_pfdense_v4.fatbin` | `ae9b638286e028d2ea40b8ca4d96fc48331e7671201efd54b6238d183ea86306` |
| `tf-dsv41-lanes` | `4089a539230cf8628415c2dcbf3367df32e0381314975699a5b8c5b3cde2e331` |
| `tensorfold-native` | `b25d8ab657a983d415d6d9907929a9434ca2566c582a7d6b4ed255d82e64faf7` |
| `check` | `d248d57db8346cf228844a89ab28d93c4a0500de295bdb06f418b395627fbe78` |

Start from the full approved bin-r54 environment on **both** ranks, including its unchanged tree image, keyed MVT, path sampling, think budget guard, loop adapter, graph cap 384, FP8 mask `0xffff8fffff` and 385-expert layout. Use the same candidate executable and dense fatbin in A and B. Apply this common environment after inherited settings. `CAND` is the staged test kit directory.

```bash
export TF_DS_DENSE_V3=1 TF_DS_PFDENSE=1 TF_DS_PFDENSE_V4=1 TF_DS_PFDENSE_V4_EXT=0
export TF_DS_PFDENSE_FATBIN="$CAND/dsv41_pfdense_v4.fatbin"
export TF_DS_TFQ3_FATBIN=/bin-r39/dsv41_tfq3.fatbin
export TF_DS_TFQ3_FP8_DIR=/r51-r39dropin-ldlq-37L TF_DS_TFQ3_LAYERS=0-19,23-39
export TF_DS_TFQ3_PF_ACC=1 TF_DS_TFQ3_PF_SHARED_OVERLAP=1 TF_DS_TFQ3_EY_BF16=1
export TF_DS_TFQ3_FP8_ACC=0 TF_DS_TFQ3_PF_V4=0 TF_DS_PF_TBO=0
export TF_DS_ENGRAM_ASYNC_COMM=0 TF_DS_PF_GATHER_BF16=0 TF_DS_PF_GATHER_FP16=1
export TF_DS_IDX_SPLIT_BALANCED=1 TF_DS_PREFILL_INTERLEAVE_CHUNK=352
export TF_DS_TREE_MVT_KEYED=1 TF_DS_SPILL_SLICED_CRC=1
```

The sole difference is `TF_DS_PF_WOA4=0` (A) or `TF_DS_PF_WOA4=1` (B). Check the resolved selector values, image hashes and both ranks' startup logs every time. First collect a separate unmodified r54 correctness reference. Never use a stale dense image with B.

## Preflight and correctness

1. On each isolated device, run `TF_DS_PF_WOA4=0 "$CAND/check" "$TF_DS_PFDENSE_FATBIN"` and repeat with `1`. Require nine passes, exactly 0/2 batch launches per case, and the same nine SHA values between arms on that device. The ON run compares rotated bytes, scales, outputs and guards internally. Compare against r54 on the same architecture. Turing software FP8 emulation supplies no reference for Blackwell timing.
2. Generate inputs once offline, using the model directory as working directory. `RUN` is a fresh writable trial directory. Provide identical request files on both ranks.

```bash
uv run --offline --no-project python tier2a.py edges > "$RUN/edges.json"
uv run --offline --no-project python tier2a.py phase > "$RUN/phase.json"
```

3. For each trial, use the test harness to start the following lane command once per rank with matched `RANK` (0 or 1), `MASTER_IP`, `PORT` and the existing per-rank model, cache, kit, Engram, token map and RDMA parameters. Keep stdout and stderr separate. For correctness set `SET=edges`, `PROFILE=0`, `DIGEST=1` and unique `TAG` values for r54, A and B. Use the original executable and image for the r54 reference. Set `TF_DS_DUMP_PROMPT_LOGITS="$RUN/$TAG.f32"` on rank zero only, with a path that does not yet exist. It appends. Keep the lanes probe free of spill and prefix reuse.

```bash
unset TF_DS_SPILL_DIR TF_DS_SPILL_GIB
"$CAND/tf-dsv41-lanes" "$MODEL_DIR" "$CACHE_DIR" "$RANK" 2 "$MASTER_IP" "$PORT" "$KIT_DIR" \
  --requests "$RUN/$SET.json" --parallel 1 --streams 4 --pool "$POOL" --drafts 1 \
  --graphs 0 --graph-cap 384 --engram "$ENGRAM_DIR" --token-map "$TOKEN_MAP" \
  --rdma "$RDMA_DEVICES" --profile "$PROFILE" --logits-sha "$DIGEST" \
  --decode-logits-sha "$DIGEST" --spill-gib 0 --prompt-cache-gib 0 \
  > "$RUN/$TAG.$RANK.jsonl" 2> "$RUN/$TAG.$RANK.stderr"
```

4. Require the exact 13 prompt lengths, no reuse, successful exits, matching token IDs and prompt SHA values, and equal reachable decode hashes keyed by request and position. Compare the three raw prompt files byte-for-byte, require 6,722,560 bytes each (13 × 129,280 × 4) and finite logits. Repeat the approved lc15 and KL50 quality sets on r54, A and B with fresh output files, exact sizes 7,756,800 and 25,856,000 bytes, respectively. Require exact bytes, maximum absolute difference zero and KL 0.000000. Include the 2,400-token edge for a full chunk followed by a 352-row tail. These checks are independent of timing.
5. Take a separate per-symbol CUDA trace for both ranks. A must issue four pairs of `dsv41_rot_in_fp8` and `dsv41_pfdense_v4_m128_k10` at each eligible WO_A. B at 352 must issue `dsv41_woa4_rot` grid (352,4) and `dsv41_woa4_v4` grid (24,4), 256 threads each. Expect 40 pairs per full depth-one pass if all layers qualify, 20 in an encoder-only pass. Check actual row counts after replay. Require no new symbols at 255, 385 or 2,048 rows. Verify TFQ3 GU/down and raw join, X3PF at L20–22, mHC V2, eligible sparse V2 and the index path against the [dispatch table](README.md). If an inherited image or width differs, record it and resolve the discrepancy before attributing results. A silent fallback or zero eligible visits invalidates the run.

## Phase and service gates

* **Phase** — Unset the logits dump, disable tracing, set `SET=phase`, `PROFILE=2` and `DIGEST=0`. Use the same lane command in independent runs. One untimed A/B warmup precedes `00A 01B 02B 03A 04A 05B 06B 07A 08A 09B 10B 11A`. Each measured process runs the same 32 uncached prompts, all 352 rows. Collect both stdout files per tag together. Run `uv run --offline --no-project python tier2a.py grade "$RUN"`. It reads `prefill_phases_ms.a_woa` (mean per chunk including WO_B) and pairs adjacent A/B or B/A within each quartet. Require a median B/A ratio ≤0.90 and at least five of six pairs faster on **each** rank. Missing, invalid or partial data fail the gate. If it misses, retire this mechanism.
* **End-to-end** — On the disposable native test fixture, restore the standard r54 server settings for both arms, including graphs, cache policy and isolated scratch. No profiling, dumping or tracing. Run the same three ABBA quartets with symmetric warmup, fixed requests and matching seeds, unique uncached long prompts, no graph evictions and a consistent overlap interval. Measure cold PF46.5K independently, then the r54 N=2 workload at T=0 and T=0.7 with one prefill competing against a streaming decode. Save raw token timestamps, seed, prompt length, overlap start/end, max and p99 gaps, effective prefill and both ranks' memory minima. Require actual overlap and identical tokenization and generated lengths per pair. Retain the r54 definition of maximum gap, including the first delayed token. Never substitute p99 for maximum.
* **Pass bars** — All correctness and phase checks are mandatory. Require median paired cold PF and contended effective PF ≥99% of A, separately by workload and temperature. Record the supplied reference levels 3,540.6 and ~1,381 tok/s. A full-prefill win requires ≥3% over the paired control. A contended-gap win requires ≥10% lower paired median maximum gap at each temperature. The absolute SLA requires **every** valid B maximum <220 ms at **both** temperatures. A stage pass with an SLA miss is a stage-only result. Keep the default OFF. End the experiment at any correctness or safety failure and return the evidence to the coordinator. No promotion is part of this test.
