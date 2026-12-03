# DSV4.1 solo copy drafting

A text-only chat request can supply the file it expects the model to reproduce. While one stream is decoding, the engine can also find a continuation in its own committed prompt or reply. The target still draws at each absolute token position. It accepts a guessed prefix through the first disagreement, commits the target's correction and continues from there.

| Setting | Default | Effect |
| --- | --- | --- |
| `TF_DS_COPY_PREDICTION` | `0` | Set to `1` on the HTTP server to accept OpenAI chat predictions. |
| `TF_DS_COPY_ROWS` | `0` | Set to `2`–`48` on both ranks to enable indexed solo verification. The pending token counts as one row. |
| `TF_DS_COPY_MATCH` | `8` | Require this many consecutive matching token IDs. Valid range is `4`–`64`. |

For example, send `"prediction":{"type":"content","content":"original file contents"}`. An array such as `"content":[{"type":"text","text":"first line\n"},{"type":"text","text":"second line\n"}]` is also accepted. Text parts are concatenated before one tokenizer call, without special tokens. The complete value must pass validation. Empty or malformed values, invalid text, combined text over 4 MiB and predictions on image requests are ignored. The request keeps up to 65,536 token IDs. Tokenizer scratch is released before prompt preparation. The existing limit on the entire HTTP request still applies.

The predictor first checks the prediction and then the committed transcript. Each source indexes four-token hashes with first and latest successor offsets and a cursor for a continuing span. Probes compare actual token IDs up to the configured threshold. Hash collisions may miss a proposal. Each position is indexed at most once per source. After indexing, lookup costs a bounded number of comparisons independent of history length. Each table uses at most 131,072 eight-byte buckets. The request prediction cap limits its table to 65,536 buckets. A full accept grows the next window from 16 to 32 to the configured ceiling. A rejection resets the width and waits for a new matching suffix. Repeated empty lookups probe every eight new tokens. A second active stream, a forced window or a picture bypasses indexed copy. A deferred DSpark proposal can resume before a shared step.

## Width and kernel audit

**48 rows** fit the target round, wire staging and DSpark's `max_absorb`. The 64-row raw compressor ring must also retain the preceding member of a ratio-two pair. A 64-row scatter can overwrite that predecessor. The separate DSpark proposal pass still uses its existing block width.

| Component | Copy path |
| --- | --- |
| SWA, DSpark and recurrent rings | Increase positional slack from 16 to the copy width rounded up to 16. At width 48 and head dimension 512, each target layer, additional recurrent layer bank and DSpark stage costs 32 KiB more per slot. The earliest verified row retains its full 128-key causal window after the scatter. The prompt's original 16-row kernel threshold remains in place. |
| Compressor and spill state | The raw-key and raw-score rings retain 64 rows. Completed ratio-two pairs go into their own slots. Incomplete pairs go into the extent's reserved scratch slot outside the visibility bound. Snapshot strides and spill compatibility use the physical ring geometry. A geometry change gives the spill tier a different layout digest. Request limits and extent reservation continue to use the ordinary batch setting. |
| Verification and DSpark | `roundWins` accepts indexed windows as one linear chain with no held rows. The copy width bypasses DSpark's five-token trunk, suffix grafting, and draft-probability allocation. Both ranks absorb the verified taps at absolute positions. The next verify or head pass resumes at the committed length and overwrites rejected rows. Prefix acceptance, seeded draws, forced closes, EOS and stop checks use the lane core's normal commit path. |
| Attention, indexer and target head | Keep the decode split count. Limit a proposal to one context bucket so attention and index top-k use the serial bucket at every position. Preserve the EXL3 split-K plan and single-row dense variant through the wide launch. Run mixed BF16 cuBLAS linears at the serial GEMM shape in tiles. The vocabulary gather preserves rank column order. |
| mHC, router and experts | mHC uses the single-row CTA layout in short CUDA tiles, or individual Triton rows. Repack rank-major gathered inputs per tile and join side-stream work before scratch reuse. The fused CUDA router admits tiles up to 16 with explicit per-row reduction order. The Triton router uses serial GEMV shapes followed by one independent selector per row. EXL3 experts stay below the 64-row decode threshold. TFQ3 uses the serial routed or fused backend within its existing scratch capacity and combines slots in order. |
| Recurrent adapter | Copy mode retains the decode projection splits, the one-row grid selector and the serial HC normalization order. Entry partials for 48 rows fit the existing 2,048-row scratch. Each hidden-state CD update uses the serial row geometry. The normal prompt and DSpark paths keep their existing launch choices. |
| TP2 and graphs | Ranks agree on copy settings before allocation. A separate verify opcode carries the usual window, shard generation and loop tuple. Both ranks build the same absolute indices. In automatic shard mode, use the single-row mode decision, then test the whole copy exchange against ring-slot capacity. NCCL handles exchanges that exceed a slot. The graph key distinguishes indexed verification from ordinary windows even at equal widths. Both ranks capture the configured ramp widths and use eager execution for short source tails and context-bucket cuts at other widths. DSpark copy absorption runs eagerly. |
| When disabled | The predictor allocates no index, both model rings retain 16 spare rows, and the original verify/pass protocol, DSpark proposal width, scheduler row budget and fill-lane behavior remain in effect. |

## Qualification on an isolated Spark pair

The host replay and AArch64 cross-build cannot establish GPU logit identity, TP2 progress, peak UMA use or decode latency. Use an isolated pair with identical model, quantization, adapter, kernel kit and runtime settings on both ranks. Keep at least 5 GiB MemAvailable on each Spark. Record the minimum on each rank during the run, including graph capture. The HTTP preparation floor can be set with `TENSORFOLD_PREPARE_FLOOR_GIB=5`.

1. Prepare a `tf-dsv41-lanes --requests` fixture with unique names, long code rewrites, ordinary non-copying prompts, greedy and seeded cases, and loop depths 1 and 2. Use enough generated tokens for multiple 48-row rounds. Include a context-bucket boundary, ring wrap, and a short EOS case. Keep the same DSpark model loaded in both runs.
2. Run the existing two-rank lane launcher with `TF_DS_COPY_ROWS=0`, `--serial 1 --parallel 1 --logits-sha 1 --decode-logits-sha 1`. Collect **both stdout and stderr** from rank 0 into `serial.log`. The prompt hash and per-position hashes cover the raw FP32 vocabulary bytes.
3. Build the matching prediction fixture and compare a candidate run with the same rank arguments, `--serial 0` and `TF_DS_COPY_ROWS=48` on both ranks.

```sh
uv run --no-project python tools/dsv41-zig/rec/copy_replay.py prepare requests.json serial.log predicted.json
# Run the two ranks with --requests predicted.json and collect rank 0 into candidate.log.
uv run --no-project python tools/dsv41-zig/rec/copy_replay.py check serial.log candidate.log --width 48
```

4. Repeat for configured widths 17 through 48, eager and captured graphs, replicated KV and the deployed shard/RDMA configuration. Run the same case with `prepare --reject 1` for zero accepted drafts and `--reject 7` for a partial accept. The comparison requires a one-row baseline and checks the full serial decode position range, token IDs, termination reasons, prompt hashes and the presence of the requested copy width. Inspect each rank's exit status. Test concurrent joins and cancellations separately from the solo width check.
5. For performance, turn both hash diagnostics off. Time decode after warm-up with identical prompts, seeds and output lengths. Compare the ordinary DSpark configuration against copy enabled on rewrites and non-copying controls at each loop depth. Report per-workload decode tokens/s, latency distributions and sample counts. The 2.5–4× speedup and zero-regression targets require these measurements.
