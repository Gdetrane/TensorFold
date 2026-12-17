# Provenance & Upstream Stability Audit (`v1214-spark-rc1`)

This document records the complete source provenance of the `2× NVIDIA DGX Spark (GB10, sm_121)` TensorFold serving engine for `DeepSeek-V4.1-Flash-1214`, the exact build recipe for all runtime CUDA fatbins, the feature-flag contract, and the line-by-line audit of upstream / Mia-AiLab `v1.4`–`v1.4.2` stability fixes.

## 1. Source Commit Lineage (`bin-r55` + `bin-r63b` + `0073`)

Every production binary and runtime CUDA fatbin is built 100% from audited source in this repository — zero binary-only patches or ad-hoc local drops remain.

| Milestone | Commit / Source | Summary |
|---|---|---|
| Upstream base | `ashhart/TensorFold` `v1.0.2` (`f8fe17d24`) | Native Zig `0.17.0` + CUDA inference engine and HTTP server. |
| `dsv41` family base | `fbbc97132` (`base-fbbc971`, Bertholomus AI `deepseek-v41-zig`) | Native TP=2 `DeepSeek-V4.1-Flash` family, RoCEv2 RDMA ring, EXL3 mixed-pack, Engram, vision tower. |
| Community stability base | `64dfa55f1` | Applies the 53 verified `0001`–`0068` stability/spill/API patches (including `0021` image spill v2, `0024` mixed-pack, `0028` plain request text, `0029` Messages `thinking` default budget, `0033` `TF_DS_GRAPH_CAP`, `0068` `TF_DS_RDMA_CPUS`). |
| Waves `r24`–`r31b` | `f3902d791` → `dc26c08f4` | TFQ3 385-expert fused MoE kernels, Blackwell `sm_121` attention/prefill (`dsv41_dense3`, `dsv41_x3pf_v2`, `dsv41_prompt_moe`, `dsv41_index_score`, `dsv41_sparse_mla_pf`, `dsv41_mhc_pf_v2`, `dsv41_engram_pf`), `TF_DS_DECODE_ENQUEUE_OPT=1`, `TF_DS_TFQ3_SHARED_JOIN=1`, `r28` recurrent loop core (`TF_DS_LOOP_*`). |
| Waves `r33`–`r39` | `76ed52166` → `c10bd60ad` | Direct-E4M3-LUT 8 KiB kernels (`TF_DS_TFQ3_FP8_DIR`, supporting `K = 2, 3, 4` including `r64` E-Means 4-bit W2 custom `pw_fp8_tables.bin` drop-in with zero engine edits), `TF_DS_PF_GATHER_FP16=1`, `TF_DS_IDX_SPLIT_BALANCED=1`, `TF_DS_TFQ3_PF_SHARED_OVERLAP=1`, `r34` adaptive loop depth (`TF_DS_LOOP_THINK_ONLY=1`, `TF_DS_LOOP_MIN_THINK_TOKENS=1024`), `r37` v2/v3 zero-sync tree speculation (`TF_DS_TREE_SPEC=1`, `TF_DS_TREE_TEMP_ONLY=1`). |
| Waves `r40`–`r44` | `cac38164c` → `9e51f6477` | Pooled MVT tree pricing (`TF_DS_TREE_MVT=1`), `TF_DS_GRAPH_CAP=384`, contention-aware prefill chunk capping (`TF_DS_PREFILL_INTERLEAVE_CHUNK=352`, `TF_DS_PREFILL_INTERLEAVE_MS=100`). |
| Waves `r52`–`r54` | `8238feda4` → `3ec641014` | Cognitive budget governor (`TF_DS_THINK_BUDGET_GUARD=1`, `TF_DS_THINK_RESERVE_FRAC_BPS=500`), lazy path sampling (`TF_DS_TREE_PATH_SAMPLE=1`), keyed MVT (`TF_DS_TREE_MVT_KEYED`), slicing-by-8 IEEE CRC-32 NVMe spill restore (`TF_DS_SPILL_SLICED_CRC=1`). |
| **`bin-r55` (`r55/integrated`)** | `f8cd3e014f65921396eb747b9f4f74f37690861e` | 3-way merge of Grace ARMv9.2 PMULL+CRC32X spill restore (`57e1102a1`, `TF_DS_SPILL_ARM_CRC=1`), `sm_121` mapped top-k tree readout (`a5610bbbc`, `TF_DS_TREE_MAPPED_TOPK=1`), and `sm_121` batched `WO_A4` prefill (`a718a457a`, `TF_DS_PF_WOA4=1`). |
| **`bin-r63b` (`r55-multidepth`)** | Applied cleanly atop `f8cd3e014` | Pure Zig extension adding opt-in `TF_DS_R63B_TREE3=1` (3-pass `D = 1, 2, 3` tree verification with dedicated `p2` SWA staging bank `tree_gpu.Storage.second`, `0x80` nibble tag `t3_tag`, startup agreement bit 13 `tree3_bit`, and calibrated `TF_DS_TREE_MVT_T3_{BASE,DELTA}`) plus opt-in `TF_DS_R63B_PROFILE=1` telemetry. Zero behavioral change when unset/0 (`bin-r55` compatible). |
| **Stability fix `0073`** | Applied cleanly atop `r63b` | `1214` `tokenize_prompt` grounding token boundaries in `tokenizer.zig` and `server/messages.zig` (see §3). |
| **Offline inputs tools (`tf-dsv41-rank-cache`)** | Bertholomus AI `ee610b57` + mixed-pack `wantsShards` | Adds standalone CPU-only `tf-dsv41-rank-cache` (with mixed-pack BF16 `.weight` support) and `tools/dsv41-zig/inputs/{make_token_map.py,node_inputs.sh}` so the container image is 100% self-contained with zero secondary repo checkouts and zero serving hot-path changes. |

### Non-Serving / Excluded Post-`r55` Commits

Audited and intentionally excluded from the production serving tag `v1214-spark-rc1`:
- `r57`/`r58` (`c800a1901`, `2c1e4fcae`): offline L39 per-expert trace & short-prompt Hessian capture hooks (calibration-only).
- `r62/1214-mixed-pack-sm121` (`94a323e28`, `3459872d3`): unpromoted experimental 3-bit down lookahead; live `r62`, `r63`, and `r64` all serve on unmodified `bin-r55`.
- `r62c/r55-calibration.patch`: one-off DSpark drafting calibration probe.
- `bin-r63b-tap`: temporary activation-tap binary for offline `r65` Phase 0 `KL0` trainer parity verification.
- `r64` (`r64-1214-37L-emeans4b`): pure weight + custom 4-bit E-Means `pw_fp8_tables.bin` LUT drop-in (`bytes[0:5136]` 2b/3b bit-identical to stock, custom 4-bit `W2` centroids on `L18, L19, L35–L39`); requires **zero engine code changes** over `bin-r55` / `bin-r63b`.
- `r65` / `r66`: training and offline formal certification waves; no Zig/CUDA engine commits exist yet (`v1214-spark-r1` will cut once those waves conclude).

---

## 2. Reproducible CUDA Fatbin Manifest (11 External + 23 Embedded)

`Containerfile` builds both:
1. **23 embedded CUDA fatbins** via `zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121` (including `dsv41_loop`, `dsv41_ops`, `dsv41_torch`, `dsv41_shard`, `dsv41_rdma`).
2. **All 11 external `sm_121` runtime fatbins** via `tools/dsv41-zig/build_spark_kernels.sh /opt/tensorfold/kernels`, eliminating all legacy `/r24`, `/r25`, `/bin-r*` host binary bind mounts:

| Installed Path | Source Unit | Exact `nvcc` Flags (`-arch=sm_121 --fatbin`) | Runtime Env Var |
|---|---|---|---|
| `/opt/tensorfold/kernels/dsv41_tfq3.fatbin` | `zig/kernels/cuda/dsv41_tfq3.cu` | `-O3 --use_fast_math -std=c++17 -DTFQ3_PF_ATOMICS=0 -DTFQ3_V4_GROUPED=0 -DTFQ3_V4_SLOT=1 -DTFQ3_V4_DW=1 -DTFQ3_V4_SHARED=1` | `TF_DS_TFQ3_FATBIN` |
| `/opt/tensorfold/kernels/dsv41_tfq3_join.fatbin` | `zig/kernels/cuda/dsv41_exl3_opt/prompt_moe.cu` | `-O3 -std=c++17 --use_fast_math -DDSV41_TFQ3_JOIN_PROBE` | `TF_DS_TFQ3_JOIN_FATBIN` |
| `/opt/tensorfold/kernels/dsv41_dense3.fatbin` | `zig/kernels/cuda/dsv41_dense3/dense3.cu` | `-O3 -std=c++17` | `TF_DS_DENSE3_FATBIN` |
| `/opt/tensorfold/kernels/dsv41_pfdense_v4.fatbin` | `zig/kernels/cuda/dsv41_exl3_opt/pfdense_v4.cu` | `-O3 -std=c++17` | `TF_DS_PFDENSE_FATBIN` |
| `/opt/tensorfold/kernels/dsv41_x3pf_v2.fatbin` | `zig/kernels/cuda/dsv41_exl3_opt/x3pf.cu` | `-O3 -std=c++17 -DDSV41_X3PF_V2` | `TF_DS_X3PF_FATBIN` |
| `/opt/tensorfold/kernels/dsv41_prompt_moe.fatbin` | `zig/kernels/cuda/dsv41_exl3_opt/prompt_moe.cu` | `-O3 -std=c++17` | `TF_DS_PREFILL_MOE_FATBIN` |
| `/opt/tensorfold/kernels/dsv41_mhc_pf_v2.fatbin` | `zig/kernels/cuda/dsv41_mhc/mhc_pf_v2.cu` | `-O3 -std=c++17 -frandom-seed=mhc_pf_v2` | `TF_DS_MHC_PF_FATBIN` |
| `/opt/tensorfold/kernels/dsv41_index_score.fatbin` | `zig/kernels/cuda/dsv41_index_score/score.cu` | `-O3 -std=c++17` | `TF_DS_INDEX_SCORE_FATBIN` |
| `/opt/tensorfold/kernels/dsv41_sparse_mla_pf.fatbin` | `zig/kernels/cuda/dsv41_sparse_mla/prefill.cu` | `-O3 -std=c++17` | `TF_DS_SPARSE_MLA_FATBIN` |
| `/opt/tensorfold/kernels/dsv41_engram_pf.fatbin` | `zig/kernels/cuda/dsv41_engram/prefill.cu` | `-O3 --fmad=false --ftz=false` | `TF_DS_ENGRAM_FATBIN` |
| `/opt/tensorfold/kernels/dsv41_tree_attn.fatbin` | `zig/kernels/cuda/dsv41_tree_attn.cu` | `-O3` | `TF_DS_TREE_FATBIN` |

Every fatbin is audited at build time via `cuobjdump --dump-resource-usage` and `--dump-sass` for `0` stack bytes, `0` spill loads/stores, `0` `LDL`/`STL`, and `0` FP64 instructions on `sm_121`.

---

## 3. Upstream / Mia `v1.4`–`v1.4.2` Stability Audit & Disposition Table

Each stability item from upstream `ashhart/TensorFold` (`v1.4.0`–`v1.4.2`) and Mia-AiLab's `v1.4.2` patch queue was audited directly against `f8cd3e014` (`zig/src/families/dsv41/`, `zig/src/server/`, `zig/src/core/`):

| Item | Description | Disposition | Audit Rationale & Code Evidence |
|---|---|---|---|
| **`0079`** | Multi-stream CUDA data race (per-stream cuBLASLt workspaces + deferred mHC await) | **N/A (verified safe by architecture)** | Fixes two races introduced in upstream `v1.4.x`'s rewritten `deepseek_v41/` family (`plain_blas.zig` sharing one cuBLASLt workspace with `TF_DSV41_BRANCHES`, and `block_prefill_attn.zig` `ced_stash` missing `moe.awaitCoefs()`). Neither `plain_blas.zig` nor `ced_stash` exists in `dsv41/`. Verified `dsv41/`: `cublaslt.zig` is used only synchronously on main `m.stream` by `vit.zig`; `tfq3.zig`'s `TF_DS_TFQ3_PF_SHARED_OVERLAP=1` (`m.tq_side_blas`) runs `cublasGemmEx` on `sd.s` while `m.stream` runs exclusively custom TFQ3 CUDA kernels (`routedGrouped`, zero concurrent cuBLAS calls) and synchronizes via `sd.join` before returning; `round.zig`'s `mhc_defer` (`TF_DS_MHC_CUDA=0` in prod) calls `rd.joinSide(e)` at every stretch boundary (`round.zig:1995,2019,2042`). |
| **`0080`** | Host program cache memory leak under CUDA graph eviction | **N/A (no host program cache in `dsv41/`)** | Fixes unbounded `Batch.programs` / `Graphed.programs` host arenas introduced by `v1.4.x`'s `block.emit` IR emitter (`deepseek_v41/{batch,forward_graph,graphs}.zig`). Our `dsv41/` engine captures CUDA graphs directly in `round.Graphs` (`round.zig:1543–1640`, `graph_cache.Lru(Key, Entry)`). Each `Entry` stores only value structs `{ exec, start, end }` with zero per-entry heap allocations, and `Graphs.run()` calls `old.exec.deinit()` immediately upon LRU eviction (`round.zig:1624–1626`). |
| **`0073`** | `1214` `tokenize_prompt` control-token / grounding boundaries | **APPLIED** | Directly applicable to `DeepSeek-V4.1-Flash-1214`. In `f8cd3e014`, `0028-plain-request-text` (`messages.maskControls` → `Tokenizer.maskAdded`) masked all added tokens in every role, breaking `1214`'s 8 vision grounding markers (`<｜ref｜>`, `<｜/ref｜>`, `<｜box｜>`, `<｜/box｜>`, `<｜point｜>`, `<｜/point｜>`, `<｜polygon｜>`, `<｜/polygon｜>`) when replayed in multi-turn assistant history. Ported cleanly to `zig/src/core/tokenizer/tokenizer.zig` (`maskAddedExcept`), `zig/src/server/{model_text,hf_text,messages}.zig`: keeps all 8 grounding tokens unmasked in assistant `content`, `reasoning`/`reasoning_content`, and `tool_calls[*].function.arguments` (keys & values), while keeping them masked in user/system/developer/tool inputs and `function.name`, and continuing to mask all other control tokens (`<｜User｜>`, `<｜end▁of▁sentence｜>`, `</think>`, DSML) everywhere. Verified by new Zig unit tests in `tokenizer.zig` and `messages.zig`. |
| **`0085`** | Local `/v1/messages` translator accepting `thinking: {"type": "enabled"}` without `budget_tokens` | **ALREADY PRESENT** | Verified byte-for-byte identical in `zig/src/server/anthropic_translate.zig:281–290` (originating from patch `0029` in base commit `64dfa55f1`, which `0085` re-numbered for Mia's `v1.4` queue). Local HTTP frontend translation only; zero external or paid API usage. Falls back to `--thinking-budget` when `budget_tokens` is absent or `null`, while rejecting non-positive, non-integer, or `>= max_tokens` values. |
| **`0088`** | Content-keyed image prompt caching | **ALREADY PRESENT** | Fully implemented in `f8cd3e014` for both RAM prompt cache and NVMe Spill v2 (from `0006` + `0021-dsv41-spill-pictures` + `0043-picture-resume-skip`): `server/prompt.zig:101–127` hashes each prepared image with SHA-256, derives per-position `cache_key` words via `prompt_cache.pictureId(digest, j)` (`>= 0x8000_0000`), and records full 32-byte digests in `cache_media` for Spill v2 manifest v3; `core/lane_host.zig:68–80` enforces `cacheable(r)` and `tierMedia(r)` span matching (`TF_DS_IMAGE_CACHE=0` disables caching safely); `dsv41/lanes.zig:402–455` skips vision-tower execution for pictures strictly preceding a resumed prefix cut. |
| **`spark-attic` (`TF_CUDA_CARVEOUT`)** | Optional headless display-memory carveout (`~1.75–2.0 GiB/Spark`) | **N/A (architectural `v1.4` paged-KV feature)** | Upstream `v1.4.2` (`zig/src/cuda/carveout.zig` + `deepseek_v41/kv/device.zig`) maps DRM/VMM display-carveout spans into `v1.4`'s paged-KV family tensors because pure EXL3 `1214` (`95.9 GiB/rank`) only leaves `3.5–6.3 GiB` free UMA. Our `dsv41/` fork allocates KV from a single contiguous `prompt.Arena` (`cuMemAlloc`) and, paired with `r64-1214-37L-emeans4b` Direct-FP8 (`75.29 GiB/rank`), already leaves **`16.3–16.9 GiB/Spark`** free UMA at native `1M` context (`1.5M` KV pool) — `~3×` more headroom without a host daemon. Host-side headless detection stays cleanly in the recipe `doctor` CLI. |

---

## 4. Key Runtime Feature Flags (`v1214-spark-rc1`)

- **Core Direct-FP8 37L (`r60`–`r64` E-Means 4-bit W2):**
  - `TF_DS_TFQ3_DIR`, `TF_DS_TFQ3_FP8_DIR`, `TF_DS_TFQ3_LAYERS=0-19,23-39`
  - `TF_DS_TFQ3_DW=1`, `TF_DS_TFQ3_DW_V8=0`, `TF_DS_TFQ3_EY_BF16=1`, `TF_DS_TFQ3_PF_ACC=1`, `TF_DS_TFQ3_PF_GU_REUSE=1`, `TF_DS_TFQ3_PF_DOWN_REUSE=1`, `TF_DS_TFQ3_PF_LANE_LUT=1`, `TF_DS_TFQ3_PF_SHARED_OVERLAP=1`, `TF_DS_TFQ3_SHARED_JOIN=1`
  - Works drop-in with `r64-1214-37L-emeans4b`'s custom `pw_fp8_tables.bin` (4-bit E-Means `W2` centroids on `L18, L19, L35–L39`).
- **Blackwell `sm_121` Prefill, Attention & Contention Slicing (`bin-r55`):**
  - `TF_DS_DENSE_V3=1`, `TF_DS_PFDENSE=1`, `TF_DS_PFDENSE_V3=1`, `TF_DS_PFDENSE_V4=1`, `TF_DS_PF_GATHER_FP16=1`, `TF_DS_PF_WOA4=1`, `TF_DS_X3PF=1`
  - `TF_DS_MHC_CUDA=0`, `TF_DS_MHC_PF=1`, `TF_DS_MHC_PF_V2=1`
  - `TF_DS_IDX_SPLIT_BALANCED=1`, `TF_DS_INDEX_SCORE_CUDA=1`, `TF_DS_SPARSE_MLA_PF_CUDA=1`, `TF_DS_SPARSE_MLA_H32=1`, `TF_DS_SPARSE_MLA_V2=1`
  - `TF_DS_ENGRAM_LOCAL_OPT=1`, `TF_DS_PREFILL_ENGRAM_UNIQUE=1`, `TF_DS_PREFILL_RING_STORE=1`, `TF_DS_PREFILL_TOPK=1`
  - `TF_DS_DECODE_ENQUEUE_OPT=1`, `TF_DS_GRAPH_CAP=384`, `TF_DS_PREFILL_INTERLEAVE_CHUNK=352`, `TF_DS_PREFILL_INTERLEAVE_MS=100`
- **Tree Speculation & Cognitive Budget Governor:**
  - `TF_DS_TREE_SPEC=1`, `TF_DS_TREE_TEMP_ONLY=1`, `TF_DS_TREE_MAX_STREAMS=4`, `TF_DS_TREE_MAX_DRAFT=8`, `TF_DS_TREE_MAX_BRANCH=3`, `TF_DS_TREE_TAU=0.15`
  - `TF_DS_TREE_MVT=1`, `TF_DS_TREE_MVT_COSTS=3130`, `TF_DS_TREE_MVT_ADAPTIVE=0`, `TF_DS_TREE_MVT_DEPTH=0`, `TF_DS_TREE_MVT_KEYED=0`, `TF_DS_TREE_PATH_SAMPLE=1`, `TF_DS_TREE_MAPPED_TOPK=1`
  - `TF_DS_THINK_BUDGET_GUARD=1`, `TF_DS_THINK_RESERVE_FRAC_BPS=500`, `TF_DS_STALL_EXCISION=0`, `TF_DS_STALL_HESITATION=0`
- **Experimental Multi-Depth Adaptive Looping (`D = 1, 2, 3`, `bin-r63b` — default OFF):**
  - Requires a native `1214` 3-pass loop adapter (`TF_DS_LOOP_DIR`, `passes >= 3`, `control=false`). Do **not** load `1017`'s adapter on `1214`.
  - Depth control: `TF_DS_LOOP_MODE=auto|always|off`, `TF_DS_LOOP_DEPTH=1|2|3`, `TF_DS_LOOP_THINK_ONLY=1`, `TF_DS_LOOP_MIN_THINK_TOKENS=1024`, `TF_DS_LOOP_THINK_ESCAPE=1`, `TF_DS_LOOP_FUSE=1`, `TF_DS_LOOP_REPLAY_CUT=1`
  - `D = 3` tree verification: `TF_DS_R63B_TREE3=1`, `TF_DS_TREE_MVT_DEPTH=1`, `TF_DS_TREE_MVT_KEYED=0`, `TF_DS_TREE_MVT_ADAPTIVE=0`, `TF_DS_TREE_MVT_T3_BASE=3848`, `TF_DS_TREE_MVT_T3_DELTA=600` (measured calibrated ticks for `2× GB10`; no default).
  - Profiling (disabled in serving): `TF_DS_R63B_PROFILE=0`
- **NVMe Spill v2 (Grace ARMv9.2 PMULL + CRC32X):**
  - `TF_DS_SPILL_ARM_CRC=1`, `TF_DS_SPILL_SLICED_CRC=1`, `TF_DS_SPILL_PROFITABILITY_GATE=1`, `TF_DS_SPILL_GATE_MIN_REUSE_HITS=2`, `TF_DS_SPILL_URING=0`
- **Transport & Vision:**
  - `TF_RDMA_GID_INDEX=3`, `TF_RDMA_IDLE_S=2`, `TF_RDMA_NAP_US=500` (must be `>= 1`), `TF_DS_RDMA_CPUS=0`
  - `TF_DS_VISION=1`, `TF_DS_IMAGE_CACHE=1` (default ON)
