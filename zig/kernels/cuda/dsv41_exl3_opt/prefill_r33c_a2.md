# r33c A2 prefill audit

Base `ab76bd6d4`. All tests ran on a local Linux CUDA host. Both new runtime flags default to zero. The 3,017.2 tok/s PF46.5K result implies 678.78 ms per equivalent 2,048 tokens. Reaching 3,200 tok/s requires 640.00 ms, a reduction of 38.78 ms on that same metric. The supplied ~585 ms/chunk is a profiled stage total with a different denominator. The 86.36 ms gather figure is 13.82% of the earlier 624.8 ms profile.

## Which projections run

The following counts are per rank of the two-rank Flash target, from the 39 local EXL3 safetensor headers, the TP split in `weights.Loader.block`, and the actual loops in `model.fillChunkImpl`. E is a fully encoder-only chunk, F a full T=1 chunk, and F2 a full T=2 chunk with the repository's example core [24,36). Bulk M is 2,048. At the replay boundary, L20 builds its KV source on all incoming rows before the suffix is compacted. Subsequent M can be smaller. The head runs on one row.

| Prefill projection in prompt.zig | M × N × K per rank | Calls E / F / F2 | r33b lane-packed dispatch at bulk M | Stage | Modeled ms/call |
|---|---|---:|---|---|---:|
| attentionImpl, wq_a | M × 1280 × 5120 | 20 / 40 / 52 | Five-bit V4 except L0 six-bit r24 | a_q | .236 / .239 |
| attentionImpl, wkv | M × 512 × 5120 | 20 / 40 / 52 | Same width split as wq_a | a_q | .187 / .188 |
| attentionImpl, wq_b | M × 16384 × 1280 | 20 / 40 / 52 | Five-bit V4 | a_q | .486 |
| attentionImpl, wo_a slices | M × 1024 × 4096 | 80 / 160 / 208 | Four five-bit V4 GEMMs per visit, strided input and output | a_woa | .179 per slice |
| attentionImpl, wo_b | M × 5120 × 4096 | 20 / 40 / 52 | Five-bit V4, FP32 output | a_woa | .478 |
| kvSourceUpdate, compressor wkv | M × 512 × 5120 | 4 / 4 / 4 | Five-bit V4 on EXL3; L2/8/14 FP32, L20 BF16 | a_core | .194 / .187 |
| kvSourceUpdate, compressor wgate | M × 512 × 5120 | 3 / 3 / 3 | Five-bit V4 on EXL3; L2/8/14 FP32 | a_core | .194 |
| kvSourceUpdate, indexer wk | 1024 × 128 × 512; L20 uses 2048 × 128 × 512 | 4 / 4 / 4 | Eight-bit r24 | a_core | .009 / .018 |
| indexer, wq_b | M × 4096 × 1280 | 3 / 8 / 11 | Five-bit r24 | a_idx | .150 |
| indexer, weights_proj | M × 32 × 5120 | 3 / 8 / 11 | FP32 cuBLAS at bulk M | a_idx | .157 |
| engramApply, wkv | M × 25600 × 3072 | 2 / 2 / 2 | L1 five-bit and L14 four-bit r24, FP32 output | engram | 1.617 / 1.581 |
| moeImpl, router logits | M × 384 × 5120 | 20 / 40 / 52 | FP32 cuBLAS after conversion | moe | .194 |
| tfq3.sharedDenseBuffers, shared gate + up | M × 2304 × 5120 | One per fast-shared visit | FP16 dequant and cuBLAS, FP32 output | moe, shared side | .232 |
| tfq3.sharedDenseBuffers, shared down | M × 5120 × 1152 | One per fast-shared visit | FP16 dequant and cuBLAS, FP32 raw down | moe, shared side | .214 |
| loopExperts/sharedLinear, separate shared gate, up, down | m × 1152 × 5120 twice; m × 5120 × 1152 once | Per adapted visit without fused shared, each in ceil(M/128) groups | Grouped EXL3, m ≤ 128 | moe |  .017–.019 per gate/up and .021–.024 per down group at m=128 |
| head | 1 × 64640 × 5120 | 0 / 1 / 1 | Six-bit grouped EXL3, local vocabulary half | head | .910 |

There is one latent `wkv`. The loader has no separate attention `wkv_b`. Index queries run at L2/8/14/20/24/28/32/36 when compressed entries exist. The table gives the EXL3 header configuration. The loader documents 27 BF16 indexer/compressor linears for EAQ v1.1. A replicated plain BF16 weight takes `mmRows → linearBf16` before EXL3 dispatch. The head, small grouped calls, canonical-strip weights, and TFQ3/expert kernels keep their existing dispatch. Non-TFQ3 layers use `exl3_experts.prompt` for six routed experts plus shared, with per-expert row counts. Gate and up each have (mₑ,1152,5120) and down has (mₑ,5120,1152). The eligible seven-slot path can use x3pf or prompt_moe. TFQ3 without a fused shared expert uses the EXL3 shared group. The index scoring GEMM is a separate query–cache product whose width grows with context.

Full bulk visits equal 40 + (depth−1) × core width. The [24,36) fixture reaches 64 at T=3. `model.checkLoopLayers` requires the core to start after L20 and end before L40. Active adapted visits add rank-16 LoRA projections on the matching Q/KV, grouped WO and shared linears, with inner and outer shapes (M,16,K) and (M,N,16) per target or group. Optional logit-CD can rerun the coda and head for one row. DSpark absorption after the head takes up to 128 retained rows, one grouped (m,5120,15360) main projection and three grouped (m,512,5120) stage KV projections. None of these small calls selects packed V4.

**Timing attribution.** The supplied GB10 measurements cover ~71 ms for a_q + a_woa, ~263 ms for MoE and 86.36 ms for both gathers. The phase markers combine launches. For example, a_q includes Q/KV and RoPE, while a_woa covers four WO slices and WO_B. Exact GB10 milliseconds for each named projection cannot be recovered from these measurements. The table's numeric column is a one-pass traffic model at 273 GB/s. For packed EXL3 it uses [4MK + (bits/8 + 2)KN + output_bytes × MN] / 273e6, including the FP8 activation and weight write/read. For cuBLAS it counts two inputs and one output in their GEMM storage types. The grouped rows count BF16 inputs, 4/5-bit shared or six-bit head weights and one output pass. These illustrative costs exclude scale vectors, cache replays, decode work, conversions, scheduling and launch latency.

## Dense candidate and GB10 sensitivity

`TF_DS_PFDENSE_V4_EXT=1` packs each K32 × N128 weight tile once in QMMA operand order into the existing per-stream W workspace. BM64 serves N ≤ 512; BM128 serves the remaining allowlisted shapes at M ≥ 256. r33b decodes the same tiles for each of the 16 or 32 row tiles. Input FWHT, peak scaling and FP8 quantization were already fused. Each output CTA still applies the existing FP32 scale and output transform. The A swizzle and the two synchronization points in the unrolled loop are retained. SASS cannot supply measured bank-conflict or L2-hit rates.

| Static sm_121 instructions in the two-K32 loop | r33b | Packed | QMMAs per warp, both versions |
|---|---:|---:|---:|
| BM64 | 364 | 77 | 16 |
| BM128 | 338 | 86 | 32 |

The BM128 loop drops 32 IDP.4A, 16 HFMA2 and 20 SHFL instructions. Standalone packing adds one launch and KN bytes of temporary output per projection. Q_B and WO_B each stage 20 MiB, close to the 24 MiB L2 budget. Each Engram stages 75 MiB. A cold write and read adds .154 ms and .576 ms respectively at 273 GB/s. The N128 index key launches only 16 or 32 compute CTAs, underfilling 48 SMs.

For a reproducible sensitivity calculation, approximate each static loop slot as one issued warp instruction, four schedulers per SM, and assume 2 GHz. Q_B has 2,048 CTAs × 8 warps × 20 loop iterations × 252 removed slots, equivalent to .215 ms at full issue. For the pre-existing five-bit V4 calls of an encoder-only chunk the equivalent is 14.91 ms, and staging those weights entirely through DRAM costs 10.02 ms. Their difference is **4.90 ms/chunk** in this simplified scenario before pack instructions and launches. Applying the same calculation to the newly eligible calls using the r24 K32 loop sizes (227/243/237/223 slots at 4/5/6/8 bits) gives another 2.85 ms of issue time and 1.34 ms of packed traffic. The combined dense scenario is **6.41 ms/chunk** before packing work. Per-shape bank stalls, predication, cache hits, HMMA/QMMA throughput, overlap and clock can move the result in either direction. The complete packed dense table costs **47.07 ms per encoder chunk** under its one-pass payload assumptions, including the newly eligible shapes. This is a traffic budget, not an observed latency or a projected end-to-end speedup.

## Routed and shared MoE

`TF_DS_TFQ3_PF_V4=1` uses signed int8 and one FP32 scale per 128 adjacent columns of each routed down slot. Quantization starts from the signed r33b BF16 output. Each warp owns its scale and codes. The ordered combine reads six routed slots, then applies the raw shared FWHT and weight. Both candidate kernels are free of global atomics. Unadapted direct-FP8 rows ≥ 256 with the fast shared side workspace, ordered raw join and aligned D select the pair. Adapted or unsupported paths keep their original arithmetic when the r33b atomic flag is off.

At R=2,048, D=5,120 and I=1,152, the two local FP8 layer headers give the following exact compressed payloads **per rank**. They include one FP16 scale per 128×128 weight block per matrix.

| Layer | Routed GU bytes, all 384 | Routed down bytes | Shared GU + down bytes | Routed cold ms at 273 / 255 / 217.9 / 187.5 GB/s |
|---|---:|---:|---:|---:|
| L2, 383 two-bit GU and one three-bit GU | 1,134,489,600 | 849,623,040 | 11,061,360 | 7.27 / 7.78 / 9.11 / 10.58 |
| L12, 377 two-bit GU and seven three-bit GU | 1,143,336,960 | 849,623,040 | 8,849,520 | 7.30 / 7.82 / 9.15 / 10.63 |

All routed down matrices in these shards are three-bit. The cold scenario reads each active expert once. Grouped 8K weight demand depends on per-expert route counts, roughly Σ ceil(mₑ/64) × expert_bytes before cache reuse, with zero demand for inactive experts. The weights exceed 24 MiB by orders of magnitude. Achieving 255 instead of 217.9 GB/s saves ~1.33 ms per such weight sweep, conditional on being DRAM-bound. GU already uses pair LUTs, K128 ping-pong staging and row-count specializations, with lookahead for tiles of up to 32 rows. Both GU and down use 512-thread CTAs at one resident CTA per SM. A second 512-thread CTA would require at most 64 registers/thread. A register cap can introduce spills.

| Other logical traffic per eligible full visit | Bytes |
|---|---:|
| FWHT input BF16 read + rotated FP16 and FP8 writes + input scale writes | 52,756,480 |
| Fused GU packed activation and scale write + down read | 29,196,288 |
| Routed BF16 slot write + ordered read, r33b | 251,658,240 |
| Routed int8 slot and FP32 scale write + ordered read, r33c | 129,761,280 |
| Raw shared down read + final FP32 output write in the join | 83,886,080 |

The routed-slot difference is **121,896,960 B/visit**. Both complete slot buffers exceed 24 MiB. At 273, 217.9 and 187.5 GB/s, the corresponding cold-stream time savings are .447, .559 and .650 ms/visit. The local FP8 manifest covers L2 and L12, giving **.89–1.30 ms/chunk** of traffic time if both select this path. Quantization, extra instructions, cache residency and overlap determine how much is exposed. GU output and its scales total 14,598,144 bytes one way, small enough to fit in L2 alone. Sorting, per-expert repeats, raw-shared dequant, cuBLAS, and concurrent streams prevent an exact split of the supplied 263 ms. The existing `TF_DS_TFQ3_PF_TIMING=1` reports FWHT, route, GU, down, shared, join and combine for eligible eager visits.

## Collectives

In `model.fillLayerRows`, attention writes pa → NCCL all-gather on the main stream → ga → FFN mHC/norm → x → router and experts. In `tfq3.prefillMoe`, input FWHT signals a fork event, shared dequant/GEMMs run on the side stream while the main stream executes routed work, and the main stream waits before the ordered join writes pm. Only then can `prompt.gather(pm, gm)` read its input. The next attention mHC or Engram materialization consumes gm. The indexer feeds attention upstream of gather_a. Starting gather_m before the current shared contribution is ready would read incomplete data.

Engram already reads host rows ahead. Its next local projection could run early using independent GPU buffers and a side stream, with its collective kept in rank order and its gate waiting for the residual. Only L1 and L14 provide this opportunity. Per-rank TP2 traffic per gather is 2,048 × 5,120 × 4 = 41,943,040 bytes to the peer. Ideal serialization at 200 Gb/s is 1.678 ms per gather, 3.355 ms for the two preceding gathers combined, or 67.11 ms for the 40 gathers of an encoder-only chunk. Queueing, protocol and launch overhead are additional. There is no dependency basis for a 10–25 ms same-layer shared/gather overlap, and this branch adds no collective or overlap flag.

## Local verification and target ablation

Commands from the worktree root, with the local Zig 0.17 executable on PATH. The final images retain every r33b export.

```bash
for sm in 121 75; do
    ARCH=sm_$sm bash zig/kernels/cuda/dsv41_exl3_opt/build.sh build/a2/sm$sm pfdense_v4_ext
    TFQ3_ARCH=sm_$sm TF_DS_TFQ3_V4=1 TFQ3_PF_ATOMICS=0 \
        bash zig/kernels/cuda/tfq3/build_fatbin.sh build/a2/sm$sm/tfq3-r33c.fatbin
done
cuobjdump --dump-resource-usage build/a2/sm121/tfq3-r33c.fatbin
cuobjdump --dump-sass build/a2/sm121/tfq3-r33c.fatbin
nvcc -O3 -std=c++17 -arch=sm_75 zig/kernels/cuda/dsv41_exl3_opt/check_pfdense_v4_ext.cu -o build/a2/check-dense
nvcc -O3 -std=c++17 -arch=sm_75 zig/kernels/cuda/tfq3/check_prefill_i8.cu -o build/a2/check-tfq3
dense=build/a2/sm75/dsv41_pfdense_v4_ext.fatbin
tf=build/a2/sm75/tfq3-r33c.fatbin
build/a2/check-dense "$dense"
build/a2/check-tfq3 "$tf"
compute-sanitizer --error-exitcode 1 --tool memcheck build/a2/check-dense "$dense"
compute-sanitizer --error-exitcode 1 --tool racecheck build/a2/check-dense "$dense" small
for tool in memcheck racecheck; do
    compute-sanitizer --error-exitcode 1 --tool "$tool" build/a2/check-tfq3 "$tf"
done
zig build -j4 --summary all
zig build test -j4 --summary all
zig build -Dtarget=aarch64-linux-gnu.2.39 -Dcpu=cortex_a725 -Dnvcc=/opt/cuda/bin/nvcc -Dsm=121 \
    -Doptimize=fast -j4 --prefix build/a2/target-with-cuda native --summary all
```

| New sm_121 export | Threads | Registers/thread | Dynamic + reserved shared bytes/CTA | CTAs/SM | Resident warps/48 |
|---|---:|---:|---:|---:|---:|
| dsv41_pfdense_pack_fp8 | 256 | 24 | 0 + 1,024 | 6 | 48 |
| dsv41_pfdense_packed_m64 | 256 | 80 | 16,384 + 1,024 | 3 | 24 |
| dsv41_pfdense_packed_m128 | 256 | 124 | 32,768 + 1,024 | 2 | 16 |
| tf_dsv41_direct_fp8_gp_down_8k_i8 | 512 | 128 | 25,088 + 1,024 | 1 | 16 |
| dsv41_tf_shared_combine_i8 | 256 | 38 | 0 + 1,024 | 6 | 48 |

Occupancy estimates use 65,536 registers, 100 KiB shared memory and 1,536 threads per SM. The r33b dense kernels use 80/127 registers; FP8 rotation uses 32 registers and 4 × K + 1,152 bytes for K input columns. The stock GU and down/BF16 kernels use 128 and 127 registers respectively.

Dense parity covers 20 cases, including all added widths, real projection dimensions, zero activations, tail rows, strides and output sentinels. Ten five-bit cases match the r33b V4 output bit-for-bit. Relative L2 error against the r24 FP16 lane GEMM with independently computed input FWHT is ≤ .038561; maximum absolute difference is 7.0. TFQ3 tests cover nine shuffled tiles across all four row-count branches, two shapes, three down widths, zero-scale bands and invalid picks. Both ordered joins match their FP32 host FMA oracles exactly. Worst per-slot quantization error is .5000022 scale steps. At D=5120, I=1152 synthetic relative L2 error against BF16 is .0065006, max absolute .15021205. All checked results are finite.

A local 257-row Zig integration run invoked `exl3_prefill.matmul` and `tfq3.moe(.prompt)` under each flag configuration. It used six routed experts (five two-bit GU, one three-bit), the shared expert, scales and tables from the rank-0 L2 fixture, with generated activations and routing. The dense input used the checkpoint’s L2 Q_A trellis, SUH and SVH through the normal strips and lane packers. Its FP32 output hash was dd537170f549539c in both arms. Across 1,315,840 real-weight MoE outputs the relative L2 difference was .00395416 and max absolute .00283855. This test exercises loader selection and the side-stream fork/join; full-model logits and acceptance require a model replay.

The native Zig build passed 31/31 steps and the AArch64 CUDA build passed 30/30. The Zig suite passed 669 tests, with 8 skipped and zero failures. Both full memchecks and both racechecks reported zero errors; racecheck also reported zero warnings. All 85 sm_121 exports have zero stack, spill stores, spill loads, LOCAL, LDL and STL. Encoded instructions match r33b for all 80 pre-existing exports. SHA-256 for the dense and TFQ3 sm_121 images is `625a1a72954c95be4effdfb3f34ca09e163e84c2d72ad219fbb13b9d976c76a9` and `3c23ced29affe4da848d5625c14d552e1de94fade12cea83454bb85ae7b4cd92`, respectively.

For Tier 2a after r32, set the same flags and images on both ranks. Keep the existing r33b shard selection, `TF_DS_DENSE_V3=1 TF_DS_PFDENSE=1 TF_DS_PFDENSE_V4=1 TF_DS_TFQ3_PF_ACC=1 TF_DS_TFQ3_SHARED_JOIN=1 TF_DS_TFQ3_EY_BF16=1 TF_DS_TFQ3_FP8_ACC=0`. Set `TF_DS_PFDENSE_FATBIN` and `TF_DS_TFQ3_FATBIN` to the two new sm_121 images. Compare (EXT, PF_V4) = (0,0), (1,0), (0,1), then the winning combination on the same tokens, chunk mask and both ranks. Check paired PF46.5K end-to-end, phase totals and Top-1/dPPL separately. The TFQ3 flag participates in the existing rank agreement. Dense flags follow the existing per-rank loader convention.
