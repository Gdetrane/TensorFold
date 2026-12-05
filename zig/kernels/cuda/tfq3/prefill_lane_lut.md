# Grouped TFQ3 prefill on GB10

`TF_DS_TFQ3_PF_LANE_LUT=1` selects `tf_dsv41_tfq3_gp_gu_lane_lut` and `tf_dsv41_tfq3_gp_down_lane_lut` for grouped BM48/BM64 prompts of at least 256 rows. It supports each expert's actual 2–5-bit projection width. Down needs an even number of 128-column bands and ordered output. Other shapes use their existing dispatch. The switch defaults off, works independently of the two reuse switches, and contributes to the rank agreement digest only when enabled. An older image loads with the switch off. Enabling the switch requires both new exports.

Implementation in `3bc571993`, relative to the repository root.

| File | Changed sections |
|---|---|
| `zig/kernels/cuda/tfq3/tfq3_common.cuh` | 23–33 and 131–153, shared sizing, independent trellis history and replica indexing |
| `zig/kernels/cuda/tfq3/tfq3_grouped_v2.cuh` | 38–145 and 170–239, warp copy mapping, vector MMA operand and stage barriers |
| `zig/kernels/cuda/tfq3/tfq3_input_reuse.cuh` | 33–91 and 127–178, table construction, row/width dispatch and exports |
| `zig/src/families/dsv41/tfq3.zig` | 47–61, 267–269, 359, 402–411, 437 and 1003–1013, runtime selection, shared-memory opt-in and agreement |
| `zig/kernels/cuda/tfq3/bench_ab.cu` | 74–96, 159–160, 225–228, 351–372 and 666–682, simultaneous reuse baseline and mixed-width fixtures |

## Target instruction and memory costs

Each lane reads its two affine half2 coefficients and centroids from shared memory. The candidate gives each of the 32 lanes a centroid replica for 2/3-bit codes and each half-warp lane an affine replica. The 4/5-bit codebook uses eight replicas. The candidate stages the original activation into the four-word order consumed by HMMA. Four aligned 32-byte source sectors per warp write disjoint banks. Each consumer then reads a complete A operand with one `LDS.128`. For up to 32 live rows two whole K128 activation stages fit in the 16 KiB epilogue arena. Larger tiles double-buffer K64 there. Padded rows copy the tile's last valid source row and have no epilogue.

Static SASS instruction slots per warp for one K128 iteration on a 32-row tile, built at `sm_121`. Counts include predicated instructions and both sides of any forward branch in the indicated span. Addresses are hexadecimal, inclusive, in the individual export. A row has 32 `HMMA.16816.F32` instructions.

| Stage | SASS span | Instructions | Per HMMA | SHF | LOP3 | IMAD | LEA | MOV | LDS | LDG | LDGSTS | BAR.SYNC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-bit GU reuse | 48e0–69a0 | 525 | 16.41 | 96 | 54 | 40 | 32 | 90 | 86 | 2 | 2 | 2 |
| 2-bit GU lane LUT | 15560–16f50 | 416 | 13.00 | 98 | 54 | 65 | 4 | 1 | 67 | 2 | 4 | 1 |
| 3-bit down reuse | 11af0–14000 | 594 | 18.56 | 103 | 65 | 56 | 36 | 101 | 86 | 7 | 2 | 2 |
| 3-bit down lane LUT | 35a0–5080 | 431 | 13.47 | 100 | 52 | 80 | 2 | 2 | 67 | 7 | 4 | 1 |

All four spans have 32 HFMA2, 16 FFMA, and zero PRMT, FMUL or F2FP. Sixteen word-pair affine reads and 32 centroid reads feed the HFMA2 results. The hash multiply, shared address calculation, dependent lookup and HMMA remain on the dependency chain. SASS establishes the dependencies. Measuring stall cycles needs GB10 counters. At 48 live rows the GU span drops from 608 to 452 instructions and down from 729 to 470 for 48 HMMAs each.

The shipping paired GU/down use 128/128 registers per thread, compared with 128/126 for reuse. All four run 512-thread CTAs. A 64K-register SM admits one CTA, or 16 resident warps out of 48. A limit of 80 or 96 registers still admits one. The candidate requests 57,344 dynamic shared bytes per CTA, compared with 17,920 for reuse. Its 56 KiB shared allocation also precludes a second CTA within the 100 KiB SM budget. The unsuffixed legacy GU/down exports use 122/114 registers with 256-thread CTAs and fit two each by registers and shared memory. They contain 13,232/12,792 static slots in total. Their four K128 spans, in address order, contain 1,156/1,187/1,319/1,287 slots for GU and 1,149/1,170/1,300/1,274 for down. These spans contain width-specific codebook alternatives and row predicates. The live low-bit baseline dispatches the paired reuse exports. [NVIDIA compute-capability specifications](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)

The additional 38.5 KiB per CTA lives in shared memory. Global scratch growth is zero. At 2,048 tokens the rotated GU input is 20 MiB per rank. The six-slot down activation is 27 MiB, already larger than the stated 24 MiB GB10 L2. Each down tile reads its contiguous expert rows. Concurrent packed-weight streams compete with both inputs. Padding can increase issued activation bytes, and the 4-byte asynchronous copies can use L1. The model assumes no improvement in DRAM traffic.

**Chunk estimate.** As a worked issue-rate model, take 384 experts with exactly 32 rows apiece, 2/2/3-bit routed weights, 48 SMs at 2.2 GHz and four issued warp instructions per SM per cycle. GU executes 384 × 9 × 16 × 40 warp-K128 iterations per rank. Down executes 384 × 20 × 16 × 9. On steady iterations half the baseline warps skip the two GU copy paths (15 and 15 slots) and down copy paths (15 and 20). That gives about 94 and 145.5 fewer slots per warp-K128 respectively, or **0.87 ms per eligible visit**, **15.7 ms per 18 visits**, and **31.4 ms if all 36 visits resemble this case**. The model excludes table initialization, epilogues and the last iteration's different copy predicates. Fully overlapping the saved issue time with DRAM can give a near-zero gain. Route skew, instruction-cache behavior and shared/L1 carveout can change the result in either direction.

At this same shape the cold routed weights alone total 384 × 5,120 × 1,152 × 7/8 = 1,981,808,640 bytes per rank per visit, or 7.26 ms at 273 GB/s. That is 130.7 ms for 18 visits and 261.3 ms for 36. Applying the supplied 134 ms aggregate floor across the whole MoE stage would require the actual active-expert counts, visits and widths. The estimate above uses the instruction counts independently of that floor.

## Local verification

RTX 2070 SUPER, 2,048 tokens, 384 logical experts, 96 physical weight banks, default ordered FP32 combine, 4-bit shared expert on a separate stream. Each time is a complete-layer CUDA-event median over 21 alternating pairs. Each comparison also passed a bytewise check over 384,827,392 bytes. Both reuse switches were enabled in the baseline. Its 4/5-bit case used the existing generic grouped kernels.

| Routed GU/down bits | Baseline ms | Candidate ms | Change |
|---|---:|---:|---:|
| 2/3 | 29.809 | 25.669 | −13.9% |
| 3/3 | 30.092 | 25.901 | −13.9% |
| 4/5 | 39.672 | 29.100 | −26.6% |

Two further full chunks with 384 distinct mapped weight sets matched all 342,884,352 bytes each. Direct tests covered 1–65 rows, mixed 2–5-bit experts, an odd down-band count, and x1/x4 slot outputs. The production Zig prompt entry matched all 384,827,392 bytes for 2/3, 3/3 and 4/5 at 2,048 rows. Launch tracing confirmed both candidates at 256, neither at 255 or with the switch off, and only GU at D=4,992. The default and explicit-zero digests matched, and enabling the candidate changed the digest.

The full-shape kernel A/B memcheck reported zero errors. Tile-boundary and mixed-width memchecks reported zero errors and racecheck reported zero hazards. An additional memcheck around Zig module loading reports three CUDA API `NOT_FOUND` results for the existing optional atomic and BM48 probes on both baseline and candidate. Both invocations produced exact output. On the workstation architecture the candidate down export has a 16-byte stack frame and 12-byte spill stores/loads. On the shipping architecture all 48 exports have zero stack, spills, LOCAL, LDL, STL and FP64. The two images share 46 pre-existing exports with binary-identical SASS on each architecture. The AArch64 install/native build passed 59/59 steps. A clean host run including the arm-T comparator passed 669 tests with seven skipped and zero failures.

## Reproduction

Set `OUT` to a scratch directory, `BASE` to a clean checkout of `504059009`, `TABLES` to the 16 KiB PWV3 table containing all four widths, and `ZIG` to the project's Zig 0.17 executable. Run from the candidate checkout.

```bash
export NVCC=/opt/cuda/bin/nvcc
export TF_DS_TFQ3_V4_DW=1 TF_DS_TFQ3_V4_SLOT=1 TF_DS_TFQ3_V4_SHARED=1
export TF_DS_TFQ3_V4_GROUPED=0 TFQ3_PF_ATOMICS=0
src=zig/kernels/cuda/tfq3
for arch in 75 121; do
    TFQ3_ARCH=sm_$arch "$BASE/$src/build_fatbin.sh" "$OUT/base$arch.fatbin" 2>"$OUT/base$arch.ptxas"
    TFQ3_ARCH=sm_$arch "$src/build_fatbin.sh" "$OUT/final$arch.fatbin" 2>"$OUT/final$arch.ptxas"
done
for arm in base final; do
    /opt/cuda/bin/cuobjdump --dump-sass "$OUT/${arm}121.fatbin" >"$OUT/${arm}121.sass"
    /opt/cuda/bin/cuobjdump --dump-resource-usage "$OUT/${arm}121.fatbin" >"$OUT/${arm}121.resources"
    uv run --no-project -p 3.12 python "$src/audit_fatbin.py" "$OUT/${arm}121.ptxas" "$OUT/${arm}121.sass"
done
"$NVCC" -O3 -std=c++17 -arch=sm_75 "$src/bench_ab.cu" -lcuda -lcublas -o "$OUT/bench"
ab=("$OUT/bench" "$OUT/base75.fatbin" "$OUT/final75.fatbin" "$TABLES")
export TF_DS_TFQ3_PF_LANE_LUT=1 TF_DS_TFQ3_PF_GU_REUSE=1 TF_DS_TFQ3_PF_DOWN_REUSE=1
for gu in 2 3; do
    "${ab[@]}" 5120 1152 "$gu" 3 384 pf-ordered-banked 2048 21
    "${ab[@]}" 5120 1152 "$gu" 3 384 grouped-host 2048 0
done
"${ab[@]}" 5120 1152 4 5 384 pf-ordered-banked 2048 21
/opt/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode 91 "${ab[@]}" 5120 1152 2 3 384 pf-ordered-banked 2048 0
for tool in memcheck racecheck; do
    /opt/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 91 "${ab[@]}" 512 384 3 3 6 mixed 1,16,17,32,33,48,49,64,65 0
    /opt/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 91 "${ab[@]}" 512 384 5 5 16 mixed 33,127,256 0
done
unset TF_DS_TFQ3_PF_LANE_LUT TF_DS_TFQ3_PF_GU_REUSE TF_DS_TFQ3_PF_DOWN_REUSE
"$NVCC" -O3 --use_fast_math -std=c++17 -arch=sm_75 --fatbin zig/kernels/cuda/dsv41_ops.cu -o "$OUT/dsv41_ops_sm75.fatbin"
TF_DS_TEST_OPS_FATBIN="$OUT/dsv41_ops_sm75.fatbin" "$ZIG" build test test-tfq3-check -j8 --cache-dir "$OUT/test-cache" --summary all
"$ZIG" build -Dtarget=aarch64-linux-gnu.2.39 -Dcpu=cortex_a725 -Dnvcc=/opt/cuda/bin/nvcc -Dsm=121 -Doptimize=fast -j8 install native --summary all
```

For the target ablation, set `TF_DS_TFQ3_FATBIN` to the same candidate image on both ranks in both arms. Keep both reuse switches and PF_ACC at the production settings. Toggle only `TF_DS_TFQ3_PF_LANE_LUT` and compare routed stage time, total cold chunk time and token outputs.
