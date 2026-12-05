# Grouped TFQ3 prefill with packed-weight lookahead

`TF_DS_TFQ3_PF_R2=1` selects `tf_dsv41_tfq3_gp_gu_r2` and `tf_dsv41_tfq3_gp_down_r2` for eligible grouped prefill. The threshold is 256 prompt rows. Both accept mixed 2–5-bit experts and the existing BM48/BM64 tile descriptors. Down requires ordered output and an even number of 128-column bands. Both symbols must resolve at load. The default is off. Only an enabled R2 switch contributes its name to the rank agreement digest.

The r30-8 path hints the next weights into L2 and later issues demand loads. R2 loads each warp's next K128 of packed weights into registers while decoding and multiplying the current K128. Four to ten 32-bit words per lane cross the loop backedge. The last iteration suppresses the lookahead. Both versions use the same lane-replicated PWV3 codebook, activation ring, K accumulation order, gate/up fusion and output grid.

## Target code and headroom

Both R2 kernels use 128 registers/thread, 512 threads/CTA, 57,344 dynamic shared bytes and zero ptxas static shared bytes. The sm_121 resource dump also lists 1,024 reserved shared bytes. The register file admits one CTA per SM, with 16 of 48 resident warps. At 256 threads and 96–128 registers, reducing shared usage enough to fit two CTAs would still supply only 16 warps. Three 256-thread CTAs would need at most 85 registers/thread before allocation rounding and about 33 KiB total shared per CTA. The current tables alone occupy 40 KiB. Splitting the gate and up streams or the paired down bands also puts the shared activation tile in multiple CTAs.

The table counts static instruction slots between the backward branch and its target, inclusive, for 32 expert rows. Each loop has 32 HMMAs. PCs are hexadecimal offsets within the named export.

| Projection | Lane LUT span | R2 span | Lane LUT slots | R2 slots | R2 slots/HMMA |
|---|---|---|---:|---:|---:|
| 2-bit GU | 15560–16f50 | 152c0–16c70 | 416 | 412 | 12.88 |
| 3-bit GU | 4ad0–6600 | 4b20–6560 | 436 | 421 | 13.16 |
| 4-bit GU | 367e0–38250 | 364b0–37e70 | 424 | 413 | 12.91 |
| 3-bit down | 35a0–5080 | 36d0–50f0 | 431 | 419 | 13.09 |
| 5-bit down | 1b0d0–1cbc0 | 1af20–1c920 | 432 | 417 | 13.03 |

In 3-bit down, IMAD falls from 80 to 72, LEA from two to zero, and MOV rises from two to four. Both loops have 100 SHF, 52 LOP3, 67 LDS, seven LDG and 32 HFMA2. Six of the R2 LDGs fetch the next block's weights. Three issue at 37c0–3820 before the first current-block HMMA at 3d80, and the remaining three issue among the current HMMAs. The seventh LDG fetches the scale. The centroid hash and dependent shared lookup still execute for each symbol. Across all widths and heights, GU has 26,096 static slots versus 26,176 and down has 14,328 versus 14,432. Whole-export counts include the new load prologues and mutually exclusive branches.

At 48 expert rows the 2-bit GU loop is 452 slots in both arms, and 3-bit down changes from 470 to 466. At 64 rows they change from 489 to 485 and from 515 to 500. The 32-row case below isolates one tile height. Live routing uses a mixture.

**GB10 roofline.** At M=2,048, six routes per token and exactly 32 rows per expert, the cold packed weights for 384 active experts total 1,981,808,640 bytes per rank per 2/3-bit visit. At 273 GB/s this takes at least 7.26 ms. The corresponding 3/3- and 4/5-bit floors are 9.33 and 13.48 ms. The 20 MiB rotated input competes for the 24 MiB L2. The 27 MiB down activation exceeds it. R2 issues the same activation copies, shares each copy between the same projections, and fetches each packed strip once per expert row tile. Multiple tiles for a hot expert reread its weights in both arms. R2 adds zero global scratch and assumes zero DRAM-byte savings.

For that same 32-row example a 2-bit GU CTA requests 320 KiB of weights and 320 KiB of activations across K. A 3-bit down CTA requests 108 KiB of weights and 72 KiB of activations. Across all output bands the requested activation payloads are 1,080 MiB for GU and 540 MiB for down in both arms. L1/L2 hits, repeated picks and scheduling determine how much reaches DRAM. No GB10 DRAM counters were collected locally.

At four issued warp instructions per SM per cycle, 48 SMs and 2.2 GHz, a 2/3-bit visit saves an estimated (4 × 384 × 9 × 16 × 40 + 12 × 384 × 20 × 16 × 9) / (48 × 2.2 million × 4) = **0.052 ms of issue time**. The first term counts GU, the second down. Uniform 3/3 and 4/5 produce 0.110 and 0.097 ms/visit. For 18 or 36 visits matching the 2/3-bit example, the forecast is **0.94 or 1.89 ms/chunk saved** if those issue cycles are exposed. Applying the high-width per-visit estimates requires the live mix of active experts and tile heights. Thirty-six fully active 4/5-bit visits alone would exceed the supplied aggregate MoE time at the DRAM floor. The prefetch may hide additional demand latency. DRAM overlap, route skew, the shared-stream tail and loss of the old two-block L2 hint can reduce the gain to zero or cause a regression. The 330.78 ms live MoE total alone does not determine the exposed portion.

## Workstation measurements

RTX 2070 SUPER, 5,120 × 1,152, M=2,048, 384 logical experts, 96 physical weight banks and a concurrent 4-bit shared expert. Each width used 21 alternating event-timed pairs. Both arms include the r30-8 lane LUT, both reuse switches and ordered accumulation. Each full comparison matched 384,827,392 bytes. R2 was quicker in 20 of the 21 pairs at each width.

| GU/down bits | Full lane LUT → R2, ms | Paired median delta, ms | GU lane LUT → R2, ms | Down lane LUT → R2, ms |
|---|---:|---:|---:|---:|
| 2/3 | 25.950 → 25.330 | −0.630 | 14.434 → 13.850 | 9.322 → 9.261 |
| 3/3 | 26.384 → 25.418 | −0.953 | 14.698 → 13.873 | 9.397 → 9.337 |
| 4/5 | 29.504 → 28.538 | −0.962 | 18.180 → 17.130 | 9.909 → 9.962 |

Grouping took 0.117–0.123 ms per visit and ordered combine took 0.876–0.878 ms. Combine reads 240 MiB of routed FP32 slots and 40 MiB of shared results, then writes 40 MiB of output. A separate six-slot float4 combine trial cut whole-export static slots from 352 to 128 and saved about 0.008 ms/visit, so the shipping ablation keeps the original combine. The shared stream, covering dequantization, two GEMMs and their epilogues, elapsed 24.3–28.5 ms concurrently. The main stream waited only 0.21–1.08 ms at the join. Summing the two streams would double-count overlapping work. Local 4/5-bit down increased by 0.052 ms while the full visit improved by 0.967 ms.

## Profiling on the target

Set `TF_DS_TFQ3_FATBIN` to the same R2 fatbin on both ranks and in both arms. Set `TF_DS_TFQ3_PF_LANE_LUT=1`, both reuse switches and `TF_DS_TFQ3_PF_ACC=1`. Toggle only `TF_DS_TFQ3_PF_R2` for the cold-chunk comparison. Use `TF_DS_TFQ3_PF_TIMING=1` in a separate diagnostic run in either arm. It reports eager fused-shared grouped prefill per layer and preserves the stream fork and join. It synchronizes the final timing event once per profiled visit. Graph capture skips these events.

| Field | GPU event interval |
|---|---|
| fwht | Input rotation |
| m_rt | TFQ3 expert bucketing and pair scatter, after the model has produced its top-k picks |
| m_gu | Routed gate/up, including SwiGLU and rotation |
| m_x | Routed down, including inverse rotation and slot writes |
| shared | Entire shared expert on its execution stream |
| join | Exposed wait for the shared expert |
| combine | Ordered combine, or add-shared when using an experimental atomic image |
| total | From before input rotation to the end of combine |

## Qualification

The shipping image is `build/r30-10-tfq3/dsv41_tfq3_r30_10_r2.fatbin`, SHA-256 `38803cd41da5190cbb56e8206d2858c2de8bf80db7e1148f9ed04f854d79f58e`. Building again from a clean Git archive of the implementation commit produced the same 5,531,840-byte fatbin. All 50 sm_121 exports passed the ptxas and cuobjdump checks with zero stack, spills, LOCAL, LDL, STL and FP64. Every instruction and scheduling-control word of all 48 prior exports matched on both architectures. On sm_75 only, R2 down uses an 8-byte stack frame with 8-byte spill stores and loads.

The three full chunks also matched 342,884,352 bytes each using 384 distinct host-mapped expert weight sets. Mixed-width tests covered tile boundaries up through 65 rows and odd down-band counts. Slot, decode and fused paths matched at 1, 2 and 4 rows at both the small fixture and full 5,120 × 1,152 dimensions. Five memchecks passed with zero errors, including the full banked chunk at each of the three bit pairs. Three racechecks covered the full 2/3-bit banked chunk, mixed widths and partial tiles with zero hazards, errors or warnings. The host build passed 670 tests with seven skips. The AArch64 install/native build passed all 59 steps.

A workstation probe called the production Zig prompt entry and compared rotated input, routed activations, slots, shared output and final output against the baseline. All 384,827,392 bytes matched at each production-sized bit pair. Launch interception counted one R2 GU and one down at 256 rows, neither at 255 rows or with R2 off, and only GU for D=4,992. Eager serial and side-stream timing runs and a graph capture/replay with timing requested each matched 5,636,096 bytes. Both eager runs logged the component times. The capture skipped the timing log. With lane LUT enabled, independent loads produced the same enabled digest `2850bfe8c755d458`. Default and explicit zero produced `737d424c6b878925`. The rank-tagged header test also produced matching rank-0 and rank-1 digests with R2 enabled. The loader rejected the old image at the missing GU symbol. A driver probe that hid only the R2 down symbol also failed at load.

The implementation is in commit `743ffde50`. Commit `a18e1c399` adds R2 stage measurements in `bench_ab.cu` lines 79–100, 226–229, 279–285, 326–391 and 492–550, plus machine-code and resource comparison in `audit_fatbin.py` lines 11–33 and 64–80. The weight pipeline is in `tfq3_grouped_v2.cuh` lines 169–267, its row and width dispatch and two exports in `tfq3_input_reuse.cuh` lines 33–192, and the agreement, dispatch and timing in `zig/src/families/dsv41/tfq3.zig` lines 45–49, 263–277, 359–365, 404–447, 978–1049 and 1217–1310.

## Reproduce

Run from the candidate worktree. The base export sources can be extracted from the base commit into the ignored build directory. The r30-8 archived sm_121 fatbin and the locally rebuilt base both have SHA-256 `5882068aef09ae7bbdfb7a89b59605d513656952cd224170ec1838d94bc35adf`.

```bash
set -euo pipefail
out="$PWD/build/r30-10-tfq3"
src=zig/kernels/cuda/tfq3
tables=/home/giorgio/work/r25-wt/track-d-imatrix-per-expert/r23/pw_v3_tables_r23.bin
zig=/home/giorgio/work/spark-tfq3-20261125/ext/zig-x86_64-linux-0.17.0.unpack/zig-x86_64-linux-0.17.0/zig
mkdir -p "$out/base"
git archive ffe11e04b zig/kernels/cuda | tar -x -C "$out/base"
export NVCC=/opt/cuda/bin/nvcc TFQ3_PF_ATOMICS=0
export TF_DS_TFQ3_V4_DW=1 TF_DS_TFQ3_V4_SLOT=1 TF_DS_TFQ3_V4_SHARED=1 TF_DS_TFQ3_V4_GROUPED=0
for arch in 75 121; do
    tag=r2$arch
    image="$out/$tag.fatbin"
    if [[ $arch == 121 ]]; then image="$out/dsv41_tfq3_r30_10_r2.fatbin"; fi
    TFQ3_ARCH=sm_$arch "$out/base/$src/build_fatbin.sh" "$out/base$arch.fatbin" 2>"$out/base$arch.ptxas"
    TFQ3_ARCH=sm_$arch "$src/build_fatbin.sh" "$image" 2>"$out/$tag.ptxas"
    /opt/cuda/bin/cuobjdump --dump-sass "$out/base$arch.fatbin" >"$out/base$arch.sass"
    /opt/cuda/bin/cuobjdump --dump-sass "$image" >"$out/$tag.sass"
    /opt/cuda/bin/cuobjdump --dump-resource-usage "$image" >"$out/$tag.resources"
done
uv run --no-project -p 3.12 python "$src/audit_fatbin.py" "$out/r2121.ptxas" \
    "$out/r2121.sass" --resources "$out/r2121.resources" --baseline-sass "$out/base121.sass"
sha256sum "$out/dsv41_tfq3_r30_10_r2.fatbin"

"$NVCC" -O3 -std=c++17 -arch=sm_75 "$src/bench_ab.cu" -lcuda -lcublas -o "$out/bench"
ab=("$out/bench" "$out/base75.fatbin" "$out/r275.fatbin" "$tables")
export TF_DS_TFQ3_PF_LANE_LUT=1 TF_DS_TFQ3_PF_GU_REUSE=1 TF_DS_TFQ3_PF_DOWN_REUSE=1
export TF_DS_TFQ3_PF_ACC=1 TF_DS_TFQ3_PF_R2=1
for bits in '2 3' '3 3' '4 5'; do
    read -r gu dn <<<"$bits"
    "${ab[@]}" 5120 1152 "$gu" "$dn" 384 pf-ordered-banked 2048 21
    "${ab[@]}" 5120 1152 "$gu" "$dn" 384 grouped-host 2048 0
    /opt/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode 91 \
        "${ab[@]}" 5120 1152 "$gu" "$dn" 384 pf-ordered-banked 2048 0
done
"${ab[@]}" 512 384 5 5 16 mixed 1,16,17,32,33,48,49,64,65,127,256 0
"${ab[@]}" 384 256 5 5 32 mixed 255,256,513 0
"${ab[@]}" 4992 1152 2 3 48 pf-ordered-banked 256 0
for path in slot decode fused; do
    "${ab[@]}" 512 384 3 3 16 "$path" 1,2,4 0
    "${ab[@]}" 5120 1152 2 3 384 "$path" 1,2,4 0
done
for tool in memcheck racecheck; do
    /opt/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 91 \
        "${ab[@]}" 512 384 3 3 6 mixed 1,16,17,32,33,48,49,64,65 0
    /opt/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 91 \
        "${ab[@]}" 512 384 5 5 16 mixed 33,127,256 0
done
/opt/cuda/bin/compute-sanitizer --tool racecheck --error-exitcode 91 \
    "${ab[@]}" 5120 1152 2 3 384 pf-ordered-banked 2048 0
"$zig" test --test-filter 'TFPW header checks' -lc --dep cuda --dep core \
    -Mroot=zig/src/families/dsv41/tfq3.zig -Mcuda=zig/src/cuda/root.zig -Mcore=zig/src/core/root.zig
unset TF_DS_TFQ3_PF_R2 TF_DS_TFQ3_PF_LANE_LUT TF_DS_TFQ3_PF_GU_REUSE TF_DS_TFQ3_PF_DOWN_REUSE TF_DS_TFQ3_PF_ACC
"$NVCC" -O3 --use_fast_math -std=c++17 -arch=sm_75 --fatbin zig/kernels/cuda/dsv41_ops.cu -o "$out/ops75.fatbin"
TF_DS_TEST_OPS_FATBIN="$out/ops75.fatbin" "$zig" build test test-tfq3-check -j8 --cache-dir "$out/test-cache" --summary all
"$zig" build -Dtarget=aarch64-linux-gnu.2.39 -Dcpu=cortex_a725 -Dnvcc=/opt/cuda/bin/nvcc -Dsm=121 -Doptimize=fast -j8 install native --summary all
```
