# TFQ3 ordered prefill on the 18 encoder layers

For one TP2 rank, a full 2,048-token chunk has model width 5,120, expert width 1,152, 12,288 routed rows across 384 experts, and 2,048 shared rows. The 35-layer asymmetric allocation has 2-bit gate/up and 3-bit down for every routed expert in L0–17. The engine checks the loaded layer's actual histograms independently for each projection.

## Dispatch and intermediate buffers

With a fused shared expert, the normal side workspace and an ordered release image, `TF_DS_TFQ3_PF_ACC=1` runs the following for each encoder layer.

| Operation | Device work | Materialized output per rank at M=2,048 |
|---|---|---:|
| Rotate input | 1 kernel, one rotation per token for all seven experts | 20,971,520 B FP16 |
| Group six routed picks | 1 CTA in 1 kernel counts, scans and places valid pairs | 49,152 B pair map, 1,540 B offsets, 4 B tile count and 16 B per active tile |
| Routed gate/up | 1 grouped kernel, including inverse rotations, BF16 rounding, SwiGLU and forward rotation | 28,311,552 B FP16 activation. Gate/up remain in CTA shared memory |
| Routed down | 1 grouped kernel, including the inverse rotation | 251,658,240 B FP32 in original token/slot order |
| Shared gate/up | 1 dequant kernel, 1 cuBLAS GEMM call, 1 activation/rotation kernel | 23,592,960 B FP16 weights, 18,874,368 B FP32 GEMM result, 4,718,592 B FP16 activation |
| Shared down | 1 dequant kernel, 1 cuBLAS GEMM call, 1 inverse-rotation kernel | 11,796,480 B FP16 weights, 41,943,040 B FP32 GEMM result, 41,943,040 B FP32 shared output |
| Ordered combine | 1 kernel, six routed FMAs followed by the shared FMA | 41,943,040 B FP32 partial |

That is nine explicit kernels and two cuBLAS calls, with one stream fork and join. cuBLAS determines its internal launch count. The two shared GEMMs reuse the same weight and result workspaces. The routed projections perform 434,865,438,720 useful FLOPs, the shared projections 72,477,573,120, counting one multiply-add as two. Both candidates preserve this arithmetic.

## Where the input reads go

There are nine gate/up output bands of 128 and forty down bands of 128. For six valid picks per token, each old gate/up band stages the full 5,120-wide FP16 input twice per routed row. Each old down band stages the 1,152-wide FP16 activation once per routed row. The amounts below count the valid 16-byte source payload issued by these input copies, excluding padding, weights, tables and route metadata.

| Input | Original bytes/visit | Both flags enabled | Bytes saved over 576 visits |
|---|---:|---:|---:|
| Rotated tokens, gate/up | 2,264,924,160 | 1,132,462,080 | 652,298,158,080 |
| Activations, down | 1,132,462,080 | 566,231,040 | 326,149,079,040 |
| **Total** | **3,397,386,240** | **1,698,693,120** | **978,447,237,120** |

Eight warps compute each projection in a 512-thread block. Gate and up share each input stage. Down pairs two adjacent output bands using the same stage. Both reuse the existing packed-weight decoder, FP32 accumulation order, transforms and rounding. Each launch reserves 17,920 B of dynamic shared memory and uses the existing device buffers. The group and combine launches are identical. The number of down CTAs halves, including CTAs skipped past the device's active tile count.

32 full chunks × 18 layers gives 576 visits at 65,536 tokens. At 79,542 tokens, 38 full chunks plus a 1,718-token tail across 18 layers save 1,187,555,696,640 issued bytes per rank. At the stated GB10 bandwidth of 273 GB/s these represent 3.584 s and 4.350 s respectively **if each removed byte would reach LPDDR on the critical path**. The GB10 copy instruction uses L2. Cache hits, memory transaction granularity, latency overlap and the 512-thread schedule determine physical DRAM traffic and wall time. Both ranks run concurrently.

## Ablation and verification

The runtime switches `TF_DS_TFQ3_PF_GU_REUSE` and `TF_DS_TFQ3_PF_DOWN_REUSE` each default to zero. Enable independently on a grouped prompt with at least 256 rows. For each enabled projection, all routed experts must have width 2 or 3 for that projection. The paired down path also requires ordered output and an even number of 128-column down bands. Smaller chunks and other widths retain their existing dispatch.

Use the same rebuilt TFQ3 image for arms 00, 10, 01 and 11. Preserve the existing image's V4 family settings, `TFQ3_PF_ATOMICS=0`, `TF_DS_TFQ3_PF_ACC=1`, model, prompt and chunk size. An older image works with defaults. Explicitly enabling a missing export reports an error at TFQ3 load.

From the repo root, these commands build and check the BM64 image with the V4 decode-window, slot and shared families. Set `TF_DS_TFQ3_V4_GROUPED=1` as well for a BM48 image. Build the baseline at `79418a120` with the same options. `OUT` is a local scratch directory and `TABLES` is a PWV3 table containing the two-bit codebook.

```bash
export NVCC=/opt/cuda/bin/nvcc
export TF_DS_TFQ3_V4_DW=1 TF_DS_TFQ3_V4_SLOT=1 TF_DS_TFQ3_V4_SHARED=1
src=zig/kernels/cuda/tfq3
TFQ3_ARCH=sm_121 bash "$src/build_fatbin.sh" "$OUT/tfq3-sm121.fatbin" 2>"$OUT/ptxas.log"
/opt/cuda/bin/cuobjdump --dump-sass "$OUT/tfq3-sm121.fatbin" >"$OUT/sass"
/opt/cuda/bin/cuobjdump --dump-resource-usage "$OUT/tfq3-sm121.fatbin"
uv run --no-project -p 3.12 python "$src/audit_fatbin.py" "$OUT/ptxas.log" "$OUT/sass"
TFQ3_ARCH=sm_75 bash "$src/build_fatbin.sh" "$OUT/tfq3-sm75.fatbin"
"$NVCC" -O3 -std=c++17 -arch=sm_75 "$src/bench_ab.cu" -lcuda -lcublas -o "$OUT/bench"
TF_DS_TFQ3_PF_GU_REUSE=1 TF_DS_TFQ3_PF_DOWN_REUSE=1 "$OUT/bench" \
  "$OUT/baseline-sm75.fatbin" "$OUT/tfq3-sm75.fatbin" "$TABLES" 5120 1152 2 3 384 pf-ordered-banked 2048 21
TF_DS_TFQ3_PF_GU_REUSE=1 TF_DS_TFQ3_PF_DOWN_REUSE=1 "$OUT/bench" \
  "$OUT/baseline-sm75.fatbin" "$OUT/tfq3-sm75.fatbin" "$TABLES" 5120 1152 2 3 384 grouped-host 2048 0
"$ZIG" build test
"$ZIG" build -Dtarget=aarch64-linux-gnu.2.39 -Dcpu=cortex_a725 -Dnvcc=/opt/cuda/bin/nvcc -Dsm=121 -Doptimize=fast -j8 install native
```

Select the target image with `TF_DS_TFQ3_FATBIN`. The timing fixture uses all 384 logical experts, 96 physical device-resident weight banks, six distinct picks per token and a 4-bit shared expert on a separate stream. Both arms share the same inputs and stream dependencies. The correctness-only `grouped-host` fixture uses 384 physically distinct mapped weight sets. It compares 342,884,352 bytes per full-shape case. The ordered shared fixture compares 384,827,392 bytes per case, including rotated input, canonicalized activation, routed down, shared output and final partial.

## Local results

RTX 2070 SUPER median milliseconds per complete MoE layer at M=2,048, 21 alternating event pairs per cell, cold L2 before each arm. Each cell gives baseline → candidate. The original BM64 and BM48 images come from `79418a120`, each with the same build switches as its candidate. The BM64 baseline executes up to four 16-row subtiles with runtime predicates. The paired kernels specialize the subtile count to the live tile. The BM48 baseline already specializes that count.

| Original tile | Routed bits (gate/up/down) | Gate/up only | Down only | Both |
|---|---|---:|---:|---:|
| BM64 | 2/2/3 | 36.611 → 30.693 | 36.602 → 35.604 | 36.649 → 29.776 |
| BM64 | 3/3/3 | 36.899 → 30.787 | 36.687 → 35.680 | 37.014 → 29.854 |
| BM48 | 2/2/3 | 30.061 → 29.991 | 30.101 → 30.007 | 30.117 → 30.009 |
| BM48 | 3/3/3 | 30.292 → 30.271 | 30.263 → 30.278 | 30.183 → 30.233 |

The two full-shape distinct-weight cases matched bit for bit. An independent call through the production Zig `tfq3.moe(.prompt)` entry point also matched the original CUDA reference in all 16 cases (two tile sizes × two routed widths × four flag combinations, 384,827,392 bytes each, max absolute error zero). Direct kernel tests covered tile boundaries from 1 to 65 and mixed 2/3-bit experts. Launch tracing confirmed both switches at 255, 256 and 2,048 rows, independent higher-width fallbacks and the down fallback at D=4,992. Compute Sanitizer memcheck reported zero errors and racecheck zero hazards on 17-, 33-, 49- and 65-row grouped cases.

On `sm_121`, gate/up uses 128 registers/thread and down uses 126. Each has 0 B stack, zero spill loads/stores and zero SASS LDL/STL. All pre-existing kernel instructions match the baseline in both the 44-export BM64 and 46-export BM48 images. The host suite passed 653 of 658 tests with five skipped and zero failures. The AArch64 `sm_121` fast cross-build passed all 59 steps. Target end-to-end timing, counter measurements, token parity, cache/spill invariance and available UMA require the coordinator's GB10 run.

Two ordinary host-suite retries hit random loopback bind failures. A root-mapped test namespace also triggered the spill permission test's UID-0 exception. The final clean-cache run used a private loopback interface and the ordinary UID with capabilities dropped for the test process. Only this disposable namespace's ephemeral ports were changed.

```bash
export TF_DS_TEST_OPS_FATBIN="$OUT/dsv41_ops_sm75.fatbin"
"$NVCC" -O3 --use_fast_math -std=c++17 -arch=sm_75 --fatbin zig/kernels/cuda/dsv41_ops.cu -o "$TF_DS_TEST_OPS_FATBIN"
export R3_ZIG="$ZIG"
unshare --user --map-current-user --keep-caps --net bash -ec 'ip link set lo up
sysctl -qw "net.ipv4.ip_local_port_range=55000 63000"
exec setpriv --inh-caps=-all --ambient-caps=-all --bounding-set=-all "$R3_ZIG" build test --cache-dir .zig-cache/r3-tfq3-user --summary all'
```
