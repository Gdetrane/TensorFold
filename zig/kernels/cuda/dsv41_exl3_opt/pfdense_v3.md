# Five-bit lanes prefill on GB10

Implementation `5c63b1846` builds on `95b4ce7d1`. With the existing TP2 fused and lane-packed paths enabled, `TF_DS_PFDENSE_V3=1` selects V3 for the five attention projection shapes at M ≥ 256. Set `TF_DS_PFDENSE_FATBIN` to the combined `dsv41_pfdense_v3.fatbin`. The loader also accepts this image with V3 off and with either setting of `TF_DS_PREFILL_TOPK`. An explicit V3 request on the lanes path requires both V3 exports. Smaller chunks and other widths use the original projections. The grouped decode entry points are outside this dispatch.

The TP2 startup agreement in `model.zig` does not currently exchange this flag. The Track A allowlist excludes that file. Rank mismatch detection remains an integration gate. The current model loader uses the explicit fatbin override or the kit filename `dsv41_pfdense.fatbin`.

## Changed sections

Paths in the table are relative to `zig/kernels/cuda/dsv41_exl3_opt/` except for the Zig dispatch module.

| File | Lines | Purpose |
|---|---|---|
| `pfdense_v3.cu` | 1–116 | Two-stage K32 pipeline, five-bit extraction, warp-owned fragments and both exports |
| `pfdense.cuh`, `pfdense_epilogue.cuh` | 276–277, 1–55 | Share the exact r24 epilogue in its original compilation context |
| `build.sh` | 16 | Combined V3 image target |
| `zig/src/families/dsv41/exl3_prefill.zig` | 16–56, 91, 126–157, 241–257, 317–334 | Shape selection, independent flag loading, launch configuration and host regression test |
| `check_pfdense_common.cuh`, `check_pfdense_v2.cu` | 1–41, 3–5 | Share input generation and allocation in the local test executables |
| `check_pfdense_v3.cu`, `check_pfdense_v3_oracle.cu` | 1–124, 1–65 | Timed r24 comparisons, sanitizer fixtures and independent materialized-weight goldens |
| `check_pfdense_v3_sass.py`, `check_pfdense_v3_load.zig` | 1–55, 1–28 | Encoded-SASS comparison, K-loop counts and real GPU module loading |

## Shipping image and dispatch

NVIDIA CUDA 13.5.37 produced `build/r30-9-pfdense/dsv41_pfdense_v3.fatbin` for `sm_121`, SHA-256 `760906d30d7eb591b4a9b14dde5611d4338eb8bb064ec0acecce41d4a8236c40`. All 13 exports have zero stack, spills, LOCAL, LDL, STL and FP64. The 11 original text sections and their 11 constant sections matched the baseline byte-for-byte. Rebuilding the standalone TopK target also reproduced the original entire fatbin, SHA-256 `3f80c4d22511212d5db3f4f0742ef9ba3624479bd96e95fc5cad474a457cf3c5`.

| Path at M=2048 | K × N | r24 → V3 CTAs per launch | Rotated X / packed W / output (MiB) | Total (MiB) |
|---|---|---:|---|---:|
| Q_A, BF16 | 5120 × 1280 | 160 → 160 | 20 / 3.91 / 5 | 28.91 |
| KV, BF16 | 5120 × 512 | 64 → 128 | 20 / 1.56 / 2 | 23.56 |
| Q_B, BF16 | 1280 × 16384 | 2048 → 2048 | 5 / 12.5 / 64 | 81.5 |
| WO_A, BF16, four launches | 4096 × 1024 | 128 → 128 each | 16 / 2.5 / 4 per view | 22.5 per view |
| WO_B, FP32 | 4096 × 5120 | 640 → 640 | 16 / 12.5 / 40 | 68.5 |

The footprint counts distinct payload bytes and excludes the small scale vector, repeated tile reads and upstream rotation. Q_B's output alone exceeds 24 MiB. WO_A reads a view of the 64 MiB attention result at row stride 16384 through the existing rotation kernel. Its dense kernel consumes contiguous rotated rows and writes 1024-column views at stride 4096. The four outputs occupy 16 MiB together. The V3 kernels retain the existing output layout and use zero additional global workspace. These sizes establish capacity pressure. Actual DRAM transfers and L2 hit rates require GB10 counters.

## GB10 inner loop

Static instruction slots include predicates and control flow, from the destination of the K-loop back edge through its branch. The r24 loop advances K32. V3 unrolls two K32 stages per back edge. All launches use 256 threads. Shared memory below includes the 1024 bytes per CTA reported by cuobjdump in addition to the launch's dynamic reservation.

| Export suffix | Registers/thread | Dynamic + reserved shared KiB | Max CTAs/SM | Back edge span, hex | Slots / HMMA | Slots/HMMA |
|---|---:|---:|---:|---|---:|---:|
| r24 lanes k6 (3-bit) | 124 | 44.5 + 1 | 2 | 1b30–2a70 | 245 / 32 | 7.656 |
| r24 lanes k8 (4-bit) | 128 | 46 + 1 | 2 | 17d0–25f0 | 227 / 32 | 7.094 |
| r24 lanes k10 (5-bit) | 124 | 47.5 + 1 | 2 | 1b20–2a40 | 243 / 32 | 7.594 |
| r24 lanes k12 (6-bit) | 128 | 49 + 1 | 2 | 1a90–2950 | 237 / 32 | 7.406 |
| r24 lanes k16 (8-bit) | 132 | 52 + 1 | 1 | 1770–2550 | 223 / 32 | 6.969 |
| V3 m128 k10 | 127 | 32 + 1 | 2 | b80–2120 | 347 / 64 | 5.422 |
| V3 m64 k10, KV | 80 | 16 + 1 | 3 | a20–1cd0 | 300 / 32 | 9.375 |

The r24 5-bit loop executes a static 16 IDP.4A, 8 HFMA2, 33 SHF and 29 LOP3 per K32. It hands decoded weights between warps through two STS.128 and four LDS.128 instructions. Its scalar packed-word address has a four-word lane stride, so 32 lanes reach eight banks. V3 fetches a contiguous 16-byte vector per producer, holds the next group in registers during the current MMA chain, and writes four 32-bank planes. A warp decodes its own n16 in registers and reuses it across the block's M dimension. The activation tile already has an eight-bank-group swizzle. The steady-state barrier cadence remains one per K32. Both kernels preserve the 5-bit codebook arithmetic, ascending MMA chain and ordered two-plane Hadamard.

The 128-row tile cuts static slots per HMMA by 28.6%. The 64-row KV tile adds 23.5% per HMMA, but supplies 128 CTAs on 48 SMs and admits three per SM. Its 80 registers consume 20,480 registers/CTA. For the 128-row tile, register allocation rounds 127 to 128, consuming 32,768 registers/CTA. These are resource-limited residency maxima. The small KV grid averages 2.67 CTAs/SM over the launch if all blocks are resident.

The Hadamard consumes 256 scalar K terms per output, 128 for the top plane and 128 for the residual. Its tensor-core work adds 20% of the core GEMM on Q_B, 5% on Q_A/KV and 6.25% on WO_A/WO_B. Across 20 layers the core and both Hadamard planes account for approximately 6.14 TFLOP per chunk. V3 addresses the core decode and operand delivery. It retains this epilogue cost.

The coordinator's stage times include `rot_in` and the Q_B RoPE work. The ~85 ms floor is an input to the forecast. Against 110.69 ms observed it leaves 25.69 ms of headroom. Weighting by core GEMM FLOPs and the 19/20 five-bit Q_A and KV layers assigns 95.66% to m128 and 3.67% to m64. Applying the static per-HMMA changes to half through all of that headroom gives **3.4–6.8 ms saved per chunk**, with a midpoint of 5.1 ms. The estimate assumes comparable memory behavior and gives no credit for KV's extra occupancy. A live ablation is needed to measure issue stalls, cache behavior and elapsed time.

## RTX 2070 SUPER measurements

CUDA events at M=2048 measure the dense kernel alone. Each run warms both kernels for at least 350 ms, alternates launch order and takes 15 paired samples per shape. The first qualification run and three subsequent runs used the same shipping kernel source. The three-run columns are medians of the run medians, with change computed from paired samples. WO_A is one of four launches. This workstation also ran the other tracks’ GPU checks. Q_B and WO_B had substantial timing variation across runs.

| Projection | First run r24 / V3 (ms) | Three-run r24 / V3 (ms) | Three-run paired change |
|---|---:|---:|---:|
| Q_A | 1.7589 / 0.9684 | 1.7674 / 0.9728 | -45.0% |
| KV | 0.8804 / 0.5140 | 0.8807 / 0.5142 | -41.7% |
| Q_B | 7.4203 / 3.6600 | 15.1283 / 6.3307 | -58.4% |
| WO_A | 1.3903 / 0.7680 | 1.4111 / 0.7758 | -45.0% |
| WO_B | 5.5441 / 2.9581 | 12.1344 / 5.6203 | -48.3% |

The workstation compiles the BF16 epilogue through the existing FP16 emulation. The V3 m128 and m64 workstation exports have 32- and 48-byte stack frames respectively. The shipping gates above use the GB10 machine code.

## Qualification

The materialized-weight oracle passed 60 cases over all five shapes, six M values (1, 17, 128, 129, 256, 2048) and BF16/FP32. The r24 comparison passed 96 cases with raw output and guard checks, including all four WO_A column offsets. Full-suite memcheck reported zero errors. Unfiltered racecheck covered both tile sizes and partial final CTAs across six K32 pairs, with zero hazards. Additional racecheck instrumented block 0 of each V3 launch across the full 96-case workload, also with zero hazards. The original parity executable reported zero bit mismatches for all four metrics. TopK passed its 32 cases, and the production Zig loader resolved all four V3/TopK combinations. The host suite passed 662 tests with eight skipped. The AArch64 install/native build passed 59/59 steps.

From the worktree root on the workstation, with the original TopK baseline built before editing the kernels:

```bash
export PATH=/opt/cuda/bin:$PATH
ZIG=/home/giorgio/work/spark-tfq3-20261125/ext/zig-x86_64-linux-0.17.0.unpack/zig-x86_64-linux-0.17.0/zig
k=zig/kernels/cuda/dsv41_exl3_opt
d=build/r30-9-pfdense
ARCH=sm_121 bash "$k/build.sh" "$d" pfdense_topk
ARCH=sm_121 bash "$k/build.sh" "$d" pfdense_v3
uv run --no-project --python 3.12 "$k/check_pfdense_v3_sass.py" "$d/pfdense_topk.sass" "$d/pfdense_v3.sass"
ARCH=sm_75 bash "$k/build.sh" "$d/sm75" pfdense_topk pfdense_v3
a="$d/sm75/dsv41_pfdense_topk.fatbin"
b="$d/sm75/dsv41_pfdense_v3.fatbin"
cc=(/opt/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_75)
"${cc[@]}" --fatbin zig/kernels/cuda/dsv41_dense3/dense3.cu -o "$d/dense375.fatbin"
"${cc[@]}" --fatbin zig/kernels/cuda/dsv41_ops.cu -o "$d/ops75.fatbin"
"${cc[@]}" "$k/parity.cu" -o "$d/parity"
"$d/parity"
"${cc[@]}" -Dmain=pfdense_parity_main -c "$k/parity.cu" -o "$d/parity_oracle.o"
"${cc[@]}" "$k/check_pfdense_v3_oracle.cu" "$d/parity_oracle.o" -o "$d/check_oracle"
"$d/check_oracle" "$d/dense375.fatbin" "$b"
"${cc[@]}" "$k/pfdense_check_topk.cu" -o "$d/check_topk"
"$d/check_topk" "$d/ops75.fatbin" "$b"
"${cc[@]}" "$k/check_pfdense_v3.cu" -o "$d/check_v3"
for i in 1 2 3; do "$d/check_v3" "$a" "$b" > "$d/paired_$i.log"; done
compute-sanitizer --tool memcheck --error-exitcode 91 "$d/check_v3" "$a" "$b" memcheck
compute-sanitizer --tool racecheck --error-exitcode 91 "$d/check_v3" "$a" "$b" sanitize
compute-sanitizer --tool racecheck --racecheck-filter-cluster-id 0 --kernel-name kns=dsv41_pfdense_v3 --error-exitcode 91 "$d/check_v3" "$a" "$b" memcheck
"$ZIG" build-exe -lc --dep cuda --dep prefill -Mroot="$k/check_pfdense_v3_load.zig" -Mcuda=zig/src/cuda/root.zig --dep cuda -Mprefill=zig/src/families/dsv41/exl3_prefill.zig -femit-bin="$d/load"
for v in 0 1; do for t in 0 1; do TF_DS_PFDENSE_V3=$v TF_DS_PREFILL_TOPK=$t "$d/load" "$b"; done; done
"$ZIG" build -Dtarget=aarch64-linux-gnu.2.39 -Dcpu=cortex_a725 -Dnvcc=/opt/cuda/bin/nvcc -Dsm=121 -Doptimize=fast -j8 install native --summary all
"$ZIG" build test -j8 --summary all
```
