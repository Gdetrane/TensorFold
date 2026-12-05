# TP2 prefill Engram

`TF_DS_ENGRAM_LOCAL_OPT=1` fuses the ordered FP32 projection sum with the gate after the existing TP2 all-gather. Set `TF_DS_ENGRAM_FATBIN` to the built image or place it at `cubins/dsv41_engram_pf.fatbin` in the kit. The default is off. Startup checks the image digest, prompt window and half-row setting in the existing agreement word, including propagation of a one-rank image load failure.

The dispatch takes aligned 128–2,048-row prompt chunks with four streams of width 5,120. Smaller prompts, decode, 2D and the existing half-row experiment use their original paths. An eligible visit runs one CTA per row. Each of four 128-thread groups owns one stream and retains the served gate's local accumulation and butterfly order. Every FP32 pair is added in rank order and rounded once to BF16. The four groups share one value row. The original prompt code restores image spans after the stream swap.

## Table, host and storage bytes

The headers of the released safetensors give the following sizes. Each head row has 256 E4M3FN bytes and eight E8M0 scale bytes, one power-of-two scale per 32 values. These are already MXFP8 tables. Host decode expands one row to 512 BF16 bytes. The two tables occupy 202,758,032,400 payload bytes together.

| Layer | Weight dtype and shape | Scale dtype and shape | Table payload |
|---|---|---|---:|
| 1 | F8_E4M3 [384006168, 256] | F8_E8M0 [384006168, 8] | 101,377,628,352 B |
| 14 | F8_E4M3 [384016682, 256] | F8_E8M0 [384016682, 8] | 101,380,404,048 B |

For a 2,048-token visit each rank owns 12 of the 24 hash columns, giving 24,576 requested head rows. Let U be the number actually read after optional first-occurrence deduplication and X the number of destinations copied during expansion. The byte counts below describe application buffers and submitted reads. Device DRAM transactions, CPU cache misses and physical NVMe transfers depend on the input and cache state.

| Stage | Bytes per rank |
|---|---|
| Host hash | Each call writes 98,304 i64 IDs, or 786,432 B, for both layers. The ordinary ahead reader can use one hash call for both visits. The two lead readers each compute their own. The four token positions use up to 32,768 B of i32 ID loads and 32,768 B of compressed-ID map loads per call. |
| Flatten and dedup | Per visit the rank reads and writes 196,608 B of i64 IDs during flattening. The unique planner scans the 196,608 B list, writes 98,304 B of source indices and 8U bytes of compact IDs when used. Hash-map probes are data-dependent. The planner borrows the BF16 output storage. |
| Table gather | U weight reads of 256 B and U scale reads of 8 B give 264U B of useful data. AIO issues 2U aligned reads. For these headers the submitted count is exactly 8,192U + 4,096C B, where C counts weight rows crossing a 4 KiB boundary. Each scale row fits one page. The AIO completion handler copies 264U B from the bounce ring into the compact output. |
| Expand and decode | Expansion reads and writes 264X B each. Decode consumes 6,291,456 weight bytes and 196,608 scale bytes, with a 1,024 B E4M3 lookup table, and writes 12,582,912 B of BF16. |
| H2D | One pageable upload of 12,582,912 B per visit. Lead or ordinary read-ahead can overlap host work with preceding layers. The archived 40.831 ms aggregate does not resolve exposed AIO or staging time. |

For a concrete input, the first 2,048 tokens of the recorded `c-long_context-003` prompt give these exact counts with unique reads. The replay used the release token map, pinned kit primes/multipliers and actual table offsets. The numbers describe that input only.

| Layer | Rank | U | X | Useful table bytes | Submitted AIO bytes | Unique complete 12-head projection inputs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 15,630 | 23,976 | 4,126,320 | 132,206,592 | 1,550 |
| 1 | 1 | 20,032 | 23,964 | 5,288,448 | 169,144,320 | 1,729 |
| 14 | 0 | 15,631 | 23,976 | 4,126,584 | 132,173,824 | 1,550 |
| 14 | 1 | 20,030 | 23,964 | 5,287,920 | 169,140,224 | 1,729 |

## Projection, fabric and gate bytes

All figures below are per rank per full visit. One MiB is 1,048,576 bytes.

| Stage | Buffer traffic and format |
|---|---|
| Input rotation | Reads 12 MiB of BF16 and writes 12 MiB of FP16. FP16 input scales occupy 6,144 B, logically read once per row. |
| EXL3 GEMM | [2048,3072] × [3072,25600] writes 200 MiB of genuine FP32 partials. The packed weight is 49,152,000 B on layer 1 (5 bits) and 39,321,600 B on layer 14 (4 bits). Output scales occupy 51,200 B of FP16. For the existing 128 × 128 output tile the 16 × 200 CTA grid requests 16 passes over the packed weight and 200 passes over the 12 MiB rotated input before cache reuse. Input rotation, GEMM and weight layouts stay identical. Unique table reads still expand to all 2,048 GEMM rows. |
| Existing all-gather | 52,428,800 FP32 elements, 209,715,200 B per peer direction. Each rank receives a 419,430,400 B rank-ordered array including its own slot. Both arms call the same collective with the same pointers, element count, dtype and stream. |
| Baseline ordered sum | Reads 400 MiB of FP32 and writes 100 MiB of BF16 KV. |
| Baseline gate | Reads 80 MiB of hidden state for the norm/dot and another 80 MiB for the residual, 80 MiB of keys, 80 MiB of values across four stream CTAs and 160 MiB of repeated FP32 gate-weight accesses. Writes 80 MiB of output. Distinct buffers span 260 MiB plus 81,920 B of gate weights. RMS normalization, signed square root, sigmoid and residual application are inside this kernel. Conv1d launches and bytes are zero. |
| Fused sum and gate | Reads 400 MiB of FP32 partials, 80 MiB of hidden state and the same logical 160 MiB of gate weights. Writes 80 MiB of output. Logical global accesses fall from 1,060 to 720 MiB. The BF16 KV write and subsequent reads disappear. Global scratch added is 0 B. The fallback retains its existing allocation. |
| Image spans | After either arm, each overlapping masked row copies 40,960 B of original streams, with one read and one write. |

The FP32 EXL3 epilogue scales a float accumulator and writes it directly. Rounding each rank's partial to BF16 before the exchange can lose a contribution through cancellation. For example, rank 0's 1.00390625 and rank 1's −1 give 0.00390625 under the served sum and zero with BF16 exchange. The candidate sends the original FP32 values.

## SM 121 model

The compiler uses 64 registers/thread and 43,216 B of static user shared memory per 512-thread CTA. The cubin reports 44,240 B including the reserved allocation. Two CTAs require 65,536 registers, 88,480 B of reported shared memory before allocation rounding, and 32 warps per SM. One row reads both rank partials once. The repeated gate weights occupy 80 KiB of the 24 MiB L2. The active value row, hidden stripes and warp reductions use CTA-local storage. The production SASS includes 128-bit global loads/stores, FP32 FFMA/FADD, packed BF16 RNE and MUFU sqrt, reciprocal and exp2.

With gate weights resident, counting each large input once per stage gives 760 MiB plus 80 KiB for the baseline sum and gate and 560 MiB plus 80 KiB for fusion. The 200 MiB difference corresponds to 0.768 ms/visit at 273 GB/s. At 75–90% of peak bandwidth the fused visit takes 2.87–2.39 ms in this model. Against the supplied 3.4 ms/visit, that forecasts **1.06–2.02 ms saved per two-visit chunk**. This assumes similar peer timing and excludes mask copies, which both arms perform. Whole-chunk performance and the two downstream gather stages need a GB10 measurement.

## Reproduction

Run these commands from the repository root. The optional module is built separately from Zig's embedded kernels.

```bash
export ZIG=/home/giorgio/work/spark-tfq3-20261125/ext/zig-x86_64-linux-0.17.0.unpack/zig-x86_64-linux-0.17.0/zig
export NVCC=/opt/cuda/bin/nvcc
src=zig/kernels/cuda/dsv41_engram
out=build/r30-11-engram
mkdir -p "$out"
"$NVCC" -arch=sm_121 --fatbin -O3 --fmad=false --ftz=false -Xptxas=-v "$src/prefill.cu" -o "$out/dsv41_engram_pf.fatbin"
```

The parity harness consumes the pinned kit cubin's embedded PTX. It preserves the reference gate's strides, operations and reductions, splits packed FP32 pairs into scalar lanes, emulates BF16 conversions and removes the two PDL instructions for Turing. It checks the source cubin SHA-256 before reassembly. The CUDA differential covers each grid length from 1 to 2,048 against prefixes of the same full-width data. The Zig fixture exercises production dispatch, image spans, stream swaps and both ranks with preloaded projections and device copies for NCCL. The host suite exercises duplicate n-grams against the original reader.

```bash
kit=https://raw.githubusercontent.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10/abe07c7d509a0199cc7fec15263be2aa52ac652f/kit/aot
gate=47366e548750913b619a29a6b7e5578409e3766ebe5dde788382e1c566033505
curl -fsSL "$kit/cubins/$gate.cubin" -o "$out/baseline.cubin"
curl -fsSL "$kit/aot.json" -o "$out/kit.json"
"$src/verify.sh" "$out/baseline.cubin" "$out/kit.json"

TF_DS_ENGRAM_LOCAL_OPT=0 "$ZIG" build test -j3 --cache-dir .zig-cache/engram-off-final --summary all
TF_DS_ENGRAM_LOCAL_OPT=1 TF_DS_PREFILL_ENGRAM_UNIQUE=1 "$ZIG" build test -j3 --cache-dir .zig-cache/engram-on-final --summary all
"$ZIG" build-exe -O ReleaseFast -lc --dep dsv41 -Mroot=zig/src/families/dsv41/engram_check_main.zig \
    --dep core -Mdsv41=zig/src/families/dsv41/dsv41.zig -Mcore=zig/src/core/root.zig -femit-bin="$out/tf-dsv41-engram-check"
"$out/tf-dsv41-engram-check" /mnt/truenas_nfs/models/deepseek-v41-flash-1017-release --rows 2048 --seed 41 --slots 2048
"$ZIG" build -Dtarget=aarch64-linux-gnu.2.39 -Dcpu=cortex_a725 -Dnvcc=/opt/cuda/bin/nvcc -Dsm=121 -Doptimize=fast -j8 install native --summary all
```
