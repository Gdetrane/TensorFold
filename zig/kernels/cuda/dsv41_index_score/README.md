# Native packed prefill index scores

Set `TF_DS_INDEX_SCORE_CUDA=1` on both ranks to enable the candidate. `TF_DS_INDEX_SCORE_FATBIN` selects the image. Its default location is `cubins/dsv41_index_score.fatbin` in the kit. The default flag value is `0`. Startup includes the image digest, sparse MLA configuration and prompt GEMM row count in the existing rank agreement word. An invalid image participates in the collective before startup returns an error.

The prompt's keyed path uses one 256-thread CTA per 16 query rows and 64 keys, beginning at 64 rows. It supports both values of `HAS_TMAX`, partial rows and columns, and 64-bit per-row visibility. Decode, rowwise calls, raw FP32 scores, BF16 keys, unsupported dimensions and unaligned views use AOT.

## Numerical contract

Each packed byte holds dimensions `j` and `j+64` in the low and high nibbles. E2M1 magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6. Four E8M0 bytes per key scale successive groups of 32 dimensions. The CTA unpacks one 16 KiB BF16 tile, retains its MMA fragments in registers, then reuses that shared memory for queries.

The pinned GB10 PTX accumulates both 64-dimensional halves in one MMA chain. Within each 32-dimensional group, its first MMA consumes even-numbered dimension pairs and its second consumes odd-numbered pairs. After ReLU the `h+8` weighted term rounds first, then `h` enters the fused multiply-add. The next reductions span head offsets 4, 2 and 1, followed by the two 16-head halves. A wide-exponent fixture distinguishes these orders.

Columns at or beyond `VIS[r]` receive the sortable key for negative infinity. Both signs of zero map to the positive-zero key. The high word is the signed score ordering and the low word is the complemented column. `TMAX` receives the largest signed key among real columns in each tile. A completely dead tile still writes its masked keys and maximum.

## Build and verification on cachyos

Run from the worktree root. The shipping build and audit use Python 3.12 stdlib, nvcc and cuobjdump. The optional local check uses the installed Triton compiler to build the original writer and a scalar Turing baseline. The pinned PTX replay reads the GB10 kit cubin's `.nv_debug_ptx_txt` section and replaces unsupported instructions for Turing. Both Tensor Core paths use FP16 operands exactly representing the fixture's BF16 values and two k8 instructions per GB10 k16.

```bash
set -eu
P=build/r30-10-idx
X=zig/kernels/cuda/dsv41_index_score
Z=/home/giorgio/work/spark-tfq3-20261125/ext/zig-x86_64-linux-0.17.0.unpack/zig-x86_64-linux-0.17.0/zig
KIT=/home/giorgio/work/r30-8/track-b-attn-mla/build/track-b/kit
AOT=$KIT/9a847a94c0176ab44101f5dd471e4b381b86c67be9817942c17da75286cf4c58.cubin
TOP=$KIT/../sm75/dsv41_pfdense_topk.fatbin
uv run --no-project --python 3.12 python "$X/build.py" --local --baseline "$AOT"
uv run --no-project --python 3.12 python "$X/replay_ptx.py" "$AOT"

SOURCE=/home/giorgio/work/spark-tfq3-20261125/ext/fork-py-tp2/src/tensorfold/families/deepseek_v41/cuda/kernels.py
TRITON_PY=/home/giorgio/ComfyUI/.venv/bin/python
export TRITON_CACHE_DIR="$PWD/$P/ref75" PYTHONDONTWRITEBYTECODE=1
uv run --no-project --python "$TRITON_PY" -m triton.tools.compile "$SOURCE" -n _fp4_store -w 4 -s '*bf16:16,i32,*u8:16,*u8:16,*i64:16,128,32,0,0' -g '1,1,1' -o "$P/writer-stub"
uv run --no-project --python "$TRITON_PY" -m triton.tools.compile "$SOURCE" -n _index_score_rows -w 1 -s '*bf16:16,*u8:16,*u8:16,*bf16:16,*i64:16,*i64:16,i32,i32,*i64:16,i32,32,128,64,1,1,1,1,1' -g '1,1,1' -o "$P/score-stub"
cp "$P"/ref75/*/_fp4_store.cubin "$P/writer75.cubin"
cp "$P"/ref75/*/_index_score_rows.cubin "$P/aot75.cubin"
args=("$P/score75.fatbin" "$P/writer75.cubin" "$TOP")
replay=("$P/pinned75.cubin" 8704)
scalar=("$P/aot75.cubin" 16384)
for mode in parity wide bench; do "$P/check" "$mode" "${args[@]}" "${replay[@]}"; done
for mode in exact bench; do "$P/check" "$mode" "${args[@]}" "${scalar[@]}"; done
"$P/check" wide "${args[@]}" "${replay[@]}" 640 32768
for tool in memcheck racecheck; do
    /opt/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 1 "$P/check" quick "${args[@]}" "${replay[@]}"
    /opt/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 1 "$P/check" wide "${args[@]}" "${replay[@]}" 320 25600
done

"$Z" build-exe -O ReleaseSafe -lc --dep ds --dep cuda -Mroot="$X/dispatch.zig" --dep cuda -Mds=zig/src/families/dsv41/dsv41.zig -Mcuda=zig/src/cuda/root.zig -femit-bin="$P/dispatch"
TF_DS_INDEX_SCORE_FATBIN="$P/score75.fatbin" "$P/dispatch"
"$Z" build -Dtarget=aarch64-linux-gnu.2.39 -Dcpu=cortex_a725 -Dnvcc=/opt/cuda/bin/nvcc -Dsm=121 -Doptimize=fast -j8 install native --summary all
"$Z" build test test-dsv41-port -j4 --cache-dir "$P/host-cache" --summary all
```

`check wide` also accepts two trailing integers for rows and keys. For each pinned specialization, supply its recorded shared-memory size and a shape consistent with its divisibility hints. The `nt=1` specialization folds that argument out of the AOT ABI. On GB10 the same driver harness can load the shipping image and the original architecture-matched writer, selector and scorer cubins directly.

## Local results

The implementation commits are `3b1b8b5040a5c1701429a40c486a843084291aa1` (CUDA and oracle) and `e38d5368577e50bb846c980381cf78b6808d023c` (Zig integration), based on `ffe11e04b`.

| File in the worktree | Changed lines |
|---|---|
| `zig/kernels/cuda/dsv41_index_score/score.cu` | 1–200 |
| `zig/kernels/cuda/dsv41_index_score/build.py` | 1–79 |
| `zig/kernels/cuda/dsv41_index_score/check.cu` | 1–370 |
| `zig/kernels/cuda/dsv41_index_score/replay_ptx.py` | 1–89 |
| `zig/kernels/cuda/dsv41_index_score/dispatch.zig` | 1–101 |
| `zig/src/families/dsv41/tri_index.zig` | 96–144 |
| `zig/src/families/dsv41/prompt.zig` | 284, 1706 |
| `zig/src/families/dsv41/model.zig` | 15, 154, 414–421, 537, 782, 967, 1015–1019 |

| Check | Result |
|---|---|
| CPU oracle, all 20 requested shapes plus two boundary cases, `TMAX` on and off | 395,844,598 exact keys, 3,093,808 exact tile maxima |
| Production TopK-512 | 10,357,760 selected keys matched the independently sorted CPU result |
| Wide-exponent replay of all 13 pinned score specializations | 704,758 exact keys and 11,170 maxima across the 13 shape-specific fixtures |
| Wide-exponent replay at 320 × 25,600 and 640 × 32,768 | 29,163,520 exact keys and 455,680 maxima |
| Zig dispatch | 17 AOT fallbacks, 17,286 native keys, 201 maxima, digest agreement and mismatch cases |
| Compute Sanitizer | Memcheck 0 errors. Racecheck 0 hazards, errors or warnings. Both ran the two quick shapes and the 320 × 25,600 wide fixture. |
| Host tests | 28/28 build steps, 672 passed, 8 skipped, 0 failed |
| AArch64 `sm_121` cross-build | 59/59 build steps. The installed `zig-out/native/bin/tensorfold-native` is an AArch64 ELF. |

The actual Triton writer produces the codes and scales consumed by each test and every byte is checked against independent nearest-even E2M1 packing. Large CPU fixtures use up to 73 dense query profiles and 521 key profiles with permuted placements. The oracle checks every physical result. The ordinary fixtures have exactly representable dots and varying BF16 head weights. The wide fixtures exercise inexact MMA accumulation against the pinned instruction order.

The source-compiled Turing scorer uses scalar FP32 dots, a different reduction layout and a 5,680-byte stack frame. It produced a one-ULP difference on mixed weights in the initial comparison. The `exact` case exercises that original executable with exactly representable weights. The wide and ordinary mixed-weight comparisons use the pinned Blackwell PTX replay.

| All-visible RTX 2070 SUPER median, 7 launches | Pinned PTX replay | Native | Speedup |
|---|---:|---:|---:|
| 64 × 1,024 | 0.070 ms | 0.033 ms | 2.09× |
| 320 × 25,600 | 14.199 ms | 5.255 ms | 2.70× |
| 640 × 32,768 | 36.463 ms | 14.504 ms | 2.51× |

The separate scalar Turing run measured 569.475 and 1,459.146 ms on the two long shapes. CUDA events enclose the scorer alone. The shared desktop GPU's clock and concurrent load affect absolute times.

## GB10 resources and forecast

| Per CTA or kernel | Pinned AOT, keyed + maxima | Native |
|---|---:|---:|
| Threads | 32 | 256 |
| Registers per thread | 250 | 88 |
| Shared bytes including CUDA reserve | 9,728 | 22,528 |
| Resident CTAs / warps per SM | 8 / 8 | 2 / 16 |
| Static SASS instructions including padding | 4,536 | 1,128 |
| Static BF16 HMMA sites | 128 | 32 |
| Dynamic HMMA per live full 1-row × 64-key equivalent | 128 | 128 |

CUDA 13.5.37 reports 21,504 bytes of application shared memory, zero stack, zero spill stores and zero spill loads. Cuobjdump reports zero LOCAL and STACK, with zero LDL, STL or FP64 instructions. The fatbin SHA-256 is `685042dc95ef0af77e0d69869bcebd52aa7fffb7c5ae19ff4c8b8279f4ed319e`.

For 2,048 rows and 25,600 / 51,200 keys, CTAs per keyed source fall from 819,200 / 1,638,400 to 51,200 / 102,400. Packed-key requests fall from 3.32 / 6.64 GiB to 212.5 / 425 MiB before cache hits. Unique key footprints of 1.66 / 3.32 MiB fit in the 24 MiB L2. Each 64-column tile loads 8,192 B of queries and 64 B of weights per row in both designs. Native stages the weights once for all four consuming warps and sweeps key tiles over a 128 KiB query panel. Key stores still stream 400 / 800 MiB per full visit, giving a store-only floor of 1.54 / 3.07 ms at 273 GB/s if they cross DRAM. The capped hot row block itself writes 125 MiB. The saved requests are primarily L2 traffic and unpack instructions.

**Issue-limited forecast.** For three keyed source visits, 2,048 rows per rank and 300 key tiles per visit (equal weighting of mean compressed histories of 12,800 and 25,600), the estimate is **−13.9 ms/chunk**. With an even forced TP2 row split it is **−6.9 ms/chunk**. The baseline has 4,522 issue sites through its final exit. A conservative native count is `(1,128 + 7 × 223) × 8 / 16 = 1,344.5` per one-row tile, charging every epilogue path and eight passes through the row-pair loop. The model divides the difference times the eligible row tiles by `48 × 2.2 GHz × 4` warp issue slots per second. It assumes fully live tiles and comparable issue efficiency. The default split threshold is 65,536 compressed keys. Actual live savings depend on context mix, achieved issue rate, shared-memory stalls and DRAM overlap. The physical BF16 and TP2 timing gates require a coordinator-run GB10 comparison.
