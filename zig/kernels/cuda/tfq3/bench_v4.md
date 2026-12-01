# TFQ3 v4 on the RTX 2070 SUPER

The reference was built from `f3902d791` with CUDA 13.5.37. The local suite compared 2,851,817,984 bytes across 161 pipeline cases and 88 export checks. Every comparison was bit-exact. The test data used deterministic packed weights, nonzero 2-bit tables and the production projection dimensions. The 2,048-row, 384-expert tests used distinct host-mapped packed weights for correctness. All timings below used device-resident weights.

## Latency

CUDA event medians in milliseconds, 21 cold-L2 pairs with alternating launch order. Gate/up uses 2 bits and down uses 3 bits except for the 4-bit shared expert. Grouped timing includes rotation, grouping, gate/up, down and combine. The shared measurement includes both dequants, both cuBLAS GEMMs and the epilogues.

| RTX case | v3 | v4 | Reduction |
|---|---:|---:|---:|
| Grouped, 6 experts × 16 rows | 0.515 | 0.392 | 23.9% |
| Grouped, 6 experts × 32 rows | 0.687 | 0.499 | 27.3% |
| Grouped, 6 experts × 48 rows | 0.829 | 0.610 | 26.4% |
| Grouped, 48 experts averaging 32 rows | 4.505 | 3.615 | 19.7% |
| Per-slot, 384 experts, R=4 | 1.639 | 1.163 | 29.0% |
| Per-slot, 384 experts, R=16 | 6.134 | 4.342 | 29.2% |
| Routed decode window, R=16 | 3.856 | 3.844 | 0.3% |
| Fused decode window, R=16 | 3.969 | 3.957 | 0.3% |
| Dense shared, M=2048 | 2.781 | 2.752 | 1.1% |

## GB10 resource and traffic model

All 43 entries on each of sm_121 and sm_121a had zero stack, spills, LDL, STL and FP64 instructions. The flags-off sm_121 disassembly matched the base revision byte for byte. The four single-feature images reproduced the instruction streams of the corresponding functions in the combined image.

- Grouped gate/up and down use 128 and 123 registers per thread, with 26,112 and 13,824 bytes of dynamic shared memory. Both have a theoretical ceiling of two 256-thread blocks per SM, or 16 of 48 resident warps. At 32 rows per expert, v4 computes two 16-row subtiles per weight decode. At average group sizes above 48 the Zig dispatcher selects the previous grouped kernels. The existing tile allocation covers both paths. [NVIDIA compute-capability limits](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)
- A 5120 × 1152 routed expert occupies 5,160,960 packed weight bytes at 2/2/3 bits and 6,635,520 at 3/3/3. At 273 GB/s, streaming all 384 experts once costs 7.26 or 9.33 ms per layer before activations, scales or computation. Across 30 asymmetric and five uniform layers this gives 264 ms per chunk under the cold-weight assumption. Cache residency and additional tile passes change actual traffic.
- V3's decode window already shares a decoded weight across eight members. With independent uniform top-six routing, the expected distinct expert count rises from 23.44 at R=4 to 85.53 at R=16. With identical six-expert routing across rows, the measured v3 fused R=16 time was 0.865 ms, versus 3.969 ms in the 384-expert experiment. Route overlap materially affects the local result. Attribution of the production 2.47× increase requires the live route histogram and counters.
- The per-slot candidate shares input loads for gate/up and preserves the scalar FMA chain. Fused-window gate/up and down are bounded at two and three CTAs per SM. They retain GPU-scope acquire/release tickets and CTA barriers. Static MEMBAR counts across the fused dispatch bodies fall from 3 to 1 and 12 to 4, respectively. [PTX memory consistency model](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-consistency-model)
- Dense dequant writes packed lane fragments directly to the output. Static shared memory falls from 8,704 to 4,608 bytes. The rotation, GEMM configuration and scratch allocation match v3.

## Reproduction and ablation

Build the base image from the base revision. Set `TF_DS_TFQ3_V4=1` for the combined image, or set one of `TF_DS_TFQ3_V4_GROUPED`, `TF_DS_TFQ3_V4_SLOT`, `TF_DS_TFQ3_V4_DW` and `TF_DS_TFQ3_V4_SHARED` to 1 at build time. All default to 0. Select the resulting image at runtime with `TF_DS_TFQ3_FATBIN`. The updated engine dispatches the M48 entrypoints. The existing `TF_DS_TFQ3_DW` switch selects the decode window.

```bash
TF_DS_TFQ3_V4=1 TFQ3_ARCH=sm_121 NVCC=/opt/cuda/bin/nvcc ./build_fatbin.sh dsv41_tfq3_v4.fatbin 2>ptxas.log
/opt/cuda/bin/cuobjdump --dump-sass dsv41_tfq3_v4.fatbin >v4.sass
uv run --no-project python audit_fatbin.py ptxas.log v4.sass
/opt/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_75 bench_ab.cu -lcuda -lcublas -o bench_ab
./bench_v4.sh ./bench_ab v3-sm75.fatbin v4-sm75.fatbin pw_v3_tables.bin new-results
```

The live promotion gates remain with the coordinator. Run single-feature GB10 ablations with Vision on and record token, batch, cache and counter parity, TTFT, decode latency, clocks, available UMA and memguard trips.
