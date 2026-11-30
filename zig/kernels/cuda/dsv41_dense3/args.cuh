// CUDA parameter ABI shared with exl3_linear.zig and the standalone comparison.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

constexpr int GMAX = 8;                 // layers a launch

struct GLayer {
    const half* xh;                     // rotated input rows [M, K] fp16, row stride ldx elements
    const uint32_t* T;                  // trellis words
    const half* svh;                    // fp16 [N]
    const half* bias;                   // fp16 [N] or null
    void* y;                            // output rows [M, N], row stride ldy elements
    float* Z;                           // fp32 [SK, M, N] when SK > 1
    int* counters;                      // int32 [8 * N / 128], left zero
    long long ldx, ldy, stride_k, stride_nb;
    int y_dtype, K, N, SK, first;       // first: the layer's first block in the grid
    // the next layer's input rotation folded in (or rsuh null): its rotated rows rxh[row * ldr + roff + col] =
    // rot128_in(y as stored, rsuh[roff + col]), the bits rot_many makes of y
    const half* rsuh;
    half* rxh;
    long long ldr;
    int roff;
    // RoPE folded in (or rcos null): the outputs' last rrd columns of every rhd-column head rotated in adjacent pairs
    // by the row's position rpos[row], as rope_heads does to the stored bf16 values (its compiled fma order)
    const float* rcos;
    const float* rsin;
    const long long* rpos;
    int rhd, rrd;
};

struct GArgs {
    GLayer l[GMAX];
    int n, M;
    int discard;                        // the split-K partials leave L2 unwritten once summed (discard.global.L2)
};

static_assert(sizeof(GLayer) == 176 && sizeof(GArgs) == 1424);
