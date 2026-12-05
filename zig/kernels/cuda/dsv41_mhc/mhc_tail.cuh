// Adapted from TensorFold v1.3.7 mhc_cuda.cu / mhc_tail.cuh for the r24 Triton contract.
#pragma once
#include <cuda_bf16.h>
#include "common/fold.cuh"
#include "common/reduce.cuh"

using bf16 = __nv_bfloat16;
constexpr int D = 5120, NB = 40, KB = 4 * D / NB, NT = 256;
struct Args {
    const bf16 *x;
    bf16 *xout;
    const float *g, *fn, *scale, *base, *pre;
    const bf16 *nw;
    bf16 *out;
    float *opre, *post, *comb, *part;
    bf16 *tap;
    unsigned *cnt;
    int rows, ts, iters, defer_coef;
    float eps, hc_eps;
};
static_assert(sizeof(Args) == 144 && offsetof(Args, rows) == 120);

__device__ __forceinline__ float divf(float a, float b) {
    float y;
    asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}
__device__ __forceinline__ float rms(float ss, int width, float eps) {
    float root;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(divf(ss, width) + eps));
    return divf(1, root);
}
__device__ __forceinline__ float exp_triton(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(__fmul_rn(x, 0x1.715476p0f)));
    return y;
}
__device__ __forceinline__ float reciprocal(float d) {
    float inv;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(d));
    return inv;
}
__device__ __forceinline__ float pair_sum(float x, int a, int b) {
    x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, a));
    return __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, b));
}

// A single warp, one lane per mix or sum of squares. All 40 partials in r24 block order.
__device__ __forceinline__ void coefficients_from_sum(const Args &a, int r, float v) {
    const int lane = threadIdx.x % 32;
    v = __fmul_rn(v, rms(__shfl_sync(0xffffffff, v, 24), 4 * D, a.eps));
    if (lane < 24)
        v = __fmaf_rn(v, a.scale[min(lane / 4, 2)], a.base[lane]);
    if (lane < 8) {
        float p = divf(1, __fadd_rn(1, exp_triton(-v)));
        if (lane < 4)
            a.opre[r * 4 + lane] = a.hc_eps + p;
        else
            a.post[r * 4 + lane - 4] = __fadd_rn(p, p);
    }
    const int e = lane % 16;
    float cl = __shfl_sync(0xffffffff, v, 8 + e);
    float mx = fmaxf(cl, __shfl_xor_sync(0xffffffff, cl, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
    float cm = exp_triton(__fsub_rn(cl, mx));
    // A row contains its maximum, so the first divisor is in [1,4]. With the
    // recipe epsilon every subsequent divisor is in [eps, 4/eps + eps].
    // In this range div.full lowers to MUFU.RCP and FMUL; in the initial
    // softmax the following add contracts that multiply into an FFMA.
    if (a.hc_eps == 1e-6f) {
        cm = __fmaf_rn(cm, reciprocal(pair_sum(cm, 2, 1)), a.hc_eps);
        cm = __fmul_rn(cm, reciprocal(__fadd_rn(a.hc_eps, pair_sum(cm, 8, 4))));
#pragma unroll 1
        for (int i = 1; i < a.iters; ++i) {
            cm = __fmul_rn(cm, reciprocal(__fadd_rn(a.hc_eps, pair_sum(cm, 2, 1))));
            cm = __fmul_rn(cm, reciprocal(__fadd_rn(a.hc_eps, pair_sum(cm, 8, 4))));
        }
    } else {
        cm = a.hc_eps + divf(cm, pair_sum(cm, 2, 1));
        cm = divf(cm, __fadd_rn(a.hc_eps, pair_sum(cm, 8, 4)));
        for (int i = 1; i < a.iters; ++i) {
            cm = divf(cm, __fadd_rn(a.hc_eps, pair_sum(cm, 2, 1)));
            cm = divf(cm, __fadd_rn(a.hc_eps, pair_sum(cm, 8, 4)));
        }
    }
    if (lane < 16)
        a.comb[r * 16 + e] = cm;
}

__device__ __forceinline__ void coefficients(const Args &a, int r) {
    const int lane = threadIdx.x % 32;
    const float v = tf_common::sum_rn<NB>(NB, [&](int b) { return lane < 25 ? a.part[(r * NB + b) * 32 + lane] : 0.f; });
    coefficients_from_sum(a, r, v);
}

__device__ __forceinline__ float dot4(float a, float b, float c, float d, float4 w) {
    return __fmaf_rn(d, w.w, __fmaf_rn(c, w.z, __fmaf_rn(a, w.x, __fmul_rn(b, w.y))));
}

__device__ __forceinline__ bf16 collapse(float x0, float x1, float x2, float x3, float4 pre, int col) {
    // Triton's pair of packed FMAs rounds the first product on even columns and
    // the second on odd columns. Cancellation makes the choice observable.
    float pair = col % 2 ? __fmaf_rn(pre.x, x0, __fmul_rn(pre.y, x1)) : __fmaf_rn(pre.y, x1, __fmul_rn(pre.x, x0));
    return __float2bfloat16_rn(__fmaf_rn(pre.w, x3, __fmaf_rn(pre.z, x2, pair)));
}

// The norm CTAs are the sole writers of posted streams and optional DSpark taps.
template <bool PF> __device__ __forceinline__ bf16 collapsed_column(const Args &a, int r, int d, float4 pre) {
    const bf16 *p = a.x + r * 4 * D + d;
    float x[4] = {p[0], p[D], p[2 * D], p[3 * D]};
    if (a.g) {
        const float br =
            __bfloat162float(__float2bfloat16_rn(__fadd_rn(a.g[r * D + d], a.g[(a.rows + r) * D + d])));
        float y[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float *m = a.comb + r * 16 + s;
            const float v = dot4(x[0], x[1], x[2], x[3], make_float4(m[0], m[4], m[8], m[12]));
            const bf16 post = __float2bfloat16_rn(__fmaf_rn(a.post[r * 4 + s], br, v));
            a.xout[(r * 4 + s) * D + d] = post;
            y[s] = post;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s)
            x[s] = y[s];
    }
    if (a.tap) {
        float sum = __fadd_rn(__fadd_rn(__fadd_rn(x[0], x[1]), x[2]), x[3]);
        if constexpr (PF)
            sum = __fadd_rn(0.f, sum); // torch mean accumulates from positive zero
        a.tap[r * a.ts + d] = __float2bfloat16_rn(__fmul_rn(sum, 0.25f));
    }
    return collapse(x[0], x[1], x[2], x[3], pre, d);
}

// Eight warps, four contiguous columns per lane. Each column accumulates its five squares
// first, then the four lane values, the warp butterfly, and finally the eight warp sums.
__device__ __forceinline__ void prefill_norm(const Args &a, int r) {
    __shared__ float warp_sums[8];
    const int t = threadIdx.x;
    const float4 pre = reinterpret_cast<const float4 *>(a.pre)[r];
    float c[5][4], ss[4] = {};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = k * 1024 + 4 * t + j;
            c[k][j] = collapsed_column<true>(a, r, col, pre);
            ss[j] = __fmaf_rn(c[k][j], c[k][j], ss[j]);
        }
    }
    float v = warp_sum(__fadd_rn(__fadd_rn(__fadd_rn(ss[0], ss[1]), ss[2]), ss[3]));
    if (t % 32 == 0)
        warp_sums[t / 32] = v;
    __syncthreads();
    v = t % 32 < 8 ? warp_sums[t % 32] : 0.f;
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 4));
    const float rinv = rms(__shfl_sync(0xffffffff, pair_sum(v, 2, 1), 0), D, a.eps);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = k * 1024 + t * 4 + j;
            a.out[r * D + col] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(c[k][j], rinv), float(a.nw[col])));
        }
    }
}
