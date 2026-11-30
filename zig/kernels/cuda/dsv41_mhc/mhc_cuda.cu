#define DSV41_MHC_NO_TORCH
#include "mhc_site.cuh"

// CTA b produces one of the 8 warp sums in Triton's norm reduction. The five
// 1024-column strips can post/collapse in parallel, but their squares fold in order.
__device__ __forceinline__ void norm_slice(const Args &a, int r, int b) {
    __shared__ bf16 collapsed[5][128];
    const int t = threadIdx.x;
    const float4 pre = reinterpret_cast<const float4 *>(a.pre)[r];
    for (int i = t; i < 5 * 128; i += NT) {
        const int k = i / 128, j = i % 128, d = k * 1024 + b * 128 + j;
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
        if (a.tap)
            a.tap[r * a.ts + d] =
                __float2bfloat16_rn(__fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(x[0], x[1]), x[2]), x[3]), 0.25f));
        const bf16 c = collapse(x[0], x[1], x[2], x[3], pre, d);
        a.out[r * D + d] = collapsed[k][j] = c;
    }
    __syncthreads();
    if (t < 32) {
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float ss = 0;
#pragma unroll
            for (int k = 0; k < 5; ++k) {
                const float v = collapsed[k][4 * t + j];
                ss = __fmaf_rn(v, v, ss);
            }
            sum = __fadd_rn(sum, ss);
        }
        sum = warp_sum(sum);
        if (t == 0)
            a.part[(r * NB + b) * 32 + 25] = sum;
    }
    if (!arrive(a.cnt + 3 * r + 1, 8))
        return;
    const int w = t % 8;
    float v = a.part[(r * NB + w) * 32 + 25];
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 4));
    const float rinv = rms(pair_sum(v, 2, 1), D, a.eps);
    for (int d = t; d < D; d += NT)
        a.out[r * D + d] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(float(a.out[r * D + d]), rinv), float(a.nw[d])));
}

// Neighboring CTAs reuse one weight tile across row groups. Eight norm CTAs
// per row share the tile's completion ticket with its 40 mix CTAs.
template <int BM> __device__ __forceinline__ void boundary(const Args &a) {
    constexpr unsigned blocks = NB + 8 * BM;
    const unsigned linear = blockIdx.y * blocks + blockIdx.x;
    const unsigned b = linear / gridDim.y;
    const int r0 = (linear % gridDim.y) * BM;
    if (b < 8 * BM) {
        const int r = r0 + b / 8;
        if (r < a.rows)
            norm_slice(a, r, b % 8);
    } else
        mix_partial<BM, false>(a, b - 8 * BM, r0);
    const int row = threadIdx.x / 32;
    if (arrive(a.cnt + 3 * r0, blocks) && !a.defer_coef && row < BM && r0 + row < a.rows)
        coefficients(a, r0 + row);
}
extern "C" __global__ void __launch_bounds__(NT) boundary_kernel(Args a) {
    if (a.rows < 8)
        boundary<1>(a);
    else
        boundary<2>(a);
}
extern "C" __global__ void coef_kernel(Args a) { coefficients(a, blockIdx.x); }
