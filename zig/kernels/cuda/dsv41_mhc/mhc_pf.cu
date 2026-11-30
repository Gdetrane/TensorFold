#define DSV41_MHC_PF_NO_TORCH
#include "mhc_site.cuh"

extern "C" __global__ void __launch_bounds__(NT) prefill_kernel(Args a) {
    const int t = threadIdx.x, r0 = blockIdx.y * PF_ROWS;
    mix_partial<PF_ROWS, true>(a, blockIdx.x, r0);
    if (!arrive(a.cnt + 3 * blockIdx.y, NB))
        return;
    const bf16 *src = a.g ? a.xout : a.x;
#pragma unroll 1
    for (int r = r0; r < min(r0 + PF_ROWS, a.rows); ++r) {
        if (a.tap) {
            const bf16 *x = src + r * 4 * D;
            for (int d = t; d < D; d += NT) {
                float v = __fadd_rn(__fadd_rn(__fadd_rn(float(x[d]), float(x[D + d])), float(x[2 * D + d])),
                                    float(x[3 * D + d]));
                v = __fadd_rn(0.f, v); // prompt's torch mean accumulates from +0
                a.tap[r * a.ts + d] = __float2bfloat16_rn(__fmul_rn(v, 0.25f));
            }
        }
        norm(a, src, r);
        if (t < 32)
            coefficients(a, r);
        __syncthreads(); // all warps have consumed this row's reduction scratch
    }
}
