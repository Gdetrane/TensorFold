#define DSV41_MHC_PF_NO_TORCH
#include "mhc_site.cuh"

extern "C" __global__ void __launch_bounds__(NT) prefill_kernel(Args a) {
    const int t = threadIdx.x, r0 = blockIdx.y * PF_ROWS;
    // One norm CTA per row and 40 weight CTAs share this tile. The last
    // arrival assigns one warp per row to finish all eight Sinkhorn matrices.
    const unsigned b = blockIdx.x;
    if (b < PF_ROWS) {
        if (r0 + b < a.rows)
            prefill_norm(a, r0 + b);
    } else
        mix_partial<PF_ROWS, true>(a, b - PF_ROWS, r0);
    const int r = r0 + t / 32;
    if (arrive(a.cnt + 3 * blockIdx.y, NB + PF_ROWS) && r < a.rows)
        coefficients(a, r);
}
