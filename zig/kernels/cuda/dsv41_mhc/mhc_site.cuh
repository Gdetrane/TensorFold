// Two-phase site from TensorFold v1.3.7. In r24 a weight block is 512 columns of one
// stream. Four consecutive 128-column warp reductions make one of the 40 partials.
#pragma once
#include "mhc_tail.cuh"
#include "common/cp_async.cuh"
#include <cuda/atomic>

constexpr int PF_ROWS = 4;
constexpr int WARPS = NT / 32;

__device__ __forceinline__ void stage_weights(float4 *tile, const float *fn, int group, int b) {
    for (int i = threadIdx.x; i < WARPS * KB / 4; i += NT) {
        const int m = group * WARPS + i / (KB / 4);
        cp16(tile + i, reinterpret_cast<const float4 *>(fn + m * 4 * D + b * KB) + i % (KB / 4));
    }
    cp_commit();
}

template <int BM, bool PF> __device__ __forceinline__ void mix_partial(const Args &a, int b, int r0) {
    __shared__ __align__(16) float vals[BM][KB];
    __shared__ float sq[BM][2];
    __shared__ float4 weights[PF ? 2 : 1][PF ? WARPS * KB / 4 : 1];
    const int s = b / 10, t = threadIdx.x;
    const int warp = t / 32, lane = t % 32;
    const int col0 = (b % 10) * KB;
    if constexpr (PF)
        stage_weights(weights[0], a.fn, 0, b);
    for (int i = t; i < BM * KB; i += NT) {
        const int rl = i / KB, r = r0 + rl, j = i % KB, d = col0 + j;
        float val = 0;
        if (r < a.rows) {
            const bf16 *xr = a.x + r * 4 * D + d;
            if (a.g) {
                const float br =
                    __bfloat162float(__float2bfloat16_rn(__fadd_rn(a.g[r * D + d], a.g[(a.rows + r) * D + d])));
                const float *m = a.comb + r * 16 + s;
                const float mix = dot4(xr[0], xr[D], xr[2 * D], xr[3 * D], make_float4(m[0], m[4], m[8], m[12]));
                bf16 y = __float2bfloat16_rn(__fmaf_rn(a.post[r * 4 + s], br, mix));
                if constexpr (PF)
                    a.xout[(r * 4 + s) * D + d] = y;
                val = y;
            } else {
                val = xr[s * D];
            }
        }
        vals[rl][j] = val;
    }
    __syncthreads();
    if constexpr (!PF) {
        // A warp computes a 128-column partial. Reduce the four warps for
        // each mix in the same increasing-column order as Triton.
        __shared__ float partials[BM][4][24];
        const int stripe = warp % 4, j = stripe * 128 + 4 * lane;
        float4 x[BM];
#pragma unroll
        for (int row = 0; row < BM; ++row)
            x[row] = *reinterpret_cast<const float4 *>(vals[row] + j);
#pragma unroll
        for (int m = warp / 4; m < 24; m += 2) {
            const float4 w = *reinterpret_cast<const float4 *>(a.fn + m * 4 * D + b * KB + j);
#pragma unroll
            for (int row = 0; row < BM; ++row) {
                const float4 v = x[row];
                const float dot = warp_sum(dot4(v.x, v.y, v.z, v.w, w));
                if (lane == 0)
                    partials[row][stripe][m] = dot;
            }
        }
        __syncthreads();
        const int row = t / 32;
        if (row < BM && lane < 24 && r0 + row < a.rows) {
            const auto &p = partials[row];
            a.part[((r0 + row) * NB + b) * 32 + lane] =
                __fadd_rn(__fadd_rn(__fadd_rn(p[0][lane], p[1][lane]), p[2][lane]), p[3][lane]);
        }
    } else {
#pragma unroll
        for (int group = 0; group < 24 / WARPS; ++group) {
            const int m = group * WARPS + warp;
            cp_wait();
            __syncthreads();
            if (group + 1 < 24 / WARPS)
                stage_weights(weights[(group + 1) % 2], a.fn, group + 1, b);
            float total[BM] = {};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = k * 128 + 4 * lane;
                const float4 w = weights[group % 2][warp * (KB / 4) + j / 4];
#pragma unroll
                for (int rl = 0; rl < BM; ++rl) {
                    const float *v = vals[rl] + j;
                    total[rl] = __fadd_rn(total[rl], warp_sum(dot4(v[0], v[1], v[2], v[3], w)));
                }
            }
#pragma unroll
            for (int rl = 0; rl < BM; ++rl)
                if (lane == 0 && r0 + rl < a.rows)
                    a.part[((r0 + rl) * NB + b) * 32 + m] = total[rl];
        }
    }
    for (int i = t; i < 64 * BM; i += NT) {
        const int rl = i / 64, j = 2 * (i % 64);
        float x = 0, y = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = vals[rl][k * 128 + j], w = vals[rl][k * 128 + j + 1];
            x = __fmaf_rn(v, v, x);
            y = __fmaf_rn(w, w, y);
        }
        const float sum = warp_sum(__fadd_rn(x, y));
        if (lane == 0)
            sq[rl][(i / 32) % 2] = sum;
    }
    __syncthreads();
    if (t < BM && r0 + t < a.rows)
        a.part[((r0 + t) * NB + b) * 32 + 24] = __fadd_rn(sq[t][0], sq[t][1]);
}

// The last arrival acquires all preceding writes, including reads of the old post/comb.
// No CTA spins. Stream order protects reuse of the self-cleaning counters on graph replay.
__device__ __forceinline__ bool arrive(unsigned *counter, unsigned blocks) {
    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == 0) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> ticket(*counter);
        last = ticket.fetch_add(1, cuda::memory_order_acq_rel) == blocks - 1;
        if (last)
            ticket.store(0, cuda::memory_order_relaxed);
    }
    __syncthreads();
    return last;
}
