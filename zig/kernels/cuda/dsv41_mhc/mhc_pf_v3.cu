// The v3 image also serves short chunks through the two v2 entries.
#include "mhc_pf_v2.cu"

namespace {
constexpr int BM = 4;
constexpr int stripes = D / KB;
struct Prior {
    alignas(16) float comb[16];
    float post[4];
};

// Permute the row by the upper column-lane bits when staging each vector.
// The first (distance-16) add stays within each lane. Swizzling selects the
// other row for the distance-8 and distance-4 shuffles without lane selects.
__device__ __forceinline__ int staged_row(int row, int j) { return row ^ ((j / 16) % BM); }

__device__ __forceinline__ float reduce4(float (&v)[4]) {
    const float a = __fadd_rn(v[0], __shfl_xor_sync(0xffffffff, v[2], 8));
    const float b = __fadd_rn(v[1], __shfl_xor_sync(0xffffffff, v[3], 8));
    const float c = __fadd_rn(a, __shfl_xor_sync(0xffffffff, b, 4));
    return pair_sum(c, 2, 1);
}
} // namespace

extern "C" __global__ __launch_bounds__(512) void prefill_site_v3(Args a) {
    // The full four collapsed rows live in 40 KiB of dynamic shared memory.
    // Once projection ends, the 16 KiB stream tile fits all ordered partials.
    __shared__ union {
        alignas(16) bf16 vals[4][BM][KB];
        float ordered[BM][NB][25];
    } tile;
    __shared__ float stripe_part[4][BM][32];
    extern __shared__ Bf16x8 cols[][D / 8];
    __shared__ float halves[4][BM][2];
    __shared__ float norm[BM][8];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int first = blockIdx.x * BM;
    const int row = (t / 64) % BM, r = first + row;
    const int j = (t % 64) * 8;
    __shared__ Prior prior[BM];
    if (a.g && warp < BM && first + warp < a.rows) {
        if (lane < 16)
            prior[warp].comb[lane] = a.comb[(first + warp) * 16 + lane];
        if (lane < 4)
            prior[warp].post[lane] = a.post[(first + warp) * 4 + lane];
    }
    __syncthreads();
    float partials[stripes]{};
    const float4 pre = r < a.rows ? reinterpret_cast<const float4 *>(a.pre)[r] : float4{};
#pragma unroll 1
    for (int stripe = 0; stripe < stripes; ++stripe) {
        const int d = stripe * KB + j;
        if (t < 256) {
            Bf16x8 h[4]{}, collapsed{};
            if (r < a.rows) {
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    h[s] = *reinterpret_cast<const Bf16x8 *>(a.x + (4 * r + s) * D + d);
                if (a.g) {
                    // Present a row-local view to the same posting primitive as v2.
                    // rows still supplies the full stride to the second gathered rank.
                    Args posted = a;
                    posted.g = a.g + r * D;
                    posted.xout = a.xout + 4 * r * D;
                    posted.comb = prior[row].comb;
                    posted.post = prior[row].post;
                    post_columns(posted, 0, d, h);
                }
                Bf16x8 tap;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float x0 = h[0].v[c], x1 = h[1].v[c], x2 = h[2].v[c], x3 = h[3].v[c];
                    collapsed.v[c] = collapse(x0, x1, x2, x3, pre, c);
                    tap.v[c] = bf16(__fmul_rn(__fadd_rn(0.f, ((x0 + x1) + x2) + x3), 0.25f));
                }
                if (a.tap)
                    *reinterpret_cast<Bf16x8 *>(a.tap + r * a.ts + d) = tap;
            }
            cols[row][d / 8] = collapsed;
#pragma unroll
            for (int s = 0; s < 4; ++s)
                *reinterpret_cast<Bf16x8 *>(&tile.vals[s][staged_row(row, j)][j]) = h[s];
        }
        __syncthreads();
        // A half warp owns one mix and four rows. Each lane does both
        // distance-16 partners, sharing its two weights across all four rows.
        {
            const int s = warp / 4, b = s * stripes + stripe;
            float sums[3]{};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int col = k * 128 + 4 * (lane % 16);
                float4 x[2][BM];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
#pragma unroll
                    for (int i = 0; i < BM; ++i) {
                        const bf16 *p = &tile.vals[s][i][col + half * 64];
                        x[half][i] = make_float4(p[0], p[1], p[2], p[3]);
                    }
                }
#pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const int m = (warp % 4) * 2 + lane / 16 + 8 * g;
                    const float4 *w = reinterpret_cast<const float4 *>(a.fn + m * 4 * D + b * KB + col);
                    float v[BM];
#pragma unroll
                    for (int i = 0; i < BM; ++i) {
                        const float4 u = x[0][i], z = x[1][i];
                        v[i] = dot4(u.x, u.y, u.z, u.w, w[0]) + dot4(z.x, z.y, z.z, z.w, w[16]);
                    }
                    sums[g] += reduce4(v);
                }
            }
            if (lane % 4 == 0) {
#pragma unroll
                for (int g = 0; g < 3; ++g)
                    stripe_part[s][(lane % 16) / 4][(warp % 4) * 2 + lane / 16 + 8 * g] = sums[g];
            }
        }
        for (int s = warp / 8; s < 4; s += 2) {
            float x = 0.f, y = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int col = k * 128 + 2 * (t % 64);
                const bf16 *v = &tile.vals[s][staged_row(row, col)][col];
                const float v0 = v[0], v1 = v[1];
                x = __fmaf_rn(v0, v0, x);
                y = __fmaf_rn(v1, v1, y);
            }
            const float ss = warp_sum(x + y);
            if (!lane)
                halves[s][row][warp % 2] = ss;
        }
        __syncthreads();
        // Each warp now owns one (stream,row). Rotate ten results through
        // fixed register indices until the stripe staging space can be reused.
        const int stream = warp / BM, pr = warp % BM;
#pragma unroll
        for (int k = 1; k < stripes; ++k)
            partials[k - 1] = partials[k];
        partials[stripes - 1] =
            lane < 24 ? stripe_part[stream][pr][lane] : halves[stream][pr][0] + halves[stream][pr][1];
    }
    if (lane < 25) {
#pragma unroll
        for (int k = 0; k < stripes; ++k)
            tile.ordered[warp % BM][(warp / BM) * stripes + k][lane] = partials[k];
    }
    // Each lane owns two adjacent groups of four. Reproduce v2's five square
    // FMAs, its warp butterfly and its ordered reduction of eight warp sums.
    const int q = t / 256;
    {
        float ss[8]{};
#pragma unroll
        for (int k = 0; k < 5; ++k) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = cols[row][(2 * k + q) * (KB / 8) + j / 8].v[i];
                ss[i] = __fmaf_rn(v, v, ss[i]);
            }
        }
        float lo = ((ss[0] + ss[1]) + ss[2]) + ss[3];
        float hi = ((ss[4] + ss[5]) + ss[6]) + ss[7];
#pragma unroll
        for (int delta = 8; delta; delta /= 2) {
            lo += __shfl_xor_sync(0xffffffff, lo, delta);
            hi += __shfl_xor_sync(0xffffffff, hi, delta);
        }
        if (lane % 16 == 0)
            norm[row][q * 4 + warp % 2 * 2 + lane / 16] = lo + hi;
    }
    __syncthreads();
    if (r < a.rows) {
        float v = lane < 8 ? norm[row][lane] : 0.f;
        v += __shfl_xor_sync(0xffffffff, v, 4);
        const float rinv = rms(__shfl_sync(0xffffffff, pair_sum(v, 2, 1), 0), D, a.eps);
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int d = (2 * k + q) * KB + j;
            const Bf16x8 nw = *reinterpret_cast<const Bf16x8 *>(a.nw + d);
            Bf16x8 out;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                out.v[i] = bf16((float(cols[row][d / 8].v[i]) * rinv) * float(nw.v[i]));
            *reinterpret_cast<Bf16x8 *>(a.out + r * D + d) = out;
        }
    }
    if (warp < BM && first + warp < a.rows)
        coefficients_from_sum(a, first + warp, tf_common::sum_rn<NB>(NB, [&](int b) {
                                  return lane < 25 ? tile.ordered[warp][b][lane] : 0.f;
                              }));
}
