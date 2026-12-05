// The v3b image also serves short chunks through the two v2 entries.
#include "mhc_pf_v2.cu"

namespace {
constexpr int BM = 2;
constexpr int stripes = D / KB;
struct Prior {
    alignas(16) float comb[16];
    float post[4];
};

// Permute the row by the upper column-lane bits when staging each vector.
// The first (distance-16) add stays within each lane. Swizzling selects the
// other row for the distance-8 shuffle without lane selects.
__device__ __forceinline__ int staged_row(int row, int j) { return row ^ ((j / 32) % BM); }

__device__ __forceinline__ float reduce2(float (&v)[2]) {
    const float a = __fadd_rn(v[0], __shfl_xor_sync(0xffffffff, v[1], 8));
    return pair_sum(__fadd_rn(a, __shfl_xor_sync(0xffffffff, a, 4)), 2, 1);
}
// Four adjacent columns per lane bound the lifetime of the FP32 operands
// for the 4x4 posting matrix. Only valid rows may publish global outputs.
__device__ __forceinline__ void stage4(const Args &a, int post_row, int post_r, int post_col, int d,
                                       const Prior &prior, float4 pre, Bf16x4 *dst, bf16 (&vals)[4][BM][KB]) {
    Bf16x4 h[4]{}, collapsed{};
    if (post_r < a.rows) {
#pragma unroll
        for (int s = 0; s < 4; ++s)
            h[s] = *reinterpret_cast<const Bf16x4 *>(a.x + (4 * post_r + s) * D + d);
        if (a.g) {
            const float4 *g = reinterpret_cast<const float4 *>(a.g + post_r * D + d);
            const float4 v = g[0], w = g[a.rows * (D / 4)];
            Bf16x4 br = {bf16(v.x + w.x), bf16(v.y + w.y), bf16(v.z + w.z), bf16(v.w + w.w)};
            Bf16x4 posted[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float *m = prior.comb + s;
                const float4 mix = make_float4(m[0], m[4], m[8], m[12]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    posted[s].v[i] = bf16(__fmaf_rn(prior.post[s], float(br.v[i]),
                        dot4(h[0].v[i], h[1].v[i], h[2].v[i], h[3].v[i], mix)));
                *reinterpret_cast<Bf16x4 *>(a.xout + (4 * post_r + s) * D + d) = posted[s];
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) h[s] = posted[s];
        }
        Bf16x4 tap;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float x0 = h[0].v[i], x1 = h[1].v[i], x2 = h[2].v[i], x3 = h[3].v[i];
            collapsed.v[i] = collapse(x0, x1, x2, x3, pre, i);
            tap.v[i] = bf16(__fmul_rn(__fadd_rn(0.f, ((x0 + x1) + x2) + x3), 0.25f));
        }
        if (a.tap) *reinterpret_cast<Bf16x4 *>(a.tap + post_r * a.ts + d) = tap;
    }
    *dst = collapsed;
#pragma unroll
    for (int s = 0; s < 4; ++s)
        *reinterpret_cast<Bf16x4 *>(&vals[s][staged_row(post_row, post_col)][post_col]) = h[s];
}
} // namespace

// Turing's BF16 emulation needs extra temporaries and its smaller SM can
// only fit two of these shared-memory tiles.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
constexpr int min_blocks = 3;
#else
constexpr int min_blocks = 2;
#endif
extern "C" __global__ __launch_bounds__(NT, min_blocks) void prefill_site_v3b(Args a) {
    // The two collapsed rows live in 20 KiB of static shared memory.
    // Once projection ends, the 8 KiB stream tile fits all ordered partials.
    __shared__ union {
        alignas(16) bf16 vals[4][BM][KB];
        float ordered[BM][NB][25];
    } tile;
    static_assert(sizeof(tile.ordered) <= sizeof(tile.vals));
    __shared__ float stripe_part[4][BM][32];
    __shared__ Bf16x8 cols[BM][D / 8];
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
    // All eight warps post a four-column vector per lane; the norm uses
    // eight-column vectors to cover even and odd stripes in parallel.
    float partials[stripes]{};
    const int post_row = t / (KB / 4);
    const int post_r = first + post_row;
    const int post_col = (t % (KB / 4)) * 4;
    const float4 pre = post_r < a.rows ? reinterpret_cast<const float4 *>(a.pre)[post_r] : float4{};
#pragma unroll 1
    for (int stripe = 0; stripe < stripes; ++stripe) {
        const int d = stripe * KB + post_col;
        stage4(a, post_row, post_r, post_col, d, prior[post_row], pre,
               reinterpret_cast<Bf16x4 *>(cols[post_row]) + d / 4, tile.vals);
        __syncthreads();
        // A half warp owns one mix and two rows. Each lane does both
        // distance-16 partners, sharing its two weights across both rows.
        {
            const int s = warp / 2, b = s * stripes + stripe;
            float sums[6]{};
#pragma unroll 1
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
                for (int g = 0; g < 6; ++g) {
                    const int m = (warp % 2) * 2 + lane / 16 + 4 * g;
                    const float4 *w = reinterpret_cast<const float4 *>(a.fn + m * 4 * D + b * KB + col);
                    float v[BM];
#pragma unroll
                    for (int i = 0; i < BM; ++i) {
                        const float4 u = x[0][i], z = x[1][i];
                        v[i] = dot4(u.x, u.y, u.z, u.w, __ldg(w)) +
                               dot4(z.x, z.y, z.z, z.w, __ldg(w + 16));
                    }
                    sums[g] += reduce2(v);
                }
            }
            if (lane % 8 == 0) {
#pragma unroll
                for (int g = 0; g < 6; ++g)
                    stripe_part[s][(lane % 16) / 8][(warp % 2) * 2 + lane / 16 + 4 * g] = sums[g];
            }
        }
        for (int s = warp / 4; s < 4; s += 2) {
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
    const int q = t / (BM * 64);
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
