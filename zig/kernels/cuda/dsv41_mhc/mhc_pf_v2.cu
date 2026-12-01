// One CTA owns eight rows of all four streams for a 512-column stripe. The
// finish kernel only needs the collapsed row and the 40 ordered dot partials.
#include "mhc_tail.cuh"

namespace {
constexpr int rows_per_tile = 8;
struct alignas(16) Bf16x8 {
    bf16 v[8];
};
struct alignas(8) Bf16x4 {
    bf16 v[4];
};
static_assert(sizeof(Bf16x8) == sizeof(uint4) && sizeof(Bf16x4) == sizeof(uint2));

// Each lane starts with four columns of all eight rows. At each butterfly
// level, keep only the row subset this half-warp will finish. The eight
// results end up in lanes 0,4,...,28 with the original 16,8,4,2,1 add tree.
__device__ __forceinline__ float reduce_rows(float (&v)[rows_per_tile], int lane) {
#pragma unroll
    for (int half = rows_per_tile / 2; half; half >>= 1) {
        const int offset = 4 * half;
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float keep = (lane & offset) ? v[i + half] : v[i];
            const float send = (lane & offset) ? v[i] : v[i + half];
            v[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffff, send, offset));
        }
    }
    return pair_sum(v[0], 2, 1);
}

__device__ __forceinline__ void post_columns(const Args &a, int r, int d, Bf16x8 (&h)[4]) {
    const float4 *g = reinterpret_cast<const float4 *>(a.g + r * D + d);
    Bf16x8 br;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float4 x = g[j], y = g[a.rows * (D / 4) + j];
        br.v[4 * j] = bf16(x.x + y.x);
        br.v[4 * j + 1] = bf16(x.y + y.y);
        br.v[4 * j + 2] = bf16(x.z + y.z);
        br.v[4 * j + 3] = bf16(x.w + y.w);
    }
    Bf16x8 ys[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float *m = a.comb + 16 * r + s;
        const float4 w = make_float4(m[0], m[4], m[8], m[12]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float dot = dot4(h[0].v[j], h[1].v[j], h[2].v[j], h[3].v[j], w);
            ys[s].v[j] = bf16(__fmaf_rn(a.post[4 * r + s], float(br.v[j]), dot));
        }
        *reinterpret_cast<Bf16x8 *>(a.xout + (4 * r + s) * D + d) = ys[s];
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) h[s] = ys[s];
}
} // namespace

extern "C" __global__ __launch_bounds__(NT) void prefill_tile_v2(Args a) {
    __shared__ __align__(16) bf16 vals[4][rows_per_tile][KB];
    __shared__ float sq[4][rows_per_tile][2];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    // Consecutive CTAs use the same weight stripe across independent rows.
    const int stripe = blockIdx.y, r0 = blockIdx.x * rows_per_tile;
    for (int i = t; i < rows_per_tile * KB / 8; i += NT) {
        const int row = i / (KB / 8), j = (i % (KB / 8)) * 8;
        const int r = r0 + row, d = stripe * KB + j;
        Bf16x8 h[4]{};
        if (r < a.rows) {
#pragma unroll
            for (int s = 0; s < 4; ++s)
                h[s] = *reinterpret_cast<const Bf16x8 *>(a.x + (4 * r + s) * D + d);
            if (a.g) post_columns(a, r, d, h);
            const float4 pre = reinterpret_cast<const float4 *>(a.pre)[r];
            Bf16x8 collapsed, tap;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                float x0 = h[0].v[c], x1 = h[1].v[c], x2 = h[2].v[c], x3 = h[3].v[c];
                collapsed.v[c] = collapse(x0, x1, x2, x3, pre, c);
                tap.v[c] = bf16(__fmul_rn(__fadd_rn(0.f, ((x0 + x1) + x2) + x3), 0.25f));
            }
            *reinterpret_cast<Bf16x8 *>(a.out + r * D + d) = collapsed;
            if (a.tap) *reinterpret_cast<Bf16x8 *>(a.tap + r * a.ts + d) = tap;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s)
            *reinterpret_cast<Bf16x8 *>(&vals[s][row][j]) = h[s];
    }
    __syncthreads();
    // Share each weight across eight rows. Holding the inputs in registers
    // for three mixes avoids reading and converting each BF16 triply.
    for (int s = 0; s < 4; ++s) {
        const int b = s * (D / KB) + stripe;
        float sums[3]{};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = k * 128 + 4 * lane;
            float4 x[rows_per_tile];
#pragma unroll
            for (int row = 0; row < rows_per_tile; ++row) {
                const bf16 *v = &vals[s][row][j];
                x[row] = make_float4(v[0], v[1], v[2], v[3]);
            }
#pragma unroll
            for (int group = 0; group < 3; ++group) {
                const int m = warp + 8 * group;
                const float4 w = *reinterpret_cast<const float4 *>(a.fn + m * 4 * D + b * KB + j);
                float dots[rows_per_tile];
#pragma unroll
                for (int row = 0; row < rows_per_tile; ++row)
                    dots[row] = dot4(x[row].x, x[row].y, x[row].z, x[row].w, w);
                sums[group] = __fadd_rn(sums[group], reduce_rows(dots, lane));
            }
        }
        const int r = r0 + lane / 4;
        if (!(lane % 4) && r < a.rows) {
#pragma unroll
            for (int group = 0; group < 3; ++group)
                a.part[(r * NB + b) * 32 + warp + 8 * group] = sums[group];
        }
    }
    for (int i = t; i < 4 * rows_per_tile * 64; i += NT) {
        const int row = i / 64 % rows_per_tile, s = i / (64 * rows_per_tile);
        const int j = 2 * (i % 64);
        float x = 0.f, y = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = vals[s][row][k * 128 + j], w = vals[s][row][k * 128 + j + 1];
            x = __fmaf_rn(v, v, x);
            y = __fmaf_rn(w, w, y);
        }
        const float sum = warp_sum(x + y);
        if (!lane) sq[s][row][i / 32 % 2] = sum;
    }
    __syncthreads();
    if (t < 4 * rows_per_tile) {
        const int row = t % rows_per_tile, s = t / rows_per_tile;
        if (r0 + row < a.rows)
            a.part[((r0 + row) * NB + s * (D / KB) + stripe) * 32 + 24] = sq[s][row][0] + sq[s][row][1];
    }
}

extern "C" __global__ __launch_bounds__(NT) void prefill_finish_v2(Args a) {
    const int r = blockIdx.x, t = threadIdx.x;
    __shared__ float warp_sums[8];
    float c[5][4], ss[4]{};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const auto pack = reinterpret_cast<const Bf16x4 *>(a.out + r * D + k * 1024)[t];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c[k][j] = pack.v[j];
            ss[j] = __fmaf_rn(c[k][j], c[k][j], ss[j]);
        }
    }
    float v = warp_sum(((ss[0] + ss[1]) + ss[2]) + ss[3]);
    if (t % 32 == 0) warp_sums[t / 32] = v;
    __syncthreads();
    v = t % 32 < 8 ? warp_sums[t % 32] : 0.f;
    v += __shfl_xor_sync(0xffffffff, v, 4);
    const float rinv = rms(__shfl_sync(0xffffffff, pair_sum(v, 2, 1), 0), D, a.eps);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int d = k * 1024 + t * 4;
        const Bf16x4 nw = *reinterpret_cast<const Bf16x4 *>(a.nw + d);
        Bf16x4 out;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out.v[j] = bf16((c[k][j] * rinv) * float(nw.v[j]));
        *reinterpret_cast<Bf16x4 *>(a.out + r * D + d) = out;
    }
    if (t < 32) coefficients(a, r);
}
