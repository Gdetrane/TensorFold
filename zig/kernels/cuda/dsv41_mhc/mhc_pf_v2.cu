// One CTA owns eight rows of all four streams for a 512-column stripe. The
// finish kernel only needs the collapsed row and the 40 ordered dot partials.
#include "mhc_tail.cuh"
#include <cuda_fp16.h>

namespace {
constexpr int rows_per_tile = 8;
struct alignas(16) Bf16x8 {
    bf16 v[8];
};
struct alignas(16) F16x8 {
    __half v[8];
};
struct alignas(8) Bf16x4 {
    bf16 v[4];
};
static_assert(sizeof(Bf16x8) == sizeof(uint4) && sizeof(F16x8) == sizeof(uint4) && sizeof(Bf16x4) == sizeof(uint2));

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

template <class Pack, int GMode = 0>
__device__ __forceinline__ void post_columns(const Args &a, int r, int d, Pack (&h)[4]) {
    constexpr int width = sizeof(Pack) / sizeof(bf16);
    Pack br;
    if constexpr (GMode == 1) {
        const Pack *g = reinterpret_cast<const Pack *>(reinterpret_cast<const bf16 *>(a.g) + r * D + d);
        const Pack x = g[0], y = g[a.rows * (D / width)];
#pragma unroll
        for (int j = 0; j < width; ++j)
            br.v[j] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(x.v[j]), __bfloat162float(y.v[j])));
    } else if constexpr (GMode == 2) {
        static_assert(width == 8);
        const F16x8 *g = reinterpret_cast<const F16x8 *>(reinterpret_cast<const __half *>(a.g) + r * D + d);
        const F16x8 x = g[0], y = g[a.rows * (D / 8)];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            br.v[j] = __float2bfloat16_rn(__fmul_rn(__fadd_rn(__half2float(x.v[j]), __half2float(y.v[j])), 16.0f));
    } else {
        const float4 *g = reinterpret_cast<const float4 *>(a.g + r * D + d);
#pragma unroll
        for (int j = 0; j < width / 4; ++j) {
            float4 x = g[j], y = g[a.rows * (D / 4) + j];
            br.v[4 * j] = bf16(x.x + y.x);
            br.v[4 * j + 1] = bf16(x.y + y.y);
            br.v[4 * j + 2] = bf16(x.z + y.z);
            br.v[4 * j + 3] = bf16(x.w + y.w);
        }
    }
    Pack ys[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float *m = a.comb + 16 * r + s;
        const float4 w = make_float4(m[0], m[4], m[8], m[12]);
#pragma unroll
        for (int j = 0; j < width; ++j) {
            const float dot = dot4(h[0].v[j], h[1].v[j], h[2].v[j], h[3].v[j], w);
            ys[s].v[j] = bf16(__fmaf_rn(a.post[4 * r + s], float(br.v[j]), dot));
        }
        *reinterpret_cast<Pack *>(a.xout + (4 * r + s) * D + d) = ys[s];
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) h[s] = ys[s];
}

template <int GMode>
__device__ __forceinline__ void prefill_tile_v2_impl(Args a) {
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
            if (a.g) post_columns<Bf16x8, GMode>(a, r, d, h);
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
} // namespace

extern "C" __global__ __launch_bounds__(NT) void prefill_tile_v2(Args a) {
    prefill_tile_v2_impl<0>(a);
}

extern "C" __global__ __launch_bounds__(NT) void prefill_tile_v2_gbf16(Args a) {
    prefill_tile_v2_impl<1>(a);
}

extern "C" __global__ __launch_bounds__(NT) void prefill_tile_v2_gf16(Args a) {
    prefill_tile_v2_impl<2>(a);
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

#ifdef DSV41_MHC_PF_V4
// The standalone V4 image accepts the original loader and the V2 loader.
#include "mhc_pf.cu"

namespace {
// A CTA keeps eight full rows until it publishes normalized outputs and new
// coefficients. Only one 512-column stripe of the four streams is live.
constexpr int stripes_v4 = D / KB;
struct alignas(16) SiteV4 {
    bf16 vals[4][rows_per_tile][KB];
    float ordered[rows_per_tile][NB][25];
    float halves[4][rows_per_tile][2];
    float norm[rows_per_tile][8];
};
static_assert(sizeof(SiteV4) == 65280);

__device__ __forceinline__ int staged_row_v4(int row, int col) {
    return row ^ ((col / 16) & 7);
}

// Row XOR makes each descending-distance partner the next fixed register.
// At exit lane 4*r contains the same ordered sum as V2's row r.
__device__ __forceinline__ float reduce_swizzled(float (&dots)[rows_per_tile]) {
#pragma unroll
    for (int half = 4; half; half >>= 1)
#pragma unroll
        for (int r = 0; r < half; ++r)
            dots[r] = __fadd_rn(dots[r], __shfl_xor_sync(0xffffffff, dots[r + half], 4 * half));
    return pair_sum(dots[0], 2, 1);
}
} // namespace

extern "C" __global__ __launch_bounds__(512) void prefill_site_v4(Args a) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto& tile = *reinterpret_cast<SiteV4*>(storage);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int first = blockIdx.x * rows_per_tile, row = tid / 64, r = first + row;
    const int j = (tid % 64) * 8;
    const float4 pre = r < a.rows ? reinterpret_cast<const float4*>(a.pre)[r] : float4{};
#if __CUDA_ARCH__ >= 800
    using PostPack = Bf16x8;
    constexpr int cached = 4;
    __shared__ Bf16x8 cache[cached][512];
#else
    using PostPack = Bf16x4;
    constexpr int cached = 0;
#endif
    uint4 registers[stripes_v4 - cached]{};
    auto collapsed = [&](int k) -> Bf16x8 {
#if __CUDA_ARCH__ >= 800
        if (k < cached) return cache[k][tid];
#endif
        return reinterpret_cast<const Bf16x8&>(registers[k - cached]);
    };

#pragma unroll 1
    for (int stripe = 0; stripe < stripes_v4; ++stripe) {
        const int d = stripe * KB + j;
        constexpr int width = sizeof(PostPack) / sizeof(bf16);
        Bf16x8 col{};
#pragma unroll
        for (int offset = 0; offset < 8; offset += width) {
            const int c = j + offset;
            PostPack h[4]{};
            if (r < a.rows) {
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    h[s] = *reinterpret_cast<const PostPack*>(a.x + (4 * r + s) * D + d + offset);
                if (a.g) post_columns(a, r, d + offset, h);
                PostPack tap;
#pragma unroll
                for (int i = 0; i < width; ++i) {
                    float x0 = h[0].v[i], x1 = h[1].v[i], x2 = h[2].v[i], x3 = h[3].v[i];
                    col.v[offset + i] = collapse(x0, x1, x2, x3, pre, i);
                    tap.v[i] = bf16(__fmul_rn(__fadd_rn(0.f, ((x0 + x1) + x2) + x3), 0.25f));
                }
                if (a.tap) *reinterpret_cast<PostPack*>(a.tap + r * a.ts + d + offset) = tap;
            }
#pragma unroll
            for (int s = 0; s < 4; ++s)
                *reinterpret_cast<PostPack*>(&tile.vals[s][staged_row_v4(row, c)][c]) = h[s];
        }
        // Fixed register indices keep each lane's 80 columns out of local memory.
#if __CUDA_ARCH__ >= 800
        if (stripe < cached) cache[stripe][tid] = col;
        else
#endif
        {
#pragma unroll
            for (int k = 1; k < stripes_v4 - cached; ++k) registers[k - 1] = registers[k];
            registers[stripes_v4 - cached - 1] = reinterpret_cast<const uint4&>(col);
        }
        __syncthreads();

#pragma unroll 1
        for (int s = warp / 8; s < 4; s += 2) {
            const int b = s * stripes_v4 + stripe;
            float sums[3]{};
#pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const int c = k * 128 + lane * 4;
                float4 x[rows_per_tile];
#pragma unroll
                for (int i = 0; i < rows_per_tile; ++i) {
                    const bf16* v = &tile.vals[s][i][c];
                    x[i] = make_float4(v[0], v[1], v[2], v[3]);
                }
#pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const int mix = warp % 8 + 8 * g;
                    const float4 w = *reinterpret_cast<const float4*>(a.fn + mix * 4 * D + b * KB + c);
                    float dots[rows_per_tile];
#pragma unroll
                    for (int i = 0; i < rows_per_tile; ++i)
                        dots[i] = dot4(x[i].x, x[i].y, x[i].z, x[i].w, w);
                    sums[g] = __fadd_rn(sums[g], reduce_swizzled(dots));
                }
            }
            if (lane % 4 == 0) {
#pragma unroll
                for (int g = 0; g < 3; ++g)
                    tile.ordered[lane / 4][b][warp % 8 + 8 * g] = sums[g];
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float x = 0.f, y = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = k * 128 + 2 * (tid % 64);
                const bf16* p = &tile.vals[s][staged_row_v4(row, c)][c];
                const float v = p[0], w = p[1];
                x = __fmaf_rn(v, v, x);
                y = __fmaf_rn(w, w, y);
            }
            const float sum = warp_sum(x + y);
            if (lane == 0) tile.halves[s][row][warp % 2] = sum;
        }
        __syncthreads();
        if (warp == 0)
            tile.ordered[lane % 8][(lane / 8) * stripes_v4 + stripe][24] =
                tile.halves[lane / 8][lane % 8][0] + tile.halves[lane / 8][lane % 8][1];
    }

    // One lane owns two adjacent four-column groups. Preserve the V2
    // five-square chains and its exact 32-lane and eight-warp reductions.
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float ss[8]{};
#pragma unroll
        for (int k = half; k < stripes_v4; k += 2)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = collapsed(k).v[i];
                ss[i] = __fmaf_rn(v, v, ss[i]);
            }
        float lo = ((ss[0] + ss[1]) + ss[2]) + ss[3];
        float hi = ((ss[4] + ss[5]) + ss[6]) + ss[7];
#pragma unroll
        for (int off = 8; off; off >>= 1) {
            lo += __shfl_xor_sync(0xffffffff, lo, off);
            hi += __shfl_xor_sync(0xffffffff, hi, off);
        }
        if (lane % 16 == 0) tile.norm[row][half * 4 + (tid % 64) / 16] = lo + hi;
    }
    __syncthreads();
    if (r < a.rows) {
        float v = lane < 8 ? tile.norm[row][lane] : 0.f;
        v += __shfl_xor_sync(0xffffffff, v, 4);
        const float rinv = rms(__shfl_sync(0xffffffff, pair_sum(v, 2, 1), 0), D, a.eps);
#pragma unroll
        for (int k = 0; k < stripes_v4; ++k) {
            const int d = k * KB + j;
            const Bf16x8 nw = *reinterpret_cast<const Bf16x8*>(a.nw + d);
            Bf16x8 out;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                out.v[i] = bf16((float(collapsed(k).v[i]) * rinv) * float(nw.v[i]));
            *reinterpret_cast<Bf16x8*>(a.out + r * D + d) = out;
        }
    }
    if (warp < rows_per_tile && first + warp < a.rows)
        coefficients_from_sum(a, first + warp, tf_common::sum_rn<NB>(NB, [&](int b) {
            return lane < 25 ? tile.ordered[warp][b][lane] : 0.f;
        }));
}
#endif
