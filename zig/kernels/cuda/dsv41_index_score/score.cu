// _index_score_rows, RB=16, BN=64, IH=32, ID=128, PACKED/KEYS/TREE.
// Four warps share a query row; each warp keeps its 16 columns of K in registers
// for all eight pairs of rows. The decoded K tile then lends its shared memory to Q.
#include "score_frag.cuh"

namespace {
constexpr int bm = 16, bn = 64;

struct Tile {
    uint4 data[64][16]; // 64 x 128 MMA operands, eight elements per uint4
    float scores[bm][bn];
    alignas(4) u16 weights[bm][32];
};

} // namespace

template<class Output>
__device__ __forceinline__ void score_tile(
    const u16 *__restrict__ q, const uint8_t *__restrict__ codes, const uint8_t *__restrict__ scales,
    const u16 *__restrict__ w, const int64_t *__restrict__ vis, Output *__restrict__ out,
    int64_t *__restrict__ tmax, int rows, int n) {
    __shared__ Tile s;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int r0 = blockIdx.y * bm, col0 = blockIdx.x * bn;
    const int64_t visible = lane < bm && r0 + lane < rows ? vis[r0 + lane] : 0;
    const bool live = __any_sync(mask, visible > col0);
    if (live) {
        const int weight_row = r0 + tid / 16;
        reinterpret_cast<u32 *>(s.weights)[tid] =
            weight_row < rows ? reinterpret_cast<const u32 *>(w)[size_t(r0) * 16 + tid] : 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = i * 32 + tid / 8, group = tid % 8;
            const size_t j = size_t(col0 + row);
            uint2 code = {};
            u32 scale = 0;
            if (j < n) {
                code = reinterpret_cast<const uint2 *>(codes)[j * 8 + group];
                scale = reinterpret_cast<const u32 *>(scales)[j] >> (group / 4 * 8);
            }
            stage(s, row, group, expand(code, scale & 255));
            stage(s, row, group + 8, expand(make_uint2(code.x >> 4, code.y >> 4), (scale >> 16) & 255));
        }
        __syncthreads();
        u32 b[8][2][2];
#pragma unroll
        for (int k = 0; k < 8; ++k)
#pragma unroll
            for (int g = 0; g < 2; ++g)
                qmm_frag::ldmatrix2(b[k][g],
                                    vec(s, (warp % 4) * 16 + g * 8 + lane % 8, k * 2 + (lane / 8) % 2));
#pragma unroll 1
        for (int pair = 0; pair < bm / 2; ++pair) {
            __syncthreads(); // All B fragments (or the preceding pair's Q) have been read.
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int h = i * 16 + tid / 16, col8 = tid % 16;
                const int row = r0 + pair * 2 + h / 32;
                const size_t qr = size_t(row) * 32 + h % 32;
                stage(s, h, col8,
                      row < rows ? query(reinterpret_cast<const uint4 *>(q)[qr * 16 + col8]) : uint4{});
            }
            __syncthreads();
            const int r = pair * 2 + warp / 4;
            if (__shfl_sync(mask, visible, r) <= col0)
                continue;
            float total[2][2] = {};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float dot[2][4] = {};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    u32 a[4];
                    qmm_frag::ldmatrix4(a,
                                        vec(s, (warp / 4) * 32 + half * 16 + lane % 16, k * 2 + lane / 16));
#pragma unroll
                    for (int g = 0; g < 2; ++g)
                        mma(dot[g], a, b[k][g]);
                }
                add_heads(total, dot, s.weights[r] + half * 16 + lane / 4, lane, half);
            }
            if (lane < 4) {
#pragma unroll
                for (int g = 0; g < 2; ++g)
                    *reinterpret_cast<float2 *>(&s.scores[r][(warp % 4) * 16 + g * 8 + lane * 2]) =
                        make_float2(total[g][0], total[g][1]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int irow = 0; irow < 2; ++irow) {
        const int r = warp + irow * 8;
        if (r0 + r >= rows)
            continue;
        const int64_t limit = __shfl_sync(mask, visible, r);
        int64_t best = INT64_MIN;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = i * 32 + lane, col = col0 + c;
            if (col < n) {
                int64_t v = key(col < limit ? s.scores[r][c] : -INFINITY, col);
                store_score(out + size_t(r0 + r) * n + col, v);
                best = max(best, v);
            }
        }
        if (tmax) {
#pragma unroll
            for (int d = 16; d; d /= 2)
                best = max(best, __shfl_xor_sync(mask, best, d));
            if (lane == 0)
                tmax[size_t(r0 + r) * gridDim.x + blockIdx.x] = best;
        }
    }
}

#ifndef TF_DS_EMBED_SCORE_U32
extern "C" __global__ __launch_bounds__(256, 2) void dsv41_index_score(
    const u16 *__restrict__ q, const uint8_t *__restrict__ codes, const uint8_t *__restrict__ scales,
    const u16 *__restrict__ w, const int64_t *__restrict__ vis, int64_t *__restrict__ out,
    int64_t *__restrict__ tmax, int rows, int n) {
    score_tile(q, codes, scales, w, vis, out, tmax, rows, n);
}
#endif

extern "C" __global__ __launch_bounds__(256, 2) void dsv41_index_score_u32(
    const u16 *__restrict__ q, const uint8_t *__restrict__ codes, const uint8_t *__restrict__ scales,
    const u16 *__restrict__ w, const int64_t *__restrict__ vis, u32 *__restrict__ out,
    int64_t *__restrict__ tmax, int rows, int n) {
    score_tile(q, codes, scales, w, vis, out, tmax, rows, n);
}
