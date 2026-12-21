// Packed FP4 keys, 32 BF16 query heads, 128 dimensions. Each warp retains
// 16 key columns in registers. Two query rows at a time share the operand tile.
// One CTA owns eight rows and two consecutive 64-key top-k tiles.
#include "score_frag.cuh"

namespace {
constexpr int bm = 8, bn = 128;
constexpr int staged_rows = 2;

struct Tile {
    uint4 data[staged_rows * 32][16]; // eight MMA operands per uint4
    float scores[bm][bn];
    alignas(4) u16 weights[bm][32];
};

// Read the packed key directly into the MMA lane layout. Lane 4*h+t
// owns key h's even/odd dimension pairs at 4*t and 4*t+2. The upper
// nibbles give the same four operands 64 dimensions later.
__device__ __forceinline__ void key_fragments(u32 (&b)[8][2][2], const uint8_t *codes,
                                              const uint8_t *scales, int first_key, int lane, int n) {
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int col = first_key + sub * 8 + lane / 4;
        const u32 scale = col < n ? reinterpret_cast<const u32 *>(scales)[col] : 0;
#pragma unroll
        for (int group = 0; group < 2; ++group) {
            const u32 lo = (scale >> (8 * group)) & 255;
            const u32 hi = (scale >> (16 + 8 * group)) & 255;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const size_t word = size_t(col) * 16 + group * 8 + half * 4 + lane % 4;
                const u32 v = col < n ? reinterpret_cast<const u32 *>(codes)[word] : 0;
                b[group * 2][sub][half] = unpack(v, lo);
                b[group * 2 + 1][sub][half] = unpack(v >> 16, lo);
                b[group * 2 + 4][sub][half] = unpack(v >> 4, hi);
                b[group * 2 + 5][sub][half] = unpack(v >> 20, hi);
            }
        }
    }
}

__device__ __forceinline__ void score_row(Tile &s, const u32 (&b)[8][2][2], int r, int query_row,
                                          int key_group, int lane) {
    float total[2][2] = {};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float dot[2][4] = {};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            u32 a[4];
            qmm_frag::ldmatrix4(a,
                                vec(s, query_row * 32 + half * 16 + lane % 16, k * 2 + lane / 16));
#pragma unroll
            for (int g = 0; g < 2; ++g)
                mma(dot[g], a, b[k][g]);
        }
        add_heads(total, dot, s.weights[r] + half * 16 + lane / 4, lane, half);
    }
    if (lane < 4) {
#pragma unroll
        for (int g = 0; g < 2; ++g)
            *reinterpret_cast<float2 *>(&s.scores[r][key_group * 16 + g * 8 + lane * 2]) =
                make_float2(total[g][0], total[g][1]);
    }
}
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
        if (tid < bm * 16)
            reinterpret_cast<u32 *>(s.weights)[tid] =
                weight_row < rows ? reinterpret_cast<const u32 *>(w)[size_t(r0) * 16 + tid] : 0;
        u32 b[8][2][2];
        key_fragments(b, codes, scales, col0 + warp * 16, lane, n);
#pragma unroll 1
        for (int batch = 0; batch < bm / staged_rows; ++batch) {
            __syncthreads(); // All warps have finished with the previous queries.
#pragma unroll
            for (int i = 0; i < staged_rows * 2; ++i) {
                const int h = i * 16 + tid / 16, col8 = tid % 16;
                const int row = r0 + batch * staged_rows + h / 32;
                const size_t qr = size_t(row) * 32 + h % 32;
                stage(s, h, col8,
                      row < rows ? query(reinterpret_cast<const uint4 *>(q)[qr * 16 + col8]) : uint4{});
            }
            __syncthreads();
#pragma unroll 1
            for (int local_row = 0; local_row < staged_rows; ++local_row) {
                const int r = batch * staged_rows + local_row;
                if (__shfl_sync(mask, visible, r) <= col0)
                    continue;
                score_row(s, b, r, local_row, warp, lane);
            }
        }
        __syncthreads();
    }
    const int r = warp;
    if (r0 + r >= rows) return;
    const int64_t limit = __shfl_sync(mask, visible, r);
    const size_t tiles = (size_t(n) + 63) / 64;
#pragma unroll
    for (int sub = 0; sub < bn / 64; ++sub) {
        int64_t best = INT64_MIN;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = sub * 64 + i * 32 + lane, col = col0 + c;
            if (col < n) {
                int64_t v = key(col < limit ? s.scores[r][c] : -INFINITY, col);
                store_score(out + size_t(r0 + r) * n + col, v);
                best = max(best, v);
            }
        }
        if (tmax && col0 + sub * 64 < n) {
#pragma unroll
            for (int d = 16; d; d /= 2)
                best = max(best, __shfl_xor_sync(mask, best, d));
            if (lane == 0)
                tmax[size_t(r0 + r) * tiles + blockIdx.x * (bn / 64) + sub] = best;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void dsv41_index_score_r8(
    const u16 *__restrict__ q, const uint8_t *__restrict__ codes, const uint8_t *__restrict__ scales,
    const u16 *__restrict__ w, const int64_t *__restrict__ vis, int64_t *__restrict__ out,
    int64_t *__restrict__ tmax, int rows, int n) {
    score_tile(q, codes, scales, w, vis, out, tmax, rows, n);
}

extern "C" __global__ __launch_bounds__(256, 2) void dsv41_index_score_r8_u32(
    const u16 *__restrict__ q, const uint8_t *__restrict__ codes, const uint8_t *__restrict__ scales,
    const u16 *__restrict__ w, const int64_t *__restrict__ vis, u32 *__restrict__ out,
    int64_t *__restrict__ tmax, int rows, int n) {
    score_tile(q, codes, scales, w, vis, out, tmax, rows, n);
}
