// _index_score_rows, RB=16, BN=64, IH=32, ID=128, PACKED/KEYS/TREE.
// Four warps share a query row; each warp keeps its 16 columns of K in registers
// for all eight pairs of rows. The decoded K tile then lends its shared memory to Q.
#include "../qmm_frag.cuh"

namespace {
using u16 = uint16_t;
using u32 = uint32_t;
constexpr unsigned mask = 0xffffffffu;
constexpr int bm = 16, bn = 64;

struct Tile {
    uint4 data[64][16]; // 64 x 128 MMA operands, eight elements per uint4
    float scores[bm][bn];
    alignas(4) u16 weights[bm][32];
};

__device__ __forceinline__ uint4 *vec(Tile &s, int row, int col8) { return &s.data[row][col8 ^ (row & 7)]; }

// The pinned Triton dot operand has kWidth=4. In each 32-D group the first
// k16 MMA consumes pairs 0,2,...,14 and the second consumes 1,3,...,15.
// This permutation matters at FP32 rounding boundaries, even for FP4 inputs.
__device__ __forceinline__ void stage(Tile &s, int row, int group, uint4 v) {
    const int base = (group & ~3) + (group % 4) / 2;
    reinterpret_cast<uint2 *>(vec(s, row, base))[group % 2] = make_uint2(v.x, v.z);
    reinterpret_cast<uint2 *>(vec(s, row, base + 2))[group % 2] = make_uint2(v.y, v.w);
}

#if __CUDA_ARCH__ < 800
__device__ __forceinline__ u32 half_pair(float a, float b) {
    return __half_as_ushort(__float2half_rn(a)) | (u32(__half_as_ushort(__float2half_rn(b))) << 16);
}
#endif

__device__ __forceinline__ uint4 query(uint4 v) {
#if __CUDA_ARCH__ < 800
    auto convert = [](u32 p) {
        return half_pair(__uint_as_float(p << 16), __uint_as_float(p & 0xffff0000u));
    };
    return make_uint4(convert(v.x), convert(v.y), convert(v.z), convert(v.w));
#else
    return v;
#endif
}

// Two adjacent codes from the SAME half of the 128-dimensional key, little endian.
// Reconstruct the E2M1 magnitude bytes (.0, .5, 1, 1.5, 2, 3, 4, 6) by PRMT.
__device__ __forceinline__ u32 unpack(u32 codes, u32 sb) {
    u32 select = (codes & 7) | ((codes >> 4) & 0x70);
    u32 lo = __byte_perm(0xc0800000u, 0xc0804000u, select);
    u32 hi = __byte_perm(0x3f3f3f00u, 0x40404040u, select);
    u32 v = __byte_perm(lo, hi, 0x5140) | ((codes & 8) << 12) | ((codes & 0x800) << 20);
#if __CUDA_ARCH__ >= 800
    const u32 scale = (sb << 7) | (sb << 23);
    asm("mul.rn.bf16x2 %0,%0,%1;" : "+r"(v) : "r"(scale));
    return v;
#else
    float scale = __uint_as_float(sb << 23);
    return half_pair(__uint_as_float(v << 16) * scale, __uint_as_float(v & 0xffff0000u) * scale);
#endif
}

__device__ __forceinline__ uint4 expand(uint2 codes, unsigned scale) {
    return make_uint4(unpack(codes.x, scale), unpack(codes.x >> 16, scale), unpack(codes.y, scale),
                      unpack(codes.y >> 16, scale));
}

__device__ __forceinline__ void mma(float (&d)[4], const u32 (&a)[4], const u32 (&b)[2]) {
#if __CUDA_ARCH__ >= 800
    qmm_frag::mma(d, a, b[0], b[1]);
#else
#pragma unroll
    for (int i = 0; i < 2; ++i)
        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[2 * i]), "r"(a[2 * i + 1]), "r"(b[i]));
#endif
}

__device__ __forceinline__ float fp(u16 b) { return __uint_as_float(u32(b) << 16); }

__device__ __forceinline__ int64_t key(float score, int col) {
    u32 bits = score == 0.f ? 0u : __float_as_uint(score);
    if (bits >> 31)
        bits ^= 0x7fffffffu;
    return int64_t((uint64_t(bits) << 32) | ~u32(col));
}
} // namespace

extern "C" __global__ __launch_bounds__(256, 2) void dsv41_index_score(
    const u16 *__restrict__ q, const uint8_t *__restrict__ codes, const uint8_t *__restrict__ scales,
    const u16 *__restrict__ w, const int64_t *__restrict__ vis, int64_t *__restrict__ out,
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
                const u16 *weights = s.weights[r] + half * 16 + lane / 4;
                const float w0 = fp(weights[0]), w8 = fp(weights[8]);
#pragma unroll
                for (int g = 0; g < 2; ++g)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        // Pinned AOT: h+8 rounds at FMUL, then h enters the FFMA.
                        float x = fmaf(fmaxf(0.f, dot[g][j]), w0, __fmul_rn(fmaxf(0.f, dot[g][j + 2]), w8));
#pragma unroll
                        for (int d = 16; d >= 4; d /= 2)
                            x += __shfl_xor_sync(mask, x, d);
                        total[g][j] = half == 0 ? x : total[g][j] + x;
                    }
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
                out[size_t(r0 + r) * n + col] = v;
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
