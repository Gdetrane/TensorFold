// After TensorFold v1.3.7 x3pf.cu. Reuse each decoded EXL3 tile across member rows.
#include "experts_grouped.cuh"

namespace dsv41_x3pf {

using tf_exl3x::decode_tile;
using tf_exl3x::Fmt;
using tf_exl3x::LaneMap;
using tf_exl3x::load_pair;
using tf_exl3x::load_words;
using tf_exl3x::mma16816;

constexpr int W = 4;   // warps a CTA: upstream's default_config, which fixes the K ranges

template <int CB, int K2, int NT, int MTL>
__device__ __forceinline__ void pf_tiles(const uint32_t* __restrict__ T, int NTILES, int kt0, int nkt, int nt0,
                                         const half* const (&x0)[MTL], const half* const (&x1)[MTL],
                                         const bool (&ok0)[MTL], const bool (&ok1)[MTL], int live, int lane,
                                         float (&acc)[MTL][NT][2][4]) {
    constexpr int TW = Fmt<K2>::TW, LW = Fmt<K2>::LW;
    const LaneMap<K2> map(lane);
    const size_t kstride = (size_t)NTILES * TW;
    const uint32_t* tp = T + ((size_t)kt0 * NTILES + nt0) * TW + lane;

    uint32_t nx[NT][LW];                                         // the next k tile's words (one in flight)
    if (nkt > 0)
#pragma unroll
        for (int i = 0; i < NT; ++i) load_words<K2>(nx[i], tp + i * TW, lane);

    for (int it = 0; it < nkt; ++it) {
        uint32_t w[NT][LW];
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int l = 0; l < LW; ++l) w[i][l] = nx[i][l];
        if (it + 1 < nkt)
#pragma unroll
            for (int i = 0; i < NT; ++i) load_words<K2>(nx[i], tp + (size_t)(it + 1) * kstride + i * TW, lane);
        const int k = (kt0 + it) * 16;
        uint32_t a[MTL][4];
#pragma unroll
        for (int mt = 0; mt < MTL; ++mt) {
            const bool on = mt < live;
            a[mt][0] = load_pair(x0[mt] + k, on && ok0[mt]);
            a[mt][1] = load_pair(x1[mt] + k, on && ok1[mt]);
            a[mt][2] = load_pair(x0[mt] + k + 8, on && ok0[mt]);
            a[mt][3] = load_pair(x1[mt] + k + 8, on && ok1[mt]);
        }
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            uint32_t b0[2], b1[2];
            decode_tile<CB, K2>(w[i], map, lane, b0, b1);
#pragma unroll
            for (int mt = 0; mt < MTL; ++mt) {
                if (mt < live) {                                 // CTA-uniform
                    mma16816(acc[mt][i][0], a[mt], b0);
                    mma16816(acc[mt][i][1], a[mt], b1);
                }
            }
        }
    }
}

// Walk r24's compact (place, member group) list. Gate/up folds splits in K order
// into the existing [2, P, N] scratch. Down has a single split.
template <int NT, int MTL, bool FOLD, bool VectorFold = false>
__device__ __forceinline__ void pf_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const int64_t* __restrict__ TP0,
    const int64_t* __restrict__ TP1, const int* __restrict__ K2_0, const int* __restrict__ K2_1,
    const int* __restrict__ uids, const int* __restrict__ ucount, const int* __restrict__ members,
    float* __restrict__ Z, int K, int N, int P, int SK, int maxm, int slots, int nexp, const int* work) {
    const int entry = blockIdx.z % nexp;
    const int u = work[2 * entry];
    if (u >= ucount[0]) return;
    const int mg = work[2 * entry + 1] * gridDim.x + blockIdx.x;
    const int mat = blockIdx.z / nexp;
    const half* X = mat ? X1 : X0;
    const int e = uids[u];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? TP1[e] : TP0[e]);
    const int k2 = mat ? K2_1[e] : K2_0[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4;

    __shared__ int rows_sh[MTL * 16];
    for (int i = threadIdx.x; i < MTL * 16; i += W * 32) {
        const int m = mg * MTL * 16 + i;
        const int code = m < maxm ? members[u * maxm + m] : -1;
        rows_sh[i] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;                                  // members come first: an empty group
    int live = 0;                                                // member tiles with members (a prefix)
#pragma unroll
    for (int mt = 0; mt < MTL; ++mt)
        if (rows_sh[mt * 16] >= 0) live = mt + 1;

    const half* x0[MTL];
    const half* x1[MTL];
    bool ok0[MTL], ok1[MTL];
#pragma unroll
    for (int mt = 0; mt < MTL; ++mt) {
        const int r0 = rows_sh[mt * 16 + g], r1 = rows_sh[mt * 16 + g + 8];
        ok0[mt] = r0 >= 0;
        ok1[mt] = r1 >= 0;
        x0[mt] = X + (size_t)(r0 < 0 ? 0 : r0) * K + 2 * t;
        x1[mt] = X + (size_t)(r1 < 0 ? 0 : r1) * K + 2 * t;
    }

    const int per_split = KT / SK, per_warp = per_split / W;
    const int nt0 = blockIdx.y * NT;

    for (int split = 0; split < (FOLD ? SK : 1); ++split) {
        const int kt0 = split * per_split + warp * per_warp;
        float acc[MTL][NT][2][4];
#pragma unroll
        for (int mt = 0; mt < MTL; ++mt)
#pragma unroll
            for (int i = 0; i < NT; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[mt][i][h][c] = 0.f;

        switch (k2) {
#define PF_CASE(BITS) case BITS: pf_tiles<2, BITS, NT, MTL>(T, NTILES, kt0, per_warp, nt0, x0, x1, ok0, ok1, live, lane, acc); break;
            PF_CASE(2) PF_CASE(3) PF_CASE(4) PF_CASE(5) PF_CASE(6) PF_CASE(7)
            PF_CASE(8) PF_CASE(9) PF_CASE(10) PF_CASE(11) PF_CASE(12)
#undef PF_CASE
            default: __trap();
        }

        // grouped_kernel's reduction, one member tile at a time: the warps' partials added in warp order
        __shared__ __align__(16) float red[W][16][NT * 16];
#pragma unroll
        for (int mt = 0; mt < MTL; ++mt) {
            if (mt >= live) break;                                   // CTA-uniform
#pragma unroll
            for (int i = 0; i < NT; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    red[warp][g][col] = acc[mt][i][h][0];
                    red[warp][g][col + 1] = acc[mt][i][h][1];
                    red[warp][g + 8][col] = acc[mt][i][h][2];
                    red[warp][g + 8][col + 1] = acc[mt][i][h][3];
                }
            __syncthreads();
            if constexpr (VectorFold) {
                // Every output belongs to the same CTA across K splits.
                // Keep its ordered split sum on chip until the final store.
                __shared__ float4 prior[FOLD ? MTL : 1][FOLD ? 16 * NT * 4 : 1];
                for (int vec = threadIdx.x; vec < 16 * NT * 4; vec += W * 32) {
                    const int row = vec / (NT * 4), col = (vec % (NT * 4)) * 4;
                    const int r = rows_sh[mt * 16 + row];
                    if (r < 0) continue;
                    float4 sum = *reinterpret_cast<float4 *>(&red[0][row][col]);
#pragma unroll
                    for (int w = 1; w < W; ++w) {
                        float4 v = *reinterpret_cast<float4 *>(&red[w][row][col]);
                        sum = make_float4(sum.x + v.x, sum.y + v.y, sum.z + v.z, sum.w + v.w);
                    }
                    if constexpr (FOLD) {
                        float4 v = split ? prior[mt][vec] : make_float4(0.f, 0.f, 0.f, 0.f);
                        sum = make_float4(__fadd_rn(v.x, sum.x), __fadd_rn(v.y, sum.y),
                                          __fadd_rn(v.z, sum.z), __fadd_rn(v.w, sum.w));
                        if (split + 1 < SK) {
                            prior[mt][vec] = sum;
                            continue;
                        }
                    }
                    *reinterpret_cast<float4 *>(Z + ((size_t)mat * P + r) * N + nt0 * 16 + col) = sum;
                }
            } else for (int idx = threadIdx.x; idx < 16 * NT * 16; idx += W * 32) {
                const int row = idx / (NT * 16), col = idx % (NT * 16);
                const int r = rows_sh[mt * 16 + row];
                if (r < 0) continue;
                float s = red[0][row][col];
#pragma unroll
                for (int w = 1; w < W; ++w) s += red[w][row][col];
                float* z = Z + ((size_t)mat * P + r) * N + nt0 * 16 + col;
                if constexpr (FOLD) s = __fadd_rn(split ? *z : 0.0f, s);
                *z = s;
            }
            __syncthreads();
        }
    }
}

}  // namespace dsv41_x3pf

// Match the argument lists of grouped_mma_kernel and grouped_rows_kernel in exl3_experts.prompt.
#define PF_ARGS const half* x0, const half* x1, const int64_t* t0, const int64_t* t1, const int* k0, const int* k1, \
    const int* ids, const int* count, const int* members, float* z, int k, int n, int p, int sk
#define PF_LIST int maxm, int slots, int nexp, const int* work
#define PF_PASS x0, x1, t0, t1, k0, k1, ids, count, members, z, k, n, p, sk, maxm, slots, nexp, work
#ifdef DSV41_X3PF_V2
extern "C" __global__ __launch_bounds__(128, 2) void dsv41_x3pf_gu(PF_ARGS, int wk, PF_LIST) {
    dsv41_x3pf::pf_kernel<4, 2, true, true>(PF_PASS);
}
extern "C" __global__ __launch_bounds__(128, 4) void dsv41_x3pf_down(PF_ARGS, PF_LIST) {
    dsv41_x3pf::pf_kernel<4, 2, false, true>(PF_PASS);
}
#else
extern "C" __global__ __launch_bounds__(128) void dsv41_x3pf_gu(PF_ARGS, int wk, PF_LIST) {
    dsv41_x3pf::pf_kernel<4, 2, true>(PF_PASS);
}
extern "C" __global__ __launch_bounds__(128) void dsv41_x3pf_down(PF_ARGS, PF_LIST) {
    dsv41_x3pf::pf_kernel<4, 2, false>(PF_PASS);
}
#endif
#undef PF_PASS
#undef PF_LIST
#undef PF_ARGS
