// DeepSeek-V4.1-Flash routed experts (TF_DS_EXPERT_LOADS=1): grouped EXL3 expert GEMV with a faster load path.

// Same bits as grouped_kernel<CB, NT, 4, PF, LO, HI> at any row count; data movement changes (prologue, ring, PDL).

#pragma once
#include "x3gm3.cu"

namespace dsv41_x3ld {

using tf_exl3x::Fmt;
using tf_exl3x::LaneMap;
using tf_exl3::mma16816;

constexpr int W = 4;   // warps a CTA: upstream's default_config, which fixes the K ranges

__device__ __forceinline__ uint4 ldg_v4(const uint32_t* p) { return tf_common::ld_nc(reinterpret_cast<const uint4*>(p)); }

// load_pair's value (ok ? *(const uint32_t*)x : 0), the load pinned where it stands
__device__ __forceinline__ uint32_t ldg_pair(const half* x, bool ok) {
    uint32_t v = 0u;
    if (ok) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(x));
    return v;
}

__device__ __forceinline__ void pdl_wait() { qmm_frag::grid_wait(); }

template <int K2, int NT>
struct Step {
    static constexpr int TW = Fmt<K2>::TW;           // words a tile
    static constexpr int WORDS = NT * TW;            // a warp's k step, contiguous
    static constexpr int NV = (WORDS + 127) / 128;   // 16-byte loads a lane a step
};

// One warp's k tiles [kt0, kt0 + nkt) into acc (warp_tiles' arithmetic, loads PD ahead); all CTA threads call it.
template <int K2, int NT, int PD>
__device__ __forceinline__ void ld_tiles(const uint32_t* __restrict__ T, int NTILES, int kt0, int nkt, int nt0,
                                         const half* __restrict__ X, int K, const int* rows_sh, uint32_t* stage,
                                         int lane, float (&acc)[NT][2][4]) {
    using S = Step<K2, NT>;
    const int g = lane >> 2, t = lane & 3;
    const size_t kstride = (size_t)NTILES * S::TW;
    const uint32_t* tp = T + ((size_t)kt0 * NTILES + nt0) * S::TW;

    uint4 ring[PD][S::NV];
    auto issue_w = [&](int d, int s) {
        const uint32_t* src = tp + (size_t)s * kstride;
#pragma unroll
        for (int v = 0; v < S::NV; ++v) {
            const int off = 128 * v + 4 * lane;
            if (off < S::WORDS) ring[d][v] = ldg_v4(src + off);
        }
    };
#pragma unroll
    for (int d = 0; d < PD; ++d) issue_w(d, d);                 // PD <= nkt (host)

    __syncthreads();                                             // rows_sh
    const int r0 = rows_sh[g], r1 = rows_sh[g + 8];
    const half* x0 = X + (size_t)(r0 < 0 ? 0 : r0) * K + 2 * t;
    const half* x1 = X + (size_t)(r1 < 0 ? 0 : r1) * K + 2 * t;
    uint32_t a_ring[PD][4];
    auto issue_a = [&](int d, int s) {
        const int k = (kt0 + s) * 16;
        a_ring[d][0] = ldg_pair(x0 + k, r0 >= 0);
        a_ring[d][1] = ldg_pair(x1 + k, r1 >= 0);
        a_ring[d][2] = ldg_pair(x0 + k + 8, r0 >= 0);
        a_ring[d][3] = ldg_pair(x1 + k + 8, r1 >= 0);
    };
#pragma unroll
    for (int d = 0; d < PD; ++d) issue_a(d, d);

    const LaneMap<K2> map(lane);
    for (int kb = 0; kb < nkt; kb += PD) {                       // nkt % PD == 0 (host)
#pragma unroll
        for (int d = 0; d < PD; ++d) {
            const int s = kb + d;
            const bool more = s + PD < nkt;
            __syncwarp();                                        // every lane has read step s - 1 back
#pragma unroll
            for (int v = 0; v < S::NV; ++v) {
                const int off = 128 * v + 4 * lane;
                if (off < S::WORDS) *reinterpret_cast<uint4*>(stage + off) = ring[d][v];
            }
            if (more) issue_w(d, s + PD);                        // the slot's registers are free again
            __syncwarp();
            uint32_t a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) a[j] = a_ring[d][j];
            if (more) issue_a(d, s + PD);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                uint32_t f[4];
                dsv41_x3gm::decode_a3<K2>(stage + i * S::TW, map, f);
                // gm3 supplies A for W-transpose. x3ld needs the same values as two B fragments.
                const uint32_t b0[2] = {f[0], f[2]}, b1[2] = {f[1], f[3]};
                mma16816(acc[i][0], a, b0);
                mma16816(acc[i][1], a, b1);
            }
        }
    }
    __syncwarp();                                                // the staging area becomes red[warp] again
}

}  // namespace dsv41_x3ld
