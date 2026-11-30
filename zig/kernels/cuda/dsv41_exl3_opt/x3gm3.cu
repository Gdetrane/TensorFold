// TensorFold v1.3.7 x3gm3 LEAN trellis fragments and static-stride claim-ahead for r23b member lists.

#pragma once
#include "experts_grouped.cuh"

namespace dsv41_x3gm {
using tf_exl3::CB_MUL1;
using tf_exl3::decode2;
using tf_exl3x::Fmt;
using tf_exl3x::LaneMap;

// decode_a's A fragment (same states), read from 32 bits when a run's highest window ends within them
template <int K2>
__device__ __forceinline__ void decode_a3(const uint32_t* tile, const LaneMap<K2>& m, uint32_t (&a)[4]) {
    constexpr int GV = Fmt<K2>::GV, NG = Fmt<K2>::NG, SPAN = Fmt<K2>::off(0) + 16;
    uint32_t st[8];
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const uint32_t whi = tile[m.hi[g]], wlo = tile[m.lo[g]];
        if constexpr (SPAN <= 32) {
            const uint32_t mm = __funnelshift_r(whi, wlo, m.sh[g]); // low 32 bits of (wlo:whi) >> sh, sh 0..31
#pragma unroll
            for (int j = 0; j < GV; ++j)
                st[g * GV + j] = (mm >> Fmt<K2>::off(j)) & 0xffffu;
        } else {
            const uint64_t mm = ((((uint64_t)wlo) << 32) | whi) >> m.sh[g];
#pragma unroll
            for (int j = 0; j < GV; ++j)
                st[g * GV + j] = (uint32_t)(mm >> Fmt<K2>::off(j)) & 0xffffu;
        }
    }
    a[0] = decode2<CB_MUL1>(st[0], st[1]);
    a[1] = decode2<CB_MUL1>(st[4], st[5]);
    a[2] = decode2<CB_MUL1>(st[2], st[3]);
    a[3] = decode2<CB_MUL1>(st[6], st[7]);
}

// Static-stride variant of gm3's claim-ahead loop. Decode prep already supplies places
// and ordered member codes. Fetch next's routing metadata before doing this item's MMAs.
struct Item {
    int place, expert, column, split, mat, first, member;
};
__device__ __forceinline__ int read_route(const int* p) {
    int v;
    asm volatile("ld.global.relaxed.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ Item claim(int id, int places, int columns, int splits, int maxm, const int* ids,
                                      const int* members) {
    Item w;
    w.place = id % places;
    id /= places;
    w.column = id % columns;
    id /= columns;
    const int tiles = (maxm + 15) / 16;
    const int member_tile = id % tiles;
    id /= tiles;
    w.split = id % splits;
    w.mat = id / splits;
    w.expert = read_route(ids + w.place);
    const int base = w.place * maxm + 16 * member_tile;
    w.first = read_route(members + base);
    w.member =
        threadIdx.x < 16 && 16 * member_tile + threadIdx.x < maxm ? read_route(members + base + threadIdx.x) : -1;
    return w;
}
} // namespace dsv41_x3gm
