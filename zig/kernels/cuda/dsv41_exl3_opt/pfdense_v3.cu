// Bundle the original projections and selector so either flag works independently.
#include "pfdense_topk.cu"

namespace dsv41_pfd {
// MUL1 maps the two 16-bit states to an FP16 pair. Pack both sums with one PRMT.
__device__ __forceinline__ uint32_t v3_pair(uint32_t s, uint32_t t) {
    constexpr uint32_t mul = 0x83dcd12du;
    const uint32_t x = __dp4a((s & 0xffffu) * mul, 0x01010101u, 0x6400u);
    const uint32_t y = __dp4a((t & 0xffffu) * mul, 0x01010101u, 0x6400u);
    const uint32_t h = __byte_perm(x, y, 0x5410);
    const half2 v = __hfma2(*reinterpret_cast<const half2*>(&h), __half2half2(__ushort_as_half(0x1eee)),
                            __half2half2(__ushort_as_half(0xc931)));
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Each tile in a 5-bit lanes group contributes five big-endian bytes per lane.
// First/last cover its two overlapping 32-bit windows. Borrow only the final
// two bytes of the preceding lane, including the wrap within this tile.
__device__ __forceinline__ uint4 v3_frag(const uint32_t* words, int tile, int lane) {
    const unsigned within = unsigned(tile); // one complete 16-tile pack group per stage
    const unsigned w = within * 5 / 4, shift = (within & 3) * 8;
    const uint32_t* p = words + lane;
    const uint32_t hi = p[w * 32];
    const uint32_t lo = p[(w + 1) * 32];
    const uint32_t first = __funnelshift_l(lo, hi, shift);
    const uint32_t last = __funnelshift_lc(lo, hi, shift + 8);
    const uint32_t prev = __shfl_sync(0xffffffffu, last, (lane + 31) & 31);
    const uint32_t prefix = __byte_perm(first, prev, 0x5432);
    return make_uint4(v3_pair(prefix >> 11, prefix >> 6), v3_pair(prefix >> 1, first >> 12),
                      v3_pair(first >> 7, first >> 2), v3_pair(last >> 5, last));
}

// One warp owns the full M extent of an n16, so it can feed B straight to MMA.
// Double-buffer K32 groups. The current MMA chain covers the latency of the
// next coalesced packed-weight load; only its four-word transpose uses shared memory.
template <int BM>
__device__ __forceinline__ void v3_kernel(const Args& a) {
    using C = Cfg<BM, 1, 8, 2, 2>;
    using L = Lay<10, C>;
    static_assert((BM == 64 || BM == 128) && L::RING <= L::EPI && L::EPI == BM * 256);
    extern __shared__ __align__(128) unsigned char smem[];
    const unsigned tid = threadIdx.x & 255, warp = tid >> 5, lane = tid & 31;
    const unsigned nm = (a.M + BM - 1) / BM, nb = unsigned(a.N) / 128;
    const unsigned group = a.group, per = group * nb, pid = blockIdx.x;
    const unsigned first = pid / per * group, rows = min(nm - first, group);
    const int m0 = (first + pid % per % rows) * BM, pn = pid % per / rows;

    const half* x = static_cast<const half*>(a.xh);
    const uint32_t* weights = a.T + pn * a.stride_nb;
    const unsigned stages = (unsigned(a.K) / 128) * 4;
    auto copy_a = [&](unsigned s, unsigned slot) {
        half* base = reinterpret_cast<half*>(smem + slot * L::STAGE);
#pragma unroll
        for (unsigned i = 0; i < BM / 64; ++i) {
            const unsigned r = tid / 4 + 64 * i, c = tid % 4;
            const unsigned row = m0 + r;
            const bool valid = row < unsigned(a.M);
            const half* src = x + size_t(valid ? row : 0) * a.K + c * 8;
            cp_async16(base + r * 32 + swz<4>(r, c) * 8, src + s * 32, valid);
        }
        cp_commit();
    };
    auto fetch_w = [&](unsigned s) {
        return *reinterpret_cast<const uint4*>(weights + (2 * s + tid / 80) * a.stride_k + (tid % 80) * 4);
    };
    // Convert [chunk][lane][word] to [chunk][word][lane]. Both the stores
    // and the subsequent scalar loads use all 32 banks.
    auto publish_w = [&](uint4 data, unsigned slot) {
        auto* w = reinterpret_cast<uint32_t*>(smem + slot * L::STAGE + L::A_BYTES);
        uint32_t* dst = w + (tid / 32) * 128 + tid % 32;
        dst[0] = data.x;
        dst[32] = data.y;
        dst[64] = data.z;
        dst[96] = data.w;
    };

    float acc[C::MT][2][4] = {};
    copy_a(0, 0);
    if (tid < 160) publish_w(fetch_w(0), 0);
#pragma unroll 2
    for (unsigned s = 0; s < stages; ++s) {
        cp_wait<0>();
        bar_sync();
        uint4 next;
        const bool load_next = s + 1 < stages && tid < 160;
        if (s + 1 < stages) copy_a(s + 1, (s + 1) & 1);
        if (load_next) next = fetch_w(s + 1);
        const half* A = reinterpret_cast<const half*>(smem + (s & 1) * L::STAGE);
        const uint32_t* W = reinterpret_cast<const uint32_t*>(A + BM * 32);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const uint4 bb = v3_frag(W, kk * 8 + warp, lane);
            const uint32_t b0[2] = {bb.x, bb.y}, b1[2] = {bb.z, bb.w};
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) {
                const int r = mt * 16 + (lane & 15);
                uint32_t af[4];
                ldmatrix4(af, A + r * 32 + swz<4>(r, 2 * kk + (lane >> 4)) * 8);
                mma16816(acc[mt][0], af, b0);
                mma16816(acc[mt][1], af, b1);
            }
        }
        if (load_next) publish_w(next, (s + 1) & 1);
    }
    bar_sync();
    constexpr int MT = C::MT, NT = C::NT;
    const int M = a.M, wm = 0, wn = warp, g = lane >> 2, t = lane & 3;
#include "pfdense_epilogue.cuh"
}
} // namespace dsv41_pfd

extern "C" __global__ __launch_bounds__(256, 3)
void dsv41_pfdense_v3_m64_k10(Args a) { v3_kernel<64>(a); }

extern "C" __global__ __launch_bounds__(256, 2)
void dsv41_pfdense_v3_m128_k10(Args a) { v3_kernel<128>(a); }
