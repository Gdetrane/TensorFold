// pfdense: prefill's dense EXL3 GEMM with the trellis decoded inside it, bit-exact to unpack + Triton's _gemm epilogue

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include "exl3_decode.cuh"
#include "pfdense_args.h"

namespace dsv41_pfd {

using namespace tf_exl3;

// -- configurations: all give the same bits (one fp32 mma.m16n8k16 chain per output, k16 slices ascending from +0) ---
template <int BM_, int WM_, int WN_, int KS_, int NST_>
struct Cfg {
    static constexpr int BM = BM_, WM = WM_, WN = WN_, KS = KS_, NST = NST_;
    static constexpr int NW = WM * WN, THREADS = NW * 32;
    static constexpr int MT = BM / (WM * 16);             // m16 tiles a warp
    static constexpr int NT = 8 / WN;                     // n16 tiles (one trellis tile each) a warp
    static constexpr int CPR = 2 * KS, LDA = 16 * KS;     // 16-byte chunks / halves of a stage's xh row
    static constexpr int EPR = BM / 2;                    // half the block's rows per epilogue round
    static_assert(BM % (WM * 16) == 0 && MT >= 1 && 8 % WN == 0, "warp grid");
    static_assert(KS == 2 || KS == 4 || KS == 8, "k steps a stage");
    static_assert((KS * 8) % NW == 0, "a stage's tiles split evenly over the warps");
    static_assert(NST >= 2, "stages");
};

template <int K2, class C>
struct Lay {
    static constexpr int TW = 4 * K2;                      // words of a tile
    static constexpr int A_BYTES = C::BM * C::LDA * 2;
    static constexpr int W_BYTES = C::KS * 8 * TW * 4;     // 128 K2 bytes a k step
    static constexpr int STAGE = A_BYTES + W_BYTES;
    static constexpr int RING = C::NST * STAGE;
    static constexpr int BBUF = C::KS * 8 * 32 * 16;       // decoded B fragments of a stage: 512 B a tile
    static constexpr int MAIN = RING + 2 * BBUF;
    static constexpr int EPI = C::EPR * 128 * 2 * 2;       // top and rest, bf16 [EPR][128] each
    static constexpr int SMEM = MAIN > EPI ? MAIN : EPI;
    static constexpr int TPW = C::KS * 8 / C::NW;          // tiles a warp decodes a stage
    static constexpr int MINB = 2 * (SMEM + 1024) <= 102400 ? 2 : 1;
    static_assert(A_BYTES % 16 == 0 && STAGE % 16 == 0, "16-byte stages");
};

using Tile = Cfg<128, 2, 4, 2, 3>;  // upstream cfg 0
using Narrow = Cfg<64, 1, 8, 4, 2>;
using Wide = Cfg<128, 1, 8, 2, 3>;

// -- small device helpers -----------------------------------------------------------------------------------------
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool ok) { tf_common::cp16z(smem, gmem, ok); }
using tf_common::cp_commit;
using tf_common::cp_wait;
__device__ __forceinline__ void bar_sync() { asm volatile("bar.sync 0;\n" ::: "memory"); }
using qmm_frag::ldmatrix4;
// mma.m16n8k16, bf16 inputs, fp32 accumulators (the epilogue's Hadamard chain): d += a @ b
__device__ __forceinline__ void mma16816_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) { qmm_frag::mma_v(d, a, b); }

// chunk c of row r of a stage's xh rows (CPR chunks a row): an ldmatrix phase's 8 rows in 8 bank groups
template <int CPR>
__device__ __forceinline__ int swz(int r, int c) {
    if constexpr (CPR == 4) return c ^ ((r >> 1) & 3);
    else return c ^ (r & 7);
}
// the epilogue's [rows][128] bf16 planes: 16 chunks a row, the low 3 bits XORed with the row
__device__ __forceinline__ int esw(int r, int c) { return c ^ (r & 7); }

// Decode one staged trellis tile directly into its two n8 B fragments.
template <int K2>
__device__ __forceinline__ uint4 frag_strips(const uint32_t* tile, int lane) {
    uint32_t w[lane_words<K2>()];
    load_lane_words<K2>(tile, lane, w);
    uint32_t b0[2], b1[2];
    decode_lane<K2, CB_MUL1>(w, lane, b0, b1);
    return make_uint4(b0[0], b0[1], b1[0], b1[1]);
}

// dense3::pack interleaves 4-word chunks from the 32 lanes. Each lane owns
// 4*K2 consecutive bits per tile in a group of 8 or 16 tiles. WK only
// partitions groups among decode warps; it never enters the packing address.
template <int K2>
__device__ __forceinline__ uint4 frag_lanes(const uint32_t* stage, int ti, int lane) {
    constexpr int bits = 4 * K2, tiles = K2 == 16 ? 8 : 16;
    const uint32_t* group = stage + (ti / tiles) * tiles * bits + 4 * lane;
    const int bit = (ti % tiles) * bits;
    auto word = [&](int w) { return group[(w / 4) * 128 + w % 4]; };
    // At these widths a tile's lane bits span at most two words, even at an
    // unaligned start. The last tile reads only words inside its group.
    static_assert(K2 == 6 || K2 == 8 || K2 == 10 || K2 == 12 || K2 == 16);
    const uint64_t pair = (uint64_t(word(bit / 32)) << 32) | word((bit + bits - 1) / 32);
    const uint64_t own = (pair << (bit % 32)) >> (64 - bits);
    // Window [end-16, end) reaches into the preceding lane of this same
    // tile for its first values. Lane zero wraps to lane 31, as in dense3::unpack.
    const uint32_t prev = __shfl_sync(0xffffffffu, uint32_t(own), (lane + 31) & 31);
    uint32_t s[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int end = (v + 1) * (K2 / 2);
        uint32_t window = uint32_t(own >> (bits - end));
        if (end < 16) window |= prev << end;
        s[v] = window & 0xffffu;
    }
    return make_uint4(decode2<CB_MUL1>(s[0], s[1]), decode2<CB_MUL1>(s[2], s[3]),
                      decode2<CB_MUL1>(s[4], s[5]), decode2<CB_MUL1>(s[6], s[7]));
}

template <int K2, class C, bool Lanes>
__device__ __forceinline__ void decode_stage(const uint32_t* W, uint4* D, int warp, int lane) {
    using L = Lay<K2, C>;
#pragma unroll
    for (int i = 0; i < L::TPW; ++i) {
        const int ti = warp * L::TPW + i;
        if constexpr (Lanes) {
            static_assert(C::KS % (K2 == 16 ? 1 : 2) == 0, "stage contains complete pack groups");
            D[ti * 32 + lane] = frag_lanes<K2>(W, ti, lane);
        } else {
            D[ti * 32 + lane] = frag_strips<K2>(W + ti * L::TW, lane);
        }
    }
}

// H's B fragment, k16 step kb, n8 tile nb (H[k][n] = (-1)^popc(k & n), bf16 +-1); P: this lane's pair at kb = nb = 0
__device__ __forceinline__ uint32_t had_base(int lane) {
    const int g = lane >> 2, t = lane & 3;
    const uint32_t lo = (__popc((2 * t) & g) & 1) ? 0xBF80u : 0x3F80u;
    const uint32_t hi = (__popc((2 * t + 1) & g) & 1) ? 0xBF80u : 0x3F80u;
    return lo | (hi << 16);
}
__device__ __forceinline__ void had_frag(uint32_t P, int kb, int nb, uint32_t (&b)[2]) {
    const uint32_t s = (__popc(kb & (nb >> 1)) & 1) ? 0x80008000u : 0u;
    b[0] = P ^ s;
    b[1] = b[0] ^ ((nb & 1) ? 0x80008000u : 0u);
}

// the finished pair of outputs (columns col, col + 1 of one row): Triton's y * SCALE * svh (+ bias as one fma)
__device__ __forceinline__ void store2(const Args& a, long long row, int col, float y0, float y1) {
    const half2 sv = *reinterpret_cast<const half2*>(static_cast<const half*>(a.svh) + col);
    const float s0 = __low2float(sv), s1 = __high2float(sv);
    float v0 = __fmul_rn(y0, HAD_SCALE), v1 = __fmul_rn(y1, HAD_SCALE);
    if (a.bias != nullptr) {
        const half2 bb = *reinterpret_cast<const half2*>(static_cast<const half*>(a.bias) + col);
        v0 = __fmaf_rn(v0, s0, __low2float(bb));
        v1 = __fmaf_rn(v1, s1, __high2float(bb));
    } else {
        v0 = __fmul_rn(v0, s0);
        v1 = __fmul_rn(v1, s1);
    }
    const long long at = row * a.o_stride + col;
    if (a.out_type == OUT_F32) {
        *reinterpret_cast<float2*>(static_cast<float*>(a.out) + at) = make_float2(v0, v1);
    } else if (a.out_type == OUT_BF16) {
        *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(a.out) + at) = __floats2bfloat162_rn(v0, v1);
    } else {
        *reinterpret_cast<half2*>(static_cast<half*>(a.out) + at) = __floats2half2_rn(v0, v1);
    }
}

// -- the kernel -----------------------------------------------------------------------------------------------------
template <int K2, class C, bool Lanes, bool Direct = false>
__device__ __forceinline__ void pfd_kernel(const Args a) {
    using L = Lay<K2, C>;
    constexpr int BM = C::BM, KS = C::KS, NST = C::NST, CPR = C::CPR, LDA = C::LDA, MT = C::MT, NT = C::NT;
    constexpr int TW = L::TW;
    extern __shared__ __align__(128) unsigned char smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wm = warp / C::WN, wn = warp % C::WN;
    const int g = lane >> 2, t = lane & 3;
    const int M = a.M, K = a.K, NB = a.N >> 7, S = K / (16 * KS);

    // Triton _gemm's raster: GROUP row tiles a column sweep
    const int pid = blockIdx.x, nm = (M + BM - 1) / BM;
    const int per = a.group * NB, first = (pid / per) * a.group;
    const int rows = min(nm - first, a.group);
    const int pm = first + (pid % per) % rows, pn = (pid % per) / rows;
    const int m0 = pm * BM;
    const uint32_t* Tb = a.T + (size_t)pn * a.stride_nb;
    const half* xh = static_cast<const half*>(a.xh);
    unsigned char* bdec = smem + L::RING;

    // stage s's xh rows into ring slot s % NST (rows >= M: zero-filled, never stored)
    auto load_a = [&](int s) {
        half* A = reinterpret_cast<half*>(smem + (s % NST) * L::STAGE);
        const int k0 = s * KS * 16;
        for (int i = threadIdx.x; i < BM * CPR; i += C::THREADS) {
            const int r = i / CPR, c = i % CPR;
            const bool ok = m0 + r < M;
            cp_async16(A + r * LDA + swz<CPR>(r, c) * 8, xh + (size_t)(ok ? m0 + r : 0) * K + k0 + c * 8, ok);
        }
    };
    // stage s's words (KS k steps x 8 tiles, as stored) into ring slot `slot`
    auto load_w = [&](int s, int slot) {
        uint32_t* W = reinterpret_cast<uint32_t*>(smem + slot * L::STAGE + L::A_BYTES);
        for (int i = threadIdx.x; i < KS * 8 * K2; i += C::THREADS) {
            const int kk = i / (8 * K2), q = i % (8 * K2);
            cp_async16(W + kk * 8 * TW + q * 4, Tb + (size_t)(s * KS + kk) * a.stride_k + q * 4, true);
        }
    };
    auto words_of = [&](int slot) {
        return reinterpret_cast<const uint32_t*>(smem + slot * L::STAGE + L::A_BYTES);
    };
    auto bbuf = [&](int b) { return reinterpret_cast<uint4*>(bdec + b * L::BBUF); };

    float acc[MT][2 * NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 2 * NT; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    // prologue: W(0) in slot NST - 1 (free until iteration 0 refills it), then groups G_s = {A(s), W(s + 1)}
    if constexpr (!Direct) {
        load_w(0, NST - 1);
        cp_commit();
    }
#pragma unroll
    for (int s = 0; s < NST - 1; ++s) {
        if (s < S) load_a(s);
        if constexpr (Direct) {
            if (s < S) load_w(s, s);
        } else if (s + 1 < S) load_w(s + 1, s);
        cp_commit();
    }
    if constexpr (!Direct) {
        cp_wait<NST - 1>();
        bar_sync();
        decode_stage<K2, C, Lanes>(words_of(NST - 1), bbuf(0), warp, lane);
    }

#pragma unroll 1
    for (int s = 0; s < S; ++s) {
        cp_wait<NST - 2>();                                  // G_s landed: A(s), W(s + 1)
        bar_sync();                                          // ... for every thread; B(s) decoded; iteration s - 1 done
        {
            const int f = s + NST - 1;                       // refill the slot iteration s - 1 used
            if (f < S) load_a(f);
            if constexpr (Direct) {
                if (f < S) load_w(f, f % NST);
            } else if (f + 1 < S) load_w(f + 1, f % NST);
            cp_commit();
        }
        if constexpr (!Direct)
            if (s + 1 < S) decode_stage<K2, C, Lanes>(words_of(s % NST), bbuf((s + 1) & 1), warp, lane);
        const half* A = reinterpret_cast<const half*>(smem + (s % NST) * L::STAGE);
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            uint32_t af[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r = (wm * MT + mt) * 16 + (lane & 15);
                ldmatrix4(af[mt], A + r * LDA + swz<CPR>(r, 2 * kk + (lane >> 4)) * 8);
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int ti = kk * 8 + wn * NT + nt;
                uint4 bb;
                if constexpr (Direct) {
                    // This warp owns the full M extent of one n16, so no
                    // other warp needs its decoded B fragment.
                    static_assert(Lanes && C::WM == 1 && C::WN == 8);
                    bb = frag_lanes<K2>(words_of(s % NST), ti, lane);
                } else bb = bbuf(s & 1)[ti * 32 + lane];
                const uint32_t b0[2] = {bb.x, bb.y}, b1[2] = {bb.z, bb.w};
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma16816(acc[mt][2 * nt], af[mt], b0);
                    mma16816(acc[mt][2 * nt + 1], af[mt], b1);
                }
            }
        }
    }
    cp_wait<0>();
    bar_sync();                                              // the ring and the B buffers become the epilogue's planes

    // Each warp row publishes half its accumulator tiles per round. Divide the
    // n8 Hadamard outputs among the warps assigned to each published m16.
    constexpr int round_tiles = MT / 2;
    static_assert(MT % 2 == 0 && C::WN % round_tiles == 0);
    constexpr int parts = C::WN / round_tiles, n8 = 16 / parts;
    __nv_bfloat16* Et = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* Er = Et + C::EPR * 128;
#pragma unroll
    for (int round = 0; round < 2; ++round) {
#pragma unroll
        for (int mt = 0; mt < round_tiles; ++mt)
#pragma unroll
            for (int j = 0; j < 2 * NT; ++j) {
                const int col = 16 * (wn * NT + (j >> 1)) + 8 * (j & 1) + 2 * t;
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const float* c = &acc[round * round_tiles + mt][j][2 * hh];
                    const __nv_bfloat162 top = __floats2bfloat162_rn(c[0], c[1]);
                    const __nv_bfloat162 rest = __floats2bfloat162_rn(__fsub_rn(c[0], __low2float(top)),
                                                                      __fsub_rn(c[1], __high2float(top)));
                    const int row = (wm * round_tiles + mt) * 16 + g + 8 * hh;
                    const int at = row * 128 + esw(row, col >> 3) * 8 + (col & 7);
                    *reinterpret_cast<__nv_bfloat162*>(Et + at) = top;
                    *reinterpret_cast<__nv_bfloat162*>(Er + at) = rest;
                }
            }
        bar_sync();
        const uint32_t P = had_base(lane);
        const int group = wn / parts, part = wn % parts;
        float y[n8][4] = {};
#pragma unroll
        for (int q = 0; q < 16; ++q) {  // one chain: all top k16 steps, then all residual steps
            const int kb = q & 7;
            const int row = (wm * round_tiles + group) * 16 + (lane & 15);
            uint32_t af[4];
            ldmatrix4(af, (q < 8 ? Et : Er) + row * 128 + esw(row, 2 * kb + (lane >> 4)) * 8);
#pragma unroll
            for (int e = 0; e < n8; ++e) {
                uint32_t hb[2];
                had_frag(P, kb, part * n8 + e, hb);
                mma16816_bf16(y[e], af, hb);
            }
        }
#pragma unroll
        for (int e = 0; e < n8; ++e) {
            const int col = pn * 128 + 8 * (part * n8 + e) + 2 * t;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int row = m0 + (wm * MT + round * round_tiles + group) * 16 + g + 8 * hh;
                if (row < M) store2(a, row, col, y[e][2 * hh], y[e][2 * hh + 1]);
            }
        }
        bar_sync();
    }
}

}  // namespace dsv41_pfd
