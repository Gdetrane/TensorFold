// Bundle the r24 entry points alongside the small-window kernels in the same module.
#include "dense3.cu"

namespace {
using namespace dense3;

// Each five-bit tile occupies five consecutive bytes per lane. Its first three
// windows cross into the previous lane, including the wrap at lane zero.
__device__ __forceinline__ void five_bit_frag(const uint32_t (&words)[20], int tile, int lane,
                                              uint32_t (&b)[4]) {
    const int w = tile * 5 / 4, shift = (tile % 4) * 8;
    const uint32_t first = __funnelshift_l(words[w + 1], words[w], shift);
    const uint32_t last = __funnelshift_lc(words[w + 1], words[w], shift + 8);
    const uint32_t prev = __shfl_sync(0xffffffffu, last, (lane + 31) & 31);
    const uint32_t prefix = __byte_perm(first, prev, 0x5432);
    auto pair = [](uint32_t x, uint32_t y) {
        return decode2<CB_MUL1>(x & 0xffffu, y & 0xffffu);
    };
    b[0] = pair(prefix >> 11, prefix >> 6);
    b[2] = pair(prefix >> 1, first >> 12);
    b[1] = pair(first >> 7, first >> 2);
    b[3] = pair(last >> 5, last);
}

// Compute W-transpose * X-transpose. A single m16n8k16 covers 16 output
// columns and eight token rows. Each K stripe still belongs to the same warp.
template<int K2, int WK, int Bands, bool EF>
__device__ __forceinline__ void small_project(const GArgs& args, int phase) {
    constexpr bool folded = WK == 8 && Bands == 3;
    constexpr int physical = folded ? 4 : WK;
    int li = 0;
#pragma unroll
    for (int i = 1; i < (WK == 8 ? 1 : GMAX); ++i)
        if (i < args.n && int(blockIdx.x) >= args.l[i].first) li = i;
    const GLayer& l = args.l[li];
    const unsigned block = blockIdx.x - l.first, nb_count = unsigned(l.N) / 128;
    // Eight-warp dispatch is the single 1280 x 16384 Q_B, with SK=1.
    const int nb = WK == 8 ? blockIdx.x : block % nb_count, split = WK == 8 ? 0 : block / nb_count;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int steps = WK == 8 ? 10 : l.K / 16 / l.SK / WK, kt0 = (split * WK + phase * physical + warp) * steps;
    constexpr int G = group_steps(K2);
    // Packed groups always have 32*K2 words per K step. The served row
    // offsets fit in 32 bits, including the final partial eight-row band.
    constexpr int stride = 32 * K2;
    const int ldx = WK == 8 ? 1280 : l.K;
    const int stride_nb = ldx * (2 * K2); // K/16 packed steps, xh is contiguous
    const uint32_t* w = l.T + nb * stride_nb + kt0 * stride + 4 * lane;
    const half* x[Bands];
#pragma unroll
    for (int u = 0; u < Bands; ++u)
        x[u] = l.xh + min(8 * u + int(lane / 4), args.M - 1) * ldx + kt0 * 16 + 2 * (lane % 4);
    float acc[Bands][8][4] = {};
    if constexpr (!EF) asm volatile("prefetch.global.L2 [%0];" :: "l"(w));
    if (!phase) pdl_wait();
#pragma unroll 1
    for (int i = 0; i < steps; i += G) {
        uint32_t raw[gwords<K2>()];
        load_group<EF>(w + i * stride, raw);
#pragma unroll
        for (int s = 0; s < G; ++s) {
            uint32_t a[Bands][2];
#pragma unroll
            for (int u = 0; u < Bands; ++u) {
                // In the three-band case the first two bands are full. Share
                // their base instead of keeping a third live row pointer.
                const half* p = (Bands == 3 && u == 1 ? x[0] + 8 * ldx : x[u]) + (i + s) * 16;
                a[u][0] = __ldg(reinterpret_cast<const uint32_t*>(p));
                a[u][1] = __ldg(reinterpret_cast<const uint32_t*>(p + 8));
            }
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                uint32_t b[2][4];
                if constexpr (K2 == 10) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) five_bit_frag(raw, 8 * s + j + h, lane, b[h]);
                } else {
                    uint32_t pair[2][2][2];
                    pair_frags<K2, CB_MUL1>(raw, s, j, lane, pair);
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int v = 0; v < 4; ++v) b[h][v] = pair[h][v % 2][v / 2];
                }
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int u = 0; u < Bands; ++u) mma16816(acc[u][j + h], b[h], a[u]);
            }
        }
    }
    if (!folded || phase) pdl_dependents();
    int out;
    asm volatile("mov.b32 %0, %1;" : "=r"(out) : "r"(li) : "memory");
    // Four physical warps finish the first four logical stripes in order, then
    // append stripes 4..7 to that carry. Both phases read disjoint weights.
    extern __shared__ __align__(16) float red[];
    float* carry = folded ? red + physical * 8 * 128 : nullptr;
    const int part = folded ? phase : split;
    reduce<physical, false, Bands, WK == 8, folded>(args, args.l[out], acc, 0, nb, part, carry);
    if constexpr (Bands == 3)
        reduce<physical, false, 1, WK == 8, folded>(args, args.l[out], acc + 2, 1, nb, part, carry);
}
}

// The three-band kernels all use four physical warps. Their 96 accumulators
// need a larger budget than R<=16, including on the folded Q_B path. Keep
// Turing's paired K8 implementation out of the Blackwell register budget.
#if __CUDA_ARCH__ >= 1200
#define SMALL_BOUNDS(W, B) __maxnreg__(B == 3 ? 144 : 124)
#else
#define SMALL_BOUNDS(W, B) __launch_bounds__((B == 3 ? 4 : W) * 32, 2)
#endif
#define SMALL_ENTRY(K, W, B, EF, SUFFIX) \
    extern "C" __global__ void SMALL_BOUNDS(W, B) \
    small##B##_##K##_##W##SUFFIX(const __grid_constant__ GArgs args) { \
        _Pragma("unroll 1") \
        for (int phase = 0; phase < (W == 8 && B == 3 ? 2 : 1); ++phase) small_project<K, W, B, EF>(args, phase); \
    }
#define SMALL(K, W, B) SMALL_ENTRY(K, W, B, false, ) SMALL_ENTRY(K, W, B, true, _ef)

#define SMALL_WIDTH(K) \
    SMALL(K, 4, 1) SMALL(K, 8, 1) \
    SMALL(K, 4, 2) SMALL(K, 8, 2) \
    SMALL(K, 4, 3) SMALL(K, 8, 3)
SMALL_WIDTH(10)
SMALL_WIDTH(12)
SMALL_WIDTH(16)
