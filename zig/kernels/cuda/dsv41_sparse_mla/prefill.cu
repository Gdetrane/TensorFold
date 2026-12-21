// One CTA owns 16 heads of one query. Eight warps cover (2 depth halves x 4 key groups)
// for QK, then eight disjoint 64-column slices for PV. The gathered K tile serves both.
#include "../qmm_frag.cuh"
#include <cuda_fp8.h>
#include <type_traits>

namespace {

using u16 = uint16_t;
using u32 = uint32_t;
constexpr unsigned mask = 0xffffffffu;
constexpr int dim = 512, heads = 32, window = 128, picks = 512;

struct Tile {
    uint4 keys[32][dim / 8];
    // QK reads all queries. Between QK and PV, the first eight query heads lend
    // their memory to softmax. Each thread retains just two uint4s to restore them.
    union {
        uint4 lower[8][64];
        struct {
            float dot[2][16][32];
            alignas(16) u16 prob[16][32];
            float factor[16], inverse_sum[16];
        } softmax;
    };
    uint4 upper[8][64];
};

__device__ __forceinline__ uint4* vec(Tile& s, int row, int col8) { return &s.keys[row][col8 ^ (row & 7)]; }

__device__ __forceinline__ u16 bf16(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }

// On Turing the MMA operands are half. Inputs and probabilities still round to BF16 first.
__device__ __forceinline__ u16 operand(u16 x) {
#if __CUDA_ARCH__ >= 800
    return x;
#else
    return __half_as_ushort(__float2half_rn(__uint_as_float(u32(x) << 16)));
#endif
}

__device__ __forceinline__ uint4 operands(uint4 x) {
#if __CUDA_ARCH__ < 800
    auto half_pair = [](u32 p) { return operand(p) | (u32(operand(p >> 16)) << 16); };
    return make_uint4(half_pair(x.x), half_pair(x.y), half_pair(x.z), half_pair(x.w));
#else
    return x;
#endif
}

__device__ __forceinline__ u32 scales_pair(u16 s) {
    auto h = __nv_cvt_fp8x2_to_halfraw2(s, __NV_E4M3);
#if __CUDA_ARCH__ >= 800
    return bf16(__half2float(__ushort_as_half(h.x))) | (u32(bf16(__half2float(__ushort_as_half(h.y)))) << 16);
#else
    return h.x | (u32(h.y) << 16);
#endif
}

__device__ __forceinline__ u32 unpack_pair(uint8_t code, u32 scale) {
    // PRMT selects the BF16 high and low bytes for both E2M1 magnitudes in registers.
    u32 select = code & 0x77;
    u32 lo = __byte_perm(0xc0800000u, 0xc0804000u, select);
    u32 hi = __byte_perm(0x3f3f3f00u, 0x40404040u, select);
    u32 v = __byte_perm(lo, hi, 0x5140) | (u32(code & 8) << 12) | (u32(code & 128) << 24);
#if __CUDA_ARCH__ >= 800
    asm("mul.rn.bf16x2 %0,%0,%1;" : "+r"(v) : "r"(scale));
#else
    v = operand(v) | (u32(operand(v >> 16)) << 16);
    asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(v) : "r"(scale));
#endif
    return v; // E2M1 times E4M3 is exactly representable in both half and BF16.
}

template <class KeyTile>
__device__ __forceinline__ void expand8(KeyTile& s, int row, int col8, uint2 code, u32 scale) {
    u32 lo[4], hi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        u32 word = j < 2 ? code.x : code.y;
        word >>= (j % 2) * 16;
        u32 x = unpack_pair(word, scale), y = unpack_pair(word >> 8, scale);
        lo[j] = __byte_perm(x, y, 0x5410);
        hi[j] = __byte_perm(x, y, 0x7632);
    }
    *vec(s, row, col8) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    *vec(s, row, col8 + 32) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
}

__device__ __forceinline__ void mma(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
#if __CUDA_ARCH__ >= 800
    qmm_frag::mma(d, a, b0, b1);
#else
#pragma unroll
    for (int half = 0; half < 2; ++half)
        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[2 * half]), "r"(a[2 * half + 1]), "r"(half ? b1 : b0));
#endif
}

__device__ __forceinline__ void load_trans(u32 (&v)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                 : "r"(qmm_frag::smem(p)));
}

#if __CUDA_ARCH__ == 750
constexpr int min_blocks = 1; // The local GPU has 64 KiB of shared memory per SM.
#else
constexpr int min_blocks = 2;
#endif
} // namespace

extern "C" __global__ __launch_bounds__(256, min_blocks) void dsv41_sparse_mla_pf(
    const u16* __restrict__ q, const u16* __restrict__ win, const int64_t* wlo,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, const int64_t* __restrict__ idx,
    const int64_t* pos, const float* sink, u16* __restrict__ out, int ring_size) {
    __shared__ Tile s;
    qmm_frag::grid_wait();
    qmm_frag::grid_launch();
    const int row = blockIdx.x, head = blockIdx.y * 16;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4;
    const int64_t base = (int64_t(row) * heads + head) * dim;
    const int64_t last = pos[row], floor = ring_size ? 0 : *wlo;
    uint4 saved[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int h = i * 4 + tid / 64, col8 = tid % 64;
        const uint4* src = reinterpret_cast<const uint4*>(q + base) + h * 64 + col8;
        saved[i] = operands(*src);
        s.upper[h][col8 ^ (h & 7)] = operands(src[8 * 64]);
    }
    float output[8][4] = {};
    float maximum[2] = {-1e30f, -1e30f}, sum[2] = {};
    for (int tile = 0; tile < (window + picks) / 32; ++tile) {
        __syncthreads(); // PV (or the initial query load) has released the key tile.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int h = i * 4 + tid / 64;
            s.lower[h][(tid % 64) ^ (h & 7)] = saved[i];
        }
        int64_t source;
        if (tile < window / 32) {
            const int64_t wp = last - (window - 1) + tile * 32 + lane;
            source = wp < 0 || wp < floor ? -1 : ring_size ? wp % ring_size : wp - floor;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int key = warp + (j / 2) * 8, col = (j % 2) * 32 + lane;
                const int64_t r = __shfl_sync(mask, source, key);
                *vec(s, key, col) =
                    r < 0 ? uint4{} : operands(reinterpret_cast<const uint4*>(win)[r * 64 + col]);
            }
        } else {
            source = idx[int64_t(row) * picks + (tile - window / 32) * 32 + lane];
#pragma unroll 1
            for (int j = 0; j < 2; ++j) {
                const int key = 16 * j + warp * 2 + lane / 16, group = lane % 16;
                const int64_t r = __shfl_sync(mask, source, key);
                uint4 v = {};
                u16 scale = 0;
                if (r >= 0) {
                    v = reinterpret_cast<const uint4*>(codes)[r * 16 + group];
                    const uint8_t* block = scales + r * 32 + group;
                    scale = block[0] | (u16(block[16]) << 8);
                }
                u32 pair = scales_pair(scale);
                expand8(s, key, group * 2, make_uint2(v.x, v.y), pair);
                expand8(s, key, group * 2 + 1, make_uint2(v.z, v.w), pair);
            }
        }
        __syncthreads();

        float dot[4] = {};
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            u32 b[2];
            qmm_frag::ldmatrix2(b,
                                vec(s, (warp % 4) * 8 + lane % 8, (warp / 4) * 32 + k * 2 + (lane / 8) % 2));
            u32 frag[4];
            const int col8 = (warp / 4) * 32 + k * 2 + lane / 16;
            const auto* query_rows = (lane & 8) ? s.upper : s.lower;
            qmm_frag::ldmatrix4(frag, &query_rows[lane % 8][col8 ^ (lane & 7)]);
            mma(dot, frag, b[0], b[1]);
        }
        __syncthreads();
        const int col = (warp % 4) * 8 + 2 * (lane % 4);
        *reinterpret_cast<float2*>(&s.softmax.dot[warp / 4][g][col]) = make_float2(dot[0], dot[1]);
        *reinterpret_cast<float2*>(&s.softmax.dot[warp / 4][g + 8][col]) = make_float2(dot[2], dot[3]);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = 2 * warp + j;
            const float score = source < 0 ? -INFINITY
                                           : (s.softmax.dot[0][h][lane] + s.softmax.dot[1][h][lane]) *
                                                 __uint_as_float(0x3d3504f3);
            float m = fmaxf(maximum[j], score);
#pragma unroll
            for (int off = 16; off; off /= 2)
                m = fmaxf(m, __shfl_xor_sync(mask, m, off));
            const float alpha = __expf(maximum[j] - m), p = __expf(score - m);
            float tile_sum = p;
#pragma unroll
            for (int off = 16; off; off /= 2)
                tile_sum += __shfl_xor_sync(mask, tile_sum, off);
            maximum[j] = m;
            sum[j] = fmaf(sum[j], alpha, tile_sum);
            s.softmax.prob[h][lane] = operand(bf16(p));
            if (lane == 0) {
                s.softmax.factor[h] = alpha;
                if (tile == (window + picks) / 32 - 1) {
                    const float den = sum[j] + __expf(sink[head + h] - m);
                    s.softmax.inverse_sum[h] = 1.f / den;
                }
            }
        }
        __syncthreads();
        u32 p[2][4];
#pragma unroll
        for (int k = 0; k < 2; ++k)
            qmm_frag::ldmatrix4(p[k], &s.softmax.prob[lane % 16][k * 16 + (lane / 16) * 8]);
        const float a0 = s.softmax.factor[g], a1 = s.softmax.factor[g + 8];
#pragma unroll
        for (int n = 0; n < 8; n += 2) {
            float pv[2][4] = {};
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                u32 v[4];
                load_trans(v, vec(s, k * 16 + lane % 16, warp * 8 + n + lane / 16));
                mma(pv[0], p[k], v[0], v[1]);
                mma(pv[1], p[k], v[2], v[3]);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    output[n + i][j] = fmaf(output[n + i][j], j < 2 ? a0 : a1, pv[i][j]);
        }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col = warp * 64 + n * 8 + 2 * (lane % 4);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = g + 8 * j;
            const float inv = s.softmax.inverse_sum[h];
            u32 pair = bf16(output[n][2 * j] * inv) | (u32(bf16(output[n][2 * j + 1] * inv)) << 16);
            *reinterpret_cast<u32*>(out + base + h * dim + col) = pair;
        }
    }
}

// r33b Hit #2 (100% bit-exact lossless): 512-thread (2 warp-group) CTA owns all 32 Q heads
// (grid.y == 1) so every window & sparse FP4 KV key is gathered and expand8-dequantized ONCE
// instead of TWICE (2x fewer sparse KV DRAM reads & unpacks), with single-register-tile prefetch
// of sparse tile t+1 overlapping tile t's QK+Softmax+PV. Uses 64 KiB dynamic SMEM (16 warps/SM).
struct WgTile {
    union {
        uint4 lower[8][64];
        struct {
            float dot[2][16][32];
            alignas(16) u16 prob[16][32];
            float factor[16], inverse_sum[16];
        } softmax;
    };
    uint4 upper[8][64];
};

struct TileH32 {
    uint4 keys[32][dim / 8];
    WgTile wg[2];
};

__device__ __forceinline__ uint4* vec(TileH32& s, int row, int col8) { return &s.keys[row][col8 ^ (row & 7)]; }

// Four magnitudes per PRMT. A byte's low and high nibbles belong to
// columns separated by 256, with independent E4M3 scales for the two halves.
__device__ __forceinline__ void expand_h32(TileH32& s, int key, int col, uint2 code,
                                           u32 low_scale, u32 high_scale) {
    u32 lo[4], hi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const u32 word = (j < 2 ? code.x : code.y) >> (16 * (j & 1));
        const u32 select = word & 0x7777;
        const u32 low_bytes = __byte_perm(0xc0800000, 0xc0804000, select);
        u32 high_bytes = __byte_perm(0x3f3f3f00, 0x40404040, select);
        high_bytes |= __byte_perm(word << 4, word, 0x5140) & 0x80808080;
        u32 x = __byte_perm(low_bytes, high_bytes, 0x6240);
        u32 y = __byte_perm(low_bytes, high_bytes, 0x7351);
#if __CUDA_ARCH__ >= 800
        asm("mul.rn.bf16x2 %0,%0,%1;" : "+r"(x) : "r"(low_scale));
        asm("mul.rn.bf16x2 %0,%0,%1;" : "+r"(y) : "r"(high_scale));
#else
        x = operand(x) | (u32(operand(x >> 16)) << 16);
        y = operand(y) | (u32(operand(y >> 16)) << 16);
        asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(x) : "r"(low_scale));
        asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(y) : "r"(high_scale));
#endif
        lo[j] = x;
        hi[j] = y;
    }
    *vec(s, key, col) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    *vec(s, key, col + 32) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
}

struct PackedTile {
    alignas(16) int64_t indices[picks];
    uint4 codes[32][16];
    alignas(16) uint8_t scales[32][32];
};

// Only Q and the final output are one-shot. Keep the gathered K/V and
// indices on the normal cache policy. .cs also works on the Turing proxy.
template <bool ef>
__device__ __forceinline__ uint4 load_query(const uint4* src) {
    if constexpr (!ef) return *src;
    uint4 v;
#if __CUDA_ARCH__ >= 800
    asm volatile("{ .reg .b64 policy; createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n"
                 "ld.global.cs.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], policy; }"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src));
#else
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src));
#endif
    return v;
}

template <bool ef>
__device__ __forceinline__ void store_output(u32* dst, u32 pair) {
    if constexpr (!ef) {
        *dst = pair;
    } else {
#if __CUDA_ARCH__ >= 800
        asm volatile("{ .reg .b64 policy; createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n"
                     "st.global.cs.L2::cache_hint.u32 [%0], %1, policy; }"
                     :: "l"(dst), "r"(pair) : "memory");
#else
        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dst), "r"(pair) : "memory");
#endif
    }
}

// sm_121 supports REDUX.MAX.S32. The running maximum starts at -1e30f
// and fmaxf drops any NaN score, so no NaN ever enters the integer order.
// Reverse the magnitude bits of negatives (including -0). This involution
// orders -inf ... -0 < +0 ... +inf exactly, including all subnormals.
__device__ __forceinline__ int flip_negative(int bits) {
    return bits ^ ((bits >> 31) & 0x7fffffff);
}

__device__ __forceinline__ float reduce_max(float m) {
    int key = flip_negative(__float_as_int(m));
#if __CUDA_ARCH__ >= 800
    key = __reduce_max_sync(mask, key);
#else
#pragma unroll
    for (int off = 16; off; off /= 2)
        key = max(key, __shfl_xor_sync(mask, key, off));
#endif
    return __int_as_float(flip_negative(key));
}

template <bool v2, bool ef = false>
__device__ __forceinline__ void prefill_h32(
    const u16* __restrict__ q, const u16* __restrict__ win, const int64_t* wlo,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, const int64_t* __restrict__ idx,
    const int64_t* pos, const float* sink, u16* __restrict__ out, int ring_size) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    TileH32& s = *reinterpret_cast<TileH32*>(smem_raw);
    static_assert(sizeof(TileH32) == 65536);
#if __CUDA_ARCH__ >= 800
    // Keep Q resident through all twenty tiles. The copy engine stages packed
    // tile t+1 during tile t's MMA and softmax. Turing uses the same packing
    // and tile math with a synchronous gather and the 64 KiB query overlay.
    __shared__ std::conditional_t<v2, PackedTile, char> staging;
    __shared__ std::conditional_t<v2, decltype(WgTile::softmax)[2], char> scratch;
    constexpr bool async_stage = v2;
#else
    constexpr bool async_stage = false;
#endif
    qmm_frag::grid_wait();
    qmm_frag::grid_launch();
    const int row = blockIdx.x;
    const int wg_id = threadIdx.x >> 8;
    const int ltid = threadIdx.x & 255;
    const int head = wg_id * 16;
    const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2;
    const int64_t base = (int64_t(row) * heads + head) * dim;
    const int64_t last = pos[row], floor = ring_size ? 0 : *wlo;
    constexpr int total_tiles = (window + picks) / 32;
    constexpr int win_tiles = window / 32;

    WgTile& my = s.wg[wg_id];
    auto& soft = [&]() -> decltype(WgTile::softmax)& {
#if __CUDA_ARCH__ >= 800
        if constexpr (v2) return scratch[wg_id];
#endif
        return my.softmax;
    }();
    uint4 saved[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int h = i * 4 + ltid / 64, col8 = ltid % 64;
        const uint4* src = reinterpret_cast<const uint4*>(q + base) + h * 64 + col8;
        saved[i] = operands(load_query<ef>(src));
        if constexpr (async_stage) my.lower[h][col8 ^ (h & 7)] = saved[i];
        my.upper[h][col8 ^ (h & 7)] = operands(load_query<ef>(src + 8 * 64));
    }

    float output[8][4] = {};
    float maximum[2] = {-1e30f, -1e30f}, sum[2] = {};

    int64_t next_source = -1;
    uint4 next_v = {};
    u16 next_scale = 0;
    const int sparse_key = 16 * wg_id + warp * 2 + lane / 16;
    const int sparse_group = lane & 15;

    const int64_t* row_indices = idx + int64_t(row) * picks;
#if __CUDA_ARCH__ >= 800
    if constexpr (v2) {
        // Sixteen warps consume the same list. Fetch it once while the four
        // window tiles execute, before issuing the dependent packed gathers.
        if (threadIdx.x < picks / 2)
            qmm_frag::cp16(staging.indices + 2 * threadIdx.x, row_indices + 2 * threadIdx.x);
        qmm_frag::commit();
        row_indices = staging.indices;
    }
#endif
    auto prefetch_sparse = [&](int sparse_tile) {
        next_source = row_indices[sparse_tile * 32 + lane];
        const int64_t r = __shfl_sync(mask, next_source, sparse_key);
#if __CUDA_ARCH__ >= 800
        if constexpr (v2) {
            // The verification ABI permits null cache pointers when all picks are
            // masked. Keep even a zero-fill copy's source address in a live buffer.
            const uint8_t* dummy = reinterpret_cast<const uint8_t*>(q);
            const uint8_t* code = r >= 0 ? codes + r * (dim / 2) : dummy;
            qmm_frag::cp16z(&staging.codes[sparse_key][sparse_group], code + 16 * sparse_group, r >= 0);
            if (sparse_group < 2) {
                const uint8_t* scale = r >= 0 ? scales + r * (dim / 16) : dummy;
                qmm_frag::cp16z(&staging.scales[sparse_key][16 * sparse_group], scale + 16 * sparse_group, r >= 0);
            }
            qmm_frag::commit();
            return;
        }
#endif
        uint4 v = {};
        u16 sc = 0;
        if (r >= 0) {
            v = reinterpret_cast<const uint4*>(codes)[r * 16 + sparse_group];
            const uint8_t* block = scales + r * 32 + sparse_group;
            sc = block[0] | (u16(block[16]) << 8);
        }
        next_v = v;
        next_scale = sc;
    };

    for (int tile = 0; tile < total_tiles; ++tile) {
#if __CUDA_ARCH__ >= 800
        if constexpr (v2) {
            if (tile >= win_tiles - 1) qmm_frag::wait<0>();
        }
#endif
        __syncthreads(); // Publish staged data and release the preceding key tile.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int h = i * 4 + ltid / 64;
            if constexpr (!async_stage) my.lower[h][(ltid % 64) ^ (h & 7)] = saved[i];
        }
        int64_t source;
        if (tile < win_tiles) {
            const int64_t wp = last - (window - 1) + tile * 32 + lane;
            source = wp < 0 || wp < floor ? -1 : ring_size ? wp % ring_size : wp - floor;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = wg_id * 16 + (j / 2) * 8 + warp;
                const int col = (j % 2) * 32 + lane;
                const int64_t r = __shfl_sync(mask, source, key);
                *vec(s, key, col) =
                    r < 0 ? uint4{} : operands(reinterpret_cast<const uint4*>(win)[r * 64 + col]);
            }
        } else {
            if constexpr (v2 && !async_stage) prefetch_sparse(tile - win_tiles);
            source = next_source;
#if __CUDA_ARCH__ >= 800
            if constexpr (v2) {
                next_v = staging.codes[sparse_key][sparse_group];
                const uint8_t* sc = staging.scales[sparse_key] + sparse_group;
                next_scale = sc[0] | (u16(sc[16]) << 8);
            }
#endif
            const u32 pair = scales_pair(next_scale);
            if constexpr (v2) {
                const u32 low_scale = __byte_perm(pair, pair, 0x1010);
                const u32 high_scale = __byte_perm(pair, pair, 0x3232);
                expand_h32(s, sparse_key, sparse_group * 2, make_uint2(next_v.x, next_v.y), low_scale, high_scale);
                expand_h32(s, sparse_key, sparse_group * 2 + 1, make_uint2(next_v.z, next_v.w), low_scale, high_scale);
            } else {
                expand8(s, sparse_key, sparse_group * 2, make_uint2(next_v.x, next_v.y), pair);
                expand8(s, sparse_key, sparse_group * 2 + 1, make_uint2(next_v.z, next_v.w), pair);
            }
        }
        __syncthreads();

        // Issue next sparse tile's DRAM gather right before QK+Softmax+PV so memory latency overlaps compute.
        if ((!v2 || async_stage) && tile + 1 >= win_tiles && tile + 1 < total_tiles) {
            prefetch_sparse(tile + 1 - win_tiles);
        }

        float dot[4] = {};
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            u32 b[2];
            qmm_frag::ldmatrix2(b,
                                vec(s, (warp % 4) * 8 + lane % 8, (warp / 4) * 32 + k * 2 + (lane / 8) % 2));
            u32 frag[4];
            const int col8 = (warp / 4) * 32 + k * 2 + lane / 16;
            const auto* query_rows = (lane & 8) ? my.upper : my.lower;
            qmm_frag::ldmatrix4(frag, &query_rows[lane % 8][col8 ^ (lane & 7)]);
            mma(dot, frag, b[0], b[1]);
        }
        if constexpr (!async_stage) __syncthreads();
        const int col = (warp % 4) * 8 + 2 * (lane % 4);
        *reinterpret_cast<float2*>(&soft.dot[warp / 4][g][col]) = make_float2(dot[0], dot[1]);
        *reinterpret_cast<float2*>(&soft.dot[warp / 4][g + 8][col]) = make_float2(dot[2], dot[3]);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = 2 * warp + j;
            const float score = source < 0 ? -INFINITY
                                           : (soft.dot[0][h][lane] + soft.dot[1][h][lane]) *
                                                 __uint_as_float(0x3d3504f3);
            float m = fmaxf(maximum[j], score);
            if constexpr (ef) {
                m = reduce_max(m);
            } else {
#pragma unroll
                for (int off = 16; off; off /= 2)
                    m = fmaxf(m, __shfl_xor_sync(mask, m, off));
            }
            const float alpha = __expf(maximum[j] - m), p = __expf(score - m);
            float tile_sum = p;
#pragma unroll
            for (int off = 16; off; off /= 2)
                tile_sum += __shfl_xor_sync(mask, tile_sum, off);
            maximum[j] = m;
            sum[j] = fmaf(sum[j], alpha, tile_sum);
            soft.prob[h][lane] = operand(bf16(p));
            if (lane == 0) {
                soft.factor[h] = alpha;
                if (tile == total_tiles - 1) {
                    const float den = sum[j] + __expf(sink[head + h] - m);
                    soft.inverse_sum[h] = 1.f / den;
                }
            }
        }
        __syncthreads();
        u32 p[2][4];
#pragma unroll
        for (int k = 0; k < 2; ++k)
            qmm_frag::ldmatrix4(p[k], &soft.prob[lane % 16][k * 16 + (lane / 16) * 8]);
        const float a0 = soft.factor[g], a1 = soft.factor[g + 8];
#pragma unroll
        for (int n = 0; n < 8; n += 2) {
            float pv[2][4] = {};
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                u32 v[4];
                load_trans(v, vec(s, k * 16 + lane % 16, warp * 8 + n + lane / 16));
                mma(pv[0], p[k], v[0], v[1]);
                mma(pv[1], p[k], v[2], v[3]);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    output[n + i][j] = fmaf(output[n + i][j], j < 2 ? a0 : a1, pv[i][j]);
        }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col = warp * 64 + n * 8 + 2 * (lane % 4);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = g + 8 * j;
            const float inv = soft.inverse_sum[h];
            u32 pair = bf16(output[n][2 * j] * inv) | (u32(bf16(output[n][2 * j + 1] * inv)) << 16);
            store_output<ef>(reinterpret_cast<u32*>(out + base + h * dim + col), pair);
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void dsv41_sparse_mla_pf_h32(
    const u16* __restrict__ q, const u16* __restrict__ win, const int64_t* wlo,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, const int64_t* __restrict__ idx,
    const int64_t* pos, const float* sink, u16* __restrict__ out, int ring_size) {
    prefill_h32<false>(q, win, wlo, codes, scales, idx, pos, sink, out, ring_size);
}

extern "C" __global__ __launch_bounds__(512, 1) void dsv41_sparse_mla_pf_v2(
    const u16* __restrict__ q, const u16* __restrict__ win, const int64_t* wlo,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, const int64_t* __restrict__ idx,
    const int64_t* pos, const float* sink, u16* __restrict__ out, int ring_size) {
    prefill_h32<true>(q, win, wlo, codes, scales, idx, pos, sink, out, ring_size);
}

extern "C" __global__ __maxnreg__(124) void dsv41_sparse_mla_pf_v2_ef(
    const u16* __restrict__ q, const u16* __restrict__ win, const int64_t* wlo,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, const int64_t* __restrict__ idx,
    const int64_t* pos, const float* sink, u16* __restrict__ out, int ring_size) {
    prefill_h32<true, true>(q, win, wlo, codes, scales, idx, pos, sink, out, ring_size);
}
