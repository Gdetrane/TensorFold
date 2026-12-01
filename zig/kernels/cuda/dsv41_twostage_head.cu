#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <limits.h>

namespace twostage {
// A rank interleaves 16-row stripes across 96 CTAs (two per GB10 SM).
// The standalone test also builds the one-CTA-per-SM geometry.
#ifndef DFLY_HEAD_BENCH_BLOCKS
#define DFLY_HEAD_BENCH_BLOCKS 96
#endif
constexpr int hidden = 5120, blocks = DFLY_HEAD_BENCH_BLOCKS, keep = 2;
static_assert(blocks == 48 || blocks == 96);
constexpr int tile = ((64640 + blocks * 16 - 1) / (blocks * 16)) * 16;

struct Partial {
    float score[keep];
    int id[keep];
    float tail_lse;
};
struct alignas(16) Top1 {
    float maximum;
    int global_id;
    float lse;
    int pad;
};
static_assert(sizeof(Top1) == 16 && sizeof(Partial) == 20);

__device__ __forceinline__ float bf16(uint16_t v) { return __bfloat162float(__ushort_as_bfloat16(v)); }

struct Item {
    float val;
    int id;
};

__device__ __forceinline__ int stripe_row(int slot) {
    return (slot / 16 * blocks + blockIdx.x) * 16 + slot % 16;
}

constexpr int lanes = 16, columns = lanes * 64;
template <int M> struct alignas(M == 4 ? 16 : M == 2 ? 8 : 4) Activation {
    uint32_t v[M];
};

struct Packet {
    uint4 low;
    uint2 high;
    template <int Bits> __device__ __forceinline__ uint32_t eight(int w, int half) const {
        uint32_t l = w == 0 ? low.x : w == 1 ? low.y : w == 2 ? low.z : low.w;
        uint32_t codes = (l >> (16 * half)) & 65535u;
        if (Bits == 3) {
            uint32_t h = w < 2 ? high.x : high.y;
            codes |= ((h >> (16 * (w % 2) + 8 * half)) & 255u) << 16;
        }
        return codes;
    }
};

template <int M, int Bits>
__device__ __forceinline__ void scan(const __nv_bfloat16 *x, const uint4 *low, const uint2 *high,
                                     const __half *scales, int vocab, Activation<M> *act, float *bias,
                                     float *logits) {
    constexpr int groups = Bits == 2 ? 1 : 2, limit = (1 << Bits) - 1, group_size = 64 / groups;
    constexpr int rows = 2; // Share each activation vector between consecutive CTA stripes.
    int t = threadIdx.x, lane = t % lanes;
    // Consecutive global reads transpose BF16 pairs into per-lane stream vectors.
    for (int j = 0; j < hidden / 64; j += lanes) {
        for (int i = t; i < M * columns / 2; i += 256) {
            int m = i / (columns / 2), p = i % (columns / 2);
            uint32_t v = reinterpret_cast<const uint32_t *>(x)[m * (hidden / 2) + j * 32 + p];
            int dest = (p % 32) * lanes + p / 32;
            act[dest].v[m] = v;
        }
        __syncthreads();
        if (t < M * groups * lanes) {
            int m = t / (groups * lanes), g = t / lanes % groups;
            float sum = 0;
#pragma unroll
            for (int p = 0; p < group_size; p += 2) {
                uint32_t v = act[((g * group_size + p) / 2) * lanes + lane].v[m];
                sum += bf16(v) + bf16(v >> 16);
            }
            bias[t] = -(16.f + limit) * sum;
        }
        __syncthreads();
        for (int first = t / lanes; first < tile; first += (256 / lanes) * rows) {
            Packet packets[rows] = {};
            float total[rows][M] = {};
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                int slot = first + r * (256 / lanes);
                int row = stripe_row(slot);
                int packet = row * (hidden / 64) + j + lane;
                if (row < vocab) {
                    packets[r].low = __ldcs(low + packet);
                    if (Bits == 3) packets[r].high = __ldcs(high + packet);
                }
            }
#pragma unroll
            for (int g = 0; g < groups; ++g) {
                float sum[rows][M] = {};
#pragma unroll
                for (int w = g * (4 / groups); w < (g + 1) * (4 / groups); ++w) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        unsigned data[rows];
#pragma unroll
                        for (int r = 0; r < rows; ++r)
                            data[r] = packets[r].eight<Bits>(w, half);
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            Activation<M> v = act[((w * 16 + half * 8 + p) / 2) * lanes + lane];
#pragma unroll
                            for (int r = 0; r < rows; ++r) {
                                unsigned c = (data[r] >> (Bits * p)) & limit;
                                float weight = __uint_as_float(0x41000000u | (c << 20));
                                // 8+c is exact; the group bias removes the offset after the dot.
#pragma unroll
                                for (int m = 0; m < M; ++m)
                                    sum[r][m] = fmaf(weight, bf16(v.v[m] >> ((p % 2) * 16)), sum[r][m]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    int slot = first + r * (256 / lanes);
                    int row = stripe_row(slot);
                    int packet = row * (hidden / 64) + j + lane;
                    float scale = row < vocab ? __half2float(scales[packet * groups + g]) : 0.f;
#pragma unroll
                    for (int m = 0; m < M; ++m)
                        total[r][m] = fmaf(fmaf(2.f, sum[r][m], bias[(m * groups + g) * lanes + lane]), scale,
                                           total[r][m]);
                }
            }
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                int slot = first + r * (256 / lanes);
                int row = stripe_row(slot);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float v = total[r][m];
#pragma unroll
                    for (int d = lanes / 2; d; d /= 2)
                        v += __shfl_down_sync(0xffffffff, v, d, lanes);
                    if (!lane && slot < tile) {
                        float &prev = logits[m * tile + slot];
                        prev = row < vocab ? (j ? prev + v : v) : -CUDART_INF_F;
                    }
                }
            }
        }
        __syncthreads();
    }
}
__device__ __forceinline__ bool better(Item a, Item b) {
    return a.val > b.val || (a.val == b.val && a.id < b.id);
}
__device__ __forceinline__ Item warp_best(Item a) {
#pragma unroll
    for (int d = 16; d; d /= 2) {
        Item b = {__shfl_down_sync(0xffffffff, a.val, d), __shfl_down_sync(0xffffffff, a.id, d)};
        if (better(b, a)) a = b;
    }
    return a;
}
__device__ __forceinline__ Item block_best(Item x, Item *tmp) {
    int t = threadIdx.x;
    x = warp_best(x);
    if (!(t & 31)) tmp[t / 32] = x;
    __syncthreads();
    if (t < 32) {
        x = warp_best(t < 8 ? tmp[t] : Item{-CUDART_INF_F, INT_MAX});
        if (!t) tmp[0] = x;
    }
    __syncthreads();
    x = tmp[0];
    __syncthreads();
    return x;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d; d /= 2)
        v += __shfl_down_sync(0xffffffff, v, d);
    return v;
}
__device__ __forceinline__ float block_sum(float x, float *tmp) {
    int t = threadIdx.x;
    x = warp_sum(x);
    if (!(t & 31)) tmp[t / 32] = x;
    __syncthreads();
    if (t < 32) x = warp_sum(t < 8 ? tmp[t] : 0.f);
    return x; // thread zero owns the result
}

__device__ __forceinline__ void collect(float *logits, Partial *out, int m, Item *tmp) {
    int t = threadIdx.x;
    for (int s = 0; s < m; ++s) {
        float *plane = logits + s * tile;
        Partial *p = out + s * blocks + blockIdx.x;
        constexpr int chunks = (tile + 255) / 256;
        float values[chunks];
#pragma unroll
        for (int j = 0; j < chunks; ++j)
            values[j] = t + 256 * j < tile ? plane[t + 256 * j] : -CUDART_INF_F;
        float peak = -CUDART_INF_F;
#pragma unroll
        for (int k = 0; k <= keep; ++k) {
            Item local = {values[0], t};
#pragma unroll
            for (int j = 1; j < chunks; ++j) {
                Item b = {values[j], t + 256 * j};
                if (better(b, local)) local = b;
            }
            Item best = block_best(local, tmp);
            if (k == keep) {
                peak = best.val;
                break;
            }
            if (!t) {
                p->score[k] = best.val;
                p->id[k] = best.val == -CUDART_INF_F ? INT_MAX : stripe_row(best.id);
            }
#pragma unroll
            for (int j = 0; j < chunks; ++j)
                if (best.id == t + 256 * j) values[j] = -CUDART_INF_F;
        }
        float sum = 0.f;
        if (peak != -CUDART_INF_F) {
#pragma unroll
            for (int j = 0; j < chunks; ++j)
                sum += expf(values[j] - peak);
        }
        sum = block_sum(sum, reinterpret_cast<float *>(tmp));
        if (!t) p->tail_lse = sum == 0.f ? -CUDART_INF_F : peak + logf(sum);
        __syncthreads();
    }
}
template <int M>
__device__ __forceinline__ void stage1(const __nv_bfloat16 *x, const uint4 *low, const uint2 *high,
                                       const __half *scales, Partial *out, int vocab, int bits) {
    __shared__ union {
        Activation<M> act[columns / 2];
        Item reductions[8];
    } scratch;
    __shared__ float bias[M * 2 * lanes], logits[M * tile];
    if (bits == 2)
        scan<M, 2>(x, low, high, scales, vocab, scratch.act, bias, logits);
    else
        scan<M, 3>(x, low, high, scales, vocab, scratch.act, bias, logits);
    collect(logits, out, M, scratch.reductions);
}
} // namespace twostage

#define DFLY_STAGE1(M, Regs)                                                                                 \
    extern "C" __global__ void __launch_bounds__(256) __local_maxnreg__(Regs)                                \
        tf_dfly_head_stage1_m##M(const __nv_bfloat16 *x, const uint4 *low, const uint2 *high,                \
                                 const __half *scales, twostage::Partial *out, int vocab, int bits) {        \
        twostage::stage1<M>(x, low, high, scales, out, vocab, bits);                                         \
    }
DFLY_STAGE1(1, 48)
DFLY_STAGE1(2, 64)
DFLY_STAGE1(3, 64)
DFLY_STAGE1(4, 64)
#undef DFLY_STAGE1

namespace twostage {
template <bool W8>
__device__ __forceinline__ float row_dot(const __nv_bfloat16 *x, const void *weights, const float *scales,
                                         int row) {
    float sum = 0.f;
    for (int packet = threadIdx.x % 32; packet < hidden / 8; packet += 32) {
        int i = row * (hidden / 8) + packet;
        uint4 v = reinterpret_cast<const uint4 *>(x)[packet];
        uint4 w = {};
        if (W8) {
            uint2 q = __ldcs(static_cast<const uint2 *>(weights) + i);
            w = make_uint4(q.x, q.y, 0, 0);
        } else
            w = __ldcs(static_cast<const uint4 *>(weights) + i);
        float scale = W8 ? scales[i / 16] : 1.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t a = j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
            uint32_t b = W8 ? ((j < 2 ? w.x : w.y) >> (16 * (j % 2)))
                            : (j == 0   ? w.x
                               : j == 1 ? w.y
                               : j == 2 ? w.z
                                        : w.w);
            float w0 = W8 ? float(int8_t(b)) * scale : bf16(b);
            float w1 = W8 ? float(int8_t(b >> 8)) * scale : bf16(b >> 16);
            sum = fmaf(bf16(a >> 16), w1, fmaf(bf16(a), w0, sum));
        }
    }
    return warp_sum(sum);
}
} // namespace twostage

extern "C" __global__ void __launch_bounds__(256) __local_maxnreg__(48)
    tf_dfly_head_rescore_top1_kernel(const __nv_bfloat16 *x, const void *weights, const float *scales,
                                     const twostage::Partial *partial, twostage::Top1 *out, int base, int k) {
    using namespace twostage;
    constexpr int count = blocks * keep;
    constexpr int padded = blocks == 96 ? 256 : 128;
    static_assert(count <= padded && padded / 2 < count);
    __shared__ Item pool[padded], tmp[8];
    int t = threadIdx.x, stream = blockIdx.x;
    partial += stream * blocks;
    x += stream * hidden;
    if (t < count) pool[t] = {partial[t / keep].score[t % keep], partial[t / keep].id[t % keep]};
    // Fill unused wires in the power-of-two sorting network with losing sentinels.
    if (t >= count && t < padded) pool[t] = {-CUDART_INF_F, INT_MAX};
    __syncthreads();
    for (int size = 2; size <= padded; size *= 2) {
        for (int d = size / 2; d; d /= 2) {
            if (t < padded / 2) {
                int i = 2 * t - (t & (d - 1));
                Item a = pool[i], b = pool[i + d];
                if (better(b, a) != bool(i & size)) {
                    pool[i] = b;
                    pool[i + d] = a;
                }
            }
            __syncthreads();
        }
    }
    for (int i = t / 32; i < k; i += 8) {
        int row = pool[i].id;
        if (row == INT_MAX) continue;
        float sum =
            scales ? row_dot<true>(x, weights, scales, row) : row_dot<false>(x, weights, nullptr, row);
        if (!(t & 31)) pool[i].val = sum;
    }
    __syncthreads();
    Item winner = block_best(t < k ? pool[t] : Item{-CUDART_INF_F, INT_MAX}, tmp);
    float a = t < count ? pool[t].val : -CUDART_INF_F;
    float c = t < blocks ? partial[t].tail_lse : -CUDART_INF_F;
    float peak = block_best({fmaxf(c, a), t}, tmp).val;
    float sum = block_sum(expf(a - peak) + expf(c - peak), reinterpret_cast<float *>(tmp));
    if (!t) out[stream] = {winner.val, base + winner.id, peak + logf(sum), 0};
}
