// TP2 draft head. One launch of each entry, on the caller's stream.
// Stage 1: 64 CTAs x 256 threads, (M * (512 + 32 + 1024) * 4) dynamic bytes.
// Each CTA owns stripes of 16 vocabulary rows. It exports its best two
// and the logsumexp of everything else. Stage 2: M CTAs x 256 threads.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <limits.h>

namespace twostage {
constexpr int hidden = 5120, blocks = 64, keep = 2, tile = 1024;
constexpr int pair_words = 512; // 1024 activation columns per shared tile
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
static_assert(sizeof(Top1) == 16 && sizeof(Partial) * blocks * 4 < 16384);

__device__ __forceinline__ float bf16(uint16_t v) { return __bfloat162float(__ushort_as_bfloat16(v)); }

// 16 consecutive lanes work on 16 adjacent 64-weight packets. Each
// half-warp visits 16 distinct banks; the other half reads the same words.
template <int M, int Bits>
__device__ __forceinline__ void scan(const __nv_bfloat16 *x, const uint4 *low, const uint2 *high,
                                     const __half *scales, int vocab, uint32_t *act, float *logits) {
    int t = threadIdx.x, lane = t & 15;
    constexpr int groups = Bits == 2 ? 1 : 2;
    constexpr int limit = (1 << Bits) - 1;
    auto *bias = reinterpret_cast<float *>(act + M * pair_words);
    for (int j = 0; j < hidden / 64; j += 16) {
        for (int i = t; i < M * pair_words; i += blockDim.x) {
            int plane = i % 512;
            int src = (i / 512) * (hidden / 2) + j * 32 + (plane & 15) * 32 + plane / 16;
            act[i] = reinterpret_cast<const uint32_t *>(x)[src];
        }
        __syncthreads();
        // One half-warp per scale group avoids shared-bank conflicts.
        if (t < M * 32 * groups && (t & 31) < 16) {
            int g = t / 32 % groups, m = t / (32 * groups);
            float bsum = 0.f;
#pragma unroll
            for (int p = 0; p < 32 / groups; ++p) {
                uint32_t v = act[m * pair_words + (g * (32 / groups) + p) * 16 + lane];
                bsum += bf16(v) + bf16(v >> 16);
            }
            bias[(m * groups + g) * 16 + lane] = -(16.f + limit) * bsum;
        }
        __syncthreads();
        for (int slot = t / 16; slot < tile; slot += 16) {
            int row = (slot / 16 * blocks + blockIdx.x) * 16 + slot % 16;
            float total[M] = {};
            if (row < vocab) {
                int packet = row * (hidden / 64) + j + lane;
                uint4 q = __ldcs(low + packet);
                uint2 h = {};
                if (Bits == 3) h = __ldcs(high + packet);
#pragma unroll
                for (int group = 0; group < groups; ++group) {
                    float sum[M] = {};
#pragma unroll
                    for (int word = 0; word < 4 / groups; ++word) {
                        int w = group * (4 / groups) + word;
                        uint32_t l = w == 0 ? q.x : w == 1 ? q.y : w == 2 ? q.z : q.w;
                        uint32_t b = (w < 2 ? h.x : h.y) >> (16 * (w % 2));
                        unsigned lower = (l & 65535u) | ((b & 255u) << 16);
                        unsigned upper = (l >> 16) | ((b & 65280u) << 8);
#pragma unroll
                        for (int pair = 0; pair < 8; ++pair) {
                            unsigned packed =
                                Bits == 2 ? l >> (pair * 4) : (pair < 4 ? lower : upper) >> ((pair % 4) * 6);
                            int c0 = packed & limit, c1 = (packed >> Bits) & limit;
                            // Inject c into the FP32 mantissa to form 8+c exactly.
                            // The group bias converts 2*(8+c) back to 2*c-limit.
                            float a = __uint_as_float(0x41000000u | uint32_t(c0) << 20);
                            float z = __uint_as_float(0x41000000u | uint32_t(c1) << 20);
#pragma unroll
                            for (int m = 0; m < M; ++m) {
                                uint32_t v = act[m * pair_words + (w * 8 + pair) * 16 + lane];
                                sum[m] = fmaf(z, bf16(v >> 16), fmaf(a, bf16(v), sum[m]));
                            }
                        }
                    }
                    float scale = __half2float(scales[packet * groups + group]);
#pragma unroll
                    for (int m = 0; m < M; ++m)
                        total[m] =
                            fmaf(fmaf(2.f, sum[m], bias[(m * groups + group) * 16 + lane]), scale, total[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float value = total[m];
#pragma unroll
                for (int d = 8; d; d /= 2)
                    value += __shfl_down_sync(0xffffffff, value, d, 16);
                if (lane == 0) {
                    float &prev = logits[m * tile + slot];
                    prev = row < vocab ? (j == 0 ? value : prev + value) : -CUDART_INF_F;
                }
            }
        }
        __syncthreads();
    }
}

struct Item {
    float val;
    int id;
};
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
        float values[tile / 256];
#pragma unroll
        for (int j = 0; j < tile / 256; ++j)
            values[j] = plane[t + 256 * j];
        float peak = -CUDART_INF_F;
#pragma unroll
        for (int k = 0; k <= keep; ++k) {
            Item local = {values[0], t};
#pragma unroll
            for (int j = 1; j < tile / 256; ++j) {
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
                p->id[k] = best.val == -CUDART_INF_F
                               ? INT_MAX
                               : (best.id / 16 * blocks + blockIdx.x) * 16 + best.id % 16;
            }
#pragma unroll
            for (int j = 0; j < tile / 256; ++j)
                if (best.id == t + 256 * j) values[j] = -CUDART_INF_F;
        }
        float sum = 0.f;
        if (peak != -CUDART_INF_F) {
#pragma unroll
            for (int j = 0; j < tile / 256; ++j)
                sum += expf(values[j] - peak);
        }
        sum = block_sum(sum, reinterpret_cast<float *>(tmp));
        if (!t) p->tail_lse = sum == 0.f ? -CUDART_INF_F : peak + logf(sum);
        __syncthreads();
    }
}
} // namespace twostage

extern "C" __global__ void __launch_bounds__(256) __local_maxnreg__(48)
    tf_dfly_head_stage1_kernel(const __nv_bfloat16 *x, const uint4 *low, const uint2 *high,
                               const __half *scales, twostage::Partial *out, int vocab, int bits, int m) {
    using namespace twostage;
    extern __shared__ uint32_t act[];
    float *logits = reinterpret_cast<float *>(act + m * (pair_words + 32));
// Choose at launch shape granularity; the compiler can keep each stream's
// group accumulator in registers and load each compressed packet just once.
#define SCAN(M)                                                                                              \
    if (bits == 2)                                                                                           \
        scan<M, 2>(x, low, high, scales, vocab, act, logits);                                                \
    else                                                                                                     \
        scan<M, 3>(x, low, high, scales, vocab, act, logits)
    switch (m) {
    case 1: {
        SCAN(1);
        break;
    }
    case 2: {
        SCAN(2);
        break;
    }
    case 3: {
        SCAN(3);
        break;
    }
    default: {
        SCAN(4);
        break;
    }
    }
#undef SCAN
    collect(logits, out, m, reinterpret_cast<Item *>(act));
}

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
    static_assert(count == 128);
    __shared__ Item pool[count], tmp[8];
    int t = threadIdx.x, stream = blockIdx.x;
    partial += stream * blocks;
    x += stream * hidden;
    if (t < count) pool[t] = {partial[t / keep].score[t % keep], partial[t / keep].id[t % keep]};
    __syncthreads();
    for (int size = 2; size <= count; size *= 2) {
        for (int d = size / 2; d; d /= 2) {
            if (t < count / 2) {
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
