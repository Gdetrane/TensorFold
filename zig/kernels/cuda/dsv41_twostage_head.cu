#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math_constants.h>
#include <stdint.h>

namespace twostage {
// A rank interleaves 16-row stripes across 96 CTAs (two per GB10 SM).
// The standalone test also builds the one-CTA-per-SM geometry.
#ifndef DFLY_HEAD_BENCH_BLOCKS
#define DFLY_HEAD_BENCH_BLOCKS 96
#endif
constexpr int hidden = 5120, blocks = DFLY_HEAD_BENCH_BLOCKS, keep = 2;
static_assert(blocks == 48 || blocks == 96);
constexpr int max_vocab_rank = 64640;
constexpr int max_tile = ((max_vocab_rank + blocks * 16 - 1) / (blocks * 16)) * 16;
constexpr int max_rescore_k = 64;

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
__device__ __forceinline__ float bf16_lo(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t pair) { return __uint_as_float(pair & 0xffff0000u); }

template <int Bits, int P> __device__ __forceinline__ float unpack_weight(unsigned data) {
    constexpr uint32_t mask = uint32_t((1u << Bits) - 1u) << 20;
    constexpr int shift = 20 - Bits * P;
    uint32_t aligned = shift >= 0 ? (data << shift) : (data >> (-shift));
    return __uint_as_float((aligned & mask) | 0x41000000u);
}

struct Item {
    float val;
    int id;
};

__device__ __forceinline__ int stripe_row(int slot) {
    return (slot / 16 * blocks + blockIdx.x) * 16 + slot % 16;
}

__device__ __forceinline__ int compute_tile(int vocab) {
    if (vocab <= 0) return 0;
    int t = ((vocab + blocks * 16 - 1) / (blocks * 16)) * 16;
    return t > max_tile ? max_tile : t;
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
                                     const __half *scales, int vocab, int active_tile, Activation<M> *act,
                                     float *bias, float *logits) {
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
        for (int first = t / lanes; first < active_tile; first += (256 / lanes) * rows) {
            Packet packets[rows] = {};
            float sc[rows][groups] = {};
            float total[rows][M] = {};
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                int slot = first + r * (256 / lanes);
                int row = stripe_row(slot);
                int packet = row * (hidden / 64) + j + lane;
                if (row < vocab) {
                    packets[r].low = __ldcs(low + packet);
                    if (Bits == 3) {
                        packets[r].high = __ldcs(high + packet);
                        uint32_t raw_sc = __ldcs(reinterpret_cast<const uint32_t *>(scales) + packet);
                        sc[r][0] = __half2float(__ushort_as_half(uint16_t(raw_sc & 0xffffu)));
                        sc[r][1] = __half2float(__ushort_as_half(uint16_t(raw_sc >> 16)));
                    } else {
                        uint16_t raw_sc = __ldcs(reinterpret_cast<const uint16_t *>(scales) + packet);
                        sc[r][0] = __half2float(__ushort_as_half(raw_sc));
                    }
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
                        for (int p2 = 0; p2 < 4; ++p2) {
                            Activation<M> v = act[(w * 8 + half * 4 + p2) * lanes + lane];
                            float a0[M], a1[M];
#pragma unroll
                            for (int m = 0; m < M; ++m) {
                                a0[m] = bf16_lo(v.v[m]);
                                a1[m] = bf16_hi(v.v[m]);
                            }
#pragma unroll
                            for (int r = 0; r < rows; ++r) {
                                // 8+c is exact; the group bias removes the offset after the dot.
                                float w0 = p2 == 0   ? unpack_weight<Bits, 0>(data[r])
                                           : p2 == 1 ? unpack_weight<Bits, 2>(data[r])
                                           : p2 == 2 ? unpack_weight<Bits, 4>(data[r])
                                                     : unpack_weight<Bits, 6>(data[r]);
                                float w1 = p2 == 0   ? unpack_weight<Bits, 1>(data[r])
                                           : p2 == 1 ? unpack_weight<Bits, 3>(data[r])
                                           : p2 == 2 ? unpack_weight<Bits, 5>(data[r])
                                                     : unpack_weight<Bits, 7>(data[r]);
#pragma unroll
                                for (int m = 0; m < M; ++m) {
                                    sum[r][m] = fmaf(w0, a0[m], sum[r][m]);
                                    sum[r][m] = fmaf(w1, a1[m], sum[r][m]);
                                }
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    float scale = sc[r][g];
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
                    if (!lane && slot < active_tile) {
                        float &prev = logits[m * active_tile + slot];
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

template <int Chunks>
__device__ __forceinline__ void collect_chunks(float *logits, Partial *out, int m, int active_tile,
                                               Item *tmp) {
    int t = threadIdx.x;
    for (int s = 0; s < m; ++s) {
        float *plane = logits + s * active_tile;
        Partial *p = out + s * blocks + blockIdx.x;
        float values[Chunks];
#pragma unroll
        for (int j = 0; j < Chunks; ++j)
            values[j] = t + 256 * j < active_tile ? plane[t + 256 * j] : -CUDART_INF_F;
        float peak = -CUDART_INF_F;
#pragma unroll
        for (int k = 0; k <= keep; ++k) {
            Item local = {values[0], t};
#pragma unroll
            for (int j = 1; j < Chunks; ++j) {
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
            for (int j = 0; j < Chunks; ++j)
                if (best.id == t + 256 * j) values[j] = -CUDART_INF_F;
        }
        float sum = 0.f;
        if (peak != -CUDART_INF_F) {
#pragma unroll
            for (int j = 0; j < Chunks; ++j)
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
    __shared__ float bias[M * 2 * lanes], logits[M * max_tile];
    int active_tile = compute_tile(vocab);
    if (bits == 2)
        scan<M, 2>(x, low, high, scales, vocab, active_tile, scratch.act, bias, logits);
    else
        scan<M, 3>(x, low, high, scales, vocab, active_tile, scratch.act, bias, logits);
    if (active_tile <= 256)
        collect_chunks<1>(logits, out, M, active_tile, scratch.reductions);
    else if (active_tile <= 512)
        collect_chunks<2>(logits, out, M, active_tile, scratch.reductions);
    else
        collect_chunks<(max_tile + 255) / 256>(logits, out, M, active_tile, scratch.reductions);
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
DFLY_STAGE1(5, 64)
#undef DFLY_STAGE1

namespace twostage {
__device__ __forceinline__ int map_global_id(const int32_t *token_ids, int base, int row) {
    if (row == INT_MAX) return INT_MAX;
    return token_ids ? token_ids[row] : (base + row);
}

template <bool W8, int Stride>
__device__ __forceinline__ float row_dot_strided(const __nv_bfloat16 *x, const void *weights,
                                                 const float *scales, int row, int local_tid) {
    float sum = 0.f;
    for (int packet = local_tid; packet < hidden / 8; packet += Stride) {
        int i = row * (hidden / 8) + packet;
        uint4 v = reinterpret_cast<const uint4 *>(x)[packet];
        uint4 w = {};
        if (W8) {
            uint2 q = __ldcs(static_cast<const uint2 *>(weights) + i);
            w = make_uint4(q.x, q.y, 0, 0);
        } else {
            w = __ldcs(static_cast<const uint4 *>(weights) + i);
        }
        float scale = W8 ? __ldcs(scales + i / 16) : 1.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t a = j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
            uint32_t b = W8 ? ((j < 2 ? w.x : w.y) >> (16 * (j % 2)))
                            : (j == 0   ? w.x
                               : j == 1 ? w.y
                               : j == 2 ? w.z
                                        : w.w);
            float w0 = W8 ? float(int8_t(b)) * scale : bf16_lo(b);
            float w1 = W8 ? float(int8_t(b >> 8)) * scale : bf16_hi(b);
            sum = fmaf(bf16_hi(a), w1, fmaf(bf16_lo(a), w0, sum));
        }
    }
    return warp_sum(sum);
}

template <bool W8>
__device__ __forceinline__ float row_dot(const __nv_bfloat16 *x, const void *weights, const float *scales,
                                         int row) {
    return row_dot_strided<W8, 32>(x, weights, scales, row, threadIdx.x & 31);
}

__device__ __forceinline__ void rescore_impl(const __nv_bfloat16 *x, const void *weights, const float *scales,
                                             const Partial *partial, const int32_t *token_ids,
                                             float *scratch_scores, uint32_t *arrive_count, Top1 *out,
                                             Top1 *out_topk, int base, int k, float skip_margin,
                                             int topk_stream, int top_k, int stream, int cta, int num_ctas) {
    constexpr int count = blocks * keep;
    constexpr int padded = blocks == 96 ? 256 : 128;
    static_assert(count <= padded && padded / 2 < count);
    __shared__ Item pool[padded], tmp[8];
    __shared__ float warp_smem[8];
    __shared__ int last_cta;
    int t = threadIdx.x;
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

    // Opt-in Stage-1 Margin Early-Accept: skip scattered stage-2 row reads when top-1
    // already clears top-2 by > skip_margin (preserving exact stage-1 LSE).
    // Disabled on the topk_stream when multi-item top-K (>1) is requested so runners-up stay exact.
    bool want_topk_multi = (out_topk != nullptr && stream == topk_stream && top_k > 1);
    bool early_accept = (skip_margin > 0.f) && !want_topk_multi && pool[0].id != INT_MAX &&
                        (pool[1].id == INT_MAX || (pool[0].val - pool[1].val) > skip_margin);
    if (early_accept) {
        if (cta != 0) return;
        Item winner = pool[0];
        float a = t < count ? pool[t].val : -CUDART_INF_F;
        float c = t < blocks ? partial[t].tail_lse : -CUDART_INF_F;
        float peak = block_best({fmaxf(c, a), t}, tmp).val;
        float sum = block_sum(expf(a - peak) + expf(c - peak), reinterpret_cast<float *>(tmp));
        if (!t) {
            Top1 rec = {winner.val, map_global_id(token_ids, base, winner.id), peak + logf(sum), 0};
            if (out) out[stream] = rec;
            if (out_topk && stream == topk_stream && top_k == 1) out_topk[0] = rec;
        }
        return;
    }

    int rows_per_cta = (k + num_ctas - 1) / num_ctas;
    int row_lo = cta * rows_per_cta;
    int row_hi = row_lo + rows_per_cta;
    if (row_hi > k) row_hi = k;

    if (num_ctas == 1) {
        for (int i = t / 32; i < k; i += 8) {
            int row = pool[i].id;
            if (row == INT_MAX) continue;
            float sum =
                scales ? row_dot<true>(x, weights, scales, row) : row_dot<false>(x, weights, nullptr, row);
            if (!(t & 31)) pool[i].val = sum;
        }
        __syncthreads();
    } else {
        float *stream_scores = scratch_scores + stream * max_rescore_k;
        if (rows_per_cta == 1) {
            int row = (row_lo < row_hi) ? pool[row_lo].id : INT_MAX;
            float wsum = 0.f;
            if (row != INT_MAX) {
                wsum = scales ? row_dot_strided<true, 256>(x, weights, scales, row, t)
                              : row_dot_strided<false, 256>(x, weights, nullptr, row, t);
            }
            if (!(t & 31)) warp_smem[t / 32] = wsum;
            __syncthreads();
            if (!t && row != INT_MAX) {
                float tot = 0.f;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    tot += warp_smem[w];
                stream_scores[row_lo] = tot;
            }
        } else if (rows_per_cta == 2) {
            int r = t / 128;
            int idx = row_lo + r;
            int row = (idx < row_hi) ? pool[idx].id : INT_MAX;
            float wsum = 0.f;
            if (row != INT_MAX) {
                wsum = scales ? row_dot_strided<true, 128>(x, weights, scales, row, t & 127)
                              : row_dot_strided<false, 128>(x, weights, nullptr, row, t & 127);
            }
            if (!(t & 31)) warp_smem[t / 32] = wsum;
            __syncthreads();
            if (!t) {
                for (int rr = 0; rr < 2; ++rr) {
                    int idx_r = row_lo + rr;
                    if (idx_r < row_hi && pool[idx_r].id != INT_MAX) {
                        float tot = 0.f;
#pragma unroll
                        for (int w = 0; w < 4; ++w)
                            tot += warp_smem[rr * 4 + w];
                        stream_scores[idx_r] = tot;
                    }
                }
            }
        } else if (rows_per_cta == 4) {
            int r = t / 64;
            int idx = row_lo + r;
            int row = (idx < row_hi) ? pool[idx].id : INT_MAX;
            float wsum = 0.f;
            if (row != INT_MAX) {
                wsum = scales ? row_dot_strided<true, 64>(x, weights, scales, row, t & 63)
                              : row_dot_strided<false, 64>(x, weights, nullptr, row, t & 63);
            }
            if (!(t & 31)) warp_smem[t / 32] = wsum;
            __syncthreads();
            if (!t) {
                for (int rr = 0; rr < 4; ++rr) {
                    int idx_r = row_lo + rr;
                    if (idx_r < row_hi && pool[idx_r].id != INT_MAX) {
                        stream_scores[idx_r] = warp_smem[rr * 2] + warp_smem[rr * 2 + 1];
                    }
                }
            }
        } else {
            for (int idx = row_lo + t / 32; idx < row_hi; idx += 8) {
                int row = pool[idx].id;
                if (row == INT_MAX) continue;
                float sum = scales ? row_dot<true>(x, weights, scales, row)
                                   : row_dot<false>(x, weights, nullptr, row);
                if (!(t & 31)) pool[idx].val = sum;
            }
            __syncthreads();
            if (!t) {
                for (int idx = row_lo; idx < row_hi; ++idx) {
                    if (pool[idx].id != INT_MAX) stream_scores[idx] = pool[idx].val;
                }
            }
        }

        if (!t) {
            __threadfence();
            unsigned prev = atomicAdd(arrive_count + stream, 1u);
            if (prev == unsigned(num_ctas - 1)) {
                arrive_count[stream] = 0u;
                __threadfence();
                last_cta = 1;
            } else {
                last_cta = 0;
            }
        }
        __syncthreads();
        if (!last_cta) return;
        if (t < k && pool[t].id != INT_MAX) {
            pool[t].val = __ldcg(stream_scores + t);
        }
        __syncthreads();
    }

    Item winner = block_best(t < k ? pool[t] : Item{-CUDART_INF_F, INT_MAX}, tmp);
    float a = t < count ? pool[t].val : -CUDART_INF_F;
    float c = t < blocks ? partial[t].tail_lse : -CUDART_INF_F;
    float peak = block_best({fmaxf(c, a), t}, tmp).val;
    float sum = block_sum(expf(a - peak) + expf(c - peak), reinterpret_cast<float *>(tmp));
    float lse = peak + logf(sum);
    if (out && !t) out[stream] = {winner.val, map_global_id(token_ids, base, winner.id), lse, 0};
    if (out_topk && stream == topk_stream && top_k > 0) {
        Item cur = t < k ? pool[t] : Item{-CUDART_INF_F, INT_MAX};
        for (int j = 0; j < top_k; ++j) {
            Item best = (j == 0) ? winner : block_best(cur, tmp);
            if (!t) out_topk[j] = {best.val, map_global_id(token_ids, base, best.id), lse, 0};
            if (cur.id == best.id) cur = {-CUDART_INF_F, INT_MAX};
        }
    }
}
} // namespace twostage

extern "C" __global__ void __launch_bounds__(256) __local_maxnreg__(48)
    tf_dfly_head_rescore_top1_kernel(const __nv_bfloat16 *x, const void *weights, const float *scales,
                                     const twostage::Partial *partial, twostage::Top1 *out, int base, int k) {
    twostage::rescore_impl(x, weights, scales, partial, nullptr, nullptr, nullptr, out, nullptr, base, k,
                           0.f, -1, 0, blockIdx.x, 0, 1);
}

extern "C" __global__ void __launch_bounds__(256) __local_maxnreg__(48)
    tf_dfly_head_rescore_top1_v2_kernel(const __nv_bfloat16 *x, const void *weights, const float *scales,
                                        const twostage::Partial *partial, const int32_t *token_ids,
                                        float *scratch_scores, uint32_t *arrive_count, twostage::Top1 *out,
                                        twostage::Top1 *out_topk, int base, int k, float skip_margin,
                                        int topk_stream, int top_k) {
    twostage::rescore_impl(x, weights, scales, partial, token_ids, scratch_scores, arrive_count, out,
                           out_topk, base, k, skip_margin, topk_stream, top_k, blockIdx.y, blockIdx.x,
                           gridDim.x);
}
