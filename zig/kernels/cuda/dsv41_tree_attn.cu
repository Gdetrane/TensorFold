// r37 v2: Zero-sync on-GPU batched Markov tree builder + zero-copy tree indexer/attention kernels.
// All kernels target sm_121 (Blackwell GB10) and sm_75 (RTX 2070 SUPER) with 0 B stack and 0 spills.
#include <cuda_fp16.h>
#include <stdint.h>
#include <math_constants.h>

struct TreeRow {
    int pos, mask, slot, parent, base;
};

struct TreeLeaves {
    int num_leaves, q0, slot_base, pad;
    int leaf_mask[16];
    int leaf_depth[16];
};

// A partial and an all-gather record. PAD makes this three 16-byte RDMA words (48 B).
struct TreeStats {
    float val[4];
    unsigned id[4];
    float maximum, mass;
    unsigned pad[2];
};

struct PoolNode {
    float score;
    float prob;
    unsigned token;
    int meta; // (parent_pool + 1) | (depth << 8) | (rank << 16)
};

// Global device workspace for zero-sync on-GPU level-synchronous tree expansion (~2.9 KB).
struct TreeBuildState {
    long long batch_tokens[16];
    float batch_scores[16];
    int batch_pool_idx[16];
    int batch_count;
    int primary_batch_slot;
    int pool_len;
    int pad;
    PoolNode pool[80];
    PoolNode next_level[64];
    int pool_to_tree[80];
};

// Compact finished tree returned to host in a single D2H transfer (216 B).
struct TreePackedOut {
    int len;
    int pad;
    unsigned tokens[16];
    float p_draft[16];
    unsigned short mask[16];
    signed char parents[16];
    unsigned char depths[16];
    unsigned char ranks[16];
};

struct TreePlane {
    const unsigned* src;
    unsigned* dst;
    int words, kind;
};
enum { Ring, Raw, Compressed1, Compressed2, Taps };

struct Commit {
    int q0, slot, base, end, ring_rows, raw_rows, n, path[6];
};

namespace {

__device__ __forceinline__ int ancestor_at(unsigned mask, int depth) {
    while (depth-- > 0) mask &= mask - 1;
    return __ffs(mask) - 1;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<unsigned>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    unsigned bias = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

__device__ __forceinline__ float decode_e2m1(unsigned nib) {
    unsigned mag = nib & 7u;
    unsigned e = mag >> 1;
    unsigned m = mag & 1u;
    float v = (e == 0u) ? (0.5f * static_cast<float>(m))
                        : ((1.0f + 0.5f * static_cast<float>(m)) * static_cast<float>(1u << (e - 1u)));
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float decode_e4m3fn(unsigned b) {
    unsigned sign = (b >> 7) & 1u;
    unsigned exp = (b >> 3) & 0xfu;
    unsigned mant = b & 0x7u;
    float v;
    if (exp == 0u) {
        v = static_cast<float>(mant) * (1.0f / 512.0f);
    } else if (exp == 15u && mant == 7u) {
        return CUDART_NAN_F;
    } else {
        v = __uint_as_float(((exp + 120u) << 23) | (mant << 20));
    }
    return sign ? -v : v;
}

__device__ __forceinline__ float decode_e8m0(unsigned b) {
    return __uint_as_float(b << 23);
}

__device__ __forceinline__ long long index_key(float sc, int col) {
    unsigned bits = (sc == 0.0f) ? 0u : __float_as_uint(sc);
    int ibits = static_cast<int>(bits);
    int ordered = (ibits < 0) ? (ibits ^ 0x7fffffff) : ibits;
    return (static_cast<long long>(ordered) << 32) |
           static_cast<long long>(0xffffffffu - static_cast<unsigned>(col));
}

__device__ __forceinline__ unsigned long long rank_key(float x, unsigned id) {
    unsigned bits = __float_as_uint(x == 0.0f ? 0.0f : x);
    unsigned ordered = bits ^ ((bits >> 31) ? ~0u : (1u << 31));
    return (static_cast<unsigned long long>(ordered) << 32) | ~id;
}

__device__ __forceinline__ float rank_value(unsigned long long k) {
    unsigned high = static_cast<unsigned>(k >> 32);
    return __uint_as_float(high ^ ((high >> 31) ? (1u << 31) : ~0u));
}

__device__ __forceinline__ unsigned long long warp_best(unsigned long long v) {
    for (int step = 16; step; step >>= 1) v = max(v, __shfl_xor_sync(~0u, v, step));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int step = 16; step; step >>= 1) v += __shfl_xor_sync(~0u, v, step);
    return v;
}

template <bool merge>
__device__ __forceinline__ void block_reduce_stats(const TreeStats* part, int n, int prefix,
                                                   float score, TreeStats* dst) {
    __shared__ unsigned long long winners[8];
    __shared__ float sums[8], maximum;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int i = blockIdx.x * 256 + tid;
    unsigned long long best = 0;
    int rank = 0;
    if (i < n) best = merge ? rank_key(part[i].val[0], part[i].id[0]) : rank_key(score, prefix + i);
    for (int j = 0; j < 4; ++j) {
        auto w = warp_best(best);
        if (!lane) winners[warp] = w;
        __syncthreads();
        auto k = warp_best(lane < 8 ? winners[lane] : 0ull);
        if (!tid) {
            dst->val[j] = k ? rank_value(k) : -CUDART_INF_F;
            dst->id[j] = ~static_cast<unsigned>(k);
            if (!j) maximum = dst->maximum = rank_value(k);
        }
        if (best == k && i < n) {
            ++rank;
            best = (merge && rank < 4) ? rank_key(part[i].val[rank], part[i].id[rank]) : 0;
        }
        __syncthreads();
    }
    float s = 0.0f;
    if (i < n) s = merge ? part[i].mass * expf(part[i].maximum - maximum) : expf(score - maximum);
    s = warp_sum(s);
    if (!lane) sums[warp] = s;
    __syncthreads();
    s = warp_sum(lane < 8 ? sums[lane] : 0.0f);
    if (!tid) {
        dst->mass = s;
        dst->pad[0] = dst->pad[1] = 0;
    }
}

__device__ __forceinline__ int pack_meta(int parent_pool, int depth, int rank) {
    return (parent_pool + 1) | (depth << 8) | (rank << 16);
}
__device__ __forceinline__ int meta_parent(int meta) { return (meta & 0xff) - 1; }
__device__ __forceinline__ int meta_depth(int meta) { return (meta >> 8) & 0xff; }
__device__ __forceinline__ int meta_rank(int meta) { return (meta >> 16) & 0xff; }

__device__ __forceinline__ float score_one_index_tail(
    const uint16_t* q_row, const uint16_t* w_row,
    const uint8_t* tree_codes, const uint8_t* tree_scales,
    int node, float* k_buf, float* h_sum) {
    int tid = threadIdx.x;
    if (tid < 64) {
        unsigned cb = tree_codes[size_t(node) * 64 + tid];
        const uint8_t* sc = tree_scales + size_t(node) * 4;
        float s_lo = decode_e8m0(sc[tid >> 5]);
        float s_hi = decode_e8m0(sc[2 + (tid >> 5)]);
        k_buf[tid] = bf16_to_f32(f32_to_bf16_rn(decode_e2m1(cb & 15u) * s_lo));
        k_buf[64 + tid] = bf16_to_f32(f32_to_bf16_rn(decode_e2m1(cb >> 4) * s_hi));
    }
    __syncthreads();
    // 128 threads = 32 heads x 4 threads/head (32 dims/thread)
    int h = tid >> 2;
    int sub = tid & 3;
    int d0 = sub * 32;
    const uint16_t* qh = q_row + h * 128 + d0;
    float dot = 0.0f;
#pragma unroll 4
    for (int j = 0; j < 32; ++j) {
        dot += bf16_to_f32(qh[j]) * k_buf[d0 + j];
    }
    dot += __shfl_xor_sync(~0u, dot, 1);
    dot += __shfl_xor_sync(~0u, dot, 2);
    if (sub == 0) {
        h_sum[h] = fmaxf(dot, 0.0f) * bf16_to_f32(w_row[h]);
    }
    __syncthreads();
    float sc_val = 0.0f;
    if (tid < 32) {
        sc_val = warp_sum(h_sum[tid]);
    }
    return sc_val;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Leaf-deduplicated window ring view (grid = (window + max_depth + 1, 1, 1), block = 64).
// Reads each live history row ONCE from L2 and broadcasts to all num_leaves (typically 1..3)
// 144-row views so stock _sparse_attn_part sees exact ancestor windows without mod-128 aliasing.
// ---------------------------------------------------------------------------
extern "C" __global__ void tf_tree_window_leaves(
    const uint4* __restrict__ history, const uint4* __restrict__ tree,
    uint4* __restrict__ view, const TreeLeaves* __restrict__ leaves,
    int window, int ring_rows, int vectors) {
    int q0 = leaves->q0;
    int pos = q0 - window + 1 + static_cast<int>(blockIdx.x);
    if (pos < 0) return;
    int slot = pos % ring_rows;
    int n_leaves = leaves->num_leaves;
    if (pos < q0) {
        const uint4* src = history + static_cast<size_t>(leaves->slot_base + slot) * vectors;
        for (int j = threadIdx.x; j < vectors; j += blockDim.x) {
            uint4 v = src[j];
            for (int l = 0; l < n_leaves; ++l) {
                view[static_cast<size_t>(l * ring_rows + slot) * vectors + j] = v;
            }
        }
    } else {
        int depth = pos - q0;
        for (int l = 0; l < n_leaves; ++l) {
            if (depth <= leaves->leaf_depth[l]) {
                int node = ancestor_at(static_cast<unsigned>(leaves->leaf_mask[l]), depth);
                const uint4* src = tree + static_cast<size_t>((q0 + node) % ring_rows) * vectors;
                uint4* dst = view + static_cast<size_t>(l * ring_rows + slot) * vectors;
                for (int j = threadIdx.x; j < vectors; j += blockDim.x) dst[j] = src[j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Zero-copy indexer tail scoring (grid = (R, 1, 1), block = (128, 1, 1)).
// Stock _index_score scores live history [0 .. hist_vis - 1] directly in-place;
// this kernel scores ONLY the <= 6 tree tail groups [hist_vis .. vis[r] - 1].
// keys_mode == 0: writes FP32 scores into out_f32 (candidate_source).
// keys_mode == 1: writes int64 keys into out_keys, applies optional cand mask,
//                 and updates tmax (including DEAD_PAD tile initialization).
// ---------------------------------------------------------------------------
extern "C" __global__ void tf_tree_index_tail(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ w,
    const uint8_t* __restrict__ tree_codes, const uint8_t* __restrict__ tree_scales,
    const uint8_t* __restrict__ cand, int cand_stride, int cand_block,
    const TreeRow* __restrict__ rows, float* __restrict__ out_f32,
    long long* __restrict__ out_keys, long long* __restrict__ tmax,
    int nb, int nt, int ratio, int keys_mode, int has_cand, int has_tmax, int dead_pad,
    int first_row) {
    __shared__ float k_buf[128];
    __shared__ float h_sum[32];

    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int q0 = rows[0].pos;
    int hist_vis = q0 / ratio;
    TreeRow row = rows[first_row + r];
    int vis_r = (row.pos + 1) / ratio;
    int tail_n = vis_r - hist_vis;
    if (tail_n <= 0) return;

    // When DEAD_PAD is active on stock _index_score, any 64-tile with b*64 >= hist_vis
    // was skipped (keys uninitialized, tmax = INT64_MIN). Initialize touched tail tiles.
    if (keys_mode && dead_pad) {
        int b0 = hist_vis >> 6;
        int b1 = (vis_r - 1) >> 6;
        for (int b = b0; b <= b1; ++b) {
            if ((b << 6) >= hist_vis) {
                if (tid < 64) {
                    int j = (b << 6) + tid;
                    if (j < nb) out_keys[static_cast<size_t>(r) * nb + j] = index_key(-CUDART_INF_F, j);
                }
                if (tid == 0 && has_tmax) {
                    tmax[static_cast<size_t>(r) * nt + b] = index_key(-CUDART_INF_F, b << 6);
                }
            }
        }
        __syncthreads();
    }

    const uint16_t* q_row = q + static_cast<size_t>(r) * 32 * 128;
    const uint16_t* w_row = w + static_cast<size_t>(r) * 32;
    for (int k = 0; k < tail_n; ++k) {
        int t = hist_vis + k;
        if (t >= nb) break;
        int end = (t + 1) * ratio - 1;
        int node = ancestor_at(static_cast<unsigned>(row.mask), end - q0);
        float sc = score_one_index_tail(q_row, w_row, tree_codes, tree_scales, node, k_buf, h_sum);
        if (tid == 0) {
            if (keys_mode) {
                if (has_cand) {
                    unsigned keep = cand[static_cast<size_t>(r) * cand_stride + (t / cand_block)];
                    if (!keep) sc = -CUDART_INF_F;
                }
                long long kv = index_key(sc, t);
                out_keys[static_cast<size_t>(r) * nb + t] = kv;
                if (has_tmax) {
                    int b = t >> 6;
                    long long cur = tmax[static_cast<size_t>(r) * nt + b];
                    if (kv > cur) tmax[static_cast<size_t>(r) * nt + b] = kv;
                }
            } else {
                out_f32[static_cast<size_t>(r) * nb + t] = sc;
            }
        }
        __syncthreads();
    }
}

// Zero-copy indexer tail for candidate-block mode (_index_score_cand, nb > 16384).
// Grid = (R, 1, 1), block = (128, 1, 1).
extern "C" __global__ void tf_tree_index_tail_cand(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ w,
    const uint8_t* __restrict__ tree_codes, const uint8_t* __restrict__ tree_scales,
    const int* __restrict__ cblk, int nblk, int cb,
    const TreeRow* __restrict__ rows, long long* __restrict__ out_keys,
    int nb, int ratio, int first_row) {
    __shared__ float k_buf[128];
    __shared__ float h_sum[32];
    __shared__ long long tail_kv[6];

    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int q0 = rows[0].pos;
    int hist_vis = q0 / ratio;
    TreeRow row = rows[first_row + r];
    int vis_r = (row.pos + 1) / ratio;
    int tail_n = vis_r - hist_vis;
    if (tail_n <= 0) return;
    if (tail_n > 6) tail_n = 6;

    const uint16_t* q_row = q + static_cast<size_t>(r) * 32 * 128;
    const uint16_t* w_row = w + static_cast<size_t>(r) * 32;
    for (int k = 0; k < tail_n; ++k) {
        int t = hist_vis + k;
        int end = (t + 1) * ratio - 1;
        int node = ancestor_at(static_cast<unsigned>(row.mask), end - q0);
        float sc = score_one_index_tail(q_row, w_row, tree_codes, tree_scales, node, k_buf, h_sum);
        if (tid == 0) {
            tail_kv[k] = (t < nb) ? index_key(sc, t) : index_key(-CUDART_INF_F, t);
        }
        __syncthreads();
    }

    int nout = nblk * cb;
    const int* blk_row = cblk + static_cast<size_t>(r) * nblk;
    long long* dst_row = out_keys + static_cast<size_t>(r) * nout;
    for (int bi = tid; bi < nblk; bi += blockDim.x) {
        int blk = blk_row[bi];
        if (blk < 0) continue;
        int t0 = blk * cb;
        if (t0 + cb <= hist_vis || t0 >= vis_r) continue;
        for (int off = 0; off < cb; ++off) {
            int t = t0 + off;
            if (t >= hist_vis && t < vis_r && t < nb) {
                dst_row[bi * cb + off] = tail_kv[t - hist_vis];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Zero-copy compressed picks filter + tail fold into split 0 of (PM, PL, PO).
// ---------------------------------------------------------------------------
// Grid = (R, 1, 1), block = (256, 1, 1).
extern "C" __global__ void tf_tree_filter_picks(
    const long long* __restrict__ picks, long long* __restrict__ hist_picks,
    int* __restrict__ tail_nodes, int* __restrict__ tail_counts,
    const TreeRow* __restrict__ rows, int width, int ratio, int first_row) {
    __shared__ int count_s;
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    if (tid == 0) count_s = 0;
    __syncthreads();

    int q0 = rows[0].pos;
    TreeRow row = rows[first_row + r];
    const long long* src = picks + static_cast<size_t>(r) * width;
    long long* dst = hist_picks + static_cast<size_t>(r) * width;
    int* tnodes = tail_nodes + r * 6;

    for (int j = tid; j < width; j += blockDim.x) {
        long long raw = src[j];
        int ix = static_cast<int>(raw);
        int end = (ix + 1) * ratio - 1;
        if (ix >= 0 && end <= row.pos) {
            if (end < q0) {
                dst[j] = raw;
            } else {
                dst[j] = -1;
                int slot = atomicAdd(&count_s, 1);
                if (slot < 6) {
                    tnodes[slot] = ancestor_at(static_cast<unsigned>(row.mask), end - q0);
                }
            }
        } else {
            dst[j] = -1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        tail_counts[r] = count_s < 6 ? count_s : 6;
    }
}

// Fold the <= 6 tree tail FP4 (E2M1 + E4M3FN) compressed keys directly into split 0 of (PM, PL, PO).
// Grid = (R, H / 16, 1), block = (256, 1, 1) (8 warps, 2 heads/warp, HD = 512).
extern "C" __global__ void tf_tree_attn_tail_comp(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ tree_codes,
    const uint8_t* __restrict__ tree_scales, const int* __restrict__ tail_nodes,
    const int* __restrict__ tail_counts, float* __restrict__ pm, float* __restrict__ pl,
    float* __restrict__ po, int h_total, float scale) {
    __shared__ float k_smem[6][512];
    __shared__ float s_smem[16][6];

    int r = static_cast<int>(blockIdx.x);
    int count = tail_counts[r];
    if (count <= 0) return;

    int hb = static_cast<int>(blockIdx.y);
    int groups = static_cast<int>(gridDim.y);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const int* tnodes = tail_nodes + r * 6;
    for (int k = 0; k < count; ++k) {
        int node = tnodes[k];
        unsigned cb = tree_codes[size_t(node) * 256 + tid];
        const uint8_t* sc = tree_scales + size_t(node) * 32;
        float s_lo = decode_e4m3fn(sc[tid >> 4]);
        float s_hi = decode_e4m3fn(sc[16 + (tid >> 4)]);
        k_smem[k][tid] = bf16_to_f32(f32_to_bf16_rn(decode_e2m1(cb & 15u) * s_lo));
        k_smem[k][256 + tid] = bf16_to_f32(f32_to_bf16_rn(decode_e2m1(cb >> 4) * s_hi));
    }
    __syncthreads();

    int base = (r * groups + hb) * 8; // split 0 of SPLITS=8
    for (int hi = 0; hi < 2; ++hi) {
        int h_local = warp * 2 + hi;
        int h = hb * 16 + h_local;
        const uint16_t* qh = q + static_cast<size_t>(r * h_total + h) * 512;

        float q_reg[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            q_reg[j] = bf16_to_f32(qh[lane + j * 32]);
        }

        int idx_h = base * 16 + h_local;
        float m0 = pm[idx_h];
        float l0 = pl[idx_h];
        float m_new = m0;

        for (int k = 0; k < count; ++k) {
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                dot += q_reg[j] * k_smem[k][lane + j * 32];
            }
            float sc = warp_sum(dot) * scale;
            if (lane == 0) s_smem[h_local][k] = sc;
            m_new = fmaxf(m_new, sc);
        }
        __syncwarp();

        float alpha0 = (l0 > 0.0f) ? expf(m0 - m_new) : 0.0f;
        float l_new = l0 * alpha0;
        for (int k = 0; k < count; ++k) {
            float w = expf(s_smem[h_local][k] - m_new);
            l_new += w;
            __syncwarp();
            if (lane == 0) s_smem[h_local][k] = bf16_to_f32(f32_to_bf16_rn(w));
        }
        __syncwarp();

        float* po_h = po + static_cast<size_t>(idx_h) * 512;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int d = lane + j * 32;
            float acc = po_h[d] * alpha0;
            for (int k = 0; k < count; ++k) {
                acc += s_smem[h_local][k] * k_smem[k][d];
            }
            po_h[d] = acc;
        }
        if (lane == 0) {
            pm[idx_h] = m_new;
            pl[idx_h] = l_new;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Zero-sync on-GPU level-synchronous batched Markov tree builder.
// ---------------------------------------------------------------------------
// Grid = (1, 1, 1), block = (32, 1, 1).
extern "C" __global__ void tf_tree_build_init(
    const long long* __restrict__ dr_out, TreeBuildState* __restrict__ st,
    int cached_pad_tok, int max_batch) {
    int tid = threadIdx.x;
    if (tid == 0) {
        st->batch_tokens[0] = dr_out[0];
        st->batch_scores[0] = 1.0f;
        st->batch_pool_idx[0] = -1;
        st->batch_count = 1;
        st->primary_batch_slot = 0;
        st->pool_len = 0;
    }
    if (tid > 0 && tid < max_batch) {
        st->batch_tokens[tid] = static_cast<long long>(cached_pad_tok);
        st->batch_scores[tid] = 0.0f;
        st->batch_pool_idx[tid] = -2;
    }
}

// Grid = (n_tiles, W), block = (256, 1, 1). Inactive batch slots exit on line 1.
extern "C" __global__ void tf_tree_markov_tiles_batch(
    const float* __restrict__ base, const __half* __restrict__ stage,
    const __half* __restrict__ cache, const int* __restrict__ slots,
    const TreeBuildState* __restrict__ st, int cols, int prefix,
    TreeStats* __restrict__ out, int n_tiles) {
    int b = static_cast<int>(blockIdx.y);
    if (b >= st->batch_count) return;
    int prev = static_cast<int>(st->batch_tokens[b]);
    int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    int slot = slots[prev];
    const __half* bias = slot < 0 ? (stage + static_cast<size_t>(b) * cols)
                                  : (cache + static_cast<size_t>(slot) * cols);
    float score = i < cols ? base[i] + __half2float(bias[i]) : -CUDART_INF_F;
    block_reduce_stats<false>(nullptr, cols, prefix, score, out + static_cast<size_t>(b) * n_tiles + blockIdx.x);
}

// Grid = (1, W), block = (256, 1, 1). Inactive batch slots exit on line 1.
extern "C" __global__ void tf_tree_markov_rank_batch(
    const TreeStats* __restrict__ part, const TreeBuildState* __restrict__ st,
    int n_tiles, TreeStats* __restrict__ out) {
    int b = static_cast<int>(blockIdx.y);
    if (b >= st->batch_count) return;
    block_reduce_stats<true>(part + static_cast<size_t>(b) * n_tiles, n_tiles, 0, 0, out + b);
}

// Merge TP2 gathered ranks[2][W], prune/stage next level's batch, write exact primary dr_out[level+1],
// and on finalize != 0 emit exact best-first TreePackedOut.
// Grid = (1, 1, 1), block = (32, 1, 1).
extern "C" __global__ void tf_tree_build_step(
    const TreeStats* __restrict__ ranks, TreeBuildState* __restrict__ st,
    long long* __restrict__ dr_out, TreePackedOut* __restrict__ out,
    int level, int w_cur, int w_next, float tau, int max_draft, int max_branch,
    int cached_pad_tok, int finalize) {
    if (threadIdx.x != 0) return;

    int active = st->batch_count;
    int children = (level == 0) ? 4 : max_branch;
    int n_next = 0;
    unsigned prim_tok = 0;
    int prim_next_idx = -1;

    for (int b = 0; b < active; ++b) {
        const TreeStats& s0 = ranks[b];
        const TreeStats& s1 = ranks[w_cur + b];
        float maximum = fmaxf(s0.maximum, s1.maximum);
        float mass = s0.mass * expf(s0.maximum - maximum) + s1.mass * expf(s1.maximum - maximum);
        float inv_mass = (mass > 0.0f) ? (1.0f / mass) : 0.0f;

        int at0 = 0, at1 = 0;
        int p_pool = st->batch_pool_idx[b];
        float p_score = st->batch_scores[b];
        bool is_primary = (b == st->primary_batch_slot);

        for (int j = 0; j < children; ++j) {
            float a = s0.val[at0];
            float bv = s1.val[at1];
            unsigned id0 = s0.id[at0];
            unsigned id1 = s1.id[at1];
            bool pick1 = (bv > a) || (a == bv && id1 < id0);
            float val = pick1 ? bv : a;
            unsigned tok = pick1 ? id1 : id0;
            if (pick1) ++at1; else ++at0;

            float prob = expf(val - maximum) * inv_mass;
            if (is_primary && j == 0) {
                prim_tok = tok;
                dr_out[level + 1] = static_cast<long long>(tok);
            }
            if (p_pool == -2) break; // primary-only tracker for dr_out; do not add to tree pool

            float c_score = p_score * prob;
            bool forced = (level == 0 && j == 0);
            if ((c_score >= tau || forced) && n_next < 64) {
                if (is_primary && j == 0) prim_next_idx = n_next;
                PoolNode pn;
                pn.score = c_score;
                pn.prob = prob;
                pn.token = tok;
                pn.meta = pack_meta(p_pool, level + 1, j);
                st->next_level[n_next++] = pn;
            }
        }
    }

    // Keep top-min(n_next, max_draft) candidates at depth level + 1 (stable tie-break by index).
    int keep = n_next < max_draft ? n_next : max_draft;
    int next_active = 0;
    int new_prim_slot = -1;

    for (int k = 0; k < keep; ++k) {
        int best = -1;
        for (int i = 0; i < n_next; ++i) {
            if (st->next_level[i].meta < 0) continue; // already taken
            if (best < 0 || st->next_level[i].score > st->next_level[best].score) {
                best = i;
            }
        }
        if (best < 0) break;
        PoolNode chosen = st->next_level[best];
        st->next_level[best].meta = -1; // mark taken

        int pool_idx = st->pool_len;
        if (pool_idx < 80) {
            st->pool[pool_idx] = chosen;
            st->pool_len = pool_idx + 1;
            if (!finalize) {
                st->batch_tokens[next_active] = static_cast<long long>(chosen.token);
                st->batch_scores[next_active] = chosen.score;
                st->batch_pool_idx[next_active] = pool_idx;
                if (best == prim_next_idx) new_prim_slot = next_active;
                ++next_active;
            }
        }
    }

    if (!finalize) {
        // Always keep the rank-0 primary chain alive in the batch so dr_out[1..steps] is exact.
        if (new_prim_slot < 0) {
            st->batch_tokens[next_active] = static_cast<long long>(prim_tok);
            st->batch_scores[next_active] = 0.0f;
            st->batch_pool_idx[next_active] = -2;
            new_prim_slot = next_active;
            ++next_active;
        }
        st->primary_batch_slot = new_prim_slot;
        st->batch_count = next_active;
        for (int i = next_active; i < w_next; ++i) {
            st->batch_tokens[i] = static_cast<long long>(cached_pad_tok);
            st->batch_scores[i] = 0.0f;
            st->batch_pool_idx[i] = -2;
        }
        return;
    }

    // Finalize: exact greedy best-first selection of up to max_draft nodes from st->pool.
    // Tie-break (parent_tree_idx ASC, rank ASC) reproduces v1 insertion-order queue identically.
    int plen = st->pool_len;
    for (int i = 0; i < plen; ++i) st->pool_to_tree[i] = -1;

    out->len = 1;
    out->pad = 0;
    out->tokens[0] = static_cast<unsigned>(dr_out[0]);
    out->parents[0] = -1;
    out->depths[0] = 0;
    out->mask[0] = 1;
    out->p_draft[0] = 1.0f;
    out->ranks[0] = 0;

    for (int r = 1; r <= max_draft; ++r) {
        int best = -1;
        int best_ptree = 0;
        int best_rank = 0;
        float best_score = -1.0f;

        for (int i = 0; i < plen; ++i) {
            if (st->pool_to_tree[i] >= 0) continue;
            int pp = meta_parent(st->pool[i].meta);
            int ptree = (pp < 0) ? 0 : st->pool_to_tree[pp];
            if (ptree < 0) continue;
            float sc = st->pool[i].score;
            int rk = meta_rank(st->pool[i].meta);
            bool better = (best < 0) || (sc > best_score) ||
                          (sc == best_score && (ptree < best_ptree || (ptree == best_ptree && rk < best_rank)));
            if (better) {
                best = i;
                best_score = sc;
                best_ptree = ptree;
                best_rank = rk;
            }
        }
        if (best < 0) break;
        if (r > 1 && best_score < tau) break;

        PoolNode v = st->pool[best];
        st->pool_to_tree[best] = r;
        out->tokens[r] = v.token;
        out->parents[r] = static_cast<signed char>(best_ptree);
        out->depths[r] = static_cast<unsigned char>(meta_depth(v.meta));
        out->mask[r] = static_cast<unsigned short>(out->mask[best_ptree] | (1u << r));
        out->p_draft[r] = v.prob;
        out->ranks[r] = static_cast<unsigned char>(best_rank);
        out->len = r + 1;
    }
}

// ---------------------------------------------------------------------------
// 5. Ratio-2 ancestor pair builder & atomic commit (preserved from v1, 0 B stack / 0 spills).
// ---------------------------------------------------------------------------
extern "C" __global__ void tf_tree_pairs(
    const unsigned* __restrict__ old_k, const unsigned* __restrict__ old_s,
    const unsigned* __restrict__ new_k, const unsigned* __restrict__ new_s,
    unsigned* __restrict__ pair_k, unsigned* __restrict__ pair_s,
    const TreeRow* __restrict__ rows, int hd, int raw_rows, int ring_rows) {
    int r = static_cast<int>(blockIdx.x), p = rows[r].pos, slot = rows[0].slot / ring_rows;
    for (int j = threadIdx.x; j < 2 * hd; j += blockDim.x) {
        int wanted = (p & ~1) + j / hd;
        int node = wanted == p ? r : (wanted < p ? rows[r].parent : -1);
        int d = j % hd;
        int at = node < 0 ? (slot * raw_rows + wanted % raw_rows) * hd + d : node * hd + d;
        pair_k[2 * r * hd + j] = node < 0 ? old_k[at] : new_k[at];
        pair_s[2 * r * hd + j] = node < 0 ? old_s[at] : new_s[at];
    }
}

extern "C" __global__ void tf_tree_commit(const TreePlane* __restrict__ planes, Commit c) {
    TreePlane p = planes[blockIdx.x];
    for (int j = 0; j < c.n; ++j) {
        int node = c.path[j], pos = c.q0 + j, from = node, to = 0;
        switch (p.kind) {
            case Ring: from = (c.q0 + node) % c.ring_rows; to = c.slot * c.ring_rows + pos % c.ring_rows; break;
            case Raw: to = c.slot * c.raw_rows + pos % c.raw_rows; break;
            case Compressed1: to = c.base + pos; break;
            case Compressed2: to = (pos & 1) ? (c.base + pos) / 2 : c.end / 2 - 1; break;
            case Taps: to = j; break;
        }
        for (int d = threadIdx.x; d < p.words; d += blockDim.x)
            p.dst[static_cast<size_t>(to) * p.words + d] = p.src[static_cast<size_t>(from) * p.words + d];
    }
}
