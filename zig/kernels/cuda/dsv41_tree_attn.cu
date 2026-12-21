// r37 v3: Multi-stream (S=1..4) zero-sync on-GPU batched Markov tree builder + zero-copy tree indexer/attention kernels.
// All kernels target sm_121 (Blackwell GB10) and sm_75 (RTX 2070 SUPER) with 0 B stack and 0 spills.
#include <cub/block/block_radix_sort.cuh>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math_constants.h>

// The host sets this module-local switch once, before the first launch.
// Producer inputs must not be const __restrict__: ptxas can then emit
// LDG.CONSTANT before ACQBULK, even across a PTX memory clobber. Keep
// read-only loads for immutable weights only. Wait even on early returns.
// Releasing here lets the next grid start its prologue while this one runs.
// Its wait still orders memory visibility after all of our stores.
extern "C" { __device__ __constant__ int tf_tree_pdl = 0; }

__device__ __forceinline__ void tree_dependency() {
#if __CUDA_ARCH__ >= 900
    if (tf_tree_pdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif
}

static constexpr int TREE_MAX_STREAMS = 4;

struct TreeRow {
    int pos, mask, slot_base, parent, extent_base, q0, row0, pad;
};

struct TreeLeaves {
    int num_streams;
    int pad[3];
    int q0[TREE_MAX_STREAMS];
    int slot_base[TREE_MAX_STREAMS];
    int row0[TREE_MAX_STREAMS];
    int leaf_start[TREE_MAX_STREAMS];
    int leaf_count[TREE_MAX_STREAMS];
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

// Per-stream device workspace for zero-sync on-GPU level-synchronous tree expansion (~2.7 KB).
struct TreeBuildState {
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

// Combined multi-stream workspace: batch_tokens[16] sits at offset 0 for direct tri_markov._bias input.
struct TreeBuildWork {
    long long batch_tokens[16];
    TreeBuildState states[TREE_MAX_STREAMS];
};

// Wave r66 Track C Stage 2 LiteTree-DSpark calibrated per-parent output (40 B).
struct LiteTreeOut {
    float scores[5];
    unsigned ids[4];
    int active;
};

// MVT reuses the v3 allocation and the bias kernel's token vector at byte zero.
// Pool indices are permanent for a round. A primary-only lane has parent -2.
struct MvtWork {
    long long batch_tokens[16];
    int owner[16], parent[16], count, depth_limit[4];
    PoolNode pool[5 * 15];
    int local_row[5 * 15];
    unsigned price;
    unsigned depth_tag;
    float prev_logp[16][4];
    float cur_logp[16][4];
    LiteTreeOut lt[16];
};
static_assert(sizeof(MvtWork) <= sizeof(TreeBuildWork));
static_assert(offsetof(MvtWork, batch_tokens) == 0);

// Compact finished tree returned to host in a single D2H transfer (216 B per stream).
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

struct CommitStream {
    int q0, slot, base, end, n, tap_offset, path[6];
};

struct Commit {
    int ring_rows, raw_rows, num_streams, pad;
    CommitStream streams[TREE_MAX_STREAMS];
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
// 1. Multi-stream leaf-deduplicated window ring view.
// Grid = (window + max_depth + 1, max_streams, 1), block = 64.
// Each stream s reads its live history row ONCE from L2 and broadcasts to its leaves;
// staged tree rows live directly at packed row index (row0[s] + local_node) in `tree`.
// ---------------------------------------------------------------------------
extern "C" __global__ void tf_tree_window_leaves(
    const uint4* __restrict__ history, const uint4* __restrict__ tree,
    uint4* __restrict__ view, const TreeLeaves* __restrict__ leaves,
    int window, int ring_rows, int vectors) {
    int s = static_cast<int>(blockIdx.y);
    if (s >= leaves->num_streams) return;
    int q0 = leaves->q0[s];
    int pos = q0 - window + 1 + static_cast<int>(blockIdx.x);
    if (pos < 0) return;
    int slot = pos % ring_rows;
    int l0 = leaves->leaf_start[s];
    int lc = leaves->leaf_count[s];
    if (pos < q0) {
        const uint4* src = history + static_cast<size_t>(leaves->slot_base[s] + slot) * vectors;
        for (int j = threadIdx.x; j < vectors; j += blockDim.x) {
            uint4 v = src[j];
            for (int l = 0; l < lc; ++l) {
                view[static_cast<size_t>((l0 + l) * ring_rows + slot) * vectors + j] = v;
            }
        }
    } else {
        int depth = pos - q0;
        int row0 = leaves->row0[s];
        for (int l = 0; l < lc; ++l) {
            int li = l0 + l;
            if (depth <= leaves->leaf_depth[li]) {
                int node = row0 + ancestor_at(static_cast<unsigned>(leaves->leaf_mask[li]), depth);
                const uint4* src = tree + static_cast<size_t>(node) * vectors;
                uint4* dst = view + static_cast<size_t>(li * ring_rows + slot) * vectors;
                for (int j = threadIdx.x; j < vectors; j += blockDim.x) dst[j] = src[j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// _sparse_attn_part consumes the BF16 window before the compressed tail
// kernels run. Keep history in place and redirect RBASE to the live slot.
// Within one launch each stream's queries form a chain. Its last query
// supplies the ancestor offsets for the entire chain. Only the <=6 new
// positions are overlaid in ring slack. Restore even those bytes before
// the next path, snapshot or commit. Scratch reuses the old leaf view.
extern "C" __global__ void tf_tree_window_path(
    uint4* __restrict__ history, const uint4* __restrict__ tree,
    uint4* __restrict__ saved, const TreeRow* __restrict__ rows,
    long long* __restrict__ pos, long long* __restrict__ wbase,
    long long* __restrict__ cbase, const long long* __restrict__ bases,
    int first, int ring_rows, int vectors, int restore) {
    const int depth = blockIdx.x, i = blockIdx.y, r = first + i;
    const TreeRow row = rows[r];
    if (!restore && !depth && !threadIdx.x) {
        pos[i] = row.pos;
        wbase[i] = row.slot_base;
        if (bases) cbase[i] = bases[r];
    }
    if (i + 1 < gridDim.y && rows[r + 1].row0 == row.row0) return;
    if (depth > row.pos - row.q0) return;
    const int slot = row.slot_base + (row.q0 + depth) % ring_rows;
    uint4* dst = history + static_cast<size_t>(slot) * vectors;
    uint4* backup = saved + (i * gridDim.x + depth) * vectors;
    const int node = row.row0 + ancestor_at(static_cast<unsigned>(row.mask), depth);
    for (int j = threadIdx.x; j < vectors; j += blockDim.x) {
        if (restore) {
            dst[j] = backup[j];
        } else {
            backup[j] = dst[j];
            dst[j] = tree[node * vectors + j];
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Zero-copy multi-stream indexer tail scoring (grid = (R, 1, 1), block = (128, 1, 1)).
// Each row carries its own stream's q0 and row0, so multi-stream packed rows work natively.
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
    TreeRow row = rows[first_row + r];
    int q0 = row.q0;
    int hist_vis = q0 / ratio;
    int vis_r = (row.pos + 1) / ratio;
    int tail_n = vis_r - hist_vis;
    if (tail_n <= 0) return;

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
        int node = row.row0 + ancestor_at(static_cast<unsigned>(row.mask), end - q0);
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
    TreeRow row = rows[first_row + r];
    int q0 = row.q0;
    int hist_vis = q0 / ratio;
    int vis_r = (row.pos + 1) / ratio;
    int tail_n = vis_r - hist_vis;
    if (tail_n <= 0) return;
    if (tail_n > 6) tail_n = 6;

    const uint16_t* q_row = q + static_cast<size_t>(r) * 32 * 128;
    const uint16_t* w_row = w + static_cast<size_t>(r) * 32;
    for (int k = 0; k < tail_n; ++k) {
        int t = hist_vis + k;
        int end = (t + 1) * ratio - 1;
        int node = row.row0 + ancestor_at(static_cast<unsigned>(row.mask), end - q0);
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
// 3. Zero-copy multi-stream compressed picks filter + tail fold into split 0 of (PM, PL, PO).
// ---------------------------------------------------------------------------
extern "C" __global__ void tf_tree_filter_picks(
    const long long* __restrict__ picks, long long* __restrict__ hist_picks,
    int* __restrict__ tail_nodes, int* __restrict__ tail_counts,
    const TreeRow* __restrict__ rows, int width, int ratio, int first_row) {
    __shared__ int count_s;
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    if (tid == 0) count_s = 0;
    __syncthreads();

    TreeRow row = rows[first_row + r];
    int q0 = row.q0;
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
                    tnodes[slot] = row.row0 + ancestor_at(static_cast<unsigned>(row.mask), end - q0);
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

    int base = (r * groups + hb) * 8;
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
// 4. Multi-stream (S=1..4) zero-sync on-GPU level-synchronous batched Markov tree builder.
// ---------------------------------------------------------------------------
// Grid = (S, 1, 1), block = (32, 1, 1).
extern "C" __global__ void tf_tree_build_init(
    const long long* dr_out, TreeBuildWork* __restrict__ work,
    int ts, int cached_pad_tok, int w_per_next) {
    tree_dependency();
    int s = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    TreeBuildState* st = &work->states[s];
    if (tid == 0) {
        work->batch_tokens[s] = dr_out[s * ts];
        st->batch_scores[0] = 1.0f;
        st->batch_pool_idx[0] = -1;
        st->batch_count = 1;
        st->primary_batch_slot = 0;
        st->pool_len = 0;
    }
    if (tid > 0 && tid < w_per_next) {
        st->batch_scores[tid] = 0.0f;
        st->batch_pool_idx[tid] = -2;
    }
    if (s == 0 && tid >= static_cast<int>(gridDim.x) && tid < 16) {
        work->batch_tokens[tid] = static_cast<long long>(cached_pad_tok);
    }
}

__device__ __forceinline__ void mvt_init(
    const long long* dr_out, MvtWork* work, int ts, int pad_tok) {
    int lane = threadIdx.x;
    if (blockIdx.x || lane >= 16) return;
    int streams = gridDim.x;
    work->owner[lane] = lane < streams ? lane : -1;
    work->parent[lane] = -1;
    work->batch_tokens[lane] = lane < streams ? dr_out[lane * ts] : pad_tok;
    if (lane < streams) work->depth_limit[lane] = dr_out[lane * ts + 1];
    for (int c = 0; c < 4; ++c) work->prev_logp[lane][c] = 0.0f;
    work->lt[lane].active = 0;
    if (!lane) {
        work->count = 0;
        work->depth_tag = 1u;
    }
}

extern "C" __global__ void tf_tree_mvt_init(
    const long long* dr_out, MvtWork* work, int ts, int pad_tok, int /*unused*/) {
    tree_dependency();
    mvt_init(dr_out, work, ts, pad_tok);
}

// Separate symbol makes a stale kit fail at load. Copy before level zero
// overwrites dr_out[1] with the primary token, even on graph replay.
extern "C" __global__ void tf_tree_mvt_depth_init(
    const long long* dr_out, MvtWork* work, int ts, int pad_tok, int /*unused*/) {
    tree_dependency();
    mvt_init(dr_out, work, ts, pad_tok);
    if (!blockIdx.x && !threadIdx.x) {
        const unsigned long long word = static_cast<unsigned long long>(dr_out[1]);
        work->price = static_cast<unsigned>((word >> 32) & 0x3fffffull);
        const unsigned dt = static_cast<unsigned>((word >> 56) & 3ull);
        work->depth_tag = (dt >= 1u && dt <= 3u) ? dt : 1u;
    }
}

__device__ __forceinline__ int batch_owner(const TreeBuildWork* work, int row, int stride) {
    if (!stride) return reinterpret_cast<const MvtWork*>(work)->owner[row];
    int stream = row / stride;
    return row % stride < work->states[stream].batch_count ? stream : -1;
}

// Grid = (n_tiles, W_tot, 1), block = (256, 1, 1). W_tot = S * w_per <= 16.
extern "C" __global__ void tf_tree_markov_tiles_batch(
    const float* dr_local, const __half* stage,
    const __half* cache, const int* slots,
    const TreeBuildWork* work, int level, int block_n, int w_per,
    int cols, int prefix, TreeStats* __restrict__ out, int n_tiles) {
    tree_dependency();
    int gb = static_cast<int>(blockIdx.y);
    int s = batch_owner(work, gb, w_per);
    if (s < 0) return;
    int prev = static_cast<int>(work->batch_tokens[gb]);
    int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    int slot = slots[prev];
    const float* base = dr_local + static_cast<size_t>(s * block_n + level) * cols;
    const __half* bias = slot < 0 ? (stage + static_cast<size_t>(gb) * cols)
                                  : (cache + static_cast<size_t>(slot) * cols);
    float score = i < cols ? base[i] + __half2float(bias[i]) : -CUDART_INF_F;
    block_reduce_stats<false>(nullptr, cols, prefix, score, out + static_cast<size_t>(gb) * n_tiles + blockIdx.x);
}

// Proposal parameters are copied before graph replay. The target verifier owns its separate RNG.
struct DraftRow {
    unsigned long long seed, position;
    float temperature;
    unsigned top_k;
    float top_p, min_p;
};
static_assert(sizeof(DraftRow) == 32);
using Key = unsigned long long;

// Exact local top K by (value, smaller global token). Each tile emits K sorted keys.
// Successive reductions use the same kernel on the packed keys.
extern "C" __global__ void tf_tree_draft_select(
    const void* src, Key* dst, int width, int stride, int prefix, int k, int mode,
    const long long* previous, int ts, const int* slots, const __half* cache, const __half* stage) {
    tree_dependency();
    using Sort = cub::BlockRadixSort<Key, 256, 4>;
    __shared__ typename Sort::TempStorage tmp;
    Key keys[4];
    int row = blockIdx.y;
    const __half* bias = nullptr;
    if (mode == 1) {
        int slot = slots[previous[row * ts]];
        bias = slot < 0 ? stage + row * width : cache + slot * width;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = blockIdx.x * 1024 + j * 256 + threadIdx.x;
        Key v = 0;
        if (i < width) {
            if (mode == 2) v = static_cast<const Key*>(src)[row * stride + i];
            else {
                float x = static_cast<const float*>(src)[row * stride + i];
                if (bias) x += __half2float(bias[i]);
                v = rank_key(x, prefix + i);
            }
        }
        keys[j] = v;
    }
    Sort(tmp).SortDescendingBlockedToStriped(keys);
    if (threadIdx.x < k) dst[(row * gridDim.x + blockIdx.x) * k + threadIdx.x] = keys[0];
}

// Merge the sorted rank-local shortlists in rank-major collective layout.
extern "C" __global__ void tf_tree_draft_merge(const Key* ranks, Key* out, int k) {
    tree_dependency();
    int j = threadIdx.x, row = blockIdx.x, rows = gridDim.x;
    if (j >= k) return;
    for (int r = 0; r < 2; ++r) {
        const Key key = ranks[(r * rows + row) * k + j];
        const Key* other = ranks + ((1 - r) * rows + row) * k;
        int lo = 0, hi = k;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (other[mid] > key) lo = mid + 1; else hi = mid;
        }
        if (lo + j < k) out[row * k + lo + j] = key;
    }
}

// One warp per shortlisted token. Both ranks have the complete Markov tables.
// Reading only K head rows avoids materializing a new vocabulary-sized bias per parent.
extern "C" __global__ void tf_tree_draft_bias(
    const Key* candidates, const long long* previous, int ts, int w_per, int block_n,
    int level, int k, const uint16_t* embed, const __half* head, int dim, Key* scores) {
    tree_dependency();
    int g = blockIdx.y, j = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (j >= k) return;
    Key base = candidates[((g / w_per) * block_n + level) * k + j];
    unsigned id = ~static_cast<unsigned>(base);
    const uint16_t* x = embed + previous[g * ts] * dim;
    const __half* h = head + size_t(id) * dim;
    float dot = 0;
    for (int i = lane; i < dim; i += 32)
        dot = fmaf(__half2float(__float2half_rn(bf16_to_f32(x[i]))), __half2float(h[i]), dot);
    dot = warp_sum(dot);
    if (!lane) scores[g * k + j] = rank_key(rank_value(base) + __half2float(__float2half_rn(dot)), id);
}

__device__ __forceinline__ Key draft_mix(Key x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Report a complete row as two shard summaries for the existing tree builder.
__device__ __forceinline__ void draft_empty(TreeStats* s, float maxval) {
    s->maximum = maxval;
    s->mass = 0;
    for (int i = 0; i < 4; ++i) { s->val[i] = -CUDART_INF_F; s->id[i] = ~0u; }
    s->pad[0] = s->pad[1] = 0;
}

extern "C" __global__ void tf_tree_draft_choose(
    const Key* scores, int k, const DraftRow* params, int level, int w_per,
    long long* tokens, int ts, TreeStats* stats) {
    tree_dependency();
    using Sort = cub::BlockRadixSort<Key, 256, 1>;
    __shared__ typename Sort::TempStorage tmp;
    __shared__ Key sorted[256];
    int g = blockIdx.x, j = threadIdx.x;
    Key keys[1] = {j < k ? scores[g * k + j] : 0ull};
    Sort(tmp).SortDescending(keys);
    sorted[j] = keys[0];
    __syncthreads();
    if (j) return;
    const DraftRow p = params[g / w_per];
    float maximum = rank_value(sorted[0]);
    unsigned first = ~static_cast<unsigned>(sorted[0]);
    if (stats) {
        TreeStats* s = stats + g;
        draft_empty(s, 0);
        draft_empty(s + gridDim.x, 0);
        int n = p.temperature > 0 ? k : 1;
        for (int i = 0; i < n; ++i) {
            float z = p.temperature > 0 ? (rank_value(sorted[i]) - maximum) / p.temperature : 0;
            s->mass += expf(z);
            if (i < 4) { s->val[i] = z; s->id[i] = ~static_cast<unsigned>(sorted[i]); }
        }
        return;
    }
    unsigned pick = first;
    if (p.temperature > 0) {
        int n = p.top_k ? min(static_cast<unsigned>(k), p.top_k) : k;
        float mass = 0, accum = 0, best = -CUDART_INF_F;
        for (int i = 0; i < n; ++i)
            mass += expf((rank_value(sorted[i]) - maximum) / p.temperature);
        Key seed = draft_mix(p.seed + 0x9E3779B97F4A7C15ull);
        seed = draft_mix(seed ^ ((p.position + level) * 0xD1B54A32D192ED03ull));
        for (int i = 0; i < n; ++i) {
            float z = (rank_value(sorted[i]) - maximum) / p.temperature;
            float weight = expf(z);
            if (weight < p.min_p || (i && p.top_p > 0 && p.top_p < 1 && accum >= mass * p.top_p)) break;
            accum += weight;
            unsigned id = ~static_cast<unsigned>(sorted[i]);
            float u = (float(draft_mix(seed ^ id) >> 41) + 0.5f) * 0x1p-23f;
            float race = z - logf(-logf(u));
            if (race > best) { best = race; pick = id; }
        }
    }
    tokens[g * ts + level + 1] = pick;
}

extern "C" __global__ void tf_tree_draft_scaled_tiles(
    const float* local, const __half* stage, const __half* cache, const int* slots,
    const TreeBuildWork* work, int level, int block_n, int w_per, int cols, int prefix,
    TreeStats* out, int n_tiles, const DraftRow* params) {
    tree_dependency();
    int g = blockIdx.y, s = g / w_per;
    if (g % w_per >= work->states[s].batch_count) return;
    int slot = slots[work->batch_tokens[g]];
    const __half* bias = slot < 0 ? stage + g * cols : cache + slot * cols;
    int i = blockIdx.x * 256 + threadIdx.x;
    float t = params[s].temperature;
    float z = i < cols ? local[(s * block_n + level) * cols + i] + __half2float(bias[i]) : -CUDART_INF_F;
    block_reduce_stats<false>(nullptr, cols, prefix, t > 0 ? z / t : z, out + g * n_tiles + blockIdx.x);
}

extern "C" __global__ void tf_tree_draft_point(TreeStats* ranks, const DraftRow* params, const TreeBuildWork* work, int w_per) {
    tree_dependency();
    int g = blockIdx.x;
    if (threadIdx.x || params[g / w_per].temperature > 0 || g % w_per >= work->states[g / w_per].batch_count) return;
    TreeStats* a = ranks + g;
    TreeStats* b = a + gridDim.x;
    unsigned id = rank_key(a->val[0], a->id[0]) >= rank_key(b->val[0], b->id[0]) ? a->id[0] : b->id[0];
    draft_empty(a, 0); draft_empty(b, 0);
    a->id[0] = id; a->val[0] = 0; a->mass = 1;
}

// Grid = (1, W_tot, 1), block = (256, 1, 1).
extern "C" __global__ void tf_tree_markov_rank_batch(
    const TreeStats* part, const TreeBuildWork* work,
    int w_per, int n_tiles, TreeStats* __restrict__ out) {
    tree_dependency();
    int gb = static_cast<int>(blockIdx.y);
    int s = batch_owner(work, gb, w_per);
    if (s < 0) return;
    block_reduce_stats<true>(part + static_cast<size_t>(gb) * n_tiles, n_tiles, 0, 0, out + gb);
}

// Grid = (S, 1, 1), block = (32, 1, 1). Each stream builds its own adaptive tree in parallel.
extern "C" __global__ void tf_tree_build_step(
    const TreeStats* ranks, TreeBuildWork* __restrict__ work,
    long long* __restrict__ dr_out, TreePackedOut* __restrict__ outs,
    int level, int ts, int w_per_cur, int w_per_next, int w_tot_cur,
    float tau, int max_draft, int max_branch, int cached_pad_tok, int finalize) {
    tree_dependency();
    if (threadIdx.x != 0) return;

    int s = static_cast<int>(blockIdx.x);
    TreeBuildState* st = &work->states[s];
    long long* out_row = dr_out + s * ts;
    int active = st->batch_count;
    int children = (level == 0) ? 4 : max_branch;
    int n_next = 0;
    unsigned prim_tok = 0;
    int prim_next_idx = -1;

    int r0_base = s * w_per_cur;
    int r1_base = w_tot_cur + r0_base;

    for (int b = 0; b < active; ++b) {
        const TreeStats& s0 = ranks[r0_base + b];
        const TreeStats& s1 = ranks[r1_base + b];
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
                out_row[level + 1] = static_cast<long long>(tok);
            }
            if (p_pool == -2) break;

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

    int keep = n_next < max_draft ? n_next : max_draft;
    int next_active = 0;
    int new_prim_slot = -1;
    int tok_base = s * w_per_next;

    for (int k = 0; k < keep; ++k) {
        int best = -1;
        for (int i = 0; i < n_next; ++i) {
            if (st->next_level[i].meta < 0) continue;
            if (best < 0 || st->next_level[i].score > st->next_level[best].score) {
                best = i;
            }
        }
        if (best < 0) break;
        PoolNode chosen = st->next_level[best];
        st->next_level[best].meta = -1;

        int pool_idx = st->pool_len;
        if (pool_idx < 80) {
            st->pool[pool_idx] = chosen;
            st->pool_len = pool_idx + 1;
            if (!finalize) {
                work->batch_tokens[tok_base + next_active] = static_cast<long long>(chosen.token);
                st->batch_scores[next_active] = chosen.score;
                st->batch_pool_idx[next_active] = pool_idx;
                if (best == prim_next_idx) new_prim_slot = next_active;
                ++next_active;
            }
        }
    }

    if (!finalize) {
        if (new_prim_slot < 0) {
            work->batch_tokens[tok_base + next_active] = static_cast<long long>(prim_tok);
            st->batch_scores[next_active] = 0.0f;
            st->batch_pool_idx[next_active] = -2;
            new_prim_slot = next_active;
            ++next_active;
        }
        st->primary_batch_slot = new_prim_slot;
        st->batch_count = next_active;
        for (int i = next_active; i < w_per_next; ++i) {
            work->batch_tokens[tok_base + i] = static_cast<long long>(cached_pad_tok);
            st->batch_scores[i] = 0.0f;
            st->batch_pool_idx[i] = -2;
        }
        return;
    }

    TreePackedOut* out = &outs[s];
    int plen = st->pool_len;
    for (int i = 0; i < plen; ++i) st->pool_to_tree[i] = -1;

    out->len = 1;
    out->pad = 0;
    out->tokens[0] = static_cast<unsigned>(out_row[0]);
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

// r38 T=2 verification time in 10 us ticks. The DSpark and tree charges
// are common to all widths. Compare every feasible prefix, including roots.
static __device__ __constant__ int deep_ticks[16] = {
    2900, 3327, 3756, 4241, 4365, 4692, 5140, 5589, 5775, 6148, 6535, 6522, 7040, 7170, 7541, 7808
};

__device__ __forceinline__ long long surplus(unsigned long long expected, int streams, int rows) {
    const long long rate = streams == 1 ? 70 : 105;
    return static_cast<long long>(expected) * 100000 - ((rate * deep_ticks[rows - 1]) << 35);
}

// Estimate the chance of *visiting* each child given the target's known
// random key. This is a draft heuristic only. The CPU still draws the true
// token from verified logits with its original FP64 filtering and Gumbel.
__device__ __forceinline__ void keyed_children(PoolNode* row, const DraftRow& p, int level, float path) {
    Key seed = draft_mix(p.seed + 0x9E3779B97F4A7C15ull);
    seed = draft_mix(seed ^ ((p.position + level) * 0xD1B54A32D192ED03ull));
    float tail = 1.f, total = 0.f;
    for (int j = 0; j < 4; ++j) {
        PoolNode node = row[j];
        tail -= node.prob;
        const float u = (float(draft_mix(seed ^ node.token) >> 41) + .5f) * 0x1p-23f;
        const float g = -logf(-logf(u)) - .577f;
        const float z = (.84f - .03f * level) * logf(node.prob) +
            p.temperature * ((.65f - .1f * level) * g - .30f * fmaxf(0.f, g - 2.f));
        node.prob = expf(z);
        total += node.prob;
        int i = j;
        while (i && node.prob > row[i-1].prob) {
            row[i] = row[i-1];
            --i;
        }
        row[i] = node;
    }
    // Keep an outside option for tokens absent from the four summaries.
    tail = fmaxf(0.f, tail);
    // t^.75 has unbounded slope at zero. Use its chord below 2^-10 so
    // subtracting nearly unit mass after TP2 reduction stays well conditioned.
    float outside = tail * rsqrtf(sqrtf(fmaxf(tail, 0x1p-10f)));
    total += outside * expf(.25f + .24f * level + .8f * (p.temperature - .7f));
    for (int j = 0; j < 4; ++j) {
        row[j].prob = fminf(1.f, row[j].prob / total);
        row[j].score = path * row[j].prob;
    }
}

// Wave r66 Track C lossless Keyed Gumbel Hedge (SoloSpec / Lean zero_tv +
// mixture_closed + hedge_identity): tilts only the draft nucleus prefix using
// the exact verifier SplitMix64 53-bit FP64 Gumbel draw at (seed, q0+level+1,
// token), conserving exact top-p nucleus mass and leaving outside/tail entries
// untouched. The verifier still runs exact FP64 sample-and-match, so TV = 0.
__device__ __forceinline__ void hedge_children(
    PoolNode* row, const float* raw_logits, float max_logit, const DraftRow& p, int level, float path) {
    const float w = p.min_p;  // carries validated hedge_w in (0, 1]
    if (!(p.temperature > 0.f) || !(w > 0.f)) return;

    const double top_p = (p.top_p > 0.f && p.top_p < 1.f) ? static_cast<double>(p.top_p) : 1.0;
    int n = 4;
    if (top_p < 1.0) {
        double acc = 0.0;
        for (int j = 0; j < 4; ++j) {
            acc += static_cast<double>(row[j].prob);
            if (acc >= top_p) {
                n = j + 1;
                break;
            }
        }
    }
    double mass = 0.0;
    for (int j = 0; j < n; ++j) mass += static_cast<double>(row[j].prob);
    if (n <= 1 || !(mass > 0.0)) return;

    const Key s0 = draft_mix(p.seed + 0x9E3779B97F4A7C15ull);
    const Key s1 = draft_mix(s0 ^ ((p.position + static_cast<Key>(level)) * 0xD1B54A32D192ED03ull));
    const double inv_t = 1.0 / fmax(static_cast<double>(p.temperature), 1e-6);

    // Only the first 16 lanes own candidates. Keep the variable-length
    // nucleus in lane-private shared memory rather than indexed local arrays.
    // Reuse each logit slot for its exponential after the peak is known.
    __shared__ double scratch[16][4];
    double* z = scratch[threadIdx.x];
    double peak = -1e300;
    int inf_idx = -1;
    #pragma unroll 1
    for (int j = 0; j < n; ++j) {
        const Key bits = draft_mix(s1 ^ static_cast<Key>(row[j].token));
        const double u = static_cast<double>(bits >> 11) * 0x1p-53 + 0x1p-54;
        if (u >= 1.0) {
            if (inf_idx < 0) inf_idx = j;
            z[j] = 0.0;
        } else {
            const double g = -log(-log(u));
            z[j] = static_cast<double>(raw_logits[j] - max_logit) * inv_t + g;
            if (z[j] > peak) peak = z[j];
        }
    }

    double* tilted = z;
    if (inf_idx >= 0) {
        for (int j = 0; j < n; ++j) tilted[j] = (j == inf_idx) ? 1.0 : 0.0;
    } else {
        double denom = 0.0;
        #pragma unroll 1
        for (int j = 0; j < n; ++j) {
            tilted[j] = exp(z[j] - peak);
            denom += tilted[j];
        }
        const double inv_d = denom > 0.0 ? 1.0 / denom : 0.0;
        for (int j = 0; j < n; ++j) tilted[j] *= inv_d;
    }

    const double wd = static_cast<double>(w);
    for (int j = 0; j < n; ++j) {
        const double mp = (1.0 - wd) * static_cast<double>(row[j].prob) + wd * mass * tilted[j];
        row[j].prob = static_cast<float>(fmin(1.0, fmax(0.0, mp)));
        row[j].score = path * row[j].prob;
    }
    for (int j = 1; j < 4; ++j) {
        PoolNode cur = row[j];
        int i = j;
        while (i > 0 && (cur.prob > row[i - 1].prob ||
               (cur.prob == row[i - 1].prob && cur.token < row[i - 1].token))) {
            row[i] = row[i - 1];
            --i;
        }
        row[i] = cur;
    }
}

// One warp pools the depth frontier. Keep at most K=16-S nodes at each depth,
// subject to each stream's cap. A pruned node already has K higher-priority
// competitors (or a full stream) at this depth. Its descendants cannot outrank
// it. Defer the MVT decision until all depths are visible.
// Mode: 0 = Stock unkeyed MVT, 1 = Legacy r54 keyed T2, 2 = Wave r66 Track C Hedge,
//       3 = Wave r66 Track C Stage 2 LiteTree-DSpark + Temperature-Aware Hedge.
template<int Mode>
__device__ __forceinline__ void mvt_step(
    const TreeStats* ranks, MvtWork* work, long long* dr_out, TreePackedOut* outs,
    int level, int ts, int streams, int width, float tau, int cap, int branch,
    int pad_tok, int delta, int finalize) {
    int lane = threadIdx.x;
    // Keyed/Hedge passes append one DraftRow per stream. The confidence kernel
    // reuses these bytes only after the last Markov step. Zero disables a
    // stream cleanly without adding a graph key at a depth transition.
    const auto* params = reinterpret_cast<const DraftRow*>(dr_out + streams * ts);
    const bool legacy_keyed = (Mode == 1) && params[0].temperature > 0;
    int s = lane < width ? work->owner[lane] : -1;
    const bool lane_hedge = (Mode == 2 || Mode == 3) && (s >= 0) && params[s].temperature > 0.f && params[s].min_p > 0.f;
    const bool reordered = (Mode == 1) ? legacy_keyed : (Mode == 2 || Mode == 3);
    int parent = s >= 0 && level < work->depth_limit[s] ? work->parent[lane] : -2;
    float path = parent >= 0 ? work->pool[parent].score : 1.0f;
    int count = work->count;
    int children = branch;
    __shared__ PoolNode candidates[16][4];
    unsigned primary = 0;
    if (s >= 0) {
        // The LiteTree insertion sort indexes these dynamically. As with
        // candidates, each active lane has a private row until the warp sync.
        __shared__ float logits[16][4];
        float* raw_logits = logits[lane];
        float m = 0.f;
        if constexpr (Mode == 3) {
            const LiteTreeOut& lr = work->lt[lane];
            primary = lr.ids[0];
            const double T = params[s].temperature > 0.f ? static_cast<double>(params[s].temperature) : 0.0;
            const double inv_t = T > 0.0 ? (1.0 / fmax(T, 1e-6)) : 1.0;
            __shared__ double scores[16][5];
            double* sc5 = scores[lane];
            double peak5 = -1e300;
            for (int j = 0; j < 5; ++j) {
                sc5[j] = static_cast<double>(lr.scores[j]) * inv_t;
                if (sc5[j] > peak5) peak5 = sc5[j];
            }
            double denom5 = 0.0;
            #pragma unroll 1
            for (int j = 0; j < 5; ++j) denom5 += exp(sc5[j] - peak5);
            const double inv5 = denom5 > 0.0 ? 1.0 / denom5 : 0.0;
            #pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const float prob = static_cast<float>(fmin(1.0, exp(sc5[j] - peak5) * inv5));
                candidates[lane][j] = {path * prob, prob, lr.ids[j], pack_meta(parent, level + 1, j) | (s << 24)};
                raw_logits[j] = lr.scores[j];
            }
            // Sort by calibrated probability descending (tie-break smaller token ID)
            // keeping raw_logits in lockstep for temperature-aware hedge_children.
            for (int j = 1; j < 4; ++j) {
                PoolNode cur = candidates[lane][j];
                float cur_l = raw_logits[j];
                int i = j;
                while (i > 0 && (cur.prob > candidates[lane][i - 1].prob ||
                       (cur.prob == candidates[lane][i - 1].prob && cur.token < candidates[lane][i - 1].token))) {
                    candidates[lane][i] = candidates[lane][i - 1];
                    raw_logits[i] = raw_logits[i - 1];
                    --i;
                }
                candidates[lane][i] = cur;
                raw_logits[i] = cur_l;
            }
            m = raw_logits[0];
            if (lane_hedge) hedge_children(candidates[lane], raw_logits, m, params[s], level, path);
        } else {
            const TreeStats& a = ranks[lane];
            const TreeStats& b = ranks[width + lane];
            m = fmaxf(a.maximum, b.maximum);
            float mass = a.mass * expf(a.maximum - m) + b.mass * expf(b.maximum - m);
            float inv = mass > 0 ? 1.0f / mass : 0.0f;
            int ia = 0, ib = 0;
            const int merge_k = (legacy_keyed || Mode == 2) ? 4 : children;
            for (int j = 0; j < merge_k; ++j) {
                bool second = b.val[ib] > a.val[ia] || (a.val[ia] == b.val[ib] && b.id[ib] < a.id[ia]);
                unsigned token = second ? b.id[ib] : a.id[ia];
                float logit = second ? b.val[ib++] : a.val[ia++];
                if constexpr (Mode == 2) raw_logits[j] = logit;
                float prob = inv > 0 ? fminf(1.0f, expf(logit - m) * inv) : 0.0f;
                candidates[lane][j] = {path * prob, prob, token, pack_meta(parent, level + 1, j) | (s << 24)};
                if (!j) primary = token;
            }
            if (legacy_keyed) keyed_children(candidates[lane], params[s], level, path);
            else if (lane_hedge) hedge_children(candidates[lane], raw_logits, m, params[s], level, path);
        }
    }
    __syncwarp();
    if (lane < 16) {
        work->owner[lane] = lane < streams ? lane : -1;
        work->parent[lane] = -2;
        work->batch_tokens[lane] = lane < streams ? primary : pad_tok;
        if (lane < streams) dr_out[lane * ts + level + 1] = primary;
    }
    int next = streams, rank = 0, taken = 0;
    for (int k = 0; k < 16 - streams; ++k) {
        unsigned long long key = 0;
        if (parent != -2 && rank < children && taken < cap) {
            float score = candidates[lane][rank].score;
            unsigned tie = (s << 16) | ((parent + 1) << 8) | (rank << 5) | lane;
            if (score >= tau) key = rank_key(score, tie);
        }
        auto best = warp_best(key);
        if (!best) break;
        unsigned tie = ~static_cast<unsigned>(best);
        int winner = tie & 31, owner = tie >> 16;
        // The linear fallback and confidence head must still follow the
        // unperturbed argmax, even when it loses the keyed sibling race.
        int index = (tie >> 5) & 3;
        bool is_primary = winner < streams && (reordered ? meta_rank(candidates[winner][index].meta) == 0 : index == 0);
        int dst = is_primary ? winner : next++;
        __syncwarp();
        if (lane == winner) {
            PoolNode node = candidates[lane][rank++];
            work->pool[count] = node;
            work->local_row[count] = -1;
            work->owner[dst] = s;
            work->parent[dst] = count;
            work->batch_tokens[dst] = node.token;
            if constexpr (Mode == 3) {
                for (int c = 0; c < 4; ++c) work->prev_logp[dst][c] = work->cur_logp[lane][c];
            }
        }
        taken += owner == s;
        ++count;
    }
    if (!lane) work->count = count;
    if (!finalize) return;
    if (lane < streams) {
        TreePackedOut& out = outs[lane];
        out.len = 1;
        out.pad = 0;
        out.tokens[0] = dr_out[lane * ts];
        out.p_draft[0] = 1;
        out.mask[0] = 1;
        out.parents[0] = -1;
        out.depths[0] = out.ranks[0] = 0;
    }

    // Zero is reserved for the depth init path. All positive legacy
    // deltas retain the original base and ignore the workspace price.
    int base = 3434;
    if (!delta) {
        unsigned price = work->price;
        base = price >> 10;
        delta = price & 1023;
    }
    // The admitted binary32 scores are exactly representable in Q35. Even at
    // the cheapest allowed row, E*dC/C >= 1/(4080+15) > 2^-12. Integer
    // cross-products preserve strict equality without FP64 or division.
    unsigned long long expected = static_cast<unsigned long long>(streams) << 35;
    long long best_surplus = legacy_keyed ? surplus(expected, streams, streams) : 0;
    int keep[2] = {1, 1};
    for (int rows = streams; rows < 16; ++rows) {
        __syncwarp();
        unsigned long long key = 0;
        for (int i = lane; i < count; i += 32) {
            PoolNode v = work->pool[i];
            int owner = v.meta >> 24, pp = meta_parent(v.meta);
            if (outs[owner].len > cap || work->local_row[i] >= 0 ||
                (pp >= 0 && work->local_row[pp] < 0)) continue;
            key = max(key, rank_key(v.score, i));
        }
        auto best = warp_best(key);
        if (!best) break;
        float p = rank_value(best);
        if (p < 0x1p-12f) break;
        auto gain = __float2ull_rn(p * 0x1p35f);
        if (!legacy_keyed && gain * (base + (rows - 1) * delta) <= expected * delta) break;
        expected += gain;
        if (!lane) {
            int idx = ~static_cast<unsigned>(best);
            PoolNode node = work->pool[idx];
            TreePackedOut& out = outs[node.meta >> 24];
            int r = out.len++, pp = meta_parent(node.meta);
            int pt = pp < 0 ? 0 : work->local_row[pp];
            work->local_row[idx] = r;
            out.tokens[r] = node.token;
            out.parents[r] = pt;
            out.mask[r] = out.mask[pt] | (1u << r);
            out.depths[r] = meta_depth(node.meta);
            out.ranks[r] = meta_rank(node.meta);
            out.p_draft[r] = node.prob;
            if (legacy_keyed) {
                long long value = surplus(expected, streams, rows + 1);
                if (value > best_surplus) {
                    best_surplus = value;
                    keep[0] = outs[0].len;
                    if (streams == 2) keep[1] = outs[1].len;
                }
            }
        }
    }
    // Each global prefix is a prefix in each stream's packed output.
    if (legacy_keyed && !lane) {
        outs[0].len = keep[0];
        if (streams == 2) outs[1].len = keep[1];
    }
}

extern "C" __global__ void tf_tree_mvt_step(
    const TreeStats* ranks, MvtWork* work, long long* dr_out, TreePackedOut* outs,
    int level, int ts, int streams, int width, float tau, int cap, int branch,
    int pad_tok, int delta, int finalize) {
    tree_dependency();
    mvt_step<0>(ranks, work, dr_out, outs, level, ts, streams, width, tau, cap, branch, pad_tok, delta, finalize);
}

extern "C" __global__ void tf_tree_mvt_keyed_step(
    const TreeStats* ranks, MvtWork* work, long long* dr_out, TreePackedOut* outs,
    int level, int ts, int streams, int width, float tau, int cap, int branch,
    int pad_tok, int delta, int finalize) {
    tree_dependency();
    mvt_step<1>(ranks, work, dr_out, outs, level, ts, streams, width, tau, cap, branch, pad_tok, delta, finalize);
}

extern "C" __global__ void tf_tree_mvt_hedge_step(
    const TreeStats* ranks, MvtWork* work, long long* dr_out, TreePackedOut* outs,
    int level, int ts, int streams, int width, float tau, int cap, int branch,
    int pad_tok, int delta, int finalize) {
    tree_dependency();
    mvt_step<2>(ranks, work, dr_out, outs, level, ts, streams, width, tau, cap, branch, pad_tok, delta, finalize);
}

extern "C" __global__ void tf_tree_mvt_litetree_step(
    const TreeStats* ranks, MvtWork* work, long long* dr_out, TreePackedOut* outs,
    int level, int ts, int streams, int width, float tau, int cap, int branch,
    int pad_tok, int delta, int finalize) {
    tree_dependency();
    mvt_step<3>(ranks, work, dr_out, outs, level, ts, streams, width, tau, cap, branch, pad_tok, delta, finalize);
}

// ---------------------------------------------------------------------------
// 5. Multi-stream ratio-2 ancestor pair builder & atomic commit.
// ---------------------------------------------------------------------------
extern "C" __global__ void tf_tree_pairs(
    const unsigned* __restrict__ old_k, const unsigned* __restrict__ old_s,
    const unsigned* __restrict__ new_k, const unsigned* __restrict__ new_s,
    unsigned* __restrict__ pair_k, unsigned* __restrict__ pair_s,
    const TreeRow* __restrict__ rows, int hd, int raw_rows, int ring_rows) {
    int r = static_cast<int>(blockIdx.x);
    TreeRow row = rows[r];
    int p = row.pos;
    int slot = row.slot_base / ring_rows;
    for (int j = threadIdx.x; j < 2 * hd; j += blockDim.x) {
        int wanted = (p & ~1) + j / hd;
        int node = wanted == p ? r : (wanted < p ? row.parent : -1);
        int d = j % hd;
        int at = node < 0 ? (slot * raw_rows + wanted % raw_rows) * hd + d : node * hd + d;
        pair_k[2 * r * hd + j] = node < 0 ? old_k[at] : new_k[at];
        pair_s[2 * r * hd + j] = node < 0 ? old_s[at] : new_s[at];
    }
}

extern "C" __global__ void tf_tree_commit(const TreePlane* __restrict__ planes, Commit c) {
    TreePlane p = planes[blockIdx.x];
    for (int s = 0; s < c.num_streams; ++s) {
        const CommitStream& cs = c.streams[s];
        for (int j = 0; j < cs.n; ++j) {
            int node = cs.path[j], pos = cs.q0 + j, to = 0;
            switch (p.kind) {
                case Ring: to = cs.slot * c.ring_rows + pos % c.ring_rows; break;
                case Raw: to = cs.slot * c.raw_rows + pos % c.raw_rows; break;
                case Compressed1: to = cs.base + pos; break;
                case Compressed2: to = (pos & 1) ? (cs.base + pos) / 2 : cs.end / 2 - 1; break;
                case Taps: to = cs.tap_offset + j; break;
            }
            for (int d = threadIdx.x; d < p.words; d += blockDim.x)
                p.dst[static_cast<size_t>(to) * p.words + d] = p.src[static_cast<size_t>(node) * p.words + d];
        }
    }
}

// Target readout after verification, independent of the draft sampler. One
// warp per 128 adjacent tokens, 1024 buckets per row (pad with the null key).
// Nonfinite logits force the dense host path, even in a losing bucket.
__device__ __forceinline__ unsigned target_max(unsigned x) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(~0u, x);
#else
    for (int d = 16; d; d >>= 1) x = max(x, __shfl_xor_sync(~0u, x, d));
    return x;
#endif
}

extern "C" __global__ void tf_tree_target_peaks(
    const float* logits, int vocab, Key* __restrict__ peaks) {
    tree_dependency();
    int bucket = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const float* row = logits + blockIdx.y * vocab;
    Key best = 0;
    #pragma unroll
    for (int j = 0; j < 128; j += 32) {
        int i = bucket * 128 + j + lane;
        if (i < vocab) {
            float x = row[i];
            best = max(best, isfinite(x) ? rank_key(x, i) : ~0ull);
        }
    }
    unsigned high = target_max(static_cast<unsigned>(best >> 32));
    unsigned low = target_max((best >> 32) == high ? static_cast<unsigned>(best) : 0u);
    if (!lane) peaks[blockIdx.y * 1024 + bucket] = (Key(high) << 32) | low;
}

struct TargetRow {
    Key count;
    uint2 items[64]; // original FP32 bits and token id, consumed only after stream sync
};
static_assert(sizeof(TargetRow) == 520);

// The twentieth best bucket maximum witnesses twenty distinct tokens at
// least that good. Only those twenty buckets can contain qualifying keys.
// Compact in shared memory so no global atomic targets the mapped host page.
extern "C" __global__ void tf_tree_target_collect(
    const float* logits, int vocab, const Key* peaks,
    TargetRow* __restrict__ out) {
    tree_dependency();
    using Sort = cub::BlockRadixSort<Key, 256, 4>;
    __shared__ typename Sort::TempStorage tmp;
    __shared__ Key top[20];
    __shared__ uint2 items[64];
    __shared__ unsigned count;
    int t = threadIdx.x, r = blockIdx.x;
    Key keys[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) keys[j] = peaks[r * 1024 + j * 256 + t];
    Sort(tmp).SortDescendingBlockedToStriped(keys);
    if (t < 20) top[t] = keys[0];
    if (!t) count = 0;
    __syncthreads();
    if (top[0] == ~0ull || !top[19]) {
        if (!t) out[r].count = 0;
        return;
    }
    const float* row = logits + r * vocab;
    for (int j = t; j < 20 * 128; j += 256) {
        unsigned winner = ~static_cast<unsigned>(top[j / 128]);
        unsigned i = (winner & ~127u) + j % 128;
        if (i < vocab) {
            float x = row[i];
            if (rank_key(x, i) >= top[19]) {
                unsigned n = atomicAdd(&count, 1u);
                if (n < 64) items[n] = make_uint2(__float_as_uint(x), i);
            }
        }
    }
    __syncthreads();
    // Overflow invalidates the entire batch. Never sample a truncated set.
    if (!t) out[r].count = count;
    if (count <= 64 && t < count) out[r].items[t] = items[t];
}

// ---------------------------------------------------------------------------
// 6. Wave r66 MARKOV_Q8: rank-local INT8 per-row quantized Markov head packing
//    and fused zero-stage Tensor-Core (m16n8k32 s8) Markov bias + top-4 scorer.
//    Reduces per-rank Markov head footprint from 31.56 MiB (FP16 > 24 MiB L2)
//    to 16.03 MiB (INT8 + FP32 scales < 24 MiB L2), eliminates dr.msc.stage
//    global round-trips, and caches dr_local once per unique active stream.
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ float warp_max_f32(float v) {
    for (int step = 16; step; step >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, step));
    return v;
}

__device__ __forceinline__ uint32_t pack4_i8(int a, int b, int c, int d) {
    return (static_cast<uint32_t>(a & 0xff)) |
           (static_cast<uint32_t>(b & 0xff) << 8) |
           (static_cast<uint32_t>(c & 0xff) << 16) |
           (static_cast<uint32_t>(d & 0xff) << 24);
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k32_s8(
    int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Quantize `nu` (1..16) BF16 embedding rows (matched to FP16 rounding of stock _bias)
// into padded shared memory smem_x[16][272] (0-way bank conflicts) + smem_sx[16].
__device__ __forceinline__ void quantize_emb_rows_q8(
    const uint16_t* __restrict__ emb, const int* __restrict__ utok, int nu,
    int8_t (*smem_x)[272], float* smem_sx) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int u = warp_id; u < nu; u += 8) {
        const uint4 raw = reinterpret_cast<const uint4*>(
            emb + static_cast<size_t>(utok[u]) * 256)[lane];
        const uint16_t* h16 = reinterpret_cast<const uint16_t*>(&raw);
        float fv[8];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = __half2float(__float2half_rn(bf16_to_f32(h16[j])));
            fv[j] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = warp_max_f32(amax);
        const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        if (lane == 0) smem_sx[u] = scale;
        int q[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int qi = __float2int_rn(fv[j] * inv);
            q[j] = max(-127, min(127, qi));
        }
        const uint32_t p0 = pack4_i8(q[0], q[1], q[2], q[3]);
        const uint32_t p1 = pack4_i8(q[4], q[5], q[6], q[7]);
        *reinterpret_cast<uint2*>(&smem_x[u][lane * 8]) = make_uint2(p0, p1);
    }
}

// Compute 16x256 INT8 dot products (K=256) for one 256-col vocab tile into smem_bias[16][256].
// Identical integer sum on sm_80+ (m16n8k32 tensor core) and sm_75 (__dp4a fallback).
__device__ __forceinline__ void gemm_tile_q8_to_smem(
    const int8_t (*smem_x)[272], const float* smem_sx, int nu,
    const uint2* __restrict__ tile_w, const float* __restrict__ tile_scales,
    __half (*smem_bias)[256]) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int tid4 = tid * 4;
#if __CUDA_ARCH__ >= 800
    int acc[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    for (int kt = 0; kt < 8; ++kt) {
        const int k0 = kt * 32;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_x[gid][k0 + tid4]);
        const uint32_t a1 = (nu > 8) ? *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][k0 + tid4]) : 0u;
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_x[gid][k0 + 16 + tid4]);
        const uint32_t a3 = (nu > 8) ? *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][k0 + 16 + tid4]) : 0u;
        const uint2* kw = tile_w + (kt * 8 + warp_id) * (4 * 32);
#pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            const uint2 b = kw[ns * 32 + lane];
            mma_m16n8k32_s8(acc[ns], a0, a1, a2, a3, b.x, b.y);
        }
    }
    const int r0 = gid;
    const int r1 = gid + 8;
    const float sx0 = (r0 < nu) ? smem_sx[r0] : 0.0f;
    const float sx1 = (r1 < nu) ? smem_sx[r1] : 0.0f;
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
        const int c0 = warp_id * 32 + ns * 8 + tid * 2;
        const float sw0 = tile_scales[c0];
        const float sw1 = tile_scales[c0 + 1];
        if (r0 < nu) {
            smem_bias[r0][c0] = __float2half_rn(static_cast<float>(acc[ns][0]) * sx0 * sw0);
            smem_bias[r0][c0 + 1] = __float2half_rn(static_cast<float>(acc[ns][1]) * sx0 * sw1);
        }
        if (r1 < nu) {
            smem_bias[r1][c0] = __float2half_rn(static_cast<float>(acc[ns][2]) * sx1 * sw0);
            smem_bias[r1][c0 + 1] = __float2half_rn(static_cast<float>(acc[ns][3]) * sx1 * sw1);
        }
    }
#else
    for (int ns = 0; ns < 4; ++ns) {
        const int col = warp_id * 32 + ns * 8 + gid;
        const float sw = tile_scales[col];
        for (int r = 0; r < nu; ++r) {
            int sum = 0;
            for (int kt = 0; kt < 8; ++kt) {
                const int k0 = kt * 32;
                const uint2 b = tile_w[((kt * 8 + warp_id) * 4 + ns) * 32 + lane];
                const int a_lo = *reinterpret_cast<const int*>(&smem_x[r][k0 + tid4]);
                const int a_hi = *reinterpret_cast<const int*>(&smem_x[r][k0 + 16 + tid4]);
                sum = __dp4a(a_lo, static_cast<int>(b.x), sum);
                sum = __dp4a(a_hi, static_cast<int>(b.y), sum);
            }
            sum += __shfl_xor_sync(~0u, sum, 1);
            sum += __shfl_xor_sync(~0u, sum, 2);
            if (tid == 0) {
                smem_bias[r][col] = __float2half_rn(static_cast<float>(sum) * smem_sx[r] * sw);
            }
        }
    }
#endif
}

} // namespace

// One-time load-time packer: quantizes this rank's slice [row0 .. row0 + n_cols, 256] of FP16
// markov_head into per-row INT8 + FP32 scale pre-swizzled for m16n8k32 B-fragment loads.
// Grid = (n_tiles, 1, 1), block = (256, 1, 1).
extern "C" __global__ void tf_markov_pack_q8(
    const __half* __restrict__ head, int row0, int n_cols,
    uint2* __restrict__ out_q8, float* __restrict__ out_scales) {
    __shared__ int8_t smem_b[8][8][256];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid4 = (lane & 3) * 4;
    const int tile = static_cast<int>(blockIdx.x);
    const int base_col = tile * 256 + warp_id * 32;

    for (int ns = 0; ns < 4; ++ns) {
        for (int r = 0; r < 8; ++r) {
            const int col = base_col + ns * 8 + r;
            if (col < n_cols) {
                const uint4 raw = reinterpret_cast<const uint4*>(
                    head + static_cast<size_t>(row0 + col) * 256)[lane];
                const __half* hv = reinterpret_cast<const __half*>(&raw);
                float fv[8];
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float v = __half2float(hv[j]);
                    fv[j] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
                amax = warp_max_f32(amax);
                const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                if (lane == 0) out_scales[col] = scale;
                int q[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int qi = __float2int_rn(fv[j] * inv);
                    q[j] = max(-127, min(127, qi));
                }
                *reinterpret_cast<uint2*>(&smem_b[warp_id][r][lane * 8]) =
                    make_uint2(pack4_i8(q[0], q[1], q[2], q[3]), pack4_i8(q[4], q[5], q[6], q[7]));
            } else {
                if (lane == 0) out_scales[col] = 0.0f;
                *reinterpret_cast<uint2*>(&smem_b[warp_id][r][lane * 8]) = make_uint2(0u, 0u);
            }
        }
        __syncwarp();
        for (int kt = 0; kt < 8; ++kt) {
            const int k0 = kt * 32;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_b[warp_id][gid][k0 + tid4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_b[warp_id][gid][k0 + 16 + tid4]);
            const size_t idx = (((static_cast<size_t>(tile) * 8 + kt) * 8 + warp_id) * 4 + ns) * 32 + lane;
            out_q8[idx] = make_uint2(b0, b1);
        }
        __syncwarp();
    }
}

// Standalone Q8 Markov bias (for linear mode / ProposalPass fallback).
// Grid = (n_tiles, 1, 1), block = (256, 1, 1).
extern "C" __global__ void tf_markov_bias_q8(
    const long long* tok, int t_stride, const int* slots,
    const uint16_t* __restrict__ emb, const uint2* __restrict__ head_q8,
    const float* __restrict__ head_scales, __half* __restrict__ out,
    int o_row, int n_rows, int n_cols) {
    tree_dependency();
    __shared__ int8_t smem_x[16][272];
    __shared__ __half smem_bias[16][256];
    __shared__ float smem_sx[16];
    __shared__ int smem_umap[16];
    __shared__ int smem_utok[16];
    __shared__ int smem_nu;

    if (threadIdx.x == 0) {
        int nu = 0;
        for (int r = 0; r < n_rows; ++r) {
            int t = static_cast<int>(tok[r * t_stride]);
            if (slots[t] < 0) {
                int dup = -1;
                for (int u = 0; u < nu; ++u) {
                    if (smem_utok[u] == t) { dup = u; break; }
                }
                if (dup >= 0) {
                    smem_umap[r] = dup;
                } else {
                    smem_utok[nu] = t;
                    smem_umap[r] = nu++;
                }
            } else {
                smem_umap[r] = -1;
            }
        }
        smem_nu = nu;
    }
    __syncthreads();
    const int nu = smem_nu;
    if (nu == 0) return;

    quantize_emb_rows_q8(emb, smem_utok, nu, smem_x, smem_sx);
    __syncthreads();
    const int tile = static_cast<int>(blockIdx.x);
    gemm_tile_q8_to_smem(
        smem_x, smem_sx, nu,
        head_q8 + static_cast<size_t>(tile) * (8 * 8 * 4 * 32),
        head_scales + static_cast<size_t>(tile) * 256,
        smem_bias);
    __syncthreads();

    const int col = tile * 256 + threadIdx.x;
    if (col < n_cols) {
        for (int r = 0; r < n_rows; ++r) {
            int u = smem_umap[r];
            if (u >= 0) out[static_cast<size_t>(r) * o_row + col] = smem_bias[u][threadIdx.x];
        }
    }
}

// Fused tree Markov bias + dr_local add + tile top-4/logsumexp reduction.
// Replaces both tri_markov._bias AND tf_tree_markov_tiles_batch in one launch.
// Grid = (n_tiles, 1, 1), block = (256, 1, 1).
extern "C" __global__ void tf_tree_markov_fused_q8(
    const float* dr_local, const uint16_t* __restrict__ emb,
    const uint2* __restrict__ head_q8, const float* __restrict__ head_scales,
    const __half* cache, const int* slots,
    const TreeBuildWork* work, int w_tot_cur, int level, int block_n,
    int w_per, int cols, int prefix, TreeStats* __restrict__ out, int n_tiles) {
    tree_dependency();
    __shared__ int8_t smem_x[16][272];
    __shared__ __half smem_bias[16][256];
    __shared__ float smem_sx[16];
    __shared__ int smem_owner[16];
    __shared__ int smem_slot[16];
    __shared__ int smem_umap[16];
    __shared__ int smem_utok[16];
    __shared__ int smem_nu;
    __shared__ int smem_stream_mask;

    if (threadIdx.x == 0) {
        int nu = 0;
        int smask = 0;
        for (int w = 0; w < w_tot_cur; ++w) {
            int s = batch_owner(work, w, w_per);
            smem_owner[w] = s;
            if (s >= 0) {
                smask |= (1 << s);
                int tok = static_cast<int>(work->batch_tokens[w]);
                int sl = slots[tok];
                smem_slot[w] = sl;
                if (sl < 0) {
                    int dup = -1;
                    for (int u = 0; u < nu; ++u) {
                        if (smem_utok[u] == tok) { dup = u; break; }
                    }
                    if (dup >= 0) {
                        smem_umap[w] = dup;
                    } else {
                        smem_utok[nu] = tok;
                        smem_umap[w] = nu++;
                    }
                } else {
                    smem_umap[w] = -1;
                }
            } else {
                smem_slot[w] = -1;
                smem_umap[w] = -1;
            }
        }
        smem_nu = nu;
        smem_stream_mask = smask;
    }
    __syncthreads();

    const int smask = smem_stream_mask;
    if (smask == 0) return;

    const int tile = static_cast<int>(blockIdx.x);
    const int nu = smem_nu;
    if (nu > 0) {
        quantize_emb_rows_q8(emb, smem_utok, nu, smem_x, smem_sx);
        __syncthreads();
        gemm_tile_q8_to_smem(
            smem_x, smem_sx, nu,
            head_q8 + static_cast<size_t>(tile) * (8 * 8 * 4 * 32),
            head_scales + static_cast<size_t>(tile) * 256,
            smem_bias);
        __syncthreads();
    }

    const int col = tile * 256 + threadIdx.x;
    float loc[TREE_MAX_STREAMS];
#pragma unroll
    for (int s = 0; s < TREE_MAX_STREAMS; ++s) {
        if ((smask & (1 << s)) && col < cols) {
            loc[s] = dr_local[static_cast<size_t>(s * block_n + level) * cols + col];
        } else {
            loc[s] = -CUDART_INF_F;
        }
    }

    for (int w = 0; w < w_tot_cur; ++w) {
        const int s = smem_owner[w];
        if (s < 0) continue;
        float score = -CUDART_INF_F;
        if (col < cols) {
            const int sl = smem_slot[w];
            const float bval = (sl < 0)
                ? __half2float(smem_bias[smem_umap[w]][threadIdx.x])
                : __half2float(cache[static_cast<size_t>(sl) * cols + col]);
            score = loc[s] + bval;
        }
        block_reduce_stats<false>(
            nullptr, cols, prefix, score,
            out + static_cast<size_t>(w) * n_tiles + tile);
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 7. Wave r66 Track C Stage 2 LiteTree-DSpark (228,870 BF16 params = 457.7 KiB):
//    Depth-conditioned residual rescorer over the existing 4 Markov candidates
//    plus outside class, gathering directly from frozen BF16 markov_embed.
// ---------------------------------------------------------------------------
// Payload offsets in BF16 elements (matches litetree.zig / train_litetree_dspark.py;
// gate_w, parent_w, child_w, mlp1_w stored transposed [in_dim, 256] for coalesced warp loads):
//   context_w [16, 5120]   :      0
//   gate_w_t  [16, 256]    :  81920
//   gate_b    [256]        :  86016
//   parent_wt [256, 256]   :  86272
//   child_wt  [256, 256]   : 151808
//   mlp1_w_t  [38, 256]    : 217344
//   mlp1_b    [256]        : 227072
//   mlp2_w    [6, 256]     : 227328
//   mlp2_b    [6]          : 228864

// Precompute context h[N, steps, 16] and bilinear gate g[N, steps, 256] ONCE per round.
// Grid = (steps, N, 1), block = (256, 1, 1).
extern "C" __global__ void tf_litetree_ctx_gate(
    const uint16_t* dr_xn, const uint16_t* __restrict__ lt_weights,
    int block_n, int steps, float* __restrict__ out_ctx, float* __restrict__ out_gate) {
    tree_dependency();
    __shared__ float smem_h[16];
    __shared__ float smem_red[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lv = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    const int row = s * block_n + lv;
    const int out_idx = s * steps + lv;

    float xv[20];
    const uint16_t* xrow = dr_xn + static_cast<size_t>(row) * 5120;
#pragma unroll
    for (int j = 0; j < 20; ++j) xv[j] = bf16_to_f32(xrow[j * 256 + tid]);

    for (int c = 0; c < 16; ++c) {
        const uint16_t* wc = lt_weights + static_cast<size_t>(c) * 5120;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 20; ++j) dot = fmaf(xv[j], bf16_to_f32(wc[j * 256 + tid]), dot);
        dot = warp_sum(dot);
        if (lane == 0) smem_red[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float total = warp_sum(lane < 8 ? smem_red[lane] : 0.0f);
            if (lane == 0) {
                smem_h[c] = total;
                out_ctx[static_cast<size_t>(out_idx) * 16 + c] = total;
            }
        }
        __syncthreads();
    }

    const uint16_t* gw = lt_weights + 81920;
    float gval = bf16_to_f32(lt_weights[86016 + tid]);
#pragma unroll
    for (int c = 0; c < 16; ++c) gval = fmaf(smem_h[c], bf16_to_f32(gw[c * 256 + tid]), gval);
    out_gate[static_cast<size_t>(out_idx) * 256 + tid] = gval;
}

// Batched level-wise LiteTree rescorer: runs once per level right after gatherF32(ranks).
// Grid = (w_tot_cur, 1, 1), block = (256, 1, 1).
extern "C" __global__ void tf_litetree_score_level(
    const TreeStats* ranks, MvtWork* __restrict__ work,
    const uint16_t* __restrict__ markov_embed, const uint16_t* __restrict__ lt_weights,
    const float* ctx_h, const float* ctx_gate,
    int level, int steps, int width) {
    tree_dependency();
    __shared__ float smem_ep[256];
    __shared__ float smem_ec[4][256];
    __shared__ float smem_lp[5];
    __shared__ unsigned smem_ids[4];
    __shared__ int smem_pr;
    __shared__ float smem_match[4];
    __shared__ float smem_feat[38];
    __shared__ float smem_raw[6];
    __shared__ float smem_red[8];

    const int w = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int s = work->owner[w];
    if (s < 0) {
        if (tid == 0) work->lt[w].active = 0;
        return;
    }

    if (tid == 0) {
        const TreeStats& a = ranks[w];
        const TreeStats& b = ranks[width + w];
        const double m = fmax(static_cast<double>(a.maximum), static_cast<double>(b.maximum));
        const double mass = static_cast<double>(a.mass) * exp(static_cast<double>(a.maximum) - m) +
                            static_cast<double>(b.mass) * exp(static_cast<double>(b.maximum) - m);
        const double lse = m + log(fmax(mass, 1e-30));
        int ia = 0, ib = 0;
        double sum_p = 0.0;
        for (int j = 0; j < 4; ++j) {
            bool second = b.val[ib] > a.val[ia] || (a.val[ia] == b.val[ib] && b.id[ib] < a.id[ia]);
            unsigned token = second ? b.id[ib] : a.id[ia];
            double logit = static_cast<double>(second ? b.val[ib++] : a.val[ia++]);
            double lp = fmin(0.0, logit - lse);
            smem_ids[j] = token;
            smem_lp[j] = static_cast<float>(lp);
            work->cur_logp[w][j] = static_cast<float>(lp);
            work->lt[w].ids[j] = token;
            sum_p += exp(lp);
        }
        const double out_p = fmax(1.0 - fmin(1.0, sum_p), 1e-12);
        smem_lp[4] = static_cast<float>(log(out_p));
        const int pp = work->parent[w];
        smem_pr = (level == 0 || pp < 0) ? 4 : min(3, max(0, meta_rank(work->pool[pp].meta)));
    }
    __syncthreads();

    // Load parent + 4 candidate frozen markov_embed rows (5 * 512 B = 2.5 KiB)
    const size_t ptok = static_cast<size_t>(work->batch_tokens[w]);
    smem_ep[tid] = bf16_to_f32(markov_embed[ptok * 256 + tid]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        smem_ec[j][tid] = bf16_to_f32(markov_embed[static_cast<size_t>(smem_ids[j]) * 256 + tid]);
    }
    __syncthreads();

    // Bilinear match: thread tid owns output coordinate tid in 0..255 (100% coalesced [K, 256] reads!)
    const uint16_t* pw = lt_weights + 86272;
    const uint16_t* cw = lt_weights + 151808;
    float u_t = 0.0f;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll 4
    for (int k = 0; k < 256; ++k) {
        const float wp = bf16_to_f32(pw[k * 256 + tid]);
        const float wc = bf16_to_f32(cw[k * 256 + tid]);
        u_t = fmaf(smem_ep[k], wp, u_t);
        v0 = fmaf(smem_ec[0][k], wc, v0);
        v1 = fmaf(smem_ec[1][k], wc, v1);
        v2 = fmaf(smem_ec[2][k], wc, v2);
        v3 = fmaf(smem_ec[3][k], wc, v3);
    }
    const int out_idx = s * steps + level;
    const float ug = u_t * ctx_gate[static_cast<size_t>(out_idx) * 256 + tid] * (1.0f / 16.0f);
    const float m_terms[4] = { v0 * ug, v1 * ug, v2 * ug, v3 * ug };
    for (int j = 0; j < 4; ++j) {
        float sv = warp_sum(m_terms[j]);
        if (lane == 0) smem_red[warp] = sv;
        __syncthreads();
        if (warp == 0) {
            float tot = warp_sum(lane < 8 ? smem_red[lane] : 0.0f);
            if (lane == 0) smem_match[j] = tot;
        }
        __syncthreads();
    }

    // Assemble 38 features in shared memory
    if (tid < 38) {
        float fv = 0.0f;
        if (tid < 4) fv = smem_lp[tid];
        else if (tid == 4) fv = fmaxf(smem_lp[4], -20.0f);
        else if (tid < 9) fv = (level == 0) ? 0.0f : work->prev_logp[w][tid - 5];
        else if (tid < 14) fv = ((tid - 9) == smem_pr) ? 1.0f : 0.0f;
        else if (tid < 19) fv = ((tid - 14) == level) ? 1.0f : 0.0f;
        else if (tid < 22) {
            int d_idx = static_cast<int>(work->depth_tag) - 1;
            if (d_idx < 0) d_idx = 0;
            if (d_idx > 2) d_idx = 2;
            fv = ((tid - 19) == d_idx) ? 1.0f : 0.0f;
        } else {
            fv = ctx_h[static_cast<size_t>(out_idx) * 16 + (tid - 22)];
        }
        smem_feat[tid] = fv;
    }
    __syncthreads();

    // MLP layer 1 (38 -> 256, 100% coalesced [38, 256] reads!) + SiLU
    const uint16_t* m1w = lt_weights + 217344;
    float h1 = bf16_to_f32(lt_weights[227072 + tid]);
#pragma unroll
    for (int f = 0; f < 38; ++f) h1 = fmaf(smem_feat[f], bf16_to_f32(m1w[f * 256 + tid]), h1);
    const float act = h1 / (1.0f + expf(-h1));

    // MLP layer 2 (256 -> 6)
    for (int r = 0; r < 6; ++r) {
        float sv = warp_sum(act * bf16_to_f32(lt_weights[227328 + static_cast<size_t>(r) * 256 + tid]));
        if (lane == 0) smem_red[warp] = sv;
        __syncthreads();
        if (warp == 0) {
            float tot = warp_sum(lane < 8 ? smem_red[lane] : 0.0f);
            if (lane == 0) smem_raw[r] = tot + bf16_to_f32(lt_weights[228864 + r]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float inv_temp = expf(fminf(4.0f, fmaxf(-4.0f, smem_raw[5])));
        for (int j = 0; j < 4; ++j) {
            work->lt[w].scores[j] = smem_lp[j] + smem_raw[j] + (inv_temp - 1.0f) * smem_lp[j] + smem_match[j];
        }
        work->lt[w].scores[4] = smem_lp[4] + smem_raw[4];
        work->lt[w].active = 1;
    }
}
