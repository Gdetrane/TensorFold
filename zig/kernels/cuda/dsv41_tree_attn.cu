// The tree changes the source addresses of K/V, never the attention arithmetic.
// Materialize each query's logical ring for the stock _sparse_attn_part / rot merge.
#include <cuda_fp16.h>
#include <stdint.h>
#include <math_constants.h>

struct TreeRow {
    int pos, mask, slot, parent, base;
};

__device__ __forceinline__ int ancestor_at(unsigned mask, int depth) {
    while (depth-- > 0) mask &= mask - 1;
    return __ffs(mask) - 1;
}

// Grid (window, queries), both rings contain packed BF16 vectors.
// Only live history or an ancestor is ever addressed. The private output is cyclic in window.
extern "C" __global__ void tf_tree_window(const uint4* history, const uint4* tree,
        uint4* view, const TreeRow* rows, int window, int ring_rows, int vectors) {
    int r = blockIdx.y, pos = rows[r].pos - window + 1 + int(blockIdx.x);
    if (pos < 0) return;
    int slot = pos % ring_rows;
    const uint4* source = history + (rows[0].slot + slot) * vectors;
    int depth = pos - rows[0].pos;
    if (depth >= 0) {
        int node = ancestor_at(rows[r].mask, depth);
        source = tree + ((rows[0].pos + node) % ring_rows) * vectors;
    }
    uint4* dst = view + (r * window + pos % window) * vectors;
    for (int j = threadIdx.x; j < vectors; j += blockDim.x) dst[j] = source[j];
}

// A partial and an all-gather record. PAD makes this three 16-byte RDMA words.
struct TreeStats { float val[4]; unsigned id[4]; float maximum, mass; unsigned pad[2]; };

namespace tree_reduce {
__device__ __forceinline__ unsigned long long key(float x, unsigned id) {
    unsigned bits = __float_as_uint(x == 0 ? 0.f : x);
    unsigned ordered = bits ^ ((bits >> 31) ? ~0u : (1u << 31));
    return (static_cast<unsigned long long>(ordered) << 32) | ~id;
}

__device__ __forceinline__ float value(unsigned long long k) {
    unsigned high = k >> 32;
    return __uint_as_float(high ^ ((high >> 31) ? (1u << 31) : ~0u));
}

__device__ __forceinline__ unsigned long long warp_best(unsigned long long v) {
    for (int step=16; step; step/=2) v = max(v, __shfl_xor_sync(~0u, v, step));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int step=16; step; step/=2) v += __shfl_xor_sync(~0u, v, step);
    return v;
}

template<bool merge>
__device__ __forceinline__ void block(const TreeStats* part, int n, int prefix,
        float score, TreeStats* dst) {
    __shared__ unsigned long long winners[8];
    __shared__ float sums[8], maximum;
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int i = blockIdx.x * 256 + tid;
    unsigned long long best = 0;
    int rank = 0;
    if (i<n) best = merge ? key(part[i].val[0], part[i].id[0]) : key(score,prefix+i);
    for (int j=0; j<4; ++j) {
        auto w = warp_best(best);
        if (!lane) winners[warp] = w;
        __syncthreads();
        auto k = warp_best(lane<8 ? winners[lane] : 0ull);
        if (!tid) {
            dst->val[j] = k ? value(k) : -CUDART_INF_F;
            dst->id[j] = ~unsigned(k);
            if (!j) maximum = dst->maximum = value(k);
        }
        if (best==k && i<n) {
            ++rank;
            best = (merge && rank<4) ? key(part[i].val[rank],part[i].id[rank]) : 0;
        }
        __syncthreads();
    }
    float s = 0;
    if (i<n) s = merge ? part[i].mass * expf(part[i].maximum - maximum) : expf(score - maximum);
    s = warp_sum(s);
    if (!lane) sums[warp] = s;
    __syncthreads();
    s = warp_sum(lane<8 ? sums[lane] : 0.f);
    if (!tid) {
        dst->mass = s;
        dst->pad[0] = dst->pad[1] = 0;
    }
}
}

extern "C" __global__ void tf_tree_markov_tiles(const float* base, const __half* stage,
        const __half* cache, const int* slots, int prev, int cols, int prefix, TreeStats* out) {
    int i = blockIdx.x*256 + threadIdx.x;
    int slot = slots[prev];
    const __half* bias = slot < 0 ? stage : cache + size_t(slot)*cols;
    float score = i<cols ? base[i] + __half2float(bias[i]) : -CUDART_INF_F;
    tree_reduce::block<false>(nullptr, cols, prefix, score, out+blockIdx.x);
}

extern "C" __global__ void tf_tree_markov_rank(const TreeStats* part, int n, TreeStats* out) {
    tree_reduce::block<true>(part,n,0,0,out);
}

// One block per state plane. A plane uses disjoint private source and live destination.
// Packed 32-bit copies also serve index scale rows narrower than 16 bytes.
struct TreePlane { const unsigned* src; unsigned* dst; int words, kind; };
enum { Ring, Raw, Compressed1, Compressed2, Taps };
struct Commit {
    int q0, slot, base, end, ring_rows, raw_rows, n, path[6];
};
extern "C" __global__ void tf_tree_commit(const TreePlane* planes, Commit c) {
    TreePlane p = planes[blockIdx.x];
    // Incomplete ratio-2 groups use a single trash row in the extent. Sequential copies
    // preserve the final write there, including its rounding, when several groups are kept.
    for (int j=0; j<c.n; ++j) {
        int node=c.path[j], pos=c.q0+j, from=node, to=0;
        switch (p.kind) {
            case Ring: from=(c.q0+node)%c.ring_rows; to=c.slot*c.ring_rows+pos%c.ring_rows; break;
            case Raw: to=c.slot*c.raw_rows+pos%c.raw_rows; break;
            case Compressed1: to=c.base+pos; break;
            case Compressed2: to=(pos&1) ? (c.base+pos)/2 : c.end/2-1; break;
            case Taps: to=j; break;
        }
        for (int d=threadIdx.x; d<p.words; d+=blockDim.x)
            p.dst[size_t(to)*p.words+d] = p.src[size_t(from)*p.words+d];
    }
}


// Construct the pair used by the stock FP32 compressor. At an odd root the preceding
// even row comes from the live raw ring. An incomplete pair writes only scratch.
extern "C" __global__ void tf_tree_pairs(const unsigned* old_k, const unsigned* old_s,
        const unsigned* new_k, const unsigned* new_s, unsigned* pair_k, unsigned* pair_s,
        const TreeRow* rows, int hd, int raw_rows, int ring_rows) {
    int r=blockIdx.x, p=rows[r].pos, slot=rows[0].slot/ring_rows;
    for (int j=threadIdx.x; j<2*hd; j+=blockDim.x) {
        int wanted=(p&~1)+j/hd;
        int node = wanted==p ? r : (wanted<p ? rows[r].parent : -1);
        int d=j%hd;
        int at=node<0 ? (slot*raw_rows+wanted%raw_rows)*hd+d : node*hd+d;
        pair_k[2*r*hd+j] = node<0 ? old_k[at] : new_k[at];
        pair_s[2*r*hd+j] = node<0 ? old_s[at] : new_s[at];
    }
}

// For the index scorer, present identical logical rows at every candidate position.
// For attention gather only its selected rows and preserve their order and invalid entries.
extern "C" __global__ void tf_tree_packed(const unsigned* codes, const unsigned* scales,
        const unsigned* tree_codes, const unsigned* tree_scales, unsigned* view_c, unsigned* view_s,
        const long long* picks, long long* view_picks, const TreeRow* rows,
        int width, int ratio, int code_words, int scale_words, int selected, int first_row) {
    int r=blockIdx.y, j=blockIdx.x*blockDim.y+threadIdx.y;
    if (j>=width) return;
    int dst=r*width+j;
    int ix=selected ? int(picks[dst]) : j;
    int end=(ix+1)*ratio-1;
    bool valid=ix>=0 && end<=rows[first_row+r].pos;
    if (selected && !threadIdx.x) view_picks[dst]=valid ? dst : -1;
    if (!valid) return;
    int at=rows[0].base/ratio+ix;
    if (end>=rows[0].pos) {
        at=ancestor_at(rows[first_row+r].mask,end-rows[0].pos);
        codes=tree_codes;
        scales=tree_scales;
    }
    for (int d=threadIdx.x; d<code_words; d+=blockDim.x)
        view_c[size_t(dst)*code_words+d]=codes[size_t(at)*code_words+d];
    for (int d=threadIdx.x; d<scale_words; d+=blockDim.x)
        view_s[size_t(dst)*scale_words+d]=scales[size_t(at)*scale_words+d];
}
