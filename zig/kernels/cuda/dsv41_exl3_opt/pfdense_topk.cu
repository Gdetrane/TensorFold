// The r24 projections plus the optional prefill index selector, in the same kit image.
#include "pfdense.cu"

namespace {
constexpr int threads = 1024;
constexpr int items = 32;

struct Selection {
    unsigned hi, lo, remaining, above, equal;
    int done;
};

// Each lane owns eight consecutive bins. Find the digit containing rank
// 'want' and how many entries in that bin the top-k still needs.
__device__ __forceinline__ void choose_digit(const unsigned* hist, Selection& s, int shift) {
    const unsigned lane = threadIdx.x;
    const unsigned want = s.remaining;
    const unsigned top = 255 - 8 * lane;
    unsigned sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += hist[top - j];
    unsigned prefix = sum;
#pragma unroll
    for (unsigned step = 1; step < 32; step *= 2) {
        const unsigned other = __shfl_up_sync(0xffffffff, prefix, step);
        if (lane >= step) prefix += other;
    }
    unsigned before = prefix - sum;
    __syncwarp(); // every lane has read the old rank before the winner publishes the next one
    if (before < want && want <= prefix) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned digit = top - j, count = hist[digit];
            if (want <= before + count) {
                unsigned& word = shift >= 32 ? s.hi : s.lo;
                word |= digit << (shift & 31);
                s.remaining = want - before;
                s.done = (s.remaining == count || shift == 0);
                return;
            }
            before += count;
        }
    }
}
} // namespace

// keys.topk(512, sorted=false). The signed high words stay in registers across
// radix passes. Read low words only for ties or selected values; _topk_finish
// still sorts the selected indices and applies the original visibility mask.
extern "C" __global__ __launch_bounds__(threads)
void dsv41_prefill_topk512(const long long* keys, long long stride, int n, long long* out) {
    __shared__ unsigned hist[256];
    __shared__ Selection s;
    const long long* row = keys + blockIdx.x * stride;
    const uint2* words = reinterpret_cast<const uint2*>(row);
    out += blockIdx.x * 512;
    const int tid = threadIdx.x;
    unsigned high[items];
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int i = j * threads + tid;
        high[j] = i < n ? (words[i].y ^ 0x80000000u) : 0;
    }
    if (!tid) s = {0, 0, 512, 0, 0, 0};
    unsigned hi_mask = 0, lo_mask = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const unsigned hi = s.hi, lo = s.lo;
#pragma unroll
        for (int j = 0; j < items; ++j) {
            const int i = j * threads + tid;
            if (i < n && (high[j] & hi_mask) == hi) {
                const unsigned v = shift >= 32 ? high[j] : words[i].x;
                if (shift >= 32 || (v & lo_mask) == lo) {
                    const unsigned bin = (v >> (shift & 31)) & 255;
                    const unsigned peers = __match_any_sync(__activemask(), bin);
                    if ((tid & 31) == __ffs(peers) - 1) atomicAdd(hist + bin, __popc(peers));
                }
            }
        }
        __syncthreads();
        if (tid < 32) choose_digit(hist, s, shift);
        __syncthreads();
        if (shift >= 32) hi_mask |= 255u << (shift & 31);
        else lo_mask |= 255u << shift;
        if (s.done) break;
    }
    // More-significant prefixes and the cutoff bin own disjoint ranges.
    // Even an all-equal row returns precisely 512 values.
    const unsigned hi = s.hi, lo = s.lo, first_equal = 512 - s.remaining;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int i = j * threads + tid;
        const unsigned h = high[j] & hi_mask;
        if (i < n && h >= hi) {
            const unsigned low = words[i].x, l = low & lo_mask;
            const auto key = (uint64_t(high[j] ^ 0x80000000u) << 32) | low;
            if (h > hi || l > lo) {
                out[atomicAdd(&s.above, 1u)] = static_cast<long long>(key);
            } else if (l == lo) {
                const unsigned at = first_equal + atomicAdd(&s.equal, 1u);
                if (at < 512) out[at] = static_cast<long long>(key);
            }
        }
    }
}
