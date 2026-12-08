// Opt-in DSpark attention. A CTA owns one (draft row, local head). The inputs
// are the same already-rotated BF16 keys and queries as the sparse AOT path.
#include <cuda_bf16.h>
#include <stdint.h>

extern "C" __global__ __launch_bounds__(256)
void tf_dspark_window_kernel(const __nv_bfloat16 *queries, const __nv_bfloat16 *rings,
                             const __nv_bfloat16 *block_keys, const float *sink,
                             const int64_t *last, const int64_t *base, const int64_t *count,
                             __nv_bfloat16 *out, int ring_rows, int block_rows, float scale) {
    constexpr int hd = 512;
    const int row = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    const int lane = t % 32, warp = t / 32;
    const int history = count[row], keys = history + block_rows;
    // Keep RoPE at the original absolute positions. Only physical rows wrap.
    const int start = (last[row] + 1 - history) % ring_rows;
    const auto *ring = rings + base[row] * hd;
    const auto *block = block_keys + (row / block_rows) * block_rows * hd;
    const auto offset = ((int64_t)row * gridDim.y + head) * hd;
    __shared__ float scores[1024 + 8], partial[8];
    float q[hd / 32];
    #pragma unroll
    for (int j = 0; j < hd / 32; ++j) q[j] = __bfloat162float(queries[offset + j * 32 + lane]);
    for (int i = warp; i < keys; i += 8) {
        const int physical = start + i < ring_rows ? start + i : start + i - ring_rows;
        const auto *k = i < history ? ring + physical * hd : block + (i - history) * hd;
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < hd / 32; ++j) dot = fmaf(q[j], __bfloat162float(k[j * 32 + lane]), dot);
        for (int d = 16; d; d >>= 1) dot += __shfl_down_sync(0xffffffff, dot, d);
        if (!lane) scores[i] = dot * scale;
    }
    __syncthreads();
    float peak = sink[head];
    for (int i = t; i < keys; i += 256) peak = fmaxf(peak, scores[i]);
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, d));
    if (!lane) partial[warp] = peak;
    __syncthreads();
    for (int i = 0; i < 8; ++i) peak = fmaxf(peak, partial[i]);
    __syncthreads();
    float sum = t == 0 ? expf(sink[head] - peak) : 0.f;
    for (int i = t; i < keys; i += 256) {
        const float p = expf(scores[i] - peak);
        scores[i] = p;
        sum += p;
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!lane) partial[warp] = sum;
    __syncthreads();
    float denom = 0.f;
    for (int i = 0; i < 8; ++i) denom += partial[i];
    float a = 0.f, b = 0.f;
    for (int i = 0; i < keys; ++i) {
        const int physical = start + i < ring_rows ? start + i : start + i - ring_rows;
        const auto *v = i < history ? ring + physical * hd : block + (i - history) * hd;
        a = fmaf(scores[i], __bfloat162float(v[t]), a);
        b = fmaf(scores[i], __bfloat162float(v[256 + t]), b);
    }
    out[offset + t] = __float2bfloat16_rn(a / denom);
    out[offset + 256 + t] = __float2bfloat16_rn(b / denom);
}
