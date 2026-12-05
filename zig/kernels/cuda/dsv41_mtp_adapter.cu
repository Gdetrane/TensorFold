// Final DSpark RMSNorm rows and output are BF16; both dots and SiLU stay in FP32.
// A is [rank,5120], B is [5120,rank], both row-major FP16. Each output
// has one reduction tree independent of batch size. Launch on the head stream.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
constexpr int hidden = 5120;
constexpr int tile_rows = 5;
__device__ __forceinline__ float warp_sum(float x) {
    for (int delta = 16; delta; delta /= 2)
        x += __shfl_down_sync(0xffffffff, x, delta);
    return x;
}
}

// One CTA per bottleneck coordinate and five input rows, 128 threads.
extern "C" __global__ void tf_mtp_adapter_down(const __nv_bfloat16 *h, const __half *a,
                                                float *z, int rows, int rank) {
    int col = blockIdx.x, row = blockIdx.y * tile_rows;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float partial[tile_rows][4];
    float sum[tile_rows] = {};
    for (int k = threadIdx.x; k < hidden; k += 128) {
        float w = __half2float(a[col * hidden + k]);
        #pragma unroll
        for (int i = 0; i < tile_rows; ++i)
            if (row + i < rows)
                sum[i] = fmaf(w, __bfloat162float(h[(row + i) * hidden + k]), sum[i]);
    }
    #pragma unroll
    for (int i = 0; i < tile_rows; ++i) {
        float v = warp_sum(sum[i]);
        if (lane == 0) partial[i][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < tile_rows && row + threadIdx.x < rows) {
        const float *p = partial[threadIdx.x];
        float v = (p[0] + p[1]) + (p[2] + p[3]);
        z[(row + threadIdx.x) * rank + col] = v / (1.0f + expf(-v));
    }
}

namespace {
__device__ __forceinline__ void store(__nv_bfloat16 *out, __nv_bfloat16 h, float v) {
    *out = v == 0.f ? h : __float2bfloat16_rn(__bfloat162float(h) + v);
}

__device__ __forceinline__ void store(float *out, __nv_bfloat16 h, float v) {
    *out = v == 0.f ? __bfloat162float(h) : __bfloat162float(h) + v;
}

// Eight adjacent lanes reduce one output coordinate. Preserve the post-norm input for replay capture.
template<typename Output>
__device__ __forceinline__ void project_up(const __nv_bfloat16 *h, const __half *b, const float *z,
                                           Output *out, int rows, int rank) {
    constexpr int lanes = 8;
    int col = blockIdx.x * (128 / lanes) + threadIdx.x / lanes;
    int row = blockIdx.y * tile_rows;
    int lane = threadIdx.x % lanes;
    float sum[tile_rows] = {};
    for (int k = lane; k < rank; k += lanes) {
        float w = __half2float(b[col * rank + k]);
        #pragma unroll
        for (int i = 0; i < tile_rows; ++i)
            if (row + i < rows) sum[i] = fmaf(w, z[(row + i) * rank + k], sum[i]);
    }
    #pragma unroll
    for (int i = 0; i < tile_rows; ++i) {
        float v = sum[i];
        for (int offset = lanes / 2; offset; offset /= 2)
            v += __shfl_down_sync(0xffffffff, v, offset, lanes);
        if (lane == 0 && row + i < rows) {
            int idx = (row + i) * hidden + col;
            store(out + idx, h[idx], v);
        }
    }
}
} // namespace

extern "C" __global__ void tf_mtp_adapter_up(const __nv_bfloat16 *h, const __half *b, const float *z,
                                              __nv_bfloat16 *out, int rows, int rank) {
    project_up(h, b, z, out, rows, rank);
}

// Qualification entry point: compare FP32 arithmetic before the serving head's BF16 store.
extern "C" __global__ void tf_mtp_adapter_up_f32(const __nv_bfloat16 *h, const __half *b, const float *z,
                                                  float *out, int rows, int rank) {
    project_up(h, b, z, out, rows, rank);
}
