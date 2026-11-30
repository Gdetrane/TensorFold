// One CTA per confidence logit. The collapsed rows retain the full block
// stride; Markov writes the anchor plus 'steps' predictions per stream.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdint.h>

extern "C" __global__ __launch_bounds__(256)
void tf_dspark_conf_kernel(const __nv_bfloat16 *xc, const __nv_bfloat16 *embed,
                           const int64_t *tokens, const __half *weight, float *out,
                           int hidden, int rank, int vocab, int block_rows, int steps) {
    const int step = blockIdx.x, stream = blockIdx.y;
    const int output = stream * steps + step;
    const int64_t token = tokens[stream * (steps + 1) + step];
    if (token < 0 || token >= vocab) {
        if (threadIdx.x == 0) out[output] = -CUDART_INF_F;
        return;
    }
    const __nv_bfloat16 *x = xc + (stream * block_rows + step) * hidden;
    const __nv_bfloat16 *e = embed + token * rank;
    float sum = 0.f;
    for (int i = threadIdx.x; i < hidden; i += 256)
        sum = fmaf(__bfloat162float(x[i]), __half2float(weight[i]), sum);
    for (int i = threadIdx.x; i < rank; i += 256)
        sum = fmaf(__bfloat162float(e[i]), __half2float(weight[hidden + i]), sum);

    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float partial[8];
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < 8 ? partial[lane] : 0.f;
        for (int offset = 4; offset; offset /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane == 0) out[output] = sum;
    }
}
