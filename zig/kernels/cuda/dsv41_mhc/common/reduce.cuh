// TensorFold v1.3.7 reduce.cuh: warp butterfly in Triton's descending-offset order.
#pragma once
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, offset));
    return v;
}
