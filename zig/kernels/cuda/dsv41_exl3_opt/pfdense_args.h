// TensorFold pfdense launch ABI, mirrored by exl3_prefill.zig.
#pragma once

#include <cstdint>

namespace dsv41_pfd {

enum OutType : int { OUT_F16 = 0, OUT_BF16 = 1, OUT_F32 = 2, OUT_F16_S16 = 3 };

struct Args {
    const void* xh;            // [M, K] fp16, the rotated input (upstream rot_in), contiguous
    const uint32_t* T;         // strips or in-place lanes; both use the same 128-column block and k-step strides
    long long stride_k, stride_nb;
    const void* svh;           // fp16 [N]
    const void* bias;          // fp16 [N] or null
    void* out;                 // [M, N] view of OutType, unit column stride, row stride o_stride (elements)
    long long o_stride;
    int M, K, N, group, out_type;
};

}  // namespace dsv41_pfd
