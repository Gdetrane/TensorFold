// DFly2 TP2 MXFP4 kernel ABI. All pointers are device pointers, matrices are contiguous.
// The three declarations below are the launch contract. One CTA computes eight output
// channels for one route/row, with 256 threads. d=5120, inter=1152. Pass topk=3
// for the DFly2 checkpoint (128 routed experts). The kernels also support topk=6.
// gate_up grid=(ceil(inter/8),R*topk); down grid=(ceil(d/8),R);
// linear grid=(ceil(n/8),M). For EACH launch pass 68*(K/32) dynamic shared bytes,
// K=d/inter/k respectively. K must be divisible by 32. Compile with --ftz=false.
//
// Compile the production MoE image for sm_121a or sm_121f to enable native packed
// FP4 conversion. Both generic sm_121 and sm_75 use an integer magnitude LUT.
//
// Rank-local repack_dfly2.py ABI, four contiguous U8 buffers, 128 B aligned:
// gate_up.weight [128,1152,20,256] = 128 B w1 then 128 B w3 per K stripe.
// gate_up.scale  [128,1152,20,16]  =   8 B w1 then   8 B w3 per K stripe.
// down.weight [128,5120,576], down.scale [128,5120,36].
// A gate/up stripe covers 256 logical K columns per projection. Eight consecutive
// lanes load one projection's stripe via eight aligned uint4 loads. d divisible by 256.
// Down/linear codes [expert,n,K/2], scales [expert,n,K/32] (linear omits expert).
// Full stripes follow one another in row-major order; store the last partial stripe
// tightly (w2: 4 full stripes + 64 bytes, 36 scales/row). No padding between rows.
// Checkpoint I8 codes are raw E2M1 pairs: low nibble for even c, high for odd c.
// F8_E8M0 scale byte s scales 32 columns by 2^(s-127), including 0 -> 2^-127;
// 255 denotes NaN. Each entire buffer is contiguous across experts.
// BF16 x[R,d], int32 pick[R,route_stride], float route[R,route_stride]; use first
// topk slots (route_stride may include the shared expert). gate_up writes BF16
// act[R,topk,inter]. Project and evaluate SwiGLU in FP32, then cast once. down sums routed experts then adds
// optional shared[R,d] and writes float out[R,d]. shared_f32/out_f32: 0 = BF16, 1 = float, null shared = none.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

extern "C" {
__global__ void tf_mxfp4_moe_gate_up_kernel(const __nv_bfloat16* x, const uint8_t* codes, const uint8_t* scales,
                                            const int32_t* pick, __nv_bfloat16* act, int32_t d, int32_t inter,
                                            int32_t topk, int32_t route_stride);
__global__ void tf_mxfp4_moe_down_kernel(const __nv_bfloat16* act, const uint8_t* codes, const uint8_t* scales,
                                         const int32_t* pick, const float* route, const void* shared,
                                         float* out, int32_t d, int32_t inter, int32_t topk,
                                         int32_t route_stride, int32_t shared_f32);
__global__ void tf_mxfp4_linear_kernel(const __nv_bfloat16* x, const uint8_t* codes, const uint8_t* scales,
                                       void* out, int32_t k, int32_t n, int32_t out_f32);
}

namespace mxfp4 {

// Work with E2M1 / 256 so the unscaled sum of 32 terms cannot overflow even
// with the largest finite BF16 activation (32*6/256 < 1). The smallest
// possible nonzero BF16 * E2M1 / 256 product is 2^-142, representable in FP32.
template <class T> __device__ __forceinline__ T apply_scale(T partial, uint8_t s) {
    if (s <= 246)
        return partial * __uint_as_float(uint32_t(s + 8) << 23);
    if (s == 255)
        return __int_as_float(0x7fc00000);
    // Compensating the high exponent in the scale itself would overflow.
    return (partial * 256.f) * __uint_as_float(uint32_t(s) << 23);
}

__device__ __forceinline__ float2 decode(uint8_t packed) {
// CUDA exposes packed FP4 conversion on architecture- and family-specific targets.
#if __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    unsigned int halves;
    asm("{ .reg .b8 lo, hi; mov.b16 {lo, hi}, %1; cvt.rn.f16x2.e2m1x2 %0, lo; }"
        : "=r"(halves)
        : "h"((uint16_t)packed));
    auto h = __halves2half2(__ushort_as_half(halves), __ushort_as_half(halves >> 16));
    return __half22float2(__hmul2(h, __float2half2_rn(0x1p-8f)));
#else
    // 2*magnitude in consecutive 4-bit fields: 0,1,2,3,4,6,8,12.
    unsigned lo = packed, hi = packed >> 4;
    float a = ((0xc8643210u >> (4 * (lo & 7))) & 15) * 0x1p-9f;
    float b = ((0xc8643210u >> (4 * (hi & 7))) & 15) * 0x1p-9f;
    return make_float2((lo & 8) ? -a : a, (hi & 8) ? -b : b);
#endif
}

// Coalesced activation load once per CTA. One pad word per group lets the warp
// subsequently read the same pair position from 32 groups without bank conflicts.
template <bool bounds = false>
__device__ __forceinline__ void stage(const __nv_bfloat16* x, uint32_t* tile, int groups) {
    for (int i = threadIdx.x; i < groups * 16; i += blockDim.x) {
        uint32_t pair = reinterpret_cast<const uint32_t*>(x)[i];
        tile[i + i / 16] = pair;
        if constexpr (bounds) {
            // Store each group's upper bound in its padding word.
            unsigned mag = max((pair >> 16) & 0x7fffU, pair & 0x7fffU);
            unsigned mask = __activemask();
            for (int delta = 8; delta; delta /= 2)
                mag = max(mag, __shfl_down_sync(mask, mag, delta, 16));
            if (i % 16 == 0)
                tile[i + i / 16 + 16] = mag << 16;
        }
    }
    __syncthreads();
}

template <class T> __device__ __forceinline__ T dot_word(uint32_t w, const uint32_t* x) {
    T sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wt = decode(static_cast<uint8_t>(w >> (8 * i)));
        uint32_t pair = x[i];
        sum += T(__uint_as_float(pair << 16)) * wt.x;
        sum += T(__uint_as_float(pair & 0xffff0000u)) * wt.y;
    }
    return sum;
}

template <class T = float, class Term = float>
__device__ __forceinline__ T dot_group(const uint8_t* codes, const uint32_t* x) {
    uint4 w = *reinterpret_cast<const uint4*>(codes);
    return (T(dot_word<Term>(w.x, x)) + dot_word<Term>(w.y, x + 4)) +
           (T(dot_word<Term>(w.z, x + 8)) + dot_word<Term>(w.w, x + 12));
}

template <class T> __device__ __forceinline__ T sum_warp(T x) {
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        x += __shfl_down_sync(0xffffffff, x, delta);
    return x;
}

__device__ __forceinline__ float dot(const uint8_t* codes, const uint8_t* scales, const uint32_t* tile,
                                     int groups) {
    float accum = 0.f;
    for (int g = threadIdx.x % 32; g < groups; g += 32)
        accum += apply_scale(dot_group(codes + 16 * g, tile + 17 * g), scales[g]);
    return sum_warp(accum);
}

// A small FP32 error can straddle a BF16 midpoint. Bound the parallel sum's
// absolute error by gamma(depth) * sum(abs(x*w)), using 6*max(abs(x))
// for each group's 32 terms. Widen only an ambiguous final cast. The bound
// covers 8 FMAs, two pairwise additions, lane accumulation, and 5 shuffles.
__device__ __forceinline__ float bf16_dot(const uint8_t* codes, const uint8_t* scales, const uint32_t* tile,
                                          int groups) {
    float approx = 0.f, bound = 0.f;
    int lane = threadIdx.x % 32;
    for (int g = lane; g < groups; g += 32) {
        uint8_t s = scales[g];
        approx += apply_scale(dot_group(codes + 16 * g, tile + 17 * g), s);
        bound += apply_scale(__uint_as_float(tile[17 * g + 16]) * (32.f * 6.f / 256.f), s);
    }
    approx = sum_warp(approx);
    bound = sum_warp(bound) * ((16 + (groups + 31) / 32) * 0x1p-23f);
    bool ambiguous = !isfinite(bound) || __bfloat16_as_ushort(__float2bfloat16_rn(approx - bound)) !=
                                             __bfloat16_as_ushort(__float2bfloat16_rn(approx + bound));
    if (__shfl_sync(0xffffffff, int(ambiguous), 0)) {
        double exact = 0.;
        for (int g = lane; g < groups; g += 32)
            exact += apply_scale(dot_group<double, double>(codes + 16 * g, tile + 17 * g), scales[g]);
        approx = float(sum_warp(exact));
    }
    return approx;
}
} // namespace mxfp4

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_mxfp4_moe_gate_up_kernel(const __nv_bfloat16* x, const uint8_t* codes, const uint8_t* scales,
                                const int32_t* pick, __nv_bfloat16* act, int32_t d, int32_t inter, int32_t topk,
                                int32_t route_stride) {
    extern __shared__ uint32_t tile[];
    int pair = blockIdx.y, row = pair / topk, o = blockIdx.x * 8 + threadIdx.x / 32;
    int groups = d / 32;
    mxfp4::stage(x + row * d, tile, groups);
    if (o >= inter)
        return;
    int expert = pick[row * route_stride + pair % topk];
    size_t base = (size_t(expert) * inter + o) * (2 * groups);
    // A BF16 rounding boundary in this activation feeds every down channel. Keep
    // the register-local 8-term FMAs in FP32; widen the sum of those subtotals
    // until each complete projection is rounded to FP32 for the SwiGLU.
    double gate_sum = 0., up_sum = 0.;
    for (int g = threadIdx.x % 32; g < groups; g += 32) {
        size_t i = base + (g / 8) * 16 + g % 8;
        gate_sum += mxfp4::apply_scale(mxfp4::dot_group<double>(codes + 16 * i, tile + 17 * g), scales[i]);
        up_sum +=
            mxfp4::apply_scale(mxfp4::dot_group<double>(codes + 16 * (i + 8), tile + 17 * g), scales[i + 8]);
    }
    float gate = float(mxfp4::sum_warp(gate_sum));
    float up = float(mxfp4::sum_warp(up_sum));
    if (threadIdx.x % 32 == 0) {
        if (gate > 10.f)
            gate = 10.f;
        if (up > 10.f)
            up = 10.f;
        if (up < -10.f)
            up = -10.f;
        float silu = gate / (1.f + expf(-gate));
        act[pair * inter + o] = __float2bfloat16_rn(silu * up);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_mxfp4_moe_down_kernel(const __nv_bfloat16* act, const uint8_t* codes, const uint8_t* scales,
                             const int32_t* pick, const float* route, const void* shared, float* out, int32_t d,
                             int32_t inter, int32_t topk, int32_t route_stride, int32_t shared_f32) {
    extern __shared__ uint32_t tile[];
    int row = blockIdx.y, o = blockIdx.x * 8 + threadIdx.x / 32;
    int groups = inter / 32;
    float sum = 0.f;
    for (int k = 0; k < topk; ++k) {
        mxfp4::stage(act + (row * topk + k) * inter, tile, groups);
        if (o < d) {
            int i = row * route_stride + k;
            size_t base = (size_t(pick[i]) * d + o) * groups;
            float value = mxfp4::dot(codes + 16 * base, scales + base, tile, groups);
            sum = fmaf(value, route[i], sum);
        }
        __syncthreads();
    }
    if (threadIdx.x % 32 == 0 && o < d) {
        int i = row * d + o;
        if (shared)
            sum += shared_f32 ? static_cast<const float*>(shared)[i]
                              : __bfloat162float(static_cast<const __nv_bfloat16*>(shared)[i]);
        out[i] = sum;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_mxfp4_linear_kernel(const __nv_bfloat16* x, const uint8_t* codes, const uint8_t* scales, void* out,
                           int32_t k, int32_t n, int32_t out_f32) {
    extern __shared__ uint32_t tile[];
    int row = blockIdx.y, o = blockIdx.x * 8 + threadIdx.x / 32;
    int groups = k / 32;
    mxfp4::stage<true>(x + row * k, tile, groups);
    if (o >= n)
        return;
    size_t base = size_t(o) * groups;
    float value = out_f32 ? mxfp4::dot(codes + 16 * base, scales + base, tile, groups)
                          : mxfp4::bf16_dot(codes + 16 * base, scales + base, tile, groups);
    if (threadIdx.x % 32 == 0) {
        if (out_f32)
            static_cast<float*>(out)[row * n + o] = value;
        else
            static_cast<__nv_bfloat16*>(out)[row * n + o] = __float2bfloat16_rn(value);
    }
}
