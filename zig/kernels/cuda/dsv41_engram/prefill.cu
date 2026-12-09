// One TP2 row per CTA. Four groups reproduce the four 128-thread gate reductions
// of the served kit. The FP32 partials already sit in rank order after allGather.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace {
constexpr int D = 5120, streams = 4, stripe = 1024, group_threads = 128;

template<class T> struct alignas(16) Eight { T x[8]; };
using B8 = Eight<__nv_bfloat16>;
using H8 = Eight<__half>;
using F8 = Eight<float>;

__device__ __forceinline__ B8 sum8(const float* rank0, const float* rank1, int col) {
    const F8 a = *reinterpret_cast<const F8*>(rank0 + col);
    const F8 b = *reinterpret_cast<const F8*>(rank1 + col);
    B8 sum;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        sum.x[j] = __float2bfloat16_rn(__fadd_rn(a.x[j], b.x[j]));
    return sum;
}

__device__ __forceinline__ B8 sum8(const __nv_bfloat16* rank0, const __nv_bfloat16* rank1, int col) {
    const B8 a = *reinterpret_cast<const B8*>(rank0 + col);
    const B8 b = *reinterpret_cast<const B8*>(rank1 + col);
    B8 sum;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        sum.x[j] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(a.x[j]), __bfloat162float(b.x[j])));
    return sum;
}

__device__ __forceinline__ B8 sum8(const __half* rank0, const __half* rank1, int col) {
    const H8 a = *reinterpret_cast<const H8*>(rank0 + col);
    const H8 b = *reinterpret_cast<const H8*>(rank1 + col);
    B8 sum;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        sum.x[j] = __float2bfloat16_rn(__fmul_rn(__fadd_rn(__half2float(a.x[j]), __half2float(b.x[j])), 16.0f));
    return sum;
}

// Each thread owns eight consecutive columns of each stripe. Fold columns in
// order, then butterfly lanes (16,8,4,2,1) and warps (2,1), as in _engram_gate.
__device__ __forceinline__ float reduce_warp(const float (&x)[8]) {
    float v = x[0];
    #pragma unroll
    for (int j = 1; j < 8; ++j) v = __fadd_rn(v, x[j]);
    #pragma unroll
    for (int step = 16; step; step >>= 1)
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, step));
    return v;
}

__device__ __forceinline__ float reduce_group(const float (&warp)[4]) {
    return __fadd_rn(__fadd_rn(warp[0], warp[2]), __fadd_rn(warp[1], warp[3]));
}

__device__ __forceinline__ float gate_sqrt(float x) {
    float y;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float reciprocal(float x) {
    float y;
    asm("div.full.f32 %0, 0f3f800000, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float gate(float hh, float kk, float hk, float eps) {
    const float h = reciprocal(gate_sqrt(__fmaf_rn(hh, 1.f/D, eps)));
    const float k = reciprocal(gate_sqrt(__fmaf_rn(kk, 1.f/D, eps)));
    const float dot = ((h * k) * hk) * __int_as_float(0x3c64f92e);
    const float mag = gate_sqrt(fmaxf(fabsf(dot), 1.e-6f));
    const float x = (dot < 0.f ? mag : -mag) * __int_as_float(0x3fb8aa3b);
    float exp;
    asm("ex2.approx.f32 %0, %1;" : "=f"(exp) : "f"(x));
    return reciprocal(1.f + exp);
}
template<class Partial>
__device__ __forceinline__ void engram_pf_impl(const Partial* rank0, const Partial* rank1, const __nv_bfloat16* h,
                                               const float* qk, __nv_bfloat16* out, float eps) {
    const int row = blockIdx.x, stream = threadIdx.x / group_threads;
    const int t = threadIdx.x % group_threads;
    const int kv_row = row * (streams + 1) * D;
    const int h_row = (row * streams + stream) * D;
    __shared__ B8 value[D / 8];
    __shared__ float sums[streams][3][4], weight[streams];

    for (int v = threadIdx.x; v < D / 8; v += blockDim.x)
        value[v] = sum8(rank0, rank1, kv_row + streams * D + v * 8);

    float hh[8] = {}, kk[8] = {}, hk[8] = {};
    // Keep four stripes per stream in shared memory and the last in registers.
    // The complete hidden row plus the value would exceed 50 KiB/CTA.
    __shared__ B8 saved[D / stripe - 1][streams * group_threads];
    B8 last;
    #pragma unroll 1
    for (int s = 0; s < D / stripe; ++s) {
        const int col = s * stripe + t * 8;
        const B8 residual = *reinterpret_cast<const B8*>(h + h_row + col);
        if (s == D / stripe - 1) last = residual;
        else saved[s][threadIdx.x] = residual;
        const B8 key = sum8(rank0, rank1, kv_row + stream * D + col);
        const F8 w = *reinterpret_cast<const F8*>(qk + stream * D + col);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float a = __bfloat162float(residual.x[j]);
            const float b = __bfloat162float(key.x[j]);
            hh[j] = __fmaf_rn(a, a, hh[j]);
            kk[j] = __fmaf_rn(b, b, kk[j]);
            hk[j] = __fmaf_rn(__fmul_rn(a, w.x[j]), b, hk[j]);
        }
    }
    const float sh = reduce_warp(hh), sk = reduce_warp(kk), sd = reduce_warp(hk);
    if ((t & 31) == 0) {
        sums[stream][0][t / 32] = sh;
        sums[stream][1][t / 32] = sk;
        sums[stream][2][t / 32] = sd;
    }
    __syncthreads();
    if (t == 0) {
        weight[stream] = gate(reduce_group(sums[stream][0]), reduce_group(sums[stream][1]),
                              reduce_group(sums[stream][2]), eps);
    }
    __syncthreads();
    const float g = weight[stream];
    #pragma unroll
    for (int s = 0; s < D / stripe; ++s) {
        const int col = s * stripe + t * 8;
        const B8 residual = s == D / stripe - 1 ? last : saved[s][threadIdx.x];
        const B8 v = value[col / 8];
        B8 y;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            y.x[j] = __float2bfloat16_rn(__fmaf_rn(g, __bfloat162float(v.x[j]),
                                                     __bfloat162float(residual.x[j])));
        *reinterpret_cast<B8*>(out + h_row + col) = y;
    }
}
}

extern "C" __global__ __launch_bounds__(512, 2)
void dsv41_engram_pf(const float* rank0, const float* rank1, const __nv_bfloat16* h,
                     const float* qk, __nv_bfloat16* out, float eps) {
    engram_pf_impl(rank0, rank1, h, qk, out, eps);
}

extern "C" __global__ __launch_bounds__(512, 2)
void dsv41_engram_pf_bf16(const __nv_bfloat16* rank0, const __nv_bfloat16* rank1, const __nv_bfloat16* h,
                          const float* qk, __nv_bfloat16* out, float eps) {
    engram_pf_impl(rank0, rank1, h, qk, out, eps);
}

extern "C" __global__ __launch_bounds__(512, 2)
void dsv41_engram_pf_f16(const __half* rank0, const __half* rank1, const __nv_bfloat16* h,
                         const float* qk, __nv_bfloat16* out, float eps) {
    engram_pf_impl(rank0, rank1, h, qk, out, eps);
}
