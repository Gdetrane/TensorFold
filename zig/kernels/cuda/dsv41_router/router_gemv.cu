// Narrow fused router from TensorFold v1.3.7, with the r24 rowmm_parts / route_parts arithmetic.
#define DSV41_RG_NO_TORCH
#include "../dsv41_exl3_opt/primitives.cuh"
#include <cuda/atomic>

namespace dsv41_rg {
constexpr int D = 5120, E = 384, K = 6, slots = K + 1;
struct Args {
    const uint16_t* x;  // [rows, D] bf16
    const half* w;      // [E, D] fp16
    const float* bias;
    int* pick;
    float* wts;
    float* logits;
    unsigned* count;
    int rows, shared_id;
    float scale;
};

__device__ __forceinline__ float score(float z) {
    // Triton tl.exp, tl.log and tl.sqrt. Keep the 1 + exp rounding for negative logits.
    float exp_z, s;
    asm("ex2.approx.f32 %0, %1;" : "=f"(exp_z) : "f"(__fmul_rn(z, 0x1.715476p+0f)));
    float sp = z > 20.0f ? z : logf(__fadd_rn(1.0f, exp_z));
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(s) : "f"(sp));
    return s;
}

__device__ __forceinline__ void select_row(Args a, int r, int lane) {
    float scores[E / 32], choices[E / 32];
#pragma unroll
    for (int i = 0; i < E / 32; ++i) {
        int e = 32 * i + lane;
        scores[i] = score(__ldcg(a.logits + r * E + e));
        choices[i] = __fadd_rn(scores[i], a.bias[e]);
    }
    float values[K], total = 0;
#pragma unroll
    for (int t = 0; t < K; ++t) {
        float best = -INFINITY;
        int id = 512;
#pragma unroll
        for (int i = 0; i < E / 32; ++i) {
            if (choices[i] > best || (choices[i] == best && id == 512)) {
                best = choices[i];
                id = 32 * i + lane;
            }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            float v = __shfl_xor_sync(0xffffffff, best, o);
            int e = __shfl_xor_sync(0xffffffff, id, o);
            if (v > best || (v == best && e < id)) { best = v; id = e; }
        }
        // route_parts sums the masked scores. If there is no equal maximum, its sentinel is NB.
        float mine = 0;
#pragma unroll
        for (int i = 0; i < E / 32; ++i)
            if (32 * i + lane == id) { mine = scores[i]; choices[i] = -INFINITY; }
        values[t] = __shfl_sync(0xffffffff, mine, id & 31);
        total = __fadd_rn(total, values[t]);
        if (lane == 0) a.pick[r * slots + t] = id;
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < K; ++t) {
            float v;
            asm("div.full.f32 %0, %1, %2;" : "=f"(v) : "f"(values[t]), "f"(__fadd_rn(total, 1e-20f)));
            a.wts[r * slots + t] = __fmul_rn(v, a.scale); // the kit stores FP32
        }
        a.pick[r * slots + K] = a.shared_id;
        a.wts[r * slots + K] = 1;
    }
}

#include "router_narrow.cuh"
} // namespace dsv41_rg

#define ROUTER(RT) extern "C" __global__ __launch_bounds__(128) void dsv41_router_r##RT(dsv41_rg::Args a) { dsv41_rg::narrow<RT>(a); }
ROUTER(1)
ROUTER(2)
ROUTER(4)
ROUTER(8)
ROUTER(16)
