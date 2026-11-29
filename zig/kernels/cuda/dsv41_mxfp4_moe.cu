// DFly2 TP2 MXFP4 kernel ABI. All pointers are device pointers, matrices are contiguous.
// The original three entrypoints use one CTA to compute eight output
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
//
// Dense linear_add: block=256, grid=(ceil(n/8),ceil(rows/2)), shared=2*68*(k/32)
// (only 68*(k/32) needed for rows=1). One warp computes one output channel for
// up to two rows. pre_h: optional FP32[rows,n], pre_stride in FP32 elements;
// pre_stride=0 broadcasts a bias vector. Add in FP32 before the final cast.
//
// Grouped driver ABI (prototypes below). P=R*topk, R<=96, topk<=6, 128 experts.
// On one stream, allocate int32 work[2*P] and FP32 partial[P,d], then launch:
// group_pairs      <<<1,256>>>                                    pick -> work
// grouped_gate_up  <<<(ceil(inter/32),P),512,4*68*(d/32)>>>       x -> act[P,inter]
// grouped_down     <<<(ceil(d/32),P),256,4*68*(inter/32)>>>       act -> partial (unweighted)
// moe_reduce       <<<(ceil(d/256),R),256>>>                      partial -> out[R,d]
// Tiles carry up to four routes. Empty descriptors exit before touching activations.
// All grids are shape-only. The only atomics assign integer positions in an expert bucket.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdint.h>
#include <type_traits>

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
__global__ void tf_mxfp4_linear_add_kernel(const __nv_bfloat16* x, const uint8_t* codes, const uint8_t* scales,
    const float* pre_h, void* out, int32_t k, int32_t n, int32_t rows, int32_t pre_stride, int32_t out_f32);
__global__ void tf_mxfp4_group_pairs_kernel(const int32_t *pick, int32_t *work, int32_t rows, int32_t topk,
                                            int32_t route_stride);
__global__ void tf_mxfp4_moe_grouped_gate_up_kernel(const __nv_bfloat16 *x, const uint8_t *codes,
                                                    const uint8_t *scales, const int32_t *work,
                                                    __nv_bfloat16 *act, int32_t d, int32_t inter, int32_t topk);
__global__ void tf_mxfp4_moe_grouped_down_kernel(const __nv_bfloat16 *act, const uint8_t *codes,
                                                 const uint8_t *scales, const int32_t *work, float *partial,
                                                 int32_t d, int32_t inter);
__global__ void tf_mxfp4_moe_reduce_kernel(const float *partial, const float *route, const void *shared,
                                           float *out, int32_t d, int32_t topk, int32_t route_stride,
                                           int32_t shared_f32);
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
            unsigned a=(pair>>16)&0x7fff, b=pair&0x7fff;
            unsigned mag=max(a,b);
            unsigned lo=min(a ? max(1u,a>>7) : 255u,b ? max(1u,b>>7) : 255u);
            unsigned mask=__activemask();
            for (int delta=8; delta; delta/=2) {
                mag=max(mag,__shfl_down_sync(mask,mag,delta,16));
                lo=min(lo,__shfl_down_sync(mask,lo,delta,16));
            }
            if (i%16==0) {
                // Products are signed integers times a common power of two.
                // At exponent spread <=7, 32*255*12*2^7 < 2^24: every
                // group subtotal is exact in FP32. At <=9 each 8-term word is exact.
                unsigned hi=max(1u,mag>>7);
                unsigned flags=(hi!=255 && hi<=lo+7) | (unsigned(hi!=255 && hi<=lo+9)<<1);
                tile[i+i/16+16]=(mag<<16)|flags;
            }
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

namespace mxfp4 {
constexpr int tile_rows = 4;
constexpr int expert_count = 128;
constexpr int max_pairs = 96 * 6;
constexpr size_t group_workspace_bytes(int pairs) { return 2 * sizeof(int32_t) * pairs; }

// Decode four FP4 pairs once, then reuse the same register values for every tile row.
__device__ __forceinline__ float2 sliced_pair(uint32_t bytes, int i) {
    uint32_t pair = __byte_perm(bytes, 0, i == 0 ? 0x1404 : 0x3424);
    return __half22float2(__halves2half2(__ushort_as_half(pair), __ushort_as_half(pair >> 16)));
}
__device__ __forceinline__ uint32_t fp4_half_bytes(uint32_t nibbles) {
    uint32_t mag = __byte_perm(0x1e1c1800, 0x26242220, nibbles & 0x7777);
    return mag | (__byte_perm(nibbles << 4, nibbles, 0x5140) & 0x80808080u);
}

// The packed weight and scale are shared across all M products. Keep the same
// eight-term FP32 subtotals and pairwise group sum as the single-row ABI.
template <int M, class T, bool Bounds = false, bool Grouped = false>
__device__ __forceinline__ void tile_dot(uint4 w, uint8_t scale, const uint32_t *x, int pitch, T (&acc)[M], float* bound=nullptr) {
    T left[M], right[M];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t word = j == 0 ? w.x : j == 1 ? w.y : j == 2 ? w.z : w.w;
        float subtotal[M] = {};
        uint4 activation[M];
        if constexpr (Grouped) {
#pragma unroll
            for (int m = 0; m < M; ++m)
                activation[m] = reinterpret_cast<const uint4*>(x + m * pitch)[j * (pitch / 16)];
        }
#if __CUDA_ARCH__ < 1200 || (!defined(__CUDA_ARCH_SPECIFIC__) && !defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
        uint32_t h0 = fp4_half_bytes(word), h1 = fp4_half_bytes(word >> 16);
#endif
#pragma unroll
        for (int b = 0; b < 4; ++b) {
#if __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
            float2 wt = decode(uint8_t(word >> (8 * b)));
#else
            float2 wt = sliced_pair(b < 2 ? h0 : h1, b % 2);
#endif
#pragma unroll
            for (int m = 0; m < M; ++m) {
                uint32_t a;
                if constexpr (Grouped) {
                    uint4 v = activation[m];
                    a = b == 0 ? v.x : b == 1 ? v.y : b == 2 ? v.z : v.w;
                } else {
                    a = x[m * pitch + 4 * j + b];
                }
                subtotal[m] = fmaf(__uint_as_float(a << 16), wt.x, subtotal[m]);
                subtotal[m] = fmaf(__uint_as_float(a & 0xffff0000u), wt.y, subtotal[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (j == 0)
                left[m] = subtotal[m];
            if (j == 1)
                left[m] += subtotal[m];
            if (j == 2)
                right[m] = subtotal[m];
            if (j == 3) {
                T group = left[m] + (right[m] + subtotal[m]);
                T term;
                if constexpr (Grouped && std::is_same<T, double>::value) {
                    // The packed decoder divides by 256. Every compensated
                    // E8M0 exponent fits in FP64, including scales 247..254.
                    int exponent = int(scale) + (1023 - 127 + 8);
                    double factor = scale == 255 ? CUDART_NAN : __hiloint2double(exponent << 20, 0);
                    term = group * factor;
                } else {
                    term = apply_scale(group, scale);
                }
                acc[m]+=term;
                if constexpr (Bounds) {
                    uint32_t info=x[m*pitch+16];
                    float magnitude=fabsf(term);
                    // Exact group sums only incur rounding in the outer reduction.
                    // Use the original absolute product bound for wide exponent ranges.
                    if (!(info&1) || !(magnitude>=0x1p-126f))
                        magnitude=apply_scale(__uint_as_float(info&0xffff0000u)*(32.f*6.f/256.f),scale);
                    bound[m]+=magnitude;
                }
            }
        }
    }
}

template<int M, bool F32>
__device__ __forceinline__ void linear(const __nv_bfloat16* x,const uint8_t* codes,const uint8_t* scales,
                                      const float* pre_h,void* out,int row,int k,int n,int pre_stride) {
    extern __shared__ uint32_t tile[];
    int groups=k/32,pitch=17*groups;
#pragma unroll
    for (int m=0; m<M; ++m) stage<!F32>(x+(row+m)*k,tile+m*pitch,groups);
    int lane=threadIdx.x%32,o=blockIdx.x*8+threadIdx.x/32;
    if (o>=n) return;
    size_t base=size_t(o)*groups;
    float sum[M]={}, bound[M]={};
    for (int g=lane; g<groups; g+=32) {
        uint8_t s=scales[base+g];
        tile_dot<M,float,!F32>(reinterpret_cast<const uint4*>(codes)[base+g],s,tile+17*g,pitch,sum,bound);
    }
#pragma unroll
    for (int m=0; m<M; ++m) {
        float v=sum_warp(sum[m]);
        float add=pre_h ? pre_h[(row+m)*pre_stride+o] : 0.f;
        if constexpr (!F32) {
            // The parallel dot can straddle a BF16 midpoint. Test the interval
            // after the residual as cancellation may move the rounding boundary.
            float error=sum_warp(bound[m])*((16+(groups+31)/32)*0x1p-23f);
            float low=v-error, high=v+error;
            if (pre_h) { low=__fadd_rn(low,add); high=__fadd_rn(high,add); }
            bool ambiguous=!isfinite(error) ||
                __bfloat16_as_ushort(__float2bfloat16_rn(low))!=__bfloat16_as_ushort(__float2bfloat16_rn(high));
            if (__shfl_sync(0xffffffff,int(ambiguous),0)) {
                double exact=0.;
                for (int g=lane; g<groups; g+=32) {
                    const uint32_t* block=tile+m*pitch+17*g;
                    const uint8_t* w=codes+16*(base+g);
                    double value=(block[16]&2) ? dot_group<double,float>(w,block) : dot_group<double,double>(w,block);
                    exact+=apply_scale(value,scales[base+g]);
                }
                v=float(sum_warp(exact));
            }
        }
        if (lane==0) {
            if (pre_h) v=__fadd_rn(v,add);
            if constexpr (F32) static_cast<float*>(out)[(row+m)*n+o]=v;
            else static_cast<__nv_bfloat16*>(out)[(row+m)*n+o]=__float2bfloat16_rn(v);
        }
    }
}

template<int M>
__device__ __forceinline__ void linear_output(const __nv_bfloat16* x,const uint8_t* codes,const uint8_t* scales,
        const float* pre_h,void* out,int row,int k,int n,int pre_stride,int out_f32) {
    if (out_f32) linear<M,true>(x,codes,scales,pre_h,out,row,k,n,pre_stride);
    else linear<M,false>(x,codes,scales,pre_h,out,row,k,n,pre_stride);
}

template <bool Gate, int M>
__device__ void grouped(const __nv_bfloat16 *x, const uint8_t *codes, const uint8_t *scales,
                        const int32_t *order, int expert, void *out, int k, int n, int topk, uint32_t *tile) {
    const int groups = k / 32;
    const int pitch = groups * 16;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        int pair = order[m];
        int row = Gate ? pair / topk : pair;
        // Transpose eight-BF16 vectors so adjacent lanes load adjacent uint4s.
        // Existing callers can also pass subviews aligned to a BF16 pair.
        auto* src = reinterpret_cast<const uint32_t*>(x + row * k);
        auto* dst = reinterpret_cast<uint4*>(tile + m * pitch);
        for (int i = threadIdx.x; i < 4 * groups; i += blockDim.x) {
            uint4 v = reinterpret_cast<uintptr_t>(src) % alignof(uint4) == 0
                ? reinterpret_cast<const uint4*>(src)[i]
                : make_uint4(src[4*i], src[4*i+1], src[4*i+2], src[4*i+3]);
            dst[(i % 4) * groups + i / 4] = v;
        }
    }
    __syncthreads();
    using Sum = typename std::conditional<Gate, double, float>::type;
    constexpr int channels = Gate ? 16 : 8;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll 1
    for (int wave = 0; wave < 32 / channels; ++wave) {
        int o = blockIdx.x * 32 + wave * channels + warp;
        if (o >= n) continue;
        size_t base = (size_t(expert) * n + o) * groups * (Gate ? 2 : 1);
        // Two half-warps own gate and up for small tiles. Recreate the first
        // (offset 16) step of the original warp reduction before folding each
        // half. For four rows a full warp completes each projection in turn,
        // so only four rounded gate values stay live across the second pass.
        constexpr bool split = Gate && M < 4;
        using Saved = typename std::conditional<split, double, float>::type;
        Saved first[M];
#pragma unroll
        for (int pass = 0; pass < (Gate ? 2 : 1); ++pass) {
            Sum accum[M] = {};
            int start = split ? (lane & 15) + 16 * pass : lane;
            int projection = split ? lane / 16 : pass;
            for (int g = start; g < groups; g += 32) {
                size_t i = base + (Gate ? (g / 8) * 16 + g % 8 + 8 * projection : g);
                tile_dot<M, Sum, false, true>(__ldcs(reinterpret_cast<const uint4*>(codes) + i),
                                              __ldcs(scales + i), tile + 4 * g, pitch, accum);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if constexpr (Gate) {
                    if (pass == 0) {
                        if constexpr (split) first[m] = accum[m];
                        else first[m] = float(sum_warp(accum[m]));
                        continue;
                    }
                    float gate, up;
                    if constexpr (split) {
                        double v = first[m] + accum[m];
#pragma unroll
                        for (int delta = 8; delta; delta /= 2)
                            v += __shfl_down_sync(0xffffffff, v, delta, 16);
                        gate = float(v);
                        up = __shfl_sync(0xffffffff, gate, 16);
                    } else {
                        gate = first[m];
                        up = float(sum_warp(accum[m]));
                    }
                    if (lane == 0) {
                        if (gate > 10.f) gate = 10.f;
                        if (up > 10.f) up = 10.f;
                        if (up < -10.f) up = -10.f;
                        static_cast<__nv_bfloat16*>(out)[order[m] * n + o] =
                            __float2bfloat16_rn((gate / (1.f + expf(-gate))) * up);
                    }
                } else {
                    float v = sum_warp(accum[m]);
                    if (lane == 0) static_cast<float*>(out)[order[m] * n + o] = v;
                }
            }
        }
    }
}

template <bool Gate>
__device__ __forceinline__ void grouped_tile(const __nv_bfloat16 *x, const uint8_t *codes,
                                             const uint8_t *scales, const int32_t *work, void *out, int k,
                                             int n, int topk) {
    int descriptor = work[blockIdx.y];
    if (!descriptor)
        return;
    int len = (descriptor >> 8) & 7, expert = descriptor & 127;
    const int32_t *order = work + gridDim.y + (descriptor >> 11);
    extern __shared__ uint4 staged_vectors[];
    auto* tile = reinterpret_cast<uint32_t*>(staged_vectors);
    if (len == 1)
        grouped<Gate, 1>(x, codes, scales, order, expert, out, k, n, topk, tile);
    else if (len == 2)
        grouped<Gate, 2>(x, codes, scales, order, expert, out, k, n, topk, tile);
    else if (len == 3)
        grouped<Gate, 3>(x, codes, scales, order, expert, out, k, n, topk, tile);
    else
        grouped<Gate, 4>(x, codes, scales, order, expert, out, k, n, topk, tile);
}
} // namespace mxfp4

extern "C" __global__ void __launch_bounds__(256)
    tf_mxfp4_group_pairs_kernel(const int32_t *pick, int32_t *work, int32_t rows, int32_t topk,
                                int32_t route_stride) {
    using namespace mxfp4;
    __shared__ int count[expert_count], starts[expert_count], warps[4], tile_warps[4];
    __shared__ int rank_expert[max_pairs];
    int tid = threadIdx.x, pairs = rows * topk;
    if (tid < expert_count)
        count[tid] = 0;
    __syncthreads();
    for (int p = tid; p < pairs; p += 256) {
        int e = pick[(p / topk) * route_stride + p % topk];
        rank_expert[p] = (atomicAdd(count + e, 1) << 8) | e;
        work[p] = 0;
    }
    __syncthreads();
    if (tid < expert_count) {
        int c = count[tid], t = (c + tile_rows - 1) / tile_rows;
        int nc = c, nt = t, lane = tid % 32, warp = tid / 32;
#pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
            int dc = __shfl_up_sync(0xffffffff, nc, delta);
            int dt = __shfl_up_sync(0xffffffff, nt, delta);
            if (lane >= delta) {
                nc += dc;
                nt += dt;
            }
        }
        if (lane == 31) {
            warps[warp] = nc;
            tile_warps[warp] = nt;
        }
        starts[tid] = nc - c;
        count[tid] = nt - t; // exclusive tile base within the warp
    }
    __syncthreads();
    if (tid < expert_count) {
        for (int w = 0; w < tid / 32; ++w) {
            starts[tid] += warps[w];
            count[tid] += tile_warps[w];
        }
    }
    __syncthreads();
    for (int p = tid; p < pairs; p += 256) {
        int packed = rank_expert[p], e = packed & 127, rank = packed >> 8;
        int pos = starts[e] + rank;
        work[pairs + pos] = p;
        if (rank % tile_rows == 0) {
            int end = e == expert_count - 1 ? pairs : starts[e + 1];
            work[count[e] + rank / tile_rows] = (pos << 11) | (min(tile_rows, end - pos) << 8) | e;
        }
    }
}

extern "C" __global__ void __launch_bounds__(512, 2)
    tf_mxfp4_moe_grouped_gate_up_kernel(const __nv_bfloat16 *x, const uint8_t *codes, const uint8_t *scales,
                                        const int32_t *work, __nv_bfloat16 *act, int32_t d, int32_t inter,
                                        int32_t topk) {
    mxfp4::grouped_tile<true>(x, codes, scales, work, act, d, inter, topk);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_mxfp4_moe_grouped_down_kernel(const __nv_bfloat16 *act, const uint8_t *codes, const uint8_t *scales,
                                     const int32_t *work, float *partial, int32_t d, int32_t inter) {
    mxfp4::grouped_tile<false>(act, codes, scales, work, partial, inter, d, 1);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_mxfp4_moe_reduce_kernel(const float *partial, const float *route, const void *shared, float *out,
                               int32_t d, int32_t topk, int32_t route_stride, int32_t shared_f32) {
    int row = blockIdx.y, o = blockIdx.x * 256 + threadIdx.x;
    if (o >= d)
        return;
    float sum = 0.f;
    for (int k = 0; k < topk; ++k)
        sum = fmaf(partial[(row * topk + k) * d + o], route[row * route_stride + k], sum);
    int i = row * d + o;
    if (shared)
        sum += shared_f32 ? static_cast<const float *>(shared)[i]
                          : __bfloat162float(static_cast<const __nv_bfloat16 *>(shared)[i]);
    out[i] = sum;
}

extern "C" __global__ void __launch_bounds__(256,4)
tf_mxfp4_linear_kernel(const __nv_bfloat16* x,const uint8_t* codes,const uint8_t* scales,void* out,
                       int32_t k,int32_t n,int32_t out_f32) {
    mxfp4::linear_output<1>(x,codes,scales,nullptr,out,blockIdx.y,k,n,0,out_f32);
}

extern "C" __global__ void __launch_bounds__(256,4)
tf_mxfp4_linear_add_kernel(const __nv_bfloat16* x,const uint8_t* codes,const uint8_t* scales,
        const float* pre_h,void* out,int32_t k,int32_t n,int32_t rows,int32_t pre_stride,int32_t out_f32) {
    int row=2*blockIdx.y;
    if (row+1<rows) mxfp4::linear_output<2>(x,codes,scales,pre_h,out,row,k,n,pre_stride,out_f32);
    else mxfp4::linear_output<1>(x,codes,scales,pre_h,out,row,k,n,pre_stride,out_f32);
}
