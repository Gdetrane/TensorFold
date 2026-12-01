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
// grouped_gate_up  <<<(ceil(inter/32),P),256,4*64*min(32,d/32)>>>       x -> act[P,inter]
// grouped_down     <<<(ceil(d/32),P),256,4*64*(inter/32)>>>       act -> partial (unweighted)
// moe_reduce       <<<(ceil(d/256),R),256>>>                      partial -> out[R,d]
// grouped_gate_up also accepts 512 threads and the original larger shared allocation.
// Tiles carry up to four routes. Empty descriptors exit before touching activations.
// The current host substitutes prepare + cached_gate for the first two stages.
// prepare: <<<1+ceil(R*d/2048),256>>> writes work and transposed BF16 into partial.
// cached_gate: <<<(ceil(inter/4),min(P,8)),256>>> reads those rows; down then reuses partial.
// All grids are shape-only. The only atomics assign integer positions in a large bucket.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

// Accumulate FP32 word subtotals with their addition residuals before the
// final FP32 projection. The BF16 SwiGLU cast is sensitive to midpoints.
struct GateSum {
    float hi, lo;
    __device__ __forceinline__ void add(float value) {
        float total = __fadd_rn(hi, value);
        float delta = __fsub_rn(total, hi);
        lo += __fsub_rn(hi, __fsub_rn(total, delta)) + __fsub_rn(value, delta);
        hi = total;
    }
    __device__ __forceinline__ float reduce() {
#pragma unroll
        for (int delta = 16; delta; delta >>= 1) {
            float a = __shfl_down_sync(0xffffffff, hi, delta);
            lo += __shfl_down_sync(0xffffffff, lo, delta);
            add(a);
        }
        return isfinite(hi) ? hi + lo : hi;
    }
};

__device__ __forceinline__ __nv_bfloat16 gate_activation(float gate, float up) {
    if (gate > 10.f) gate = 10.f;
    if (up > 10.f) up = 10.f;
    if (up < -10.f) up = -10.f;
    return __float2bfloat16_rn((gate / (1.f + expf(-gate))) * up);
}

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
// eight-term FP32 subtotals and projection-specific sum as the single-row ABI.
enum class TileInput { padded, shared, cached };

template <int M, bool Bounds = false, TileInput Input = TileInput::padded, class Sum = float>
__device__ __forceinline__ void tile_dot(uint4 w, uint8_t scale, const uint32_t* x, int pitch, Sum (&acc)[M],
                                         float* bound = nullptr, const int* offsets = nullptr) {
    float left[M], right[M];
#if __CUDA_ARCH__ >= 1200
// Keeping a word at a time live avoids spilling multi-row activations on GB10.
#pragma unroll((Input == TileInput::cached || (Input == TileInput::shared && !std::is_same_v<Sum, GateSum>)) ? 1 : 4)
#else
#pragma unroll
#endif
    for (int j = 0; j < 4; ++j) {
        uint32_t word = j == 0 ? w.x : j == 1 ? w.y : j == 2 ? w.z : w.w;
        float subtotal[M] = {};
        uint4 activation[M];
        if constexpr (Input != TileInput::padded) {
#pragma unroll
            for (int m = 0; m < M; ++m)
                if constexpr (Input == TileInput::cached)
                    activation[m] = __ldg(reinterpret_cast<const uint4*>(x + offsets[m]) + j * (pitch / 16));
                else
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
                if constexpr (Input != TileInput::padded) {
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
            if constexpr (std::is_same_v<Sum, GateSum>) {
                acc[m].add(apply_scale(subtotal[m], scale));
            } else {
                if (j == 0)
                    left[m] = subtotal[m];
                if (j == 1)
                    left[m] += subtotal[m];
                if (j == 2)
                    right[m] = subtotal[m];
                if (j == 3) {
                    float group = left[m] + (right[m] + subtotal[m]);
                    float term = apply_scale(group, scale);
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
        tile_dot<M,!F32>(reinterpret_cast<const uint4*>(codes)[base+g],s,tile+17*g,pitch,sum,bound);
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

constexpr int gate_stripe_groups = 32;
// SM75 has at most two resident 512-thread blocks. GB10 supports three.
#if __CUDA_ARCH__ >= 1200
constexpr int gate_min_blocks = 3;
constexpr int cached_gate_min_blocks = 4;
#else
constexpr int gate_min_blocks = 2;
constexpr int cached_gate_min_blocks = 2;
#endif
constexpr int gate_shared_bytes(int k) {
    return tile_rows * 64 * (k / 32 < gate_stripe_groups ? k / 32 : gate_stripe_groups);
}

__device__ __forceinline__ int div_topk(int x, int topk) {
    return topk == 3 ? (x / 3) : (x / topk);
}

// Fused gate+up dot product for M=1 shared activations: reads each activation
// uint4 from shared memory once and accumulates both projections in exact
// GateSum order.
__device__ __forceinline__ void tile_dot_gate_up_m1(uint4 wg, uint8_t sg, uint4 wu, uint8_t su,
                                                    const uint32_t* x, int pitch,
                                                    GateSum& gate_acc, GateSum& up_acc) {
#if __CUDA_ARCH__ >= 1200
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int j = 0; j < 4; ++j) {
        const uint32_t word_g = j == 0 ? wg.x : j == 1 ? wg.y : j == 2 ? wg.z : wg.w;
        const uint32_t word_u = j == 0 ? wu.x : j == 1 ? wu.y : j == 2 ? wu.z : wu.w;
        const uint4 act = reinterpret_cast<const uint4*>(x)[j * (pitch / 16)];
        float sub_g = 0.f, sub_u = 0.f;
#if __CUDA_ARCH__ < 1200 || (!defined(__CUDA_ARCH_SPECIFIC__) && !defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
        const uint32_t hg0 = fp4_half_bytes(word_g), hg1 = fp4_half_bytes(word_g >> 16);
        const uint32_t hu0 = fp4_half_bytes(word_u), hu1 = fp4_half_bytes(word_u >> 16);
#endif
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t a = b == 0 ? act.x : b == 1 ? act.y : b == 2 ? act.z : act.w;
            const float a0 = __uint_as_float(a << 16);
            const float a1 = __uint_as_float(a & 0xffff0000u);
#if __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
            const float2 wtg = decode(uint8_t(word_g >> (8 * b)));
            const float2 wtu = decode(uint8_t(word_u >> (8 * b)));
#else
            const float2 wtg = sliced_pair(b < 2 ? hg0 : hg1, b % 2);
            const float2 wtu = sliced_pair(b < 2 ? hu0 : hu1, b % 2);
#endif
            sub_g = fmaf(a0, wtg.x, sub_g);
            sub_g = fmaf(a1, wtg.y, sub_g);
            sub_u = fmaf(a0, wtu.x, sub_u);
            sub_u = fmaf(a1, wtu.y, sub_u);
        }
        gate_acc.add(apply_scale(sub_g, sg));
        up_acc.add(apply_scale(sub_u, su));
    }
}

// Transpose vectors so adjacent lanes read adjacent uint4s while projecting.
// A BF16-pair-aligned subview can start between two vector boundaries.
template <int M, bool Gate>
__device__ __forceinline__ void stage_rows(const __nv_bfloat16* x, const int32_t* order,
                                           int k, int topk, int first, int count, uint32_t* tile) {
    const int per_row = 4 * count;
    const bool aligned16 = ((uintptr_t(x) & 15) == 0) && ((k & 7) == 0);
    if constexpr (!Gate && M > 1) {
        // Flatten across all M rows so all 256 threads stay active for small count (e.g. count=36 -> 144 uint4/row).
        int rows[M];
#pragma unroll
        for (int m = 0; m < M; ++m) rows[m] = order[m];
        const int total = M * per_row;
        for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const int m = idx / per_row;
            const int i = idx - m * per_row;
            const int row = rows[m];
            const auto* src = reinterpret_cast<const uint32_t*>(x + row * k + first * 32);
            uint4 v = aligned16
                ? __ldg(reinterpret_cast<const uint4*>(src) + i)
                : make_uint4(src[4*i], src[4*i+1], src[4*i+2], src[4*i+3]);
            reinterpret_cast<uint4*>(tile)[m * per_row + (i & 3) * count + (i >> 2)] = v;
        }
    } else if constexpr (!Gate || M == 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int row = Gate ? div_topk(order[m], topk) : order[m];
            const auto* src = reinterpret_cast<const uint32_t*>(x + row * k + first * 32);
            auto* dst = reinterpret_cast<uint4*>(tile) + m * per_row;
            if (aligned16) {
                const auto* src4 = reinterpret_cast<const uint4*>(src);
                for (int i = threadIdx.x; i < per_row; i += blockDim.x)
                    dst[(i & 3) * count + (i >> 2)] = __ldg(src4 + i);
            } else {
                for (int i = threadIdx.x; i < per_row; i += blockDim.x)
                    dst[(i & 3) * count + (i >> 2)] = make_uint4(src[4*i], src[4*i+1], src[4*i+2], src[4*i+3]);
            }
        }
    } else {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int row = div_topk(order[m], topk);
            const auto* src = reinterpret_cast<const uint32_t*>(x + row * k + first * 32);
            auto* dst = reinterpret_cast<uint4*>(tile) + m * per_row;
            for (int i = threadIdx.x; i < per_row; i += blockDim.x) {
                uint4 v = reinterpret_cast<uintptr_t>(src) % alignof(uint4) == 0
                    ? reinterpret_cast<const uint4*>(src)[i]
                    : make_uint4(src[4*i], src[4*i+1], src[4*i+2], src[4*i+3]);
                dst[(i & 3) * count + (i >> 2)] = v;
            }
        }
    }
    __syncthreads();
}

// W2 has 36 quantization groups. Each warp handles four consecutive
// channels. Overlap the 4-group tail compute with channel 0 weight prefetch,
// and pipeline weight/scale loads across channels q=0..3 using __ldcs.
template <int M>
__device__ __forceinline__ void down36(const uint4* weights, const uint8_t* scales, const int* order, int expert,
                                       float* out, int n, const uint32_t* tile) {
    constexpr int groups = 36;
    const int lane = threadIdx.x % 32;
    const int first = blockIdx.x * 32 + (threadIdx.x / 32) * 4;
    const size_t expert_base = size_t(expert) * n;

    uint4 tail_w = {};
    uint8_t tail_s = 0;
    const int o_tail = first + lane / 4;
    const bool has_tail = (lane < 16 && o_tail < n);
    if (has_tail) {
        const int g = 32 + (lane & 3);
        const size_t i = (expert_base + o_tail) * groups + g;
        tail_w = __ldcs(weights + i);
        tail_s = __ldcs(scales + i);
    }

    uint4 cur_w = {};
    uint8_t cur_s = 0;
    if (first < n) {
        const size_t i0 = (expert_base + first) * groups + lane;
        cur_w = __ldcs(weights + i0);
        cur_s = __ldcs(scales + i0);
    }

    float tail[M]{};
    if (has_tail) {
        const int g = 32 + (lane & 3);
        tile_dot<M, false, TileInput::shared>(tail_w, tail_s, tile + 4 * g, groups * 16, tail);
    }

#pragma unroll 1
    for (int q = 0; q < 4 && first + q < n; ++q) {
        uint4 nxt_w = {};
        uint8_t nxt_s = 0;
        if (q + 1 < 4 && first + q + 1 < n) {
            const size_t inxt = (expert_base + first + q + 1) * groups + lane;
            nxt_w = __ldcs(weights + inxt);
            nxt_s = __ldcs(scales + inxt);
        }
        float accum[M]{};
        tile_dot<M, false, TileInput::shared>(cur_w, cur_s, tile + 4 * lane, groups * 16, accum);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float extra = __shfl_sync(0xffffffff, tail[m], 4 * q + (lane & 3));
            if (lane < 4)
                accum[m] += extra;
            float value = sum_warp(accum[m]);
            if (lane == 0)
                out[order[m] * n + first + q] = value;
        }
        cur_w = nxt_w;
        cur_s = nxt_s;
    }
}
template <bool Gate, int M>
__device__ void grouped(const __nv_bfloat16 *x, const uint8_t *codes, const uint8_t *scales,
                        const int32_t *order, int expert, void *out, int k, int n, int topk, uint32_t *tile) {
    const int groups = k / 32;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint4* weights = reinterpret_cast<const uint4*>(codes);
    if constexpr (Gate) {
        // Two adjacent warps compute gate and up for the same output. Both
        // 256- and 512-thread launches cover the same 32 output channels.
        int outputs = blockDim.x / 64;
        auto* gates = reinterpret_cast<float*>(tile);
        for (int wave = 0; wave < 32; wave += outputs) {
            int o = blockIdx.x * 32 + wave + warp / 2;
            size_t base = (size_t(expert) * n + o) * (2 * groups) + 8 * (warp % 2);
            GateSum accum[M] = {};
            for (int first = 0; first < groups; first += gate_stripe_groups) {
                int count = min(gate_stripe_groups, groups - first);
                stage_rows<M, true>(x, order, k, topk, first, count, tile);
                if (o < n) {
                    for (int g = lane; g < count; g += 32) {
                        int kg = first + g;
                        size_t i = base + (kg / 8) * 16 + kg % 8;
                        tile_dot<M, false, TileInput::shared>(__ldcs(weights + i), __ldcs(scales + i),
                                                 tile + 4 * g, count * 16, accum);
                    }
                }
                __syncthreads();
            }
            // The final stripe is consumed. Reuse its storage for the gate
            // values and let the paired up warps write the BF16 activation.
            float projected[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                projected[m] = accum[m].reduce();
                if (lane == 0 && warp % 2 == 0) gates[m * outputs + warp / 2] = projected[m];
            }
            __syncthreads();
            if (lane == 0 && warp % 2 && o < n) {
#pragma unroll
                for (int m = 0; m < M; ++m)
                    static_cast<__nv_bfloat16*>(out)[order[m] * n + o] =
                        gate_activation(gates[m * outputs + warp / 2], projected[m]);
            }
            __syncthreads();
        }
    } else {
        stage_rows<M, false>(x, order, k, topk, 0, groups, tile);
        if (groups == 36) {
            down36<M>(weights,scales,order,expert,static_cast<float*>(out),n,tile);
            return;
        }
#pragma unroll 1
        for (int wave = 0; wave < 32; wave += 8) {
            int o = blockIdx.x * 32 + wave + warp;
            if (o >= n) continue;
            size_t base = (size_t(expert) * n + o) * groups;
            float accum[M] = {};
            for (int g = lane; g < groups; g += 32) {
                size_t i = base + g;
                tile_dot<M, false, TileInput::shared>(__ldg(weights + i), __ldg(scales + i),
                                         tile + 4 * g, groups * 16, accum);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float u = sum_warp(accum[m]);
                if (lane == 0) static_cast<float*>(out)[order[m] * n + o] = u;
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
// The prepare kernel transposed each input row once. Paired warps read
// gate and up for the same channel with 1-step K weight/scale prefetch and
// double-buffered exchange storage to halve CTA barriers across tiles.
template <int M>
__device__ __forceinline__ void cached_gate(const uint32_t* x, const uint8_t* codes, const uint8_t* scales,
                                            const int32_t* order, int expert, __nv_bfloat16* out, int k, int n,
                                            int topk, float (*exchange)[4]) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int channels = blockDim.x / 64;
    const int o = blockIdx.x * channels + warp / 2;
    const int groups = k / 32;
    const int pitch = groups * 16;
    int offsets[M];
#pragma unroll
    for (int m = 0; m < M; ++m)
        offsets[m] = div_topk(order[m], topk) * pitch;
    GateSum sum[M]{};
    const size_t base = (size_t(expert) * n + o) * groups * 2 + 8 * (warp & 1);
    const uint4* weights = reinterpret_cast<const uint4*>(codes);
    if (o < n && lane < groups) {
        int g = lane;
        size_t i = base + (g / 8) * 16 + (g & 7);
        uint4 cur_w = __ldcs(weights + i);
        uint8_t cur_s = __ldcs(scales + i);
        for (; g < groups; ) {
            const int next_g = g + 32;
            uint4 nxt_w = {};
            uint8_t nxt_s = 0;
            if (next_g < groups) {
                const size_t next_i = base + (next_g / 8) * 16 + (next_g & 7);
                nxt_w = __ldcs(weights + next_i);
                nxt_s = __ldcs(scales + next_i);
            }
            tile_dot<M, false, TileInput::cached>(cur_w, cur_s, x + 4 * g, pitch, sum, nullptr, offsets);
            g = next_g;
            cur_w = nxt_w;
            cur_s = nxt_s;
        }
    }
    float projected[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        projected[m] = sum[m].reduce();
        if ((warp & 1) == 0 && lane == 0)
            exchange[m][warp / 2] = projected[m];
    }
    __syncthreads();
    if ((warp & 1) && lane == 0 && o < n) {
#pragma unroll
        for (int m = 0; m < M; ++m)
            out[order[m] * n + o] = gate_activation(exchange[m][warp / 2], projected[m]);
    }
}
} // namespace mxfp4

extern "C" __global__ void __launch_bounds__(256, mxfp4::cached_gate_min_blocks)
    tf_mxfp4_moe_cached_gate_up_kernel(const uint32_t* x, const uint8_t* codes, const uint8_t* scales,
                                       const int32_t* work, __nv_bfloat16* act, int d, int inter, int topk, int pairs) {
    __shared__ float exchange[2][mxfp4::tile_rows][4];
    int buf = 0;
    for (int t = blockIdx.y; t < pairs; t += int(gridDim.y)) {
        int descriptor = work[t];
        if (!descriptor)
            break;
        int len = (descriptor >> 8) & 7, expert = descriptor & 127;
        const int* order = work + pairs + (descriptor >> 11);
        if (len == 1)
            mxfp4::cached_gate<1>(x, codes, scales, order, expert, act, d, inter, topk, exchange[buf]);
        else if (len == 2)
            mxfp4::cached_gate<2>(x, codes, scales, order, expert, act, d, inter, topk, exchange[buf]);
        else if (len == 3)
            mxfp4::cached_gate<3>(x, codes, scales, order, expert, act, d, inter, topk, exchange[buf]);
        else
            mxfp4::cached_gate<4>(x, codes, scales, order, expert, act, d, inter, topk, exchange[buf]);
        buf ^= 1;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_mxfp4_moe_gate_up_kernel(const __nv_bfloat16* x, const uint8_t* codes, const uint8_t* scales,
                                const int32_t* pick, __nv_bfloat16* act, int32_t d, int32_t inter, int32_t topk,
                                int32_t route_stride) {
    extern __shared__ uint4 staged_vectors[];
    auto* tile = reinterpret_cast<uint32_t*>(staged_vectors);
    const int pair = blockIdx.y;
    const int row = mxfp4::div_topk(pair, topk);
    const int o = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int groups = d / 32;
    mxfp4::stage_rows<1, true>(x, &pair, d, topk, 0, groups, tile);
    if (o >= inter)
        return;
    const int expert = pick[row * route_stride + (pair - row * topk)];
    const size_t base = (size_t(expert) * inter + o) * (2 * groups);
    mxfp4::GateSum gate_sum{}, up_sum{};
    const uint4* weights = reinterpret_cast<const uint4*>(codes);
    if (lane < groups) {
        int g = lane;
        size_t i = base + (g / 8) * 16 + (g & 7);
        uint4 cur_wg = __ldg(weights + i);
        uint8_t cur_sg = __ldg(scales + i);
        uint4 cur_wu = __ldg(weights + i + 8);
        uint8_t cur_su = __ldg(scales + i + 8);
        for (; g < groups; ) {
            const int next_g = g + 32;
            uint4 nxt_wg = {}, nxt_wu = {};
            uint8_t nxt_sg = 0, nxt_su = 0;
            if (next_g < groups) {
                const size_t next_i = base + (next_g / 8) * 16 + (next_g & 7);
                nxt_wg = __ldg(weights + next_i);
                nxt_sg = __ldg(scales + next_i);
                nxt_wu = __ldg(weights + next_i + 8);
                nxt_su = __ldg(scales + next_i + 8);
            }
            mxfp4::tile_dot_gate_up_m1(cur_wg, cur_sg, cur_wu, cur_su, tile + 4 * g, groups * 16, gate_sum, up_sum);
            g = next_g;
            cur_wg = nxt_wg; cur_sg = nxt_sg;
            cur_wu = nxt_wu; cur_su = nxt_su;
        }
    }
    const float gate = gate_sum.reduce();
    const float up = up_sum.reduce();
    if (lane == 0)
        act[pair * inter + o] = mxfp4::gate_activation(gate, up);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_mxfp4_moe_down_kernel(const __nv_bfloat16* act, const uint8_t* codes, const uint8_t* scales, const int32_t* pick,
                             const float* route, const void* shared, float* out, int32_t d, int32_t inter, int32_t topk,
                             int32_t route_stride, int32_t shared_f32) {
    extern __shared__ uint4 staged_vectors[];
    auto* tile = reinterpret_cast<uint32_t*>(staged_vectors);
    const int row = blockIdx.y, o = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int groups = inter / 32;
    float sum = 0.f;
    for (int k = 0; k < topk; ++k) {
        const int pair = row * topk + k;
        mxfp4::stage_rows<1, false>(act, &pair, inter, 1, 0, groups, tile);
        if (groups == 36) {
            const int warp = threadIdx.x / 32;
            const uint4* weights = reinterpret_cast<const uint4*>(codes);
            const int r = row * route_stride + k;
            const size_t expert_base = size_t(pick[r]) * d;
            // The ABI reserves 17 words per group and staging uses 16. Warp 0
            // covers the 4-group tails of all 8 channels with full 32-lane
            // utilization while prefetching its own main channel weights in parallel.
            float* tail = reinterpret_cast<float*>(tile + 16 * 36);
            const int channel = blockIdx.x * 8 + lane / 4;
            uint4 w_main = {};
            uint8_t s_main = 0;
            if (o < d) {
                const size_t i = (expert_base + o) * 36 + lane;
                w_main = __ldg(weights + i);
                s_main = __ldg(scales + i);
            }
            if (warp == 0 && channel < d) {
                const int g = 32 + (lane & 3);
                const size_t i = (expert_base + channel) * 36 + g;
                float part[1]{};
                mxfp4::tile_dot<1, false, mxfp4::TileInput::shared>(__ldg(weights + i), __ldg(scales + i), tile + 4 * g,
                                                                    36 * 16, part);
                tail[lane] = part[0];
            }
            float acc[1]{};
            if (o < d) {
                mxfp4::tile_dot<1, false, mxfp4::TileInput::shared>(w_main, s_main, tile + 4 * lane, 36 * 16, acc);
            }
            __syncthreads();
            if (o < d) {
                if (lane < 4)
                    acc[0] += tail[4 * warp + lane];
                sum = fmaf(mxfp4::sum_warp(acc[0]), route[r], sum);
            }
            continue;
        }
        if (o < d) {
            int i = row * route_stride + k;
            size_t base = (size_t(pick[i]) * d + o) * groups;
            float accum[1] = {};
            for (int g = lane; g < groups; g += 32) {
                size_t j = base + g;
                mxfp4::tile_dot<1, false, mxfp4::TileInput::shared>(__ldg(reinterpret_cast<const uint4*>(codes) + j),
                                                                    __ldg(scales + j), tile + 4 * g, groups * 16,
                                                                    accum);
            }
            float value = mxfp4::sum_warp(accum[0]);
            sum = fmaf(value, route[i], sum);
        }
        if (k + 1 < topk) __syncthreads();
    }
    if (lane == 0 && o < d) {
        int i = row * d + o;
        if (shared)
            sum += shared_f32 ? static_cast<const float*>(shared)[i]
                              : __bfloat162float(static_cast<const __nv_bfloat16*>(shared)[i]);
        out[i] = sum;
    }
}

namespace mxfp4 {
__device__ __forceinline__ void group_pairs(const int* pick, int* work, int rows, int topk, int route_stride) {
    __shared__ int count[expert_count], starts[expert_count], warps[4], tile_warps[4];
    __shared__ int rank_expert[max_pairs];
    int tid = threadIdx.x, pairs = rows * topk;
    if (pairs <= 32) {
        if (tid >= 32) return;
        unsigned valid = __ballot_sync(0xffffffff, tid < pairs);
        int e = tid < pairs ? pick[(tid / topk) * route_stride + tid % topk] : expert_count;
        unsigned same = __match_any_sync(0xffffffff, e) & valid;
        int rank = __popc(same & ((1u << tid) - 1));
        // Count lanes belonging to lower-numbered experts, most significant
        // differing bit wins. Leaders also give the compact descriptor index.
        unsigned less = 0;
#pragma unroll
        for (int bit = 1; bit < expert_count; bit <<= 1) {
            unsigned zeros = __ballot_sync(0xffffffff, !(e & bit));
            less = e & bit ? less | zeros : less & zeros;
        }
        unsigned leaders = __ballot_sync(0xffffffff, tid < pairs && rank % tile_rows == 0);
        if (tid < pairs) {
            int pos = __popc(less & valid) + rank;
            work[pairs + pos] = tid;
            if (tid >= __popc(leaders))
                work[tid] = 0;
            if (rank % tile_rows == 0)
                work[__popc(less & leaders) + rank / tile_rows] =
                    (pos << 11) | (min(tile_rows, __popc(same) - rank) << 8) | e;
        }
        return;
    }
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

} // namespace mxfp4

extern "C" __global__ void __launch_bounds__(256)
    tf_mxfp4_group_pairs_kernel(const int* pick, int* work, int rows, int topk, int route_stride) {
    mxfp4::group_pairs(pick, work, rows, topk, route_stride);
}

// Block zero builds the descriptors. The remaining CTAs transpose the BF16
// rows into the unused partial-output buffer before the cached gate projection.
extern "C" __global__ void __launch_bounds__(256)
    tf_mxfp4_moe_prepare_kernel(const int* pick, int* work, int rows, int topk, int route_stride,
                                const __nv_bfloat16* x, uint4* transposed, int k) {
    if (blockIdx.x == 0) {
        mxfp4::group_pairs(pick, work, rows, topk, route_stride);
        return;
    }
    int first = (int(blockIdx.x) - 1) * blockDim.x + threadIdx.x;
    int groups = k / 32, width = groups * 4;
    if (first >= rows * width)
        return;
    int row = first / width, i = first % width;
    auto* src = reinterpret_cast<const uint32_t*>(x) + 4 * first;
    uint4 v = reinterpret_cast<uintptr_t>(src) % alignof(uint4) == 0 ? *reinterpret_cast<const uint4*>(src)
                                                                     : make_uint4(src[0], src[1], src[2], src[3]);
    transposed[row * width + (i % 4) * groups + i / 4] = v;
}

extern "C" __global__ void __launch_bounds__(512, mxfp4::gate_min_blocks)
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
    if (topk == 3) {
        const float* values = partial + row * 3 * d + o;
        const float* weights = route + row * route_stride;
#pragma unroll
        for (int k = 0; k < 3; ++k)
            sum = fmaf(values[k * d], weights[k], sum);
    } else {
        for (int k = 0; k < topk; ++k)
            sum = fmaf(partial[(row * topk + k) * d + o], route[row * route_stride + k], sum);
    }
    int i = row * d + o;
    if (shared)
        sum += shared_f32 ? static_cast<const float*>(shared)[i]
                          : __bfloat162float(static_cast<const __nv_bfloat16*>(shared)[i]);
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
