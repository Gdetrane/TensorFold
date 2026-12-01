// DFly2 TP2 driver ABI. Launch on an ordered CUDA stream (ordinary dependencies).
// No dynamic shared memory. Contiguous device tensors; N streams, R=N*6.
// reduce: grid=(R,32), block=128. The NON-FINAL _sparse_attn_part (HB=16)
// and _sparse_attn_merge share this FP32 offset: ((r*2 + h/16)*splits + sp)*16 + h%16.
// pm,pl are [R,2,8,16], po is [R,2,8,16,512] at the checkpoint's splits=8.
// pm=natural-log max, pl=sum(exp(logit-pm)), po=unnormalized weighted values.
// 1<=splits<=32 (r23b uses 8). q,out BF16[R,32,512], kv_blk BF16[N,6,512],
// sink float[32]. Always produce split partials, including at R>16.
// gated: grid=(N,32), block=128. q,ctx_read,out BF16[N,32,512], cache
// BF16[N,6,512] (pass max_slots=6), alive u8[N], rel_bias,gate_bias float[32,16],
// sink float[32], gate_logits[N,32] (gate_f32=0 BF16, 1 FP32).
// Caller seeds cache[:,0] with the key derived from H[:,0] and E(anchor).
// Proposal step k=0..4 passes physical slot_s=k+1 (1..5), max_slots>slot_s.
// Attend to j=0..slot_s with rel_bias[h,slot_s-j] and gate_bias[h,slot_s]. Out may alias ctx_read.
// mtp: grid=(ceil(d/256),N), block=256. e BF16[N,6,d] in-place, f BF16[N,d],
// gate BF16[d]; d=5120. Round product before add as in MTPFusion.forward.
// argmax: grid=(N), block=256. logits float[N,local_vocab], local_vocab=64640.
// out[N], aligned to 16 B: float maximum @0, int32 global_id @4, float lse @8,
// uint32 reserved=0 @12. TP ties select lowest global ID. Combine shard LSEs by logaddexp.
// route: grid=(R), block=128. logits FP32[R,128], bias FP32[128] (text or VL).
// Pass topk=3. pick I32[R,topk+1], weights FP32[R,topk+1] feed MoE with route_stride=topk+1.
// Normalize unbiased scores in FP32, then apply the checkpoint BF16 boundary in the FP32 buffer.
// Rank by score+bias descending, lowest expert ID first on ties. Shared column = (128,1).
// silu_mul_add: grid=(ceil(width/256),rows), block=256. W_e halves are contiguous,
// we_f32 selects FP32 or BF16. Each optional W_h is FP32[rows,width]. bounded=1
// clamps gate above 10 and up to [-10,10]. out_f32=0 preserves the BF16 projection,
// SiLU and product rounding in the engine. out_f32=1 keeps the entire epilogue FP32.
// dflash_rmsnorm: grid=(rows), block=Exact.rmsLanes(width,rows) (32..512, power of two).
// x,out,gain are BF16. width is a multiple of four >=128; ldx,ldo are element strides.
// unit_offset=0 uses the checkpoint gain directly. 1 uses BF16(1+gain). Zero dynamic smem.
#include <cuda_bf16.h>
#include <stdint.h>
#include <math_constants.h>

struct alignas(16) DFlyTop1 {
    float maximum;
    int32_t global_id;
    float lse;
    uint32_t reserved;
};
static_assert(sizeof(DFlyTop1) == 16, "DFlyTop1 wire ABI");
extern "C" {
__global__ void tf_dfly_reduce_with_block_kernel(const float* pm, const float* pl, const float* po,
                                                 const __nv_bfloat16* q, const __nv_bfloat16* kv_blk,
                                                 const float* sink, __nv_bfloat16* out, int32_t splits);
__global__ void tf_dfly_gated_block_attn_kernel(const __nv_bfloat16* q, const __nv_bfloat16* cache,
                                                const __nv_bfloat16* ctx_read, const uint8_t* alive,
                                                const float* rel_bias, const float* sink,
                                                const void* gate_logits, const float* gate_bias,
                                                __nv_bfloat16* out, int32_t max_slots, int32_t slot_s,
                                                int32_t gate_f32);
__global__ void tf_dfly_mtp_slot0_kernel(__nv_bfloat16* e, const __nv_bfloat16* f, const __nv_bfloat16* gate,
                                         int32_t d);
__global__ void tf_dfly_argmax_lse_kernel(const float* logits, DFlyTop1* out, int32_t local_vocab,
                                          int32_t rank);
__global__ void tf_dfly_route_kernel(const float* logits, const float* bias, int32_t* pick, float* weights,
                                     uint32_t topk);
__global__ void tf_dfly_silu_mul_add_kernel(const void* gate_we,const void* up_we,const float* gate_wh,
    const float* up_wh,void* out,int32_t width,int32_t we_f32,int32_t bounded,int32_t out_f32);
__global__ void tf_dfly_dflash_rmsnorm_kernel(const __nv_bfloat16* x,const __nv_bfloat16* gain,
    __nv_bfloat16* out,int32_t width,int32_t ldx,int32_t ldo,float eps,int32_t unit_offset);
__global__ void tf_dfly_dflash_slot_norm_kernel(const __nv_bfloat16* x, const __nv_bfloat16* gain,
    __nv_bfloat16* out, int width, int ldx, float eps);
__global__ void tf_dfly_step_input_kernel(const __nv_bfloat16* table, int vocab, const int64_t* prev,
    const int64_t* rope, int64_t* pos, const __nv_bfloat16* pred,
    const __nv_bfloat16* normalized_h, const __nv_bfloat16* wn, const __nv_bfloat16* we,
    __nv_bfloat16* embedding, __nv_bfloat16* joined, uint32_t* invalid,
    int width, int slot, int jacobi, float eps);
__global__ void tf_dfly_jacobi_gated_kernel(const __nv_bfloat16* q, const __nv_bfloat16* cache,
    const __nv_bfloat16* ctx_read, const uint8_t* alive, const float* rel_bias,
    const float* sink, const void* gate_logits, const float* gate_bias,
    __nv_bfloat16* out, int32_t max_slots, int32_t slot_s, int32_t gate_f32, const __nv_bfloat16* keys);
__global__ void tf_dfly_jacobi_topk_kernel(const float* logits, DFlyTop1* out, int vocab, int base, int k);
__global__ void tf_dfly_jacobi_prebatch_kernel(const float* gate_h, const float* up_h, const float* bg_h,
    float* gate_out, float* up_out, float* bg_out, int32_t mlp_width, int32_t bg_width);
__global__ void tf_dfly_correction_w8_half_kernel(const __nv_bfloat16* x, const int8_t* w,
    const float* scales, float* lanes, __nv_bfloat16* out, int rows, int width, int group_size);
__global__ void tf_dfly_jacobi_w8_half_kernel(const __nv_bfloat16* x, const int8_t* w,
    const float* scales, float* lanes, __nv_bfloat16* out, int rows, int width, int group_size);
__global__ void tf_dfly_correction_epilogue_kernel(const float* g0, const float* g1,
    const __nv_bfloat16* predicted, __nv_bfloat16* out, int width, int pred_stride);
__global__ void tf_dfly_parallel_input_kernel(const __nv_bfloat16* table, int vocab,
    const int64_t* anchors, int anchor_stride, const __nv_bfloat16* pred,
    const __nv_bfloat16* wn, const __nv_bfloat16* we, __nv_bfloat16* normalized_h,
    __nv_bfloat16* embedding, __nv_bfloat16* joined, uint32_t* invalid,
    int width, int steps, float eps);
__global__ void tf_dfly_parallel_epilogue_kernel(const float* g0, const float* g1,
    const __nv_bfloat16* pred, __nv_bfloat16* out, int width, int steps);
}

namespace dfly {
constexpr int hd = 512;
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, i));
    return x;
}

// A lane owns four adjacent output dimensions. The dot-product lane tree
// above the value reduction is independent of this output layout.
struct alignas(8) BFloat4 { __nv_bfloat16 v[4]; };

template <class T, class Element>
__device__ __forceinline__ T load_four(const Element* src) {
    if (reinterpret_cast<uintptr_t>(src) % alignof(T) == 0)
        return *reinterpret_cast<const T*>(src);
    return {src[0], src[1], src[2], src[3]};
}
__device__ __forceinline__ void store_four(__nv_bfloat16* dst, BFloat4 values) {
    if (reinterpret_cast<uintptr_t>(dst) % alignof(BFloat4) == 0)
        *reinterpret_cast<BFloat4*>(dst) = values;
    else
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = values.v[i];
}

// One warp per key, 16 coalesced reads per lane. q is already RoPE-transformed.
template<class Key>
__device__ __forceinline__ void block_logits(const __nv_bfloat16* q, Key key, int last_slot,
                                             float* logits, const float* rel_bias) {
    int lane = threadIdx.x % 32, j = threadIdx.x / 32;
    auto store = [&](int slot, float dot) {
        float total = warp_sum(dot);
        if (lane == 0) {
            constexpr float scale = 0x1.6a09e6p-5f;
            logits[slot] = rel_bias ? fmaf(total, scale, rel_bias[last_slot - slot]) : total * scale;
        }
    };
    if (j + 4 <= last_slot) {
        float lo = 0.f, hi = 0.f;
#pragma unroll
        for (int d = lane; d < hd; d += 32) {
            float v = __bfloat162float(q[d]);
            lo = fmaf(v, __bfloat162float(key(j)[d]), lo);
            hi = fmaf(v, __bfloat162float(key(j + 4)[d]), hi);
        }
        store(j, lo);
        store(j + 4, hi);
    } else if (j <= last_slot) {
        float dot = 0.f;
#pragma unroll
        for (int d = lane; d < hd; d += 32)
            dot = fmaf(__bfloat162float(q[d]), __bfloat162float(key(j)[d]), dot);
        store(j, dot);
    }
    __syncthreads();
}
} // namespace dfly

extern "C" __global__ void __launch_bounds__(128)
    tf_dfly_route_kernel(const float* logits, const float* bias, int32_t* pick, float* weights, uint32_t topk) {
    __shared__ float raw[128], ranked[128];
    unsigned lane = threadIdx.x;
    float x = logits[blockIdx.x * 128 + lane];
    raw[lane] = sqrtf(x > 20.f ? x : log1pf(expf(x)));
    float value = raw[lane] + bias[lane];
    ranked[lane] = isnan(value) ? CUDART_INF_F : value;
    __syncthreads();
    if (lane >= 32) return;

    unsigned dest = blockIdx.x * (topk + 1) + lane;
    float ranks[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) ranks[j] = ranked[32 * j + lane];
    float total = 0.f, selected = 0.f;
    for (unsigned k = 0; k < topk; ++k) {
        float best = dfly::warp_max(fmaxf(fmaxf(ranks[0], ranks[1]), fmaxf(ranks[2], ranks[3])));
        unsigned id = 128;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            unsigned hits = __ballot_sync(0xffffffff, ranks[j] == best);
            if (hits) {
                id = 32 * j + __ffs(hits) - 1;
                break;
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            if (lane + 32 * j == id) ranks[j] = CUDART_NAN_F;
        float score = raw[id];
        total += score;
        if (lane == k) {
            pick[dest] = id;
            selected = score;
        }
    }
    if (lane < topk)
        weights[dest] = __bfloat162float(__float2bfloat16_rn((selected / (total + 1e-20f)) * 1.5f));
    if (lane == topk) {
        pick[dest] = 128;
        weights[dest] = 1.f;
    }
}

extern "C" __global__ void __maxnreg__(40)
    tf_dfly_reduce_with_block_kernel(const float* pm, const float* pl, const float* po, const __nv_bfloat16* q,
                                     const __nv_bfloat16* kv_blk, const float* sink, __nv_bfloat16* out,
                                     int32_t splits) {
    // Adjacent CTAs traverse the 16 contiguous heads of each split.
    int task = blockIdx.y * gridDim.x + blockIdx.x;
    int row = task / 32, head = task % 32, lane = threadIdx.x;
    int qbase = (row * 32 + head) * 512;
    int base = ((row * 2 + head / 16) * splits) * 16 + head % 16;
    const __nv_bfloat16* keys = kv_blk + (row / 6) * 6 * 512;
    __shared__ float block[6], part[32], inv;
    __shared__ int all_eight_present;
    dfly::block_logits(q + qbase, [&](int j) { return keys + j * 512; }, 5, block, nullptr);
    if (lane < 32) {
        float mass = lane < splits ? pl[base + lane * 16] : 0.f;
        float m = mass > 0.f ? pm[base + lane * 16] : -CUDART_INF_F;
        float b = lane < 6 ? block[lane] : -CUDART_INF_F;
        float peak = dfly::warp_max(fmaxf(fmaxf(m, b), sink[head]));
        float a = expf(m - peak), w = expf(b - peak);
        float total = dfly::warp_sum(fmaf(a, mass, w));
        if (lane < splits)
            part[lane] = a;
        if (lane < 6)
            block[lane] = w;
        unsigned present = __ballot_sync(0xffffffff, a != 0.f);
        if (lane == 0) {
            all_eight_present = splits == 8 && (present & 0xffu) == 0xffu;
            inv = 1.f / (total + expf(sink[head] - peak));
        }
    }
    __syncthreads();
    const int d = 4 * lane;
    float sum[4] = {};
    const float* values = po + base * 512 + d;
    auto add = [&](float weight, float4 v) {
        sum[0] = fmaf(weight, v.x, sum[0]);
        sum[1] = fmaf(weight, v.y, sum[1]);
        sum[2] = fmaf(weight, v.z, sum[2]);
        sum[3] = fmaf(weight, v.w, sum[3]);
    };
    if (all_eight_present && reinterpret_cast<uintptr_t>(values) % alignof(float4) == 0) {
#pragma unroll 4
        for (int s = 0; s < 8; ++s)
            add(part[s], *reinterpret_cast<const float4*>(values + s * 16 * 512));
    } else {
        for (int s = 0; s < splits; ++s)
            if (part[s] != 0.f) add(part[s], dfly::load_four<float4>(values + s * 16 * 512));
    }
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        auto v = dfly::load_four<dfly::BFloat4>(keys + j * 512 + d);
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[i] = fmaf(block[j], __bfloat162float(v.v[i]), sum[i]);
    }
    dfly::BFloat4 result;
#pragma unroll
    for (int i = 0; i < 4; ++i) result.v[i] = __float2bfloat16_rn(sum[i] * inv);
    dfly::store_four(out + qbase + d, result);
}

static __device__ __forceinline__ void gated_block(const __nv_bfloat16* q, const __nv_bfloat16* cache,
                                    const __nv_bfloat16* ctx_read, const uint8_t* alive, const float* rel_bias,
                                    const float* sink, const void* gate_logits, const float* gate_bias,
                                    __nv_bfloat16* out, int32_t max_slots, int32_t slot_s, int32_t gate_f32, const __nv_bfloat16* branch_keys) {
    int row = blockIdx.x, head = blockIdx.y, h = row * 32 + head, lane = threadIdx.x;
    // keys[0] is the current exact key. Only the candidate's final key is private.
    const int cursor = slot_s;
    if (branch_keys && row) ++slot_s;
    auto key = [&](int j) {
        if (branch_keys && j >= cursor) return branch_keys + (j == cursor ? 0 : row) * 512;
        return cache + ((branch_keys ? 0 : row * max_slots) + j) * 512;
    };
    __shared__ float weights[6], gate;
    dfly::block_logits(q + h * 512, key, slot_s, weights, rel_bias + head * 16);
    if (lane < 32) {
        float b = lane <= slot_s ? weights[lane] : -CUDART_INF_F;
        float peak = dfly::warp_max(fmaxf(b, sink[head]));
        float w = expf(b - peak);
        float total = dfly::warp_sum(w) + expf(sink[head] - peak);
        if (lane <= slot_s)
            weights[lane] = w / total;
        if (lane == 0) {
            float g = gate_f32 ? static_cast<const float*>(gate_logits)[h]
                               : __bfloat162float(static_cast<const __nv_bfloat16*>(gate_logits)[h]);
            if (gate_f32 == 2) g = __bfloat162float(__float2bfloat16_rn(g));
            gate = tanhf(g + gate_bias[head * 16 + slot_s]);
        }
    }
    __syncthreads();
    const int d = 4 * lane;
    float raw[4] = {};
    for (int j = 0; j <= slot_s; ++j) {
        auto v = dfly::load_four<dfly::BFloat4>(key(j) + d);
#pragma unroll
        for (int i = 0; i < 4; ++i) raw[i] = fmaf(weights[j], __bfloat162float(v.v[i]), raw[i]);
    }
    dfly::BFloat4 ctx = {}, result;
    if (alive[branch_keys ? 0 : row]) ctx = dfly::load_four<dfly::BFloat4>(ctx_read + h * 512 + d);
#pragma unroll
    for (int i = 0; i < 4; ++i) result.v[i] = __float2bfloat16_rn(fmaf(raw[i], gate, __bfloat162float(ctx.v[i])));
    dfly::store_four(out + h * 512 + d, result);
}

extern "C" __global__ void __maxnreg__(40)
    tf_dfly_gated_block_attn_kernel(const __nv_bfloat16* q, const __nv_bfloat16* cache,
                                    const __nv_bfloat16* ctx_read, const uint8_t* alive, const float* rel_bias,
                                    const float* sink, const void* gate_logits, const float* gate_bias,
                                    __nv_bfloat16* out, int32_t max_slots, int32_t slot_s, int32_t gate_f32) {
    gated_block(q, cache, ctx_read, alive, rel_bias, sink, gate_logits, gate_bias, out, max_slots, slot_s, gate_f32, nullptr);
}

extern "C" __global__ void __maxnreg__(40)
    tf_dfly_jacobi_gated_kernel(const __nv_bfloat16* q, const __nv_bfloat16* cache,
                                    const __nv_bfloat16* ctx_read, const uint8_t* alive, const float* rel_bias,
                                    const float* sink, const void* gate_logits, const float* gate_bias,
                                    __nv_bfloat16* out, int32_t max_slots, int32_t slot_s, int32_t gate_f32, const __nv_bfloat16* keys) {
    gated_block(q, cache, ctx_read, alive, rel_bias, sink, gate_logits, gate_bias, out, max_slots, slot_s, gate_f32, keys);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_dfly_mtp_slot0_kernel(__nv_bfloat16* e, const __nv_bfloat16* f, const __nv_bfloat16* gate, int32_t d) {
    int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= d)
        return;
    auto product = __float2bfloat16_rn(__bfloat162float(gate[col]) * __bfloat162float(f[row * d + col]));
    int i = row * 6 * d + col;
    e[i] = __float2bfloat16_rn(__bfloat162float(e[i]) + __bfloat162float(product));
}

extern "C" __global__ void __launch_bounds__(256)
    tf_dfly_argmax_lse_kernel(const float* logits, DFlyTop1* out, int32_t local_vocab, int32_t rank) {
    int row = blockIdx.x, t = threadIdx.x, lane = t % 32, warp = t / 32;
    const float* x = logits + row * local_vocab;
    __shared__ float scratch[8], maximum;
    __shared__ int ids[8];
    float m = -CUDART_INF_F;
    int prefix = min(local_vocab, int((-reinterpret_cast<uintptr_t>(x) & 15) / sizeof(float)));
    if (t < prefix) m = fmaxf(m, x[t]);
    int vectors = (local_vocab - prefix) / 4;
    auto packed = reinterpret_cast<const float4*>(x + prefix);
    for (int i = t; i < vectors; i += 256) {
        float4 v = packed[i];
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    int tail = prefix + 4 * vectors + t;
    if (tail < local_vocab) m = fmaxf(m, x[tail]);
    m = dfly::warp_max(m);
    if (lane == 0)
        scratch[warp] = m;
    __syncthreads();
    if (warp == 0) {
        m = dfly::warp_max(lane < 8 ? scratch[lane] : -CUDART_INF_F);
        if (lane == 0)
            maximum = m;
    }
    __syncthreads();
    m = maximum;
    float sum = 0.f;
    int id = INT32_MAX;
    // Only infinite maxima require a special mass for equal infinities.
    // Preserve the scalar lane assignment and accumulation order of the wire LSE.
    if (isfinite(m)) {
        for (int i = t; i < local_vocab; i += 256) {
            float v = x[i];
            id = min(id, isnan(v) ? i - local_vocab : v == m ? i : INT32_MAX);
            // Keep expf's final rounded multiply out of the sum FMA.
            sum = __fadd_rn(sum, expf(v - m));
        }
    } else {
        for (int i = t; i < local_vocab; i += 256) {
            float v = x[i];
            id = min(id, isnan(v) ? i - local_vocab : v == m ? i : INT32_MAX);
            sum += v == m ? 1.f : 0.f;
        }
    }
    sum = dfly::warp_sum(sum);
    for (int i = 16; i; i /= 2)
        id = min(id, __shfl_down_sync(0xffffffff, id, i));
    if (lane == 0) {
        scratch[warp] = sum;
        ids[warp] = id;
    }
    __syncthreads();
    if (warp == 0) {
        sum = dfly::warp_sum(lane < 8 ? scratch[lane] : 0.f);
        id = lane < 8 ? ids[lane] : INT32_MAX;
        for (int i = 16; i; i /= 2)
            id = min(id, __shfl_down_sync(0xffffffff, id, i));
        if (lane == 0) {
            if (id < 0)
                out[row] = {CUDART_NAN_F, rank * local_vocab + (id + local_vocab), CUDART_NAN_F, 0};
            else
                out[row] = {m, rank * local_vocab + id, m + logf(sum), 0};
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_dfly_silu_mul_add_kernel(const void* gate_we,const void* up_we,const float* gate_wh,const float* up_wh,
                            void* out,int32_t width,int32_t we_f32,int32_t bounded,int32_t out_f32) {
    int c=blockIdx.x*256+threadIdx.x;
    if (c>=width) return;
    int i=blockIdx.y*width+c;
    float g=we_f32 ? static_cast<const float*>(gate_we)[i] : __bfloat162float(static_cast<const __nv_bfloat16*>(gate_we)[i]);
    float u=we_f32 ? static_cast<const float*>(up_we)[i] : __bfloat162float(static_cast<const __nv_bfloat16*>(up_we)[i]);
    if (gate_wh) g+=gate_wh[i];
    if (up_wh) u+=up_wh[i];
    if (!out_f32) {
        g=__bfloat162float(__float2bfloat16_rn(g));
        u=__bfloat162float(__float2bfloat16_rn(u));
    }
    if (bounded) {
        if (g>10.f) g=10.f;
        if (u>10.f) u=10.f;
        if (u< -10.f) u=-10.f;
    }
    float silu=g/(1.f+expf(-g));
    if (out_f32) static_cast<float*>(out)[i]=silu*u;
    else static_cast<__nv_bfloat16*>(out)[i]=__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(silu))*u);
}

static __device__ __forceinline__ void dflash_rmsnorm(const __nv_bfloat16* x,const __nv_bfloat16* gain,__nv_bfloat16* out,
                              int32_t width,float eps,int32_t unit_offset,int norm_rows,__nv_bfloat16* duplicate=nullptr) {
    int lane=threadIdx.x;
    const auto* row=x;
    __shared__ float fold[512];
    float sums[4]={};
    // Match tf_ds_rms_norm_kernel's vectorized PyTorch mean, including its
    // lane tree. A different association can move the unit across a BF16 tie.
    for (int j=4*lane; j<width; j+=4*blockDim.x) {
#pragma unroll
        for (int i=0; i<4; ++i) {
            float v=__bfloat162float(row[j+i]);
            sums[i]=__fadd_rn(sums[i],__fmul_rn(v,v));
        }
    }
    float sum=((sums[0]+sums[1])+sums[2])+sums[3];
    fold[lane]=sum;
    for (int delta=blockDim.x/2; delta>=32; delta/=2) {
        __syncthreads();
        if (lane<delta) { sum+=fold[lane+delta]; fold[lane]=sum; }
    }
    // Before the first warp reuses fold[0], all wide reductions have read it.
    if (lane<32) {
        for (int delta=16; delta; delta/=2) sum+=__shfl_down_sync(0xffffffff,sum,delta);
        if (lane==0) {
            float factor=float(norm_rows)/float(norm_rows*width);
            fold[0]=rsqrtf(__fadd_rn(__fmul_rn(sum,factor),eps));
        }
    }
    __syncthreads();
    float inv=fold[0];
    for (int c=lane; c<width; c+=blockDim.x) {
        float unit=__bfloat162float(__float2bfloat16_rn(__bfloat162float(row[c])*inv));
        float w=__bfloat162float(gain[c]);
        if (unit_offset) w=__bfloat162float(__float2bfloat16_rn(1.f+w));
        auto value=__float2bfloat16_rn(unit*w);
        out[c]=value;
        if (duplicate) duplicate[c]=value;
    }
}

extern "C" __global__ void __launch_bounds__(512)
tf_dfly_dflash_rmsnorm_kernel(const __nv_bfloat16* x,const __nv_bfloat16* gain,__nv_bfloat16* out,
                              int32_t width,int32_t ldx,int32_t ldo,float eps,int32_t unit_offset) {
    dflash_rmsnorm(x + size_t(blockIdx.x)*ldx, gain, out + size_t(blockIdx.x)*ldo, width, eps, unit_offset, gridDim.x);
}

// grid=(streams,requested slots). gridDim.x and the lane tree stay identical
// to the per-slot call. Read stream-major, write compact slot-major rows.
extern "C" __global__ void __launch_bounds__(512)
tf_dfly_dflash_slot_norm_kernel(const __nv_bfloat16* x, const __nv_bfloat16* gain,
        __nv_bfloat16* out, int width, int ldx, float eps) {
    dflash_rmsnorm(x + size_t(blockIdx.x)*ldx + size_t(blockIdx.y)*width, gain,
                  out + (size_t(blockIdx.y)*gridDim.x + blockIdx.x)*width, width, eps, 0, gridDim.x);
}

// One CTA per (row, input half). The branch batch uses the serial x1 norm tree.
extern "C" __global__ void __launch_bounds__(512)
tf_dfly_step_input_kernel(const __nv_bfloat16* table, int vocab, const int64_t* prev,
        const int64_t* rope, int64_t* pos, const __nv_bfloat16* pred,
        const __nv_bfloat16* normalized_h, const __nv_bfloat16* wn, const __nv_bfloat16* we,
        __nv_bfloat16* embedding, __nv_bfloat16* joined, uint32_t* invalid,
        int width, int slot, int jacobi, float eps) {
    const int row = blockIdx.x, stream = jacobi ? 0 : row;
    const int s = slot + (jacobi && row != 0), src = stream * 6 + s;
    const int norm_rows = jacobi ? 1 : gridDim.x;
    if (blockIdx.y == 0) {
        if (!threadIdx.x) pos[row] = rope[src];
        const int64_t token = prev[row];
        if (token < 0 || token >= vocab) {
            if (!threadIdx.x) atomicExch(invalid, 1u);
            return;
        }
        dflash_rmsnorm(table + token*width, we, embedding + row*width, width, eps, 0,
                       norm_rows, joined ? joined + (2*row+1)*width : nullptr);
    } else {
        auto* dst = joined + 2*row*width;
        if (normalized_h) {
            const auto* h = normalized_h + (s*norm_rows + stream)*width;
            if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(h)) & 15) == 0 && (width & 7) == 0) {
                auto* dst4 = reinterpret_cast<uint4*>(dst);
                const auto* src4 = reinterpret_cast<const uint4*>(h);
                const int vecs = width / 8;
                for (int i=threadIdx.x; i<vecs; i+=blockDim.x) dst4[i] = src4[i];
            } else {
                for (int i=threadIdx.x; i<width; i+=blockDim.x) dst[i] = h[i];
            }
        } else {
            dflash_rmsnorm(pred + src*width, wn, dst, width, eps, 0, norm_rows);
        }
    }
}

// Broadcast prebatched FP32 hidden partials for a Jacobi batch without mutating pre_h.
// Row 0 reads slot s (index 0); rows 1..m-1 read slot s+1 (index 1).
// grid=(ceil(mlp_width/256), m), block=256.
extern "C" __global__ void __launch_bounds__(256)
tf_dfly_jacobi_prebatch_kernel(const float* gate_h, const float* up_h, const float* bg_h,
                               float* gate_out, float* up_out, float* bg_out,
                               int32_t mlp_width, int32_t bg_width) {
    const int row = blockIdx.y;
    const int src_row = row == 0 ? 0 : 1;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col < mlp_width) {
        const int src = src_row * mlp_width + col;
        const int dst = row * mlp_width + col;
        gate_out[dst] = gate_h[src];
        up_out[dst] = up_h[src];
    }
    if (blockIdx.x == 0 && threadIdx.x < bg_width) {
        bg_out[row * bg_width + threadIdx.x] = bg_h[src_row * bg_width + threadIdx.x];
    }
}

// Single-pass deterministic top-k (1 <= k <= 4) over resident local logits.
// Descending by logit, ascending by global ID on ties; NaNs are ignored.
extern "C" __global__ void __launch_bounds__(256)
tf_dfly_jacobi_topk_kernel(const float* logits, DFlyTop1* out, int vocab, int base, int k) {
    if (k <= 0) return;
    if (k > 4) k = 4;
    float v0 = -CUDART_INF_F, v1 = -CUDART_INF_F, v2 = -CUDART_INF_F, v3 = -CUDART_INF_F;
    int i0 = INT32_MAX, i1 = INT32_MAX, i2 = INT32_MAX, i3 = INT32_MAX;
    auto better = [](float a, int ia, float b, int ib) {
        return a > b || (a == b && ia < ib);
    };
    auto insert = [&](float v, int idx) {
        if (isnan(v) || !better(v, idx, v3, i3)) return;
        if (better(v, idx, v0, i0)) {
            v3 = v2; i3 = i2;
            v2 = v1; i2 = i1;
            v1 = v0; i1 = i0;
            v0 = v;  i0 = idx;
        } else if (better(v, idx, v1, i1)) {
            v3 = v2; i3 = i2;
            v2 = v1; i2 = i1;
            v1 = v;  i1 = idx;
        } else if (better(v, idx, v2, i2)) {
            v3 = v2; i3 = i2;
            v2 = v;  i2 = idx;
        } else {
            v3 = v;  i3 = idx;
        }
    };
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    const int prefix = min(vocab, int((-reinterpret_cast<uintptr_t>(logits) & 15) / sizeof(float)));
    if (t < prefix) insert(logits[t], t);
    const int vectors = (vocab - prefix) / 4;
    const auto* packed = reinterpret_cast<const float4*>(logits + prefix);
    for (int i = t; i < vectors; i += 256) {
        const float4 v = packed[i];
        const int idx = prefix + 4 * i;
        insert(v.x, idx);
        insert(v.y, idx + 1);
        insert(v.z, idx + 2);
        insert(v.w, idx + 3);
    }
    const int tail = prefix + 4 * vectors + t;
    if (tail < vocab) insert(logits[tail], tail);

    __shared__ float maxima[8];
    __shared__ int ids[8], winner;
    for (int j = 0; j < k; ++j) {
        const float peak = dfly::warp_max(v0);
        int wid = (i0 != INT32_MAX && v0 == peak) ? i0 : INT32_MAX;
        for (int d = 16; d; d >>= 1) wid = min(wid, __shfl_xor_sync(0xffffffff, wid, d));
        if (!lane) {
            maxima[warp] = peak;
            ids[warp] = wid;
        }
        __syncthreads();
        if (!warp) {
            const float wb = lane < 8 ? maxima[lane] : -CUDART_INF_F;
            const int wi = lane < 8 ? ids[lane] : INT32_MAX;
            const float gpeak = dfly::warp_max(wb);
            int gid = (wi != INT32_MAX && wb == gpeak) ? wi : INT32_MAX;
            for (int d = 16; d; d >>= 1) gid = min(gid, __shfl_xor_sync(0xffffffff, gid, d));
            if (!lane) {
                winner = gid;
                out[j] = {gid == INT32_MAX ? -CUDART_INF_F : gpeak, gid == INT32_MAX ? -1 : base + gid, 0.f, 0};
            }
        }
        __syncthreads();
        if (i0 == winner && winner != INT32_MAX) {
            v0 = v1; i0 = i1;
            v1 = v2; i1 = i2;
            v2 = v3; i2 = i3;
            v3 = -CUDART_INF_F; i3 = INT32_MAX;
        }
        __syncthreads();
    }
}

// Resume the existing 10240-column W8 dot at its 5120-column tile boundary.
// Each lane sums packets of 16 codes in order. Saving a reduced scalar would
// move the warp shuffle tree before the embedding FMAs and change BF16 ties.
struct alignas(16) CorrectionPacket { uint32_t words[4]; };

template<int Rows, bool Finish, bool Branch=false>
__device__ __forceinline__ void correction_half(const __nv_bfloat16* x, const int8_t* w,
        const float* scales, float* lanes, __nv_bfloat16* out, int rows, int width, int group_size) {
    constexpr int half_k = 5120;
    const int lane = threadIdx.x % 32, channel = blockIdx.x * 4 + threadIdx.x / 32;
    const int first = blockIdx.y * 4;
    const int offset = Finish ? half_k : 0;
    const int scale_shift = group_size == 32 ? 5 : 7;
    const int scale_row = channel * (group_size ? ((2 * half_k) >> scale_shift) : 1);
    float total[Rows] = {};
    if constexpr (Finish) {
#pragma unroll
        for (int r = 0; r < Rows; ++r)
            if (first + r < rows) total[r] = lanes[((Branch ? min(1,first+r) : first+r) * width + channel) * 32 + lane];
    }
    for (int col = lane * 16; col < half_k; col += 512) {
        const auto codes = *reinterpret_cast<const CorrectionPacket*>(w + channel * 2 * half_k + offset + col);
        const float scale = scales[scale_row + (group_size ? (offset + col) >> scale_shift : 0)];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (first + r >= rows) continue;
            const auto* input = reinterpret_cast<const CorrectionPacket*>(x + (first + r) * half_k + col);
            float packet = 0.f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const auto values = input[h];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t pair = values.words[j / 2];
                    const float a = __bfloat162float(__ushort_as_bfloat16(uint16_t(pair >> (16 * (j % 2)))));
                    const uint32_t word = codes.words[2 * h + j / 4];
                    packet = __fmaf_rn(float(int8_t(word >> (8 * (j % 4)))), a, packet);
                }
            }
            total[r] = __fmaf_rn(packet, scale, total[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (first + r >= rows) break;
        const int i = (first + r) * width + channel;
        if constexpr (Finish) {
            float v = total[r];
#pragma unroll
            for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
            if (lane == 0) out[i] = __float2bfloat16_rn(v);
        } else lanes[i * 32 + lane] = total[r];
    }
}

// Grid (width/4, ceil(rows/4)), 128 threads. Q and KV widths are divisible by four.
extern "C" __global__ void tf_dfly_correction_w8_half_kernel(const __nv_bfloat16* x, const int8_t* w,
        const float* scales, float* lanes, __nv_bfloat16* out, int rows, int width, int group_size) {
    if (!out) correction_half<4, false>(x, w, scales, lanes, out, rows, width, group_size);
    else if (rows == 1) correction_half<1, true>(x, w, scales, lanes, out, rows, width, group_size);
    else correction_half<4, true>(x, w, scales, lanes, out, rows, width, group_size);
}

// Row zero resumes slot s; all other rows resume the same hidden half for s+1.
extern "C" __global__ void tf_dfly_jacobi_w8_half_kernel(const __nv_bfloat16* x, const int8_t* w,
        const float* scales, float* lanes, __nv_bfloat16* out, int rows, int width, int group_size) {
    correction_half<4,true,true>(x,w,scales,lanes,out,rows,width,group_size);
}

// One grid row per stream. predicted points at this slot in [streams,6,hidden].
extern "C" __global__ void tf_dfly_correction_epilogue_kernel(const float* g0, const float* g1,
        const __nv_bfloat16* predicted, __nv_bfloat16* out, int width, int pred_stride) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const int i = blockIdx.y * width + col;
    const __nv_bfloat16 sum = __float2bfloat16_rn(__fadd_rn(g0[i], g1[i]));
    out[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(sum),
                                           __bfloat162float(predicted[(pred_stride < 0 ? min(int(blockIdx.y),1)*width : int(blockIdx.y)*pred_stride) + col])));
}

// Fused 1-pass parallel MLP input preparation:
// Row layout is [stream, k] (row = stream * steps + k, slot = k + 1, 0 <= k < steps).
// grid=(n * steps, 2), block=Exact.rmsLanes(width, n * steps).
extern "C" __global__ void __launch_bounds__(512)
tf_dfly_parallel_input_kernel(const __nv_bfloat16* table, int vocab,
        const int64_t* anchors, int anchor_stride, const __nv_bfloat16* pred,
        const __nv_bfloat16* wn, const __nv_bfloat16* we, __nv_bfloat16* normalized_h,
        __nv_bfloat16* embedding, __nv_bfloat16* joined, uint32_t* invalid,
        int width, int steps, float eps) {
    const int row = blockIdx.x;
    const int stream = row / steps;
    const int slot = (row % steps) + 1;
    const int norm_rows = gridDim.x;
    if (blockIdx.y == 0) {
        const int64_t token = anchors[stream * anchor_stride];
        if (token < 0 || token >= vocab) {
            if (!threadIdx.x) atomicExch(invalid, 1u);
            return;
        }
        dflash_rmsnorm(table + token * width, we, embedding + row * width, width, eps, 0,
                       norm_rows, joined ? joined + (2 * row + 1) * width : nullptr);
    } else {
        auto* dst = normalized_h ? (normalized_h + row * width) : (joined + 2 * row * width);
        dflash_rmsnorm(pred + (stream * 6 + slot) * width, wn, dst, width, eps, 0, norm_rows);
    }
}

// Residual add for 1-pass parallel MLP: row = stream * steps + k adds pred[stream, k + 1].
// grid=(ceil(width/256), n * steps), block=256.
extern "C" __global__ void __launch_bounds__(256)
tf_dfly_parallel_epilogue_kernel(const float* g0, const float* g1,
        const __nv_bfloat16* pred, __nv_bfloat16* out, int width, int steps) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const int row = blockIdx.y;
    const int stream = row / steps;
    const int slot = (row % steps) + 1;
    const int i = row * width + col;
    const __nv_bfloat16 sum = __float2bfloat16_rn(__fadd_rn(g0[i], g1[i]));
    out[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(sum),
                                           __bfloat162float(pred[(stream * 6 + slot) * width + col])));
}

// Positive binary64 arithmetic for the host stop rule. choose_token clamps
// p1 to [1e-6, 1-1e-6], so five products and their sum are always normal.
// Keep the 53 significant bits and round ties to even without FP64 hardware.
namespace dfly {
constexpr uint64_t implicit = 1ull << 52;
__device__ __forceinline__ uint64_t significand(uint64_t a) {
    return implicit | (a & (implicit - 1));
}
__device__ __forceinline__ uint64_t survival_product(uint64_t a, float p) {
    if (!a || p == 0) return 0;
    uint32_t b = __float_as_uint(p);
    uint64_t m = significand(a), f = (b & 0x7fffff) | 0x800000;
    uint64_t lo = m * f, hi = __umul64hi(m, f);
    unsigned carry = hi >> 12; // product has 76 or 77 significant bits
    unsigned shift = 23 + carry;
    uint64_t value = (hi << (64 - shift)) | (lo >> shift);
    uint32_t half = 1u << (shift - 1), tail = uint32_t(lo) & (2 * half - 1);
    value += tail > half || (tail == half && (value & 1));
    return (((a >> 52) + (b >> 23) - 127 + carry - 1) << 52) + value;
}
__device__ __forceinline__ uint64_t survival_sum(uint64_t a, uint64_t b) {
    if (b > a) { uint64_t t = a; a = b; b = t; }
    unsigned gap = (a >> 52) - (b >> 52);
    if (!b || gap > 53) return a;
    // Two extra low bits: round bit and sticky bit.
    uint64_t small = significand(b) << 2;
    uint64_t value = (significand(a) << 2) + ((small >> gap) | ((small & ((1ull << gap) - 1)) != 0));
    uint64_t exponent = a >> 52;
    if (value & (implicit << 3)) {
        value = (value >> 1) | (value & 1);
        ++exponent;
    }
    uint64_t rounded = (value >> 2) + ((value & 3) == 3 || (value & 7) == 6);
    return ((exponent - 1) << 52) + rounded;
}
} // namespace dfly

// One ordered lane consumes the uncalibrated, rank-ordered choose_token output.
// 'column' is [int64 ids[n], float raw[n]]. The mapped output is row-major
// ids[n,steps], raw[n,steps], counts[n], steps_run. Skipped IFs write nothing.
extern "C" __global__ void tf_dfly_early_exit_kernel(const int64_t* column, uint64_t* survival,
        int64_t* output, int n, int steps, int k, uint64_t threshold, uint64_t batch_cutoff,
        int mean, cudaGraphConditionalHandle next) {
    if (threadIdx.x != 0) return;
    const float* raw = reinterpret_cast<const float*>(column + n);
    float* probs = reinterpret_cast<float*>(output + n * steps);
    uint32_t* counts = reinterpret_cast<uint32_t*>(probs + n * steps);
    uint64_t aggregate = 0;
    for (int i = 0; i < n; ++i) {
        uint64_t prior = k ? survival[i] : 0x3ff0000000000000ull;
        int at = i * steps + k;
        // At k=0 prior is one and all rows open, resetting all counts on replay.
        if (prior >= threshold) counts[i] = k + 1;
        output[at] = column[i];
        probs[at] = raw[i];
        uint64_t product = dfly::survival_product(prior, raw[i]);
        survival[i] = product;
        aggregate = mean ? dfly::survival_sum(aggregate, product) : (aggregate > product ? aggregate : product);
    }
    counts[n] = k + 1;
    if (k + 1 < steps) cudaGraphSetConditional(next, aggregate >= batch_cutoff);
}
