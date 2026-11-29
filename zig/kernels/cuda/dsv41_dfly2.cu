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

// One warp per key, 16 coalesced reads per lane. q is already RoPE-transformed.
__device__ __forceinline__ void block_logits(const __nv_bfloat16* q, const __nv_bfloat16* keys, int last_slot,
                                             float* logits, const float* rel_bias) {
    int lane = threadIdx.x % 32;
    for (int j = threadIdx.x / 32; j <= last_slot; j += 4) {
        float dot = 0.f;
#pragma unroll
        for (int d = lane; d < hd; d += 32)
            dot = fmaf(__bfloat162float(q[d]), __bfloat162float(keys[j * hd + d]), dot);
        dot = warp_sum(dot) * 0x1.6a09e6p-5f;
        if (lane == 0)
            logits[j] = rel_bias ? dot + rel_bias[last_slot - j] : dot;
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
    float total = 0.f, selected = 0.f;
    for (unsigned k = 0; k < topk; ++k) {
        float best = dfly::warp_max(fmaxf(fmaxf(ranked[lane], ranked[lane + 32]),
                                         fmaxf(ranked[lane + 64], ranked[lane + 96])));
        for (unsigned base = 0; base < 128; base += 32) {
            unsigned hits = __ballot_sync(0xffffffff, ranked[base + lane] == best);
            if (!hits) continue;
            unsigned first = __ffs(hits) - 1, id = base + first;
            if (lane == first) ranked[id] = CUDART_NAN_F; // only this lane accesses ranked[id] after staging
            total += raw[id];
            if (lane == k) {
                pick[dest] = id;
                selected = raw[id];
            }
            break;
        }
    }
    if (lane < topk)
        weights[dest] = __bfloat162float(__float2bfloat16_rn((selected / (total + 1e-20f)) * 1.5f));
    if (lane == topk) {
        pick[dest] = 128;
        weights[dest] = 1.f;
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_dfly_reduce_with_block_kernel(const float* pm, const float* pl, const float* po, const __nv_bfloat16* q,
                                     const __nv_bfloat16* kv_blk, const float* sink, __nv_bfloat16* out,
                                     int32_t splits) {
    int row = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    int qbase = (row * 32 + head) * 512;
    int base = ((row * 2 + head / 16) * splits) * 16 + head % 16;
    const __nv_bfloat16* keys = kv_blk + (row / 6) * 6 * 512;
    __shared__ float block[6], part[32], inv;
    dfly::block_logits(q + qbase, keys, 5, block, nullptr);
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
        if (lane == 0)
            inv = 1.f / (total + expf(sink[head] - peak));
    }
    __syncthreads();
    for (int d = lane; d < 512; d += 128) {
        float sum = 0.f;
        for (int s = 0; s < splits; ++s)
            if (part[s] != 0.f)
                sum = fmaf(part[s], po[(base + s * 16) * 512 + d], sum);
#pragma unroll
        for (int j = 0; j < 6; ++j)
            sum = fmaf(block[j], __bfloat162float(keys[j * 512 + d]), sum);
        out[qbase + d] = __float2bfloat16_rn(sum * inv);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_dfly_gated_block_attn_kernel(const __nv_bfloat16* q, const __nv_bfloat16* cache,
                                    const __nv_bfloat16* ctx_read, const uint8_t* alive, const float* rel_bias,
                                    const float* sink, const void* gate_logits, const float* gate_bias,
                                    __nv_bfloat16* out, int32_t max_slots, int32_t slot_s, int32_t gate_f32) {
    int row = blockIdx.x, head = blockIdx.y, h = row * 32 + head, lane = threadIdx.x;
    const __nv_bfloat16* keys = cache + row * max_slots * 512;
    __shared__ float weights[6], gate;
    dfly::block_logits(q + h * 512, keys, slot_s, weights, rel_bias + head * 16);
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
            gate = tanhf(g + gate_bias[head * 16 + slot_s]);
        }
    }
    __syncthreads();
    for (int d = lane; d < 512; d += 128) {
        float raw = 0.f;
        for (int j = 0; j <= slot_s; ++j)
            raw = fmaf(weights[j], __bfloat162float(keys[j * 512 + d]), raw);
        float ctx = alive[row] ? __bfloat162float(ctx_read[h * 512 + d]) : 0.f;
        out[h * 512 + d] = __float2bfloat16_rn(fmaf(raw, gate, ctx));
    }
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
    for (int i = t; i < local_vocab; i += 256)
        m = fmaxf(m, x[i]);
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
    for (int i = t; i < local_vocab; i += 256) {
        float v = x[i];
        // Negative IDs order NaNs before numeric maxima (PyTorch argmax).
        if (isnan(v))
            id = min(id, i - local_vocab);
        else if (v == m)
            id = min(id, i);
        // Equal infinities contribute one each; preserves LSE for fully masked rows.
        sum += v == m ? 1.f : expf(v - m);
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

extern "C" __global__ void __launch_bounds__(512)
tf_dfly_dflash_rmsnorm_kernel(const __nv_bfloat16* x,const __nv_bfloat16* gain,__nv_bfloat16* out,
                              int32_t width,int32_t ldx,int32_t ldo,float eps,int32_t unit_offset) {
    int lane=threadIdx.x;
    const auto* row=x+size_t(blockIdx.x)*ldx;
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
            float factor=float(gridDim.x)/float(gridDim.x*width);
            fold[0]=rsqrtf(__fadd_rn(__fmul_rn(sum,factor),eps));
        }
    }
    __syncthreads();
    float inv=fold[0];
    for (int c=lane; c<width; c+=blockDim.x) {
        float unit=__bfloat162float(__float2bfloat16_rn(__bfloat162float(row[c])*inv));
        float w=__bfloat162float(gain[c]);
        if (unit_offset) w=__bfloat162float(__float2bfloat16_rn(1.f+w));
        out[size_t(blockIdx.x)*ldo+c]=__float2bfloat16_rn(unit*w);
    }
}
