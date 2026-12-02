// Stream-ordered stages. No global mutable state. A row is one HC stream for
// entry/CD and one token for LoRA. Matrices use trainer [input, rank] layout.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;
constexpr int D = 5120, HC = 4, ER = 128;
constexpr float EPS = 1e-6f;

// The parity harness compiles a second image to observe the FP32 result
// before its final cast. Production always emits BF16 stores.
#ifdef TF_LOOP_TEST_FP32
using HCOutput = float;
__device__ float round_hc(float x) { return x; }
#else
using HCOutput = bf16;
__device__ bf16 round_hc(float x) { return __float2bfloat16_rn(x); }
#endif

// Match torch's vectorized contiguous mean (Reduce.cuh). Four independent
// accumulators per lane precede the high-to-low lane tree. Squaring, adding,
// multiplying by the mean factor and taking the square root round separately.
template<class Read>
__device__ float row_rms(Read read, float *shared, float factor) {
    const int lane = threadIdx.x, width = blockDim.x;
    float acc[4] = {};
    for (int j = 4 * lane; j < D; j += 4 * width) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            float x = read(j + v);
            acc[v] += x * x;
        }
    }
    float sum = ((acc[0] + acc[1]) + acc[2]) + acc[3];
    for (int d = width / 2; d >= 32; d >>= 1) {
        shared[lane] = sum;
        __syncthreads();
        if (lane < d) sum += shared[lane + d];
        __syncthreads();
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!lane) shared[0] = sqrtf(sum * factor + EPS);
    __syncthreads();
    float result = shared[0];
    __syncthreads();
    return result;
}

extern "C" __global__ void tf_dsv41_loop_norm(const bf16 *anchor, const bf16 *state,
                                               float *stats, float factor) {
    __shared__ float shared[128];
    const int row = blockIdx.x;
    auto a = [&](int j) { return __bfloat162float(anchor[row * D + j]); };
    auto s = [&](int j) { return __bfloat162float(state[row * D + j]); };
    float ra = row_rms(a, shared, factor);
    float rs = row_rms(s, shared, factor);
    float rn = row_rms([&](int j) { return s(j) / rs; }, shared, factor);
    if (!threadIdx.x) {
        stats[row * 3] = rs;
        stats[row * 3 + 1] = ra;
        stats[row * 3 + 2] = ra / rn;
    }
}

// One CTA projects up to four rows onto 16 latent columns. Eight independent
// K stripes per column coalesce reads of A. Decode also splits K across CTAs.
template<bool Entry>
__device__ void project(const void *x, const bf16 *anchor, const float *stats,
                        const float *a, float *mid, int rows, int k, int rank,
                        int x_row, int x_group, int dtype, int parts) {
    __shared__ float sums[4][8][16];
    const int col = threadIdx.x % 16, stripe = threadIdx.x / 16;
    const int tile = blockIdx.x / parts, part = blockIdx.x % parts;
    const int g = blockIdx.z, r0 = blockIdx.y * 4;
    const int start = parts == 1 ? 0 : part * 256;
    const int end = parts == 1 ? k : min(start + 256, k);
    float acc[4] = {};
    for (int j = start + stripe; j < end; j += 8) {
        float w = a[j * rank + tile * 16 + col];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int r = r0 + t;
            if (r >= rows) continue;
            float v;
            if (Entry) {
                const bf16 *p = j < D ? static_cast<const bf16 *>(x) : anchor;
                v = __bfloat162float(p[r * D + j % D]) / stats[3 * r + (j >= D)];
            } else {
                int i = r * x_row + g * x_group + j;
                v = dtype == 0 ? __bfloat162float(static_cast<const bf16 *>(x)[i])
                  : dtype == 1 ? __half2float(static_cast<const half *>(x)[i])
                               : static_cast<const float *>(x)[i];
            }
            acc[t] = fmaf(v, w, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) sums[t][stripe][col] = acc[t];
    __syncthreads();
    // Have four stripes write distinct rows of the reduced tile.
    if (stripe < 4 && r0 + stripe < rows) {
        float sum = 0;
        #pragma unroll
        for (int z = 0; z < 8; ++z) sum += sums[stripe][z][col];
        mid[(((g * rows + r0 + stripe) * parts + part) * rank) + tile * 16 + col] = sum;
    }
}

// Prefill: reuse 16 normalized HC rows and a 32-column A tile in shared
// memory. Each lane accumulates a 2x2 output fragment in K order. Sum
// 2048-element K panels separately to bound accumulation error, retaining
// the panel sums in registers instead of allocating a split-K workspace.
extern "C" __global__ void tf_dsv41_entry_project_tiled(const bf16 *state, const bf16 *anchor,
        const float *stats, const float *a, float *mid, int rows) {
    constexpr int M = 16, N = 32, K = 16;
    __shared__ float xt[M][K + 1], at[K][N];
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    int row = blockIdx.y * M, col = blockIdx.x * N;
    float total[2][2] = {};
    for (int panel = 0; panel < 2 * D; panel += 2048) {
        float sum[2][2] = {};
        for (int off = panel; off < panel + 2048; off += K) {
            #pragma unroll
            for (int t = tid; t < M * K; t += 128) {
                int r = row + t / K, j = off + t % K;
                const bf16 *p = j < D ? state : anchor;
                xt[t / K][t % K] = r < rows
                    ? __bfloat162float(p[r * D + j % D]) / stats[3 * r + (j >= D)] : 0.f;
            }
            #pragma unroll
            for (int t = tid; t < K * N; t += 128)
                at[t / N][t % N] = a[(off + t / N) * ER + col + t % N];
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < K; ++k)
                #pragma unroll
                for (int y = 0; y < 2; ++y)
                    #pragma unroll
                    for (int x = 0; x < 2; ++x)
                        sum[y][x] = fmaf(xt[ty + 8 * y][k], at[k][tx + 16 * x], sum[y][x]);
            __syncthreads();
        }
        #pragma unroll
        for (int y = 0; y < 2; ++y)
            #pragma unroll
            for (int x = 0; x < 2; ++x) total[y][x] += sum[y][x];
    }
    #pragma unroll
    for (int y = 0; y < 2; ++y)
        #pragma unroll
        for (int x = 0; x < 2; ++x)
            if (row + ty + 8 * y < rows)
                mid[(row + ty + 8 * y) * ER + col + tx + 16 * x] = total[y][x];
}

extern "C" __global__ void tf_dsv41_entry_project(const bf16 *state, const bf16 *anchor,
        const float *stats, const float *a, float *mid, int rows, int parts) {
    project<true>(state, anchor, stats, a, mid, rows, 2 * D, ER, 0, 0, 0, parts);
}

extern "C" __global__ void tf_dsv41_lora_project(const void *x, const float *a, float *mid,
        int rows, int k, int x_row, int x_group, int dtype, int parts) {
    project<false>(x, nullptr, nullptr, a + blockIdx.z * k * 16, mid, rows, k, 16,
                   x_row, x_group, dtype, parts);
}

// The shared gate and up projections read the same BF16 activation. Use the
// grid's Z dimension to select the matrix and its own [row,part,16] scratch.
extern "C" __global__ void tf_dsv41_shared_project(const bf16 *x, const float *gate_a,
        const float *up_a, float *mid, int rows, int parts) {
    project<false>(x, nullptr, nullptr, blockIdx.z ? up_a : gate_a, mid, rows, D, 16,
                   D, 0, 0, parts);
}

template<int Rank>
__device__ void reduce_parts(const float *mid, float (&z)[Rank], int row, int parts) {
    if (threadIdx.x < Rank) {
        const float *p = mid + row * parts * Rank + threadIdx.x;
        float sum = p[0];
        for (int i = 1; i < parts; ++i) sum += p[i * Rank];
        z[threadIdx.x] = sum;
    }
    __syncthreads();
}

extern "C" __global__ void tf_dsv41_loop_entry_bf16(const bf16 *anchor, const bf16 *state,
        const float *gs, const float *gm, const float *b, const float *stats,
        const float *mid, HCOutput *out, int parts) {
    __shared__ float z[ER];
    int row = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    reduce_parts(mid, z, row, parts);
    if (j >= D) return;
    float delta = 0;
    for (int l = 0; l < ER; ++l) delta = fmaf(z[l], b[l * D + j], delta);
    int idx = row * D + j, gate = (row % HC) * D + j;
    float a = __bfloat162float(anchor[idx]), s = __bfloat162float(state[idx]);
    float shat = (s / stats[3 * row]) * stats[3 * row + 2];
    out[idx] = round_hc((a + tanhf(gs[gate]) * (shat - a)) + gm[gate] * delta);
}

extern "C" __global__ void tf_dsv41_loop_cd_bf16(const bf16 *final, const bf16 *ref,
        HCOutput *out, float omega, float factor) {
    __shared__ float shared[128];
    const int off = blockIdx.x * D;
    auto m = [&](int j) { return __bfloat162float(final[off + j]); };
    auto push = [&](int j) {
        float v = m(j);
        return v + omega * (v - __bfloat162float(ref[off + j]));
    };
    float rm = row_rms(m, shared, factor);
    float rp = row_rms(push, shared, factor);
    for (int j = threadIdx.x; j < D; j += blockDim.x)
        out[off + j] = round_hc(push(j) * (rm / rp));
}

// Grouped and ordinary linears share the same epilogue. Trainer BF16 sites
// add a BF16 delta to a BF16 base; row-parallel partial sums stay FP32.
template<bool WriteDelta = false>
__device__ void lora_add(const float *mid, const float *b, void *y, int n,
                         int y_row, int fp32_out, int parts, float scale) {
    __shared__ float z[16];
    int r = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    reduce_parts(mid, z, blockIdx.z * gridDim.y + r, parts);
    if (j >= n) return;
    float delta = 0;
    #pragma unroll
    for (int l = 0; l < 16; ++l) delta = fmaf(z[l], b[l * n + j], delta);
    int idx = r * y_row + j;
    if constexpr (WriteDelta) static_cast<bf16 *>(y)[idx] = __float2bfloat16_rn(scale * delta);
    else if (fp32_out) static_cast<float *>(y)[idx] += scale * delta;
    else {
        bf16 *base = static_cast<bf16 *>(y) + idx;
        *base = __float2bfloat16_rn(__bfloat162float(*base) +
                                    __bfloat162float(__float2bfloat16_rn(scale * delta)));
    }
}

extern "C" __global__ void tf_dsv41_lora_add(const float *mid, const float *b, void *y,
        int n, int y_row, int y_group, int fp32_out, int parts, float scale) {
    int g = blockIdx.z;
    char *dst = static_cast<char *>(y) + g * y_group * (fp32_out ? sizeof(float) : sizeof(bf16));
    lora_add(mid, b + g * 16 * n, dst, n, y_row, fp32_out, parts, scale);
}

extern "C" __global__ void tf_dsv41_shared_add(const float *mid, const float *gate_b,
        const float *up_b, bf16 *gate_up, int n, int parts, float scale) {
    bool u = blockIdx.z != 0;
    lora_add(mid, u ? up_b : gate_b, gate_up + blockIdx.z * n, n, 2 * n, 0, parts, scale);
}

// Overwrite both BF16 delta planes, including zeros, on every graph replay.
extern "C" __global__ void tf_dsv41_shared_delta(const float *mid, const float *gate_b,
        const float *up_b, bf16 *delta, int n, int parts, float scale) {
    lora_add<true>(mid, blockIdx.z ? up_b : gate_b, delta + blockIdx.z * n, n, 2 * n, 0, parts, scale);
}

// Refresh the base wo_b input after adding LoRA to the stored BF16 wo_a output.
// BF16 * FP16 is exactly representable in FP32 before the FWHT butterflies.
extern "C" __global__ void tf_dsv41_loop_rotate(const bf16 *u, const half *suh, half *xb) {
    __shared__ float tile[128];
    int i = threadIdx.x, col = blockIdx.x * 128 + i;
    int idx = blockIdx.y * gridDim.x * 128 + col;
    tile[i] = __bfloat162float(u[idx]) * __half2float(suh[col]);
    for (int step = 1; step < 128; step <<= 1) {
        __syncthreads();
        float a = tile[i & ~step], b = tile[i | step];
        __syncthreads();
        tile[i] = (i & step) ? a - b : a + b;
    }
    xb[idx] = __float2half_rn(tile[i] * 0.08838834764831845f);
}

// ropeHeads' adjacent pairs in the final rd channels of each BF16 head.
extern "C" __global__ void tf_dsv41_loop_rope(bf16 *q, const float *cs, const float *sn,
        const int64_t *pos, int hd, int rd) {
    int r = blockIdx.y, h = blockIdx.x, j = threadIdx.x;
    if (2 * j >= rd) return;
    bf16 *p = q + (r * gridDim.x + h) * hd + hd - rd + 2 * j;
    int64_t phase = pos[r] * (rd / 2) + j;
    float x = __bfloat162float(p[0]), y = __bfloat162float(p[1]);
    p[0] = __float2bfloat16_rn(fmaf(x, cs[phase], -(y * sn[phase])));
    p[1] = __float2bfloat16_rn(fmaf(x, sn[phase], y * cs[phase]));
}
