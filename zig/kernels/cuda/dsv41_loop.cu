// Stream-ordered stages. No global mutable state. A row is one HC stream for
// entry/CD and one token for LoRA. Matrices use trainer [input, rank] layout.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// The host sets this module-local switch once, before the first launch.
// Wait before any dependent load (including on paths that return early).
// Releasing here lets the next grid start its prologue while this one runs.
// Its wait still orders memory visibility after all of our stores.
extern "C" { __device__ __constant__ int tf_loop_pdl = 0; }

__device__ __forceinline__ void loop_dependency() {
#if __CUDA_ARCH__ >= 900
    if (tf_loop_pdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif
}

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
    loop_dependency();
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
__device__ void project(const void *x, const float *a, float *mid, int rows, int k,
                        int x_row, int x_group, int dtype, int parts) {
    __shared__ float sums[4][8][16];
    const int col = threadIdx.x % 16, stripe = threadIdx.x / 16;
    const int part = blockIdx.x;
    const int g = blockIdx.z, r0 = blockIdx.y * 4;
    const int start = parts == 1 ? 0 : part * 256;
    const int end = parts == 1 ? k : min(start + 256, k);
    float acc[4] = {};
    for (int j = start + stripe; j < end; j += 8) {
        float w = a[j * 16 + col];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int r = r0 + t;
            if (r >= rows) continue;
            int i = r * x_row + g * x_group + j;
            float v = dtype == 0 ? __bfloat162float(static_cast<const bf16 *>(x)[i])
                    : dtype == 1 ? __half2float(static_cast<const half *>(x)[i])
                                 : static_cast<const float *>(x)[i];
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
        mid[((g * rows + r0 + stripe) * parts + part) * 16 + col] = sum;
    }
}

// Prefill: reuse 16 normalized HC rows and a 32-column A tile in shared
// memory. Each lane accumulates a 2x2 output fragment in K order. Sum
// 2048-element K panels separately to bound accumulation error, retaining
// the panel sums in registers instead of allocating a split-K workspace.
extern "C" __global__ void tf_dsv41_entry_project_tiled(const bf16 *state, const bf16 *anchor,
        const float *stats, const float *a, float *mid, int rows) {
    loop_dependency();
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
        const float *stats, const float *a, float *mid) {
    loop_dependency();
    // Four HC streams of one token share a 256x32 weight panel. Normalize
    // their input once per panel, retaining the original eight K stripes.
    constexpr int parts = 2 * D / 256;
    __shared__ float x[HC][256], sums[HC][8][32];
    int tid = threadIdx.x, stripe = tid / 32, lane = tid % 32;
    int part = blockIdx.x, col = blockIdx.y * 32 + lane, row = blockIdx.z * HC;
    int k = part * 256;
    bool second = k >= D;
    const bf16 *src = second ? anchor : state;
    #pragma unroll
    for (int h = 0; h < HC; ++h)
        x[h][tid] = __bfloat162float(src[(row + h) * D + k % D + tid]) / stats[(row + h) * 3 + second];
    __syncthreads();
    float acc[HC] = {};
    #pragma unroll 8
    for (int j = 0; j < 256; j += 8) {
        float w = a[(k + j + stripe) * ER + col];
        #pragma unroll
        for (int h = 0; h < HC; ++h) acc[h] = fmaf(x[h][j + stripe], w, acc[h]);
    }
    #pragma unroll
    for (int h = 0; h < HC; ++h) sums[h][stripe][lane] = acc[h];
    __syncthreads();
    if (stripe < HC) {
        float z = 0;
        #pragma unroll
        for (int s = 0; s < 8; ++s) z += sums[stripe][s][lane];
        mid[((row + stripe) * parts + part) * ER + col] = z;
    }
}

extern "C" __global__ void tf_dsv41_lora_project(const void *x, const float *a, float *mid,
        int rows, int k, int x_row, int x_group, int dtype, int parts) {
    loop_dependency();
    project(x, a + blockIdx.z * k * 16, mid, rows, k, x_row, x_group, dtype, parts);
}

// Two warps rotate a 256-column BF16 panel (staged as exact FP32 values).
// The owner matches rot_many's contracted first butterfly. The wo_b
// refresh matches loop_rotate's separately rounded FP32 products.
template<bool Owner>
__device__ void rotate_panel(const float *x, const half *suh, half *out) {
    int tid = threadIdx.x;
    if (tid >= 64) return;
    int lane = tid % 32, k = 4 * tid;
    float p1 = x[k + 1] * __half2float(suh[k + 1]);
    float p3 = x[k + 3] * __half2float(suh[k + 3]);
    float sa = __half2float(suh[k]), sb = __half2float(suh[k + 2]);
    float a0 = Owner ? fmaf(x[k], sa, p1) : x[k] * sa + p1;
    float a1 = Owner ? fmaf(x[k], sa, -p1) : x[k] * sa - p1;
    float b0 = Owner ? fmaf(x[k + 2], sb, p3) : x[k + 2] * sb + p3;
    float b1 = Owner ? fmaf(x[k + 2], sb, -p3) : x[k + 2] * sb - p3;
    float v[4] = {a0 + b0, a1 + b1, a0 - b0, a1 - b1};
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float peer = __shfl_xor_sync(0xffffffff, v[j], step);
            v[j] = lane & step ? peer - v[j] : v[j] + peer;
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) out[k + j] = __float2half_rn(v[j] * 0.08838834764831845f);
}

// Each CTA stages a 256-column K panel for one or four BF16 rows.
// The two half-warps per warp compute adjacent K stripes in Wave 1 order.
// For paired inputs their second matrix uses the same activation register.
template<int Rows, bool Paired, bool Owner>
__device__ void decode_tile(const bf16 *x, const float *a, const float *a2, float *mid,
                            int rows, int xs, int xg, const half *suh, half *xh) {
    constexpr int width = 256;
    constexpr int sites = Paired ? 2 : 1;
    __shared__ float xt[Rows][width], sums[sites][Rows][8][16];
    int tid = threadIdx.x, stripe = tid / 16, col = tid % 16;
    int r = blockIdx.y * Rows, g = blockIdx.z, part = blockIdx.x, parts = gridDim.x;
    int k0 = part * width;
    const bf16 *src = x + r * xs + g * xg + k0;
    #pragma unroll
    for (int t = 0; t < Rows; ++t) {
        bool valid = Rows == 1 || r + t < rows;
        xt[t][tid] = valid ? __bfloat162float(src[t * xs + tid]) : 0.f;
        xt[t][tid + 128] = valid ? __bfloat162float(src[t * xs + tid + 128]) : 0.f;
    }
    __syncthreads();
    int wi = ((g * parts + part) * width + stripe) * 16 + col;
    float v[Rows] = {}, v2[Rows] = {};
    #pragma unroll 8
    for (int j = 0; j < width; j += 8) {
        float w = a[wi + j * 16], w2 = Paired ? a2[wi + j * 16] : 0.f;
        #pragma unroll
        for (int t = 0; t < Rows; ++t) {
            float xv = xt[t][j + stripe];
            v[t] = fmaf(xv, w, v[t]);
            if (Paired) v2[t] = fmaf(xv, w2, v2[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < Rows; ++t) {
        sums[0][t][stripe][col] = v[t];
        if (Paired) sums[1][t][stripe][col] = v2[t];
    }
    __syncthreads();
    int t = stripe % Rows, site = stripe / Rows;
    if (site < sites && r + t < rows) {
        float z = 0;
        #pragma unroll
        for (int s = 0; s < 8; ++s) z += sums[site][t][s][col];
        mid[(((g + site) * rows + r + t) * parts + part) * 16 + col] = z;
    }
    // The owner received exact BF16 rows. Two warps rotate the same staged
    // panel into EXL3's [group,row,K] layout, one FWHT tile per warp.
    if (Owner) {
        #pragma unroll
        for (int i = 0; i < Rows; ++i) {
            if (r + i < rows) rotate_panel<true>(xt[i], suh + g * xg + k0, xh + (g * rows + r + i) * xg + k0);
        }
    }
}

template<bool Paired, bool Owner = false>
__device__ void decode_project(const bf16 *x, const float *a, const float *a2, float *mid,
                               int rows, int xs, int xg, const half *suh = nullptr, half *xh = nullptr) {
    if (gridDim.y == rows) decode_tile<1, Paired, Owner>(x, a, a2, mid, rows, xs, xg, suh, xh);
    else decode_tile<4, Paired, Owner>(x, a, a2, mid, rows, xs, xg, suh, xh);
}

extern "C" __global__ void tf_dsv41_decode_project(const bf16 *x, const float *a, float *mid,
        int rows, int xs, int xg) {
    loop_dependency();
    decode_project<false>(x, a, nullptr, mid, rows, xs, xg);
}

extern "C" __global__ void tf_dsv41_qkv_project(const bf16 *x, const float *qa, const float *kv,
        float *mid, int rows) {
    loop_dependency();
    decode_project<true>(x, qa, kv, mid, rows, D, 0);
}

extern "C" __global__ void tf_dsv41_owner_project(const bf16 *o, const float *a, float *mid,
        const half *suh, half *xh, int rows) {
    loop_dependency();
    decode_project<false, true>(o, a, nullptr, mid, rows, 4 * 4096, 4096, suh, xh);
}

// The shared gate and up projections read the same BF16 activation. Use the
// grid's Z dimension to select the matrix and its own [row,part,16] scratch.
extern "C" __global__ void tf_dsv41_shared_project(const bf16 *x, const float *gate_a,
        const float *up_a, float *mid, int rows, int parts) {
    loop_dependency();
    project(x, blockIdx.z ? up_a : gate_a, mid, rows, D, D, 0, 0, parts);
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

__device__ HCOutput entry_out(const bf16 *anchor, const bf16 *state, const float *gs,
                              const float *gm, const float *stats, int row, int j, float delta) {
    int idx = row * D + j, gate = (row % HC) * D + j;
    float a = __bfloat162float(anchor[idx]), s = __bfloat162float(state[idx]);
    float shat = (s / stats[3 * row]) * stats[3 * row + 2];
    return round_hc((a + tanhf(gs[gate]) * (shat - a)) + gm[gate] * delta);
}

// Each lane owns an output column and consumes its B weight across several
// HC rows. Parts are accumulated in precisely the order of reduce_parts.
template<int Rows, int Parts>
__device__ void entry_rows(const bf16 *anchor, const bf16 *state,
        const float *gs, const float *gm, const float *b, const float *stats,
        const float *mid, HCOutput *out, float (*latent)[ER]) {
    int first = blockIdx.y * Rows;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int threads = blockDim.y * blockDim.x;
    for (int i = tid; i < Rows * ER; i += threads) {
        int row = first + i / ER, col = i % ER;
        const float *p = mid + row * Parts * ER + col;
        float value = p[0];
        #pragma unroll 8
        for (int k = 1; k < Parts; ++k) value += p[k * ER];
        latent[i / ER][col] = value;
    }
    __syncthreads();
    int j = blockIdx.x * threads + tid;
    float delta[Rows] = {};
    #pragma unroll 4
    for (int k = 0; k < ER; ++k) {
        float w = b[k * D + j];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) delta[r] = fmaf(latent[r][k], w, delta[r]);
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r)
        out[(first + r) * D + j] = entry_out(anchor, state, gs, gm, stats, first + r, j, delta[r]);
}

__device__ void entry_rows_dispatch(const bf16 *anchor, const bf16 *state,
        const float *gs, const float *gm, const float *b, const float *stats,
        const float *mid, HCOutput *out, int parts) {
    __shared__ float latent[16][ER];
    if (blockDim.y == 16) return entry_rows<16, 1>(anchor, state, gs, gm, b, stats, mid, out, latent);
    if (parts == 1) return entry_rows<4, 1>(anchor, state, gs, gm, b, stats, mid, out, latent);
    entry_rows<4, 2 * D / 256>(anchor, state, gs, gm, b, stats, mid, out, latent);
}

extern "C" __global__ void tf_dsv41_entry_rows(const bf16 *anchor, const bf16 *state,
        const float *gs, const float *gm, const float *b, const float *stats,
        const float *mid, HCOutput *out, int parts) {
    loop_dependency();
    entry_rows_dispatch(anchor, state, gs, gm, b, stats, mid, out, parts);
}

extern "C" __global__ void tf_dsv41_loop_entry_bf16(const bf16 *anchor, const bf16 *state,
        const float *gs, const float *gm, const float *b, const float *stats,
        const float *mid, HCOutput *out, int parts) {
    loop_dependency();
#ifdef TF_LOOP_TEST_FP32
    // The Zig/PyTorch probe substitutes this FP32 entry point for either
    // production image's epilogue and retains the caller's launch geometry.
    if (blockDim.y > 1) return entry_rows_dispatch(anchor, state, gs, gm, b, stats, mid, out, parts);
#endif
    if (blockDim.x == 128) {
        constexpr int panels = 2 * D / 256;
        __shared__ float latent[HC][ER];
        int tid = threadIdx.x, first = blockIdx.y * HC, h = tid / 32;
        // All lanes reduce a latent column in split-K order. Four warps
        // then reuse the B panel, one HC row per warp, four outputs per lane.
        #pragma unroll
        for (int t = 0; t < HC; ++t) {
            const float *p = mid + (first + t) * panels * ER + tid;
            float z = p[0];
            #pragma unroll 8
            for (int part = 1; part < panels; ++part) z += p[part * ER];
            latent[t][tid] = z;
        }
        __syncthreads();
        int row = first + h, j = 128 * blockIdx.x + 4 * (tid % 32);
        float delta[4] = {};
        #pragma unroll 8
        for (int l = 0; l < ER; ++l) {
            float4 w = *reinterpret_cast<const float4 *>(b + l * D + j);
            float z = latent[h][l];
            delta[0] = fmaf(z, w.x, delta[0]);
            delta[1] = fmaf(z, w.y, delta[1]);
            delta[2] = fmaf(z, w.z, delta[2]);
            delta[3] = fmaf(z, w.w, delta[3]);
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t)
            out[row * D + j + t] = entry_out(anchor, state, gs, gm, stats, row, j + t, delta[t]);
        return;
    }
    __shared__ float z[ER];
    int row = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    reduce_parts(mid, z, row, parts);
    if (j >= D) return;
    float delta = 0;
    for (int l = 0; l < ER; ++l) delta = fmaf(z[l], b[l * D + j], delta);
    out[row * D + j] = entry_out(anchor, state, gs, gm, stats, row, j, delta);
}

extern "C" __global__ void tf_dsv41_loop_cd_bf16(const bf16 *final, const bf16 *ref,
        HCOutput *out, float omega, float factor) {
    loop_dependency();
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
__device__ float lora_delta(const float *z, const float *b, int n, int j, float scale) {
    float delta = 0;
    #pragma unroll
    for (int l = 0; l < 16; ++l) delta = fmaf(z[l], b[l * n + j], delta);
    return scale * delta;
}

__device__ bf16 corrected(bf16 base, float delta) {
    return __float2bfloat16_rn(__bfloat162float(base) + __bfloat162float(__float2bfloat16_rn(delta)));
}

template<bool WriteDelta = false>
__device__ void lora_add(const float *mid, const float *b, void *y, int n,
                         int y_row, int fp32_out, int parts, float scale) {
    __shared__ float z[16];
    int r = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    reduce_parts(mid, z, blockIdx.z * gridDim.y + r, parts);
    if (j >= n) return;
    float delta = lora_delta(z, b, n, j, scale);
    int idx = r * y_row + j;
    if constexpr (WriteDelta) static_cast<bf16 *>(y)[idx] = __float2bfloat16_rn(delta);
    else if (fp32_out) static_cast<float *>(y)[idx] += delta;
    else {
        bf16 *base = static_cast<bf16 *>(y) + idx;
        *base = corrected(*base, delta);
    }
}

extern "C" __global__ void tf_dsv41_lora_add(const float *mid, const float *b, void *y,
        int n, int y_row, int y_group, int fp32_out, int parts, float scale) {
    loop_dependency();
    int g = blockIdx.z;
    char *dst = static_cast<char *>(y) + g * y_group * (fp32_out ? sizeof(float) : sizeof(bf16));
    lora_add(mid, b + g * 16 * n, dst, n, y_row, fp32_out, parts, scale);
}

// For the short shared-down input one CTA can form the entire rank-16
// latent and consume it immediately. Four warps own each 256-element split
// (the last has 128 elements), retaining the eight original FMA stripes.
extern "C" __global__ void tf_dsv41_shared_down(const bf16 *act, const float *a,
        const float *b, float *out, float scale) {
    loop_dependency();
    constexpr int width = 1152, parts = 5;
    __shared__ float sums[parts][8][16], partial[parts][16], z[16];
    int tid = threadIdx.x;
    int part = tid / 128, stripe = (tid / 16) % 8, col = tid % 16;
    float acc = 0;
    #pragma unroll
    for (int step = 0; step < 32; ++step) {
        int j = part * 256 + step * 8 + stripe;
        if (j < width) acc = fmaf(__bfloat162float(act[j]), a[j * 16 + col], acc);
    }
    sums[part][stripe][col] = acc;
    __syncthreads();
    if (tid < parts * 16) {
        float sum = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += sums[tid / 16][k][col];
        partial[tid / 16][col] = sum;
    }
    __syncthreads();
    if (tid < 16) {
        float sum = partial[0][tid];
        #pragma unroll
        for (int k = 1; k < parts; ++k) sum += partial[k][tid];
        z[tid] = sum;
    }
    __syncthreads();
    constexpr int tile = 512;
    if (tid < tile) {
        int j = blockIdx.x * tile + tid;
        out[j] += lora_delta(z, b, D, j, scale);
    }
}

extern "C" __global__ void tf_dsv41_shared_add(const float *mid, const float *gate_b,
        const float *up_b, bf16 *gate_up, int n, int parts, float scale) {
    loop_dependency();
    bool u = blockIdx.z != 0;
    lora_add(mid, u ? up_b : gate_b, gate_up + blockIdx.z * n, n, 2 * n, 0, parts, scale);
}

// Overwrite both BF16 delta planes, including zeros, on every graph replay.
extern "C" __global__ void tf_dsv41_shared_delta(const float *mid, const float *gate_b,
        const float *up_b, bf16 *delta, int n, int parts, float scale) {
    loop_dependency();
    lora_add<true>(mid, blockIdx.z ? up_b : gate_b, delta + blockIdx.z * n, n, 2 * n, 0, parts, scale);
}

// Two disjoint destinations. A block covers 128 columns of either wq_a or wkv.
extern "C" __global__ void tf_dsv41_qkv_add(const float *mid, const float *qb,
        const float *kvb, bf16 *qa, bf16 *kv, float scale) {
    loop_dependency();
    constexpr int parts = D / 256;
    bool key = blockIdx.x >= 1280 / 128;
    int n = key ? 512 : 1280;
    int j = (blockIdx.x - (key ? 1280 / 128 : 0)) * 128 + threadIdx.x;
    __shared__ float z[16];
    reduce_parts(mid, z, key * gridDim.y + blockIdx.y, parts);
    bf16 *base = (key ? kv : qa) + blockIdx.y * n + j;
    *base = corrected(*base, lora_delta(z, key ? kvb : qb, n, j, scale));
}

__device__ bf16 q_rope(bf16 v, int j, const float *cs, const float *sn, const int64_t *pos) {
    constexpr int hd = 512, rd = 64;
    if (j % hd >= hd - rd) {
        float me = __bfloat162float(v), other = __shfl_xor_sync(0xffffffff, me, 1);
        int64_t phase = *pos * (rd / 2) + (j % rd) / 2;
        float x = (j & 1) ? other : me, y = (j & 1) ? me : other;
        float rotated = (j & 1) ? fmaf(x, sn[phase], y * cs[phase])
                                : fmaf(x, cs[phase], -(y * sn[phase]));
        v = __float2bfloat16_rn(rotated);
    }
    return v;
}

// One lane per column; adjacent lanes exchange the rounded corrected q in
// the rotary tail. All loads precede the in-place store for that pair.
extern "C" __global__ void tf_dsv41_q_add_rope(const float *mid, const float *b, bf16 *q,
        const float *cs, const float *sn, const int64_t *pos, float scale) {
    loop_dependency();
    constexpr int n = 16384;
    __shared__ float z[16];
    int r = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    reduce_parts(mid, z, r, 1280 / 256);
    bf16 *base = q + r * n + j;
    bf16 v = corrected(*base, lora_delta(z, b, n, j, scale));
    *base = q_rope(v, j, cs, sn, pos + r);
}

// Four rows consume each rank-16 B panel. Prefill uses the unsplit A
// latent; decode reduces the same five partials as q_add_rope.
extern "C" __global__ void tf_dsv41_q_rows(const float *mid, const float *b, bf16 *q,
        const float *cs, const float *sn, const int64_t *pos, float scale, int rows, int parts) {
    loop_dependency();
    constexpr int tile = 4, n = 16384;
    __shared__ float z[tile][16];
    int first = blockIdx.y * tile, tid = threadIdx.x, j = blockIdx.x * blockDim.x + tid;
    if (tid < tile * 16) {
        int row = first + tid / 16, l = tid % 16;
        float sum = 0;
        if (row < rows) {
            const float *p = mid + row * parts * 16 + l;
            sum = p[0];
            for (int k = 1; k < parts; ++k) sum += p[k * 16];
        }
        z[tid / 16][l] = sum;
    }
    __syncthreads();
    float delta[tile] = {};
    #pragma unroll
    for (int l = 0; l < 16; ++l) {
        float w = b[l * n + j];
        #pragma unroll
        for (int r = 0; r < tile; ++r) delta[r] = fmaf(z[r][l], w, delta[r]);
    }
    #pragma unroll
    for (int r = 0; r < tile; ++r) {
        if (first + r < rows) {
            bf16 *base = q + (first + r) * n + j;
            *base = q_rope(corrected(*base, scale * delta[r]), j, cs, sn, pos + first + r);
        }
    }
}

// One CTA owns a 256-column K panel of wo_b (two independent FWHT tiles).
// Its corrected BF16 register feeds both consumers. The standalone wrapper
// materializes u; the decode chain writes the wo_b A partial in its place.
extern "C" __global__ void tf_dsv41_wo_add_rotate(const float *mid, const float *b,
        bf16 *u, const half *suh, half *xb, float scale, const float *next_a, float *next_mid) {
    loop_dependency();
    constexpr int n = 1024, groups = 4;
    int r = blockIdx.y, g = blockIdx.z, i = threadIdx.x;
    int j = blockIdx.x * 256 + i, col = g * n + j, idx = r * groups * n + col;
    __shared__ float z[16], tile[256], sums[128];
    reduce_parts(mid, z, g * gridDim.y + r, 4096 / 256);
    bf16 v = corrected(u[idx], lora_delta(z, b + g * 16 * n, n, j, scale));
    float raw = __bfloat162float(v);
    if (!next_mid) u[idx] = v;
    tile[i] = raw;
    __syncthreads();
    rotate_panel<false>(tile, suh + col - i, xb + idx - i);
    if (next_mid) {
        int stripe = i / 16, lane = i % 16;
        int part = col / 256;
        if (i < 128) {
            float acc = 0;
            #pragma unroll 8
            for (int k = stripe; k < 256; k += 8)
                acc = fmaf(tile[k], next_a[(part * 256 + k) * 16 + lane], acc);
            sums[i] = acc;
        }
        __syncthreads();
        if (i < 16) {
            float sum = 0;
            #pragma unroll
            for (int s = 0; s < 8; ++s) sum += sums[s * 16 + i];
            next_mid[(r * (groups * n / 256) + part) * 16 + i] = sum;
        }
    }
}

// Refresh the base wo_b input after adding LoRA to the stored BF16 wo_a output.
// BF16 * FP16 is exactly representable in FP32 before the FWHT butterflies.
extern "C" __global__ void tf_dsv41_loop_rotate(const bf16 *u, const half *suh, half *xb) {
    loop_dependency();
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
    loop_dependency();
    int r = blockIdx.y, h = blockIdx.x, j = threadIdx.x;
    if (2 * j >= rd) return;
    bf16 *p = q + (r * gridDim.x + h) * hd + hd - rd + 2 * j;
    int64_t phase = pos[r] * (rd / 2) + j;
    float x = __bfloat162float(p[0]), y = __bfloat162float(p[1]);
    p[0] = __float2bfloat16_rn(fmaf(x, cs[phase], -(y * sn[phase])));
    p[1] = __float2bfloat16_rn(fmaf(x, sn[phase], y * cs[phase]));
}

// WSP op 10. Scale the complete local FFN contribution, including shared LoRA,
// before the ordinary rank gather. Format matches mhc_cuda.GatherFormat.
extern "C" __global__ void tf_dsv41_wsp_gain(void *pm, unsigned n, float gain, unsigned fmt) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (fmt == 0) static_cast<float *>(pm)[i] *= gain;
    else if (fmt == 1) {
        bf16 *p = static_cast<bf16 *>(pm);
        p[i] = __float2bfloat16_rn(__bfloat162float(p[i]) * gain);
    } else {
        __half *p = static_cast<__half *>(pm);
        p[i] = __float2half_rn(__half2float(p[i]) * gain);
    }
}
