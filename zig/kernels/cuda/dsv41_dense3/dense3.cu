// TensorFold v1.3.7 dense3/lin2 weight walk on dsv41's served GArgs and fused epilogues.
#include "grouped.cuh"
#include "lanes.cuh"
#include <cooperative_groups.h>

namespace {
using namespace dense3;

// One CTA owns a complete load group. All source words are in shared memory before the
// first store. The uploaded tensor stays at the same address and takes exactly its strips size.
template<int K2>
__device__ __forceinline__ void pack(uint32_t* words) {
    constexpr int n = 4 * K2, count = 32 * gwords<K2>();
    __shared__ uint32_t src[count];
    words += (size_t)blockIdx.x * count;
    for (int i = threadIdx.x; i < count; i += blockDim.x) src[i] = words[i];
    __syncthreads();
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int lane = (i % 128) / 4, w = (i / 128) * 4 + i % 4;
        uint32_t out = 0;
#pragma unroll
        for (int b = 0; b < 32; ++b) {
            const int bit = 32*w + b, tile = bit / n, sb = n*lane + bit % n;
            out |= ((src[tile*n + sb/32] >> (31 - sb%32)) & 1u) << (31-b);
        }
        words[i] = out;
    }
}

// Keep the served split-K indexing, rounding, both folded outputs and discard behavior.
template<int WK, bool Cluster, int Bands = 0, bool Single = false, bool Fold = false, class Acc>
__device__ __forceinline__ void reduce(const GArgs& args, const GLayer& L, const Acc& acc,
                                       int pass, int nb, int split, float* part) {
    extern __shared__ __align__(16) float red[];
    __shared__ int last;
    const int M = args.M, RH = min(M, 8), m0 = 16 * pass, R = min(16, M-m0);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = lane & 3, g = lane >> 2;
    const int N = L.N, NB = N / 128, col0 = 128 * nb, SK = Single ? 1 : L.SK, y_dtype = L.y_dtype;
    const long long ldy = L.ldy;
    const half *svh = L.svh, *bias = L.bias;
    void* y = L.y;
    float* Z = L.Z;
    int* counters = L.counters;
    // the warps' sums, added in warp order, rows 0-7 of the pass and then rows 8-15
    for (int rlo = 0; rlo < R; rlo += 8) {
        const int rn = min(R - rlo, 8);
        __syncthreads();                         // red is reused by every half and pass
        if constexpr (Bands != 0) {
            // MMA rows are output columns; each lane holds two token rows in each n8 half.
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int row = 2 * t + (v & 1);
                    if (row < rn) {
                        float value = acc[0][j][v];
                        if constexpr (Bands >= 2) if (rlo) value = acc[1][j][v];
                        red[(warp * RH + row) * 128 + 16 * j + (v / 2) * 8 + g] = value;
                    }
                }
        } else if (g < RH) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(red + (warp * RH + g) * 128 + col) =
                        rlo ? make_float2(acc[i][h][2], acc[i][h][3]) : make_float2(acc[i][h][0], acc[i][h][1]);
                }
        }
        __syncthreads();

        if (!Cluster && SK == 1) {
            for (int r = warp; r < rn; r += WK) {
                float v[4];
                const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
                if constexpr (Fold) if (split) {
                    const float4 q = *reinterpret_cast<const float4*>(part + (m0 + rlo + r) * 128 + 4 * lane);
                    v[0] = q.x + v[0]; v[1] = q.y + v[1]; v[2] = q.z + v[2]; v[3] = q.w + v[3];
                }
#pragma unroll
                for (int w = 1; w < WK; ++w) {
                    const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + 4 * lane);
                    v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
                }
                if constexpr (Fold) if (!split) {
                    *reinterpret_cast<float4*>(part + (m0 + rlo + r) * 128 + 4 * lane) = make_float4(v[0], v[1], v[2], v[3]);
                    continue;
                }
                finish(v, lane, svh, bias, col0 + 4 * lane);
                if (L.rcos) rope_out(L, v, y_dtype, lane, (size_t)(m0 + rlo + r), col0);
                store4(y, y_dtype, (size_t)(m0 + rlo + r) * ldy + col0 + 4 * lane, v);
                if (L.rsuh) rot_out(L, v, y_dtype, lane, (size_t)(m0 + rlo + r), col0);
            }
        } else {
            for (int idx = threadIdx.x; idx < rn * 32; idx += WK * 32) {
                const int r = idx >> 5, c = 4 * (idx & 31);
                float4 s = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
                for (int w = 1; w < WK; ++w) {
                    const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + c);
                    s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                }
                if constexpr (Cluster)
                    *reinterpret_cast<float4*>(part + (rlo + r) * 128 + c) = s;
                else
                    *reinterpret_cast<float4*>(Z + ((size_t)split * M + m0 + rlo + r) * N + col0 + c) = s;
            }
        }
    }
    if (!Cluster && SK > 1) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) last = atomicAdd(counters + pass * NB + nb, 1) == SK - 1;
        __syncthreads();
        if (last) {
            __threadfence();
            for (int r = warp; r < R; r += WK) {
                const size_t at = ((size_t)m0 + r) * N + col0 + 4 * lane;
                float4 s = __ldcg(reinterpret_cast<const float4*>(Z + at));
                for (int q = 1; q < SK; ++q) {
                    const float4 u = __ldcg(reinterpret_cast<const float4*>(Z + (size_t)q * M * N + at));
                    s.x += u.x; s.y += u.y; s.z += u.z; s.w += u.w;
                }
                float v[4] = {s.x, s.y, s.z, s.w};
                finish(v, lane, svh, bias, col0 + 4 * lane);
                if (L.rcos) rope_out(L, v, y_dtype, lane, (size_t)m0 + r, col0);
                store4(y, y_dtype, ((size_t)m0 + r) * ldy + col0 + 4 * lane, v);
                if (L.rsuh) rot_out(L, v, y_dtype, lane, (size_t)m0 + r, col0);
            }
#if __CUDA_ARCH__ >= 800
            if (args.discard) {
                // the partials of this block's 128 columns (SK splits x R rows x 512 bytes, 128-byte aligned: N
                // and the layers' Z offsets are multiples of 128 floats) are dead once summed, and only this
                // program reads them: their L2 lines are dropped instead of written back to DRAM
                __syncthreads();                         // every warp has read its rows' partials
                for (int i = threadIdx.x; i < SK * R * 4; i += WK * 32) {
                    const int q = i / (R * 4), r = (i >> 2) % R, c = (i & 3) * 32;
                    const float* zl = Z + ((size_t)q * M + m0 + r) * N + col0 + c;
                    asm volatile("discard.global.L2 [%0], 128;" ::"l"(zl) : "memory");
                }
            }
#endif
            if (threadIdx.x == 0) counters[pass * NB + nb] = 0;   // every program of the block has arrived
        }
    }
    if constexpr (!Cluster) __syncthreads();     // clustered passes synchronize before reusing shared memory
}

#if __CUDA_ARCH__ >= 900
template<int WK>
__device__ __forceinline__ void finish_cluster(const GLayer& l, float* part, int rows, int row0, int nb, int split) {
    auto cluster = cooperative_groups::this_cluster();
    const int lane = threadIdx.x % 32, col0 = 128 * nb;
    cluster.sync();
    for (int r = split * WK + int(threadIdx.x / 32); r < rows; r += l.SK * WK) {
        auto* vec = reinterpret_cast<float4*>(part + r * 128) + lane;
        float4 sum = *cluster.map_shared_rank(vec, 0);
        for (int q = 1; q < l.SK; ++q) {
            const float4 v = *cluster.map_shared_rank(vec, q);
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
        float v[4] = {sum.x, sum.y, sum.z, sum.w};
        const size_t row = row0 + r;
        finish(v, lane, l.svh, l.bias, col0 + 4 * lane);
        if (l.rcos) rope_out(l, v, l.y_dtype, lane, row, col0);
        store4(l.y, l.y_dtype, row * l.ldy + col0 + 4 * lane, v);
        if (l.rsuh) rot_out(l, v, l.y_dtype, lane, row, col0);
    }
    cluster.sync(); // peers must finish reading before reuse or CTA exit
}
#endif

template<int K2, int WK, int Tiles, bool Lanes, bool Cluster, bool EF>
__device__ __forceinline__ void project(const GArgs& args) {
    int li = 0;
#pragma unroll
    for (int i = 1; i < GMAX; ++i)
        if (i < args.n && (int)blockIdx.x >= args.l[i].first) li = i;
    const GLayer& l = args.l[li];
    const int nb_count = l.N / 128, block = (int)blockIdx.x - l.first;
    const int nb = Cluster ? block / l.SK : block % nb_count;
    const int split = Cluster ? block % l.SK : block / nb_count;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int steps = l.K / 16 / l.SK / WK, kt0 = (split * WK + warp) * steps;
    const uint32_t* base = l.T + nb * l.stride_nb + kt0 * l.stride_k;
    constexpr int G = Lanes ? group_steps(K2) : 1;
    constexpr int GW = Lanes ? gwords<K2>() : step_regs<K2>();
    const size_t stride = G * l.stride_k;
    if constexpr (Lanes) base += 4 * lane;

    for (int pass = 0; pass*16 < args.M; pass += Tiles) {
        float acc[Tiles][8][2][4] = {};
        const half *x0[Tiles], *x1[Tiles];
#pragma unroll
        for (int u = 0; u < Tiles; ++u) {
            const int r = (pass + u) * 16 + lane / 4;
            x0[u] = l.xh + min(r, args.M - 1) * l.ldx;
            x1[u] = l.xh + min(r + 8, args.M - 1) * l.ldx;
        }
        // Four warps keep three resident CTAs with one register buffer. The wider
        // one-tile CTA can afford a second buffer for the next weight group.
        constexpr bool pipeline = Tiles == 1 && WK == 8;
        uint32_t cur[GW], next[pipeline ? GW : 1];
        if constexpr (pipeline) load_group<EF>(base, cur);
        if constexpr (Tiles == 1 && WK == 4 && !EF)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(base));
        if (pass == 0) pdl_wait(); // only immutable weights can be read ahead of this dependency
#pragma unroll 1
        for (int i = 0; i < steps; i += G) {
            const auto* p = base + (i / G) * stride;
            if constexpr (pipeline) {
                if (i + G < steps) load_group<EF>(p + stride, next);
            } else if constexpr (Lanes) {
                load_group<EF>(p, cur);
            } else {
                load_step<K2, EF>(p, lane, cur);
            }
#pragma unroll
            for (int s = 0; s < G; ++s) {
                uint32_t a[Tiles][4];
#pragma unroll
                for (int u = 0; u < Tiles; ++u)
                    load_a(x0[u], x1[u], kt0 + i + s, lane % 4, a[u]);
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    uint32_t b[2][2][2];
                    if constexpr (Lanes) {
                        pair_frags<K2, CB_MUL1>(cur, s, j, lane, b);
                    } else {
                        bool prev = false;
                        if constexpr (step_shuffled<K2>()) {
                            int word, offset;
                            lane_start<K2>(lane, word, offset);
                            prev = word != lane / (8 / K2);
                        }
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            uint32_t w[lane_words<K2>()];
                            step_lane_words<K2>(cur, j + h, lane, prev, w);
                            decode_lane<K2, CB_MUL1>(w, lane, b[h][0], b[h][1]);
                        }
                    }
#pragma unroll
                    for (int u = 0; u < Tiles; ++u)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            mma16816(acc[u][j+h][0], a[u], b[h][0]);
                            mma16816(acc[u][j+h][1], a[u], b[h][1]);
                        }
                }
            }
            if constexpr (pipeline) if (i + G < steps) {
#pragma unroll
                for (int w = 0; w < GW; ++w) cur[w] = next[w];
            }
        }
        if ((pass + Tiles) * 16 >= args.M) pdl_dependents();
#pragma unroll
        for (int u = 0; u < Tiles; ++u) {
            // Fetch the epilogue pointers after the weight walk. Hoisting them into the
            // four-warp loop costs the third CTA or spills accumulators to local memory.
            int out_layer = li;
            if constexpr (Tiles == 1 && WK == 4)
                asm volatile("mov.b32 %0, %1;" : "=r"(out_layer) : "r"(li) : "memory");
            extern __shared__ __align__(16) float red[];
            float* part = Cluster ? red + (WK * min(args.M, 8) + 16 * u) * 128 : nullptr;
            reduce<WK, Cluster>(args, args.l[out_layer], acc[u], pass + u, nb, split, part);
        }
#if __CUDA_ARCH__ >= 900
        if constexpr (Cluster) {
            extern __shared__ __align__(16) float red[];
            finish_cluster<WK>(l, red + WK * min(args.M, 8) * 128,
                               min(args.M - 16 * pass, 16 * Tiles), 16 * pass, nb, split);
        }
#endif
    }
}
}  // namespace

#define PROJECT(NAME, K, W, T, L, B) \
    extern "C" __global__ void __launch_bounds__(W * 32, B) NAME##_##K##_##W(const __grid_constant__ GArgs args) { \
        project<K, W, T, L, false, false>(args); \
    } \
    extern "C" __global__ void __launch_bounds__(W * 32, B) NAME##_##K##_##W##_ef(const __grid_constant__ GArgs args) { \
        project<K, W, T, L, false, true>(args); \
    }
#define WIDTH(K) \
    PROJECT(lanes, K, 4, 1, true, 3) \
    PROJECT(lanes, K, 8, 1, true, 1) \
    PROJECT(lanes2, K, 4, 2, true, 2) \
    PROJECT(lanes2, K, 8, 2, true, 1) \
    PROJECT(strips2, K, 4, 2, false, 2) \
    PROJECT(strips2, K, 8, 2, false, 1) \
    extern "C" __global__ void pack_##K(uint32_t* words) { pack<K>(words); } \
    extern "C" __global__ void unpack_##K(const uint32_t* words, half* w, int n, int64_t sk, int64_t sn) { \
        dense3::unpack<K, tf_exl3::CB_MUL1>(words, w, n, sk, sn); \
    }
WIDTH(4)
WIDTH(6)
WIDTH(8)
WIDTH(10)
WIDTH(12)
WIDTH(16)

// Other trellis widths in the served grouped cubin keep strips.
#define STRIPS(K) PROJECT(strips2, K, 4, 2, false, 2) PROJECT(strips2, K, 8, 2, false, 1)
STRIPS(2)
STRIPS(3)
STRIPS(5)
STRIPS(7)
STRIPS(14)

// plan() produces split-K only at WK=4. A launch supplies the cluster dimension
// dynamically so the same kernel serves SK=2, 4 and 8.
#if __CUDA_ARCH__ >= 900
#define CLUSTER(NAME, K, T, L, B) \
    extern "C" __global__ void __launch_bounds__(128, B) NAME##_##K(const __grid_constant__ GArgs args) { \
        project<K, 4, T, L, true, false>(args); \
    } \
    extern "C" __global__ void __launch_bounds__(128, B) NAME##_##K##_ef(const __grid_constant__ GArgs args) { \
        project<K, 4, T, L, true, true>(args); \
    }
#define CLUSTER_LANES(K) CLUSTER(lanesc, K, 1, true, 3) CLUSTER(lanes2c, K, 2, true, 2)
#define CLUSTER_STRIPS(K) CLUSTER(stripsc, K, 1, false, 3) CLUSTER(strips2c, K, 2, false, 2)
CLUSTER_LANES(4)
CLUSTER_LANES(6)
CLUSTER_LANES(8)
CLUSTER_LANES(10)
CLUSTER_LANES(12)
CLUSTER_LANES(16)
CLUSTER_STRIPS(2)
CLUSTER_STRIPS(3)
CLUSTER_STRIPS(4)
CLUSTER_STRIPS(5)
CLUSTER_STRIPS(6)
CLUSTER_STRIPS(7)
CLUSTER_STRIPS(8)
CLUSTER_STRIPS(10)
CLUSTER_STRIPS(12)
CLUSTER_STRIPS(14)
CLUSTER_STRIPS(16)
#endif
