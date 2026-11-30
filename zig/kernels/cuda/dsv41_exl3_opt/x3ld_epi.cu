// TensorFold v1.3.7 fused x3ld gate/up and down, with the r23b decode_prep ABI.
#include "x3ld.cu"

namespace dsv41_x3ld_epi {

using dsv41_x3ld::ld_tiles;
using dsv41_x3ld::W;

using tf_exl3::fwht128;
using tf_exl3::HAD_SCALE;

// exl3_experts.zig DecodeEpi. Sharing the launch ABI also preserves graph capture and scratch ownership.
struct Epi {
    const int* pick;
    int E;
    const half *svh_g, *svh_u, *suh_d;
    half* xd;
    float limit;
    int act_mode;
    const half* svh_d;
    float* y;
    const float* wts;
    const float* add;
    float* out;
    int store_y;
    int *cnt, *ready, *ready_cnt;
    const int* epoch;
    int discard;
};
static_assert(sizeof(Epi) == 144 && offsetof(Epi, cnt) == 104);

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// gateup_epilogue_kernel's body for program (p, blk) on one warp (Z read through L2: other CTAs wrote it).
__device__ __forceinline__ void gateup_block(const float* __restrict__ Z, int e, const half* __restrict__ svh_g,
                                             const half* __restrict__ svh_u, const half* __restrict__ suh_d,
                                             half* __restrict__ xd, int p, int blk, int lane, int P, int N, int SK,
                                             float limit, int act_mode) {
    const int n = blk * 128 + 4 * lane;
    float gv[4], uv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sg = 0.f, su = 0.f;
        for (int s = 0; s < SK; ++s) {
            sg += __ldcg(Z + ((size_t)(0 * SK + s) * P + p) * N + n + j);
            su += __ldcg(Z + ((size_t)(1 * SK + s) * P + p) * N + n + j);
        }
        gv[j] = sg;
        uv[j] = su;
    }
    fwht128(gv, lane);
    fwht128(uv, lane);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float act;
        if (act_mode == 0) {
            float gg = fminf(bf16r(gv[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j])), limit);
            float uu =
                fminf(fmaxf(bf16r(uv[j] * HAD_SCALE * __half2float(svh_u[(size_t)e * N + n + j])), -limit), limit);
            act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
        } else {
            float gg = fminf(gv[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j]), limit);
            float uu = fminf(fmaxf(uv[j] * HAD_SCALE * __half2float(svh_u[(size_t)e * N + n + j]), -limit), limit);
            act = gg / (1.f + expf(-gg)) * uu;
        }
        v[j] = act * __half2float(suh_d[(size_t)e * N + n + j]);
    }
    fwht128(v, lane);
    half* o = xd + (size_t)p * N + n;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

// MODE 0 writes rotated gate/up rows. MODE 1 combines fp32 slot outputs.
template <int MODE>
__device__ __forceinline__ void
epi_body(const half* __restrict__ X0, const half* __restrict__ X1, const int64_t* __restrict__ TP0,
         const int64_t* __restrict__ TP1, const int* __restrict__ K2_0, const int* __restrict__ K2_1,
         const dsv41_x3gm::Item& item, const int* __restrict__ members, float* __restrict__ Z, int K, int N, int P,
         int SK, int maxm, int slots, const Epi& a) {
    constexpr int NT = 8;
    const int u = item.place, e = item.expert, split = item.split, mat = item.mat;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int code = item.member;
    if (item.first < 0)
        return;

    __shared__ int rows_sh[16];
    __shared__ int last_sh[16];
    __shared__ __align__(16) float red[W][16][NT * 16];
    if (threadIdx.x < 16)
        rows_sh[threadIdx.x] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;

    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? TP1[e] : TP0[e]);
    const int k2 = mat ? K2_1[e] : K2_0[e];
    const half* X = mat ? X1 : X0;
    const int KT = K >> 4, NTILES = N >> 4;
    const int per_split = KT / SK, per_warp = per_split / W;
    const int kt0 = split * per_split + warp * per_warp;
    const int nt0 = item.column * NT;
    uint32_t* stage = reinterpret_cast<uint32_t*>(&red[warp][0][0]);

    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                acc[i][h][c] = 0.f;

    switch (k2) {
#define DSV41_X3LD_EPI_CASE(K2)                                                                                        \
    case K2:                                                                                                           \
        ld_tiles<K2, NT, 1>(T, NTILES, kt0, per_warp, nt0, X, K, rows_sh, stage, lane, acc);                           \
        break;
        DSV41_X3LD_EPI_CASE(2)
        DSV41_X3LD_EPI_CASE(3)
        DSV41_X3LD_EPI_CASE(4)
        DSV41_X3LD_EPI_CASE(5)
        DSV41_X3LD_EPI_CASE(6)
        DSV41_X3LD_EPI_CASE(7)
        DSV41_X3LD_EPI_CASE(8)
        DSV41_X3LD_EPI_CASE(9)
        DSV41_X3LD_EPI_CASE(10)
#undef DSV41_X3LD_EPI_CASE
    default:
        __trap();
    }

    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            red[warp][g][col] = acc[i][h][0];
            red[warp][g][col + 1] = acc[i][h][1];
            red[warp][g + 8][col] = acc[i][h][2];
            red[warp][g + 8][col + 1] = acc[i][h][3];
        }
    __syncthreads();

    if constexpr (MODE == 0) {
        // ---- Z as ld_kernel stores it ----
        for (int idx = threadIdx.x; idx < 16 * NT * 16; idx += W * 32) {
            const int row = idx / (NT * 16), col = idx % (NT * 16);
            const int r = rows_sh[row];
            if (r < 0)
                continue;
            float s = red[0][row][col];
#pragma unroll
            for (int w = 1; w < W; ++w)
                s += red[w][row][col];
            Z[(((size_t)mat * SK + split) * P + r) * N + nt0 * 16 + col] = s;
        }
        // The final arrival runs the epilogue for every member of this place.
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            // r23b provides one counter per (place, column), shared by this place's live member tiles.
            int live_tiles = 1;
            while (16 * live_tiles < maxm && members[u * maxm + 16 * live_tiles] >= 0)
                ++live_tiles;
            int* tk = a.cnt + (size_t)u * (N / 128) + item.column;
            const int arrivals = 2 * SK * live_tiles;
            const int last = atomicAdd(tk, 1) == arrivals - 1;
            if (last)
                *tk = 0; // every arrival is in: back to zero
            last_sh[0] = last;
        }
        __syncthreads();
        if (!last_sh[0])
            return;
        __threadfence();
        for (int row = warp; row < maxm; row += W) {
            const int member = members[u * maxm + row];
            if (member < 0)
                break;
            const int p = (member >> 5) * slots + (member & 31);
            const int ep = a.pick[p];
            if (ep < 0 || ep >= a.E)
                continue; // gateup_epilogue_kernel's exit
            gateup_block(Z, ep, a.svh_g, a.svh_u, a.suh_d, a.xd, p, item.column, lane, P, N, SK, a.limit, a.act_mode);
        }
    } else {
        // ---- down_combine's per-slot part from the complete Z in shared memory (SK 1) ----
        const int n = item.column * 128 + 4 * lane;
        for (int row = warp; row < 16; row += W) {
            const int p = rows_sh[row];
            if (p < 0)
                continue;
            const int ep = a.pick[p];
            if (ep < 0 || ep >= a.E)
                continue; // never a member (down_combine reads its y)
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float z = red[0][row][4 * lane + j]; // ld_kernel's Z value
#pragma unroll
                for (int w = 1; w < W; ++w)
                    z += red[w][row][4 * lane + j];
                float s = 0.f; // down_combine: the splits from 0.f (SK 1)
                s += z;
                v[j] = s;
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                a.y[(size_t)p * N + n + j] = v[j] * HAD_SCALE * __half2float(a.svh_d[(size_t)ep * N + n + j]);
        }
        // ---- a ticket per (row, block): the arrival of the row's last live slot combines it ----
        __threadfence();
        __syncthreads();
        if (threadIdx.x < 16) {
            int last = 0;
            const int p = rows_sh[threadIdx.x];
            if (p >= 0 && a.pick[p] >= 0 && a.pick[p] < a.E) {
                const int r = p / slots;
                int live = 0;
                for (int q = 0; q < slots; ++q) {
                    const int eq = a.pick[r * slots + q];
                    live += eq >= 0 && eq < a.E;
                }
                int* tk = a.cnt + (size_t)r * (N / 128) + item.column;
                last = atomicAdd(tk, 1) == live - 1;
                if (last)
                    *tk = 0;
            }
            last_sh[threadIdx.x] = last;
        }
        __syncthreads();
        bool fenced = false;

        const int d = item.column * 128 + threadIdx.x; // a column a thread
        for (int i = 0; i < 16; ++i) {
            if (!last_sh[i])
                continue; // CTA-uniform
            if (!fenced) {
                __threadfence();
                fenced = true;
            }
            const int r = rows_sh[i] / slots;
            float acc1 = 0.f;
            for (int q = 0; q < slots; ++q)
                acc1 = fmaf(a.wts[r * slots + q], __ldcg(a.y + ((size_t)r * slots + q) * N + d), acc1);
            a.out[(size_t)r * N + d] = acc1;
        }
    }
}

// Only the split-K tile load and work scheduling change. Keep prep, the four-warp sums,
// the gate/up split sums, activation and slot-order fmaf identical to r23b.
#define DSV41_LD_ARGS                                                                                                  \
    const half *X0, const half *X1, const int64_t *TP0, const int64_t *TP1, const int *K2_0, const int *K2_1,          \
        const int *uids, const int *ucount, const int *members, float *Z, int K, int N, int P, int SK, int maxm,       \
        int slots, const Epi a
#define DSV41_LD_PASS X0, X1, TP0, TP1, K2_0, K2_1, uids, ucount, members, Z, K, N, P, SK, maxm, slots, a

template <int MODE> __device__ __forceinline__ void run(DSV41_LD_ARGS) {
    dsv41_x3ld::pdl_wait(); // #5381: prep or gate/up owns all routing and activation inputs
#if __CUDA_ARCH__ >= 900
    if constexpr (MODE == 0)
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    const int places = *ucount, columns = N / 128;
    const int total = places * columns * ((maxm + 15) / 16) * SK * (MODE == 0 ? 2 : 1);
    int id = blockIdx.x;
    if (id >= total)
        return;
    auto item = dsv41_x3gm::claim(id, places, columns, SK, maxm, uids, members);
    for (;;) {
        id += gridDim.x;
        dsv41_x3gm::Item next;
        if (id < total)
            next = dsv41_x3gm::claim(id, places, columns, SK, maxm, uids, members);
        epi_body<MODE>(X0, X1, TP0, TP1, K2_0, K2_1, item, members, Z, K, N, P, SK, maxm, slots, a);
        if (id >= total)
            break;
        __syncthreads(); // last epilogue reader before the next item reuses the reduction buffer
        item = next;
    }
}
extern "C" __global__ void __launch_bounds__(128, 3) dsv41_x3ld_gu(DSV41_LD_ARGS) { run<0>(DSV41_LD_PASS); }
extern "C" __global__ void __launch_bounds__(128, 3) dsv41_x3ld_down(DSV41_LD_ARGS) { run<1>(DSV41_LD_PASS); }
} // namespace dsv41_x3ld_epi
