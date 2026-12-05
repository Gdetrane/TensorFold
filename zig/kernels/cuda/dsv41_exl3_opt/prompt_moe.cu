// Large-chunk EXL3 kernels. The prompt's slot layout and FWHT rounding are
// shared with experts.cu, including for the shared expert in the last slot.
#include "experts_grouped.cuh"

namespace {

template <typename Pair> struct alignas(8) Four { Pair lo, hi; };

// Each lane owns four adjacent elements of a 128-point butterfly.
__device__ __forceinline__ void rotate_store(float4 input, const half* scale, half* output, int lane) {
    const auto s = *reinterpret_cast<const Four<half2>*>(scale);
    float v[4] = {input.x * __low2float(s.lo), input.y * __high2float(s.lo),
                  input.z * __low2float(s.hi), input.w * __high2float(s.hi)};
    tf_exl3::fwht128(v, lane);
    const half2 lo = __floats2half2_rn(v[0] * tf_exl3::HAD_SCALE, v[1] * tf_exl3::HAD_SCALE);
    const half2 hi = __floats2half2_rn(v[2] * tf_exl3::HAD_SCALE, v[3] * tf_exl3::HAD_SCALE);
    *reinterpret_cast<Four<half2>*>(output) = {lo, hi};
}

} // namespace

// 8 warps cover 1024 columns of a token. Load x once, then use each selected
// expert's own gate/up scales. The two output matrices keep the reference ABI.
extern "C" __global__ __launch_bounds__(256) void dsv41_prompt_rot7(
    const __nv_bfloat16* x, int stride, const int* pick, const half* sg, const half* su,
    half* xg, half* xu, int d) {
    const int row = blockIdx.y, lane = threadIdx.x % 32;
    const int col = 1024 * blockIdx.x + 4 * threadIdx.x;
    const auto b = *reinterpret_cast<const Four<__nv_bfloat162>*>(x + size_t(row) * stride + col);
    const float4 v = make_float4(__low2float(b.lo), __high2float(b.lo), __low2float(b.hi), __high2float(b.hi));
    for (int slot = 0; slot < 7; ++slot) {
        const int p = 7 * row + slot, expert = pick[p];
        if (unsigned(expert) >= 385) continue;
        const size_t sc = size_t(expert) * d + col, out = size_t(p) * d + col;
        rotate_store(v, sg + sc, xg + out, lane);
        rotate_store(v, su + sc, xu + out, lane);
    }
}

namespace {

// Each warp owns 32 output columns of either gate or up for up to 32
// members. The served MMA starts a new FP32 chain every 20 k16 tiles at
// D=5120. Sum four chains in order, then four splits starting from +0.
struct Fragment {
    float v[2][2][2][4];

    __device__ __forceinline__ void add(const Fragment& rhs, bool first) {
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        v[m][n][h][j] = first ? rhs.v[m][n][h][j] : __fadd_rn(v[m][n][h][j], rhs.v[m][n][h][j]);
    }
};

// Ten k16 tiles fit twice in static shared memory. Queue the next 160 input
// columns before computing the current stage. Two stages form one reference chain.
constexpr int stage_tiles = 10;
constexpr int stage_cols = stage_tiles * 16;
constexpr int vectors_per_row = stage_cols / 8;
constexpr int stages_per_chain = 20 / stage_tiles;
constexpr int stage_count = 5120 / stage_cols;

struct alignas(16) Pipeline {
    half a[2][2][32][stage_cols + 8]; // stage, matrix, member, K columns + ldmatrix padding
};
union alignas(16) Tile {
    Pipeline inputs;
    float folded[2][32][128];
};

__device__ __forceinline__ void stage(Pipeline& pipe, int st, const int* rows, int live,
                                      const half* xg, const half* xu) {
    for (int copy = threadIdx.x; copy < live * 16 * 2 * vectors_per_row; copy += 256) {
        const int row = copy / (2 * vectors_per_row), mat = (copy / vectors_per_row) % 2;
        const int col = (copy % vectors_per_row) * 8;
        const int slot = rows[row];
        const half* src = (mat ? xu : xg) + size_t(max(0, slot)) * 5120 + st * stage_cols + col;
        tf_common::cp16z(&pipe.a[st % 2][mat][row][col], src, slot >= 0);
    }
    tf_common::cp_commit();
}

template <int K2, int Unroll>
__device__ __forceinline__ void accumulate(const uint32_t* words, int nt, int tile_n, int first_k, const half a[32][stage_cols + 8],
                                     int live, int lane, Fragment& acc) {
    using namespace tf_exl3x;
    const LaneMap<K2> map(lane);
    constexpr int tw = Fmt<K2>::TW;
#pragma unroll Unroll
    for (int k = 0; k < stage_tiles; ++k) {
        uint32_t av[2][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
            if (m < live)
                qmm_frag::ldmatrix4(av[m], &a[m * 16 + (lane & 15)][16 * k + (lane >> 4) * 8]);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            uint32_t w[Fmt<K2>::LW], b0[2], b1[2];
            load_words<K2>(w, words + (size_t(first_k + k) * nt + tile_n + n) * tw + lane, lane);
            decode_tile<2, K2>(w, map, lane, b0, b1);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                if (m >= live) break;
                mma16816(acc.v[m][n][0], av[m], b0);
                mma16816(acc.v[m][n][1], av[m], b1);
            }
        }
    }
}

// Equal gate/up bit widths keep the checkpoint cases on a CTA-uniform, specialized path.
template <int PairBits>
__device__ __forceinline__ void project_pair(Fragment& total, Tile& storage, const int* rows, int live, const half* xg,
                                             const half* xu, const uint32_t* words, int bits, int tile, int mat,
                                             int lane, int n) {
    stage(storage.inputs, 0, rows, live, xg, xu);
#pragma unroll 1
    for (int split = 0; split < 4; ++split) {
        Fragment sum = {};
#pragma unroll 1
        for (int chain = 0; chain < 4; ++chain) {
            Fragment partial = {};
#pragma unroll 1
            for (int step_id = 0; step_id < stages_per_chain; ++step_id) {
                const int st = (4 * split + chain) * stages_per_chain + step_id;
                tf_common::cp_wait<0>();
                __syncthreads();
                if (st + 1 < stage_count) stage(storage.inputs, st + 1, rows, live, xg, xu);
                if constexpr (PairBits != 0) {
                    accumulate<PairBits, stage_tiles>(words, n / 16, tile, stage_tiles * st, storage.inputs.a[st % 2][mat], live, lane, partial);
                } else {
                    switch (bits) {
#define STEP(B) case B: \
    accumulate<B, 2>(words, n / 16, tile, stage_tiles * st, storage.inputs.a[st % 2][mat], live, lane, partial); \
    break;
                        STEP(2) STEP(3) STEP(4) STEP(5) STEP(6) STEP(7)
                        STEP(8) STEP(9) STEP(10) STEP(11) STEP(12)
#undef STEP
                        default: __trap();
                    }
                }
            }
            sum.add(partial, chain == 0);
        }
        total.add(sum, false);
    }
}

} // namespace

// One CTA owns both 128-column Hadamard blocks for the same members. Their
// folded FP32 values stay in shared memory through SwiGLU and the final FWHT.
extern "C" __global__ __launch_bounds__(256) void dsv41_prompt_gu_act(
    const half* xg, const half* xu, const int64_t* tg, const int64_t* tu, const int* kg, const int* ku,
    const int* ids, const int* count, const int* members, const int* work, int maxm, int n,
    const half* sg, const half* su, const half* sd, half* xd, float limit) {
    const int entry = blockIdx.y, col_block = blockIdx.x, place = work[2 * entry];
    if (place >= *count) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ int rows[32];
    if (threadIdx.x < 32) {
        const int m = work[2 * entry + 1] * 32 + lane;
        const int code = m < maxm ? members[place * maxm + m] : -1;
        rows[lane] = code < 0 ? -1 : (code >> 5) * 7 + (code & 31);
    }
    __syncthreads();
    const int expert = ids[place], mat = warp / 4;
    const auto* words = reinterpret_cast<const uint32_t*>((mat ? tu : tg)[expert]);
    const int bits = (mat ? ku : kg)[expert], tile = col_block * 8 + 2 * (warp % 4);
    const int live = rows[16] >= 0 ? 2 : 1;
    __shared__ Tile storage;
    const int lane_row = lane >> 2, lane_col = lane & 3;
    Fragment total = {};
    const int pair = kg[expert] == ku[expert] ? kg[expert] : 0;
    switch (pair) {
#define PAIR(B) case B: \
            if (live == 1) project_pair<B>(total, storage, rows, 1, xg, xu, words, bits, tile, mat, lane, n); \
            else project_pair<B>(total, storage, rows, 2, xg, xu, words, bits, tile, mat, lane, n); \
            break;
        PAIR(4) PAIR(6) PAIR(8) PAIR(10)
#undef PAIR
        default: project_pair<0>(total, storage, rows, live, xg, xu, words, bits, tile, mat, lane, n);
    }
    __syncthreads(); // repurpose the A staging buffer for the two output tiles
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n16 = 0; n16 < 2; ++n16)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = (tile % 8 + n16) * 16 + h * 8 + 2 * lane_col;
                const float* v = total.v[m][n16][h];
                *reinterpret_cast<float2*>(&storage.folded[mat][m * 16 + lane_row][col]) = make_float2(v[0], v[1]);
                *reinterpret_cast<float2*>(&storage.folded[mat][m * 16 + lane_row + 8][col]) = make_float2(v[2], v[3]);
            }
    __syncthreads();
    const int local = 4 * lane, col = col_block * 128 + local;
    const size_t sc = size_t(expert) * n + col;
    for (int row = warp; row < live * 16; row += 8) {
        const int p = rows[row];
        if (p < 0) break;
        float g[4], u[4], v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // gateup_epilogue sums the single folded split from positive zero.
            g[j] = __fadd_rn(0.f, storage.folded[0][row][local + j]);
            u[j] = __fadd_rn(0.f, storage.folded[1][row][local + j]);
        }
        tf_exl3::fwht128(g, lane);
        tf_exl3::fwht128(u, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float gg = fminf(g[j] * tf_exl3::HAD_SCALE * __half2float(sg[sc + j]), limit);
            const float uu = fminf(fmaxf(u[j] * tf_exl3::HAD_SCALE * __half2float(su[sc + j]), -limit), limit);
            // The served standalone epilogue rounds this product before the
            // first butterfly. Prevent contraction into its add/sub here.
            v[j] = __fmul_rn(gg / (1.f + expf(-gg)) * uu, __half2float(sd[sc + j]));
        }
        tf_exl3::fwht128(v, lane);
        half* dst = xd + size_t(p) * n + col;
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[j] = __float2half_rn(v[j] * tf_exl3::HAD_SCALE);
    }
}
