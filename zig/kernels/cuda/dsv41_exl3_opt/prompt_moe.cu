// Build an optional full TFQ3 image with the production ABI. The engine includes
// that image in its TP agreement word. All other TFQ3 entries come from the
// normal translation unit with the release build flags.
#if defined(DSV41_TFQ3_SHARED_R31) || defined(DSV41_TFQ3_JOIN_PROBE)
#ifdef DSV41_TFQ3_JOIN_PROBE
#include "../tfq3/tfq3_common.cuh"
#else
#define tf_tfq3_dequant_f16 tf_tfq3_dequant_f16_reference
#define tf_tfq3_shared_glu_fwht tf_tfq3_shared_glu_fwht_reference
#define tf_tfq3_shared_down_fwht tf_tfq3_shared_down_fwht_reference
#include "../dsv41_tfq3.cu"
#undef tf_tfq3_dequant_f16
#undef tf_tfq3_shared_glu_fwht
#undef tf_tfq3_shared_down_fwht
#endif

namespace {
// Four consecutive columns per lane, with the original 1,2,...,64 butterfly
// order. The first two levels stay in registers and global IO is vectorized.
__device__ __forceinline__ void shared_fwht(float (&v)[4], unsigned lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (unsigned m = 1; m < 32; m *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = lane & m ? other - v[j] : v[j] + other;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= 0.08838834764831845f;
}
} // namespace

#ifdef DSV41_TFQ3_JOIN_PROBE
// The unadapted ordered joined path can consume raw cuBLAS down output. The
// caller joins the side stream after GEMM, before this kernel; shared LoRA and
// atomic routed down require their original epilogues. Grid [D/1024, M].
extern "C" __global__ __launch_bounds__(256) void dsv41_tf_shared_combine(
    const float* ey, const float* raw, const float* wts, const int* picks, float* out,
    unsigned d, unsigned routed, unsigned stride, unsigned experts) {
    const unsigned lane = threadIdx.x % 32, row = blockIdx.y, col = blockIdx.x * 1024 + threadIdx.x * 4;
    const size_t at = size_t(row) * d + col;
    const float4 v = *reinterpret_cast<const float4*>(raw + at);
    float shared[4] = {v.x, v.y, v.z, v.w};
    shared_fwht(shared, lane);
    float sum[4] = {};
    for (unsigned q = 0; q < routed; ++q) {
        if (unsigned(picks[row * stride + q]) >= experts) continue;
        const float wt = wts[row * stride + q];
        const float4 y = *reinterpret_cast<const float4*>(ey + (size_t(row) * routed + q) * d + col);
        sum[0] = __fmaf_rn(wt, y.x, sum[0]);
        sum[1] = __fmaf_rn(wt, y.y, sum[1]);
        sum[2] = __fmaf_rn(wt, y.z, sum[2]);
        sum[3] = __fmaf_rn(wt, y.w, sum[3]);
    }
    const float wt = wts[row * stride + routed];
#pragma unroll
    for (int j = 0; j < 4; ++j) sum[j] = __fmaf_rn(wt, shared[j] * tfq3_sgn(0x9E3779B9u, col + j), sum[j]);
    *reinterpret_cast<float4*>(out + at) = make_float4(sum[0], sum[1], sum[2], sum[3]);
}
#else
// The supplied production grid has 72 GU and 120 down CTAs. Replicate the
// 4-bit lookups across banks and derive the four state hashes independently.
extern "C" __global__ __launch_bounds__(256) void tf_tfq3_dequant_f16(
    const uint32_t* words, const half* scales, const Tfq3ExpertMeta* metas, const Tfq3Tables* tables,
    unsigned eid, unsigned proj, half* dst, unsigned dims, unsigned inter) {
    constexpr unsigned copies = tfq3_lane_lut::centroid_copies<4>;
    constexpr unsigned ac = tfq3_lane_lut::affine_copies;
    __shared__ uint32_t lut[1024 * copies];
    __shared__ uint2 affine[64 * ac];
    const auto em = metas[eid];
    const unsigned rb = blockIdx.x;
    const bool up = !proj && rb >= inter / 128;
    const unsigned band = up ? rb - inter / 128 : rb;
    const unsigned k = proj ? inter : dims;
    const unsigned bits = proj ? tfq3_down_bits(em) : em.b_bits;
    words += proj ? em.down_word_off : up ? em.up_word_off : em.gate_word_off;
    scales += proj ? em.down_sc_off : up ? em.up_sc_off : em.gate_sc_off;
    if (bits != 4) {
        // V4's direct stores eliminate the tile scratch argument.
        if (bits == 5) tfq3_v2::dequant_f16_impl<5>(words, scales, tables, dst, band, rb, k, lut, affine, nullptr);
        else if (bits == 3) tfq3_v2::dequant_f16_impl<3>(words, scales, tables, dst, band, rb, k, lut, affine, nullptr);
        else tfq3_v2::dequant_f16_impl<2>(words, scales, tables, dst, band, rb, k, lut, affine, nullptr);
        return;
    }
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    for (unsigned j = tid; j < 1024 * copies; j += 256) lut[j] = tables->lut4_u32[j / copies];
    for (unsigned j = tid; j < 64 * ac; j += 256) affine[j] = tables->c64_4[j / ac];
    __syncthreads();
    const unsigned blocks = k / 128, per = (blocks + gridDim.y - 1) / gridDim.y;
    const unsigned first = blockIdx.y * per, end = min(first + per, blocks);
    if (first >= end) return;
    const auto* strip = words + size_t(band * 8 + warp) * blocks * 256;
    const int2 home = tfq3_frag_home(lane);
    half* target = dst + size_t((rb * 8 + warp) * 16 + home.y) * k + home.x;
    unsigned seed = tfq3_init_st<4>(strip, first, lane);
    for (unsigned bc = first; bc < end; ++bc) {
        uint32_t packed[8];
        tfq3_load_words<4>(strip, bc, lane, packed);
        const half2 scale = __float2half2_rn(__half2float(scales[band * blocks + bc]) * 64.f);
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            half2 a, b, c, d;
            tfq3_decode_mma<4, true>(packed, seed, j, lut + lane % copies, affine + lane % ac, a, b, c, d);
            half* p = target + bc * 128 + j * 16;
            *reinterpret_cast<uint2*>(p) = make_uint2(tfq3_v2::h2u(__hmul2(a, scale)), tfq3_v2::h2u(__hmul2(b, scale)));
            *reinterpret_cast<uint2*>(p + 8 * k) = make_uint2(tfq3_v2::h2u(__hmul2(c, scale)), tfq3_v2::h2u(__hmul2(d, scale)));
        }
        seed = packed[7];
    }
}

extern "C" __global__ __launch_bounds__(256) void tf_tfq3_shared_glu_fwht(
    const float* gu, half* act, unsigned rows, unsigned width, float limit, unsigned mode) {
    const unsigned row = blockIdx.y * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const unsigned col = blockIdx.x * 128 + lane * 4;
    const float* src = gu + size_t(row) * (2 * width) + col;
    const float4 g4 = *reinterpret_cast<const float4*>(src), u4 = *reinterpret_cast<const float4*>(src + width);
    float g[4] = {g4.x, g4.y, g4.z, g4.w}, u[4] = {u4.x, u4.y, u4.z, u4.w};
    shared_fwht(g, lane);
    shared_fwht(u, lane);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sign = tfq3_sgn(0x9E3779B9u, col + j);
        v[j] = tfq3_glu(g[j] * sign, u[j] * sign, limit, mode) * tfq3_sgn(0x12345678u, col + j);
    }
    shared_fwht(v, lane);
    *reinterpret_cast<uint2*>(act + size_t(row) * width + col) =
        make_uint2(tfq3_v2::h2u(__floats2half2_rn(v[0], v[1])), tfq3_v2::h2u(__floats2half2_rn(v[2], v[3])));
}

extern "C" __global__ __launch_bounds__(256) void tf_tfq3_shared_down_fwht(
    const float* input, float* output, unsigned rows, unsigned dims) {
    const unsigned lane = threadIdx.x % 32;
    // The existing grid has ceil(rows/8) complete groups. Issue adjacent
    // column bands from a CTA to improve locality for the 40 MiB down result.
    const unsigned band = (blockIdx.y * gridDim.x + blockIdx.x) * 8 + threadIdx.x / 32;
    const unsigned row = band / gridDim.x;
    if (row >= rows) return;
    const unsigned col = (band % gridDim.x) * 128 + lane * 4;
    const size_t at = size_t(row) * dims + col;
    const float4 src = *reinterpret_cast<const float4*>(input + at);
    float v[4] = {src.x, src.y, src.z, src.w};
    shared_fwht(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= tfq3_sgn(0x9E3779B9u, col + j);
    *reinterpret_cast<float4*>(output + at) = make_float4(v[0], v[1], v[2], v[3]);
}
#endif // DSV41_TFQ3_JOIN_PROBE
#else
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

#ifdef DSV41_PROMPT_MOE_R31
namespace {
__device__ __forceinline__ void activate_tile(const float gate[32][128], const float up[32][128],
        const int* rows, int live, int col_block, int expert, int n, const half* sg, const half* su,
        const half* sd, half* xd, float limit) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int local = 4 * lane, col = col_block * 128 + local;
    const size_t sc = size_t(expert) * n + col;
    for (int row = warp; row < live * 16; row += 8) {
        const int p = rows[row];
        if (p < 0) break;
        float g[4], u[4], v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // gateup_epilogue sums the single folded split from positive zero.
            g[j] = __fadd_rn(0.f, gate[row][local + j]);
            u[j] = __fadd_rn(0.f, up[row][local + j]);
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

// A warp owns all K contributions to a 32-member x 16-column tile. Stage
// one projection at a time so both gate and up fit at two CTAs per SM.
template <int Tiles> struct alignas(16) InputStages {
    half a[2][32][16 * Tiles + 8];
};
struct alignas(16) GuTile {
    float gate[32][128];
    union {
        InputStages<10> input;
        float up[32][128];
    };
};

struct Acc16 {
    float v[2][2][4]; // row tile, n8, MMA register

    __device__ __forceinline__ void add(const Acc16& rhs, bool first) {
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    v[m][h][j] = first ? rhs.v[m][h][j] : __fadd_rn(v[m][h][j], rhs.v[m][h][j]);
    }
};

template <int Tiles, int K>
__device__ __forceinline__ void copy_members(InputStages<Tiles>& inputs, const int* rows, int live,
                                              const half* x, int stage_id) {
    constexpr int vecs = 2 * Tiles;
    for (int i = threadIdx.x; i < live * 16 * vecs; i += 256) {
        const int row = i / vecs, col = 8 * (i % vecs);
        const int slot = rows[row];
        tf_common::cp16z(&inputs.a[stage_id % 2][row][col],
                         x + size_t(max(0, slot)) * K + stage_id * 16 * Tiles + col, slot >= 0);
    }
    tf_common::cp_commit();
}

template <int Tiles>
__device__ __forceinline__ void mma_stage(const half a[32][16 * Tiles + 8], const uint4* fragments,
                                          int first_k, int live, Acc16& acc) {
    using namespace tf_exl3x;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int k = 0; k < Tiles; ++k) {
        const uint4 b = fragments[(first_k + k) * 32 + lane];
        const uint32_t b0[2] = {b.x, b.y}, b1[2] = {b.z, b.w};
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            if (m >= live) break;
            uint32_t av[4];
            qmm_frag::ldmatrix4(av, &a[m * 16 + (lane & 15)][16 * k + (lane >> 4) * 8]);
            mma16816(acc.v[m][0], av, b0);
            mma16816(acc.v[m][1], av, b1);
        }
    }
}

// Down folds four chains in warp order. GU also folds four splits from
// positive zero. Chain lengths match grouped_mma/grouped_rows exactly.
template <int K, int Splits, int Tiles>
__device__ __forceinline__ void project16(InputStages<Tiles>& input, const int* rows, int live,
        const half* x, const uint4* fragments, Acc16& total) {
    constexpr int stages = K / (16 * Tiles);
    static_assert(stages == 8 * Splits);
    copy_members<Tiles, K>(input, rows, live, x, 0);
#pragma unroll 1
    for (int split = 0; split < Splits; ++split) {
        Acc16 sum{};
#pragma unroll 1
        for (int chain = 0; chain < 4; ++chain) {
            Acc16 partial{};
#pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                const int st = split * 8 + chain * 2 + sub;
                tf_common::cp_wait<0>();
                __syncthreads();
                if (st + 1 < stages) copy_members<Tiles, K>(input, rows, live, x, st + 1);
                mma_stage<Tiles>(input.a[st % 2], fragments, st * Tiles, live, partial);
            }
            sum.add(partial, chain == 0);
        }
        total.add(sum, Splits == 1);
    }
}

// MMA registers hold adjacent column pairs in rows g and g+8.
template <bool Scatter>
__device__ __forceinline__ void store16(const Acc16& acc, int live, const int* rows,
                                        float* dest, int stride, int col0) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        if (m >= live) break;
#pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
            const int row = 16 * m + (lane >> 2) + 8 * dy;
            const int out = Scatter ? rows[row] : row;
            if (out < 0) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = col0 + 8 * h + 2 * (lane & 3);
                const float* pair = acc.v[m][h] + 2 * dy;
                *reinterpret_cast<float2*>(dest + size_t(out) * stride + col) = make_float2(pair[0], pair[1]);
            }
        }
    }
}

} // namespace


// Arrange each n16 in K order for vector B-fragment loads. The same decoded
// matrix serves every 32-row group. Borrow z for gate/up, then the retired xg
// for down. The packed checkpoint and the existing scratch allocation are unchanged.
extern "C" __global__ __launch_bounds__(256) void dsv41_prompt_unpack_shared(
    const int64_t* tables, const int* widths, int expert, int k, int n, uint4* fragments) {
    using namespace tf_exl3x;
    const int lane = threadIdx.x & 31, kt = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int nt = blockIdx.y;
    if (kt >= k / 16) return;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(tables[expert]);
    const int tile = kt * (n / 16) + nt;
    uint32_t b0[2], b1[2];
    switch (widths[expert]) {
#define UNPACK(B) case B: { \
        uint32_t w[Fmt<B>::LW]; \
        load_words<B>(w, words + tile * Fmt<B>::TW + lane, lane); \
        decode_tile<2, B>(w, LaneMap<B>(lane), lane, b0, b1); \
        break; }
        UNPACK(2) UNPACK(3) UNPACK(4) UNPACK(5) UNPACK(6) UNPACK(7)
        UNPACK(8) UNPACK(9) UNPACK(10) UNPACK(11) UNPACK(12)
#undef UNPACK
        default: __trap();
    }
    fragments[(nt * (k / 16) + kt) * 32 + lane] = make_uint4(b0[0], b0[1], b1[0], b1[1]);
}

namespace {
__device__ __forceinline__ int shared_rows(const int* members, const int* counts, const int* count,
                                            int expert, int maxm, int slots, int (&rows)[32]) {
    const int first = blockIdx.y * 32;
    const int size = counts[expert];
    if (first >= size) return 0;
    if (threadIdx.x < 32) {
        const int m = first + threadIdx.x;
        const int code = m < size ? members[(*count - 1) * maxm + m] : -1;
        rows[threadIdx.x] = code < 0 ? -1 : (code >> 5) * slots + (code & 31);
    }
    __syncthreads();
    return first + 16 < size ? 2 : 1;
}
}

extern "C" __global__ __launch_bounds__(256, 2) void dsv41_prompt_shared_gu(
    const half* xg, const half* xu, const uint4* gate, const uint4* up, const int* members,
    const int* counts, const int* count, int expert, int maxm, int slots, int n,
    const half* sg, const half* su, const half* sd, half* xd, float limit) {
    __shared__ int rows[32];
    const int live = shared_rows(members, counts, count, expert, maxm, slots, rows);
    if (!live) return;
    __shared__ GuTile storage;
    const int warp = threadIdx.x >> 5, tile = blockIdx.x * 8 + warp;
#pragma unroll 1
    for (int mat = 0; mat < 2; ++mat) {
        Acc16 acc{};
        project16<5120, 4>(storage.input, rows, live, mat ? xu : xg,
                          (mat ? up : gate) + tile * (5120 / 16) * 32, acc);
        __syncthreads();
        store16<false>(acc, live, rows, mat ? &storage.up[0][0] : &storage.gate[0][0], 128, warp * 16);
    }
    __syncthreads();
    activate_tile(storage.gate, storage.up, rows, live, blockIdx.x, expert, n, sg, su, sd, xd, limit);
}

extern "C" __global__ __launch_bounds__(256, 2) void dsv41_prompt_shared_down(
    const half* x, const uint4* fragments, const int* members, const int* counts, const int* count,
    int expert, int maxm, int slots, float* z) {
    __shared__ int rows[32];
    const int live = shared_rows(members, counts, count, expert, maxm, slots, rows);
    if (!live) return;
    const int tile = blockIdx.x * 8 + (threadIdx.x >> 5);
    __shared__ InputStages<9> input;
    Acc16 acc{};
    project16<1152, 1>(input, rows, live, x, fragments + tile * (1152 / 16) * 32, acc);
    store16<true>(acc, live, rows, z, 5120, tile * 16);
}

// Chunk-local counts let each expert skip empty chunks while assembling its
// member list in token order. Histogram scratch aliases z before projection.
extern "C" __global__ __launch_bounds__(256) void dsv41_prompt_counts385(
    const int* pick, int pairs, int* hist) {
    __shared__ int counts[385];
    for (int e = threadIdx.x; e < 385; e += 256) counts[e] = 0;
    __syncthreads();
    const int p = blockIdx.x * 256 + threadIdx.x;
    if (p < pairs) {
        const int e = pick[p];
        if (unsigned(e) < 385) atomicAdd(counts + e, 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 385; e += 256) hist[blockIdx.x * 385 + e] = counts[e];
}

// At most 56 chunks for 2048 tokens and seven slots. Expert ID is its own
// place. work_list_kernel skips entries with zero count.
extern "C" __global__ __launch_bounds__(256) void dsv41_prompt_places385(
    const int* pick, int pairs, const int* hist, int* counts, int* ids, int* count,
    int* members, int maxm) {
    const int e = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int chunks = (pairs + 255) / 256;
    __shared__ int prefix[65], warp_tot[2];
    if (tid < 64) {
        const int n = tid < chunks ? hist[tid * 385 + e] : 0;
        int s = n;
#pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            const int a = __shfl_up_sync(0xffffffffu, s, step);
            if (lane >= step) s += a;
        }
        prefix[tid] = s - n;
        if (lane == 31) warp_tot[warp] = s;
    }
    __syncthreads();
    if (tid >= 32 && tid < 64) prefix[tid] += warp_tot[0];
    if (!tid) {
        prefix[64] = warp_tot[0] + warp_tot[1];
        counts[e] = prefix[64];
        ids[e] = e;
        if (!e) *count = 385;
    }
    __syncthreads();
    int* out = members + e * maxm;
    for (int chunk = warp; chunk < chunks; chunk += 8) {
        int base = prefix[chunk];
        if (base == prefix[chunk + 1]) continue;
        for (int j = 0; j < 256; j += 32) {
            const int p = chunk * 256 + j + lane;
            const bool hit = p < pairs && pick[p] == e;
            const unsigned mask = __ballot_sync(0xffffffffu, hit);
            const int index = base + __popc(mask & ((1u << lane) - 1));
            if (hit && index < maxm) out[index] = (p / 7) * 32 + (p % 7);
            base += __popc(mask);
        }
    }
    // Both 32- and 64-member work lists read at most this final padded group.
    const int used = prefix[64];
    if (tid < ((-used) & 63) && used + tid < maxm) out[used + tid] = -1;
}

extern "C" __global__ __launch_bounds__(256) void dsv41_prompt_ordered_sum(
    const float* z, const int* pick, const half* scale, const float* wts, float* out, int d, int slots, int experts) {
    const int lane = threadIdx.x & 31, row = blockIdx.y;
    const int col = blockIdx.x * 1024 + threadIdx.x * 4;
    float sum[4] = {};
    for (int q = 0; q < slots; ++q) {
        const int p = row * slots + q, e = pick[p];
        float v[4] = {};
        if (unsigned(e) < unsigned(experts)) {
            const float4 b = *reinterpret_cast<const float4*>(z + size_t(p) * d + col);
            v[0] = __fadd_rn(0.f, b.x); v[1] = __fadd_rn(0.f, b.y);
            v[2] = __fadd_rn(0.f, b.z); v[3] = __fadd_rn(0.f, b.w);
            tf_exl3::fwht128(v, lane);
            const auto s = *reinterpret_cast<const Four<half2>*>(scale + size_t(e) * d + col);
            v[0] *= tf_exl3::HAD_SCALE; v[0] *= __low2float(s.lo);
            v[1] *= tf_exl3::HAD_SCALE; v[1] *= __high2float(s.lo);
            v[2] *= tf_exl3::HAD_SCALE; v[2] *= __low2float(s.hi);
            v[3] *= tf_exl3::HAD_SCALE; v[3] *= __high2float(s.hi);
        }
        const float w = wts[p];
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] = fmaf(w, v[j], sum[j]);
    }
    *reinterpret_cast<float4*>(out + size_t(row) * d + col) = make_float4(sum[0], sum[1], sum[2], sum[3]);
}
#endif

#endif // TFQ3 or EXL3 image
