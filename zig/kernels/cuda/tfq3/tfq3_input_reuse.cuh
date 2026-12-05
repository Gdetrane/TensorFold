#pragma once

// Gate and up consume the same rotated token tile. The first eight warps
// stage it once; all sixteen run the existing packed-weight MMA and K fold.
namespace tfq3_v2 {

__device__ __forceinline__ float4 paired_fwht(const float* row, uint32_t lane) {
    float4 v = make_float4(row[lane], row[lane + 32], row[lane + 64], row[lane + 96]);
    tfq3_fwht128_simd4(v, lane);
    return v;
}

__device__ __forceinline__ float paired_glu(float gate, float up, uint32_t col, float limit, uint32_t mode) {
    const float sign = tfq3_sgn(0x9E3779B9u, col);
    // tfq3_glu rounds both operands to BF16, including the gate formerly parked in BF16.
    return tfq3_glu(gate * sign, up * sign, limit, mode) * tfq3_sgn(0x12345678u, col);
}

// Two 128-column projections share one input stage. For gate/up they are
// different matrices. For down they are adjacent output bands of one matrix.
struct PairedArgs {
    const uint32_t* words;
    const __half* scales;
    const Tfq3Tables* tables;
    const __half* x;
    const uint32_t* pairs;
    void* out;
    uint32_t k, n, slots;
    float limit;
    uint32_t mode;
};

template <uint32_t Bits, int MS, bool Down, bool LaneTables, bool Lookahead = false>
__device__ __forceinline__ void project_pair(const PairedArgs& a, const Tfq3ExpertMeta& em,
                                            Tfq3Tile tile, unsigned char* smem) {
    constexpr uint32_t slab = 16 * 128;
    // The two FP32 epilogue slabs alias the double-buffered FP16 input tiles.
    static_assert(2 * MS * 16 * 64 * sizeof(__half) <= 2 * slab * sizeof(float));
    auto* a_ring = reinterpret_cast<__half*>(smem);
    auto* folded = reinterpret_cast<float*>(smem);
    auto* lut = reinterpret_cast<uint32_t*>(folded + 2 * slab);
    auto* c64 = reinterpret_cast<uint2*>(lut + (LaneTables ? tfq3_lane_lut::centroid_words : 256));
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t matrix = warp / 8;
    const uint32_t band = Down ? 2 * blockIdx.x + matrix : blockIdx.x;
    const uint32_t strip = 8 * band + warp % 8;
    const uint32_t n_bc = a.k / 128;
    if constexpr (LaneTables) {
        // With 256 centroids each lane owns a bank. The 1024-entry table shares
        // each replica between four lanes to keep the same shared-memory footprint.
        // The first K-stage barrier publishes both tables before any lookup.
        constexpr uint32_t copies = tfq3_lane_lut::centroid_copies<Bits>;
        const auto* code = Bits == 2 ? a.tables->lut2_u32 : Bits == 3 ? a.tables->lut3_u32 :
                           Bits == 4 ? a.tables->lut4_u32 : a.tables->lut5_u32;
        const auto* affine = Bits == 2 ? a.tables->c64_2 : Bits == 3 ? a.tables->c64_3 :
                             Bits == 4 ? a.tables->c64_4 : a.tables->c64_5;
        for (uint32_t i = tid; i < tfq3_lane_lut::centroid_words; i += 512) lut[i] = code[i / copies];
        for (uint32_t i = tid; i < tfq3_lane_lut::affine_pairs; i += 512) c64[i] = affine[i / tfq3_lane_lut::affine_copies];
        lut += lane % copies;
        c64 += lane % tfq3_lane_lut::affine_copies;
    } else {
        tfq3t_load<Bits>(a.tables, lut, c64, tid);
    }

    constexpr int n_offsets = LaneTables ? MS : kAChunksPerThread<MS>;
    uint32_t offsets[n_offsets];
#pragma unroll
    for (uint32_t u = 0; u < n_offsets; ++u) {
        if constexpr (LaneTables) {
            // Padded MMA rows have no epilogue. Duplicate a valid row so
            // every lane can issue an aligned copy without zero filling.
            const uint32_t row = min(fragment_row(tid) + u * 16, tile.nb - 1);
            const uint32_t member = tile.p0 + row;
            const uint32_t input_row = Down ? member : a.pairs[member] / a.slots;
            offsets[u] = input_row * a.k + fragment_word(tid) * 2;
        } else {
            const uint32_t idx = tid + 256 * u, row = idx >> 3;
            offsets[u] = 0xffffffffu;
            if (tid < 256 && row < tile.nb) {
                const uint32_t member = tile.p0 + row;
                const uint32_t input_row = Down ? member : a.pairs[member] / a.slots;
                offsets[u] = input_row * a.k + (idx % 8) * 8;
            }
        }
    }
    const uint64_t word_off = Down ? em.down_word_off : (matrix ? em.up_word_off : em.gate_word_off);
    const uint32_t sc_off = Down ? em.down_sc_off : (matrix ? em.up_sc_off : em.gate_sc_off);
    const uint32_t* w = a.words + word_off + uint64_t(strip) * n_bc * (Bits * 2 * 32);
    const __half* sc = a.scales + sc_off + band * n_bc;
    float acc[MS][8];
    kloop_v2<Bits, MS, true, LaneTables, Lookahead>(w, sc, n_bc, lut, c64, offsets, a.x, tid, lane, a_ring, MS * 16, acc);

#pragma unroll 1
    for (uint32_t ms = 0; ms < MS; ++ms) {
        park_ms_v2(acc, ms, warp % 8, lane, folded + matrix * slab);
        __syncthreads();
        if constexpr (Down) {
            for (uint32_t m = warp % 8; m < 16; m += 8) {
                const uint32_t member = 16 * ms + m;
                if (member >= tile.nb) break;
                const float4 v = paired_fwht(folded + matrix * slab + m * 128, lane);
                const uint32_t pair = a.pairs[tile.p0 + member];
                const uint32_t col = band * 128 + lane;
                float* dst = static_cast<float*>(a.out) + uint64_t(pair) * a.n + col;
                dst[0] = v.x * tfq3_sgn(0x9E3779B9u, col);
                dst[32] = v.y * tfq3_sgn(0x9E3779B9u, col + 32);
                dst[64] = v.z * tfq3_sgn(0x9E3779B9u, col + 64);
                dst[96] = v.w * tfq3_sgn(0x9E3779B9u, col + 96);
            }
        } else if (16 * ms + warp < tile.nb) {
            const float* row = folded + warp * 128;
            const float4 g = paired_fwht(row, lane), u = paired_fwht(row + slab, lane);
            const uint32_t col = band * 128 + lane;
            float4 v = make_float4(paired_glu(g.x, u.x, col, a.limit, a.mode),
                                   paired_glu(g.y, u.y, col + 32, a.limit, a.mode),
                                   paired_glu(g.z, u.z, col + 64, a.limit, a.mode),
                                   paired_glu(g.w, u.w, col + 96, a.limit, a.mode));
            tfq3_fwht128_simd4(v, lane);
            __half* dst = static_cast<__half*>(a.out) + uint64_t(tile.p0 + 16 * ms + warp) * a.n + col;
            dst[0] = __float2half(v.x); dst[32] = __float2half(v.y);
            dst[64] = __float2half(v.z); dst[96] = __float2half(v.w);
        }
        __syncthreads();
    }
}

template <uint32_t Bits, bool Down, bool LaneTables, bool Lookahead = false>
__device__ __forceinline__ void pair_rows(const PairedArgs& a, const Tfq3ExpertMeta& em, Tfq3Tile tile, unsigned char* smem) {
    if (tile.nb <= 16) project_pair<Bits, 1, Down, LaneTables, Lookahead>(a, em, tile, smem);
    else if (tile.nb <= 32) project_pair<Bits, 2, Down, LaneTables, Lookahead>(a, em, tile, smem);
    else if (tile.nb <= 48) project_pair<Bits, 3, Down, LaneTables, Lookahead>(a, em, tile, smem);
    else project_pair<Bits, 4, Down, LaneTables, Lookahead>(a, em, tile, smem);
}

template <bool Down, bool LaneTables = false, bool Lookahead = false>
__device__ __forceinline__ void dispatch_pair(const PairedArgs& a, const Tfq3ExpertMeta* metas, const Tfq3Tile* tiles,
                                              const uint32_t* n_tiles) {
    if (blockIdx.y >= *n_tiles) return;
    extern __shared__ __align__(16) unsigned char smem[];
    const Tfq3Tile tile = tiles[blockIdx.y];
    const Tfq3ExpertMeta em = metas[tile.expert];
    const uint32_t bits = Down ? tfq3_down_bits(em) : em.b_bits;
    if (bits == 2) pair_rows<2, Down, LaneTables, Lookahead>(a, em, tile, smem);
    else if (bits == 3) pair_rows<3, Down, LaneTables, Lookahead>(a, em, tile, smem);
    else if constexpr (LaneTables) {
        if (bits == 4) pair_rows<4, Down, true, Lookahead>(a, em, tile, smem);
        else if (bits == 5) pair_rows<5, Down, true, Lookahead>(a, em, tile, smem);
    }
}
} // namespace tfq3_v2

extern "C" __global__ __launch_bounds__(512) void tf_dsv41_tfq3_gp_gu_reuse(
    const uint32_t* words, const __half* scales, const Tfq3ExpertMeta* metas, const Tfq3Tables* tables,
    const __half* x, const uint32_t* pairs, const Tfq3Tile* tiles, const uint32_t* n_tiles, __half* act,
    uint32_t dims, uint32_t inter, uint32_t slots, float limit, uint32_t mode) {
    tfq3_v2::dispatch_pair<false>({words, scales, tables, x, pairs, act, dims, inter, slots, limit, mode}, metas, tiles, n_tiles);
}

extern "C" __global__ __launch_bounds__(512) void tf_dsv41_tfq3_gp_down_reuse(
    const uint32_t* words, const __half* scales, const Tfq3ExpertMeta* metas, const Tfq3Tables* tables,
    const __half* act, const uint32_t* pairs, const Tfq3Tile* tiles, const uint32_t* n_tiles, float* ey,
    uint32_t dims, uint32_t inter, uint32_t slots) {
    tfq3_v2::dispatch_pair<true>({words, scales, tables, act, pairs, ey, inter, dims, slots, 0.f, 0}, metas, tiles, n_tiles);
}

extern "C" __global__ __launch_bounds__(512) void tf_dsv41_tfq3_gp_gu_lane_lut(
    const uint32_t* words, const __half* scales, const Tfq3ExpertMeta* metas, const Tfq3Tables* tables,
    const __half* x, const uint32_t* pairs, const Tfq3Tile* tiles, const uint32_t* n_tiles, __half* act,
    uint32_t dims, uint32_t inter, uint32_t slots, float limit, uint32_t mode) {
    tfq3_v2::dispatch_pair<false, true>({words, scales, tables, x, pairs, act, dims, inter, slots, limit, mode}, metas, tiles, n_tiles);
}

extern "C" __global__ __launch_bounds__(512) void tf_dsv41_tfq3_gp_down_lane_lut(
    const uint32_t* words, const __half* scales, const Tfq3ExpertMeta* metas, const Tfq3Tables* tables,
    const __half* act, const uint32_t* pairs, const Tfq3Tile* tiles, const uint32_t* n_tiles, float* ey,
    uint32_t dims, uint32_t inter, uint32_t slots) {
    tfq3_v2::dispatch_pair<true, true>({words, scales, tables, act, pairs, ey, inter, dims, slots, 0.f, 0}, metas, tiles, n_tiles);
}

extern "C" __global__ __launch_bounds__(512) void tf_dsv41_tfq3_gp_gu_r2(
    const uint32_t* words, const __half* scales, const Tfq3ExpertMeta* metas, const Tfq3Tables* tables,
    const __half* x, const uint32_t* pairs, const Tfq3Tile* tiles, const uint32_t* n_tiles, __half* act,
    uint32_t dims, uint32_t inter, uint32_t slots, float limit, uint32_t mode) {
    tfq3_v2::dispatch_pair<false, true, true>({words, scales, tables, x, pairs, act, dims, inter, slots, limit, mode}, metas, tiles, n_tiles);
}

extern "C" __global__ __launch_bounds__(512) void tf_dsv41_tfq3_gp_down_r2(
    const uint32_t* words, const __half* scales, const Tfq3ExpertMeta* metas, const Tfq3Tables* tables,
    const __half* act, const uint32_t* pairs, const Tfq3Tile* tiles, const uint32_t* n_tiles, float* ey,
    uint32_t dims, uint32_t inter, uint32_t slots) {
    tfq3_v2::dispatch_pair<true, true, true>({words, scales, tables, act, pairs, ey, inter, dims, slots, 0.f, 0}, metas, tiles, n_tiles);
}
