// Exercise the shipped cubins, comparing all down slots against r33b BF16
// and the complete ordered shared combine against a host FP32 FMA oracle.
#include "tfq3_common.cuh"
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(result));
        exit(1);
    }
}
template <class T> struct Array {
    T* p;
    size_t size;
    explicit Array(size_t n) : size(n) { check(cudaMallocManaged(&p, sizeof(T) * n)); }
    ~Array() { check(cudaFree(p)); }
    T& operator[](size_t i) { return p[i]; }
};

static void run(cudaLibrary_t image, unsigned d, unsigned k) {
    const unsigned counts[] = {1, 16, 17, 32, 33, 48, 49, 64, 10};
    const unsigned total = std::accumulate(std::begin(counts), std::end(counts), 0u);
    unsigned slots = 6, stride = slots + 1, rows = total / slots, experts = 3;
    Array<Tfq3ExpertMeta> metas(experts);
    Array<uint4> tiles(std::size(counts));
    Array<unsigned> tile_count(1), pairs(total);
    Array<int> picks(rows * stride);
    Array<uint32_t> words(size_t(d) * k * (2 + 3 + 4) / 32);
    Array<half> scales(size_t(d / 128) * (k / 128) * experts);
    Array<uint8_t> activ(size_t(total) * k);
    Array<float> asc(size_t(total) * (k / 128)), raw(size_t(rows) * d), wts(rows * stride);
    Array<uint8_t> tables(13328);
    Array<__nv_bfloat16> baseline(size_t(total) * d);
    const size_t values = size_t(total) * d, bands = values / 128;
    Array<int8_t> ey(values + bands * 4 + 128);
    float* esc = reinterpret_cast<float*>(ey.p + values);
    Array<float> got(size_t(rows + 1) * d), old(size_t(rows + 1) * d);
    std::mt19937 rng(8241);
    // DirectFp8Tables starts with the 16-byte header, followed by E4M3 pairs.
    uint32_t header[2] = {0x54385046u, 1};
    float alphas[2] = {96.f, 1.f / 96.f};
    memcpy(tables.p, header, 8);
    memcpy(tables.p + 8, alphas, 8);
    auto fp8 = [&]() -> uint8_t { return uint8_t((rng() & 0x80) | (24 + rng() % 64)); };
    for (size_t j = 16; j < tables.size; ++j)
        tables[j] = fp8();
    size_t off = 0;
    for (unsigned e = 0; e < experts; ++e) {
        metas[e] = {};
        metas[e].b_bits = 2;
        metas[e].down_bits = 2 + e;
        metas[e].down_word_off = off;
        metas[e].down_sc_off = e * (d / 128) * (k / 128);
        off += size_t(d) * k * (2 + e) / 32;
    }
    for (size_t j = 0; j < words.size; ++j)
        words[j] = rng();
    for (size_t j = 0; j < scales.size; ++j)
        scales[j] = float(1 + rng() % 8) / 4;
    for (size_t j = 0; j < activ.size; ++j)
        activ[j] = j / k == 0 ? 0 : fp8();
    for (size_t j = 0; j < asc.size; ++j)
        asc[j] = float(1 + rng() % 8) / 8;
    for (size_t j = 0; j < wts.size; ++j)
        wts[j] = float(int(rng() % 33) - 16) / 32;
    for (size_t j = 0; j < raw.size; ++j)
        raw[j] = float(int(rng() % 65) - 32) / 64;
    std::iota(pairs.p, pairs.p + total, 0u);
    std::shuffle(pairs.p, pairs.p + total, rng);
    tile_count[0] = tiles.size;
    unsigned member = 0;
    for (unsigned t = 0; t < tiles.size; ++t) {
        tiles[t] = make_uint4(t % experts, member, counts[t], 0);
        for (unsigned j = 0; j < counts[t]; ++j, ++member) {
            unsigned pair = pairs[member], row = pair / slots, q = pair % slots;
            picks[row * stride + q] = row % 7 == 0 ? -1 : (q == 3 && row % 2 ? int(experts) : int(t % experts));
        }
    }
    std::fill_n(ey.p, ey.size, int8_t(-128));
    for (float* out : {got.p, old.p})
        std::fill_n(out, got.size, -1.2345f);
    auto launch = [&](const char* name, dim3 grid, unsigned threads, unsigned smem, void** args) {
        cudaKernel_t f;
        check(cudaLibraryGetKernel(&f, image, name));
        check(cudaLaunchKernel(f, grid, threads, args, smem, nullptr));
    };
    void* down[] = {&words.p, &scales.p,     &metas.p,    &tables.p, &activ.p, &asc.p, &pairs.p,
                    &tiles.p, &tile_count.p, &baseline.p, &d,        &k,       &slots, &esc};
    launch("tf_dsv41_direct_fp8_gp_down_8k_bf16", dim3(d / 256, tiles.size + 1), 512, 25088, down);
    down[9] = &ey.p;
    launch("tf_dsv41_direct_fp8_gp_down_8k_i8", dim3(d / 256, tiles.size + 1), 512, 25088, down);
    void* join[] = {&baseline.p, &raw.p, &wts.p, &picks.p, &old.p, &d, &slots, &stride, &experts, &esc};
    launch("dsv41_tf_shared_combine_bf16", dim3(d / 1024, rows), 256, 0, join);
    join[0] = &ey.p;
    join[4] = &got.p;
    launch("dsv41_tf_shared_combine_i8", dim3(d / 1024, rows), 256, 0, join);
    check(cudaDeviceSynchronize());
    double max_steps = 0, worst = 0, err = 0, sig = 0;
    unsigned zeros = 0;
    for (size_t b = 0; b < bands; ++b) {
        float peak = 0;
        for (unsigned j = 0; j < 128; ++j)
            peak = std::max(peak, std::abs(float(baseline[128 * b + j])));
        const float sc = std::max(peak * (1.f / 127.f), 0x1p-120f);
        if (!std::isfinite(sc) || esc[b] != sc)
            exit(1);
        zeros += peak == 0;
        for (unsigned j = 0; j < 128; ++j) {
            const size_t at = 128 * b + j;
            const double steps = std::abs(double(ey[at]) * sc - float(baseline[at])) / sc;
            if (!std::isfinite(steps) || steps > 0.50002)
                exit(1);
            max_steps = std::max(max_steps, steps);
        }
    }
    for (size_t j = values + bands * 4; j < ey.size; ++j)
        if (ey[j] != -128)
            exit(1);
    if (!zeros || zeros == bands)
        exit(1);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned band = 0; band < d; band += 128) {
            float h[128];
            std::copy_n(raw.p + size_t(r) * d + band, 128, h);
            for (int step = 1; step < 128; step *= 2)
                for (int g = 0; g < 128; g += 2 * step)
                    for (int j = g; j < g + step; ++j) {
                        float a = h[j], b = h[j + step];
                        h[j] = a + b;
                        h[j + step] = a - b;
                    }
            for (unsigned j = 0; j < 128; ++j) {
                unsigned c = band + j;
                float sum = 0, ref = 0;
                double bound = 0;
                for (unsigned q = 0; q < slots; ++q) {
                    if (unsigned(picks[r * stride + q]) >= experts)
                        continue;
                    size_t at = (size_t(r) * slots + q) * d + c;
                    float w = wts[r * stride + q];
                    sum = std::fma(w, ey[at] * esc[at / 128], sum);
                    ref = std::fma(w, float(baseline[at]), ref);
                    bound += std::abs(w) * esc[at / 128] * 0.50002;
                }
                float sign = (((0x9E3779B9u ^ c) * 2654435761u) >> 31) ? -1.f : 1.f;
                const float sh = sign * h[j] * 0.08838834764831845f;
                sum = std::fma(wts[r * stride + slots], sh, sum);
                ref = std::fma(wts[r * stride + slots], sh, ref);
                const size_t at = size_t(r) * d + c;
                const double diff = std::abs(double(sum) - ref);
                if (!std::isfinite(sum) || !std::isfinite(ref) || got[at] != sum || old[at] != ref ||
                    diff > bound + 2.e-6 * (1 + std::abs(ref)))
                    exit(1);
                worst = std::max(worst, diff);
                err += diff * diff;
                sig += double(ref) * ref;
            }
        }
    for (size_t j = raw.size; j < got.size; ++j)
        if (got[j] != -1.2345f || old[j] != -1.2345f)
            exit(1);
    printf("rows=%u K=%u D=%u tiles=%zu BF16-to-I8 max_steps=%.7f join_max_abs=%.8g rel_l2=%.7f host_mismatch=0 "
           "zero_bands=%u\n",
           rows, k, d, tiles.size, max_steps, worst, sqrt(err / sig), zeros);
}
int main(int argc, char** argv) {
    if (argc < 2)
        return 2;
    cudaLibrary_t image;
    check(cudaLibraryLoadFromFile(&image, argv[1], nullptr, nullptr, 0, nullptr, nullptr, 0));
    run(image, 1024, 256);
    if (argc == 2)
        run(image, 5120, 1152);
    check(cudaLibraryUnload(image));
}
