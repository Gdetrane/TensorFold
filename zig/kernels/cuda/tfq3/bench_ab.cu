// Standalone A/B of two unified TFQ3 images on one device, with identical packed inputs.
// Build each revision of ../dsv41_tfq3.cu with nvcc -O3 --use_fast_math -std=c++17 -arch=sm_75 --fatbin.
// nvcc -O3 -std=c++17 -arch=sm_75 bench_ab.cu -lcuda -o bench_ab
// ./bench_ab v2.fatbin v3.fatbin pw_v3_tables.bin 5120 1152 2 3 48 grouped 64,128,256,512 64
// Timed CSV columns: D,I,GU bits,down bits,routed experts,path,rows,compared bytes,samples,v2 ms,v3 ms.
// Use exports with zero samples for the other kernels: D,I,GU bits,down bits,rows,symbol,compared bytes.
#include "tfq3_common.cuh"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(e));
        exit(1);
    }
}
static void check(CUresult e) {
    if (e != CUDA_SUCCESS) {
        const char *msg;
        cuGetErrorString(e, &msg);
        fprintf(stderr, "%s\n", msg);
        exit(1);
    }
}

struct Buffer {
    void *ptr;
    size_t bytes;
    explicit Buffer(size_t size) : bytes(size) { check(cudaMalloc(&ptr, size)); }
    Buffer(const Buffer &) = delete;
    ~Buffer() { check(cudaFree(ptr)); }
    void fill(int byte) const { check(cudaMemset(ptr, byte, bytes)); }
    void upload(const void *data) const { check(cudaMemcpy(ptr, data, bytes, cudaMemcpyHostToDevice)); }
    std::vector<unsigned char> read() const {
        std::vector<unsigned char> data(bytes);
        check(cudaMemcpy(data.data(), ptr, bytes, cudaMemcpyDeviceToHost));
        return data;
    }
};

struct Image {
    CUmodule module;
    std::map<std::string, CUfunction> kernels;
    explicit Image(const char *path) { check(cuModuleLoad(&module, path)); }
    ~Image() { check(cuModuleUnload(module)); }
    template <class... Args>
    void launch(const std::string &name, dim3 grid, unsigned threads, unsigned smem, Args... args) {
        auto it = kernels.find(name);
        if (it == kernels.end()) {
            CUfunction f;
            check(cuModuleGetFunction(&f, module, name.c_str()));
            it = kernels.emplace(name, f).first;
        }
        void *params[] = {static_cast<void *>(&args)...};
        check(cuLaunchKernel(it->second, grid.x, grid.y, grid.z, threads, 1, 1, smem, nullptr, params, nullptr));
    }
};

__global__ void flush_l2(uint32_t *buf, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        buf[i] = static_cast<uint32_t>(i);
}

static size_t word_count(unsigned d, unsigned inter, unsigned bits) { return size_t(d) * inter * bits / 32; }

struct Layer {
    unsigned d, inter, gu, dn, experts;
    Buffer tables, metas, words, scales;
    Layer(const char *table_path, unsigned d, unsigned inter, unsigned gu, unsigned dn, unsigned experts)
        : d(d), inter(inter), gu(gu), dn(dn), experts(experts), tables(16384),
          metas((experts + 1) * sizeof(Tfq3ExpertMeta)),
          words(4 * (experts * word_count(d, inter, 2 * gu + dn) + word_count(d, inter, 12))),
          scales((experts + 1) * 3 * (d / 128) * (inter / 128) * sizeof(__half)) {
        std::vector<char> table(tables.bytes);
        if (!std::ifstream(table_path, std::ios::binary).read(table.data(), table.size())) {
            fprintf(stderr, "cannot read PWV3 codebook\n");
            exit(1);
        }
        tables.upload(table.data());
        std::mt19937 rng(314159);
        std::vector<uint32_t> packed(words.bytes / 4);
        for (auto &v : packed)
            v = rng();
        words.upload(packed.data());
        std::vector<__half> scale(scales.bytes / 2);
        for (auto &v : scale)
            v = __float2half((1.f + (rng() % 127) / 128.f) / 128.f);
        scales.upload(scale.data());
        std::vector<Tfq3ExpertMeta> meta(experts + 1);
        size_t off = 0;
        unsigned sc = 0, blocks = (d / 128) * (inter / 128);
        for (unsigned e = 0; e <= experts; ++e) {
            auto &m = meta[e];
            m.b_bits = e == experts ? 4 : gu;
            unsigned down_bits = e == experts ? 4 : dn;
            m.down_bits = down_bits == m.b_bits ? 0 : down_bits;
            m.gate_word_off = off;
            off += word_count(d, inter, m.b_bits);
            m.up_word_off = off;
            off += word_count(d, inter, m.b_bits);
            m.down_word_off = off;
            off += word_count(d, inter, down_bits);
            m.gate_sc_off = sc;
            sc += blocks;
            m.up_sc_off = sc;
            sc += blocks;
            m.down_sc_off = sc;
            sc += blocks;
        }
        metas.upload(meta.data());
    }
};

static float median(std::vector<float> samples) {
    std::sort(samples.begin(), samples.end());
    return (samples[(samples.size() - 1) / 2] + samples[samples.size() / 2]) * 0.5f;
}

static void run_case(Image (&images)[2], Layer &l, Buffer &flush, const std::string &path, unsigned rows, int samples,
                     std::ofstream &pairs_csv) {
    const bool fused = path == "fused", dw = fused || path == "decode", generic = path == "generic";
    const unsigned d = l.d, inter = l.inter, k = 6, stride = 7, slots = fused ? stride : k;
    const unsigned places = std::min(rows * slots, l.experts + unsigned(fused)), member_stride = rows * slots;
    const unsigned ngu = places * (inter / 128), ndn = rows * (d / 128);
    const unsigned tiles = l.experts + (rows * k) / 64;
    Buffer x(rows * d * 2), xr(x.bytes), act(rows * slots * inter * 2), raw(act.bytes * 4);
    Buffer ey(rows * k * d * 4), shared(rows * d * 4), out(shared.bytes);
    Buffer picks(rows * stride * 4), weights(picks.bytes), pe(places * 4), pc(pe.bytes);
    Buffer pm(places * member_stride * 4), np(4), needs(rows * 4), rg(ngu * 4), rd(ndn * 4);
    Buffer pairs(rows * k * 4), offsets((l.experts + 1) * 4), tile(tiles * 16), nt(4);

    std::mt19937 rng(271828 + rows);
    std::vector<__nv_bfloat16> input(rows * d);
    for (auto &v : input)
        v = __float2bfloat16((int(rng() % 2001) - 1000) / 1024.f);
    x.upload(input.data());
    std::vector<float> shared_input(rows * d), wt(rows * stride);
    for (auto &v : shared_input)
        v = (int(rng() % 2001) - 1000) / 1024.f;
    shared.upload(shared_input.data());
    std::vector<int> pk(rows * stride, -1), order(l.experts);
    for (unsigned e = 0; e < l.experts; ++e)
        order[e] = e;
    for (unsigned row = 0; row < rows; ++row) {
        std::shuffle(order.begin(), order.end(), rng);
        for (unsigned q = 0; q < k; ++q)
            pk[row * stride + q] = order[q];
        for (unsigned q = 0; q < stride; ++q)
            wt[row * stride + q] = (1 + rng() % 127) / 512.f;
    }
    picks.upload(pk.data());
    weights.upload(wt.data());
    const auto gb = std::to_string(l.gu), db = std::to_string(l.dn);
    auto launch = [&](Image &img) {
        if (dw) {
            const dim3 prep(1 + (rows * (d / 128) + 7) / 8), gu(places, inter / 128 * 8);
            const dim3 dn(std::max(places, rows), d / 128);
            if (fused) {
                img.launch("tf_tfq3d_prep_v3", prep, 256, 0, x.ptr, d, xr.ptr, d, picks.ptr, rows, k, stride, l.experts,
                           1u, member_stride, pe.ptr, pc.ptr, pm.ptr, np.ptr, needs.ptr, rg.ptr, ngu, rd.ptr, ndn);
                img.launch("tf_tfq3d_gu_fused", gu, 256, 0, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr,
                           xr.ptr, pe.ptr, pc.ptr, pm.ptr, np.ptr, member_stride, slots, raw.ptr, act.ptr, rg.ptr, d,
                           inter, 10.f, 0u);
                img.launch("tf_tfq3d_down_k1_fused", dn, 256, 0, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr,
                           act.ptr, pe.ptr, pc.ptr, pm.ptr, np.ptr, member_stride, k, slots, 1u, ey.ptr, d, inter,
                           picks.ptr, weights.ptr, stride, l.experts, shared.ptr, out.ptr, rd.ptr, rows, needs.ptr, 1u);
            } else {
                img.launch("tf_tfq3d_prep_v2", prep, 256, 0, x.ptr, d, xr.ptr, d, picks.ptr, rows, k, stride, l.experts,
                           member_stride, pe.ptr, pc.ptr, pm.ptr, np.ptr, needs.ptr, rg.ptr, ngu, rd.ptr, ndn);
                img.launch("tf_tfq3d_gu_b" + gb, gu, 256, 0, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr,
                           xr.ptr, pe.ptr, pc.ptr, pm.ptr, np.ptr, member_stride, k, raw.ptr, act.ptr, rg.ptr, d, inter,
                           10.f, 0u);
                img.launch("tf_tfq3d_down_k1_b" + db, dn, 256, 0, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr,
                           act.ptr, pe.ptr, pc.ptr, pm.ptr, np.ptr, member_stride, k, ey.ptr, d, inter, picks.ptr,
                           weights.ptr, stride, l.experts, shared.ptr, out.ptr, rd.ptr, rows, needs.ptr, 1u);
            }
        } else {
            img.launch("tf_tfq3_fwht_x", dim3(d / 128, rows), 32, 0, x.ptr, xr.ptr, d, d);
            img.launch("tf_tfq3g_group", 1, 1024, 0, picks.ptr, rows, k, stride, l.experts, 64u, pairs.ptr, offsets.ptr,
                       tile.ptr, nt.ptr);
            img.launch("tf_dsv41_tfq3_gp_gu_" + (generic ? "v2" : "b" + gb), dim3(inter / 128, tiles), 256,
                       generic ? 45568 : 42496, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr, xr.ptr, pairs.ptr,
                       tile.ptr, nt.ptr, act.ptr, d, inter, k, 10.f, 0u);
            img.launch("tf_dsv41_tfq3_gp_down_" + (generic ? "v2" : "b" + db), dim3(d / 128, tiles), 256,
                       generic ? 29184 : 26112, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr, act.ptr,
                       pairs.ptr, tile.ptr, nt.ptr, ey.ptr, d, inter, k, k, 1u);
            img.launch("tf_dsv41_tfq3_combine", dim3((d + 255) / 256, rows), 256, 0, ey.ptr, shared.ptr, weights.ptr,
                       picks.ptr, out.ptr, d, k, stride, l.experts);
        }
    };

    // Poison every intermediate independently of its peer image to detect unwritten output.
    std::vector<const Buffer *> outputs = {&xr, &act, &ey, &out};
    if (dw)
        outputs.push_back(&raw);
    if (fused)
        outputs.push_back(&shared);
    std::vector<std::vector<unsigned char>> reference;
    size_t compared = 0;
    for (int i = 0; i < 2; ++i) {
        for (auto buf : outputs)
            buf->fill(i ? 0xff : 0x7f);
        launch(images[i]);
        for (size_t b = 0; b < outputs.size(); ++b) {
            auto data = outputs[b]->read();
            if (!dw && outputs[b] == &act) {
                // Grouping uses atomics. Compare expert-major activations in original (row, slot) order.
                auto order = pairs.read();
                auto sorted = data;
                std::vector<bool> seen(rows * k);
                for (size_t pair = 0; pair < size_t(rows) * k; ++pair) {
                    uint32_t original;
                    memcpy(&original, order.data() + pair * 4, 4);
                    if (original >= rows * k || seen[original]) {
                        fprintf(stderr, "invalid pair index\n");
                        exit(2);
                    }
                    seen[original] = true;
                    memcpy(sorted.data() + size_t(original) * inter * 2, data.data() + pair * inter * 2, inter * 2);
                }
                data.swap(sorted);
            }
            if (!i) {
                reference.push_back(std::move(data));
            } else {
                auto mismatch = std::mismatch(data.begin(), data.end(), reference[b].begin());
                if (mismatch.first != data.end()) {
                    fprintf(stderr, "%s M=%u buffer=%zu differs at byte %zu\n", path.c_str(), rows, b,
                            size_t(mismatch.first - data.begin()));
                    exit(2);
                }
                compared += data.size();
            }
        }
    }
    auto values = out.read();
    bool nonzero = false;
    for (size_t j = 0; j < values.size(); j += 4) {
        float v;
        memcpy(&v, values.data() + j, 4);
        if (!std::isfinite(v)) {
            fprintf(stderr, "nonfinite output\n");
            exit(2);
        }
        nonzero |= v != 0.f;
    }
    if (!nonzero) {
        fprintf(stderr, "empty output\n");
        exit(2);
    }
    float med[2]{};
    if (samples) {
        std::vector<float> ms[2];
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        // Bring the desktop GPU out of its idle clock state before collecting either image.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
        do {
            launch(images[0]);
            launch(images[1]);
            check(cudaDeviceSynchronize());
        } while (std::chrono::steady_clock::now() < deadline);
        for (int s = -8; s < samples; ++s) {
            for (int pair = 0; pair < 2; ++pair) {
                int i = (s & 1) ^ pair;
                flush_l2<<<256, 256>>>(static_cast<uint32_t *>(flush.ptr), flush.bytes / 4);
                check(cudaEventRecord(start));
                launch(images[i]);
                check(cudaEventRecord(end));
                check(cudaEventSynchronize(end));
                float elapsed;
                check(cudaEventElapsedTime(&elapsed, start, end));
                if (s >= 0)
                    ms[i].push_back(elapsed);
            }
        }
        if (pairs_csv.is_open()) {
            for (int i = 0; i < samples; ++i)
                pairs_csv << d << ',' << inter << ',' << l.gu << ',' << l.dn << ',' << l.experts << ',' << path << ','
                          << rows << ',' << i << ',' << ms[0][i] << ',' << ms[1][i] << '\n';
            if (!pairs_csv) {
                fprintf(stderr, "writing paired samples failed\n");
                exit(1);
            }
        }
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        for (int i = 0; i < 2; ++i)
            med[i] = median(ms[i]);
    }
    printf("%u,%u,%u,%u,%u,%s,%u,%zu,%d,%.6f,%.6f\n", d, inter, l.gu, l.dn, l.experts, path.c_str(), rows, compared,
           samples, med[0], med[1]);
    fflush(stdout);
}

// Compare each remaining unified-image export, including the legacy grouped and dense entry points.
// Each CSV row identifies the export and the number of bytes compared.
static void check_exports(Image (&images)[2], Layer &l, unsigned r, bool first) {
    const auto d = l.d, inter = l.inter, gu = l.gu, dn = l.dn;
    auto compare = [&](const std::string &name, unsigned rows, Buffer &out, auto fn) {
        out.fill(0x7f);
        fn(images[0], name);
        auto ref = out.read();
        out.fill(0xff);
        fn(images[1], name);
        auto result = out.read();
        if (result != ref) {
            fprintf(stderr, "%s M=%u mismatch\n", name.c_str(), rows);
            exit(2);
        }
        printf("%u,%u,%u,%u,%u,%s,%zu\n", d, inter, gu, dn, rows, name.c_str(), out.bytes);
    };
    if (first) {
        for (unsigned proj = 0; proj < 2; ++proj) {
            Buffer out(size_t(d) * inter * (proj ? 2 : 4));
            compare("tf_tfq3_dequant_f16", 0, out, [&](Image &im, const std::string &n) {
                im.launch(n, dim3((proj ? d : 2 * inter) / 128, 4), 256, 0, l.words.ptr, l.scales.ptr, l.metas.ptr,
                          l.tables.ptr, 0u, proj, out.ptr, d, inter);
            });
        }
    }
    Buffer xr(size_t(r) * d * 2), act(size_t(r) * inter * 2), ey(size_t(r) * d * 4), dense(size_t(r) * inter * 4);
    Buffer split(dense.bytes * 8), incoming(size_t(r) * 2 * inter * 4), picks(r * 4), pairs(r * 4),
        tiles(((r + 47) / 48) * 16), count(4);
    std::mt19937 rng(42 + r);
    std::vector<__half> x(r * d);
    for (auto &v : x)
        v = __float2half((int(rng() % 2049) - 1024) / 1024.f);
    xr.upload(x.data());
    std::vector<float> in(r * 2 * inter);
    for (auto &v : in)
        v = (int(rng() % 2049) - 1024) / 1024.f;
    incoming.upload(in.data());
    unsigned nt = (r + 47) / 48;
    count.upload(&nt);
    std::vector<uint4> tile(nt);
    for (unsigned i = 0; i < nt; ++i)
        tile[i] = make_uint4(0, 48 * i, std::min(48u, r - 48 * i), 0);
    tiles.upload(tile.data());
    std::vector<unsigned> ids(r);
    for (unsigned i = 0; i < r; ++i)
        ids[i] = i;
    pairs.upload(ids.data());
    picks.fill(0);
    compare("tf_tfq3_wmma_sk8_" + std::to_string(gu) + "b", r, split, [&](Image &im, const std::string &n) {
        im.launch(n, dim3(inter / 64, 8, (r + 15) / 16), 128, 0, l.words.ptr, l.scales.ptr, l.tables.ptr, xr.ptr,
                  split.ptr, r, inter, d);
    });
    compare("tf_tfq3_fwht_y", r, dense, [&](Image &im, const std::string &n) {
        im.launch(n, dim3(inter / 128, r), 32, 0, split.ptr, dense.ptr, r, inter, inter, 0u, 0u, 8u, 1u);
    });
    for (unsigned tile_rows : {16u, 64u}) {
        std::string stem = tile_rows == 16 ? "tf_tfq3_wmma_fused_" : "tf_tfq3_wmma_prefill64_";
        compare(stem + std::to_string(gu) + "b", r, dense, [&](Image &im, const std::string &n) {
            im.launch(n, dim3(inter / 128, (r + tile_rows - 1) / tile_rows), 256, 0, l.words.ptr, l.scales.ptr,
                      l.tables.ptr, xr.ptr, dense.ptr, r, d, inter, 0u, 0u, 1u);
        });
    }
    compare("tf_tfq3_shared_glu_fwht", r, act, [&](Image &im, const std::string &n) {
        im.launch(n, dim3(inter / 128, (r + 7) / 8), 256, 0, incoming.ptr, act.ptr, r, inter, 10.f, 0u);
    });
    compare("tf_tfq3_shared_down_fwht", r, dense, [&](Image &im, const std::string &n) {
        im.launch(n, dim3(inter / 128, (r + 7) / 8), 256, 0, incoming.ptr, dense.ptr, r, inter);
    });
    compare("tf_tfq3_moe_gu_swiglu", r, act, [&](Image &im, const std::string &n) {
        im.launch(n, dim3(inter / 128, r), 256, 0, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr, xr.ptr,
                  picks.ptr, act.ptr, d, inter, l.experts, 1u, 1u, 10.f, 0u);
    });
    compare("tf_tfq3_moe_down", r, ey, [&](Image &im, const std::string &n) {
        im.launch(n, dim3(d / 128, r), 256, 0, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr, act.ptr, picks.ptr,
                  ey.ptr, d, inter, l.experts, 1u, 1u, 1u, 1u);
    });
    compare("tf_dsv41_tfq3_gp_gu", r, act, [&](Image &im, const std::string &n) {
        im.launch(n, dim3(inter / 128, nt), 256, 49152, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr, xr.ptr,
                  pairs.ptr, tiles.ptr, count.ptr, act.ptr, d, inter, 1u, 10.f, 0u);
    });
    compare("tf_dsv41_tfq3_gp_down", r, ey, [&](Image &im, const std::string &n) {
        im.launch(n, dim3(d / 128, nt), 256, 36864, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr, act.ptr,
                  pairs.ptr, tiles.ptr, count.ptr, ey.ptr, d, inter, 1u, 1u, 1u);
    });
}

static unsigned number(const std::string &input) {
    unsigned value;
    const char *end = input.data() + input.size();
    auto parsed = std::from_chars(input.data(), end, value);
    if (parsed.ec != std::errc() || parsed.ptr != end || value > INT_MAX) {
        fprintf(stderr, "invalid unsigned integer: %s\n", input.c_str());
        exit(1);
    }
    return value;
}

int main(int argc, char **argv) {
    if (argc != 12 && argc != 13) {
        fprintf(stderr,
                "usage: %s v2.fatbin candidate.fatbin tables.bin D I GU_BITS DOWN_BITS EXPERTS "
                "fused|decode|grouped|generic|exports ROWS_CSV PAIRED_SAMPLES [APPEND_SAMPLES.csv]\n",
                argv[0]);
        return 1;
    }
    const unsigned d = number(argv[4]), inter = number(argv[5]), gu = number(argv[6]), dn = number(argv[7]),
                   experts = number(argv[8]);
    std::string path = argv[9];
    if (!d || !inter || d % 128 || inter % 128 || gu < 2 || gu > 5 || dn < 2 || dn > 5 || experts < 6 ||
        experts > 1023 ||
        (path != "fused" && path != "decode" && path != "grouped" && path != "generic" && path != "exports") ||
        (path == "grouped" && (gu > 3 || dn > 3)) || !argv[10][0])
        return 1;
    const int samples = number(argv[11]);
    if (path == "exports" && (samples || argc == 13))
        return 1;
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
    Image images[2] = {Image(argv[1]), Image(argv[2])};
    Layer layer(argv[3], d, inter, gu, dn, experts);
    Buffer flush(16u << 20);
    std::ofstream pairs_csv;
    if (argc == 13) {
        pairs_csv.open(argv[12], std::ios::app);
        if (!pairs_csv) {
            perror(argv[12]);
            return 1;
        }
    }
    bool first = true;
    std::istringstream counts(argv[10]);
    for (std::string count; std::getline(counts, count, ',');) {
        unsigned rows = number(count);
        if (rows < 1 || rows > 2048)
            return 1;
        if (path == "exports")
            check_exports(images, layer, rows, first);
        else
            run_case(images, layer, flush, path, rows, samples, pairs_csv);
        first = false;
    }
    return 0;
}
