// Standalone prompt parity against the served kernels. check_x3pf.py prepares served.cuh.
#include "x3pf.cu"

#include "served.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA(call)                                                                                                \
    do {                                                                                                          \
        auto err = (call);                                                                                        \
        if (err != cudaSuccess) {                                                                                 \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(err));                \
            exit(1);                                                                                              \
        }                                                                                                         \
    } while (0)

template <typename T> struct Buffer {
    T *ptr;
    size_t n;
    explicit Buffer(size_t size) : n(size) { CUDA(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Buffer() { CUDA(cudaFree(ptr)); }
    void set(const std::vector<T> &v) { CUDA(cudaMemcpy(ptr, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
};

template <typename T> std::vector<T> read(const Buffer<T> &b, size_t n) {
    std::vector<T> host(n);
    CUDA(cudaMemcpy(host.data(), b.ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

template <typename T> void compare(const Buffer<T> &b, const std::vector<T> &ref, const char *label) {
    auto got = read(b, ref.size());
    if (memcmp(got.data(), ref.data(), ref.size() * sizeof(T)) == 0)
        return;
    for (size_t i = 0; i < ref.size(); ++i)
        if (memcmp(&got[i], &ref[i], sizeof(T))) {
            fprintf(stderr, "%s[%zu] %.9g != %.9g\n", label, i, float(got[i]), float(ref[i]));
            exit(1);
        }
}

struct Image {
    const void *gu = (const void *)dsv41_x3pf_gu, *down = (const void *)dsv41_x3pf_down;
    const void *rot7 = nullptr, *gu_act = nullptr;
    const void *unpack = nullptr, *shared_gu = nullptr, *shared_down = nullptr;
    const void *counts385 = nullptr, *places385 = nullptr, *sum = nullptr;
};

template <typename... Ts> static void launchBlock(const void *kernel, dim3 grid, int threads, Ts... args) {
    void *params[] = {&args...};
    CUDA(cudaLaunchKernel(kernel, grid, threads, params, 0, nullptr));
}

template <typename... Ts> static void launch(const void *kernel, dim3 grid, Ts... args) {
    launchBlock(kernel, grid, 128, args...);
}

static void check(const std::vector<Image> &images, int rows, int width, bool mixed, bool all_bits = false,
                  bool encoder = false, bool single = false, bool r31 = false, int repeats = 5) {
    constexpr int d = 5120;
    const int e = single ? 1 : 385, slots = single ? 1 : 7;
    const int p = rows * slots, maxu = std::min(p, e), maxm = (rows + 31) / 32 * 32;
    const int ng = (p + maxu * 63) / 64, nd = (p + maxu * 31) / 32;
    std::mt19937 rng(3827 + rows);
    Buffer<int> picks(p), ids(maxu), count(1), counts(e), members(maxu * maxm), work_g(2 * ng), work_d(2 * nd);
    std::vector<int> pk(p);
    for (int r = 0; r < rows; ++r) {
        auto first = pk.begin() + r * slots;
        for (int s = 0; s < slots - 1; ++s) {
            int id = (r * 13 + s * 37) % (e - 1);
            if (encoder) {
                do { id = rng() % (e - 1); } while (std::find(first, first + s, id) != first + s);
            }
            first[s] = id;
        }
        pk[r * slots + slots - 1] = e - 1;
    }
    picks.set(pk);
    Buffer<float> wts(p), z(std::max(size_t(p) * std::max(2 * width, d), r31 ? size_t(d) * width : 0)), out(size_t(rows) * d);
    std::vector<float> ws(p);
    for (int j = 0; j < p; ++j)
        ws[j] = j % slots == slots - 1 ? 1.f : (1 + rng() % 20) / 50.f;
    wts.set(ws);
    Buffer<__nv_bfloat16> x(size_t(rows) * d);
    std::vector<__nv_bfloat16> hx(x.n);
    for (auto &v : hx)
        v = (int(rng() % 2047) - 1023) / 1024.f;
    x.set(hx);
    Buffer<half> suh_g(e * d), suh_u(e * d), svh_d(e * d), svh_g(e * width), svh_u(e * width), suh_d(e * width);
    for (auto *buf : {&suh_g, &suh_u, &svh_g, &svh_u, &svh_d, &suh_d}) {
        std::vector<half> h(buf->n);
        for (auto &v : h)
            v = (int(rng() % 2047) - 1023) / 1024.f;
        buf->set(h);
    }
    Buffer<half> xg(std::max(size_t(p) * d, r31 ? size_t(d) * width : 0)), xu(size_t(p) * d), xd(size_t(p) * width);
    // Representative trellises are shared among expert IDs to fit the workstation GPU.
    // The encoder fixture uses 64 distinct routed trellises at the checkpoint's
    // K2=6 and a separate K2=10 shared trellis. All three projections are independent.
    std::vector<int> widths = all_bits ? std::vector<int>{2, 3, 8, 4, 5, 6, 7, 9, 10, 11, 12}
                                       : std::vector<int>{4, 6, 8, 10, 12};
    int shared_table = 2;
    if (encoder) {
        // Timing keeps 64 distinct trellises at the deployment size. The
        // sanitizer fixtures keep all expert IDs and alias more weight data.
        shared_table = repeats ? 64 : 16;
        if (r31 && rows < 512) shared_table = 4;
        if (single) shared_table = 0;
        widths.assign(shared_table, 6);
        widths.push_back(10);
    }
    std::vector<size_t> offsets(1, 0);
    for (int k2 : widths) {
        const int stride_bits = encoder ? k2 : 12;
        offsets.push_back(offsets.back() + size_t(d) * width * stride_bits / 64);
    }
    Buffer<uint32_t> words(3 * offsets.back());
    std::vector<uint32_t> hw(words.n);
    for (auto &v : hw)
        v = rng();
    words.set(hw);
    Buffer<int64_t> tables(3 * e);
    Buffer<int> bits(3 * e);
    std::vector<int64_t> ht(3 * e);
    std::vector<int> hb(3 * e);
    for (int m = 0; m < 3; ++m)
        for (int id = 0; id < e; ++id) {
            int table = encoder ? id % std::max(1, shared_table) : mixed ? (id + m) % widths.size() : 0;
            if (id == e - 1) table = shared_table;
            ht[m * e + id] = reinterpret_cast<int64_t>(words.ptr + m * offsets.back() + offsets[table]);
            hb[m * e + id] = widths[table];
        }
    tables.set(ht);
    bits.set(hb);
    const int hi = mixed && !encoder ? 16 : 10; // exl3_experts.range
    std::vector<float> gate_ref, down_ref, output_ref;
    std::vector<half> rotated_ref, xg_ref, xu_ref;
    auto forward = [&](const Image *candidate, bool inspect) {
        const bool dense = single && candidate && candidate->unpack;
        if (candidate && candidate->counts385 && !single && maxu == e) {
            launchBlock(candidate->counts385, (p + 255) / 256, 256, picks.ptr, p, z.ptr);
            launchBlock(candidate->places385, e, 256, picks.ptr, p, z.ptr, counts.ptr, ids.ptr,
                        count.ptr, members.ptr, maxm);
        } else {
            group_count_kernel<<<e, 256>>>(picks.ptr, counts.ptr, p);
            group_place_kernel<<<e, 256>>>(picks.ptr, counts.ptr, ids.ptr, count.ptr, members.ptr, p, slots, e, maxm);
        }
        if (!dense)
            work_list_kernel<<<1, 1024>>>(counts.ptr, ids.ptr, count.ptr, maxu, work_g.ptr, 64, ng, work_d.ptr, 32, nd, -1);
        if (candidate && candidate->rot7) {
            launchBlock(candidate->rot7, dim3(d / 1024, rows), 256, x.ptr, d, picks.ptr, suh_g.ptr, suh_u.ptr,
                        xg.ptr, xu.ptr, d);
        } else {
            rot_in_kernel<<<dim3(p, d / 128, 2), 32>>>(x.ptr, d, picks.ptr, suh_g.ptr, suh_u.ptr, xg.ptr, xu.ptr,
                                                       d, slots, e);
        }
        if (inspect && rows == 65) {
            if (!candidate) {
                xg_ref = read(xg, size_t(p) * d);
                xu_ref = read(xu, xu.n);
            } else {
                compare(xg, xg_ref, "rotated gate input");
                compare(xu, xu_ref, "rotated up input");
            }
        }
#define GU_ARGS                                                                                                   \
    xg.ptr, xu.ptr, tables.ptr, tables.ptr + e, bits.ptr, bits.ptr + e, ids.ptr, count.ptr, members.ptr, z.ptr,   \
        d, width, p, 4, 4, maxm, slots, ng, work_g.ptr
        const bool fused = candidate && candidate->gu_act;
        if (!dense) {
            if (fused) {
                launchBlock(candidate->gu_act, dim3(width / 128, nd), 256, xg.ptr, xu.ptr, tables.ptr, tables.ptr + e,
                            bits.ptr, bits.ptr + e, ids.ptr, count.ptr, members.ptr, work_d.ptr, maxm, width,
                            svh_g.ptr, svh_u.ptr, suh_d.ptr, xd.ptr, 10.f);
            } else if (candidate && candidate->gu)
                launch(candidate->gu, dim3(2, width / 64, ng * 2), GU_ARGS);
            else if (hi == 10)
                served::grouped_mma_kernel<2, 2, 10, true, 4><<<dim3(1, width / 64, ng * 2), 256>>>(GU_ARGS);
            else
                served::grouped_mma_kernel<2, 2, 16, true, 4><<<dim3(1, width / 64, ng * 2), 256>>>(GU_ARGS);
#undef GU_ARGS
            if (!fused && inspect) {
                if (candidate)
                    compare(z, gate_ref, "gate/up");
                else
                    gate_ref = read(z, size_t(2) * p * width);
            }
            if (!fused)
                gateup_epilogue_kernel<<<dim3(p, width / 128), 32>>>(z.ptr, picks.ptr, svh_g.ptr, svh_u.ptr, suh_d.ptr,
                                                                     xd.ptr, p, width, 1, e, 10.f, 1);
        }
        auto unpack = [&](int mat, int k, int n, void *dest) {
            launchBlock(candidate->unpack, dim3((k + 127) / 128, n / 16), 256, tables.ptr + mat * e,
                        bits.ptr + mat * e, e - 1, k, n, dest);
        };
        if (dense) {
            auto* up = reinterpret_cast<half*>(z.ptr) + size_t(d) * width;
            unpack(0, d, width, z.ptr);
            unpack(1, d, width, up);
            launchBlock(candidate->shared_gu, dim3(width / 128, (rows + 31) / 32), 256, xg.ptr, xu.ptr,
                        z.ptr, up, members.ptr, counts.ptr, count.ptr, e - 1, maxm, slots, width,
                        svh_g.ptr, svh_u.ptr, suh_d.ptr, xd.ptr, 10.f);
            unpack(2, width, d, xg.ptr);
        }
        if (inspect) {
            if (candidate)
                compare(xd, rotated_ref, "xd");
            else
                rotated_ref = read(xd, xd.n);
        }
#define DOWN_ARGS                                                                                                 \
    xd.ptr, xd.ptr, tables.ptr + 2 * e, tables.ptr + 2 * e, bits.ptr + 2 * e, bits.ptr + 2 * e, ids.ptr,          \
        count.ptr, members.ptr, z.ptr, width, d, p, 1, maxm, slots, nd, work_d.ptr
        if (!dense) {
            if (candidate && candidate->down)
                launch(candidate->down, dim3(1, d / 64, nd), DOWN_ARGS);
            else if (width == 2304) {
                // The unsharded down has 36 K tiles per chain. The served Python path
                // uses the 64-row MMA work list here, shared with gate/up.
                served::grouped_mma_kernel<2, 2, 16, false, 4><<<dim3(1, d / 64, ng), 256>>>(
                    xd.ptr, xd.ptr, tables.ptr + 2 * e, tables.ptr + 2 * e, bits.ptr + 2 * e, bits.ptr + 2 * e,
                    ids.ptr, count.ptr, members.ptr, z.ptr, width, d, p, 1, 4, maxm, slots, ng, work_g.ptr);
            } else if (hi == 10)
                served::grouped_rows_kernel<2, 8, 4, 1, 2, 10, 2, false><<<dim3(1, d / 128, nd), 128>>>(DOWN_ARGS);
            else
                served::grouped_rows_kernel<2, 8, 4, 1, 2, 16, 2, false><<<dim3(1, d / 128, nd), 128>>>(DOWN_ARGS);
        }
        if (dense)
            launchBlock(candidate->shared_down, dim3(d / 128, (rows + 31) / 32), 256, xd.ptr, xg.ptr,
                        members.ptr, counts.ptr, count.ptr, e - 1, maxm, slots, z.ptr);
#undef DOWN_ARGS
        if (inspect) {
            if (candidate)
                compare(z, down_ref, "down");
            else
                down_ref = read(z, size_t(p) * d);
        }
        if (candidate && candidate->sum)
            launchBlock(candidate->sum, dim3(d / 1024, rows), 256, z.ptr, picks.ptr, svh_d.ptr, wts.ptr, out.ptr,
                        d, slots, e);
        else
            down_combine_kernel<<<dim3(rows, d / 128), 32 * slots>>>(z.ptr, picks.ptr, svh_d.ptr, nullptr, wts.ptr,
                                                                 nullptr, out.ptr, p, d, 1, e, slots, 0);
        CUDA(cudaGetLastError());
    };
    forward(nullptr, true);
    output_ref = read(out, out.n);
    for (float v : output_ref)
        if (!std::isfinite(v)) {
            fprintf(stderr, "nonfinite output\n");
            exit(1);
        }
    for (int r = 0; r < rows; ++r) {
        auto start = output_ref.begin() + size_t(r) * d;
        if (std::all_of(start, start + d, [](float v) { return v == 0; })) {
            fprintf(stderr, "zero reference row %d\n", r);
            exit(1);
        }
    }
    for (const Image &image : images) {
        if (image.rot7) {
            CUDA(cudaMemset(xg.ptr, 0xff, xg.n * sizeof(half)));
            CUDA(cudaMemset(xu.ptr, 0xff, xu.n * sizeof(half)));
        }
        CUDA(cudaMemset(z.ptr, 0xff, z.n * sizeof(float)));
        CUDA(cudaMemset(xd.ptr, 0xff, xd.n * sizeof(half)));
        CUDA(cudaMemset(out.ptr, 0xff, out.n * sizeof(float)));
        forward(&image, true);
        compare(out, output_ref, "out");
    }
    if (!repeats) {
        printf("R=%d E=%d slots=%d ref_outputs=%zu bit_mismatches=0\n", rows, e, slots, out.n);
        fflush(stdout);
        return;
    }
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    const int variants = r31 ? images.size() : 1 + images.size();
    const bool ablation = images.size() == 3 && images[0].rot7;
    const Image unchanged{images[0].gu, images[0].down};
    std::vector<std::vector<float>> ts(variants);
    for (int pair = 0; pair < repeats; ++pair)
        for (int j = 0; j < variants; ++j) {
            int v = (pair + j) % variants;
            CUDA(cudaEventRecord(start));
            forward(r31 ? &images[v] : v ? &images[v - 1] : ablation ? &unchanged : nullptr, false);
            CUDA(cudaEventRecord(stop));
            CUDA(cudaEventSynchronize(stop));
            float ms;
            CUDA(cudaEventElapsedTime(&ms, start, stop));
            ts[v].push_back(ms);
        }
    if (ablation) {
        for (int v = 0; v < variants; ++v) {
            printf("R=%d I=%d variant=%d paired_ms=", rows, width, v);
            for (float sample : ts[v]) printf(" %.3f", sample);
            puts("");
        }
    }
    for (auto &t : ts)
        std::sort(t.begin(), t.end());
    if (r31) {
        printf("R=%d E=%d slots=%d ref_outputs=%zu bit_mismatches=0 baseline_ms=%.3f candidate_ms=%.3f pairs=%d\n",
               rows, e, slots, out.n, ts[0][repeats / 2], ts[1][repeats / 2], repeats);
    } else {
        printf("R=%d I=%d %s outputs=%zu bit_mismatches=0 max_abs=0 cosine=1 feature_argmax=%d/%d baseline_ms=%.3f",
               rows, width, encoder ? "K2=6/shared10" : all_bits ? "K2=2..12" : mixed ? "K2=4/6/8/10/12" : "K2=4/8",
               out.n, rows, rows, ts[0][2]);
        if (images.size() == 3) printf(" rot7_ms=%.3f gu_act_ms=%.3f both_ms=%.3f", ts[1][2], ts[2][2], ts[3][2]);
        else printf(" x3pf_ms=%.3f", ts[1][2]);
        if (images.size() == 2) printf(" v2_ms=%.3f speedup=%.3f", ts[2][2], ts[1][2] / ts[2][2]);
        puts("");
    }
    fflush(stdout);
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
}

int main(int argc, char **argv) {
    if (argc >= 4 && !strcmp(argv[1], "--r31")) {
        cudaLibrary_t lib, x3pf;
        CUDA(cudaLibraryLoadFromFile(&lib, argv[2], nullptr, nullptr, 0, nullptr, nullptr, 0));
        CUDA(cudaLibraryLoadFromFile(&x3pf, argv[3], nullptr, nullptr, 0, nullptr, nullptr, 0));
        auto get = [](cudaLibrary_t library, const char* name) {
            cudaKernel_t k;
            CUDA(cudaLibraryGetKernel(&k, library, name));
            return k;
        };
        const auto gu = get(x3pf, "dsv41_x3pf_gu"), down = get(x3pf, "dsv41_x3pf_down");
        const auto rot = get(lib, "dsv41_prompt_rot7"), act = get(lib, "dsv41_prompt_gu_act");
        const auto unpack = get(lib, "dsv41_prompt_unpack_shared");
        const auto new_gu = get(lib, "dsv41_prompt_shared_gu"), new_down = get(lib, "dsv41_prompt_shared_down");
        std::vector<int> sizes = {1, 16, 32, 63, 64, 65, 128, 256, 2048};
        const bool check_only = argc > 4 && !strcmp(argv[4], "--check-only");
        const int first_row = check_only ? 5 : 4;
        if (argc > first_row) {
            sizes.clear();
            for (int j = first_row; j < argc; ++j) {
                const int r = atoi(argv[j]);
                if (r < 1 || r > 2048) return 2;
                sizes.push_back(r);
            }
        }
        for (int r : sizes) for (bool single : {false, true}) {
            Image base = single ? Image{nullptr, nullptr} : Image{gu, down, r >= 512 ? rot : nullptr, r >= 512 ? act : nullptr};
            Image candidate = base;
            candidate.unpack = unpack;
            candidate.shared_gu = new_gu;
            candidate.shared_down = new_down;
            candidate.counts385 = get(lib, "dsv41_prompt_counts385");
            candidate.places385 = get(lib, "dsv41_prompt_places385");
            candidate.sum = get(lib, "dsv41_prompt_ordered_sum");
            check({base, candidate}, r, 1152, true, false, true, single, true, check_only ? 0 : 7);
        }
        CUDA(cudaLibraryUnload(x3pf));
        CUDA(cudaLibraryUnload(lib));
        return 0;
    }
    if (argc != 1 && argc != 3 && !(argc == 4 && !strcmp(argv[1], "--prompt-moe"))) {
        fprintf(stderr, "usage: check_x3pf [V1.fatbin V2.fatbin | --prompt-moe IMAGE [X3PF_IMAGE]]\n");
        return 2;
    }
    std::vector<Image> images;
    std::vector<cudaLibrary_t> libs;
    if (argc >= 3 && !strcmp(argv[1], "--prompt-moe")) {
        cudaLibrary_t lib;
        cudaKernel_t rot7, gu_act;
        CUDA(cudaLibraryLoadFromFile(&lib, argv[2], nullptr, nullptr, 0, nullptr, nullptr, 0));
        CUDA(cudaLibraryGetKernel(&rot7, lib, "dsv41_prompt_rot7"));
        CUDA(cudaLibraryGetKernel(&gu_act, lib, "dsv41_prompt_gu_act"));
        cudaLibrary_t base{};
        cudaKernel_t gu{}, down{};
        if (argc == 4) {
            CUDA(cudaLibraryLoadFromFile(&base, argv[3], nullptr, nullptr, 0, nullptr, nullptr, 0));
            CUDA(cudaLibraryGetKernel(&gu, base, "dsv41_x3pf_gu"));
            CUDA(cudaLibraryGetKernel(&down, base, "dsv41_x3pf_down"));
        }
        images = {{gu, down, rot7, nullptr}, {gu, down, nullptr, gu_act}, {gu, down, rot7, gu_act}};
        check(images, 65, 1152, true, true);
        check(images, 512, 1152, false);
        check(images, 512, 1152, true);
        check(images, 2048, 1152, true, true);
        check(images, 2048, 1152, true, false, true);
        check(images, 2048, 2304, true);
        if (base) CUDA(cudaLibraryUnload(base));
        CUDA(cudaLibraryUnload(lib));
        return 0;
    }
    for (int i = 1; i < argc; ++i) {
        cudaLibrary_t lib;
        cudaKernel_t gu, down;
        CUDA(cudaLibraryLoadFromFile(&lib, argv[i], nullptr, nullptr, 0, nullptr, nullptr, 0));
        CUDA(cudaLibraryGetKernel(&gu, lib, "dsv41_x3pf_gu"));
        CUDA(cudaLibraryGetKernel(&down, lib, "dsv41_x3pf_down"));
        images.push_back({gu, down});
        libs.push_back(lib);
    }
    if (images.empty()) images.emplace_back();
    check(images, 65, 1152, true, true);
    for (int r : {64, 256, 512, 2048})
        check(images, r, 1152, false);
    for (int r : {64, 256, 512, 2048})
        check(images, r, 1152, true);
    for (int r : {64, 256, 512, 2048})
        check(images, r, 2304, true);
    for (auto lib : libs) CUDA(cudaLibraryUnload(lib));
}
