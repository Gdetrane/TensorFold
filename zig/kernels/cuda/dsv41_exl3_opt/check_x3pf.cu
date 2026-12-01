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
};

template <typename... Ts> static void launch(const void *kernel, dim3 grid, Ts... args) {
    void *params[] = {&args...};
    CUDA(cudaLaunchKernel(kernel, grid, 128, params, 0, nullptr));
}

static void check(const std::vector<Image> &images, int rows, int width, bool mixed, bool all_bits = false) {
    constexpr int d = 5120, e = 385, slots = 7;
    const int p = rows * slots, maxu = std::min(p, e), maxm = (rows + 31) / 32 * 32;
    const int ng = (p + maxu * 63) / 64, nd = (p + maxu * 31) / 32;
    std::mt19937 rng(3827 + rows);
    Buffer<int> picks(p), ids(maxu), count(1), counts(e), members(maxu * maxm), work_g(2 * ng), work_d(2 * nd);
    std::vector<int> pk(p);
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < 6; ++s)
            pk[r * slots + s] = (r * 13 + s * 37) % (e - 1);
        pk[r * slots + 6] = e - 1;
    }
    picks.set(pk);
    Buffer<float> wts(p), z(size_t(p) * std::max(2 * width, d)), out(size_t(rows) * d);
    std::vector<float> ws(p);
    for (int j = 0; j < p; ++j)
        ws[j] = j % slots == 6 ? 1.f : (1 + rng() % 20) / 50.f;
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
    Buffer<half> xg(size_t(p) * d), xu(xg.n), xd(size_t(p) * width);
    // Representative trellises are shared among expert IDs to fit the workstation GPU.
    // Each projection has independent data and width tables; the shared slot is always K2=8.
    const std::vector<int> widths = all_bits ? std::vector<int>{2, 3, 8, 4, 5, 6, 7, 9, 10, 11, 12}
                                             : std::vector<int>{4, 6, 8, 10, 12};
    const size_t stride = size_t(d) * width * 12 / 64;
    Buffer<uint32_t> words(3 * widths.size() * stride);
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
            int table = id == e - 1 ? 2 : mixed ? (id + m) % widths.size() : 0;
            ht[m * e + id] = reinterpret_cast<int64_t>(words.ptr + (m * widths.size() + table) * stride);
            hb[m * e + id] = widths[table];
        }
    tables.set(ht);
    bits.set(hb);
    const int hi = mixed ? 16 : 10; // exl3_experts.range
    std::vector<float> gate_ref, down_ref, output_ref;
    std::vector<half> rotated_ref;
    auto forward = [&](const Image *candidate, bool inspect) {
        group_count_kernel<<<e, 256>>>(picks.ptr, counts.ptr, p);
        group_place_kernel<<<e, 256>>>(picks.ptr, counts.ptr, ids.ptr, count.ptr, members.ptr, p, slots, e, maxm);
        work_list_kernel<<<1, 1024>>>(counts.ptr, ids.ptr, count.ptr, maxu, work_g.ptr, 64, ng, work_d.ptr, 32, nd,
                                      -1);
        rot_in_kernel<<<dim3(p, d / 128, 2), 32>>>(x.ptr, d, picks.ptr, suh_g.ptr, suh_u.ptr, xg.ptr, xu.ptr, d,
                                                   slots, e);
#define GU_ARGS                                                                                                   \
    xg.ptr, xu.ptr, tables.ptr, tables.ptr + e, bits.ptr, bits.ptr + e, ids.ptr, count.ptr, members.ptr, z.ptr,   \
        d, width, p, 4, 4, maxm, slots, ng, work_g.ptr
        if (candidate)
            launch(candidate->gu, dim3(2, width / 64, ng * 2), GU_ARGS);
        else if (hi == 10)
            served::grouped_mma_kernel<2, 2, 10, true, 4><<<dim3(1, width / 64, ng * 2), 256>>>(GU_ARGS);
        else
            served::grouped_mma_kernel<2, 2, 16, true, 4><<<dim3(1, width / 64, ng * 2), 256>>>(GU_ARGS);
#undef GU_ARGS
        if (inspect) {
            if (candidate)
                compare(z, gate_ref, "gate/up");
            else
                gate_ref = read(z, size_t(2) * p * width);
        }
        gateup_epilogue_kernel<<<dim3(p, width / 128), 32>>>(z.ptr, picks.ptr, svh_g.ptr, svh_u.ptr, suh_d.ptr,
                                                             xd.ptr, p, width, 1, e, 10.f, 1);
        if (inspect) {
            if (candidate)
                compare(xd, rotated_ref, "xd");
            else
                rotated_ref = read(xd, xd.n);
        }
#define DOWN_ARGS                                                                                                 \
    xd.ptr, xd.ptr, tables.ptr + 2 * e, tables.ptr + 2 * e, bits.ptr + 2 * e, bits.ptr + 2 * e, ids.ptr,          \
        count.ptr, members.ptr, z.ptr, width, d, p, 1, maxm, slots, nd, work_d.ptr
        if (candidate)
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
#undef DOWN_ARGS
        if (inspect) {
            if (candidate)
                compare(z, down_ref, "down");
            else
                down_ref = read(z, z.n);
        }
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
        CUDA(cudaMemset(z.ptr, 0xff, z.n * sizeof(float)));
        CUDA(cudaMemset(xd.ptr, 0xff, xd.n * sizeof(half)));
        CUDA(cudaMemset(out.ptr, 0xff, out.n * sizeof(float)));
        forward(&image, true);
        compare(out, output_ref, "out");
    }
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    const int variants = 1 + images.size();
    std::vector<std::vector<float>> ts(variants);
    for (int pair = 0; pair < 5; ++pair)
        for (int j = 0; j < variants; ++j) {
            int v = (pair + j) % variants;
            CUDA(cudaEventRecord(start));
            forward(v ? &images[v - 1] : nullptr, false);
            CUDA(cudaEventRecord(stop));
            CUDA(cudaEventSynchronize(stop));
            float ms;
            CUDA(cudaEventElapsedTime(&ms, start, stop));
            ts[v].push_back(ms);
        }
    for (auto &t : ts)
        std::sort(t.begin(), t.end());
    printf("R=%d I=%d %s outputs=%zu bit_mismatches=0 max_abs=0 cosine=1 feature_argmax=%d/%d baseline_ms=%.3f "
           "x3pf_ms=%.3f",
           rows, width, all_bits ? "K2=2..12" : mixed ? "K2=4/6/8/10/12" : "K2=4/8", out.n, rows, rows, ts[0][2], ts[1][2]);
    if (images.size() == 2) printf(" v2_ms=%.3f speedup=%.3f", ts[2][2], ts[1][2] / ts[2][2]);
    puts("");
    fflush(stdout);
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
}

int main(int argc, char **argv) {
    if (argc != 1 && argc != 3) { fprintf(stderr, "usage: check_x3pf [V1.fatbin V2.fatbin]\n"); return 2; }
    std::vector<Image> images;
    std::vector<cudaLibrary_t> libs;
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
