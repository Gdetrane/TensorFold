// check_pfdense_v3 r24.fatbin v3.fatbin [memcheck|sanitize]
#include "check_pfdense_common.cuh"
#include <vector>

using namespace pfdense_check;

struct Launch {
    cudaKernel_t fn;
    int bm, smem;
    Launch(cudaLibrary_t image, int rows) : bm(rows ? rows : 128), smem(rows ? 256 * rows : 48640) {
        const auto name = rows ? "dsv41_pfdense_v3_m" + std::to_string(rows) + "_k10" : "dsv41_pfdense_lanes_k10";
        check(cudaLibraryGetKernel(&fn, image, name.c_str()));
    }
    void run(Args a) const {
        void* params[] = {&a};
        check(cudaLaunchKernel(fn, ((a.M + bm - 1) / bm) * (a.N / 128), 256, params, smem, nullptr));
    }
};

template <typename T>
__global__ void compare_view(const T* left, const T* right, int m, int n, int stride, int col, unsigned* errors) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (m + 1) * stride) return;
    const bool output = i / stride < m && i % stride >= col && i % stride < col + n;
    const bool bad = output ? left[i] != right[i] : left[i] != T(0xa5a5a5a5u) || right[i] != T(0x5a5a5a5au);
    if (bad) atomicAdd(errors, 1);
}

static void bench(const Launch& old, const Launch& next, Args a, Args b) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    // Warm both kernels together before the alternating single-launch samples.
    // The first shape can start with the desktop GPU at its idle clock.
    check(cudaEventRecord(start));
    float warm_ms;
    do {
        old.run(a);
        next.run(b);
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        check(cudaEventElapsedTime(&warm_ms, start, end));
    } while (warm_ms < 350.f);
    float ms[2][15];
    for (int i = 0; i < 17; ++i) {
        for (int j = 0; j < 2; ++j) {
            const int v = (i + j) % 2;
            check(cudaEventRecord(start));
            (v ? next : old).run(v ? b : a);
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            if (i >= 2) check(cudaEventElapsedTime(&ms[v][i - 2], start, end));
        }
    }
    float change[15];
    for (int i = 0; i < 15; ++i) change[i] = 100.f * (ms[1][i] / ms[0][i] - 1.f);
    std::sort(change, change + 15);
    for (auto& sample : ms) std::sort(sample, sample + 15);
    printf(" r24_ms=%.4f v3_ms=%.4f paired_change_pct=%.2f", ms[0][7], ms[1][7], change[7]);
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}

static void shape(cudaLibrary_t base, cudaLibrary_t image, int k, int n, int bm, const std::vector<int>& rows,
                  bool timing) {
    const int mmax = *std::max_element(rows.begin(), rows.end());
    const bool woa = k == 4096 && n == 1024;
    const int stride = woa ? 4096 : n, words = k * n * 10 / 64;
    Buffer<half> x(mmax * k), sv(n);
    Buffer<uint32_t> trellis(words), left((mmax + 1) * stride), right((mmax + 1) * stride);
    Buffer<unsigned> errors(1);
    init_half<<<(mmax * k + 255) / 256, 256>>>(x.p, mmax * k);
    init_half<<<(n + 255) / 256, 256>>>(sv.p, n);
    init_words<<<(words + 255) / 256, 256>>>(trellis.p, words);
    const Launch old(base, 0), next(image, bm);
    for (int m : rows) for (int ty : {OUT_BF16, OUT_F32}) {
        const int elem = ty == OUT_F32 ? 4 : 2;
        const int count = (m + 1) * stride;
        for (int view = 0; view < (woa ? 4 : 1); ++view) {
            const int col = woa ? ((view + 1) % 4) * n : 0;
            check(cudaMemset(left.p, 0xa5, size_t(count) * elem));
            check(cudaMemset(right.p, 0x5a, size_t(count) * elem));
            check(cudaMemset(errors.p, 0, sizeof(unsigned)));
            Args a{x.p, trellis.p, 320, (k / 16) * 320, sv.p, nullptr, (char*)left.p + col * elem, stride,
                   m, k, n, 8, ty};
            Args b = a;
            b.out = (char*)right.p + col * elem;
            old.run(a);
            next.run(b);
            if (ty == OUT_F32)
                compare_view<<<(count + 255) / 256, 256>>>(left.p, right.p, m, n, stride, col, errors.p);
            else
                compare_view<<<(count + 255) / 256, 256>>>((uint16_t*)left.p, (uint16_t*)right.p, m, n, stride,
                                                            col, errors.p);
            unsigned bad;
            check(cudaMemcpy(&bad, errors.p, sizeof(bad), cudaMemcpyDeviceToHost));
            printf("M=%d K=%d N=%d BM=%d type=%d os=%d col=%d mismatches=%u", m, k, n, bm, ty, stride, col, bad);
            if (bad) { puts(""); exit(1); }
            if (timing && m == 2048 && view == 0 && ty == (n == 5120 ? OUT_F32 : OUT_BF16)) bench(old, next, a, b);
            puts("");
            fflush(stdout);
        }
    }
}

int main(int argc, char** argv) {
    const bool memcheck = argc == 4 && std::string(argv[3]) == "memcheck";
    const bool sanitize = argc == 4 && std::string(argv[3]) == "sanitize";
    if (argc != 3 && !memcheck && !sanitize) return 2;
    cudaLibrary_t old, next;
    check(cudaLibraryLoadFromFile(&old, argv[1], nullptr, nullptr, 0, nullptr, nullptr, 0));
    check(cudaLibraryLoadFromFile(&next, argv[2], nullptr, nullptr, 0, nullptr, nullptr, 0));
    if (sanitize) {
        for (int bm : {64, 128}) shape(old, next, 384, 128, bm, {1, bm + 1}, false);
    } else {
        const int dims[][2] = {{5120, 1280}, {5120, 512}, {1280, 16384}, {4096, 1024}, {4096, 5120}};
        for (const auto& d : dims) {
            const int bm = d[1] == 512 ? 64 : 128;
            shape(old, next, d[0], d[1], bm, {1, 17, 128, 129, 256, 2048}, !memcheck);
        }
    }
    check(cudaLibraryUnload(next));
    check(cudaLibraryUnload(old));
}
