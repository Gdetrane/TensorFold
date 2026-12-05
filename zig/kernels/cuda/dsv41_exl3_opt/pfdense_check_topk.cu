// pfdense_check_topk dsv41_ops.fatbin dsv41_pfdense_topk.fatbin
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(result));
        exit(1);
    }
}

struct Selector {
    cudaLibrary_t image;
    cudaKernel_t fn;
    bool candidate;

    Selector(const char* path, bool cached) : candidate(cached) {
        check(cudaLibraryLoadFromFile(&image, path, nullptr, nullptr, 0, nullptr, nullptr, 0));
        check(cudaLibraryGetKernel(&fn, image, cached ? "dsv41_prefill_topk512" : "tf_ds_topk_i64_kernel"));
    }
    ~Selector() { check(cudaLibraryUnload(image)); }

    void run(long long* keys, long long stride, int m, int n, long long* out) const {
        int k = 512;
        void* baseline_args[] = {&keys, &stride, &n, &k, &out};
        void* candidate_args[] = {&keys, &stride, &n, &out};
        check(cudaLaunchKernel(fn, m, 1024, candidate ? candidate_args : baseline_args, 0, nullptr));
    }
};

enum class Pattern { scores, random, tied, identical, signed_extrema };
static void runCase(const Selector& old, const Selector& next, int rows, int n, Pattern pattern, int batch = 0) {
    constexpr int k = 512, guard = 32;
    const long long stride = batch ? n : n + 3;  // contiguous in production, padded in the tail fixtures
    std::mt19937 gen(1);
    std::vector<long long> input(rows * stride), expected(rows * k);
    for (int r = 0; r < rows; ++r) {
        long long* row = input.data() + r * stride;
        for (int i = 0; i < n; ++i) {
            uint32_t hi = gen(), lo = gen();
            if (pattern == Pattern::scores) {
                hi = 0x40000000u + (hi % (1u << 25));  // similar exponent, independent mantissas
                lo = ~uint32_t(i);
                if (i >= n - r % 513) hi = 0x807fffffu;  // masked tail
            }
            if (pattern == Pattern::tied) hi = 0xc1234567u + (hi % 4);
            if (pattern == Pattern::identical) hi = lo = 0xdeadbeefu;
            if (pattern == Pattern::signed_extrema) {
                hi = i % 23 == 0 ? 0x7fffffffu : (i % 7 == 0 ? 0u : 0x80000000u);
                lo = i % 11;
            }
            row[i] = static_cast<long long>((uint64_t(hi) << 32) | lo);
        }
        std::partial_sort_copy(row, row + n, expected.begin() + r * k, expected.begin() + (r + 1) * k,
                               std::greater<long long>());
    }
    long long *keys, *buf;
    std::vector<long long> result(rows * k + 2 * guard);
    check(cudaMalloc(&keys, input.size() * sizeof(*keys)));
    check(cudaMalloc(&buf, result.size() * sizeof(*buf)));
    check(cudaMemcpy(keys, input.data(), input.size() * sizeof(*keys), cudaMemcpyHostToDevice));
    const int block = batch ? batch : rows;
    auto launch = [&](const Selector& kernel) {
        for (int r = 0; r < rows; r += block)
            kernel.run(keys + r * stride, stride, std::min(block, rows - r), n, buf + guard + r * k);
    };
    for (const Selector* kernel : {&old, &next}) {
        check(cudaMemset(buf, 0xa5, result.size() * sizeof(*buf)));
        launch(*kernel);
        check(cudaMemcpy(result.data(), buf, result.size() * sizeof(*buf), cudaMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) {
            auto begin = result.begin() + guard + r * k;
            std::sort(begin, begin + k, std::greater<long long>());
            if (!std::equal(begin, begin + k, expected.begin() + r * k)) {
                fprintf(stderr, "mismatch row=%d width=%d pattern=%d candidate=%d\n", r, n, int(pattern), kernel->candidate);
                exit(1);
            }
        }
        for (int i = 0; i < guard; ++i)
            if (uint64_t(result[i]) != 0xa5a5a5a5a5a5a5a5ull || result[i] != result[result.size() - i - 1]) exit(1);
    }
    printf("rows=%d n=%d pattern=%d mismatches=0", rows, n, int(pattern));
    if (batch) {
        for (int i = 0; i < 3; ++i) {
            launch(old);
            launch(next);
        }
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        float ms[2][7];
        for (int i = 0; i < 7; ++i) for (int j = 0; j < 2; ++j) {
            int v = (i + j) % 2;
            check(cudaEventRecord(start));
            launch(v ? next : old);
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            check(cudaEventElapsedTime(&ms[v][i], start, end));
        }
        for (auto& sample : ms) std::sort(sample, sample + 7);
        printf(" old_ms=%.4f new_ms=%.4f", ms[0][3], ms[1][3]);
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
    }
    puts("");
    check(cudaFree(keys));
    check(cudaFree(buf));
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    Selector old(argv[1], false), next(argv[2], true);
    for (int n : {16384, 16385, 25599, 25600, 32767, 32768})
        for (auto p : {Pattern::scores, Pattern::random, Pattern::tied, Pattern::identical, Pattern::signed_extrema})
            runCase(old, next, 3, n, p);
    // Representative ratio-2 encoder chunks at 51,200 and 102,400 tokens.
    // The second selects from the pruned 512 x 64 candidates in each row.
    runCase(old, next, 2048, 25600, Pattern::scores, 640);
    runCase(old, next, 2048, 32768, Pattern::scores, 320);
}
