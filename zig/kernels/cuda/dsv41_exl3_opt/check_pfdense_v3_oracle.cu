// Link with parity.cu compiled with -Dmain=pfdense_parity_main. Its reference
// GEMM, Hadamard, BF16/FP32 rounding and guard checks run without modification.
#include "check_pfdense_common.cuh"

using namespace pfdense_check;

__global__ void plainDot(const half*, half* const*, const int*, float*, int, int, int, int, int);
__global__ void plainHad(const float*, float*, int);
__global__ void checkRows(Args, const float*, int*);

__global__ void repeat_rows(half* x, int k, int rows, int reference_rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= reference_rows * k && i < rows * k) x[i] = x[i % (reference_rows * k)];
}

static void shape(cudaLibrary_t dense3, cudaLibrary_t image, int k, int n) {
    constexpr int max_m = 2048, ref_m = 17; // parity.cu's checkRows cycles 17 reference rows
    const int bm = n == 512 ? 64 : 128, os = n + 2;
    int64_t sk = 320, sn = sk * (k / 16);
    Buffer<uint32_t> words(k * n * 10 / 64), out((max_m + 1) * os);
    Buffer<half> x(max_m * k), sv(n), plain(k * n);
    Buffer<half*> wp(1);
    Buffer<float> z(ref_m * n), ref(ref_m * n);
    Buffer<int> errors(1);
    check(cudaMemcpy(wp.p, &plain.p, sizeof(plain.p), cudaMemcpyHostToDevice));
    check(cudaMemset(errors.p, 0, sizeof(int)));
    init_words<<<((n / 128) * sn + 255) / 256, 256>>>(words.p, (n / 128) * sn);
    init_half<<<(ref_m * k + 255) / 256, 256>>>(x.p, ref_m * k);
    repeat_rows<<<(max_m * k + 255) / 256, 256>>>(x.p, k, max_m, ref_m);
    init_half<<<(n + 255) / 256, 256>>>(sv.p, n);

    cudaKernel_t pack, unpack, candidate;
    check(cudaLibraryGetKernel(&pack, dense3, "pack_10"));
    check(cudaLibraryGetKernel(&unpack, dense3, "unpack_10"));
    const auto name = "dsv41_pfdense_v3_m" + std::to_string(bm) + "_k10";
    check(cudaLibraryGetKernel(&candidate, image, name.c_str()));
    void* pack_args[] = {&words.p};
    void* unpack_args[] = {&words.p, &plain.p, &n, &sk, &sn};
    check(cudaLaunchKernel(pack, (n / 128) * (k / 32), 128, pack_args, 0, nullptr));
    check(cudaLaunchKernel(unpack, dim3(n / 16, k / 16), 32, unpack_args, 0, nullptr));
    plainDot<<<dim3(n / 8, ref_m), 32>>>(x.p, wp.p, nullptr, z.p, ref_m, k, n, 1, 1);
    plainHad<<<dim3(n / 8, ref_m), 32>>>(z.p, ref.p, n);
    for (int m : {1, 17, 128, 129, 256, 2048}) for (int ty : {OUT_BF16, OUT_F32}) {
        Args a{x.p, words.p, sk, sn, sv.p, nullptr, out.p, os, m, k, n, 8, ty};
        void* params[] = {&a};
        check(cudaMemset(out.p, 0xa5, size_t(m + 1) * os * (ty == OUT_F32 ? 4 : 2)));
        check(cudaLaunchKernel(candidate, ((m + bm - 1) / bm) * (n / 128), 256, params, bm * 256, nullptr));
        checkRows<<<dim3((os + 255) / 256, m + 1), 256>>>(a, ref.p, errors.p);
        int bad;
        check(cudaMemcpy(&bad, errors.p, sizeof(bad), cudaMemcpyDeviceToHost));
        printf("M=%d K=%d N=%d type=%d golden_mismatch=%d\n", m, k, n, ty, bad);
        if (bad) exit(1);
    }
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    cudaLibrary_t dense3, image;
    check(cudaLibraryLoadFromFile(&dense3, argv[1], nullptr, nullptr, 0, nullptr, nullptr, 0));
    check(cudaLibraryLoadFromFile(&image, argv[2], nullptr, nullptr, 0, nullptr, nullptr, 0));
    const int dims[][2] = {{5120, 1280}, {5120, 512}, {1280, 16384}, {4096, 1024}, {4096, 5120}};
    for (const auto& d : dims) shape(dense3, image, d[0], d[1]);
    check(cudaLibraryUnload(image));
    check(cudaLibraryUnload(dense3));
}
