// Run with the combined sm_75 image. "small" exercises both tiles and every
// packed width under the sanitizers. The default adds the actual TP2 shapes.
#include "check_pfdense_common.cuh"
#include <cuda_bf16.h>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace pfdense_check;

static cudaKernel_t kernel(cudaLibrary_t image, const std::string& name) {
    cudaKernel_t f;
    check(cudaLibraryGetKernel(&f, image, name.c_str()));
    return f;
}

static void run(cudaLibrary_t image, int m, int n, int k, int width, int bm, int ty) {
    const bool wo_view = k == 4096 && n == 1024;
    const int os = wo_view ? 4 * n : n + 4, offset = wo_view ? 3 * n : 2;
    const int ldx = wo_view ? 4 * k : k + 8;
    long long stride = ldx;
    const int sk = 32 * width;
    Buffer<uint32_t> words(size_t(n / 128) * sk * (k / 16)), packed_w(size_t(k) * n / 4);
    Buffer<half> x(size_t(m) * ldx), suh(k), svh(n), xh(size_t(m) * k);
    Buffer<uint8_t> x8(size_t(m) * k * 2);
    const int bytes = ty == OUT_F32 ? 4 : 2;
    const size_t count = size_t(m + 1) * os;
    Buffer<uint8_t> out(count * bytes);
    const int nw = (n / 128) * sk * (k / 16);
    init_words<<<(nw + 255) / 256, 256>>>(words.p, nw);
    std::mt19937 rng(531);
    std::vector<half> in(size_t(m) * ldx), ref_x(size_t(m) * k), signs(k), gains(n);
    for (auto& s : signs)
        s = (rng() & 1) ? 1.f : -1.f;
    for (auto& s : gains)
        s = float(1 + rng() % 32) / 32.f;
    for (int r = 0; r < m; ++r)
        for (int b = 0; b < k; b += 128) {
            float v[128];
            for (int j = 0; j < 128; ++j) {
                half xv = r == 0 ? 0.f : float(int(rng() % 65) - 32) / 32.f;
                in[size_t(r) * ldx + b + j] = xv;
                v[j] = float(xv) * float(signs[b + j]);
            }
            for (int step = 1; step < 128; step *= 2)
                for (int g = 0; g < 128; g += 2 * step)
                    for (int j = g; j < g + step; ++j) {
                        const float a = v[j], z = v[j + step];
                        v[j] = a + z;
                        v[j + step] = a - z;
                    }
            for (int j = 0; j < 128; ++j)
                ref_x[size_t(r) * k + b + j] = v[j] * 0.08838834764831845f;
        }
    check(cudaMemcpy(x.p, in.data(), in.size() * 2, cudaMemcpyHostToDevice));
    check(cudaMemcpy(xh.p, ref_x.data(), ref_x.size() * 2, cudaMemcpyHostToDevice));
    check(cudaMemcpy(suh.p, signs.data(), k * 2, cudaMemcpyHostToDevice));
    check(cudaMemcpy(svh.p, gains.data(), n * 2, cudaMemcpyHostToDevice));
    int dtype = 0;
    void* rot[] = {&x.p, &dtype, &stride, &suh.p, &x8.p, &m, &k};
    check(cudaLaunchKernel(kernel(image, "dsv41_rot_in_fp8"), m, 256, rot, k * 4, nullptr));

    Args a{xh.p, words.p, sk, int64_t(sk) * (k / 16), svh.p, nullptr, out.p + offset * bytes, os, m, k, n, 8, ty};
    auto gemm = [&](cudaKernel_t f, int rows, int smem) {
        void* args[] = {&a};
        check(cudaMemset(out.p, 0xa5, count * bytes));
        if (smem > 48 * 1024)
            check(cudaKernelSetAttributeForDevice(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem, 0));
        check(cudaLaunchKernel(f, ((m + rows - 1) / rows) * (n / 128), 256, args, smem, nullptr));
        std::vector<uint8_t> result(count * bytes);
        check(cudaMemcpy(result.data(), out.p, result.size(), cudaMemcpyDeviceToHost));
        return result;
    };
    auto reference = gemm(kernel(image, "dsv41_pfdense_lanes_k" + std::to_string(width)), 128,
                          3 * (128 * 32 * 2 + 256 * width) + 16384);
    a.xh = x8.p;
    std::vector<uint8_t> r33b;
    if (width == 10)
        r33b = gemm(kernel(image, "dsv41_pfdense_v4_m" + std::to_string(bm) + "_k10"), bm, bm * 256);
    void* prep[] = {&a, &packed_w.p, &width};
    check(cudaLaunchKernel(kernel(image, "dsv41_pfdense_pack_fp8"), dim3(k / 32, n / 128), 256, prep, 0, nullptr));
    a.T = packed_w.p;
    auto got = gemm(kernel(image, "dsv41_pfdense_packed_m" + std::to_string(bm)), bm, bm * 256);
    if (!r33b.empty() && got != r33b) {
        fprintf(stderr, "r33b mismatch\n");
        exit(1);
    }
    double energy = 0, error = 0, peak = 0;
    for (size_t i = 0; i < count; ++i) {
        const size_t col = i % os;
        if (i / os == size_t(m) || col < size_t(offset) || col >= size_t(offset + n)) {
            for (int j = 0; j < bytes; ++j)
                if (got[i * bytes + j] != 0xa5)
                    exit(1);
            continue;
        }
        auto read = [&](const std::vector<uint8_t>& buf) {
            if (ty == OUT_F32) {
                float v;
                memcpy(&v, &buf[i * 4], 4);
                return v;
            }
            uint16_t bits;
            memcpy(&bits, &buf[i * 2], 2);
            uint32_t f = uint32_t(bits) << 16;
            float v;
            memcpy(&v, &f, 4);
            return v;
        };
        double v = read(got), ref = read(reference), diff = v - ref;
        if (!std::isfinite(v) || !std::isfinite(ref) || (i / os == 0 && v != 0))
            exit(1);
        error += diff * diff;
        energy += ref * ref;
        peak = std::max(peak, std::abs(diff));
    }
    double rel = std::sqrt(error / std::max(energy, 1.e-30));
    printf("M=%d N=%d K=%d k2=%d bm=%d type=%d rel_l2=%.6f max_abs=%.6f v4_exact=%d\n", m, n, k, width, bm, ty, rel,
           peak, !r33b.empty());
    if (rel > 0.055)
        exit(1);
}

int main(int argc, char** argv) {
    if (argc < 2)
        return 2;
    cudaLibrary_t image;
    check(cudaLibraryLoadFromFile(&image, argv[1], nullptr, nullptr, 0, nullptr, nullptr, 0));
    for (int width : {8, 10, 12, 16})
        for (int bm : {64, 128})
            run(image, bm + 1, 256, 256, width, bm, (bm == 64) ? OUT_F32 : OUT_BF16);
    if (argc == 2) {
        const int shapes[][4] = {{5120, 1280, 12, 128},  {5120, 512, 12, 64},    {5120, 1280, 10, 128},
                                 {5120, 512, 10, 64},    {1280, 16384, 10, 128}, {4096, 1024, 10, 128},
                                 {4096, 5120, 10, 128},  {1280, 4096, 10, 128},  {512, 128, 16, 64},
                                 {3072, 25600, 10, 128}, {3072, 25600, 8, 128}};
        for (const auto& s : shapes)
            run(image, 257, s[1], s[0], s[2], s[3], (s[1] == 25600 || s[1] == 5120) ? OUT_F32 : OUT_BF16);
        run(image, 2048, 512, 5120, 10, 64, OUT_F32);
    }
    check(cudaLibraryUnload(image));
}
