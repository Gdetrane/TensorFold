// Build for the test GPU's architecture. No arguments runs the strips and expert checks.
// The lanes suite takes a dense3 fatbin and compares against its materialized unpacked weights.
#include "pfdense.cu"
#include "x3ld_epi.cu"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CUDA(call)                                                                                                     \
    do {                                                                                                               \
        cudaError_t err = (call);                                                                                      \
        if (err != cudaSuccess) {                                                                                      \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(err));                     \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)

template <class T> struct Buffer {
    T* p;
    size_t size;
    explicit Buffer(size_t n) : size(n) {
        CUDA(cudaMallocManaged(&p, n * sizeof(T)));
        std::memset(p, 0, n * sizeof(T));
    }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    T& operator[](size_t i) { return p[i]; }
};

static std::mt19937 rng(23);

static half halfBits(uint16_t bits) {
    half h;
    std::memcpy(&h, &bits, 2);
    return h;
}

static void weights(uint32_t* packed, half* plain, int k, int n, int k2, bool strips) {
    for (int kt = 0; kt < k / 16; ++kt)
        for (int nt = 0; nt < n / 16; ++nt) {
            int tile = strips ? (nt / 8 * (k / 16) + kt) * 8 + nt % 8 : kt * (n / 16) + nt;
            uint32_t* words = packed + tile * 4 * k2;
            for (int i = 0; i < 4 * k2; ++i)
                words[i] = rng();
            for (int v = 0; v < 256; ++v) {
                uint32_t state = 0;
                for (int b = 0; b < 16; ++b) {
                    int bit = ((v + 1) * k2 / 2 - 16 + b + 128 * k2) % (128 * k2);
                    state = 2 * state + ((words[bit / 32] >> (31 - bit % 32)) & 1);
                }
                uint32_t mix = state * 0x83dcd12du;
                int sum = 0;
                for (int j = 0; j < 4; ++j)
                    sum += (mix >> (8 * j)) & 255;
                float val = std::fma(float(halfBits(0x6400 + sum)), float(halfBits(0x1eee)), float(halfBits(0xc931)));
                int lane = v / 8, j = v % 8;
                int row = kt * 16 + 2 * (lane % 4) + j % 2 + 8 * ((j / 2) % 2);
                int col = nt * 16 + lane / 4 + 8 * (j / 4);
                plain[row * n + col] = __float2half_rn(val);
            }
        }
}

// One reference warp computes a single row's n8 tile directly from the host-decoded matrix.
// The expert rank sums four independent K ranges per split. Dense has one ascending chain.
__global__ void plainDot(const half* x, half* const* matrices, const int* pick, float* z, int rows, int k, int n,
                         int splits, int parts) {
    int lane = threadIdx.x, row = blockIdx.y, col = 8 * blockIdx.x, split = blockIdx.z;
    int expert = pick ? pick[row] : 0;
    if (expert < 0)
        return;
    const half* w = matrices[expert];
    float sum[4] = {};
    int range = k / (parts * splits);
    for (int part = 0; part < parts; ++part) {
        float acc[4] = {};
        int start = (split * parts + part) * range;
        for (int base = start; base < start + range; base += 16) {
            uint32_t a[4], b[2];
            for (int h = 0; h < 2; ++h) {
                int kk = base + 8 * h + 2 * (lane % 4);
                const half* xr = x + row * k + kk;
                a[2 * h] = a[2 * h + 1] = *reinterpret_cast<const uint32_t*>(xr);
                const half* wc = w + kk * n + col + lane / 4;
                half2 pair = __halves2half2(wc[0], wc[n]);
                b[h] = *reinterpret_cast<uint32_t*>(&pair);
            }
            qmm_frag::mma_f16_v(acc, a, b);
        }
        for (int j = 0; j < 4; ++j)
            sum[j] = part ? sum[j] + acc[j] : acc[j];
    }
    if (lane < 4)
        for (int j = 0; j < 2; ++j)
            z[(split * rows + row) * n + col + 2 * lane + j] = sum[j];
}

__global__ void plainHad(const float* z, float* y, int n) {
    int lane = threadIdx.x, base = blockIdx.y * n + blockIdx.x * 8;
    float acc[4] = {};
    for (int part = 0; part < 2; ++part)
        for (int k = 0; k < 128; k += 16) {
            uint32_t a[4], b[2];
            for (int h = 0; h < 2; ++h) {
                int kk = k + 8 * h + 2 * (lane % 4);
                __nv_bfloat16 av[2], bv[2];
                for (int j = 0; j < 2; ++j) {
                    float v = z[blockIdx.y * n + (blockIdx.x / 16) * 128 + kk + j];
                    auto top = __float2bfloat16_rn(v);
                    av[j] = part ? __float2bfloat16_rn(v - __bfloat162float(top)) : top;
                    bv[j] = __float2bfloat16_rn(__popc((kk + j) & (8 * blockIdx.x + lane / 4)) & 1 ? -1.f : 1.f);
                }
                a[2 * h] = a[2 * h + 1] = *reinterpret_cast<uint32_t*>(av);
                b[h] = *reinterpret_cast<uint32_t*>(bv);
            }
            qmm_frag::mma_v(acc, a, b);
        }
    if (lane < 4)
        for (int j = 0; j < 2; ++j)
            y[base + 2 * lane + j] = acc[j];
}

struct Metrics {
    double max_abs = 0, dot = 0, aa = 0, bb = 0;
    size_t mismatches = 0, rows = 0, top1 = 0;
    void row(const float* a, const float* b, int n) {
        ++rows;
        top1 += std::max_element(a, a + n) - a == std::max_element(b, b + n) - b;
        for (int j = 0; j < n; ++j) {
            mismatches += std::memcmp(a + j, b + j, 4) != 0;
            max_abs = std::max(max_abs, std::abs(double(a[j]) - b[j]));
            dot += double(a[j]) * b[j];
            aa += double(a[j]) * a[j];
            bb += double(b[j]) * b[j];
        }
    }
    void check(const char* name) {
        printf("%s: max_abs=%.9g cosine=%.12f top1=%zu/%zu bit_mismatches=%zu\n", name, max_abs,
               dot / std::sqrt(aa * bb), top1, rows, mismatches);
        if (mismatches || top1 != rows || aa == 0)
            exit(1);
    }
};

template <int K2> static void dense(Metrics& metrics) {
    constexpr int m = 131, k = 128, n = 256, os = n + 4;
    Buffer<uint32_t> packed(k * n * K2 / 64);
    Buffer<half> w(k * n), x(m * k), sv(n);
    Buffer<half*> wp(1);
    wp[0] = w.p;
    Buffer<float> z(m * n), ref(m * n), out(m * os);
    Buffer<__nv_bfloat16> bout(m * os);
    weights(packed.p, w.p, k, n, K2, true);
    // Small dyadic rows keep the Turing-only BF16-to-FP16 conversion exact, including the residual.
    for (int r = 0; r < m; ++r)
        for (int j = 0; j < k; ++j)
            x[r * k + j] = j % 32 == r % 32 ? float(int(rng() % 7) - 3) : 0.f;
    for (int j = 0; j < n; ++j)
        sv[j] = .5f + float(j % 7) / 8;
    plainDot<<<dim3(n / 8, m), 32>>>(x.p, wp.p, nullptr, z.p, m, k, n, 1, 1);
    plainHad<<<dim3(n / 8, m), 32>>>(z.p, ref.p, n);
    CUDA(cudaDeviceSynchronize());
    constexpr int shared = Lay<K2, Tile>::SMEM;
    static_assert(shared == 40960 + 768 * K2);
    auto fn = []() {
        if constexpr (K2 == 6)
            return dsv41_pfdense_k6;
        if constexpr (K2 == 8)
            return dsv41_pfdense_k8;
        if constexpr (K2 == 10)
            return dsv41_pfdense_k10;
        if constexpr (K2 == 12)
            return dsv41_pfdense_k12;
        return dsv41_pfdense_k16;
    }();
    CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    for (int ty : {OUT_BF16, OUT_F32}) {
        std::fill_n(out.p, out.size, -123.f);
        std::fill_n(bout.p, bout.size, __float2bfloat16(-123.f));
        Args a{x.p,
               packed.p,
               32 * K2,
               (k / 16) * 32 * K2,
               sv.p,
               nullptr,
               ty == OUT_F32 ? (void*)out.p : (void*)bout.p,
               os,
               m,
               k,
               n,
               8,
               ty};
        void* args[] = {&a};
        CUDA(cudaLaunchKernel((const void*)fn, ((m + 127) / 128) * (n / 128), 256, args, shared, nullptr));
        CUDA(cudaDeviceSynchronize());
        for (int r = 0; r < m; ++r) {
            float want[n], got[n];
            for (int j = 0; j < n; ++j) {
                float v = ref[r * n + j] * tf_exl3::HAD_SCALE * float(sv[j]);
                want[j] = ty == OUT_F32 ? v : __bfloat162float(__float2bfloat16_rn(v));
                got[j] = ty == OUT_F32 ? out[r * os + j] : __bfloat162float(bout[r * os + j]);
            }
            metrics.row(want, got, n);
            for (int j = n; j < os; ++j)
                if ((ty == OUT_F32 ? out[r * os + j] : float(bout[r * os + j])) != -123.f)
                    exit(2);
        }
    }
}

static void had(float* x) {
    for (int stride = 1; stride < 128; stride *= 2)
        for (int i = 0; i < 128; ++i)
            if (!(i & stride)) {
                float a = x[i], b = x[i + stride];
                x[i] = a + b;
                x[i + stride] = a - b;
            }
}

// The gate/up epilogue loop from r23b grouped_cp_kernel<EPI=1>, run on the
// separately materialized split sums. Its fused scale/butterfly can round differently
// from experts.cu's standalone epilogue at the fp16 boundary.
__global__ void legacyGate(const float* Z, const int* members, int maxm, int slots, int P, int N, int SK,
                           const dsv41_x3ld_epi::Epi ep) {
    const int u = blockIdx.x, e = u, by = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int cu = __syncthreads_count(threadIdx.x < maxm && members[u * maxm + threadIdx.x] >= 0);
    const int n = by * 128 + 4 * lane;
    for (int m = warp; m < cu; m += 4) {
        const int code = members[u * maxm + m];
        const int p = (code >> 5) * slots + (code & 31);
        float gv[4], uv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sg = 0.f, su = 0.f;
            for (int s = 0; s < SK; ++s) {
                sg += __ldcg(Z + ((size_t)(0 * SK + s) * P + p) * N + n + j);
                su += __ldcg(Z + ((size_t)(1 * SK + s) * P + p) * N + n + j);
            }
            gv[j] = sg;
            uv[j] = su;
        }
        tf_exl3::fwht128(gv, lane);
        tf_exl3::fwht128(uv, lane);
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float act;
            if (ep.act_mode == 0) {
                float gg = fminf(
                    dsv41_x3ld_epi::bf16r(gv[j] * tf_exl3::HAD_SCALE * __half2float(ep.svh_g[(size_t)e * N + n + j])),
                    ep.limit);
                float uu = fminf(fmaxf(dsv41_x3ld_epi::bf16r(uv[j] * tf_exl3::HAD_SCALE *
                                                             __half2float(ep.svh_u[(size_t)e * N + n + j])),
                                       -ep.limit),
                                 ep.limit);
                act = dsv41_x3ld_epi::bf16r(dsv41_x3ld_epi::bf16r(gg / (1.f + expf(-gg))) * uu);
            } else {
                float gg = fminf(gv[j] * tf_exl3::HAD_SCALE * __half2float(ep.svh_g[(size_t)e * N + n + j]), ep.limit);
                float uu =
                    fminf(fmaxf(uv[j] * tf_exl3::HAD_SCALE * __half2float(ep.svh_u[(size_t)e * N + n + j]), -ep.limit),
                          ep.limit);
                act = gg / (1.f + expf(-gg)) * uu;
            }
            v[j] = act * __half2float(ep.suh_d[(size_t)e * N + n + j]);
        }
        tf_exl3::fwht128(v, lane);
        half* o = ep.xd + (size_t)p * N + n;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            o[j] = __float2half_rn(v[j] * tf_exl3::HAD_SCALE);
    }
}

static void experts(int rows, int slots, int k2, Metrics& partials, Metrics& intermediate, Metrics& final) {
    using namespace dsv41_x3ld_epi;
    constexpr int e = 3, d = 768, width = 256, sk = 4, size = d * width;
    int p = rows * slots;
    Buffer<uint32_t> packed(3 * e * size / 4); // enough for K2=16
    Buffer<half> w(3 * e * size), x(2 * p * d), scales(3 * e * width + e * d), xd(p * width), refxd(p * width);
    Buffer<int64_t> tp(3 * e);
    Buffer<half*> wp(3 * e);
    Buffer<int> bits(3 * e), pick(p), members(e * rows), ids(e), count(1), gu(e * width / 128), dn(rows * d / 128);
    Buffer<float> z(2 * sk * p * width), refz(z.size), y(p * d), refy(p * d), out(rows * d), wts(p);
    for (int m = 0; m < 3; ++m)
        for (int i = 0; i < e; ++i) {
            int at = m * e + i;
            bits[at] = 2 + (k2 - 2 + 3 * m + i) % 9;
            tp[at] = (int64_t)(packed.p + at * size / 4);
            wp[at] = w.p + at * size;
            weights((uint32_t*)tp[at], wp[at], m == 2 ? width : d, m == 2 ? d : width, bits[at], false);
        }
    for (size_t j = 0; j < x.size; ++j)
        x[j] = float(int(rng() % 9) - 4) / 32;
    for (size_t j = 0; j < scales.size; ++j)
        scales[j] = .5f + float(rng() % 5) / 8;
    std::fill_n(members.p, members.size, -1);
    std::vector<int> used(e);
    for (int r = 0; r < rows; ++r)
        for (int q = 0; q < slots; ++q) {
            int j = r * slots + q, expert = (q == 0 ? 0 : (r + q - 1) % 2 + 1);
            // Each row has distinct live experts. Partially unrouted slots retain a nonzero pre-existing y.
            if (q == 2 && (r % 3) == 0)
                expert = -1;
            pick[j] = expert;
            if (expert >= 0)
                members[expert * rows + used[expert]++] = r * 32 + q;
            wts[j] = .25f + .125f * q;
        }
    for (int i = 0; i < e; ++i)
        ids[i] = i;
    count[0] = e;
    Epi gate{};
    gate.pick = pick.p;
    gate.E = e;
    gate.svh_g = scales.p;
    gate.svh_u = scales.p + e * width;
    gate.suh_d = scales.p + 2 * e * width;
    gate.xd = xd.p;
    gate.limit = 1.25f;
    gate.act_mode = 1;
    gate.cnt = gu.p;
    Epi down{};
    down.pick = pick.p;
    down.E = e;
    down.svh_d = scales.p + 3 * e * width;
    down.y = y.p;
    down.wts = wts.p;
    down.out = out.p;
    down.cnt = dn.p;
    down.store_y = 1;
    for (int m = 0; m < 2; ++m)
        plainDot<<<dim3(width / 8, p, sk), 32>>>(x.p + m * p * d, wp.p + m * e, pick.p, refz.p + m * sk * p * width, p,
                                                 d, width, sk, 4);
    Epi reference = gate;
    reference.xd = refxd.p;
    legacyGate<<<dim3(e, width / 128), 128>>>(refz.p, members.p, rows, slots, p, width, sk, reference);
    CUDA(cudaDeviceSynchronize());
    for (int repeat = 0; repeat < 2; ++repeat) {
        std::fill_n(y.p, y.size, 2.f);
        std::fill_n(out.p, out.size, -123.f);
        dsv41_x3ld_gu<<<5, 128>>>(x.p, x.p + p * d, tp.p, tp.p + e, bits.p, bits.p + e, ids.p, count.p, members.p, z.p,
                                  d, width, p, sk, rows, slots, gate);
        dsv41_x3ld_down<<<5, 128>>>(xd.p, xd.p, tp.p + 2 * e, tp.p + 2 * e, bits.p + 2 * e, bits.p + 2 * e, ids.p,
                                    count.p, members.p, z.p, width, d, p, 1, rows, slots, down);
        CUDA(cudaDeviceSynchronize());
        for (int j = 0; j < p; ++j)
            if (pick[j] >= 0) {
                float want[width], got[width];
                for (int m = 0; m < 2; ++m)
                    for (int s = 0; s < sk; ++s) {
                        int base = ((m * sk + s) * p + j) * width;
                        partials.row(refz.p + base, z.p + base, width);
                    }
                for (int c = 0; c < width; ++c) {
                    want[c] = float(refxd[j * width + c]);
                    got[c] = float(xd[j * width + c]);
                }
                intermediate.row(want, got, width);
            }
        plainDot<<<dim3(d / 8, p), 32>>>(refxd.p, wp.p + 2 * e, pick.p, refy.p, p, width, d, 1, 4);
        CUDA(cudaDeviceSynchronize());
        for (int j = 0; j < p; ++j) {
            if (pick[j] < 0) {
                std::fill_n(refy.p + j * d, d, 2.f);
                continue;
            }
            for (int b = 0; b < d; b += 128)
                had(refy.p + j * d + b);
            for (int c = 0; c < d; ++c)
                refy[j * d + c] *= tf_exl3::HAD_SCALE; // preserve the two mul.rn
            for (int c = 0; c < d; ++c)
                refy[j * d + c] *= float(down.svh_d[pick[j] * d + c]);
        }
        for (int r = 0; r < rows; ++r) {
            float want[d]{};
            for (int q = 0; q < slots; ++q)
                for (int c = 0; c < d; ++c)
                    want[c] = std::fma(wts[r * slots + q], refy[(r * slots + q) * d + c], want[c]);
            final.row(want, out.p + r * d, d);
        }
        for (const auto* counters : {&gu, &dn})
            for (size_t i = 0; i < counters->size; ++i)
                if (counters->p[i]) {
                    fprintf(stderr, "ticket remained set\n");
                    exit(2);
                }
    }
}

// Reuse the dense3 fatbin's actual in-place pack and plain [K,N] unpack. Check
// every decoded half before any MMA, independently of inputs and output rounding.
template<int K2>
__global__ void checkFragments(const uint32_t* words, const half* plain, int k, int n, int* bad) {
    const int nb = blockIdx.x, stage = blockIdx.y, lane = threadIdx.x % 32;
    const auto* w = words + (size_t(nb) * (k / 32) + stage) * 64 * K2;
    for (int ti = threadIdx.x / 32; ti < 16; ti += blockDim.x / 32) {
        uint4 b = frag_lanes<K2>(w, ti, lane);
        const uint32_t halves[] = {b.x, b.y, b.z, b.w};
        for (int v = 0; v < 8; ++v) {
            int row = stage * 32 + ti / 8 * 16 + 2 * (lane % 4) + v % 2 + 8 * (v / 2 % 2);
            int col = nb * 128 + ti % 8 * 16 + lane / 4 + 8 * (v / 4);
            if (uint16_t(halves[v / 2] >> (16 * (v % 2))) != __half_as_ushort(plain[size_t(row) * n + col]))
                atomicExch(bad, 1);
        }
    }
}

// Compare raw output bits, including two padding columns and a trailing guard row.
// Cycling coprime reference rows makes the largest TP2 head affordable on Turing.
constexpr int ref_rows = 17;
__global__ void checkRows(Args a, const float* ref, int* bad) {
    int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= a.o_stride) return;
    unsigned want = 0xa5a5a5a5;
    if (row < a.M && col < a.N) {
        float v = ref[(row % ref_rows) * a.N + col] * HAD_SCALE * float(static_cast<const half*>(a.svh)[col]);
        want = a.out_type == OUT_F32 ? __float_as_uint(v) : __bfloat16_as_ushort(__float2bfloat16_rn(v));
        if (!isfinite(v)) atomicExch(bad, 1);
    }
    size_t at = row * a.o_stride + col;
    if (a.out_type == OUT_F32 ? static_cast<unsigned*>(a.out)[at] != want
                              : static_cast<uint16_t*>(a.out)[at] != uint16_t(want))
        atomicExch(bad, 1);
}

template<int K2>
static void lanes(cudaLibrary_t lib, const void* fn, int k, int n, const std::vector<int>& rows, bool from_file,
                  cudaLibrary_t candidate) {
    int max_m = *std::max_element(rows.begin(), rows.end()), os = n + 2;
    Buffer<uint32_t> words(size_t(k) * n * K2 / 64);
    Buffer<half> plain(size_t(k) * n), x(size_t(max_m) * k), sv(n);
    Buffer<half*> wp(1);
    wp[0] = plain.p;
    Buffer<float> z(ref_rows * n), ref(ref_rows * n), out(size_t(max_m + 1) * os);
    Buffer<int> bad(1);
    if (from_file) {
        if (fread(words.p, 4, words.size, stdin) != words.size || fread(sv.p, 2, n, stdin) != size_t(n)) exit(2);
    } else {
        for (size_t i = 0; i < words.size; ++i) words[i] = rng();
        for (int j = 0; j < n; ++j) sv[j] = .5f + float(j % 7) / 8;
    }
    for (int i = 0; i < ref_rows * k; ++i) x[i] = float(int(rng() % 17) - 8) / 8;
    for (int r = ref_rows; r < max_m; ++r)
        std::copy_n(x.p + (r % ref_rows) * k, k, x.p + r * k);

    cudaKernel_t pack, unpack;
    CUDA(cudaLibraryGetKernel(&pack, lib, ("pack_" + std::to_string(K2)).c_str()));
    CUDA(cudaLibraryGetKernel(&unpack, lib, ("unpack_" + std::to_string(K2)).c_str()));
    int64_t sk = 32 * K2, sn = sk * (k / 16);
    void* pack_args[] = {&words.p};
    void* unpack_args[] = {&words.p, &plain.p, &n, &sk, &sn};
    CUDA(cudaLaunchKernel(pack, words.size / (sk * (K2 == 16 ? 1 : 2)), 128, pack_args, 0, nullptr));
    CUDA(cudaLaunchKernel(unpack, dim3(n / 16, k / 16), 32, unpack_args, 0, nullptr));
    checkFragments<K2><<<dim3(n / 128, k / 32), 256>>>(words.p, plain.p, k, n, bad.p);
    plainDot<<<dim3(n / 8, ref_rows), 32>>>(x.p, wp.p, nullptr, z.p, ref_rows, k, n, 1, 1);
    plainHad<<<dim3(n / 8, ref_rows), 32>>>(z.p, ref.p, n);
    CUDA(cudaDeviceSynchronize());
    if (bad[0]) { fprintf(stderr, "lane fragment differs from dense3 unpack\n"); exit(1); }
    const int shared = Lay<K2, Tile>::SMEM;
    if (candidate) {
        cudaKernel_t fallback;
        CUDA(cudaLibraryGetKernel(&fallback, candidate, ("dsv41_pfdense_lanes_k" + std::to_string(K2)).c_str()));
        fn = fallback;
    }
    CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    const bool narrow = (k == 5120 && (n == 512 || n == 1280)) || (k == 4096 && n == 1024);
    const bool wide = (k == 1280 && n == 16384) || (k == 4096 && n == 5120);
    cudaKernel_t direct = nullptr;
    if (candidate && (narrow || wide)) {
        const char* prefix = narrow ? "dsv41_pfdense_narrow_k" : "dsv41_pfdense_wide_k";
        CUDA(cudaLibraryGetKernel(&direct, candidate, (prefix + std::to_string(K2)).c_str()));
    }
    for (int m : rows) {
        const bool use_direct = direct && m >= 256;
        const int bm = use_direct && narrow ? Narrow::BM : Tile::BM;
        const int bytes = use_direct ? (narrow ? std::max(Lay<K2, Narrow>::RING, Lay<K2, Narrow>::EPI)
                                                : std::max(Lay<K2, Wide>::RING, Lay<K2, Wide>::EPI)) : shared;
        for (int ty : {OUT_BF16, OUT_F32}) {
            Args a{x.p, words.p, sk, sn, sv.p, nullptr, out.p, os, m, k, n, 8, ty};
            void* args[] = {&a};
            CUDA(cudaMemset(out.p, 0xa5, size_t(m + 1) * os * (ty == OUT_F32 ? 4 : 2)));
            CUDA(cudaLaunchKernel(use_direct ? direct : fn, ((m + bm - 1) / bm) * (n / 128), 256, args, bytes, nullptr));
            checkRows<<<dim3((os + 255) / 256, m + 1), 256>>>(a, ref.p, bad.p);
            CUDA(cudaDeviceSynchronize());
            if (bad[0]) { fprintf(stderr, "output/padding mismatch M=%d type=%d\n", m, ty); exit(1); }
        }
        printf("lanes K2=%d K=%d N=%d M=%d BF16+FP32 bit_mismatches=0\n", K2, k, n, m);
    }
}

int main(int argc, char** argv) {
    if (argc > 1) {
        if (argc < 7) { fprintf(stderr, "parity DENSE3.fatbin K2 K N {random|stdin} [--v2 IMAGE] M...\n"); return 2; }
        cudaLibrary_t lib;
        CUDA(cudaLibraryLoadFromFile(&lib, argv[1], nullptr, nullptr, 0, nullptr, nullptr, 0));
        int k = atoi(argv[3]), n = atoi(argv[4]);
        bool from_file = !strcmp(argv[5], "stdin");
        if ((!from_file && strcmp(argv[5], "random")) || k <= 0 || k % 128 || n <= 0 || n % 128) return 2;
        std::vector<int> rows;
        cudaLibrary_t candidate = nullptr;
        if (!strcmp(argv[6], "--v2")) {
            if (argc < 9) return 2;
            CUDA(cudaLibraryLoadFromFile(&candidate, argv[7], nullptr, nullptr, 0, nullptr, nullptr, 0));
        }
        for (int i = candidate ? 8 : 6; i < argc; ++i) {
            int m = atoi(argv[i]);
            if (m < ref_rows) return 2;
            rows.push_back(m);
        }
        switch (atoi(argv[2])) {
#define CHECK(K2) case K2: lanes<K2>(lib, (const void*)dsv41_pfdense_lanes_k##K2, k, n, rows, from_file, candidate); break;
            CHECK(6) CHECK(8) CHECK(10) CHECK(12) CHECK(16)
#undef CHECK
            default: return 2;
        }
        if (candidate) CUDA(cudaLibraryUnload(candidate));
        CUDA(cudaLibraryUnload(lib));
        return 0;
    }
    Metrics pf, partials, gu, down;
    dense<6>(pf);
    dense<8>(pf);
    dense<10>(pf);
    dense<12>(pf);
    dense<16>(pf);
    pf.check("pfdense");
    for (int k2 = 2; k2 <= 10; ++k2)
        experts(k2 % 2 ? 19 : 5, 3, k2, partials, gu, down);
    partials.check("x3ld split sums");
    gu.check("x3ld rotated gate/up");
    down.check("x3ld down/combine");
}
