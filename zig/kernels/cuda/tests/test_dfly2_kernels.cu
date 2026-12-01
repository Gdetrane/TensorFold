// nvcc -O3 --ftz=false -std=c++17 -arch=sm_75 test_dfly2_kernels.cu -o /tmp/test_dfly2
// /tmp/test_dfly2                        # deterministic FP64 oracles, graph replay
// /tmp/test_dfly2 --moe-parity           # full TP2 shapes, bitwise CPU and solo oracles
// /tmp/test_dfly2 --moe-profile BASE/cubins  # paired one- and three-layer graphs plus stage timings
// /tmp/test_dfly2 --fixtures DIR [BASE/cubins]  # Track A goldens and optional exact frozen gate comparison
// /tmp/test_dfly2 --bench-grouped       # paired CUDA graph medians at R=6,24; uniform and Zipf(1)
// /tmp/test_dfly2 --compare BASE/cubins # alternate frozen and compiled kernels with the same descriptor ABI
// /tmp/test_dfly2 --bench-gate BASE/cubins # compare both gate paths across accumulator precisions
// GB/s uses logical tensor bytes or packed weights per tile. The CUDA events time graph replay.
// Build with -arch=sm_121a for GB10. --bench [N] uses TP2 shapes with 1..16 streams.
#include "../dsv41_mxfp4_moe.cu"
#include "../dsv41_dfly2.cu"
#include "../dsv41_torch.cu" // deployed vectorized torch-order mean for the RMS parity check
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

using B = __nv_bfloat16;
template <class T> using Vec = std::vector<T>;
static cudaStream_t stream;
static int passed, failed;
static std::mt19937 rng(513);

static void check(cudaError_t err, const char* op, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s: %s\n", line, op, cudaGetErrorString(err));
        std::exit(1);
    }
}
#define CU(expr) check((expr), #expr, __LINE__)
static void require(bool ok, const std::string& label) {
    if (ok)
        ++passed;
    else {
        ++failed;
        std::fprintf(stderr, "FAIL %s\n", label.c_str());
    }
}

template <class T> struct Device {
    T* p;
    size_t n;
    explicit Device(size_t count) : n(count) { CU(cudaMalloc(&p, n * sizeof(T))); }
    explicit Device(const Vec<T>& v) : Device(v.size()) { write(v); }
    void write(const Vec<T>& v) {
        if (v.size() != n)
            std::abort();
        // A pageable H2D copy on the default stream can still be in flight
        // when a graph starts on our nonblocking stream.
        CU(cudaMemcpyAsync(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice, stream));
        CU(cudaStreamSynchronize(stream));
    }
    Vec<T> read() const {
        Vec<T> v(n);
        CU(cudaMemcpyAsync(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, stream));
        CU(cudaStreamSynchronize(stream));
        return v;
    }
    ~Device() { CU(cudaFree(p)); }
    Device(const Device&) = delete;
};

template <class Launch> static void replay(Launch launch) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch();
    CU(cudaGetLastError());
    CU(cudaStreamEndCapture(stream, &graph));
    CU(cudaGraphInstantiate(&exec, graph, 0));
    CU(cudaGraphLaunch(exec, stream));
    CU(cudaStreamSynchronize(stream));
    CU(cudaGraphExecDestroy(exec));
    CU(cudaGraphDestroy(graph));
}

static float uniform(float magnitude) {
    return std::uniform_real_distribution<float>(-magnitude, magnitude)(rng);
}
static Vec<B> bf_random(int n, float magnitude) {
    Vec<B> v(n);
    for (auto& x : v)
        x = __float2bfloat16_rn(uniform(magnitude));
    return v;
}
static double bf_round(double x) { return __bfloat162float(__double2bfloat16(x)); }

template <class T> static double max_diff(const Vec<T>& actual, const Vec<double>& expected) {
    if (actual.size() != expected.size())
        std::abort();
    double err = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        double diff = std::abs(double(actual[i]) - expected[i]);
        if (!std::isfinite(diff))
            return INFINITY;
        err = std::max(err, diff);
    }
    return err;
}
template <class T>
static void compare(const std::string& label, const Vec<T>& actual, const Vec<double>& expected, double limit) {
    double err = max_diff(actual, expected);
    long double xy = 0, xx = 0, yy = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        long double a = double(actual[i]), b = expected[i];
        xx += a * a;
        xy += a * b;
        yy += b * b;
    }
    std::printf("%-33s n=%zu max_abs=%.17g cosine=%.18Lg\n", label.c_str(), actual.size(), err,
                xy / std::sqrt(xx * yy));
    if (!(err < limit)) {
        int shown = 0;
        for (size_t i = 0; i < expected.size() && shown < 4; ++i)
            if (std::abs(double(actual[i]) - expected[i]) >= limit) {
                std::printf("  index=%zu got=%.12g ref=%.12g\n", i, double(actual[i]), expected[i]);
                ++shown;
            }
    }
    require(err < limit, label);
}
static void negative(const char* label, double err) {
    std::printf("control %-25s max_abs=%.9g\n", label, err);
    require(std::isfinite(err) && err > .01, label);
}

// Generate logical matrices and their independent FP64 weights before serializing
// the individual K stripes. Dense reference matvecs never index the striped image.
struct Pack {
    int rows, k, projections;
    Vec<uint8_t> code, scale;
    Vec<double> weights;
    Pack(int rows, int k, int projections, int exponent)
        : rows(rows), k(k), projections(projections), weights(size_t(rows) * k * projections) {
        constexpr double lut[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
        for (int r = 0; r < rows; ++r)
            for (int start = 0; start < k; start += 256)
                for (int p = 0; p < projections; ++p)
                    for (int c = start; c < std::min(start + 256, k); c += 32) {
                        uint8_t s = exponent + rng() % 4;
                        scale.push_back(s);
                        for (int j = 0; j < 32; j += 2) {
                            int even = rng() % 16, odd = rng() % 16;
                            code.push_back(even | (odd << 4));
                            double* dst = &weights[(size_t(r) * projections + p) * k + c + j];
                            dst[0] = std::ldexp(lut[even % 8], s - 127) * (even & 8 ? -1 : 1);
                            dst[1] = std::ldexp(lut[odd % 8], s - 127) * (odd & 8 ? -1 : 1);
                        }
                    }
    }
    double dot(int row, int proj, const B* x) const {
        const double* w = &weights[(size_t(row) * projections + proj) * k];
        double sum = 0;
        for (int c = 0; c < k; ++c)
            sum += double(x[c]) * w[c];
        return sum;
    }
};

static void test_linear() {
    constexpr int k = 1152, n = 19, m = 32;
    Pack w(n, k, 1, 120);
    auto x = bf_random(m * k, 1);
    Device<B> dx(x), bf(m * n);
    Device<uint8_t> codes(w.code), scales(w.scale);
    Device<float> fp(m * n);
    Vec<double> ref(m * n), rounded(m * n);
    for (int r = 0; r < m; ++r)
        for (int o = 0; o < n; ++o) {
            ref[r * n + o] = w.dot(o, 0, &x[r * k]);
            rounded[r * n + o] = bf_round(ref[r * n + o]);
        }
    auto run = [&](void* out, int f32) {
        replay([&] {
            tf_mxfp4_linear_kernel<<<dim3((n + 7) / 8, m), 256, k / 32 * 68, stream>>>(dx.p, codes.p, scales.p,
                                                                                       out, k, n, f32);
        });
    };
    run(fp.p, 1);
    compare("linear FP32", fp.read(), ref, 1e-4);
    run(bf.p, 0);
    compare("linear BF16", bf.read(), rounded, 1e-2);
    auto flipped = w.code;
    for (auto& b : flipped)
        b = (b >> 4) | (b << 4);
    codes.write(flipped);
    run(fp.p, 1);
    negative("swapped nibbles", max_diff(fp.read(), ref));
    codes.write(w.code);
    auto wrong = w.scale;
    for (auto& s : wrong)
        ++s;
    scales.write(wrong);
    run(fp.p, 1);
    negative("wrong E8M0 bias", max_diff(fp.read(), ref));

    // One term, exactly +1 * +1. Check the entire special-scale result bitwise.
    Vec<B> one(32, B(0.f));
    one[0] = B(1.f);
    Vec<uint8_t> tiny(3 * 16, 0);
    tiny[0] = tiny[16] = tiny[32] = 2;
    Device<B> a(one);
    Device<uint8_t> c(tiny), s(Vec<uint8_t>{0, 254, 255});
    Device<float> dst(3);
    replay([&] { tf_mxfp4_linear_kernel<<<1, 256, 68, stream>>>(a.p, c.p, s.p, dst.p, 32, 3, 1); });
    auto got = dst.read();
    require(got[0] == std::ldexp(1.f, -127) && got[1] == std::ldexp(1.f, 127) && std::isnan(got[2]),
            "E8M0 0,254,255");
    // Track A's first checkpoint byte is 0x93 with scale 0x79. Select each nibble in turn.
    Vec<B> selectors(2 * 32, B(0.f));
    selectors[0] = selectors[32 + 1] = B(1.f);
    Vec<uint8_t> first_group(16, 0);
    first_group[0] = 0x93;
    Device<B> inputs(selectors);
    Device<uint8_t> packed(first_group), exponent(Vec<uint8_t>{0x79});
    Device<float> decoded(2);
    replay([&] {
        tf_mxfp4_linear_kernel<<<dim3(1, 2), 256, 68, stream>>>(inputs.p, packed.p, exponent.p, decoded.p,
                                                               32, 1, 1);
    });
    require(decoded.read() == Vec<float>{0.0234375f, -0.0078125f}, "checkpoint E2M1 pair 0x93 at scale 0x79");
    // 32 x 2^127 activations, weight 6 x 2^-127. Applying the tiny group scale
    // after an ordinary FP32 dot would already have overflowed the accumulator.
    a.write(Vec<B>(32, B(0x1p127f)));
    c.write(Vec<uint8_t>(3 * 16, 0x77));
    replay([&] { tf_mxfp4_linear_kernel<<<1, 256, 68, stream>>>(a.p, c.p, s.p, dst.p, 32, 3, 1); });
    require(dst.read()[0] == 192.f, "E8M0 minimum scale with large finite activations");
}

// Exercise the launch ABI used by B2, including the extra shared-expert column.
static void test_route() {
    constexpr int rows = 6, ne = 128, k = 3, stride = k + 1;
    Vec<float> logits(rows * ne), bias(ne, -8.f);
    for (int e : {1, 33, 65, 97, 127})
        bias[e] = 4.f;
    for (int e = 0; e < ne; ++e) {
        logits[e] = 0.f;                             // cross-warp bias ties
        logits[ne + e] = (e % 7) - 3.f;              // biased winners, unequal raw scores
        logits[2 * ne + e] = e == 126 ? 10000.f : -500.f;
        logits[3 * ne + e] = -200.f;                  // all raw FP32 scores underflow
        logits[4 * ne + e] = -90.f + e % 3;           // exercise the 1e-20 denominator term
        logits[5 * ne + e] = (e % 2) ? 21.f : 19.f;
    }
    Vec<int32_t> ids_ref(rows * stride, ne);
    Vec<double> w_ref(rows * stride, 1.);
    for (int r = 0; r < rows; ++r) {
        Vec<int> ids(ne);
        Vec<float> raw(ne);
        for (int e = 0; e < ne; ++e) {
            ids[e] = e;
            double x = logits[r * ne + e];
            raw[e] = std::sqrt(float(x > 20. ? x : std::log1p(std::exp(x))));
        }
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return raw[a] + bias[a] > raw[b] + bias[b]; });
        float total = raw[ids[0]] + raw[ids[1]] + raw[ids[2]];
        for (int j = 0; j < k; ++j) {
            ids_ref[r * stride + j] = ids[j];
            w_ref[r * stride + j] = bf_round(raw[ids[j]] / (total + 1e-20f) * 1.5f);
        }
    }
    Device<float> x(logits), b(bias), w(rows * stride);
    Device<int32_t> ids(rows * stride);
    replay([&] { tf_dfly_route_kernel<<<rows, 128, 0, stream>>>(x.p, b.p, ids.p, w.p, k); });
    require(ids.read() == ids_ref, "router exact expert IDs and shared column");
    compare("router unbiased weights", w.read(), w_ref, 1e-4);
}

// One ordered graph for all four stages; both grids and allocations depend only on shape.
struct GroupBuffers {
    Device<int32_t> work;
    Device<float> partial;
    GroupBuffers(int pairs, int d)
        : work(mxfp4::group_workspace_bytes(pairs) / sizeof(int32_t)), partial(pairs * d) {}
    void run(const B* x, const uint8_t* gu, const uint8_t* gs, const uint8_t* down, const uint8_t* ds,
             const int32_t* ids, const float* weights, const void* shared, int shared_f32, B* act, float* out, int rows,
             int d, int inter, int topk, int stride) {
        int pairs = rows * topk;
        tf_mxfp4_moe_prepare_kernel<<<1 + (rows * (d / 8) + 255) / 256, 256, 0, stream>>>(
            ids, work.p, rows, topk, stride, x, reinterpret_cast<uint4*>(partial.p), d);
        tf_mxfp4_moe_cached_gate_up_kernel<<<dim3((inter + 3) / 4, std::min(pairs, 8)), 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(partial.p), gu, gs, work.p, act, d, inter, topk, pairs);
        tf_mxfp4_moe_grouped_down_kernel<<<dim3((d + 31) / 32, pairs), 256, 4 * 64 * (inter / 32), stream>>>(
            act, down, ds, work.p, partial.p, d, inter);
        tf_mxfp4_moe_reduce_kernel<<<dim3((d + 255) / 256, rows), 256, 0, stream>>>(partial.p, weights, shared, out, d,
                                                                                    topk, stride, shared_f32);
    }
};

template <class T> static void bits(const std::string &label, const Vec<T> &a, const Vec<T> &b) {
    if (a.size() != b.size())
        std::abort();
    size_t mismatches = 0;
    for (size_t i = 0; i < a.size(); ++i)
        mismatches += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    std::printf("%s: %zu/%zu bitwise mismatches\n", label.c_str(), mismatches, a.size());
    require(mismatches == 0, label);
}

static void test_linear_add() {
    constexpr int k=1280,n=17;
    Pack w(n,k,1,119);
    Device<uint8_t> codes(w.code),scales(w.scale);
    double worst_fp=0,worst_bf=0;
    for (int rows=1; rows<=16; ++rows) {
        auto x=bf_random(rows*k,1.f);
        Device<B> dx(x),bf(rows*n);
        Device<float> fp(rows*n);
        Vec<float> residual(rows*(n+3));
        for (auto& v:residual) v=uniform(.5f);
        Vec<double> ref(rows*n),rounded(rows*n);
        for (int mode=0; mode<3; ++mode) {
            int stride=mode==1 ? 0 : n+3;
            for (int r=0; r<rows; ++r) for (int o=0; o<n; ++o) {
                float v=float(w.dot(o,0,&x[r*k]));
                if (mode==2 && o%3==0) residual[r*stride+o]=-v+0.0001f;
                if (mode) v+=residual[r*stride+o];
                ref[r*n+o]=v;
                rounded[r*n+o]=bf_round(v);
            }
            Device<float> pre(residual);
            replay([&] {
                for (int f32 : {0,1})
                    tf_mxfp4_linear_add_kernel<<<dim3((n+7)/8,(rows+1)/2),256,(rows==1?1:2)*68*(k/32),stream>>>(
                        dx.p,codes.p,scales.p,mode?pre.p:nullptr,f32?(void*)fp.p:(void*)bf.p,k,n,rows,stride,f32);
            });
            worst_fp=std::max(worst_fp,max_diff(fp.read(),ref));
            worst_bf=std::max(worst_bf,max_diff(bf.read(),rounded));
        }
    }
    std::printf("linear_add M=1..16 null/bias/strided incl cancellation max_abs FP32=%.9g BF16=%.9g\n",worst_fp,worst_bf);
    require(worst_fp<1e-4 && worst_bf<1e-2,"linear_add FP64 oracle");
}

static void test_silu_add() {
    constexpr int width=263,rows=5,count=rows*width;
    Vec<float> g(count),u(count),gh(count),uh(count);
    Vec<B> gb(count),ub(count);
    for (int i=0; i<count; ++i) {
        g[i]=uniform(13.f); u[i]=uniform(13.f);
        gh[i]=uniform(2.f); uh[i]=uniform(2.f);
        gb[i]=B(g[i]); ub[i]=B(u[i]);
    }
    Device<float> gate(g),up(u),hgate(gh),hup(uh),fp(count);
    Device<B> bgate(gb),bup(ub),bf(count);
    double worst_fp=0,worst_bf=0;
    for (int we : {0,1}) for (int clamp : {0,1}) for (int mask=0; mask<4; ++mask) for (int f32 : {0,1}) {
        replay([&] {
            tf_dfly_silu_mul_add_kernel<<<dim3((width+255)/256,rows),256,0,stream>>>(
                we?(void*)gate.p:(void*)bgate.p,we?(void*)up.p:(void*)bup.p,mask&1?hgate.p:nullptr,
                mask&2?hup.p:nullptr,f32?(void*)fp.p:(void*)bf.p,width,we,clamp,f32);
        });
        Vec<double> ref(count);
        for (int i=0; i<count; ++i) {
            double a=float((we?g[i]:float(gb[i]))+(mask&1?gh[i]:0.f));
            double b=float((we?u[i]:float(ub[i]))+(mask&2?uh[i]:0.f));
            if (!f32) { a=bf_round(a); b=bf_round(b); }
            if (clamp) { a=std::min(a,10.); b=std::clamp(b,-10.,10.); }
            double silu=a/(1.+std::exp(-a));
            ref[i]=f32 ? silu*b : bf_round(bf_round(silu)*b);
        }
        if (f32) worst_fp=std::max(worst_fp,max_diff(fp.read(),ref));
        else worst_bf=std::max(worst_bf,max_diff(bf.read(),ref));
    }
    std::printf("silu_mul_add FP64 oracle max_abs FP32=%.9g BF16=%.9g\n",worst_fp,worst_bf);
    require(worst_fp<1e-4 && worst_bf<1e-2,"silu_mul_add clamp,partials,dtypes");
}

static void test_dflash_rms() {
    constexpr float eps=1e-20f;
    for (int width : {1280,5120}) for (int rows : {1,4,16}) {
        int ldx=6*width,ldo=2*width;
        auto hx=bf_random(rows*ldx,4),hg=bf_random(width,1.f);
        std::fill(hx.begin(),hx.begin()+width/3,B(0.f));
        Device<B> x(hx),gain(hg),ones(Vec<B>(width,B(1.f))),unit(rows*width);
        Vec<B> initial(rows*ldo,B(41.f));
        Device<B> out(initial);
        int lanes=32;
        while (lanes*2<=width/4 && lanes*2*rows<=512) lanes*=2;
        replay([&] {
            tf_ds_rms_norm_kernel<<<rows,lanes,lanes*sizeof(float),stream>>>(
                x.p,ldx,ones.p,unit.p,width,rows,width,float(rows)/float(rows*width),eps);
        });
        auto normalized=unit.read();
        for (int offset : {0,1}) {
            auto expected=initial;
            for (int r=0; r<rows; ++r) for (int c=0; c<width; ++c) {
                double w=offset?bf_round(1.+float(hg[c])):float(hg[c]);
                expected[r*ldo+c]=B(float(bf_round(float(normalized[r*width+c])*w)));
            }
            replay([&] {
                tf_dfly_dflash_rmsnorm_kernel<<<rows,lanes,0,stream>>>(x.p,gain.p,out.p,width,ldx,ldo,eps,offset);
            });
            bits("DFlash norm + padding width="+std::to_string(width)+" rows="+std::to_string(rows)+
                 " offset="+std::to_string(offset),out.read(),expected);
        }
    }
}

static int rms_lanes_ref(int width, int rows) {
    int dim0 = width / 4;
    int d0 = 1;
    while (d0 * 2 <= dim0 && d0 * 2 <= 512) d0 *= 2;
    int d1 = 1;
    while (d1 * 2 <= rows && d1 * 2 <= 512) d1 *= 2;
    int bw = std::min(d0, 32);
    int bh = std::min(d1, 512 / bw);
    return std::min(d0, 512 / bh);
}

static void test_step_input() {
    constexpr int width = 5120, vocab = 64, max_n = 4;
    constexpr float eps = 1e-20f;
    auto table = bf_random(vocab * width, 2.f);
    auto pred = bf_random(max_n * 6 * width, 2.f);
    auto wn = bf_random(width, 1.f);
    auto we = bf_random(width, 1.f);
    Vec<int64_t> rope(max_n * 6);
    for (int i = 0; i < max_n * 6; ++i) rope[i] = 1000 + i * 3;
    Device<B> dtable(table), dpred(pred), dwn(wn), dwe(we);
    Device<int64_t> drope(rope);
    Device<uint32_t> invalid(1);

    // 1) Normal mode (jacobi=0) across n=1,4 and all 3 prebatch/joined configurations.
    for (int n : {1, 4}) {
        int lanes = rms_lanes_ref(width, n);
        Device<B> dnorm_h(6 * n * width);
        replay([&] {
            tf_dfly_dflash_slot_norm_kernel<<<dim3(n, 6), lanes, 0, stream>>>(
                dpred.p, dwn.p, dnorm_h.p, width, 6 * width, eps);
        });
        auto norm_h_ref = dnorm_h.read();
        for (int slot : {0, 1, 3, 5}) {
            Vec<int64_t> prev(n);
            for (int r = 0; r < n; ++r) prev[r] = (r * 13 + slot * 7) % vocab;
            Device<int64_t> dprev(prev), dpos(n);
            Vec<B> gathered_emb(n * width);
            for (int r = 0; r < n; ++r)
                std::copy_n(table.begin() + prev[r] * width, width, gathered_emb.begin() + r * width);
            Device<B> dgemb(gathered_emb), ref_emb(n * width), ref_h(n * width);
            replay([&] {
                tf_dfly_dflash_rmsnorm_kernel<<<n, lanes, 0, stream>>>(dgemb.p, dwe.p, ref_emb.p, width, width, width, eps, 0);
                tf_dfly_dflash_rmsnorm_kernel<<<n, lanes, 0, stream>>>(dpred.p + slot * width, dwn.p, ref_h.p, width, 6 * width, width, eps, 0);
            });
            auto want_emb = ref_emb.read();
            auto want_h = ref_h.read();
            Vec<B> want_joined(n * 2 * width);
            for (int r = 0; r < n; ++r) {
                std::copy_n(want_h.begin() + r * width, width, want_joined.begin() + 2 * r * width);
                std::copy_n(want_emb.begin() + r * width, width, want_joined.begin() + (2 * r + 1) * width);
            }
            for (int mode = 0; mode < 3; ++mode) {
                const bool use_norm_h = (mode != 2);
                const bool use_joined = (mode != 0);
                Device<B> out_emb(n * width), out_joined(n * 2 * width);
                invalid.write(Vec<uint32_t>{0});
                replay([&] {
                    tf_dfly_step_input_kernel<<<dim3(n, use_joined ? 2 : 1), lanes, 0, stream>>>(
                        dtable.p, vocab, dprev.p, drope.p, dpos.p, dpred.p,
                        use_norm_h ? dnorm_h.p : nullptr, dwn.p, dwe.p,
                        out_emb.p, use_joined ? out_joined.p : nullptr, invalid.p,
                        width, slot, 0, eps);
                });
                auto got_pos = dpos.read();
                bool pos_ok = invalid.read()[0] == 0;
                for (int r = 0; r < n; ++r) pos_ok &= (got_pos[r] == rope[r * 6 + slot]);
                require(pos_ok, "step_input pos/valid n=" + std::to_string(n) + " slot=" + std::to_string(slot));
                bits("step_input emb n=" + std::to_string(n) + " slot=" + std::to_string(slot) + " m=" + std::to_string(mode),
                     out_emb.read(), want_emb);
                if (use_joined) {
                    bits("step_input joined n=" + std::to_string(n) + " slot=" + std::to_string(slot) + " m=" + std::to_string(mode),
                         out_joined.read(), want_joined);
                }
            }
        }
    }

    // 2) Jacobi mode (jacobi=1) across m=1..5: must be bit-exact with serial n=1!
    int solo_lanes = rms_lanes_ref(width, 1);
    Device<B> dnorm_h1(6 * width);
    replay([&] {
        tf_dfly_dflash_slot_norm_kernel<<<dim3(1, 6), solo_lanes, 0, stream>>>(
            dpred.p, dwn.p, dnorm_h1.p, width, 6 * width, eps);
    });
    for (int slot : {1, 2, 4, 5}) {
        for (int m : {1, 2, 3, 4, 5}) {
            if (slot == 5 && m > 1) continue;
            Vec<int64_t> prev(m);
            for (int r = 0; r < m; ++r) prev[r] = (slot * 11 + r * 9) % vocab;
            Device<int64_t> dprev(prev), dpos(m);
            Vec<B> want_emb(m * width), want_joined(m * 2 * width);
            for (int r = 0; r < m; ++r) {
                int s = slot + (r != 0);
                Device<B> row_e(Vec<B>(table.begin() + prev[r] * width, table.begin() + (prev[r] + 1) * width));
                Device<B> out_e(width), out_h(width);
                replay([&] {
                    tf_dfly_dflash_rmsnorm_kernel<<<1, solo_lanes, 0, stream>>>(row_e.p, dwe.p, out_e.p, width, width, width, eps, 0);
                    tf_dfly_dflash_rmsnorm_kernel<<<1, solo_lanes, 0, stream>>>(dpred.p + s * width, dwn.p, out_h.p, width, 6 * width, width, eps, 0);
                });
                auto re = out_e.read(), rh = out_h.read();
                std::copy_n(re.begin(), width, want_emb.begin() + r * width);
                std::copy_n(rh.begin(), width, want_joined.begin() + 2 * r * width);
                std::copy_n(re.begin(), width, want_joined.begin() + (2 * r + 1) * width);
            }
            for (int use_norm_h : {0, 1}) {
                Device<B> out_emb(m * width), out_joined(m * 2 * width);
                invalid.write(Vec<uint32_t>{0});
                replay([&] {
                    tf_dfly_step_input_kernel<<<dim3(m, 2), solo_lanes, 0, stream>>>(
                        dtable.p, vocab, dprev.p, drope.p, dpos.p, dpred.p,
                        use_norm_h ? dnorm_h1.p : nullptr, dwn.p, dwe.p,
                        out_emb.p, out_joined.p, invalid.p, width, slot, 1, eps);
                });
                auto got_pos = dpos.read();
                bool pos_ok = invalid.read()[0] == 0;
                for (int r = 0; r < m; ++r) pos_ok &= (got_pos[r] == rope[slot + (r != 0)]);
                require(pos_ok, "step_input jacobi pos slot=" + std::to_string(slot) + " m=" + std::to_string(m));
                bits("step_input jacobi emb slot=" + std::to_string(slot) + " m=" + std::to_string(m) + " nh=" + std::to_string(use_norm_h),
                     out_emb.read(), want_emb);
                bits("step_input jacobi joined slot=" + std::to_string(slot) + " m=" + std::to_string(m) + " nh=" + std::to_string(use_norm_h),
                     out_joined.read(), want_joined);
            }
        }
    }
    // Out-of-bounds token flags invalid.
    Device<int64_t> bad_prev(Vec<int64_t>{vocab}), dpos1(1);
    Device<B> out1(width);
    invalid.write(Vec<uint32_t>{0});
    replay([&] {
        tf_dfly_step_input_kernel<<<dim3(1, 1), solo_lanes, 0, stream>>>(
            dtable.p, vocab, bad_prev.p, drope.p, dpos1.p, dpred.p,
            nullptr, dwn.p, dwe.p, out1.p, nullptr, invalid.p, width, 1, 1, eps);
    });
    require(invalid.read()[0] == 1u, "step_input rejects out-of-range token");
}

static void test_jacobi_gated() {
    constexpr int max_m = 5, slots = 6;
    auto q = bf_random(max_m * 32 * 512, 1.f);
    auto cache = bf_random(slots * 512, 1.f);
    auto bkeys = bf_random(max_m * 512, 1.f);
    auto ctx = bf_random(max_m * 32 * 512, 0.5f);
    auto gates_bf = bf_random(max_m * 32, 1.f);
    Vec<float> gates_f32(max_m * 32), rel(32 * 16), bias(32 * 16), sink(32);
    for (auto& g : gates_f32) g = uniform(1.f);
    for (auto& b : rel) b = uniform(2.f);
    for (auto& b : bias) b = uniform(1.f);
    for (auto& s : sink) s = uniform(2.f);
    Vec<B> gates_rounded(max_m * 32);
    for (size_t i = 0; i < gates_f32.size(); ++i) gates_rounded[i] = __float2bfloat16_rn(gates_f32[i]);

    Device<B> dq(q), dcache(cache), dbkeys(bkeys), dctx(ctx), dgbf(gates_bf), dgrnd(gates_rounded);
    Device<float> dgf32(gates_f32), drel(rel), dbias(bias), dsink(sink);
    for (uint8_t alive_v : {uint8_t(0), uint8_t(1)}) {
        Device<uint8_t> dalive(Vec<uint8_t>{alive_v});
        for (int slot : {1, 2, 4}) {
            for (int m : {1, 2, 3, 4, 5}) {
                for (int gf32 : {0, 1, 2}) {
                    Device<B> got(m * 32 * 512);
                    const void* gptr = gf32 ? static_cast<const void*>(dgf32.p) : static_cast<const void*>(dgbf.p);
                    replay([&] {
                        tf_dfly_jacobi_gated_kernel<<<dim3(m, 32), 128, 0, stream>>>(
                            dq.p, dcache.p, dctx.p, dalive.p, drel.p, dsink.p,
                            gptr, dbias.p, got.p, slots, slot, gf32, dbkeys.p);
                    });
                    // Build serial n=1 oracle for each row r in 0..m-1!
                    Vec<B> want(m * 32 * 512);
                    for (int r = 0; r < m; ++r) {
                        int eff_slot = slot + (r != 0);
                        Vec<B> row_cache = cache;
                        std::copy_n(bkeys.begin(), 512, row_cache.begin() + slot * 512);
                        if (r != 0) std::copy_n(bkeys.begin() + r * 512, 512, row_cache.begin() + (slot + 1) * 512);
                        Device<B> drc(row_cache), row_out(32 * 512);
                        const void* rgptr = (gf32 == 1) ? static_cast<const void*>(dgf32.p + r * 32)
                                          : (gf32 == 2) ? static_cast<const void*>(dgrnd.p + r * 32)
                                                        : static_cast<const void*>(dgbf.p + r * 32);
                        replay([&] {
                            tf_dfly_gated_block_attn_kernel<<<dim3(1, 32), 128, 0, stream>>>(
                                dq.p + r * 32 * 512, drc.p, dctx.p + r * 32 * 512, dalive.p,
                                drel.p, dsink.p, rgptr, dbias.p, row_out.p, slots, eff_slot, gf32 == 1 ? 1 : 0);
                        });
                        auto ro = row_out.read();
                        std::copy(ro.begin(), ro.end(), want.begin() + r * 32 * 512);
                    }
                    bits("jacobi_gated alive=" + std::to_string(alive_v) + " slot=" + std::to_string(slot) +
                         " m=" + std::to_string(m) + " gf32=" + std::to_string(gf32), got.read(), want);
                }
            }
        }
    }
}

static void test_jacobi_w8_half() {
    constexpr int half_k = 5120, max_m = 5;
    for (int width : {512, 1280}) {
        for (int gs : {0, 32, 128}) {
            Vec<int8_t> w(size_t(width) * 2 * half_k);
            for (auto& q : w) q = int8_t((rng() % 255) - 127);
            int nscales = gs ? (2 * half_k) / gs : 1;
            Vec<float> scales(size_t(width) * nscales);
            for (auto& s : scales) s = uniform(0.05f);
            auto x = bf_random(max_m * half_k, 1.f);
            Vec<float> lanes(2 * width * 32);
            for (auto& v : lanes) v = uniform(1.f);

            Device<int8_t> dw(w);
            Device<float> dsc(scales), dlanes(lanes);
            Device<B> dx(x);

            for (int m : {1, 2, 3, 4, 5}) {
                Device<B> got(m * width);
                replay([&] {
                    tf_dfly_jacobi_w8_half_kernel<<<dim3(width / 4, (m + 3) / 4), 128, 0, stream>>>(
                        dx.p, dw.p, dsc.p, dlanes.p, got.p, m, width, gs);
                });
                Vec<B> want(m * width);
                for (int r = 0; r < m; ++r) {
                    Device<B> row_out(width);
                    const float* rlanes = dlanes.p + (r == 0 ? 0 : 1) * width * 32;
                    replay([&] {
                        tf_dfly_correction_w8_half_kernel<<<dim3(width / 4, 1), 128, 0, stream>>>(
                            dx.p + r * half_k, dw.p, dsc.p, const_cast<float*>(rlanes), row_out.p, 1, width, gs);
                    });
                    auto ro = row_out.read();
                    std::copy(ro.begin(), ro.end(), want.begin() + r * width);
                }
                bits("jacobi_w8_half w=" + std::to_string(width) + " gs=" + std::to_string(gs) +
                     " m=" + std::to_string(m), got.read(), want);
            }
        }
    }
}

static void test_jacobi_prebatch_and_epilogue() {
    constexpr int mlp_w = 2560, bg_w = 32, hidden = 5120;
    Vec<float> gh(2 * mlp_w), uh(2 * mlp_w), bgh(2 * bg_w);
    for (auto& v : gh) v = uniform(2.f);
    for (auto& v : uh) v = uniform(2.f);
    for (auto& v : bgh) v = uniform(2.f);
    Device<float> dgh(gh), duh(uh), dbgh(bgh);
    for (int m : {1, 2, 3, 4, 5}) {
        Device<float> og(m * mlp_w), ou(m * mlp_w), obg(m * bg_w);
        replay([&] {
            tf_dfly_jacobi_prebatch_kernel<<<dim3((mlp_w + 255) / 256, m), 256, 0, stream>>>(
                dgh.p, duh.p, dbgh.p, og.p, ou.p, obg.p, mlp_w, bg_w);
        });
        Vec<float> wg(m * mlp_w), wu(m * mlp_w), wbg(m * bg_w);
        for (int r = 0; r < m; ++r) {
            int s = r == 0 ? 0 : 1;
            std::copy_n(gh.begin() + s * mlp_w, mlp_w, wg.begin() + r * mlp_w);
            std::copy_n(uh.begin() + s * mlp_w, mlp_w, wu.begin() + r * mlp_w);
            std::copy_n(bgh.begin() + s * bg_w, bg_w, wbg.begin() + r * bg_w);
        }
        bits("jacobi_prebatch gate m=" + std::to_string(m), og.read(), wg);
        bits("jacobi_prebatch up m=" + std::to_string(m), ou.read(), wu);
        bits("jacobi_prebatch bg m=" + std::to_string(m), obg.read(), wbg);

        // Correction epilogue with pred_stride = -1 vs serial n = 1
        Vec<float> g0(m * hidden), g1(m * hidden);
        for (auto& v : g0) v = uniform(2.f);
        for (auto& v : g1) v = uniform(2.f);
        auto pred = bf_random(2 * hidden, 2.f);
        Device<float> dg0(g0), dg1(g1);
        Device<B> dpred(pred), got(m * hidden);
        replay([&] {
            tf_dfly_correction_epilogue_kernel<<<dim3(hidden / 256, m), 256, 0, stream>>>(
                dg0.p, dg1.p, dpred.p, got.p, hidden, -1);
        });
        Vec<B> want(m * hidden);
        for (int r = 0; r < m; ++r) {
            Device<B> ro(hidden);
            replay([&] {
                tf_dfly_correction_epilogue_kernel<<<dim3(hidden / 256, 1), 256, 0, stream>>>(
                    dg0.p + r * hidden, dg1.p + r * hidden, dpred.p + (r == 0 ? 0 : 1) * hidden, ro.p, hidden, hidden);
            });
            auto rv = ro.read();
            std::copy(rv.begin(), rv.end(), want.begin() + r * hidden);
        }
        bits("jacobi_epilogue m=" + std::to_string(m), got.read(), want);
    }
}

static void test_jacobi_topk() {
    for (int vocab : {64640, 16409, 3}) {
        Vec<float> logits(vocab);
        for (auto& v : logits) v = uniform(12.f);
        if (vocab > 1000) {
            // Exact ties, same-thread cluster (contiguous float4), +INF, -INF, NaN
            logits[100] = 25.0f;
            logits[101] = 25.0f;
            logits[102] = 25.0f;
            logits[103] = 24.5f;
            logits[1000] = 25.0f;
            logits[7] = NAN;
            logits[vocab - 1] = -INFINITY;
        }
        Device<float> dl(logits);
        Vec<int> order;
        for (int i = 0; i < vocab; ++i)
            if (!std::isnan(logits[i])) order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return logits[a] > logits[b];
        });
        for (int rank : {0, 1}) {
            int base = rank * vocab;
            for (int k : {1, 2, 3, 4}) {
                Device<DFlyTop1> out(k);
                replay([&] {
                    tf_dfly_jacobi_topk_kernel<<<1, 256, 0, stream>>>(dl.p, out.p, vocab, base, k);
                });
                auto got = out.read();
                bool ok = true;
                for (int j = 0; j < k; ++j) {
                    if (j < int(order.size())) {
                        ok &= (got[j].global_id == base + order[j]) && (got[j].maximum == logits[order[j]]) &&
                              (got[j].lse == 0.f) && (got[j].reserved == 0);
                    } else {
                        ok &= (got[j].global_id == -1) && (got[j].maximum == -INFINITY) && (got[j].reserved == 0);
                    }
                }
                require(ok, "jacobi_topk vocab=" + std::to_string(vocab) + " rank=" + std::to_string(rank) +
                            " k=" + std::to_string(k));
            }
        }
    }
}

static void test_parallel_1pass() {
    constexpr int width = 5120, vocab = 64;
    constexpr float eps = 1e-20f;
    auto table = bf_random(vocab * width, 2.f);
    auto wn = bf_random(width, 1.f);
    auto we = bf_random(width, 1.f);
    Device<B> dtable(table), dwn(wn), dwe(we);
    Device<uint32_t> invalid(1);

    for (int n : {1, 4}) {
        auto pred = bf_random(n * 6 * width, 2.f);
        Device<B> dpred(pred);
        Vec<int64_t> ids(n * 6, 0);
        for (int s = 0; s < n; ++s) ids[s * 6] = (s * 17 + 5) % vocab;
        Device<int64_t> dids(ids);

        for (int steps : {3, 5}) {
            const int total = n * steps;
            const int lanes = rms_lanes_ref(width, total);
            // Reference via standard tf_dfly_dflash_rmsnorm_kernel at rows = total
            Vec<B> emb_src(total * width), h_src(total * width);
            for (int r = 0; r < total; ++r) {
                int s = r / steps, slot = (r % steps) + 1;
                std::copy_n(table.begin() + ids[s * 6] * width, width, emb_src.begin() + r * width);
                std::copy_n(pred.begin() + (s * 6 + slot) * width, width, h_src.begin() + r * width);
            }
            Device<B> demb_src(emb_src), dh_src(h_src), ref_emb(total * width), ref_h(total * width);
            replay([&] {
                tf_dfly_dflash_rmsnorm_kernel<<<total, lanes, 0, stream>>>(demb_src.p, dwe.p, ref_emb.p, width, width, width, eps, 0);
                tf_dfly_dflash_rmsnorm_kernel<<<total, lanes, 0, stream>>>(dh_src.p, dwn.p, ref_h.p, width, width, width, eps, 0);
            });
            auto want_emb = ref_emb.read();
            auto want_h = ref_h.read();
            Vec<B> want_joined(total * 2 * width);
            for (int r = 0; r < total; ++r) {
                std::copy_n(want_h.begin() + r * width, width, want_joined.begin() + 2 * r * width);
                std::copy_n(want_emb.begin() + r * width, width, want_joined.begin() + (2 * r + 1) * width);
            }

            // Prebatch mode (normalized_h != null, joined == null)
            Device<B> out_h(total * width), out_emb(total * width);
            invalid.write(Vec<uint32_t>{0});
            replay([&] {
                tf_dfly_parallel_input_kernel<<<dim3(total, 2), lanes, 0, stream>>>(
                    dtable.p, vocab, dids.p, 6, dpred.p, dwn.p, dwe.p,
                    out_h.p, out_emb.p, nullptr, invalid.p, width, steps, eps);
            });
            require(invalid.read()[0] == 0u, "parallel_input prebatch valid n=" + std::to_string(n) + " s=" + std::to_string(steps));
            bits("parallel_input prebatch h n=" + std::to_string(n) + " s=" + std::to_string(steps), out_h.read(), want_h);
            bits("parallel_input prebatch e n=" + std::to_string(n) + " s=" + std::to_string(steps), out_emb.read(), want_emb);

            // Non-prebatch mode (normalized_h == null, joined != null)
            Device<B> out_joined(total * 2 * width);
            invalid.write(Vec<uint32_t>{0});
            replay([&] {
                tf_dfly_parallel_input_kernel<<<dim3(total, 2), lanes, 0, stream>>>(
                    dtable.p, vocab, dids.p, 6, dpred.p, dwn.p, dwe.p,
                    nullptr, out_emb.p, out_joined.p, invalid.p, width, steps, eps);
            });
            require(invalid.read()[0] == 0u, "parallel_input joined valid n=" + std::to_string(n) + " s=" + std::to_string(steps));
            bits("parallel_input joined n=" + std::to_string(n) + " s=" + std::to_string(steps), out_joined.read(), want_joined);

            // Parallel epilogue bit-exact vs serial correction_epilogue
            Vec<float> g0(total * width), g1(total * width);
            for (auto& v : g0) v = uniform(2.f);
            for (auto& v : g1) v = uniform(2.f);
            Device<float> dg0(g0), dg1(g1);
            Device<B> got_ep(total * width);
            replay([&] {
                tf_dfly_parallel_epilogue_kernel<<<dim3(width / 256, total), 256, 0, stream>>>(
                    dg0.p, dg1.p, dpred.p, got_ep.p, width, steps);
            });
            Vec<B> want_ep(total * width);
            for (int r = 0; r < total; ++r) {
                int s = r / steps, slot = (r % steps) + 1;
                Device<B> row_out(width);
                replay([&] {
                    tf_dfly_correction_epilogue_kernel<<<dim3(width / 256, 1), 256, 0, stream>>>(
                        dg0.p + r * width, dg1.p + r * width, dpred.p + (s * 6 + slot) * width, row_out.p, width, width);
                });
                auto ro = row_out.read();
                std::copy(ro.begin(), ro.end(), want_ep.begin() + r * width);
            }
            bits("parallel_epilogue n=" + std::to_string(n) + " s=" + std::to_string(steps), got_ep.read(), want_ep);
        }
    }
    // Out-of-range anchor flags invalid
    Device<int64_t> bad_ids(Vec<int64_t>{vocab, 0, 0, 0, 0, 0});
    Device<B> p1(6 * width), oh1(width), oe1(width);
    invalid.write(Vec<uint32_t>{0});
    replay([&] {
        tf_dfly_parallel_input_kernel<<<dim3(1, 2), rms_lanes_ref(width, 1), 0, stream>>>(
            dtable.p, vocab, bad_ids.p, 6, p1.p, dwn.p, dwe.p, oh1.p, oe1.p, nullptr, invalid.p, width, 1, eps);
    });
    require(invalid.read()[0] == 1u, "parallel_input rejects out-of-range anchor");
}

static void test_buckets() {
    for (int r : {6, 12, 24, 96}) {
        int k = r == 96 ? 6 : 3, pairs = r * k, stride = k + 1;
        Device<int32_t> pick(r * stride), work(2 * pairs);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        tf_mxfp4_group_pairs_kernel<<<1, 256, 0, stream>>>(pick.p, work.p, r, k, stride);
        CU(cudaStreamEndCapture(stream, &graph));
        CU(cudaGraphInstantiate(&exec, graph, 0));
        for (int routing : {1, 0, 2}) {
            Vec<int32_t> ids(r * stride, 128);
            for (int p = 0; p < pairs; ++p)
                ids[(p / k) * stride + p % k] = routing == 0 ? 127 : routing == 1 ? p % 128 : (31 * p + 7) % 37;
            pick.write(ids);
            CU(cudaGraphLaunch(exec, stream));
            auto packed = work.read();
            Vec<int> seen(pairs);
            bool empty = false, valid = true;
            for (int tile = 0; tile < pairs; ++tile) {
                int desc = packed[tile], len = (desc >> 8) & 7, start = desc >> 11;
                if (!desc) {
                    empty = true;
                    continue;
                }
                if (empty || len < 1 || len > 4 || start < 0 || start + len > pairs) {
                    valid = false;
                    break;
                }
                for (int i = start; i < start + len; ++i) {
                    int p = packed[pairs + i];
                    if (p < 0 || p >= pairs) {
                        valid = false;
                        break;
                    }
                    ++seen[p];
                    valid &= ids[(p / k) * stride + p % k] == (desc & 127);
                }
            }
            require(valid && std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }),
                    "complete expert buckets");
        }
        CU(cudaGraphExecDestroy(exec));
        CU(cudaGraphDestroy(graph));
    }
}

static void test_moe(int rows, int topk) {
    constexpr int d = 512, inter = 96, experts = 7;
    const int stride = topk + 1;
    Pack gu(experts * inter, d, 2, 123), down(experts * d, inter, 1, 119);
    auto x = bf_random(rows * d, 1.f);
    auto shared = bf_random(rows * d, .25f);
    Vec<float> shared32(shared.size());
    for (auto& v : shared32)
        v = uniform(.5f);
    Vec<float> router_logits(rows * 128, -100.f);
    Vec<float> chosen(topk);
    float total = 0.f;
    for (int j = 0; j < topk; ++j) {
        chosen[j] = std::sqrt(std::log1p(std::exp(float(topk - j))));
        total += chosen[j];
    }
    Vec<double> act_ref(rows * topk * inter), out_ref(rows * d, 0);
    Vec<B> act_bf(act_ref.size());
    int clamped_gate = 0, clamped_up = 0;
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < topk; ++j) {
            int e = (r * 3 + j * 2) % experts, pair = r * topk + j;
            router_logits[r * 128 + e] = float(topk - j);
            double weight = bf_round(chosen[j] / (total + 1e-20f) * 1.5f);
            for (int o = 0; o < inter; ++o) {
                double g = gu.dot(e * inter + o, 0, &x[r * d]), u = gu.dot(e * inter + o, 1, &x[r * d]);
                clamped_gate += g > 10;
                clamped_up += std::abs(u) > 10;
                g = std::min(g, 10.);
                u = std::clamp(u, -10., 10.);
                // FP64 matvec oracle, with the declared FP32 projection and elementwise rounding.
                float silu = float(g) / (1.f + std::exp(-float(g)));
                double a = bf_round(silu * float(u));
                act_ref[pair * inter + o] = a;
                act_bf[pair * inter + o] = B(float(a));
            }
            for (int o = 0; o < d; ++o)
                out_ref[r * d + o] += weight * down.dot(e * d + o, 0, &act_bf[pair * inter]);
        }
    require(clamped_gate && clamped_up, "MoE inputs exercise both clamps");
    Device<B> dx(x), act(act_ref.size()), ds(shared);
    Device<uint8_t> gu_c(gu.code), gu_s(gu.scale), down_c(down.code), down_s(down.scale);
    Device<int32_t> ids(rows * stride);
    Device<float> routes(rows * stride), ds32(shared32), out(out_ref.size());
    Device<float> logits(router_logits), bias(Vec<float>(128, 0.f));
    replay([&] {
        tf_dfly_route_kernel<<<rows, 128, 0, stream>>>(logits.p, bias.p, ids.p, routes.p, topk);
        tf_mxfp4_moe_gate_up_kernel<<<dim3((inter + 7) / 8, rows * topk), 256, 68 * d / 32, stream>>>(
            dx.p, gu_c.p, gu_s.p, ids.p, act.p, d, inter, topk, stride);
    });
    std::string suffix = " R" + std::to_string(rows) + " k" + std::to_string(topk);
    compare("MoE gate/up" + suffix, act.read(), act_ref, 1e-2);
    GroupBuffers buffers(rows * topk, d);
    Device<B> grouped_act(act.n);
    Device<float> grouped_out(out.n);
    for (int mode = 0; mode < 3; ++mode) {
        const void *add = mode == 0 ? nullptr : mode == 1 ? (void *)ds.p : (void *)ds32.p;
        replay([&] {
            tf_mxfp4_moe_down_kernel<<<dim3((d + 7) / 8, rows), 256, 68 * inter / 32, stream>>>(
                act.p, down_c.p, down_s.p, ids.p, routes.p, add, out.p, d, inter, topk, stride, mode == 2);
        });
        replay([&] {
            buffers.run(dx.p, gu_c.p, gu_s.p, down_c.p, down_s.p, ids.p, routes.p, add, mode == 2,
                        grouped_act.p, grouped_out.p, rows, d, inter, topk, stride);
        });
        bits("grouped gate/up" + suffix, grouped_act.read(), act.read());
        bits("grouped down " + std::to_string(mode) + suffix, grouped_out.read(), out.read());
        auto ref = out_ref;
        for (size_t i = 0; i < ref.size(); ++i)
            ref[i] += mode == 0 ? 0.f : mode == 1 ? float(shared[i]) : shared32[i];
        compare("MoE down " + std::to_string(mode) + suffix, out.read(), ref, 1e-4);
    }
    // Four-byte-aligned BF16 subviews satisfy the original staging ABI.
    if (rows == 6) {
        Device<B> offset_x(dx.n + 2), offset_act(act.n + 2);
        CU(cudaMemcpyAsync(offset_x.p + 2, dx.p, dx.n * sizeof(B), cudaMemcpyDeviceToDevice, stream));
        replay([&] {
            buffers.run(offset_x.p + 2, gu_c.p, gu_s.p, down_c.p, down_s.p, ids.p, routes.p, ds32.p, 1,
                        offset_act.p + 2, grouped_out.p, rows, d, inter, topk, stride);
        });
        auto staged = offset_act.read();
        bits("offset gate/up", Vec<B>(staged.begin() + 2, staged.end()), act.read());
        bits("offset down", grouped_out.read(), out.read());
    }
}

// Cover the full E8M0 byte range in the FP32 gate projection. Using three
// activation exponents exercises both ends before the SwiGLU clamps.
static void test_grouped_scales() {
    constexpr int d = 256, inter = 256, rows = 4, k = 1;
    Vec<B> inputs(rows * d);
    const float values[rows] = {0x1p-126f, 1.f, 0x1p120f, -1.f};
    for (int r = 0; r < rows; ++r) std::fill_n(inputs.begin() + r * d, d, B(values[r]));
    Vec<uint8_t> scales(inter * d / 16);
    for (int o = 0; o < inter; ++o) std::fill_n(scales.begin() + o * (d / 16), d / 16, o);
    Device<uint8_t> codes(Vec<uint8_t>(inter * d, 0x11)), scale(scales);
    Device<B> x(inputs), old(rows * inter), grouped(old.n);
    Device<int32_t> ids(Vec<int32_t>(rows, 0)), work(2 * rows);
    replay([&] {
        tf_mxfp4_group_pairs_kernel<<<1, 256, 0, stream>>>(ids.p, work.p, rows, k, k);
        tf_mxfp4_moe_gate_up_kernel<<<dim3(inter/8, rows), 256, 68*(d/32), stream>>>(
            x.p, codes.p, scale.p, ids.p, old.p, d, inter, k, k);
        tf_mxfp4_moe_grouped_gate_up_kernel<<<dim3(inter/32, rows), 512, 4*68*(d/32), stream>>>(
            x.p, codes.p, scale.p, work.p, grouped.p, d, inter, k);
    });
    bits("all E8M0 scales", grouped.read(), old.read());
}

// The last K stripe has eight groups and the last output tile has one
// channel. Even warps without an output must reach every staging barrier.
static void test_gate_stripe_tail() {
    constexpr int rows = 4, d = 1280, inter = 33;
    Device<B> x(bf_random(rows * d, 1.f)), single(rows * inter), grouped(single.n);
    Vec<uint8_t> codes(inter * d);
    for (auto& byte : codes) byte = uint8_t(rng());
    Device<uint8_t> weights(codes), scales(Vec<uint8_t>(inter * d / 16, 123));
    Device<int32_t> ids(Vec<int32_t>(rows, 0)), work(2 * rows);
    replay([&] {
        tf_mxfp4_group_pairs_kernel<<<1, 256, 0, stream>>>(ids.p, work.p, rows, 1, 1);
        tf_mxfp4_moe_gate_up_kernel<<<dim3((inter + 7) / 8, rows), 256, 68 * (d / 32), stream>>>(
            x.p, weights.p, scales.p, ids.p, single.p, d, inter, 1, 1);
    });
    for (int threads : {256, 512}) {
        CU(cudaMemsetAsync(grouped.p, 0xa5, grouped.n * sizeof(B), stream));
        replay([&] {
            tf_mxfp4_moe_grouped_gate_up_kernel<<<dim3((inter + 31) / 32, rows), threads,
                mxfp4::gate_shared_bytes(d), stream>>>(x.p, weights.p, scales.p, work.p, grouped.p, d, inter, 1);
        });
        bits("partial gate tile " + std::to_string(threads), grouped.read(), single.read());
    }
}

static double score(const B* q, const B* key) {
    double dot = 0;
    for (int d = 0; d < 512; ++d)
        dot += double(q[d]) * double(key[d]);
    return dot / std::sqrt(512.);
}

static void test_reduce(int splits) {
    constexpr int n = 4, rows = n * 6, context = 13;
    auto q = bf_random(rows * 32 * 512, 1.f), block = bf_random(n * 6 * 512, 1.f);
    auto ctx = bf_random(n * context * 512, 1.f);
    Vec<float> sink(32);
    for (int h = 0; h < 32; ++h)
        sink[h] = h == 31 ? 150.f : uniform(1);
    Vec<float> pm(rows * 32 * splits, -1e30f), pl(pm.size(), 0), po(pm.size() * 512, 0);
    Vec<double> ref(q.size());
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < 32; ++h) {
            int batch = r / 6, base = (r * 32 + h) * 512;
            // First stream has only the block. Last split always empty.
            int nc = batch == 0 ? 0 : context;
            Vec<const B*> keys;
            for (int j = 0; j < nc; ++j)
                keys.push_back(&ctx[(batch * context + j) * 512]);
            for (int j = 0; j < 6; ++j)
                keys.push_back(&block[(batch * 6 + j) * 512]);
            Vec<double> logits;
            for (auto key : keys)
                logits.push_back(score(&q[base], key));
            double peak = std::max(double(sink[h]), *std::max_element(logits.begin(), logits.end()));
            double denom = std::exp(sink[h] - peak);
            for (size_t j = 0; j < keys.size(); ++j) {
                double w = std::exp(logits[j] - peak);
                denom += w;
                for (int d = 0; d < 512; ++d)
                    ref[base + d] += w * double(keys[j][d]);
            }
            for (int d = 0; d < 512; ++d)
                ref[base + d] = bf_round(ref[base + d] / denom);
            for (int j = 0; j < nc; ++j) {
                int s = j % (splits - 1);
                int i = (((r * 2 + h / 16) * splits + s) * 16 + h % 16);
                pm[i] = std::max(pm[i], float(logits[j]));
            }
            for (int j = 0; j < nc; ++j) {
                int i = (((r * 2 + h / 16) * splits + j % (splits - 1)) * 16 + h % 16);
                float w = std::exp(logits[j] - pm[i]);
                pl[i] += w;
                for (int d = 0; d < 512; ++d)
                    po[i * 512 + d] += w * float(keys[j][d]);
            }
        }
    // A masked split may have no initialized weighted values.
    for (size_t i = 0; i < pl.size(); ++i)
        if (pl[i] == 0.f) std::fill_n(po.begin() + i * 512, 512, NAN);
    Device<float> dm(pm), dl(pl), dp(po), ds(sink);
    Device<B> dq(q), dk(block), out(q.size());
    replay([&] {
        tf_dfly_reduce_with_block_kernel<<<dim3(rows, 32), 128, 0, stream>>>(dm.p, dl.p, dp.p, dq.p, dk.p, ds.p,
                                                                             out.p, splits);
    });
    compare("split-K + 6 + sink", out.read(), ref, 1e-2);
}

static void test_gated() {
    constexpr int n = 3, slots = 6;
    auto q = bf_random(n * 32 * 512, 1.f), cache = bf_random(n * slots * 512, 1.f);
    auto ctx = bf_random(q.size(), .5f), gates = bf_random(n * 32, 1.f);
    Vec<float> gates32(n * 32), rel(32 * 16), bias(32 * 16), sink(32);
    for (auto& g : gates32)
        g = uniform(1.f);
    for (auto& b : rel)
        b = uniform(2.f);
    for (auto& b : bias)
        b = uniform(1.f);
    for (auto& s : sink)
        s = uniform(2.f);
    Vec<uint8_t> alive = {1, 0, 1};
    std::fill_n(ctx.begin() + 32 * 512, 32 * 512, B(NAN)); // a dead context must be ignored
    Device<B> dq(q), dk(cache), dc(ctx), dg(gates), out(q.size());
    Device<float> dr(rel), db(bias), ds(sink), dg32(gates32);
    Device<uint8_t> da(alive);
    for (int slot = 0; slot <= 5; ++slot)
        for (int f32 = 0; f32 < 2; ++f32) {
            Vec<double> ref(q.size()), sigmoid_ref(q.size());
            for (int r = 0; r < n; ++r)
                for (int h = 0; h < 32; ++h) {
                    int base = (r * 32 + h) * 512;
                    double w[6], peak = sink[h];
                    for (int j = 0; j <= slot; ++j) {
                        w[j] = score(&q[base], &cache[(r * slots + j) * 512]) + rel[h * 16 + slot - j];
                        peak = std::max(peak, w[j]);
                    }
                    double total = std::exp(sink[h] - peak);
                    for (int j = 0; j <= slot; ++j) {
                        w[j] = std::exp(w[j] - peak);
                        total += w[j];
                    }
                    double g =
                        (f32 ? gates32[r * 32 + h] : float(gates[r * 32 + h])) + double(bias[h * 16 + slot]);
                    for (int d = 0; d < 512; ++d) {
                        double raw = 0;
                        for (int j = 0; j <= slot; ++j)
                            raw += w[j] * double(cache[(r * slots + j) * 512 + d]);
                        raw /= total;
                        double c = alive[r] ? double(ctx[base + d]) : 0.;
                        ref[base + d] = bf_round(c + std::tanh(g) * raw);
                        sigmoid_ref[base + d] = bf_round(c + raw / (1 + std::exp(-g)));
                    }
                }
            auto launch = [&] {
                tf_dfly_gated_block_attn_kernel<<<dim3(n, 32), 128, 0, stream>>>(
                    dq.p, dk.p, dc.p, da.p, dr.p, ds.p, f32 ? (void*)dg32.p : (void*)dg.p, db.p, out.p, slots,
                    slot, f32);
            };
            replay(launch);
            auto result = out.read();
            compare("gated slot " + std::to_string(slot) + (f32 ? " FP32" : " BF16"), result, ref, 1e-2);
            if (slot == 4 && f32) {
                auto wrong = rel;
                for (auto& b : wrong)
                    b = -b;
                dr.write(wrong);
                replay(launch);
                negative("flipped block_rel_bias", max_diff(out.read(), ref));
                dr.write(rel);
                negative("sigmoid gate", max_diff(result, sigmoid_ref));
            }
        }
}

static void test_mtp() {
    constexpr int n = 3, d = 5120;
    auto e = bf_random(n * 6 * d, 1.f), f = bf_random(n * d, 1.f), g = bf_random(d, 1.f);
    Vec<double> ref(e.begin(), e.end());
    for (int r = 0; r < n; ++r)
        for (int i = 0; i < d; ++i)
            ref[r * 6 * d + i] = bf_round(ref[r * 6 * d + i] + bf_round(double(g[i]) * double(f[r * d + i])));
    Device<B> de(e), df(f), dg(g);
    replay(
        [&] { tf_dfly_mtp_slot0_kernel<<<dim3((d + 255) / 256, n), 256, 0, stream>>>(de.p, df.p, dg.p, d); });
    compare("MTP (all six slots)", de.read(), ref, 1e-2);
}

static void test_argmax(int vocab) {
    constexpr int n = 5;
    Vec<float> x(n * vocab);
    for (auto& v : x)
        v = uniform(12.f);
    x[31] = x[16400] = 24.f;
    x[2 * vocab - 1] = 96.f;
    std::fill(x.begin() + 2 * vocab, x.begin() + 3 * vocab, -INFINITY);
    x[3 * vocab + 201] = x[4 * vocab - 1] = INFINITY;
    x[4 * vocab + 8] = x[4 * vocab + 891] = NAN;
    Device<float> dx(x);
    Device<DFlyTop1> out(n);
    for (int rank = 0; rank < 2; ++rank) {
        replay([&] { tf_dfly_argmax_lse_kernel<<<n, 256, 0, stream>>>(dx.p, out.p, vocab, rank); });
        auto result = out.read();
        Vec<double> ref;
        Vec<float> actual;
        for (int r = 0; r < n; ++r) {
            auto start = x.begin() + r * vocab;
            auto best = std::max_element(start, start + vocab);
            auto got = result[r];
            if (r == 4) {
                require(std::isnan(got.maximum) && std::isnan(got.lse) && got.global_id == rank * vocab + 8 &&
                            got.reserved == 0,
                        "first NaN, rank offset");
                continue;
            }
            require(got.maximum == *best && got.global_id == rank * vocab + (best - start) && got.reserved == 0,
                    "TP2 maximum, first global ID, padding");
            if (std::isinf(*best)) {
                require(got.lse == *best, "masked/infinite LSE");
                continue;
            }
            double z = 0;
            for (int i = 0; i < vocab; ++i)
                z += std::exp(double(start[i]) - *best);
            ref.push_back(*best + std::log(z));
            actual.push_back(got.lse);
        }
        compare("argmax LSE rank " + std::to_string(rank), actual, ref, 1e-4);
    }
}

// Read the little-endian, contiguous files produced by Track A's dump_fixtures.py.
// Each load checks the shape and element width against the published fixture schema.
template <class T> static Vec<T> load(const std::string& path, size_t count) {
    std::ifstream file(path + ".bin", std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != std::streamoff(count * sizeof(T))) {
        std::fprintf(stderr, "invalid fixture size or missing file: %s.bin\n", path.c_str());
        std::exit(1);
    }
    Vec<T> v(count);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(T)))
        std::exit(1);
    return v;
}
template <class T> static Vec<double> as_double(const Vec<T>& v) { return Vec<double>(v.begin(), v.end()); }

// Decode the real bank once so a plain CPU FP64 dot can distinguish differences in
// the upstream BLAS reduction from an indexing or arithmetic error in the kernels.
static Vec<float> unpack(const Vec<uint8_t>& codes, const Vec<uint8_t>& scales, int k, int planes, int plane) {
    constexpr float mag[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    Vec<float> w(codes.size() * 2 / planes);
    for (size_t row = 0; row < w.size() / k; ++row) {
        for (int g = 0; g < k / 32; ++g) {
            size_t ig = row * (k / 32) * planes + g;
            if (planes == 2)
                ig += (g / 8) * 8 + plane * 8;
            double factor = scales[ig] == 255 ? NAN : std::ldexp(1., int(scales[ig]) - 127);
            for (int j = 0; j < 32; ++j) {
                int nib = (codes[16 * ig + j / 2] >> ((j % 2) * 4)) & 15;
                w[row * k + 32 * g + j] = factor * (nib & 8 ? -mag[nib & 7] : mag[nib & 7]);
            }
        }
    }
    return w;
}
static float project(const double* x, const float* w, int k) {
    double value = 0;
    for (int i = 0; i < k; ++i)
        value += x[i] * w[i];
    return float(value);
}
struct BaselineImage {
    cudaLibrary_t lib;
    BaselineImage(const std::string& directory, const char* name) {
        auto path = directory + "/" + name + ".fatbin";
        CU(cudaLibraryLoadFromFile(&lib, path.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0));
    }
    cudaKernel_t get(const char* name) const {
        cudaKernel_t k;
        CU(cudaLibraryGetKernel(&k, lib, name));
        return k;
    }
    ~BaselineImage() { CU(cudaLibraryUnload(lib)); }
};

template <class... Args>
static void launch(const void* kernel, dim3 grid, int threads, size_t shared, Args... args) {
    void* params[] = {static_cast<void*>(&args)...};
    CU(cudaLaunchKernel(kernel, grid, threads, params, shared, stream));
}

static void test_fixtures(const std::string& root, const BaselineImage* baseline = nullptr) {
    const std::string moe = root + "/mxfp4_moe_fixture/", attn = root + "/dfly2_attn_fixture/";
    constexpr int d = 5120, inter = 1152, k = 3, matrix = 4 * d * inter;
    Device<uint8_t> gu(load<uint8_t>(moe + "gate_up_codes", matrix)),
        gs(load<uint8_t>(moe + "gate_up_scales", matrix / 16)),
        down(load<uint8_t>(moe + "down_codes", matrix / 2)),
        ds(load<uint8_t>(moe + "down_scales", matrix / 32));
    auto w1 = unpack(gu.read(), gs.read(), d, 2, 0), w3 = unpack(gu.read(), gs.read(), d, 2, 1);
    auto w2 = unpack(down.read(), ds.read(), inter, 1, 0);
    for (int r : {6, 24}) {
        std::string prefix = moe + "R" + std::to_string(r) + "_";
        Device<B> x(load<B>(prefix + "x", r * d)), act(r * k * inter);
        Device<int32_t> ids(load<int32_t>(prefix + "pick", r * k));
        Device<float> route(load<float>(prefix + "route", r * k)), out(r * d);
        replay([&] {
            tf_mxfp4_moe_gate_up_kernel<<<dim3(inter / 8, r * k), 256, 68 * d / 32, stream>>>(
                x.p, gu.p, gs.p, ids.p, act.p, d, inter, k, k);
            tf_mxfp4_moe_down_kernel<<<dim3(d / 8, r), 256, 68 * inter / 32, stream>>>(
                act.p, down.p, ds.p, ids.p, route.p, nullptr, out.p, d, inter, k, k, 0);
        });
        auto batched_act = act.read();
        if (baseline) {
            auto frozen = baseline->get("tf_mxfp4_moe_gate_up_kernel");
            CU(cudaMemsetAsync(act.p, 0xa5, act.n * sizeof(B), stream));
            replay([&] {
                launch(frozen, dim3(inter / 8, r * k), 256, 68 * (d / 32),
                       x.p, gu.p, gs.p, ids.p, act.p, d, inter, k, k);
            });
            bits("frozen gate/up R" + std::to_string(r), batched_act, act.read());
        }
        auto published_act = load<B>(prefix + "gate_up_bf16", act.n);
        compare("PyTorch gate/up R" + std::to_string(r), batched_act, as_double(published_act), 1e-2);
        size_t matches = 0;
        for (size_t i = 0; i < act.n; ++i)
            matches += __bfloat16_as_ushort(batched_act[i]) == __bfloat16_as_ushort(published_act[i]);
        std::printf("PyTorch gate/up BF16 exact R%d: %zu/%zu values\n", r, matches, act.n);
        auto published_down = as_double(load<float>(prefix + "down_fp32", out.n));
        compare("PyTorch chained down R" + std::to_string(r), out.read(), published_down, 1e-4);
        auto batched_down = out.read();
        replay([&] {
            for (int row = 0; row < r; ++row) {
                tf_mxfp4_moe_gate_up_kernel<<<dim3(inter / 8, k), 256, 68 * d / 32, stream>>>(
                    x.p + row * d, gu.p, gs.p, ids.p + row * k, act.p + row * k * inter, d, inter, k, k);
                tf_mxfp4_moe_down_kernel<<<dim3(d / 8, 1), 256, 68 * inter / 32, stream>>>(
                    act.p + row * k * inter, down.p, ds.p, ids.p + row * k, route.p + row * k, nullptr,
                    out.p + row * d, d, inter, k, k, 0);
            }
        });
        bool identical = std::memcmp(batched_act.data(), act.read().data(), act.n * sizeof(B)) == 0 &&
                         std::memcmp(batched_down.data(), out.read().data(), out.n * sizeof(float)) == 0;
        std::printf("MoE batched vs solo R%d: %s\n", r, identical ? "bit identical" : "different");
        require(identical, "MoE batch invariance");
        GroupBuffers buffers(r * k, d);
        Device<B> grouped_act(act.n);
        Device<float> grouped_down(out.n);
        for (int batch : (r == 6 ? Vec<int>{6, 1} : Vec<int>{r, 6, 1})) {
            replay([&] {
                for (int row = 0; row < r; row += batch)
                    buffers.run(x.p + row * d, gu.p, gs.p, down.p, ds.p, ids.p + row * k, route.p + row * k,
                                nullptr, 0, grouped_act.p + row * k * inter, grouped_down.p + row * d, batch, d,
                                inter, k, k);
            });
            bits("fixture grouped gate/up R" + std::to_string(r) + " batch=" + std::to_string(batch),
                 grouped_act.read(), batched_act);
            bits("fixture grouped down R" + std::to_string(r) + " batch=" + std::to_string(batch),
                 grouped_down.read(), batched_down);
        }
        CU(cudaMemsetAsync(grouped_act.p, 0xa5, grouped_act.n * sizeof(B), stream));
        replay([&] {
            tf_mxfp4_group_pairs_kernel<<<1, 256, 0, stream>>>(ids.p, buffers.work.p, r, k, k);
            tf_mxfp4_moe_grouped_gate_up_kernel<<<dim3(inter / 32, r * k), 512, 4 * 68 * (d / 32), stream>>>(
                x.p, gu.p, gs.p, buffers.work.p, grouped_act.p, d, inter, k);
        });
        bits("fixture legacy grouped gate/up R" + std::to_string(r), grouped_act.read(), batched_act);
        // Row-wise channel argmax is a local projection diagnostic.
        int top1_matches = 0;
        const auto projected = grouped_down.read();
        for (int row = 0; row < r; ++row) {
            auto a = projected.begin() + row * d;
            auto b = published_down.begin() + row * d;
            top1_matches += std::max_element(a, a + d) - a == std::max_element(b, b + d) - b;
        }
        std::printf("PyTorch down channel top1 R%d: %d/%d\n", r, top1_matches, r);
        require(top1_matches == r, "fixture down top1");
        auto input = as_double(x.read());
        auto picks = ids.read();
        auto prob = route.read();
        Vec<double> ref_act(act.n), ref_down(out.n);
        for (int pair = 0; pair < r * k; ++pair) {
            int e = picks[pair], row = pair / k;
            double* a = &ref_act[pair * inter];
            for (int o = 0; o < inter; ++o) {
                size_t off = (e * inter + o) * d;
                float gate = std::min(project(&input[row * d], &w1[off], d), 10.f);
                float up = std::clamp(project(&input[row * d], &w3[off], d), -10.f, 10.f);
                a[o] = bf_round((gate / (1.f + std::exp(-gate))) * up);
            }
            for (int o = 0; o < d; ++o)
                ref_down[row * d + o] += double(prob[pair]) * project(a, &w2[(e * d + o) * inter], inter);
        }
        compare("FP64 gate/up R" + std::to_string(r), act.read(), ref_act, 1e-2);
        compare("FP64 chained down R" + std::to_string(r), out.read(), ref_down, 1e-4);
        std::printf("FP64 vs published down R%d: max_abs=%.12g\n", r, max_diff(ref_down, published_down));
        act.write(load<B>(prefix + "gate_up_bf16", act.n));
        replay([&] {
            tf_mxfp4_moe_down_kernel<<<dim3(d / 8, r), 256, 68 * inter / 32, stream>>>(
                act.p, down.p, ds.p, ids.p, route.p, nullptr, out.p, d, inter, k, k, 0);
        });
        compare("PyTorch standalone down R" + std::to_string(r), out.read(), published_down, 1e-4);
    }
    // Track C dense mode uses the same byte layout as one down matrix.
    // The 32 real activation rows include values close to BF16 midpoints.
    auto dense_x = load<B>(moe + "R24_gate_up_bf16", 24 * k * inter);
    dense_x.resize(32 * inter);
    Device<B> dense_in(dense_x), dense_out(32 * d);
    auto full_x = as_double(dense_x);
    Vec<double> dense_ref(dense_out.n);
    for (int row = 0; row < 32; ++row)
        for (int o = 0; o < d; ++o)
            dense_ref[row * d + o] = bf_round(project(&full_x[row * inter], &w2[o * inter], inter));
    replay([&] {
        tf_mxfp4_linear_kernel<<<dim3(d / 8, 32), 256, 68 * inter / 32, stream>>>(dense_in.p, down.p, ds.p,
                                                                                  dense_out.p, inter, d, 0);
    });
    compare("FP64 linear BF16 real weights", dense_out.read(), dense_ref, 1e-2);
    constexpr int parts = 6 * 32 * 8;
    Device<float> pm(load<float>(attn + "pm", parts)), pl(load<float>(attn + "pl", parts)),
        po(load<float>(attn + "po", parts * 512)), sink(load<float>(attn + "attn_sink", 32));
    Device<B> q(load<B>(attn + "q", 6 * 32 * 512)), keys(load<B>(attn + "kv_blk", 6 * 512)), merged(q.n);
    replay([&] {
        tf_dfly_reduce_with_block_kernel<<<dim3(6, 32), 128, 0, stream>>>(pm.p, pl.p, po.p, q.p, keys.p, sink.p,
                                                                          merged.p, 8);
    });
    compare("PyTorch 128+512+6+sink", merged.read(), as_double(load<B>(attn + "merged", q.n)), 1e-2);
    Device<uint8_t> alive(load<uint8_t>(attn + "alive", 2));
    Device<B> cache(load<B>(attn + "cache", 2 * 6 * 512));
    Device<float> rel(load<float>(attn + "rel_bias", 32 * 16)), bs(load<float>(attn + "block_sink", 32)),
        bias(load<float>(attn + "gate_bias", 32 * 16));
    for (int proposal = 0; proposal < 5; ++proposal) {
        const int slot_s = proposal + 1;
        std::string prefix = attn + "k" + std::to_string(proposal) + "_";
        Device<B> query(load<B>(prefix + "q", 2 * 32 * 512)), ctx(load<B>(prefix + "ctx", query.n)),
            logits(load<B>(prefix + "gate_logits", 2 * 32)), out(query.n);
        auto launch = [&] {
            tf_dfly_gated_block_attn_kernel<<<dim3(2, 32), 128, 0, stream>>>(
                query.p, cache.p, ctx.p, alive.p, rel.p, bs.p, logits.p, bias.p, out.p, 6, slot_s, 0);
        };
        auto expected = as_double(load<B>(prefix + "out", query.n));
        replay(launch);
        compare("PyTorch gated slot " + std::to_string(slot_s), out.read(), expected, 1e-2);
        if (slot_s == 5) {
            auto masked = rel.read();
            for (int h = 0; h < 32; ++h)
                masked[h * 16 + slot_s] = -INFINITY; // j=0 is the only key at this distance.
            rel.write(masked);
            replay(launch);
            negative("omitted anchor at slot 5", max_diff(out.read(), expected));
        }
    }
}

// Time actual launches after warmup. Events use the same ordered stream as the kernel.
// Report per-kernel latency only; isolated timings have no speculative-decoding score.
template <class Kernel, class Launch>
static void time_kernel(const char* label, Kernel kernel, int threads, size_t smem, Launch launch) {
    int blocks_per_sm;
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, threads, smem));
    cudaEvent_t begin, end;
    CU(cudaEventCreate(&begin));
    CU(cudaEventCreate(&end));
    for (int i = 0; i < 3; ++i)
        launch();
    Vec<float> times;
    for (int i = 0; i < 21; ++i) {
        CU(cudaEventRecord(begin, stream));
        launch();
        CU(cudaGetLastError());
        CU(cudaEventRecord(end, stream));
        CU(cudaEventSynchronize(end));
        float ms;
        CU(cudaEventElapsedTime(&ms, begin, end));
        times.push_back(ms * 1000);
    }
    std::sort(times.begin(), times.end());
    std::printf("%-20s resident_warps_per_SM=%d median_us=%.3f\n", label, blocks_per_sm * threads / 32,
                times[times.size() / 2]);
    CU(cudaEventDestroy(begin));
    CU(cudaEventDestroy(end));
}
template <class T> static void fill(Device<T>& b, int byte) {
    CU(cudaMemsetAsync(b.p, byte, b.n * sizeof(T), stream));
}
// High-entropy weight sectors. Repeat a 1 MiB slab so initialization uses little host RAM.
static void bench_bytes(Device<uint8_t>& bank, uint8_t low, uint8_t mask) {
    Vec<uint8_t> slab(1 << 20);
    for (auto& v : slab)
        v = low + (rng() & mask);
    for (size_t pos = 0; pos < bank.n; pos += slab.size())
        CU(cudaMemcpyAsync(bank.p + pos, slab.data(), std::min(slab.size(), bank.n - pos), cudaMemcpyHostToDevice, stream));
    CU(cudaStreamSynchronize(stream));
}
template <class Launch> struct TimedGraph {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    TimedGraph(Launch launch) {
        CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        CU(cudaGetLastError());
        CU(cudaStreamEndCapture(stream, &graph));
        CU(cudaGraphInstantiate(&exec, graph, 0));
    }
    float time_us(cudaEvent_t begin, cudaEvent_t end) {
        CU(cudaEventRecord(begin, stream));
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaEventRecord(end, stream));
        CU(cudaEventSynchronize(end));
        float ms;
        CU(cudaEventElapsedTime(&ms, begin, end));
        return 1000 * ms;
    }
    ~TimedGraph() {
        CU(cudaGraphExecDestroy(exec));
        CU(cudaGraphDestroy(graph));
    }
};

// Warm both replay graphs and alternate their order on the same stream.
template <class Old, class New>
static void paired(const std::string& label, size_t bytes, int repeats, Old old, New candidate) {
    TimedGraph a([&] { for (int i = 0; i < repeats; ++i) old(); });
    TimedGraph b([&] { for (int i = 0; i < repeats; ++i) candidate(); });
    cudaEvent_t begin, end;
    CU(cudaEventCreate(&begin));
    CU(cudaEventCreate(&end));
    for (float elapsed = 0; elapsed < 150000.f;)
        elapsed += a.time_us(begin, end) + b.time_us(begin, end);
    Vec<float> base, next;
    for (int i = 0; i < 31; ++i) {
        float x, y;
        if (i % 2) { x = a.time_us(begin, end); y = b.time_us(begin, end); }
        else       { y = b.time_us(begin, end); x = a.time_us(begin, end); }
        base.push_back(x / repeats);
        next.push_back(y / repeats);
    }
    std::sort(base.begin(), base.end());
    std::sort(next.begin(), next.end());
    float x = base[15], y = next[15];
    std::printf("%-30s base_us=%.3f new_us=%.3f base_GB/s=%.2f new_GB/s=%.2f speedup=%.4f\n",
                label.c_str(), x, y, bytes / (1000. * x), bytes / (1000. * y), x / y);
    CU(cudaEventDestroy(begin));
    CU(cudaEventDestroy(end));
}

template <class T, class Run>
static void compare_kernel(const BaselineImage& image, const char* name, const void* kernel,
                           const std::string& cell, size_t bytes, int repeats, Device<T>& output, Run run) {
    auto baseline = image.get(name);
    auto a = [&] { run(baseline); };
    auto b = [&] { run(kernel); };
    replay(a);
    auto expected = output.read();
    CU(cudaMemsetAsync(output.p, 0xa5, output.n * sizeof(T), stream));
    replay(b);
    bits(cell, output.read(), expected);
    paired(cell, bytes, repeats, a, b);
}

static void compare_hot(const std::string& directory) {
    BaselineImage attn(directory, "dsv41_dfly2"), moe(directory, "dsv41_mxfp4_moe");
    constexpr int splits = 8, hd = 512, heads = 32;
    for (int n : {1, 4}) {
        std::string cell = " x" + std::to_string(n);
        int rows = 6 * n;
        Device<B> q(bf_random(rows * heads * hd, 1.f)), kv(bf_random(rows * hd, 1.f));
        Device<B> ctx(bf_random(n * heads * hd, 1.f)), merged(q.n), corrected(ctx.n);
        Device<uint8_t> alive(Vec<uint8_t>(n, 1));
        Device<float> pm(rows * heads * splits), pl(pm.n), po(pm.n * hd), bias(16 * heads), sink(heads), gate(n * heads);
        auto randomize = [](Device<float>& buffer) {
            Vec<float> data(buffer.n);
            for (auto& v : data) v = uniform(1.f);
            buffer.write(data);
        };
        randomize(pm); randomize(po); randomize(bias); randomize(sink); randomize(gate);
        pl.write(Vec<float>(pl.n, 1.f));
        // Logical tensor bytes per launch. Reused keys and biases count once.
        size_t bytes = 4 * (pm.n + pl.n + po.n + sink.n) + 2 * (q.n + kv.n + merged.n);
        compare_kernel(attn, "tf_dfly_reduce_with_block_kernel", (const void*)tf_dfly_reduce_with_block_kernel,
            "reduce" + cell, bytes, 16, merged, [&](const void* f) {
                launch(f, dim3(rows, heads), 128, 0, pm.p, pl.p, po.p, q.p, kv.p, sink.p, merged.p, splits);
            });
        for (int slot = 1; slot <= 5; ++slot) {
            bytes = 2 * (3 * corrected.n + n * (slot + 1) * hd) + 4 * (gate.n + (slot + 3) * heads) + alive.n;
            compare_kernel(attn, "tf_dfly_gated_block_attn_kernel", (const void*)tf_dfly_gated_block_attn_kernel,
                "gated slot " + std::to_string(slot) + cell, bytes, 32, corrected, [&](const void* f) {
                    launch(f, dim3(n, heads), 128, 0, q.p, kv.p, ctx.p, alive.p, bias.p, sink.p, gate.p,
                           bias.p, corrected.p, 6, slot, 1);
                });
        }
        Device<float> scores(rows * 128), rb(128), weights(rows * 4);
        Device<int> ids(rows * 4);
        randomize(scores); randomize(rb);
        auto route = [&](const void* f) { launch(f, rows, 128, 0, scores.p, rb.p, ids.p, weights.p, 3u); };
        replay([&] { route(attn.get("tf_dfly_route_kernel")); });
        auto expected_ids = ids.read();
        compare_kernel(attn, "tf_dfly_route_kernel", (const void*)tf_dfly_route_kernel, "route" + cell,
                       4 * (scores.n + rb.n + weights.n + ids.n), 64, weights, route);
        bits("route IDs" + cell, ids.read(), expected_ids);
        for (int vocab : {64408, 64640}) {
            Device<float> logits(n * vocab);
            randomize(logits);
            Device<DFlyTop1> top(n);
            compare_kernel(attn, "tf_dfly_argmax_lse_kernel", (const void*)tf_dfly_argmax_lse_kernel,
                "argmax " + std::to_string(vocab) + cell, 4 * logits.n + 16 * n, 8, top, [&](const void* f) {
                    launch(f, n, 256, 0, logits.p, top.p, vocab, 1);
                });
        }
        for (int fp32 : {0, 1}) {
            int k = fp32 ? 2560 : 5120, width = fp32 ? 5120 : 2560;
            Device<uint8_t> codes(size_t(k) * width / 2), scales(codes.n / 16);
            Device<B> x(bf_random(n * k, 1.f));
            Device<float> pre(n * width);
            Device<uint8_t> out((fp32 ? 4 : 2) * size_t(n) * width);
            bench_bytes(codes, 0, 255); bench_bytes(scales, 115, 7); randomize(pre);
            compare_kernel(moe, "tf_mxfp4_linear_add_kernel", (const void*)tf_mxfp4_linear_add_kernel,
                "linear_add " + std::string(fp32 ? "FP32" : "BF16") + cell, codes.n + scales.n, 4, out,
                [&](const void* f) { launch(f, dim3(width / 8, (n + 1) / 2), 256, std::min(n, 2) * 68 * (k / 32),
                                             x.p, codes.p, scales.p, pre.p, out.p, k, width, n, width, fp32); });
        }
    }
}

static void bench_grouped(const BaselineImage* baseline = nullptr, bool gate_only = false) {
    constexpr int d = 5120, inter = 1152, k = 3, stride = 4, experts = 128;
    size_t matrix = size_t(experts) * d * inter;
    Device<uint8_t> gu(matrix), gs(matrix / 16), down(matrix / 2), ds(matrix / 32);
    bench_bytes(gu, 0, 255);
    bench_bytes(gs, 117, 7);
    bench_bytes(down, 0, 255);
    bench_bytes(ds, 117, 7);
    cudaEvent_t begin, end;
    CU(cudaEventCreate(&begin));
    CU(cudaEventCreate(&end));
    for (int rows : {6, 24})
        for (bool zipf : {false, true}) {
            Vec<int32_t> ids(rows * stride, 128);
            Vec<double> masses(experts);
            Vec<int> histogram(experts);
            for (int e = 0; e < experts; ++e)
                masses[e] = zipf ? 1. / (e + 1) : 1.;
            std::discrete_distribution<int> draw(masses.begin(), masses.end());
            std::mt19937 generator(513);
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < k; ++j) {
                    auto first = ids.begin() + r * stride, slot = first + j;
                    do {
                        *slot = draw(generator);
                    } while (std::find(first, slot, *slot) != slot);
                    ++histogram[*slot];
                }
            Device<int32_t> pick(ids);
            Device<float> route(Vec<float>(rows * stride, 1.f / k)), out(rows * d), grouped_out(rows * d);
            Device<B> x(bf_random(rows * d, 1)), act(rows * k * inter), grouped_act(act.n);
            GroupBuffers buffers(rows * k, d);
            int tiles = 0;
            for (int count : histogram)
                tiles += (count + 3) / 4;
            size_t gate_bytes = size_t(d) * inter * 17 / 16;
            if (gate_only) {
                std::string cell = " R" + std::to_string(rows) + (zipf ? " Zipf" : " uniform");
                replay([&] { tf_mxfp4_group_pairs_kernel<<<1, 256, 0, stream>>>(pick.p, buffers.work.p, rows, k, stride); });
                dim3 single_grid(inter / 8, rows * k), group_grid(inter / 32, rows * k);
                auto single = [&](const void* f) {
                    launch(f, single_grid, 256, 68 * (d / 32), x.p, gu.p, gs.p, pick.p, act.p, d, inter, k, stride);
                };
                auto group = [&](const void* f, int threads, int shared) {
                    launch(f, group_grid, threads, shared, x.p, gu.p, gs.p, buffers.work.p, grouped_act.p, d, inter, k);
                };
                auto old_single = baseline->get("tf_mxfp4_moe_gate_up_kernel");
                auto old_group = baseline->get("tf_mxfp4_moe_grouped_gate_up_kernel");
                auto next_single = [&] { single((const void*)tf_mxfp4_moe_gate_up_kernel); };
                auto next_group = [&](int threads, int shared) {
                    group((const void*)tf_mxfp4_moe_grouped_gate_up_kernel, threads, shared);
                };
                int legacy = 4 * 68 * (d / 32), compact = mxfp4::gate_shared_bytes(d);
                paired("ungrouped" + cell, gate_bytes * rows * k, 2, [&] { single(old_single); }, next_single);
                replay(next_single);
                auto expected = act.read();
                for (int geometry = 0; geometry < 3; ++geometry) {
                    int threads = geometry == 0 ? 256 : 512;
                    int shared = geometry == 2 ? legacy : compact;
                    auto candidate = [&] { next_group(threads, shared); };
                    std::string label = "grouped " + std::to_string(threads) + "/" + std::to_string(shared) + cell;
                    paired(label, gate_bytes * tiles, 2, [&] { group(old_group, 512, legacy); }, candidate);
                    CU(cudaMemsetAsync(grouped_act.p, 0xa5, grouped_act.n * sizeof(B), stream));
                    replay(candidate);
                    bits(label, grouped_act.read(), expected);
                }
                continue;
            }
            TimedGraph old([&] {
                tf_mxfp4_moe_gate_up_kernel<<<dim3(inter / 8, rows * k), 256, 68 * (d / 32), stream>>>(
                    x.p, gu.p, gs.p, pick.p, act.p, d, inter, k, stride);
                tf_mxfp4_moe_down_kernel<<<dim3(d / 8, rows), 256, 68 * (inter / 32), stream>>>(
                    act.p, down.p, ds.p, pick.p, route.p, nullptr, out.p, d, inter, k, stride, 0);
            });
            TimedGraph grouped([&] {
                buffers.run(x.p, gu.p, gs.p, down.p, ds.p, pick.p, route.p, nullptr, 0, grouped_act.p,
                            grouped_out.p, rows, d, inter, k, stride);
            });
            constexpr int repeats = 128;
            TimedGraph bucket([&] {
                for (int i = 0; i < repeats; ++i)
                    tf_mxfp4_group_pairs_kernel<<<1, 256, 0, stream>>>(pick.p, buffers.work.p, rows, k, stride);
            });
            // Let a desktop GPU leave the idle clock state before collecting paired medians.
            for (float elapsed = 0; elapsed < 350000.f;)
                elapsed += old.time_us(begin, end) + grouped.time_us(begin, end);
            Vec<float> single, tiled, bucketing;
            for (int i = -4; i < 31; ++i) {
                float a, b;
                if (i % 2) {
                    a = old.time_us(begin, end);
                    b = grouped.time_us(begin, end);
                } else {
                    b = grouped.time_us(begin, end);
                    a = old.time_us(begin, end);
                }
                float c = bucket.time_us(begin, end) / repeats;
                if (i >= 0) {
                    single.push_back(a);
                    tiled.push_back(b);
                    bucketing.push_back(c);
                }
            }
            auto median = [](Vec<float> &v) {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            float a = median(single), b = median(tiled);
            std::printf("R%d %s tiles=%d/%d ungrouped_us=%.3f grouped_us=%.3f speedup=%.4fx bucket_us=%.3f\n",
                        rows, zipf ? "Zipf(1)" : "uniform", tiles, rows * k, a, b, a / b, median(bucketing));
            size_t down_bytes = gate_bytes / 2;
            std::printf("effective packed weight GB/s: ungrouped=%.2f grouped=%.2f\n",
                        (gate_bytes + down_bytes) * rows * k / (1000. * a),
                        (gate_bytes + down_bytes) * tiles / (1000. * b));
            if (baseline) {
                std::string cell = " R" + std::to_string(rows) + (zipf ? " Zipf" : " uniform");
                int pairs = rows * k;
                dim3 gg(inter / 32, pairs), gd(d / 32, pairs);
                int sg = 4 * 68 * (d / 32), sd = 4 * 68 * (inter / 32);
                auto old_bucket = baseline->get("tf_mxfp4_group_pairs_kernel");
                auto old_gate = baseline->get("tf_mxfp4_moe_grouped_gate_up_kernel");
                auto old_down = baseline->get("tf_mxfp4_moe_grouped_down_kernel");
                auto old_reduce = baseline->get("tf_mxfp4_moe_reduce_kernel");
                auto before = [&] {
                    launch(old_bucket, 1, 256, 0, pick.p, buffers.work.p, rows, k, stride);
                    launch(old_gate, gg, 512, sg, x.p, gu.p, gs.p, buffers.work.p, grouped_act.p, d, inter, k);
                    launch(old_down, gd, 256, sd, grouped_act.p, down.p, ds.p, buffers.work.p, buffers.partial.p, d, inter);
                    launch(old_reduce, dim3(d / 256, rows), 256, 0, buffers.partial.p, route.p,
                           static_cast<const void*>(nullptr), grouped_out.p, d, k, stride, 0);
                };
                paired("grouped" + cell, (gate_bytes + down_bytes) * tiles, 2, before, [&] {
                    buffers.run(x.p, gu.p, gs.p, down.p, ds.p, pick.p, route.p, nullptr, 0,
                                grouped_act.p, grouped_out.p, rows, d, inter, k, stride);
                });
                compare_kernel(*baseline, "tf_mxfp4_moe_grouped_gate_up_kernel",
                    (const void*)tf_mxfp4_moe_grouped_gate_up_kernel, "gate/up" + cell, gate_bytes * tiles, 2,
                    grouped_act, [&](const void* f) { launch(f, gg, 512, sg, x.p, gu.p, gs.p, buffers.work.p,
                                                             grouped_act.p, d, inter, k); });
                compare_kernel(*baseline, "tf_mxfp4_moe_grouped_down_kernel",
                    (const void*)tf_mxfp4_moe_grouped_down_kernel, "down" + cell, down_bytes * tiles, 2,
                    buffers.partial, [&](const void* f) { launch(f, gd, 256, sd, grouped_act.p, down.p, ds.p,
                                                                buffers.work.p, buffers.partial.p, d, inter); });
                // Pack the same descriptors and order into the smaller launch ABI. Measure the
                // cost of trailing CTAs independently of the cost of obtaining a host tile count.
                auto work = buffers.work.read();
                int live = std::count_if(work.begin(), work.begin() + pairs, [](int desc) { return desc != 0; });
                work.erase(work.begin() + live, work.begin() + pairs);
                Device<int32_t> compact(work);
                auto both = [&](int count, const int32_t* order) {
                    tf_mxfp4_moe_grouped_gate_up_kernel<<<dim3(gg.x,count),512,sg,stream>>>(
                        x.p,gu.p,gs.p,order,grouped_act.p,d,inter,k);
                    tf_mxfp4_moe_grouped_down_kernel<<<dim3(gd.x,count),256,sd,stream>>>(
                        grouped_act.p,down.p,ds.p,order,buffers.partial.p,d,inter);
                };
                auto expected_partial = buffers.partial.read();
                CU(cudaMemsetAsync(buffers.partial.p, 0xa5, buffers.partial.n * sizeof(float), stream));
                replay([&] { both(live, compact.p); });
                bits("compact partial" + cell, buffers.partial.read(), expected_partial);
                paired("full/compact" + cell, (gate_bytes + down_bytes) * tiles, 2,
                       [&] { both(pairs, buffers.work.p); }, [&] { both(live, compact.p); });
            }
            bits("bench gate/up", grouped_act.read(), act.read());
            bits("bench down", grouped_out.read(), out.read());
        }
    CU(cudaEventDestroy(begin));
    CU(cudaEventDestroy(end));
}

// Three independent rank-local layers. Compact only the expert IDs that were
// drawn so the three disjoint weight banks fit alongside a desktop GPU session.
struct MoeEntries {
    bool transposed;
    const void *bucket, *gate, *down, *group_gate, *group_down, *reduce;
    MoeEntries(const BaselineImage* image, bool cached) : transposed(cached) {
#define ENTRY(member, name) member = image ? (const void*)image->get(#name) : (const void*)name
        if (cached) {
            ENTRY(bucket, tf_mxfp4_moe_prepare_kernel);
            ENTRY(group_gate, tf_mxfp4_moe_cached_gate_up_kernel);
        } else {
            ENTRY(bucket, tf_mxfp4_group_pairs_kernel);
            ENTRY(group_gate, tf_mxfp4_moe_grouped_gate_up_kernel);
        }
        ENTRY(gate, tf_mxfp4_moe_gate_up_kernel);
        ENTRY(down, tf_mxfp4_moe_down_kernel);
        ENTRY(group_down, tf_mxfp4_moe_grouped_down_kernel);
        ENTRY(reduce, tf_mxfp4_moe_reduce_kernel);
#undef ENTRY
    }
};

static Vec<int32_t> draw_routes(int rows, bool clustered, int seed) {
    constexpr int k = 3, stride = 4;
    Vec<int32_t> ids(rows * stride, 128);
    Vec<double> masses(128);
    for (int e = 0; e < 128; ++e)
        masses[e] = clustered ? std::pow(1. + e, -1.2) : 1.;
    std::discrete_distribution<int> draw(masses.begin(), masses.end());
    std::mt19937 gen(seed);
    for (int r = 0; r < rows; ++r) {
        int* first = ids.data() + r * stride;
        int keep = clustered && r % 6 ? 1 + ((r + seed) % 2) : 0;
        int start = gen() % k;
        for (int j = 0; j < k; ++j) {
            if (j < keep)
                first[j] = first[-stride + (start + j) % k];
            else
                do {
                    first[j] = draw(gen);
                } while (std::find(first, first + j, first[j]) != first + j ||
                         (keep && std::find(first - stride, first - stride + k, first[j]) != first - stride + k));
        }
    }
    return ids;
}

// Repeat eight distinct channels per expert so the scalar CPU oracle can cover
// every output of a full TP2 layer quickly. The timing benchmark exercises the full packed channel layout.
static Vec<uint8_t> expand_channels(const Vec<uint8_t>& packed, int experts, int channels) {
    size_t tile = packed.size() / experts;
    Vec<uint8_t> result(tile * experts * (channels / 8));
    for (int e = 0; e < experts; ++e)
        for (int c = 0; c < channels; c += 8)
            std::copy_n(packed.data() + e * tile, tile, result.data() + (e * channels + c) / 8 * tile);
    return result;
}

static float down_reference(const B* x, const double* weights, int width) {
    float lanes[32]{};
    for (int g = 0; g < width / 32; ++g) {
        float words[4]{};
        for (int j = 0; j < 32; ++j) {
            int i = 32 * g + j;
            words[j / 8] = std::fma(float(x[i]), float(weights[i]), words[j / 8]);
        }
        lanes[g % 32] += (words[0] + words[1]) + (words[2] + words[3]);
    }
    for (int delta = 16; delta; delta /= 2)
        for (int i = 0; i < delta; ++i)
            lanes[i] += lanes[i + delta];
    return lanes[0];
}

static void test_moe_parity() {
    constexpr int rows = 24, d = 5120, inter = 1152, k = 3, stride = 4;
    for (bool clustered : {false, true}) {
        auto ids = draw_routes(rows, clustered, 764);
        int experts = 0;
        Vec<int> remap(128, -1);
        for (int& e : ids)
            if (e < 128) {
                if (remap[e] < 0)
                    remap[e] = experts++;
                e = remap[e];
            }
        Pack gu(experts * 8, d, 2, 119), down(experts * 8, inter, 1, 120);
        Device<uint8_t> gc(expand_channels(gu.code, experts, inter)), gs(expand_channels(gu.scale, experts, inter));
        Device<uint8_t> dc(expand_channels(down.code, experts, d)), ds(expand_channels(down.scale, experts, d));
        Vec<B> input(rows * d), reference_act(rows * k * inter);
        // Bounded dyadic inputs exercise an independent sequential FP32 gate/up oracle.
        for (auto& v : input)
            v = B((int(rng() % 255) - 127) / 128.f);
        Vec<float> weights(rows * stride), shared(rows * d), reference_out(rows * d);
        for (float& v : weights)
            v = uniform(0.75f);
        for (float& v : shared)
            v = uniform(.25f);
        for (int r = 0; r < rows; ++r) {
            float output[8]{};
            for (int slot = 0; slot < k; ++slot) {
                int e = ids[r * stride + slot];
                B* a = reference_act.data() + (r * k + slot) * inter;
                for (int c = 0; c < 8; ++c) {
                    float gate = 0, up = 0;
                    const double* w = gu.weights.data() + (e * 8 + c) * 2 * d;
                    for (int i = 0; i < d; ++i) {
                        gate = std::fma(float(input[r * d + i]), float(w[i]), gate);
                        up = std::fma(float(input[r * d + i]), float(w[d + i]), up);
                    }
                    gate = std::min(gate, 10.f);
                    a[c] = B(gate / (1.f + std::exp(-gate)) * std::clamp(up, -10.f, 10.f));
                }
                for (int i = 8; i < inter; ++i)
                    a[i] = a[i % 8];
                for (int c = 0; c < 8; ++c) {
                    float v = down_reference(a, down.weights.data() + (e * 8 + c) * inter, inter);
                    output[c] = std::fma(v, weights[r * stride + slot], output[c]);
                }
            }
            for (int c = 0; c < d; ++c)
                reference_out[r * d + c] = output[c % 8] + shared[r * d + c];
        }
        Device<B> x(input), act(reference_act.size());
        Device<float> route(weights), residual(shared), out(reference_out.size());
        Device<int> pick(ids);
        GroupBuffers buffers(rows * k, d);
        Vec<float> solo;
        Vec<B> solo_act;
        for (int batch : {1, 6, 12, 24})
            for (bool grouped : {false, true}) {
                replay([&] {
                    CU(cudaMemsetAsync(out.p, 0xa5, out.n * sizeof(float), stream));
                    CU(cudaMemsetAsync(act.p, 0xa5, act.n * sizeof(B), stream));
                    for (int r = 0; r < rows; r += batch) {
                        B *input_row = x.p + r * d, *a = act.p + r * k * inter;
                        int* id = pick.p + r * stride;
                        float *w = route.p + r * stride, *res = residual.p + r * d, *y = out.p + r * d;
                        if (grouped)
                            buffers.run(input_row, gc.p, gs.p, dc.p, ds.p, id, w, res, 1, a, y, batch, d, inter, k,
                                        stride);
                        else {
                            tf_mxfp4_moe_gate_up_kernel<<<dim3(inter / 8, batch * k), 256, 68 * (d / 32), stream>>>(
                                input_row, gc.p, gs.p, id, a, d, inter, k, stride);
                            tf_mxfp4_moe_down_kernel<<<dim3(d / 8, batch), 256, 68 * (inter / 32), stream>>>(
                                a, dc.p, ds.p, id, w, res, y, d, inter, k, stride, 1);
                        }
                    }
                });
                auto got = out.read();
                auto activation = act.read();
                std::string label = (clustered ? "clustered" : "uniform") +
                                    std::string(grouped ? " grouped R" : " ungrouped R") + std::to_string(batch);
                if (batch == 1 && !grouped) {
                    bits(label + " CPU FP32 gate", activation, reference_act);
                    bits(label + " CPU FP32 output", got, reference_out);
                    solo = got;
                    solo_act = activation;
                } else {
                    bits(label + " solo gate", activation, solo_act);
                    bits(label + " solo output", got, solo);
                }
            }
    }
}

static void bench_moe_layers(const BaselineImage& baseline, const BaselineImage* candidate, bool profile) {
    constexpr int d = 5120, inter = 1152, k = 3, stride = 4, layers = 3;
    MoeEntries old(&baseline, false), next(candidate, true);
    enum Stage { gate_up, project_down, prepare, grouped_gate, grouped_down, reduce, stage_count };
    for (int rows : {6, 24})
        for (bool clustered : {false, true}) {
            Vec<int32_t> ids;
            int bases[layers], total = 0, tiles[layers];
            for (int l = 0; l < layers; ++l) {
                auto picks = draw_routes(rows, clustered, 513 + l);
                Vec<int> hist(128), remap(128);
                for (int e : picks)
                    if (e < 128)
                        ++hist[e];
                bases[l] = total;
                tiles[l] = 0;
                for (int e = 0; e < 128; ++e)
                    if (hist[e]) {
                        remap[e] = total++ - bases[l];
                        tiles[l] += (hist[e] + 3) / 4;
                    }
                for (int e : picks)
                    ids.push_back(e == 128 ? e : remap[e]);
            }
            size_t matrix = size_t(d) * inter;
            Device<uint8_t> gu(total * matrix), gs(gu.n / 16), down(gu.n / 2), ds(gu.n / 32);
            bench_bytes(gu, 0, 255);
            bench_bytes(gs, 117, 7);
            bench_bytes(down, 0, 255);
            bench_bytes(ds, 117, 7);
            Device<int32_t> pick(ids);
            Device<B> x(bf_random(layers * rows * d, 1.f)), act(rows * k * inter);
            Device<float> route(Vec<float>(rows * stride, 1.f / k)), shared(Vec<float>(rows * d, .125f)), out(rows * d);
            GroupBuffers buffers(rows * k, d);
            auto stage = [&](const MoeEntries& f, int l, int which) {
                auto base = size_t(bases[l]) * matrix;
                auto* p = pick.p + l * rows * stride;
                auto* input = x.p + l * rows * d;
                switch (which) {
                case gate_up:
                    launch(f.gate, dim3(inter / 8, rows * k), 256, 68 * (d / 32), input, gu.p + base, gs.p + base / 16,
                           p, act.p, d, inter, k, stride);
                    break;
                case project_down:
                    launch(f.down, dim3(d / 8, rows), 256, 68 * (inter / 32), act.p, down.p + base / 2,
                           ds.p + base / 32, p, route.p, shared.p, out.p, d, inter, k, stride, 1);
                    break;
                case prepare:
                    if (f.transposed) {
                        launch(f.bucket, 1 + (rows * d / 8 + 255) / 256, 256, 0, p, buffers.work.p, rows, k, stride,
                               input, buffers.partial.p, d);
                        break;
                    }
                    launch(f.bucket, 1, 256, 0, p, buffers.work.p, rows, k, stride);
                    break;
                case grouped_gate:
                    if (f.transposed) {
                        launch(f.group_gate, dim3(inter / 4, std::min(rows * k, 8)), 256, 0, buffers.partial.p,
                               gu.p + base, gs.p + base / 16, buffers.work.p, act.p, d, inter, k, rows * k);
                        break;
                    }
                    launch(f.group_gate, dim3(inter / 32, rows * k), 256, 8192, input, gu.p + base, gs.p + base / 16,
                           buffers.work.p, act.p, d, inter, k);
                    break;
                case grouped_down:
                    launch(f.group_down, dim3(d / 32, rows * k), 256, 4 * 64 * (inter / 32), act.p, down.p + base / 2,
                           ds.p + base / 32, buffers.work.p, buffers.partial.p, d, inter);
                    break;
                case reduce:
                    launch(f.reduce, dim3(d / 256, rows), 256, 0, buffers.partial.p, route.p, shared.p, out.p, d, k,
                           stride, 1);
                    break;
                }
            };
            const std::string cell = " R" + std::to_string(rows) + (clustered ? " clustered" : " uniform");
            std::printf("%s active tiles %d,%d,%d out of %d/layer\n", cell.c_str(), tiles[0], tiles[1], tiles[2],
                        rows * k);
            for (bool grouped : {false, true}) {
                auto layer = [&](const MoeEntries& entry, int l) {
                    for (int s = grouped ? prepare : gate_up; s < (grouped ? stage_count : prepare); ++s)
                        stage(entry, l, s);
                };
                auto run = [&](const MoeEntries& entry) {
                    for (int l = 0; l < layers; ++l)
                        layer(entry, l);
                };
                std::string label = (grouped ? "grouped" : "ungrouped") + cell;
                paired(
                    label, (grouped ? tiles[0] + tiles[1] + tiles[2] : layers * rows * k) * matrix * 51 / 32, 1,
                    [&] { run(old); }, [&] { run(next); });
                if (profile) {
                    paired(
                        "one layer " + label, (grouped ? tiles[0] : rows * k) * matrix * 51 / 32, 1,
                        [&] { layer(old, 0); }, [&] { layer(next, 0); });
                }
                // Compare each layer's intermediate and output to frozen ungrouped.
                for (int l = 0; l < layers; ++l) {
                    replay([&] {
                        stage(old, l, gate_up);
                        stage(old, l, project_down);
                    });
                    auto activation = act.read();
                    auto output = out.read();
                    replay([&] { layer(next, l); });
                    bits(label + " activation", activation, act.read());
                    bits(label + " output", output, out.read());
                }
            }
            if (profile) {
                const char* names[] = {"gate", "down", "bucket", "group gate", "group down", "reduce"};
                for (int s = gate_up; s < stage_count; ++s) {
                    // Seed dependencies for this layer before timing its individual stages.
                    replay([&] {
                        for (int i = prepare; i < stage_count; ++i)
                            stage(old, 0, i);
                    });
                    if (s == grouped_gate)
                        replay([&] { stage(next, 0, prepare); });
                    paired(names[s] + cell, 0, 3, [&] { stage(old, 0, s); }, [&] { stage(next, 0, s); });
                }
            }
        }
}

static void bench_linear() {
    struct Shape { int n,k; bool fp32; };
    for (Shape shape : {Shape{2560,5120,false},{5120,2560,true},{1280,5120,false},{16384,1280,false},
                        {4096,4096,false},{5120,4096,true}}) {
        int k=shape.k,n=shape.n;
        Device<uint8_t> codes(size_t(n)*k/2),scales(size_t(n)*k/32);
        bench_bytes(codes,0,255); bench_bytes(scales,115,7);
        auto packed=codes.read(),sc=scales.read();
        constexpr double mag[]={0,.5,1,1.5,2,3,4,6};
        for (int rows : {1,4,16}) {
            auto hx=bf_random(rows*k,1);
            Vec<float> residual(rows*n);
            for (auto& v:residual) v=uniform(.5f);
            Device<B> x(hx),bf(rows*n);
            Device<float> fp(rows*n),pre(residual);
            void* out=shape.fp32?(void*)fp.p:(void*)bf.p;
            auto launch=[&]{
                tf_mxfp4_linear_add_kernel<<<dim3((n+7)/8,(rows+1)/2),256,(rows==1?1:2)*68*(k/32),stream>>>(
                    x.p,codes.p,scales.p,pre.p,out,k,n,rows,n,shape.fp32);
            };
            std::string label="linear_add "+std::to_string(n)+"x"+std::to_string(k)+" M"+std::to_string(rows);
            time_kernel(label.c_str(),tf_mxfp4_linear_add_kernel,256,(rows==1?1:2)*68*(k/32),launch);
            // Independent FP64 samples from the first, middle and last output tiles of every row.
            auto actual=shape.fp32?as_double(fp.read()):as_double(bf.read());
            Vec<double> samples,expected;
            for (int r=0; r<rows; ++r) for (int o : {0,7,n/2,n-1}) {
                double sum=0;
                for (int c=0; c<k; ++c) {
                    size_t i=size_t(o)*k+c;
                    int nib=(packed[i/2]>>(4*(c%2)))&15;
                    double w=std::ldexp(mag[nib&7],int(sc[i/32])-127);
                    sum+=double(hx[r*k+c])*(nib&8?-w:w);
                }
                float v=float(sum)+residual[r*n+o];
                expected.push_back(shape.fp32?v:bf_round(v));
                samples.push_back(actual[r*n+o]);
            }
            compare(label+" FP64",samples,expected,shape.fp32?1e-4:1e-2);
        }
    }
}

static void bench(int n) {
    constexpr int d = 5120, inter = 1152, topk = 3, experts = 128, vocab = 64640, splits = 8;
    int r = n * 6;
    size_t matrix = size_t(experts) * d * inter;
    Device<uint8_t> gu(matrix), gs(matrix / 16), down(matrix / 2), ds(matrix / 32);
    Device<B> x(r * d), act(r * topk * inter);
    Device<float> out(r * d);
    constexpr int stride = topk + 1;
    Vec<float> scores(r * experts);
    for (auto& v : scores)
        v = uniform(2.f);
    Device<float> router_logits(scores), router_bias(Vec<float>(experts, 0.f)), weights(r * stride);
    Device<int32_t> ids(r * stride);
    bench_bytes(gu, 0, 255);
    bench_bytes(gs, 117, 7);
    bench_bytes(down, 0, 255);
    bench_bytes(ds, 117, 7);
    x.write(bf_random(r * d, 1));
    time_kernel("route", tf_dfly_route_kernel, 128, 0, [&] {
        tf_dfly_route_kernel<<<r, 128, 0, stream>>>(router_logits.p, router_bias.p, ids.p, weights.p, topk);
    });
    time_kernel("gate_up", tf_mxfp4_moe_gate_up_kernel, 256, 68 * d / 32, [&] {
        tf_mxfp4_moe_gate_up_kernel<<<dim3(inter / 8, r * topk), 256, 68 * d / 32, stream>>>(
            x.p, gu.p, gs.p, ids.p, act.p, d, inter, topk, stride);
    });
    time_kernel("down", tf_mxfp4_moe_down_kernel, 256, 68 * inter / 32, [&] {
        tf_mxfp4_moe_down_kernel<<<dim3(d / 8, r), 256, 68 * inter / 32, stream>>>(
            act.p, down.p, ds.p, ids.p, weights.p, nullptr, out.p, d, inter, topk, stride, 0);
    });
    // TP2 hidden-correction down projection, BF16[N,2560] x MXFP4[5120,2560].
    time_kernel("linear", tf_mxfp4_linear_kernel, 256, 68 * 2560 / 32, [&] {
        tf_mxfp4_linear_kernel<<<dim3(d / 8, n), 256, 68 * 2560 / 32, stream>>>(x.p, down.p, ds.p, out.p, 2560,
                                                                                d, 1);
    });
    Device<B> q(r * 32 * 512), kv(r * 512), read(r * 32 * 512), corrected(n * 32 * 512);
    Device<float> pm(r * 32 * splits), pl(pm.n), po(pm.n * 512), bias(32 * 16), sink(32), gate(n * 32);
    Device<uint8_t> alive(n);
    fill(q, 0x3c);
    fill(kv, 0x3c);
    fill(pm, 0);
    fill(pl, 0x3c);
    fill(po, 0x3c);
    fill(bias, 0);
    fill(sink, 0);
    fill(gate, 0x3c);
    fill(alive, 1);
    time_kernel("reduce_with_block", tf_dfly_reduce_with_block_kernel, 128, 0, [&] {
        tf_dfly_reduce_with_block_kernel<<<dim3(r, 32), 128, 0, stream>>>(pm.p, pl.p, po.p, q.p, kv.p, sink.p,
                                                                          read.p, splits);
    });
    time_kernel("gated_block", tf_dfly_gated_block_attn_kernel, 128, 0, [&] {
        tf_dfly_gated_block_attn_kernel<<<dim3(n, 32), 128, 0, stream>>>(
            q.p, kv.p, read.p, alive.p, bias.p, sink.p, gate.p, bias.p, corrected.p, 6, 5, 1);
    });
    time_kernel("mtp_slot0", tf_dfly_mtp_slot0_kernel, 256, 0,
                [&] { tf_dfly_mtp_slot0_kernel<<<dim3(d / 256, n), 256, 0, stream>>>(x.p, q.p, read.p, d); });
    Device<float> logits(n * vocab);
    Device<DFlyTop1> records(n);
    fill(logits, 0x3c);
    time_kernel("argmax_lse", tf_dfly_argmax_lse_kernel, 256, 0,
                [&] { tf_dfly_argmax_lse_kernel<<<n, 256, 0, stream>>>(logits.p, records.p, vocab, 0); });
}

int main(int argc, char** argv) {
    cudaDeviceProp prop;
    CU(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU %s sm_%d%d\n", prop.name, prop.major, prop.minor);
    CU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (argc >= 2 && std::string(argv[1]) == "--bench") {
        int n = argc == 3 ? std::atoi(argv[2]) : 1;
        if (argc > 3 || n < 1 || n > 16)
            return 2;
        std::printf("microbench streams=%d rows=%d topk=3 experts=128\n", n, 6 * n);
        bench(n);
    } else if (argc == 2 && std::string(argv[1]) == "--moe-parity") {
        test_moe_parity();
        std::printf("%d parity checks passed, %d failed\n", passed, failed);
    } else if ((argc == 3 || argc == 4) &&
               (std::string(argv[1]) == "--moe-layers" || std::string(argv[1]) == "--moe-profile")) {
        BaselineImage baseline(argv[2], "dsv41_mxfp4_moe");
        bool profile = std::string(argv[1]) == "--moe-profile";
        if (argc == 4) {
            BaselineImage candidate(argv[3], "dsv41_mxfp4_moe");
            bench_moe_layers(baseline, &candidate, profile);
        } else
            bench_moe_layers(baseline, nullptr, profile);
    } else if (argc == 2 && std::string(argv[1]) == "--bench-linear") {
        bench_linear();
    } else if (argc == 2 && std::string(argv[1]) == "--bench-grouped") {
        bench_grouped();
    } else if (argc == 3 && std::string(argv[1]) == "--bench-gate") {
        BaselineImage baseline(argv[2], "dsv41_mxfp4_moe");
        bench_grouped(&baseline, true);
    } else if (argc == 3 && std::string(argv[1]) == "--compare") {
        BaselineImage baseline(argv[2], "dsv41_mxfp4_moe");
        bench_grouped(&baseline);
        compare_hot(argv[2]);
    } else if ((argc == 3 || argc == 4) && std::string(argv[1]) == "--fixtures") {
        if (argc == 4) {
            BaselineImage baseline(argv[3], "dsv41_mxfp4_moe");
            test_fixtures(argv[2], &baseline);
        } else {
            test_fixtures(argv[2]);
        }
        std::printf("%d fixture checks passed, %d failed\n", passed, failed);
    } else if (argc == 1) {
        test_linear();
        test_route();
        test_buckets();
        test_moe(6, 3);
        test_moe(24, 6);
        test_moe(96, 6);
        test_grouped_scales();
        test_gate_stripe_tail();
        test_reduce(8);
        test_reduce(5);
        test_gated();
        test_mtp();
        test_argmax(64640);
        test_argmax(64408);
        test_argmax(16409); // odd row stride and a partial vector tail
        test_linear_add();
        test_silu_add();
        test_dflash_rms();
        test_step_input();
        test_jacobi_gated();
        test_jacobi_w8_half();
        test_jacobi_prebatch_and_epilogue();
        test_jacobi_topk();
        test_parallel_1pass();
        std::printf("%d checks passed, %d failed\n", passed, failed);
    } else
        return 2;
    CU(cudaStreamDestroy(stream));
    return failed ? 1 : 0;
}
