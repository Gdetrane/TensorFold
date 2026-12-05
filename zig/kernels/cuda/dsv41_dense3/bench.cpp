// Standalone driver-API comparison against the served linear_grouped.cu recompiled for Turing.
#include "args.cuh"
#include <cuda.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void check(CUresult rc, const char* call) {
    if (rc == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(rc, &message);
    std::fprintf(stderr, "%s: %d (%s)\n", call, rc, message);
    std::exit(2);
}
#define CU(call) check((call), #call)

struct Buffer {
    CUdeviceptr ptr;
    size_t size;
    explicit Buffer(size_t n) : ptr(0), size(n) { if (n) CU(cuMemAlloc(&ptr, n)); }
    ~Buffer() { if (ptr) cuMemFree(ptr); }
    Buffer(const Buffer&) = delete;
    template<class T> T* as() const { return reinterpret_cast<T*>(ptr); }
    void put(const void* src) const { CU(cuMemcpyHtoD(ptr, src, size)); }
    std::vector<uint8_t> read(size_t n) const {
        std::vector<uint8_t> result(n);
        if (n) CU(cuMemcpyDtoH(result.data(), ptr, n));
        return result;
    }
    void fill(uint8_t v) const { CU(cuMemsetD8(ptr, v, size)); }
};

static CUfunction symbol(CUmodule module, const std::string& name) {
    CUfunction f;
    CU(cuModuleGetFunction(&f, module, name.c_str()));
    return f;
}

static void compare(const std::vector<uint8_t>& ref, const std::vector<uint8_t>& got, const char* what) {
    if (ref == got) return;
    const auto p = std::mismatch(ref.begin(), ref.end(), got.begin()).first - ref.begin();
    std::fprintf(stderr, "%s mismatch at byte %td: %u vs %u\n", what, p, ref[p], got[p]);
    std::exit(1);
}

struct Shape { const char* name; int k, n, sk, wk, dtype; };
static const Shape shapes[] = {
    {"wq_a",5120,1280,8,4,0}, {"wq_b",1280,16384,1,8,1}, {"wkv",5120,512,8,4,1},
    {"wo_a",4096,1024,8,4,1}, {"wo_b",4096,5120,8,4,2}, {"head",5120,64640,1,8,2},
};

// Two graph replays per window, with poisoned destinations and persistent split counters.
// Timings alternate the kernels over the same ring of distinct packed weight addresses.
static void window(CUmodule candidate, CUfunction oracle, const Shape& s, int k2, GArgs& a,
                   const Buffer& strips, const Buffer& packed, const Buffer& ring, const Buffer& y, const Buffer& rx,
                   const Buffer& z, const Buffer& counters, std::vector<uint8_t>& first_row,
                   std::vector<uint8_t>& first_rot, bool time) {
    auto& l = a.l[0];
    const int m = a.M, bands = (m + 7) / 8;
    const auto suffix = std::to_string(k2) + "_" + std::to_string(s.wk);
    const CUfunction old = symbol(candidate,(m > 16 ? "lanes2_" : "lanes_") + suffix);
    const CUfunction next = symbol(candidate,"small" + std::to_string(bands) + "_" + suffix);
    CUstream stream;
    CU(cuStreamCreate(&stream,CU_STREAM_DEFAULT));
    void* args[] = {&a};
    unsigned blocks = 0;
    for (int i = 0; i < a.n; ++i) blocks += a.l[i].N / 128 * a.l[i].SK;
    auto launch = [&](CUfunction f) {
        const bool folded = f == next && s.wk == 8 && bands == 3;
        const int wk = folded ? 4 : s.wk;
        const int smem = (wk * std::min(m,8) + (folded ? m : 0)) * 512;
        CU(cuLaunchKernel(f,blocks,1,1,wk*32,1,1,smem,stream,args,nullptr));
    };
    auto poison = [&]() { y.fill(0xff); rx.fill(0xff); z.fill(0xff); };
    const size_t row_bytes = l.ldy * (s.dtype == 2 ? 4 : 2);
    const size_t rot_bytes = l.rsuh ? l.ldr * 2 : 0;
    poison();
    auto set_words = [&](CUdeviceptr words) {
        auto p = reinterpret_cast<const uint32_t*>(words);
        for (int i = 0; i < a.n; ++i) {
            a.l[i].T = p;
            p += size_t(a.l[i].K) * a.l[i].N * k2 / 64;
        }
    };
    set_words(strips.ptr);
    launch(oracle);
    CU(cuStreamSynchronize(stream));
    auto gold = y.read(m * row_bytes);
    auto gold_rot = rx.read(rot_bytes * m);
    if (std::all_of(gold.begin(),gold.end(),[](uint8_t v){return v == 0xff;})) std::abort();
    set_words(packed.ptr);
    CUgraph graph;
    CUgraphExec exec;
    CU(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_GLOBAL));
    launch(next);
    CU(cuStreamEndCapture(stream,&graph));
    CU(cuGraphInstantiate(&exec,graph,0));
    for (int rep = 0; rep < 2; ++rep) {
        poison();
        CU(cuGraphLaunch(exec,stream));
        CU(cuStreamSynchronize(stream));
        const auto out = y.read(m * row_bytes);
        compare(gold,out,"V4 graph projection");
        compare(gold_rot,rx.read(m * rot_bytes),"V4 graph folded rotation");
        compare(std::vector<uint8_t>(counters.size,0),counters.read(counters.size),"V4 counters");
        if (m == 6) {
            first_row.assign(out.begin(),out.begin() + row_bytes);
            first_rot = rx.read(rot_bytes);
        } else if (m == 24) {
            compare(first_row,y.read(row_bytes),"V4 R6 vs R24 first row");
            compare(first_rot,rx.read(rot_bytes),"V4 R6 vs R24 folded first row");
        }
    }
    CU(cuGraphExecDestroy(exec)); CU(cuGraphDestroy(graph));
    if (time) {
        static bool warmed = false;
        if (!warmed) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(350);
            do {
                for (int j = 0; j < 20; ++j) launch(old);
                CU(cuStreamSynchronize(stream));
            } while (std::chrono::steady_clock::now() < deadline);
            warmed = true;
        }
        CUevent begin, end;
        CU(cuEventCreate(&begin,0)); CU(cuEventCreate(&end,0));
        std::array<std::array<float,9>,2> samples;
        const int copies = int(ring.size / packed.size);
        for (int rep = -2; rep < 9; ++rep) for (int i = 0; i < 2; ++i) {
            const unsigned arm = unsigned(rep + i) & 1;
            CU(cuEventRecord(begin,stream));
            for (int j = 0; j < copies; ++j) {
                set_words(ring.ptr + size_t(j) * packed.size);
                launch(arm ? next : old);
            }
            CU(cuEventRecord(end,stream)); CU(cuEventSynchronize(end));
            if (rep >= 0) {
                float ms;
                CU(cuEventElapsedTime(&ms,begin,end));
                samples[arm][rep] = ms / copies;
            }
        }
        for (auto& arm : samples) std::sort(arm.begin(),arm.end());
        const float base = samples[0][4], v4 = samples[1][4];
        std::printf("%s,%d,%d,%d,%d,%.6f,%.6f,%.3f,%.3f\n",s.name,s.k,s.n,k2,m,base,v4,
                    packed.size/(1e6*base),packed.size/(1e6*v4));
        std::fflush(stdout);
        CU(cuEventDestroy(begin)); CU(cuEventDestroy(end));
    }
    CU(cuStreamDestroy(stream));
}

static void run(CUmodule ref, CUmodule candidate, Shape s, int k2, std::mt19937& rng, bool edges = false, bool v4 = false, bool timing = true) {
    constexpr int max_m = 128;
    const bool lanes_ok = k2 == 4 || k2 == 6 || k2 == 8 || k2 == 10 || k2 == 12 || k2 == 16;
    const bool qkv = !std::strcmp(s.name,"q_a_kv");
    const int groups = qkv ? 2 : !std::strcmp(s.name,"wo_a_x4") ? 4 : 1;
    const int columns = qkv ? s.n + 512 : groups * s.n;
    const int reserved = v4 ? 24 : max_m;
    if (v4 && !std::strcmp(s.name,"wq_a")) s.dtype = 1;
    const bool rope = !std::strcmp(s.name, "wq_b"), rot = !std::strcmp(s.name, "wo_a") || groups == 4;
    const int ld = columns + 8, ldr = columns + 256, element = s.dtype == 2 ? 4 : 2, nb = s.n / 128;
    const std::string suffix = std::to_string(k2) + "_" + std::to_string(s.wk);
    Buffer strips(size_t(columns)*s.k*k2/16), lanes(strips.size), x(groups*reserved*s.k*2), sv(groups*s.n*2);
    Buffer y(reserved*ld*element), rx(reserved*ldr*2), rs(ldr*2), z(size_t(groups)*s.sk*reserved*s.n*4), counters(groups*8*nb*4);
    Buffer pos(max_m*8), cs(max_m*32*4), sn(cs.size);
    {
        std::vector<uint32_t> words(strips.size/4);
        for (auto& w : words) w = rng();
        strips.put(words.data());
        lanes.put(words.data());
    }
    auto half_data = [&](Buffer& dest) {
        std::vector<half> data(dest.size / 2);
        for (auto& v : data) v = __float2half((int(rng()%1023)-511)/512.f);
        dest.put(data.data());
    };
    half_data(x); half_data(sv); half_data(rs);
    std::array<long long, max_m> positions;
    std::array<float, max_m*32> cosines, sines;
    for (int i = 0; i < max_m; ++i) positions[i] = max_m - i - 1;
    for (int i = 0; i < max_m*32; ++i) {
        cosines[i] = std::cos(0.017f * i);
        sines[i] = std::sin(0.017f * i);
    }
    pos.put(positions.data()); cs.put(cosines.data()); sn.put(sines.data());
    counters.fill(0);
    if (lanes_ok) {
        const int group_words = 32*k2*(k2 == 16 ? 1 : 2);
        void* pack_args[] = {&lanes.ptr};
        CU(cuLaunchKernel(symbol(candidate, "pack_"+std::to_string(k2)), lanes.size/(4*group_words),1,1,
                          128,1,1,0,nullptr,pack_args,nullptr));
        // Unpack full K at both ends of each tensor with the same launch ABI as prefill.
        Buffer unpacked(s.k*128*2);
        for (int block : {0, nb-1}) {
            std::vector<uint8_t> truth;
            for (bool packed : {false,true}) {
                int n = 128;
                int64_t sk = 32*k2, stride = s.k/16*sk;
                auto ptr = (packed ? lanes.ptr : strips.ptr) + block*stride*4;
                void* params[] = {&ptr, &unpacked.ptr, &n, &sk, &stride};
                const auto fn = symbol(packed ? candidate : ref, (packed ? "unpack_" : "ref_unpack_")+std::to_string(k2));
                unpacked.fill(packed ? 0x55 : 0xaa);
                CU(cuLaunchKernel(fn,8,s.k/16,1,32,1,1,0,nullptr,params,nullptr));
                auto data = unpacked.read(unpacked.size);
                if (packed) compare(truth,data,"prefill unpack"); else truth = std::move(data);
            }
        }
    }

    // Visit more than the GB10 24 MiB L2 in *each arm* before revisiting an
    // address. Equal copies make the timed loads independent of weight content.
    const size_t copies = v4 && timing ? std::max<size_t>(5, (32u << 20) / lanes.size + 2) : 0;
    Buffer ring(copies * lanes.size);
    for (size_t i = 0; i < copies; ++i) CU(cuMemcpyDtoD(ring.ptr + i * lanes.size, lanes.ptr, lanes.size));
    const std::array<CUfunction,4> funcs = {symbol(ref,"ref_"+suffix), lanes_ok ? symbol(candidate,"lanes_"+suffix) : nullptr,
                                            lanes_ok ? symbol(candidate,"lanes2_"+suffix) : nullptr, symbol(candidate,"strips2_"+suffix)};
    CUevent start, stop;
    CU(cuEventCreate(&start,0)); CU(cuEventCreate(&stop,0));
    const std::vector<int> rows = edges ? std::vector<int>{17,32,33,128} : std::vector<int>{1,4,6,16,20,24};
    std::vector<uint8_t> first_row, first_rot;
    std::vector<int> windows = {1,2,4,6,8,12,16,24};
    if (v4 && !timing) {
        windows.clear();
        for (int m = 1; m <= 24; ++m) windows.push_back(m);
    }
    for (int m : v4 ? windows : rows) {
        const bool two = m > 16 && m <= 32;
        if (!lanes_ok && !two) continue;
        GArgs a{};
        a.n = 1; a.M = m;
        auto& l = a.l[0];
        l.xh = x.as<half>(); l.svh = sv.as<half>(); l.y = y.as<void>(); l.ldx = s.k; l.ldy = ld;
        l.stride_k = 32*k2; l.stride_nb = s.k/16*l.stride_k;
        l.K = s.k; l.N = s.n; l.SK = s.sk; l.y_dtype = s.dtype;
        l.Z = z.as<float>(); l.counters = counters.as<int>();
        if (rope) {
            l.rpos = pos.as<long long>(); l.rcos = cs.as<float>(); l.rsin = sn.as<float>(); l.rhd = 512; l.rrd = 64;
        }
        if (rot) {
            l.rsuh = rs.as<half>(); l.rxh = rx.as<half>(); l.ldr = ldr; l.roff = 128;
        }
        if (v4) {
            a.n = groups;
            for (int g = 1; g < groups; ++g) {
                auto& view = a.l[g];
                view = l;
                view.first = g * nb * s.sk;
                if (qkv) view.N = 512;
                view.xh += g * reserved * s.k;
                view.svh += g * s.n;
                view.y = y.as<uint8_t>() + g * s.n * element;
                view.roff += g * s.n;
                view.Z += size_t(g) * s.sk * m * s.n;
                view.counters += g * 8 * nb;
            }
            window(candidate,funcs[0],s,k2,a,strips,lanes,ring,y,rx,z,counters,first_row,first_rot,timing);
            continue;
        }
        void* args[] = {&a};
        auto launch = [&](int arm) {
            l.T = (arm == 1 || arm == 2 ? lanes : strips).as<uint32_t>();
            CU(cuLaunchKernel(funcs[arm], nb*s.sk,1,1,32*s.wk,1,1, s.wk*std::min(m,8)*512, nullptr,args,nullptr));
        };
        const int arms = two ? 4 : 2;
        std::vector<uint8_t> gold, gold_rot;
        for (int arm = 0; arm < arms; ++arm) {
            if (!funcs[arm]) continue;
            // Poison every destination before replay. Check padding and output-rotation offsets too.
            y.fill(0xff); rx.fill(0xff); z.fill(0xff);
            launch(arm);
            auto out = y.read(size_t(m)*ld*element);
            if (arm == 0) {
                gold = std::move(out);
                if (rot) gold_rot = rx.read(size_t(m)*ldr*2);
                for (int row = 0; row < m; ++row) {
                    bool nonzero = false;
                    for (int col = 0; col < s.n; ++col) {
                        const auto* v = gold.data() + (row*ld+col)*element;
                        float f;
                        if (s.dtype == 2) std::memcpy(&f,v,4);
                        else if (s.dtype == 0) { half h; std::memcpy(&h,v,2); f = __half2float(h); }
                        else { uint32_t bits = 0; std::memcpy(reinterpret_cast<char*>(&bits)+2,v,2); std::memcpy(&f,&bits,4); }
                        if (!std::isfinite(f)) std::abort();
                        nonzero |= f != 0;
                    }
                    if (!nonzero) std::abort();
                }
            } else {
                compare(gold,out,"projection");
                if (rot) compare(gold_rot,rx.read(size_t(m)*ldr*2),"wo_b.xh");
            }
            compare(std::vector<uint8_t>(counters.size,0),counters.read(counters.size),"split counters");
        }
        if (edges) continue;
        std::array<std::array<float,5>,4> times{};
        for (int rep = 0; rep < 5; ++rep) for (int j = 0; j < arms; ++j) {
            const int arm = (j+rep)%arms;
            CU(cuEventRecord(start,nullptr));
            for (int iter = 0; iter < 3; ++iter) launch(arm);
            CU(cuEventRecord(stop,nullptr)); CU(cuEventSynchronize(stop));
            CU(cuEventElapsedTime(&times[arm][rep],start,stop));
            times[arm][rep] /= 3;
        }
        for (auto& v : times) std::sort(v.begin(),v.end());
        std::printf("%s,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f\n",s.name,s.k,s.n,k2,m,m*s.n,
                    times[0][2],times[1][2],times[2][2],times[3][2]);
        std::fflush(stdout);
    }
    CU(cuEventDestroy(start)); CU(cuEventDestroy(stop));
}

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) return 2;
    const std::string mode = argc == 4 ? argv[3] : "legacy";
    if (mode != "legacy" && mode != "v4" && mode != "verify") return 2;
    CU(cuInit(0));
    CUdevice dev; CUcontext ctx;
    CU(cuDeviceGet(&dev,0)); CU(cuDevicePrimaryCtxRetain(&ctx,dev)); CU(cuCtxSetCurrent(ctx));
    CUmodule ref, candidate;
    CU(cuModuleLoad(&ref,argv[1])); CU(cuModuleLoad(&candidate,argv[2]));
    std::mt19937 rng(31241);
    if (mode != "legacy") {
        std::puts("shape,K,N,K2,M,r24_ms,v4_ms,r24_weight_GBs,v4_weight_GBs");
        for (auto s : shapes) if (std::strcmp(s.name,"head"))
            for (int k2 : {10,12,16}) run(ref,candidate,s,k2,rng,false,true,mode == "v4");
        for (int k2 : {10,12,16})
            run(ref,candidate,{"wo_a_x4",4096,1024,8,4,1},k2,rng,false,true,mode == "v4");
        for (int k2 : {10,12,16})
            run(ref,candidate,{"q_a_kv",5120,1280,8,4,1},k2,rng,false,true,mode == "v4");
        const int windows = 7 * 3 * (mode == "v4" ? 8 : 24);
        std::fprintf(stderr,"%d windows, %d graph replays, 21 R6/R24 row comparisons passed.\n",windows,2*windows);
    } else {
        std::puts("shape,K,N,K2,M,values,ref_ms,lanes_ms,lanes2_ms,strips2_ms");
        for (auto s : shapes) for (int k2 : {4,6,8,10,12,16}) run(ref,candidate,s,k2,rng);
        for (int wk : {4,8}) for (int k2 : {2,3,4,5,6,7,8,10,12,14,16})
            run(ref,candidate,{"edge",1024,256,2,wk,2},k2,rng,true);
        std::fprintf(stderr,"216 benchmark cells passed; boundary cases passed at 17/32/33/128 rows and both warp counts.\n");
    }
    CU(cuModuleUnload(ref)); CU(cuModuleUnload(candidate)); CU(cuDevicePrimaryCtxRelease(dev));
}
