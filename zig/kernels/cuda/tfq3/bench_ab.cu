// Standalone A/B of two unified TFQ3 images on one device, with identical packed inputs.
// Build each revision of ../dsv41_tfq3.cu with nvcc -O3 --use_fast_math -std=c++17 -arch=sm_75 --fatbin.
// nvcc -O3 -std=c++17 -arch=sm_75 bench_ab.cu -lcuda -lcublas -o bench_ab
// ./bench_ab baseline.fatbin candidate.fatbin pw_v3_tables.bin 5120 1152 2 3 48 grouped 64,128,256,512 64
// Timed CSV columns: D,I,GU bits,down bits,routed experts,path,rows,compared bytes,samples,baseline ms,candidate ms.
// pf-ordered-banked tests the full routed grid with a 96-bank device weight pool and a real shared expert.
// The two TF_DS_TFQ3_PF_*_REUSE flags select the candidate projections independently.
// For V8 use TF_DS_TFQ3_DW_V8=1 and D=5120 I=1152. TFQ3_BENCH_GRAPH=1 captures
// both timed paths and compares their replays with the eager baseline.
// Use exports with zero samples for the other kernels: D,I,GU bits,down bits,rows,symbol,compared bytes.
#include "tfq3_common.cuh"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <fstream>
#include <map>
#include <memory>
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
static void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS: %s\n", cublasGetStatusString(status));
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
    void *ptr = nullptr;
    size_t bytes;
    void *host = nullptr;
    explicit Buffer(size_t size, bool host_weights = false) : bytes(size) {
        if (host_weights) {
            check(cudaHostAlloc(&host, size, cudaHostAllocMapped));
            check(cudaHostGetDevicePointer(&ptr, host, 0));
        } else if (size) {
            check(cudaMalloc(&ptr, size));
        }
    }
    Buffer(const Buffer &) = delete;
    ~Buffer() { check(host ? cudaFreeHost(host) : cudaFree(ptr)); }
    void fill(int byte) const { check(cudaMemset(ptr, byte, bytes)); }
    void upload(const void *data) const { check(cudaMemcpy(ptr, data, bytes, cudaMemcpyHostToDevice)); }
    std::vector<unsigned char> read() const {
        std::vector<unsigned char> data(bytes);
        check(cudaMemcpy(data.data(), ptr, bytes, cudaMemcpyDeviceToHost));
        return data;
    }
};

static bool enabled(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

struct Image {
    CUmodule module;
    std::map<std::string, CUfunction> kernels;
    CUstream stream = nullptr;
    bool m48;
    std::string paired_variant;
    explicit Image(const char *path, std::string variant) : paired_variant(variant) {
        check(cuModuleLoad(&module, path));
        unsigned count;
        check(cuModuleGetFunctionCount(&count, module));
        std::vector<CUfunction> functions(count);
        check(cuModuleEnumerateFunctions(functions.data(), count, module));
        for (auto f : functions) {
            const char *name;
            check(cuFuncGetName(&name, f));
            kernels.emplace(name, f);
            if (!paired_variant.empty() && (name == "tf_dsv41_tfq3_gp_gu_" + paired_variant ||
                                            name == "tf_dsv41_tfq3_gp_down_" + paired_variant))
                check(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, tfq3_lane_lut::shared_bytes));
        }
        m48 = kernels.count("tf_dsv41_tfq3_gp_gu_m48") && kernels.count("tf_dsv41_tfq3_gp_down_m48");
    }
    ~Image() { check(cuModuleUnload(module)); }
    template <class... Args>
    void launch(const std::string &name, dim3 grid, unsigned threads, unsigned smem, Args... args) {
        auto it = kernels.find(name);
        if (it == kernels.end()) {
            fprintf(stderr, "missing kernel %s\n", name.c_str());
            exit(1);
        }
        void *params[] = {static_cast<void *>(&args)...};
        check(cuLaunchKernel(it->second, grid.x, grid.y, grid.z, threads, 1, 1, smem, stream, params, nullptr));
    }
};

__global__ void flush_l2(uint32_t *buf, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        buf[i] = static_cast<uint32_t>(i);
}

static size_t word_count(unsigned d, unsigned inter, unsigned bits) { return size_t(d) * inter * bits / 32; }

struct Layer {
    unsigned d, inter, gu, dn, experts, resident;
    bool banked;
    std::vector<Tfq3ExpertMeta> meta;
    Buffer tables, metas, words, scales;
    Layer(const char *table_path, unsigned d, unsigned inter, unsigned gu, unsigned dn, unsigned experts, unsigned max_active, bool mixed, bool host_weights, bool banked = false)
        : d(d), inter(inter), gu(gu), dn(dn), experts(experts), resident(std::min(experts, banked ? std::min(max_active, 96u) : max_active)), banked(banked),
          meta(resident + 1), tables(16384),
          metas((experts + 1) * sizeof(Tfq3ExpertMeta)),
          words(4 * (resident * word_count(d, inter, 2 * gu + dn) + word_count(d, inter, 12)), host_weights),
          scales((resident + 1) * 3 * (d / 128) * (inter / 128) * sizeof(__half)) {
        std::vector<char> table(tables.bytes);
        if (!std::ifstream(table_path, std::ios::binary).read(table.data(), table.size())) {
            fprintf(stderr, "cannot read PWV3 codebook\n");
            exit(1);
        }
        // Old PWV3 files have zero padding in the two-bit table region.
        if (gu == 2 || dn == 2 || mixed) {
            const size_t off = offsetof(Tfq3Tables, lut2_u32);
            if (std::all_of(table.begin() + off, table.begin() + off + 1024, [](char c) { return c == 0; })) {
                fprintf(stderr, "missing two-bit codebook\n");
                exit(1);
            }
        }
        tables.upload(table.data());
        std::mt19937 rng(314159);
        size_t nwords = words.bytes / sizeof(uint32_t);
        std::vector<uint32_t> packed(words.host ? 0 : nwords);
        auto *dst = words.host ? static_cast<uint32_t*>(words.host) : packed.data();
        std::generate_n(dst, nwords, [&] { return rng(); });
        if (!words.host) words.upload(packed.data());
        std::vector<__half> scale(scales.bytes / 2);
        for (auto &v : scale)
            v = __float2half((1.f + (rng() % 127) / 128.f) / 128.f);
        scales.upload(scale.data());
        size_t off = 0;
        unsigned sc = 0, blocks = (d / 128) * (inter / 128);
        for (unsigned e = 0; e <= resident; ++e) {
            auto &m = meta[e];
            m.b_bits = e == resident ? 4 : (mixed ? 2 + e % (gu - 1) : gu);
            unsigned down_bits = e == resident ? 4 : (mixed ? 2 + (e / (gu - 1)) % (dn - 1) : dn);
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
        if (resident == experts) metas.upload(meta.data());
    }

    // The usual fixture gives each picked expert distinct weights. The banked fixture
    // preserves all logical expert IDs and aliases weights to fit the timing device.
    void bind_picks(const std::vector<int>& picks) {
        if (resident == experts) return;
        std::vector<Tfq3ExpertMeta> logical(experts + 1);
        unsigned next = 0;
        for (int id : picks) {
            if (id < 0 || logical[id].b_bits) continue;
            if (!banked && next >= resident) {
                fprintf(stderr, "too many active experts for weight pool\n");
                exit(1);
            }
            logical[id] = meta[next++ % resident];
        }
        logical[experts] = meta[resident];
        metas.upload(logical.data());
    }
};

static float median(std::vector<float> samples) {
    std::sort(samples.begin(), samples.end());
    return (samples[(samples.size() - 1) / 2] + samples[samples.size() / 2]) * 0.5f;
}

// The same GEMM types, algorithm, workspace and two dequant launch grids
// as sharedTfq3Fast. The two projections reuse both work buffers.
struct DenseShared {
    Buffer w, c, workspace;
    cublasHandle_t blas;
    DenseShared(unsigned rows, unsigned d, unsigned inter)
        : w(size_t(4) * d * inter), c(size_t(rows) * std::max(d, 2 * inter) * 4), workspace(32u << 20) {
        check(cublasCreate(&blas));
        check(cublasSetWorkspace(blas, workspace.ptr, workspace.bytes));
    }
    ~DenseShared() { check(cublasDestroy(blas)); }
    void project(Image &img, Layer &l, unsigned expert, unsigned proj, unsigned rows, const Buffer &x) {
        unsigned k = proj ? l.inter : l.d, n = proj ? l.d : 2 * l.inter;
        img.launch("tf_tfq3_dequant_f16", dim3(n / 128, proj ? 3 : 4), 256, 0,
                   l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr, expert, proj, w.ptr, l.d, l.inter);
        const float alpha = 1.f / 64.f, beta = 0.f;
        check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &alpha, w.ptr, CUDA_R_16F, k,
                           x.ptr, CUDA_R_16F, k, &beta, c.ptr, CUDA_R_32F, n,
                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
};

static std::vector<int> make_routes(unsigned rows, unsigned experts, std::vector<float>& wt) {
    constexpr unsigned stride = 7;
    std::mt19937 route_rng(271830);
    std::vector<int> pk(rows * stride, -1), order(experts);
    for (unsigned e = 0; e < experts; ++e)
        order[e] = e;
    for (unsigned row = 0; row < rows; ++row) {
        std::shuffle(order.begin(), order.end(), route_rng);
        for (unsigned q = 0; q < 6; ++q)
            pk[row * stride + q] = order[q];
        for (unsigned q = 0; q < stride; ++q)
            wt[row * stride + q] = (1 + route_rng() % 127) / 512.f;
    }
    return pk;
}

static bool run_case(Image (&images)[2], Layer &l, Buffer &flush, const std::string &path, unsigned rows, int samples,
                     std::ofstream &pairs_csv, std::vector<unsigned char> &previous_decode) {
    const bool gu_reuse = enabled("TF_DS_TFQ3_PF_GU_REUSE"), down_reuse = enabled("TF_DS_TFQ3_PF_DOWN_REUSE");
    const bool lane_ab = !images[1].paired_variant.empty();
    const bool reuse_ab = gu_reuse || down_reuse || lane_ab;
    const bool atomic = path == "pf-acc" || path == "pf-acc-side";
    const bool overlap = path == "pf-acc-side" || path == "pf-ordered-side" || path == "pf-ordered-banked";
    const bool adapted = path == "adapted", fused = adapted || path == "fused", dw = fused || path == "decode", generic = path == "generic" || path == "mixed";
    const bool slot = path == "slot", shared_path = path == "shared" || path == "shared4";
    const bool grouped = !dw && !slot && !shared_path;
    const unsigned d = l.d, inter = l.inter, k = 6, stride = 7, slots = shared_path ? 1 : (fused ? stride : k);
    const unsigned places = std::min(rows * slots, l.experts + unsigned(fused)), member_stride = rows * slots;
    const unsigned ngu = places * (inter / 128), ndn = rows * (d / 128);
    const unsigned max_tiles = std::min(rows * k, l.experts) + (rows * k + 47) / 48;
    Buffer x(rows * d * 2), xr(x.bytes), act(rows * slots * inter * 2), raw(dw ? act.bytes * 4 : 0);
    Buffer ey(shared_path ? 0 : rows * k * d * 4), shared(rows * d * 4), out(shared.bytes);
    Buffer picks(rows * stride * 4), weights(picks.bytes), pe(places * 4), pc(pe.bytes);
    Buffer pm(dw ? places * member_stride * 4 : 0), np(4), needs(rows * 4), rg(ngu * 4), rd(ndn * 4);
    Buffer pairs(rows * k * 4), offsets((l.experts + 1) * 4), tile(max_tiles * 16), nt(4);

    // Keep earlier rows identical as the batch grows, including routes and weights.
    std::mt19937 input_rng(271828), shared_rng(271829);
    std::vector<__nv_bfloat16> input(rows * d);
    for (auto &v : input)
        v = __float2bfloat16((int(input_rng() % 2001) - 1000) / 1024.f);
    x.upload(input.data());
    std::vector<float> shared_input(rows * d), wt(rows * stride);
    for (auto &v : shared_input)
        v = (int(shared_rng() % 2001) - 1000) / 1024.f;
    shared.upload(shared_input.data());
    auto pk = make_routes(rows, l.experts, wt);
    l.bind_picks(pk);
    picks.upload(pk.data());
    weights.upload(wt.data());
    const auto gb = std::to_string(l.gu), db = std::to_string(l.dn);
    std::unique_ptr<DenseShared> dense;
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    if (overlap) {
        check(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
    }
    Buffer shared_act(overlap ? size_t(rows) * inter * 2 : 0);
    if (shared_path || overlap) dense = std::make_unique<DenseShared>(rows, d, inter);
    const bool stage_times = (path == "bm-ab" || (reuse_ab && grouped && !atomic)) && samples > 0;
    bool record_stages = false;
    enum Stage { group_begin, group_end, gu_end, down_end, combine_begin, shared_begin, shared_end, stage_count };
    cudaEvent_t stage[stage_count]{};
    if (stage_times) for (auto &event : stage) check(cudaEventCreate(&event));
    const bool compare_v8 = dw && enabled("TF_DS_TFQ3_DW_V8");
    Buffer delta(adapted ? size_t(rows) * 2 * inter * 2 : 0), adapted_act(adapted ? delta.bytes / 2 : 0);
    if (adapted) {
        std::vector<__nv_bfloat16> values(delta.bytes / 2);
        std::mt19937 delta_rng(271831);
        for (auto &v : values) v = __float2bfloat16((int(delta_rng() % 2001) - 1000) / 16384.f);
        delta.upload(values.data());
    }
    auto issue = [&](Image &img) {
        if (dw) {
            const dim3 prep(1 + (rows * (d / 128) + 7) / 8), gu(places, inter / 128 * 8);
            const dim3 dn(std::max(places, rows), d / 128);
            const bool v8 = compare_v8 && &img == &images[1];
            if (v8 && (d != 5120 || inter != 1152)) {
                fprintf(stderr, "v8 benchmark requires D=5120 I=1152\n");
                exit(1);
            }
            if (fused) {
                img.launch("tf_tfq3d_prep_v3", prep, 256, 0, x.ptr, d, xr.ptr, d, picks.ptr, rows, k, stride, l.experts,
                           1u, member_stride, pe.ptr, pc.ptr, pm.ptr, np.ptr, needs.ptr, rg.ptr, ngu, rd.ptr, ndn);
            } else {
                img.launch("tf_tfq3d_prep_v2", prep, 256, 0, x.ptr, d, xr.ptr, d, picks.ptr, rows, k, stride, l.experts,
                           member_stride, pe.ptr, pc.ptr, pm.ptr, np.ptr, needs.ptr, rg.ptr, ngu, rd.ptr, ndn);
            }
            if (fused || v8) {
                if (adapted)
                    img.launch(v8 ? "tf_tfq3d_gu_adapted_v8" : "tf_tfq3d_gu_fused_adapted", gu, 256, 0,
                               l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr, xr.ptr, pe.ptr, pc.ptr, pm.ptr,
                               np.ptr, member_stride, slots, raw.ptr, act.ptr, rg.ptr, d, inter, 10.f, 0u,
                               l.experts, delta.ptr, adapted_act.ptr);
                else img.launch(v8 ? "tf_tfq3d_gu_v8" : "tf_tfq3d_gu_fused", gu, 256, 0, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr,
                           xr.ptr, pe.ptr, pc.ptr, pm.ptr, np.ptr, member_stride, slots, raw.ptr, act.ptr, rg.ptr, d,
                           inter, 10.f, 0u);
                img.launch(v8 ? "tf_tfq3d_down_k1_v8" : "tf_tfq3d_down_k1_fused", dn, 256, 0, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr,
                           act.ptr, pe.ptr, pc.ptr, pm.ptr, np.ptr, member_stride, k, slots, unsigned(fused), ey.ptr, d, inter,
                           picks.ptr, weights.ptr, stride, l.experts, shared.ptr, out.ptr, rd.ptr, rows, needs.ptr, 1u);
            } else {
                img.launch("tf_tfq3d_gu_b" + gb, gu, 256, 0, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr,
                           xr.ptr, pe.ptr, pc.ptr, pm.ptr, np.ptr, member_stride, k, raw.ptr, act.ptr, rg.ptr, d, inter,
                           10.f, 0u);
                img.launch("tf_tfq3d_down_k1_b" + db, dn, 256, 0, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr,
                           act.ptr, pe.ptr, pc.ptr, pm.ptr, np.ptr, member_stride, k, ey.ptr, d, inter, picks.ptr,
                           weights.ptr, stride, l.experts, shared.ptr, out.ptr, rd.ptr, rows, needs.ptr, 1u);
            }
        } else if (shared_path) {
            const unsigned eid = path == "shared4" ? l.experts : static_cast<unsigned>(pk[0]);
            img.launch("tf_tfq3_fwht_x", dim3(d / 128, rows), 32, 0, x.ptr, xr.ptr, d, d);
            dense->project(img, l, eid, 0, rows, xr);
            img.launch("tf_tfq3_shared_glu_fwht", dim3(inter / 128, (rows + 7) / 8), 256, 0,
                       dense->c.ptr, act.ptr, rows, inter, 10.f, 0u);
            dense->project(img, l, eid, 1, rows, act);
            img.launch("tf_tfq3_shared_down_fwht", dim3(d / 128, (rows + 7) / 8), 256, 0,
                       dense->c.ptr, out.ptr, rows, d);
        } else {
            img.launch("tf_tfq3_fwht_x", dim3(d / 128, rows), 32, 0, x.ptr, xr.ptr, d, d);
            const bool acc = atomic && &img == &images[1];
            const bool side_launch = overlap && (path == "pf-ordered-banked" || reuse_ab || &img == &images[1]);
            if (overlap) {
                if (side_launch) {
                    check(cudaEventRecord(fork));
                    check(cudaStreamWaitEvent(side, fork));
                    img.stream = side;
                }
                check(cublasSetStream(dense->blas, img.stream));
                check(cublasSetWorkspace(dense->blas, dense->workspace.ptr, dense->workspace.bytes));
                if (record_stages) check(cudaEventRecord(stage[shared_begin], img.stream));
                dense->project(img, l, l.experts, 0, rows, xr);
                img.launch("tf_tfq3_shared_glu_fwht", dim3(inter / 128, (rows + 7) / 8), 256, 0,
                           dense->c.ptr, shared_act.ptr, rows, inter, 10.f, 0u);
                dense->project(img, l, l.experts, 1, rows, shared_act);
                img.launch("tf_tfq3_shared_down_fwht", dim3(d / 128, (rows + 7) / 8), 256, 0,
                           dense->c.ptr, shared.ptr, rows, d);
                if (record_stages) check(cudaEventRecord(stage[shared_end], img.stream));
                if (side_launch) check(cudaEventRecord(join, side));
                img.stream = nullptr;
            }
            if (acc) check(cudaMemsetAsync(out.ptr, 0, out.bytes));
            if (slot) {
                img.launch("tf_tfq3_moe_gu_swiglu", dim3(inter / 128, rows * k), 256, 0, l.words.ptr, l.scales.ptr,
                           l.metas.ptr, l.tables.ptr, xr.ptr, picks.ptr, act.ptr, d, inter, l.experts, k, stride, 10.f, 0u);
                img.launch("tf_tfq3_moe_down", dim3(d / 128, rows * k), 256, 0, l.words.ptr, l.scales.ptr,
                           l.metas.ptr, l.tables.ptr, act.ptr, picks.ptr, ey.ptr, d, inter, l.experts, k, stride, k, 1u);
            } else {
                const bool m48 = img.m48 && l.gu <= 3 && l.dn <= 3 && path != "generic" && (path != "bm-ab" || &img == &images[1]) && rows * k <= 48 * l.experts;
                const unsigned bm = m48 ? 48 : 64;
                const unsigned tiles = std::min(rows * k, l.experts) + (rows * k + bm - 1) / bm;
                const std::string gu = m48 ? "m48" : ((generic || l.gu > 3) ? "v2" : "b" + gb);
                const std::string dn = m48 ? "m48" : ((generic || l.dn > 3) ? "v2" : "b" + db);
                if (record_stages) check(cudaEventRecord(stage[group_begin]));
                img.launch("tf_tfq3g_group", 1, 1024, 0, picks.ptr, rows, k, stride, l.experts, bm, pairs.ptr, offsets.ptr,
                           tile.ptr, nt.ptr);
                if (record_stages) check(cudaEventRecord(stage[group_end]));
                constexpr unsigned paired_smem = 2 * 16 * 128 * sizeof(float) + 1536;
                // In the R2 comparison both arms already use the lane-replicated tables.
                const bool use_lane = !img.paired_variant.empty();
                const bool reuse_arm = lane_ab || &img == &images[1];
                const bool reuse = use_lane || (gu_reuse && reuse_arm && l.gu <= 3);
                const unsigned gu_smem = use_lane ? tfq3_lane_lut::shared_bytes : reuse ? paired_smem : (m48 ? 26112 : ((generic || l.gu > 3) ? 45568 : 42496));
                img.launch("tf_dsv41_tfq3_gp_gu_" + (use_lane ? img.paired_variant : reuse ? "reuse" : gu), dim3(inter / 128, tiles), reuse ? 512 : 256,
                           gu_smem, l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr, xr.ptr, pairs.ptr,
                           tile.ptr, nt.ptr, act.ptr, d, inter, k, 10.f, 0u);
                if (record_stages) check(cudaEventRecord(stage[gu_end]));
                if (acc) {
                    img.launch("tf_dsv41_tfq3_gp_down_acc_" + dn, dim3(d / 128, tiles), 256,
                               m48 ? 13824 : ((generic || l.dn > 3) ? 29184 : 26112),
                               l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr, act.ptr,
                               pairs.ptr, tile.ptr, nt.ptr, out.ptr, d, inter, k, weights.ptr);
                    if (overlap) check(cudaStreamWaitEvent(nullptr, join));
                    img.launch("tf_dsv41_tfq3_add_shared", dim3((d + 255) / 256, rows), 256, 0,
                               out.ptr, shared.ptr, weights.ptr, d, stride);
                    return;
                }
                if ((use_lane || (down_reuse && reuse_arm && l.dn <= 3)) && d % 256 == 0) {
                    img.launch("tf_dsv41_tfq3_gp_down_" + (use_lane ? img.paired_variant : "reuse"),
                               dim3(d / 256, tiles), 512, use_lane ? tfq3_lane_lut::shared_bytes : paired_smem,
                               l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr, act.ptr, pairs.ptr,
                               tile.ptr, nt.ptr, ey.ptr, d, inter, k);
                } else {
                    img.launch("tf_dsv41_tfq3_gp_down_" + dn, dim3(d / 128, tiles), 256,
                               m48 ? 13824 : ((generic || l.dn > 3) ? 29184 : 26112),
                               l.words.ptr, l.scales.ptr, l.metas.ptr, l.tables.ptr, act.ptr,
                               pairs.ptr, tile.ptr, nt.ptr, ey.ptr, d, inter, k, k, 1u);
                }
                if (record_stages) check(cudaEventRecord(stage[down_end]));
            }
            if (side_launch) check(cudaStreamWaitEvent(nullptr, join));
            if (record_stages) check(cudaEventRecord(stage[combine_begin]));
            img.launch("tf_dsv41_tfq3_combine", dim3((d + 255) / 256, rows), 256, 0, ey.ptr, shared.ptr, weights.ptr,
                       picks.ptr, out.ptr, d, k, stride, l.experts);
        }
    };

    // Capture once with stable scratch addresses. Poisoning, comparison and
    // L2 eviction stay outside capture, and use the same stream as replay.
    cudaGraphExec_t execs[2]{};
    if (dw && enabled("TFQ3_BENCH_GRAPH")) {
        cudaStream_t capture;
        check(cudaStreamCreateWithFlags(&capture, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            images[i].stream = capture;
            check(cudaStreamBeginCapture(capture, cudaStreamCaptureModeThreadLocal));
            issue(images[i]);
            cudaGraph_t graph;
            check(cudaStreamEndCapture(capture, &graph));
            check(cudaGraphInstantiate(&execs[i], graph, 0));
            check(cudaGraphDestroy(graph));
            images[i].stream = nullptr;
        }
        check(cudaStreamDestroy(capture));
    }
    auto launch = [&](Image &img) {
        if (auto exec = execs[&img - images]) check(cudaGraphLaunch(exec, nullptr));
        else issue(img);
    };

    // Poison every intermediate independently of its peer image to detect unwritten output.
    std::vector<const Buffer *> outputs = {&xr, &act, &out};
    if (!shared_path && !atomic) outputs.push_back(&ey);
    if (overlap) outputs.push_back(&shared);
    if (shared_path) {
        outputs.push_back(&dense->w);
        outputs.push_back(&dense->c);
    }
    if (adapted) outputs.push_back(&adapted_act);
    if (dw)
        outputs.push_back(&raw);
    if (fused)
        outputs.push_back(&shared);
    std::vector<std::vector<unsigned char>> reference;
    size_t compared = 0, bf16_diff = 0, nonfinite = 0;
    float max_abs = 0;
    unsigned max_ulp = 0;
    // Reuse dirty scratch twice for both ticket-based implementations.
    for (int trial = 0; trial < (dw ? 4 : 2); ++trial) {
        const int i = trial & 1;
        if (dw) {
            rg.fill(0x55);
            rd.fill(0x55);
        }
        for (auto buf : outputs)
            buf->fill(0x70 + trial);
        if (trial == 0) issue(images[0]); // eager reference even when both timed paths replay graphs
        else launch(images[i]);
        for (size_t b = 0; b < outputs.size(); ++b) {
            auto data = outputs[b]->read();
            if (grouped && outputs[b] == &act) {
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
            if (outputs[b] == &act && std::all_of(data.begin(), data.end(), [](unsigned char c) { return c == 0; })) {
                fprintf(stderr, "empty activations\n");
                exit(2);
            }
            if (trial == 0) {
                reference.push_back(std::move(data));
            } else if (atomic && outputs[b] == &out) {
                for (size_t j = 0; j < data.size(); j += sizeof(float)) {
                    float got, ref;
                    memcpy(&got, data.data() + j, 4);
                    memcpy(&ref, reference[b].data() + j, 4);
                    if (!std::isfinite(got) || !std::isfinite(ref)) { ++nonfinite; continue; }
                    max_abs = std::max(max_abs, std::abs(got - ref));
                    auto ordered = [](float x) {
                        __nv_bfloat16_raw bits = __float2bfloat16_rn(x);
                        return bits.x & 0x8000 ? 32768 - (bits.x & 32767) : 32768 + int(bits.x);
                    };
                    const unsigned delta = std::abs(ordered(got) - ordered(ref));
                    max_ulp = std::max(max_ulp, delta);
                    bf16_diff += delta != 0;
                }
                compared += data.size();
            } else {
                auto mismatch = std::mismatch(data.begin(), data.end(), reference[b].begin());
                if (mismatch.first != data.end()) {
                    fprintf(stderr, "%s M=%u buffer=%zu differs at byte %zu\n", path.c_str(), rows, b,
                            size_t(mismatch.first - data.begin()));
                    exit(2);
                }
                if (i) compared += data.size();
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
    if (dw || slot) {
        size_t common = std::min(values.size(), previous_decode.size());
        if (!std::equal(values.begin(), values.begin() + common, previous_decode.begin())) {
            fprintf(stderr, "%s R=%u differs from previous batch prefix\n", path.c_str(), rows);
            exit(2);
        }
        previous_decode.swap(values);
    }
    float med[2]{};
    if (samples) {
        std::vector<float> ms[2], stages[2][4], combines[2], shared_times[2];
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
                record_stages = stage_times && s >= 0;
                check(cudaEventRecord(start));
                launch(images[i]);
                check(cudaEventRecord(end));
                check(cudaEventSynchronize(end));
                float elapsed;
                check(cudaEventElapsedTime(&elapsed, start, end));
                if (s >= 0) ms[i].push_back(elapsed);
                if (record_stages) {
                    for (unsigned j = group_begin; j < combine_begin; ++j) {
                        check(cudaEventElapsedTime(&elapsed, stage[j], stage[j + 1]));
                        stages[i][j].push_back(elapsed);
                    }
                    check(cudaEventElapsedTime(&elapsed, stage[combine_begin], end));
                    combines[i].push_back(elapsed);
                    if (overlap) {
                        check(cudaEventElapsedTime(&elapsed, stage[shared_begin], stage[shared_end]));
                        shared_times[i].push_back(elapsed);
                    }
                }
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
        if (stage_times) {
            for (auto event : stage) check(cudaEventDestroy(event));
            for (int i = 0; i < 2; ++i)
                fprintf(stderr, "image=%d rows=%u group_ms=%.6f gp_gu_ms=%.6f gp_down_ms=%.6f join_ms=%.6f combine_ms=%.6f shared_ms=%.6f\n",
                        i, rows, median(stages[i][0]), median(stages[i][1]), median(stages[i][2]), median(stages[i][3]),
                        median(combines[i]), overlap ? median(shared_times[i]) : 0.f);
        }
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        for (int i = 0; i < 2; ++i)
            med[i] = median(ms[i]);
    }
    printf("%u,%u,%u,%u,%u,%s,%u,%zu,%d,%.6f,%.6f\n", d, inter, l.gu, l.dn, l.experts, path.c_str(), rows, compared,
           samples, med[0], med[1]);
    if (atomic) fprintf(stderr, "%s bits=%u/%u rows=%u max_abs=%.9g max_bf16_ulp=%u bf16_diff=%zu nonfinite=%zu\n",
                        path.c_str(), l.gu, l.dn, rows, max_abs, max_ulp, bf16_diff, nonfinite);
    if (overlap) {
        check(cudaEventDestroy(join));
        check(cudaEventDestroy(fork));
        check(cudaStreamDestroy(side));
    }
    for (auto exec : execs) if (exec) check(cudaGraphExecDestroy(exec));
    fflush(stdout);
    return max_abs <= 1e-4f && max_ulp == 0 && nonfinite == 0;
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
                "usage: %s baseline.fatbin candidate.fatbin tables.bin D I GU_BITS DOWN_BITS EXPERTS "
                "adapted|fused|decode|slot|grouped|grouped-host|mixed|generic|shared|shared4|exports|pf-acc|pf-acc-side|pf-ordered-side|pf-ordered-banked|bm-ab ROWS_CSV PAIRED_SAMPLES [APPEND_SAMPLES.csv]\n",
                argv[0]);
        return 1;
    }
    const unsigned d = number(argv[4]), inter = number(argv[5]), gu = number(argv[6]), dn = number(argv[7]),
                   experts = number(argv[8]);
    std::string path = argv[9];
    if (!d || !inter || d % 128 || inter % 128 || gu < 2 || gu > 5 || dn < 2 || dn > 5 || experts < 6 ||
        experts > 1023 ||
        (path != "adapted" && path != "fused" && path != "decode" && path != "grouped" && path != "grouped-host" && path != "generic" && path != "mixed" && path != "slot" && path != "shared" && path != "shared4" && path != "exports" && path != "pf-acc" && path != "pf-acc-side" && path != "pf-ordered-side" && path != "pf-ordered-banked" && path != "bm-ab") ||
        (path == "grouped" && (gu > 3 || dn > 3)) || (path == "mixed" && (gu < 3 || dn < 3)) || !argv[10][0])
        return 1;
    const int samples = number(argv[11]);
    if ((path == "exports" || path == "grouped-host") && (samples || argc == 13))
        return 1;
    std::vector<unsigned> row_counts;
    std::istringstream counts(argv[10]);
    for (std::string count; std::getline(counts, count, ',');) {
        unsigned rows = number(count);
        if (rows < 1 || rows > 2048) return 1;
        row_counts.push_back(rows);
    }
    if (row_counts.empty()) return 1;
    const unsigned max_rows = *std::max_element(row_counts.begin(), row_counts.end());
    unsigned max_active = path == "exports" ? experts : 6 * max_rows;
    if (path == "decode" || path == "fused" || path == "adapted") {
        std::vector<float> wt(max_rows * 7);
        const auto pk = make_routes(max_rows, experts, wt);
        std::vector<bool> used(experts);
        for (int id : pk) if (id >= 0) used[id] = true;
        max_active = std::count(used.begin(), used.end(), true);
    }
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
    const bool r2 = enabled("TF_DS_TFQ3_PF_R2");
    Image images[2] = {Image(argv[1], r2 ? "lane_lut" : ""),
                       Image(argv[2], r2 ? "r2" : enabled("TF_DS_TFQ3_PF_LANE_LUT") ? "lane_lut" : "")};
    Layer layer(argv[3], d, inter, gu, dn, experts, max_active, path == "mixed", path == "grouped-host", path == "pf-ordered-banked");
    Buffer flush(16u << 20);
    std::ofstream pairs_csv;
    if (argc == 13) {
        pairs_csv.open(argv[12], std::ios::app);
        if (!pairs_csv) {
            perror(argv[12]);
            return 1;
        }
    }
    std::vector<unsigned char> previous_decode;
    bool passed = true, first = true;
    for (unsigned rows : row_counts) {
        if (path == "exports")
            check_exports(images, layer, rows, first);
        else
            passed &= run_case(images, layer, flush, path, rows, samples, pairs_csv, previous_decode);
        first = false;
    }
    return passed ? 0 : 2;
}
