// nvcc -O3 -arch=sm_75 test_mtp_adapter.cu -o test_mtp_adapter
#include "../dsv41_mtp_adapter.cu"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); exit(1); } } while (0)

template<class T>
T *upload(const std::vector<T> &src) {
    T *dst;
    CHECK(cudaMalloc(&dst, src.size() * sizeof(T)));
    CHECK(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dst;
}

// Host FP32 oracle with the specified reduction order, so rounding a value
// adjacent to a BF16 midpoint is reproducible. Also compute a scalar FP32
// reference with a different order below to independently bound arithmetic error.
template<int Lanes, class Load>
float ordered_dot(int size, Load load) {
    float sums[Lanes] = {};
    for (int k = 0; k < size; ++k) {
        float a, b;
        load(k, a, b);
        sums[k % Lanes] = std::fma(a, b, sums[k % Lanes]);
    }
    constexpr int width = Lanes < 32 ? Lanes : 32;
    for (int base = 0; base < Lanes; base += width)
        for (int step = width / 2; step; step /= 2)
            for (int i = 0; i < step; ++i) sums[base+i] += sums[base+i+step];
    if constexpr (Lanes == 128) return (sums[0] + sums[32]) + (sums[64] + sums[96]);
    return sums[0];
}

void run(int rows, int rank, cudaStream_t stream, bool timing, float amplitude = .2f) {
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> uniform(-1, 1);
    std::vector<__nv_bfloat16> h(rows * hidden), out(h.size());
    std::vector<__half> a(rank * hidden), b(a.size());
    for (auto &x : h) x = __float2bfloat16_rn(amplitude * uniform(rng));
    h[0] = __float2bfloat16_rn(-0.f);
    for (auto &x : a) x = __float2half(uniform(rng) / sqrtf(hidden));
    for (auto &x : b) x = __float2half(uniform(rng) / sqrtf(rank));
    auto dh = upload(h);
    auto dout = upload(out);
    auto da = upload(a);
    auto db = upload(b);
    std::vector<float> z(rows * rank);
    auto dz = upload(z);
    std::vector<float> z_ordered(z.size());
    for (int row = 0; row < rows; ++row)
        for (int j = 0; j < rank; ++j) {
            float dot = 0;
            for (int k = 0; k < hidden; ++k)
                dot = std::fma(__bfloat162float(h[row * hidden + k]), __half2float(a[j * hidden + k]), dot);
            z[row * rank + j] = dot / (1 + std::exp(-dot));
            float v = ordered_dot<128>(hidden, [&](int k, float &x, float &w) {
                x = __bfloat162float(h[row * hidden + k]);
                w = __half2float(a[j * hidden + k]);
            });
            z_ordered[row * rank + j] = v / (1 + std::exp(-v));
        }

    auto launch = [&](int m, int offset = 0) {
        int tiles = (m + tile_rows - 1) / tile_rows;
        tf_mtp_adapter_down<<<dim3(rank, tiles), 128, 0, stream>>>(dh + offset, da, dz, m, rank);
        tf_mtp_adapter_up<<<dim3(hidden / 16, tiles), 128, 0, stream>>>(dh + offset, db, dz, dout + offset, m, rank);
    };
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaDeviceSynchronize()); // pageable uploads used the default stream
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch(rows);
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(cudaGraphLaunch(exec, stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(out.data(), dout, h.size()*2, cudaMemcpyDeviceToHost));
    std::vector<float> unrounded(h.size());
    float *df;
    CHECK(cudaMalloc(&df, h.size() * sizeof(float)));
    tf_mtp_adapter_up_f32<<<dim3(hidden / 16, (rows + tile_rows - 1) / tile_rows), 128, 0, stream>>>(
        dh, db, dz, df, rows, rank);
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(unrounded.data(), df, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(df));
    float fp32_abs = 0, max_abs = 0, rounded = 0, bf16_oracle = 0;
    for (int row = 0; row < rows; ++row)
        for (int col = 0; col < hidden; ++col) {
            float dot = 0;
            for (int j = 0; j < rank; ++j)
                dot = std::fma(z[row * rank + j], __half2float(b[col * rank + j]), dot);
            int k = row * hidden + col;
            float ref = __bfloat162float(h[k]) + dot, got = __bfloat162float(out[k]);
            if (!std::isfinite(unrounded[k]) || !std::isfinite(got) ||
                got != __bfloat162float(__float2bfloat16_rn(unrounded[k]))) {
                fprintf(stderr, "M=%d R=%d index=%d FP32=%g BF16=%g\n", rows, rank, k, unrounded[k], got);
                exit(2);
            }
            float ordered = ordered_dot<8>(rank, [&](int j, float &x, float &w) {
                x = z_ordered[row * rank + j];
                w = __half2float(b[col * rank + j]);
            });
            float expected = __bfloat162float(__float2bfloat16_rn(__bfloat162float(h[k]) + ordered));
            bf16_oracle = std::max(bf16_oracle, std::abs(got - expected));
            fp32_abs = std::max(fp32_abs, std::abs(unrounded[k] - ref));
            max_abs = std::max(max_abs, std::abs(got - ref));
            rounded = std::max(rounded, std::abs(got - __bfloat162float(__float2bfloat16_rn(ref))));
        }
    if (bf16_oracle >= .001f || fp32_abs >= .001f || (amplitude == .2f && max_abs >= .001f)) {
        fprintf(stderr, "M=%d R=%d oracle errors: BF16=%g FP32=%g raw=%g\n",
                rows, rank, bf16_oracle, fp32_abs, max_abs);
        exit(3);
    }
    for (int row = 0; row < rows; ++row) launch(1, row * hidden);
    CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> single(h.size());
    CHECK(cudaMemcpy(single.data(), dout, h.size() * 2, cudaMemcpyDeviceToHost));
    if (memcmp(out.data(), single.data(), h.size() * 2)) exit(4);
    // Queue repeated executions of a read-only input to measure graph replay.
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    std::vector<float> us;
    if (timing) {
        for (int j = 0; j < 256; ++j) CHECK(cudaGraphLaunch(exec, stream));
        CHECK(cudaStreamSynchronize(stream));
    }
    for (int i = 0; i < (timing ? 21 : 0); ++i) {
        CHECK(cudaEventRecord(start, stream));
        for (int j = 0; j < 8; ++j) CHECK(cudaGraphLaunch(exec, stream));
        CHECK(cudaEventRecord(end, stream));
        CHECK(cudaEventSynchronize(end));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, end));
        if (i) us.push_back(ms * 125);
    }
    std::sort(us.begin(), us.end());
    CHECK(cudaMemset(db, 0, b.size()*2));
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaGraphLaunch(exec, stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(out.data(), dout, h.size()*2, cudaMemcpyDeviceToHost));
    if (memcmp(h.data(), out.data(), h.size()*2)) exit(5);
    printf("M=%d R=%d amplitude=%.2f bf16_oracle=%.9g fp32_abs=%.9g bf16_abs=%.9g rounded_ref_abs=%.9g store_diff=0 identity=0 batch_diff=0",
           rows, rank, amplitude, bf16_oracle, fp32_abs, max_abs, rounded);
    if (timing) printf(" median_us=%.2f", us[us.size() / 2]);
    puts("");
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(graph));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    CHECK(cudaFree(dout)); CHECK(cudaFree(dh)); CHECK(cudaFree(da)); CHECK(cudaFree(db)); CHECK(cudaFree(dz));
}

int main(int argc, char **argv) {
    bool timing = argc == 1;
    if (!timing && (argc != 2 || strcmp(argv[1], "--check-only"))) return 1;
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int rows : {5, 20}) {
        for (int rank : {128, 256}) {
            run(rows, rank, stream, timing);
            run(rows, rank, stream, false, 1.73f);
        }
    }
    run(32, 64, stream, timing);
    run(1, 65, stream, timing);
    CHECK(cudaStreamDestroy(stream));
}
