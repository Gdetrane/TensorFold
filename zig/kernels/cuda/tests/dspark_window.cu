// sm_75 host oracle for the production entry, including CUDA graph input restaging.
#include "../dsv41_dspark_window.cu"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr) do { cudaError_t e = (expr); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e)); std::exit(1); } } while (0)
template<class T> T *alloc(size_t n) {
    T *p;
    CHECK(cudaMallocManaged(&p, sizeof(T) * n));
    return p;
}
using bf = __nv_bfloat16;
constexpr int hd = 512, block = 5;
static float value(int token, int feature, int slot) {
    unsigned v = unsigned(token) * 2654435761u + unsigned(feature) * 2246822519u + unsigned(slot) * 3266489917u;
    v ^= v >> 13;
    return (int(v % 257) - 128) / 128.f; // exactly BF16 representable
}
int main() {
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    double worst = 0, rounded = 0;
    size_t values = 0;
    int cases = 0;
    for (int w : {128, 256, 512, 1024}) for (int streams : {1, 4, 16}) {
        const int slots = std::max(4, streams);
        const int rows = streams * block, heads = streams == 1 ? 32 : 3;
        const int ring = w + (streams == 1 ? 16 : 48);
        bf *q = alloc<bf>(rows * heads * hd), *kv = alloc<bf>(slots * ring * hd);
        bf *b = alloc<bf>(rows * hd), *out = alloc<bf>(rows * heads * hd);
        float *sink = alloc<float>(heads);
        auto last = alloc<int64_t>(rows), base = alloc<int64_t>(rows), count = alloc<int64_t>(rows);
        const float scale = 1.f / std::sqrt(float(hd));
        for (int h = 0; h < heads; ++h) sink[h] = (h % 3 - 1) * 9.f;
        for (int r = 0; r < rows; ++r) for (int d = 0; d < hd; ++d) {
            b[r*hd+d] = bf(value(r, d, 7));
            for (int h = 0; h < heads; ++h) q[(r*heads+h)*hd+d] = bf(value(r*heads+h, d, 9));
        }
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        tf_dspark_window_kernel<<<dim3(rows, heads),256,0,stream>>>(q, kv, b, sink, last, base, count, out, ring, block, scale);
        CHECK(cudaStreamEndCapture(stream, &graph));
        CHECK(cudaGraphInstantiate(&exec, graph, 0));
        for (int replay = 0; replay < 3; ++replay) {
            for (int s = 0; s < streams; ++s) {
                const int slot = (slots - 1 - s + replay) % slots;
                const int end = replay == 0 ? s : ring * 3 + s + 17;
                const int n = replay == 0 ? end : replay == 1 ? w - s : std::min(w, 127 + s);
                for (int r = s*block; r < (s+1)*block; ++r) {
                    count[r] = n;
                    last[r] = end - 1;
                    base[r] = slot*ring;
                }
                for (int p = end-ring; p < end; ++p) {
                    const int physical = ((p % ring) + ring) % ring;
                    for (int d = 0; d < hd; ++d) kv[(slot*ring+physical)*hd+d] = bf(value(p, d, slot));
                }
            }
            CHECK(cudaGraphLaunch(exec, stream));
            CHECK(cudaStreamSynchronize(stream));
            for (int r = 0; r < rows; ++r) for (int h = 0; h < heads; ++h) {
                std::vector<double> logits(count[r] + block);
                const int slot = base[r] / ring, end = int(last[r]+1);
                const auto key = [&](int i, int d) {
                    return i < count[r] ? value(end-int(count[r])+i, d, slot)
                                        : value(r/block*block+i-int(count[r]), d, 7);
                };
                double peak = sink[h];
                for (int i = 0; i < int(logits.size()); ++i) {
                    double dot = 0;
                    for (int d = 0; d < hd; ++d) dot += double(float(q[(r*heads+h)*hd+d])) * key(i,d);
                    logits[i] = dot * scale;
                    peak = std::max(peak, logits[i]);
                }
                double denom = std::exp(sink[h]-peak);
                for (double &x : logits) { x = std::exp(x-peak); denom += x; }
                double sum[hd]{};
                for (int i = 0; i < int(logits.size()); ++i)
                    for (int d = 0; d < hd; ++d) sum[d] += logits[i] * key(i,d);
                for (int d = 0; d < hd; ++d) {
                    const double ref = sum[d] / denom;
                    const float got = float(out[(r*heads+h)*hd+d]);
                    if (!std::isfinite(got) || std::abs(got-ref) > 0.002) return 2;
                    worst = std::max(worst, std::abs(got-ref));
                    rounded = std::max(rounded, std::abs(double(got)-float(bf(float(ref)))));
                    ++values;
                }
            }
            ++cases;
        }
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(graph));
        for (void *p : std::vector<void*>{q,kv,b,out,sink,last,base,count}) CHECK(cudaFree(p));
    }
    CHECK(cudaStreamDestroy(stream));
    std::printf("%d cases, %zu finite values, max_abs_fp64=%.9g max_abs_bf16=%.9g\n", cases, values, worst, rounded);
}
