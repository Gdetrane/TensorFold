// Standalone parity check against draft.zig's original gather, casts, copies
// and cuBLAS SGEMM. Arguments are raw little-endian checkpoint tensors.
#include "../dsv41_ops.cu"
#include "../torch_ops/movement.cu"
#include "../torch_ops/pointwise.cu"
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

#define CHECK(call) do { auto status = (call); if (status != 0) { \
    std::fprintf(stderr, "%s failed (%d)\n", #call, int(status)); std::exit(1); } } while (0)

template<class T> T *managed(size_t n) {
    T *p;
    CHECK(cudaMallocManaged(&p, n * sizeof(T)));
    return p;
}

template<class T> void read_file(const char *path, T *p, size_t n) {
    FILE *fp = std::fopen(path, "rb");
    if (!fp || std::fread(p, sizeof(T), n, fp) != n || std::fgetc(fp) != EOF) {
        std::fprintf(stderr, "unexpected input size: %s\n", path);
        std::exit(1);
    }
    std::fclose(fp);
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr, "usage: dspark_conf weight.f16 embed.bf16 hidden60x5120.bf16 [torch_gold.f32]\n");
        return 2;
    }
    constexpr int hidden = 5120, rank = 256, width = hidden + rank;
    constexpr int vocab = 129280, block = 5, rows = 16 * block;
    auto w = managed<__half>(width);
    auto emb = managed<__nv_bfloat16>(vocab * rank);
    auto xc = managed<__nv_bfloat16>(rows * hidden);
    read_file(argv[1], w, width);
    read_file(argv[2], emb, vocab * rank);
    read_file(argv[3], xc, 60 * hidden);
    std::copy_n(xc, (rows - 60) * hidden, xc + 60 * hidden);
    auto tokens = managed<int64_t>(16 * (block + 1));
    auto gathered = managed<__nv_bfloat16>(rows * rank);
    auto x = managed<float>(rows * hidden), e = managed<float>(rows * rank);
    auto input = managed<float>(rows * width), wf = managed<float>(width);
    auto ref = managed<float>(rows), got = managed<float>(rows);
    auto invalid = managed<uint32_t>(1);
    auto workspace = managed<char>(32 << 20);
    cublasHandle_t blas;
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cublasCreate(&blas));
    CHECK(cublasSetStream(blas, stream));
    CHECK(cublasSetWorkspace(blas, workspace, 32 << 20));
    CHECK(cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH));
    tf_ds_f16_to_f32_kernel<<<(width+255)/256,256,0,stream>>>(w, wf, width);
    CHECK(cudaStreamSynchronize(stream));
    int count = 0, top1 = 0, shapes = 0;
    double dot = 0, ref2 = 0, got2 = 0, max_abs = 0;
    FILE *gold = argc == 5 ? std::fopen(argv[4], "rb") : nullptr;
    if (argc == 5 && !gold) return 2;
    double torch_err = 0;
    const float one = 1.f, zero = 0.f;
    for (int n : {1, 2, 4, 8, 16}) for (int steps = 1; steps <= block; ++steps) {
        const int m = n * steps;
        for (int s = 0; s < n; ++s) for (int j = 0; j <= steps; ++j)
            tokens[s*(steps+1)+j] = j == steps ? -1 : (s*65537+j*6131+9137) % vocab;
        CHECK(cudaMemsetAsync(invalid, 0, 4, stream));
        for (int s = 0; s < n; ++s) {
            tf_gather_rows_kernel<<<steps,256,0,stream>>>((uint8_t*)emb, (uint8_t*)(gathered+s*steps*rank),
                tokens+s*(steps+1), steps, vocab, rank*2, invalid);
            CHECK(tf_bf16_to_f32(xc+s*block*hidden, x+s*steps*hidden, steps*hidden, stream));
        }
        CHECK(tf_bf16_to_f32(gathered, e, m*rank, stream));
        tf_ds_copy_rows16_kernel<<<dim3((hidden/4+255)/256,m),256,0,stream>>>(
            (uint4*)x, hidden/4, (uint4*)input, width/4, hidden/4);
        tf_ds_copy_rows16_kernel<<<dim3((rank/4+255)/256,m),256,0,stream>>>(
            (uint4*)e, rank/4, (uint4*)(input+hidden), width/4, rank/4);
        CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, 1, m, width, &one, wf, 1, input, width, &zero, ref, 1));
        tf_dspark_conf_kernel<<<dim3(steps,n),256,0,stream>>>(xc, emb, tokens, w, got, hidden, rank, vocab, block, steps);
        CHECK(cudaStreamSynchronize(stream));
        if (*invalid) return 1;
        for (int i = 0; i < m; ++i) {
            const double a = ref[i], b = got[i];
            if (!std::isfinite(a) || !std::isfinite(b)) return 1;
            if (gold) {
                float expected;
                if (std::fread(&expected, sizeof(float), 1, gold) != 1 || !std::isfinite(expected)) return 1;
                torch_err = std::max(torch_err, std::abs(double(expected)-b));
            }
            max_abs = std::max(max_abs, std::abs(a-b));
            dot += a*b; ref2 += a*a; got2 += b*b;
        }
        top1 += std::max_element(ref,ref+m)-ref == std::max_element(got,got+m)-got;
        count += m;
        ++shapes;
    }
    if (gold) {
        if (std::fgetc(gold) != EOF) return 1;
        std::fclose(gold);
        std::printf("PyTorch max_abs %.12g\n", torch_err);
    }
    // Replaying a captured pass must read the new anchor. An invalid token
    // cannot index the embedding table; the confidence then declines that row.
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    tf_dspark_conf_kernel<<<1,256,0,stream>>>(xc, emb, tokens, w, got, hidden, rank, vocab, block, 1);
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, 0));
    for (int id : {0, vocab, vocab-1, -1}) {
        tokens[0] = id;
        CHECK(cudaGraphLaunch(exec, stream));
        CHECK(cudaStreamSynchronize(stream));
        if (id < 0 || id >= vocab) {
            if (got[0] != -std::numeric_limits<float>::infinity()) return 1;
        } else if (!std::isfinite(got[0])) return 1;
    }
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(graph));
    CHECK(cublasDestroy(blas));
    CHECK(cudaStreamDestroy(stream));
    for (void *p : {(void*)w, (void*)emb, (void*)xc, (void*)tokens, (void*)gathered, (void*)x, (void*)e,
                    (void*)input, (void*)wf, (void*)ref, (void*)got, (void*)invalid, (void*)workspace})
        CHECK(cudaFree(p));
    std::printf("%d logits, max_abs %.12g cosine %.16g highest confidence row %d/%d\n",
        count, max_abs, std::min(1.,dot/std::sqrt(ref2*got2)), top1, shapes);
    return max_abs <= 1e-5 && torch_err <= 1e-5 && top1 == shapes ? 0 : 1;
}
