// Use the same routed R2 kernels and two-stream scheduling for both images.
#define main tfq3_benchmark_main
#include "../tfq3/bench_ab.cu"
#undef main

// Compare the optional join kernel with the released FWHT and ordered combine.
// The synthetic tensors are the outputs of the two projections at the join.
static bool checkJoin(Image& base, Image& candidate, unsigned rows, unsigned samples) {
    constexpr unsigned d = 5120, slots = 6, stride = slots + 1, experts = 384;
    const size_t plane = size_t(rows) * d * sizeof(float);
    Buffer ey(plane * slots), raw(plane), shared(plane), out(plane);
    Buffer picks(rows * stride * sizeof(int)), weights(picks.bytes);
    std::mt19937 rng(31);
    auto fill = [&](Buffer& buf) {
        std::vector<float> host(buf.bytes / sizeof(float));
        for (auto& v : host) v = (int(rng() % 4095) - 2047) / 2048.f;
        buf.upload(host.data());
    };
    fill(ey);
    fill(raw);
    fill(weights);
    std::vector<int> ids(rows * stride);
    for (auto& id : ids) id = int(rng() % (experts + 2)) - 1;
    picks.upload(ids.data());
    auto run = [&](bool fused) {
        if (fused) {
            candidate.launch("dsv41_tf_shared_combine", dim3(d / 1024, rows), 256, 0,
                             ey.ptr, raw.ptr, weights.ptr, picks.ptr, out.ptr, d, slots, stride, experts);
        } else {
            base.launch("tf_tfq3_shared_down_fwht", dim3(d / 128, (rows + 7) / 8), 256, 0,
                        raw.ptr, shared.ptr, rows, d);
            base.launch("tf_dsv41_tfq3_combine", dim3(d / 256, rows), 256, 0,
                        ey.ptr, shared.ptr, weights.ptr, picks.ptr, out.ptr, d, slots, stride, experts);
        }
    };
    run(false);
    const auto reference = out.read();
    out.fill(0xff);
    run(true);
    if (out.read() != reference) return false;

    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    std::vector<float> ms[2];
    for (unsigned sample = 0; sample < samples; ++sample) {
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned arm = (sample + j) % 2;
            check(cudaEventRecord(begin));
            run(arm == 1);
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float elapsed;
            check(cudaEventElapsedTime(&elapsed, begin, end));
            ms[arm].push_back(elapsed);
        }
    }
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    printf("R=%u join_output_bytes=%zu bit_mismatches=0 pairs=%u", rows, plane, samples);
    if (samples) printf(" baseline_ms=%.6f fused_ms=%.6f", median(ms[0]), median(ms[1]));
    puts("");
    return true;
}

int main(int argc, char** argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: %s BASE CANDIDATE TABLES shared4|pf-ordered-banked|join ROWS SAMPLES\n", argv[0]);
        return 2;
    }
    const std::string path(argv[4]);
    if (path != "shared4" && path != "pf-ordered-banked" && path != "join") return 2;
    const unsigned rows = number(argv[5]), samples = number(argv[6]);
    if (rows < 1 || rows > 2048) return 2;
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
    if (path == "join") {
        Image base(argv[1], ""), candidate(argv[2], "");
        return checkJoin(base, candidate, rows, samples) ? 0 : 1;
    }
    Image images[2] = {Image(argv[1], "r2"), Image(argv[2], "r2")};
    const bool overlap = path == "pf-ordered-banked";
    // Timing uses the production route count and 96 backing weight sets. Keep
    // a smaller bank for sanitizer instrumentation on the 8 GiB workstation.
    const unsigned banks = overlap ? std::min(6 * rows, samples ? 96u : 24u) : 6;
    Layer layer(argv[3], 5120, 1152, 2, 3, overlap ? 384 : 6, banks, false, false, overlap);
    Buffer flush(16u << 20);
    std::ofstream pairs;
    std::vector<unsigned char> last;
    return run_case(images, layer, flush, path, rows, samples, pairs, last) ? 0 : 1;
}
