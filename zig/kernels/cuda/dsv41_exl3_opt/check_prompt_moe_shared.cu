// Use the same routed R2 kernels and two-stream scheduling for both images.
#define main tfq3_benchmark_main
#include "../tfq3/bench_ab.cu"
#undef main

int main(int argc, char** argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: %s BASE CANDIDATE TABLES shared4|pf-ordered-banked ROWS SAMPLES\n", argv[0]);
        return 2;
    }
    const std::string path(argv[4]);
    if (path != "shared4" && path != "pf-ordered-banked") return 2;
    const unsigned rows = number(argv[5]), samples = number(argv[6]);
    if (rows < 1 || rows > 2048) return 2;
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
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
