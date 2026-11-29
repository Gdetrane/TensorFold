// nvcc -O3 --ftz=false -arch=sm_75 test_dfly2.cu -o /tmp/test_dfly2_correction
#include "../dsv41_ops.cu"
#include "../dsv41_w8a16.cu"
#include "../dsv41_dfly2.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <cmath>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { check(cudaMallocManaged(&p, n * sizeof(T))); }
    ~Buffer() { check(cudaFree(p)); }
    Buffer(const Buffer&) = delete;
};

static constexpr int hidden = 5120, slots = 6;

static void exact(const __nv_bfloat16* a, const __nv_bfloat16* b, int count) {
    check(cudaDeviceSynchronize());
    if (std::memcmp(a, b, count * sizeof(*a)) != 0) {
        std::fprintf(stderr, "BF16 mismatch across %d elements\n", count);
        std::exit(1);
    }
}

static void slot_norm(std::mt19937& rng) {
    constexpr int count = 4 * slots * hidden;
    Buffer<__nv_bfloat16> pred(count), gain(hidden), old(count), got(count);
    for (int i = 0; i < count; ++i) pred.p[i] = __float2bfloat16_rn((int(rng()%1025)-512) / 271.f);
    for (int i = 0; i < hidden; ++i) gain.p[i] = __float2bfloat16_rn((1+rng()%257) / 181.f);
    for (int n = 1; n <= 4; ++n) for (int depth = 2; depth <= slots; ++depth) {
        int lanes = n == 1 ? 512 : n == 4 ? 128 : 256;
        check(cudaMemset(old.p, 0xff, count*2));
        check(cudaMemset(got.p, 0xff, count*2));
        for (int slot = 0; slot < depth; ++slot)
            tf_dfly_dflash_rmsnorm_kernel<<<n,lanes>>>(pred.p + slot*hidden, gain.p,
                old.p + slot*n*hidden, hidden, slots*hidden, hidden, 1e-20f, 0);
        tf_dfly_dflash_slot_norm_kernel<<<dim3(n,depth),lanes>>>(
            pred.p, gain.p, got.p, hidden, slots*hidden, 1e-20f);
        exact(old.p, got.p, count);
    }
    std::puts("slot-major norm: 20 stream/depth shapes and output guards BF16 exact");
}

static void epilogue(std::mt19937& rng) {
    const int count = 4 * hidden;
    Buffer<float> a(count), b(count);
    Buffer<__nv_bfloat16> pred(slots * count), residual(count), old(count), got(count);
    std::uniform_real_distribution<float> sample(-127.f, 127.f);
    for (int i = 0; i < slots * count; ++i) pred.p[i] = __float2bfloat16_rn(sample(rng));
    for (int i = 0; i < count; ++i) {
        a.p[i] = sample(rng);
        b.p[i] = sample(rng);
        // Halfway to the next BF16, with a cancelling residual that exposes
        // losing the intermediate round. Include both parities of the mantissa.
        if (i % 8 < 2) {
            const float base = 1.f + (i % 2) / 128.f;
            a.p[i] = base;
            b.p[i] = 1.f / 256.f;
            for (int slot = 1; slot < slots; ++slot)
                pred.p[(i / hidden * slots + slot) * hidden + i % hidden] = __float2bfloat16_rn(-base);
        }
    }
    for (int n = 1; n <= 4; ++n) for (int slot = 1; slot < slots; ++slot) {
        const auto* h = pred.p + slot * hidden;
        tf_ds_add2_bf16_kernel<<<n * hidden / 256, 256>>>(a.p, b.p, old.p, n * hidden);
        tf_ds_copy_rows16_kernel<<<dim3((hidden / 8 + 255) / 256, n), 256>>>(
            reinterpret_cast<const uint4*>(h), slots * hidden / 8,
            reinterpret_cast<uint4*>(residual.p), hidden / 8, hidden / 8);
        tf_ds_add_bf16_kernel<<<n * hidden / 256, 256>>>(old.p, residual.p, n * hidden);
        tf_dfly_correction_epilogue_kernel<<<dim3(hidden / 256, n), 256>>>(
            a.p, b.p, h, got.p, hidden, slots * hidden);
        exact(old.p, got.p, n * hidden);
    }
    std::puts("epilogue n=1..4, slots=1..5: 256000 BF16 elements exact");
}

static void qkv(std::mt19937& rng, int width, int groupsize, int n) {
    constexpr int steps = 5, k = 2 * hidden;
    const int rows = n * (width == 512 ? slots : steps);
    Buffer<int8_t> w(width * k);
    Buffer<float> scale(width * (groupsize ? k / groupsize : 1)), lanes(rows * width * 32);
    Buffer<__nv_bfloat16> x(rows * k), h(rows * hidden), e(n * hidden), full(n * width), split(n * width);
    std::uniform_real_distribution<float> sample(-1.f, 1.f);
    for (int i = 0; i < width * k; ++i) w.p[i] = int(rng() % 255) - 127;
    for (int i = 0; i < width * (groupsize ? k / groupsize : 1); ++i) scale.p[i] = .01f * std::abs(sample(rng));
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < k; ++col) x.p[row * k + col] = __float2bfloat16_rn(sample(rng));
        std::memcpy(h.p + row * hidden, x.p + row * k, hidden * 2);
    }
    tf_dfly_correction_w8_half_kernel<<<dim3(width / 4, (rows + 3) / 4), 128>>>(
        h.p, w.p, scale.p, lanes.p, nullptr, rows, width, groupsize);
    check(cudaDeviceSynchronize());
    for (int row = 0; row < rows; row += n) {
        for (int r = 0; r < n; ++r) std::memcpy(e.p + r * hidden, x.p + (row+r)*k + hidden, hidden * 2);
        tf_w8a16_linear_kernel<<<width / 16, 256>>>(x.p + row*k, w.p, scale.p, full.p, k, width, n, groupsize, 0);
        tf_dfly_correction_w8_half_kernel<<<width / 4, 128>>>(e.p, w.p, scale.p, lanes.p + row*width*32,
                                                               split.p, n, width, groupsize);
        exact(full.p, split.p, n * width);
        for (int r = 0; r < n; ++r) {
            tf_dfly_correction_w8_half_kernel<<<width / 4, 128>>>(h.p + (row+r)*hidden, w.p, scale.p,
                lanes.p + (row+r)*width*32, nullptr, 1, width, groupsize);
            tf_dfly_correction_w8_half_kernel<<<width / 4, 128>>>(e.p + r*hidden, w.p, scale.p,
                lanes.p + (row+r)*width*32, split.p, 1, width, groupsize);
            exact(full.p + r*width, split.p, width);
        }
    }
    std::printf("W8 width=%d group=%d n=%d vs full and solo: %d BF16 elements exact\n", width, groupsize, n, rows * width);
}


// Exercise the same normal-value domain as five choose_token probabilities,
// including an addend far below one ULP and both parities of halfway ties.
__global__ void survival_math(const uint64_t* a, const uint64_t* b, const float* p,
                              uint64_t* product, uint64_t* sum) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    product[i] = dfly::survival_product(a[i], p[i]);
    sum[i] = dfly::survival_sum(a[i], b[i]);
}

static uint64_t bits(double d) {
    uint64_t u;
    std::memcpy(&u, &d, sizeof(u));
    return u;
}

static void survival(std::mt19937& rng) {
    constexpr int size = 65536;
    Buffer<uint64_t> a(size), b(size), product(size), sum(size);
    Buffer<float> prob(size);
    std::vector<double> left(size), right(size);
    std::uniform_real_distribution<float> fraction(0.5f, 1.f);
    std::uniform_real_distribution<double> mantissa(0.5, 1.);
    for (int i = 0; i < size; ++i) {
        left[i] = std::ldexp(mantissa(rng), -int(rng() % 81));
        right[i] = std::ldexp(mantissa(rng), -int(rng() % 81));
        if (i % 5 == 0) right[i] = std::ldexp(1., std::ilogb(left[i]) - 53);
        if (i % 7 == 0) right[i] = left[i];
        if (i % 11 == 0) right[i] = 0;
        a.p[i] = bits(left[i]);
        b.p[i] = bits(right[i]);
        prob.p[i] = std::ldexp(fraction(rng), -int(rng() % 19));
    }
    survival_math<<<size / 128, 128>>>(a.p, b.p, prob.p, product.p, sum.p);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < size; ++i) {
        if (product.p[i] != bits(left[i] * prob.p[i]) || sum.p[i] != bits(left[i] + right[i])) {
            std::fprintf(stderr, "binary64 survival mismatch at %d\n", i);
            std::exit(1);
        }
    }
    std::puts("65536 products and 65536 ordered sums bit-exact against host binary64");
}

int main() {
    std::mt19937 rng(23);
    slot_norm(rng);
    survival(rng);
    epilogue(rng);
    for (int width : {512, 1280}) {
        for (int group : {0, 32, 128}) qkv(rng, width, group, 4);
        for (int n : {1, 2, 3}) qkv(rng, width, 128, n);
    }
}
