// Four warps per expert split the 20 chunks. The gate streams through shared memory,
// while all active rows reuse each vector of eight FP16 weights.
#pragma once
template <int RT>
__device__ __forceinline__ void narrow(Args a) {
    constexpr int chunks = D / 256, warps = 4, stages = 2;
    __shared__ uint4 ring[warps][stages][32];
    __shared__ float partials[chunks][RT];
    __shared__ int last;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, e = blockIdx.x;
    auto load = [&](int step) {
        const int j = step * warps + warp;
        tf_common::cp16z(&ring[warp][step % stages][lane], a.w + e * D + j * 256 + lane * 8, true);
        tf_common::cp_commit();
    };
#pragma unroll
    for (int j = 0; j < stages; ++j) load(j);
    constexpr int steps = chunks / warps;
#pragma unroll
    for (int step = 0; step < steps; ++step) {
        const int j = step * warps + warp;
        if (step + stages <= steps) tf_common::cp_wait<stages - 1>();
        else tf_common::cp_wait<0>();
        const uint4 weights = ring[warp][step % stages][lane];
        float wf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) wf[i] = __half2float(reinterpret_cast<const half*>(&weights)[i]);
        if (step + stages < steps) load(step + stages);
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            if (r >= a.rows) break;
            uint4 x = __ldg(reinterpret_cast<const uint4*>(a.x + r * D + j * 256 + lane * 8));
            float xf[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                xf[i] = __uint_as_float(unsigned(reinterpret_cast<const uint16_t*>(&x)[i]) << 16);
            // Triton's contiguous eight elements, then its descending warp butterfly.
            float v = __fmaf_rn(wf[0], xf[0], __fmul_rn(wf[1], xf[1]));
#pragma unroll
            for (int i = 2; i < 8; ++i) {
#if __CUDA_ARCH__ >= 1000
                v = __fadd_rn(v, __fmul_rn(wf[i], xf[i])); // Triton's vector products on Blackwell
#else
                v = __fmaf_rn(wf[i], xf[i], v);
#endif
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, o));
            if (lane == r) partials[j][r] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < a.rows) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < chunks; ++j) v = __fadd_rn(v, partials[j][threadIdx.x]);
        a.logits[threadIdx.x * E + e] = v;
    }

    // Every writer reaches the block barrier before the leader publishes its arrival.
    // The last CTA acquires every earlier CTA's writes through the RMW release sequence.
    __syncthreads();
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(*a.count);
    if (threadIdx.x == 0) last = counter.fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    for (int r = warp; r < a.rows; r += warps) select_row(a, r, lane);
    if (threadIdx.x == 0) counter.store(0, cuda::memory_order_relaxed);
}
