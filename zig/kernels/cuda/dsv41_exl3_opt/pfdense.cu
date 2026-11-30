// TensorFold v1.3.7 pfdense. Both layouts share the launch ABI and the GEMM.
#include "pfdense.cuh"

using namespace dsv41_pfd;
static_assert(sizeof(Args) == 88 && offsetof(Args, M) == 64);

#define DENSE(K2) \
    extern "C" __global__ void __launch_bounds__(Tile::THREADS, (Lay<K2, Tile>::MINB)) \
    dsv41_pfdense_k##K2(Args a) { pfd_kernel<K2, Tile, false>(a); } \
    extern "C" __global__ void __launch_bounds__(Tile::THREADS, (Lay<K2, Tile>::MINB)) \
    dsv41_pfdense_lanes_k##K2(Args a) { pfd_kernel<K2, Tile, true>(a); }

DENSE(6)
DENSE(8)
DENSE(10)
DENSE(12)
DENSE(16)
