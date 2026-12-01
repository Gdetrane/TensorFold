// Keep both r24 layouts available for small chunks and other projections.
#include "pfdense.cu"

#define DIRECT(NAME, TILE, K2) \
    extern "C" __global__ __launch_bounds__(TILE::THREADS, 2) \
    void dsv41_pfdense_##NAME##_k##K2(Args a) { pfd_kernel<K2, TILE, true, true>(a); }
#define WIDTH(K2) DIRECT(narrow, Narrow, K2) DIRECT(wide, Wide, K2)
WIDTH(6)
WIDTH(8)
WIDTH(10)
WIDTH(12)
WIDTH(16)
