#!/usr/bin/env bash
# check_sm75.sh /path/to/served/src/tensorfold/cuda/exl3 [output-directory] [v4]
set -eu
src=$(realpath "$(dirname "$0")")
ref=${1:?pass the directory containing the served linear_grouped.cu}
out=${2:-build/dense3}
mkdir -p "$out/ref"
# Only device code from the served sources. Turing needs two k8 MMAs and has no L2 discard.
uv run --no-project -p 3.12 python - "$ref" "$out/ref" "$src" <<'PY'
from pathlib import Path
import sys
ref, out, src = map(Path, sys.argv[1:])
decode = (ref / 'decode.cuh').read_text()
start, end = '    asm volatile("mma.sync.', '\n}\n'
i = decode.index(start)
shim = (src / 'decode.cuh').read_text().split('#if __CUDA_ARCH__ == 750\n', 1)[1].split('#else\n', 1)[0]
(out / 'decode.cuh').write_text(decode[:i] + shim + decode[decode.index(end, i):])
(out / 'linear_common.cuh').write_bytes((ref / 'linear_common.cuh').read_bytes())
g = (ref / 'linear_grouped.cu').read_text().split('#include "linear_common.cuh"', 1)[1].split('int gdtype_of', 1)[0]
g = g.replace('__global__ void __launch_bounds__(128) rot_many_kernel(', 'extern "C" __global__ void __launch_bounds__(128) rot_many_kernel(')
g = g.replace('__global__ void __launch_bounds__(WK * 32, WK == 4 ? 3 : 1) glinear_kernel(const __grid_constant__ GArgs args)',
              '__device__ __forceinline__ void glinear_kernel(const GArgs& args)')
g = g.replace('asm volatile("discard.global.L2 [%0], 128;" ::"l"(zl) : "memory");', '(void)zl;')
u = (ref / 'linear.cu').read_text().split('// W_q [K, N] fp16', 1)[1].split('int dtype_of', 1)[0]
u = u[u.index('template <int K2'):].replace('__global__ void __launch_bounds__(32)', '__device__ __forceinline__ void')
code = '#include "linear_common.cuh"\n' + g + u + '}\n'
for k in (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16):
    for w in (4, 8):
        code += (f'extern "C" __global__ void __launch_bounds__({w*32}, {3 if w == 4 else 1}) '
                 f'ref_{k}_{w}(const __grid_constant__ GArgs a) {{ glinear_kernel<{k},2,{w}>(a); }}\n')
    code += (f'extern "C" __global__ void ref_unpack_{k}(const uint32_t* p, half* v, int n, int64_t sk, int64_t sn) '
             f'{{ unpack_kernel<{k},2>(p,v,n,sk,sn); }}\n')
(out / 'ref.cu').write_text(code)
PY
nvcc -O3 -std=c++17 -arch=sm_75 --fatbin "$out/ref/ref.cu" -o "$out/ref.fatbin"
case ${3:-v3} in
    v3) unit=dense3 ;;
    v4) unit=dense3_v4 ;;
    *) echo "expected v3 or v4" >&2; exit 2 ;;
esac
nvcc -O3 -std=c++17 -arch=sm_75 --fatbin "$src/$unit.cu" -o "$out/sm75.fatbin"
nvcc -O2 -std=c++17 "$src/bench.cpp" -lcuda -o "$out/bench"
"$out/bench" "$out/ref.fatbin" "$out/sm75.fatbin" > "$out/sm75.csv"
if [[ ${3:-v3} == v4 ]]; then
    "$out/bench" "$out/ref.fatbin" "$out/sm75.fatbin" v4 > "$out/paired.csv"
fi
