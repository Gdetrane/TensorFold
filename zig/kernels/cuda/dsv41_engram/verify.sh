#!/usr/bin/env bash
# Run from the repository root. Supply the reference cubin and its kit manifest.
set -euo pipefail
: "${ZIG:=zig}" "${NVCC:=/opt/cuda/bin/nvcc}"
src=zig/kernels/cuda/dsv41_engram
out=build/r30-11-engram
cuda_bin=$(dirname "$NVCC")
mkdir -p "$out/cubins"
"$NVCC" -arch=sm_121 --fatbin -O3 --fmad=false --ftz=false -Xptxas=-v "$src/prefill.cu" \
    -o "$out/dsv41_engram_pf.fatbin" 2>"$out/ptxas.log"
"$cuda_bin/cuobjdump" --dump-resource-usage "$out/dsv41_engram_pf.fatbin" >"$out/candidate.resources"
"$cuda_bin/cuobjdump" --dump-sass "$out/dsv41_engram_pf.fatbin" >"$out/candidate.sass"
rg '0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' "$out/ptxas.log"
resources=$(rg 'REG:[0-9]+ STACK:0 SHARED:[0-9]+ LOCAL:0' "$out/candidate.resources")
echo "$resources"
[[ $resources =~ REG:([0-9]+).*SHARED:([0-9]+) ]]
# Two 512-thread CTAs in the GB10 register file and shared-memory budget.
(( 1024 * BASH_REMATCH[1] <= 65536 && 2 * BASH_REMATCH[2] <= 102400 ))
if rg '^\s*/\*[[:xdigit:]]+\*/\s+(@!?P[0-9]+ )?(LDL|STL|DADD|DMUL|DFMA|DSETP|MUFU\.(RCP64H|RSQ64H)|[A-Z0-9.]*F64)\b' "$out/candidate.sass"; then
    exit 1
fi
sha256sum "$out/dsv41_engram_pf.fatbin"
uv run --no-project --python 3.12 "$src/oracle_sm75.py" "$1" "$2" "$out"
"$cuda_bin/ptxas" -arch=sm_75 "$out/oracle.ptx" -o "$out/cubins/oracle.cubin"
for kernel in "$src/prefill.cu:candidate75" zig/kernels/cuda/dsv41_ops.cu:ops75 zig/kernels/cuda/torch_ops/pointwise.cu:pointwise75; do
    "$NVCC" -arch=sm_75 --fatbin -O3 --fmad=false --ftz=false "${kernel%:*}" -o "$out/${kernel#*:}.fatbin"
done
"$NVCC" -arch=sm_75 -O3 "$src/check.cu" -lcuda -o "$out/check"
"$ZIG" build-exe -O ReleaseSafe -lc --dep dsv41 --dep cuda -Mroot="$src/check_prompt.zig" \
    --dep cuda --dep core --dep lanes --dep fabric --dep engine_api -Mdsv41=zig/src/families/dsv41/dsv41.zig \
    -Mcuda=zig/src/cuda/root.zig --dep tokenizer -Mcore=zig/src/core/root.zig -Mlanes=zig/src/core/lanes/lanes.zig \
    -Mfabric=zig/src/fabric/fabric.zig --dep lanes -Mengine_api=zig/src/core/engine_api.zig \
    -Mtokenizer=zig/src/core/tokenizer/tokenizer.zig -femit-bin="$out/check-prompt"
cd "$out"
images=(candidate75.fatbin ops75.fatbin cubins/oracle.cubin)
./check "${images[@]}" all
./check "${images[@]}" bench
for n in 1 2 4 16 127 128 129 2047 2048; do ./check-prompt "$n"; done
"$cuda_bin/compute-sanitizer" --tool memcheck --error-exitcode 88 ./check "${images[@]}" quick
"$cuda_bin/compute-sanitizer" --tool racecheck --racecheck-report all --error-exitcode 89 ./check "${images[@]}" quick
"$cuda_bin/compute-sanitizer" --tool memcheck --error-exitcode 88 ./check-prompt 2048
