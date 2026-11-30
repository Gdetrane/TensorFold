#!/usr/bin/env bash
# Run from the worktree root. The two images belong in the candidate kit's cubins/.
# Standalone parity on Turing: nvcc -O3 -std=c++17 -arch=sm_75 zig/kernels/cuda/dsv41_exl3_opt/parity.cu -o build/track2/parity && build/track2/parity
set -euo pipefail
src=$(dirname "$0")
out=${1:-build/track2}
mkdir -p "$out"

for name in pfdense x3ld; do
    unit=$name
    if [[ $name == x3ld ]]; then unit=x3ld_epi; fi
    image=$out/dsv41_$name.fatbin
    nvcc -O3 -std=c++17 -arch=sm_121 --fatbin --ptxas-options=-v "$src/$unit.cu" -o "$image" 2>&1 | tee "$out/$name.ptxas"
    cuobjdump --dump-sass "$image" > "$out/$name.sass"
    if grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$out/$name.ptxas" ||
       grep -Eq '\b(LDL|STL|DADD|DMUL|DFMA|DMMA|DSET|DSETP|DMNMX|F64|RCP64H|RSQ64H)\b' "$out/$name.sass"; then
        echo "$image contains stack, spills, local-memory or FP64 instructions" >&2
        exit 1
    fi
done
