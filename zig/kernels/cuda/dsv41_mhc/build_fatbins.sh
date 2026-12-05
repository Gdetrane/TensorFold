#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$0")
out=${1:-build/mhc}
arch=${2:-sm_121}
mkdir -p "$out"
for unit in mhc_cuda mhc_pf mhc_pf_v2 mhc_pf_v3; do
    image=$out/dsv41_${unit%_cuda}.fatbin
    nvcc -O3 -frandom-seed="$unit" --std=c++17 -arch="$arch" --fatbin -Xptxas=-v "$src/$unit.cu" -o "$image" 2>&1 | tee "$image.ptxas"
    cuobjdump --dump-resource-usage "$image" > "$image.resources"
    cuobjdump --dump-sass "$image" > "$image.sass"
    if grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$image.ptxas" ||
       grep -Eq '(LOCAL|STACK):[1-9]' "$image.resources" ||
       grep -Eq '\b(LDL|STL|DADD|DMUL|DFMA|DMMA|DSET|DSETP|DMNMX|F64|RCP64H|RSQ64H)\b' "$image.sass"; then
        echo "$image failed the resource checks" >&2
        exit 1
    fi
    sha256sum "$image"
done
