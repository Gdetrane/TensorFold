#!/usr/bin/env bash
# Run from the worktree root. The images belong in the candidate kit's cubins/.
# Standalone parity on Turing: nvcc -O3 -std=c++17 -arch=sm_75 zig/kernels/cuda/dsv41_exl3_opt/parity.cu -o build/track2/parity && build/track2/parity
set -euo pipefail
src=$(dirname "$0")
out=${1:-build/track2}
arch=${ARCH:-sm_121}
mkdir -p "$out"

# Wave 3 images: build.sh build/w3 router_gemv x3pf
names=(pfdense x3ld)
if (( $# > 1 )); then names=("${@:2}"); fi
for name in "${names[@]}"; do
    flags=()
    case "$name" in
        pfdense|pfdense_v2|pfdense_v3|pfdense_topk|x3pf|prompt_moe) unit=$name ;;
        x3pf_v2) unit=x3pf; flags=(-DDSV41_X3PF_V2) ;;
        x3ld) unit=x3ld_epi ;;
        router_gemv) unit=../dsv41_router/router_gemv ;;
        *) echo "Unknown kernel $name" >&2; exit 1 ;;
    esac
    image=$out/dsv41_$name.fatbin
    nvcc -O3 -std=c++17 -arch="$arch" "${flags[@]}" --fatbin --ptxas-options=-v "$src/$unit.cu" -o "$image" 2>&1 | tee "$out/$name.ptxas"
    cuobjdump --dump-resource-usage "$image" > "$out/$name.resources"
    cuobjdump --dump-sass "$image" > "$out/$name.sass"
    # Turing emulates the BF16 MMA with conversions to FP16. Its binaries
    # exercise parity, while the resource gate applies to the shipping ISA.
    if [[ $arch != sm_75 ]] && { grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$out/$name.ptxas" ||
       grep -Eq '(LOCAL|STACK):[1-9]' "$out/$name.resources" ||
       grep -Eq '\b(LDL|STL|DADD|DMUL|DFMA|DMMA|DSET|DSETP|DMNMX|F64|RCP64H|RSQ64H)\b' "$out/$name.sass"; }; then
        echo "$image contains stack, spills, local-memory or FP64 instructions" >&2
        exit 1
    fi
    sha256sum "$image"
done
