#!/usr/bin/env bash
# Build the v3 ABI by default. TF_DS_TFQ3_V4=1 selects all v4 candidates.
# For single-factor A/B, set only TF_DS_TFQ3_V4_{GROUPED,SLOT,DW,SHARED}=1.
# Use TF_DS_TFQ3_FATBIN=/path/to/output.fatbin to select the image at runtime.
set -euo pipefail
if (( $# != 1 )); then
    echo "usage: $0 OUTPUT.fatbin" >&2
    exit 2
fi
src=$(dirname "$0")/../dsv41_tfq3.cu
# The atomic epilogue is an A/B candidate. Its FP32 sums can cross BF16 rounding
# boundaries. Release images retain the ordered combine.
atomics=${TFQ3_PF_ATOMICS:-0}
[[ $atomics == 0 || $atomics == 1 ]] || { echo "expected 0 or 1 for TFQ3_PF_ATOMICS" >&2; exit 2; }
flags=("-DTFQ3_PF_ATOMICS=$atomics")
for family in GROUPED SLOT DW SHARED; do
    name="TF_DS_TFQ3_V4_${family}"
    value=${!name:-${TF_DS_TFQ3_V4:-0}}
    if [[ $value != 0 && $value != 1 ]]; then
        echo "expected 0 or 1 for $name, got $value" >&2
        exit 2
    fi
    flags+=("-DTFQ3_V4_${family}=$value")
done
exec "${NVCC:-nvcc}" -O3 --use_fast_math -std=c++17 -arch="${TFQ3_ARCH:-sm_121}" \
    --fatbin --ptxas-options=-v "${flags[@]}" "$src" -o "$1"
