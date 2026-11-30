#!/usr/bin/env bash
# Build the unified image (prefill and decode) for an explicit A/B destination.
set -euo pipefail
if (( $# != 1 )); then
    echo "usage: $0 OUTPUT.fatbin" >&2
    exit 2
fi
src=$(dirname "$0")/../dsv41_tfq3.cu
exec nvcc -O3 --use_fast_math -std=c++17 -arch=sm_121 --fatbin --ptxas-options=-v "$src" -o "$1"
