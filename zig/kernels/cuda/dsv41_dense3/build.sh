#!/usr/bin/env bash
# build.sh [output-directory] [v4|v3]
set -eu
src=$(dirname "$0")
out=${1:-zig-out/fatbin}
case ${2:-v3} in
    v3) name=dsv41_dense3; unit=dense3 ;;
    v4) name=dsv41_dense3_v4; unit=dense3_v4 ;;
    *) echo "expected v3 or v4" >&2; exit 2 ;;
esac
mkdir -p "$out"
"${NVCC:-nvcc}" -std=c++17 -O3 -arch="${ARCH:-sm_121}" --fatbin --ptxas-options=-v \
    "$src/$unit.cu" -o "$out/$name.fatbin"
