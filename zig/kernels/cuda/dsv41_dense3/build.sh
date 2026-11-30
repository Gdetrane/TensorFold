#!/usr/bin/env bash
# build.sh [output-directory]; install the fatbin in <kit>/cubins or set TF_DS_DENSE3_FATBIN.
set -eu
src=$(dirname "$0")
out=${1:-zig-out/fatbin}
mkdir -p "$out"
nvcc -std=c++17 -O3 -arch=sm_121 --fatbin --ptxas-options=-v \
    "$src/dense3.cu" -o "$out/dsv41_dense3.fatbin"
