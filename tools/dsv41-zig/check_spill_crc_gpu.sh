#!/usr/bin/env bash
# From the TensorFold root, with Zig 0.17 and a CUDA toolkit supporting both targets.
# The port kernel is a separate parity harness. Serving restores use SpillDev copies.
set -euo pipefail
ZIG=${ZIG:-zig}
mkdir -p .zig-cache
D=$(mktemp -d .zig-cache/spill-crc.XXXXXXXX)
echo "Build and test artifacts in $D"
export TF_DS_TEST_SPILL_CUDA=1 TF_SPILL_TEST_DIR="$PWD/$D"

check_cuda() {
    # Keep unsanitized repeats. Instrumentation can mask stream-order bugs.
    for ((i=0; i<10; i++)); do "$1"; done
    for tool in memcheck racecheck; do
        compute-sanitizer --tool "$tool" --error-exitcode 86 "$1"
    done
}

for sm in 121 75; do
    nvcc -O3 --fmad=false --ftz=false -arch="sm_$sm" --fatbin -Xptxas=-v \
        zig/kernels/cuda/dsv41_port.cu -o "$D/port$sm.fatbin" 2>&1 | tee "$D/ptxas$sm"
done
grep -q '0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' "$D/ptxas121"
cuobjdump -sass "$D/port121.fatbin" >"$D/port121.sass"
cuobjdump --dump-resource-usage "$D/port121.fatbin" | tee "$D/resources"
grep -q 'STACK:0 .*LOCAL:0 ' "$D/resources"
grep -q 'tf_ds_port_planes_kernel' "$D/port121.sass"
if grep -E '\b(LDL|STL)\b' "$D/port121.sass"; then exit 1; fi

echo 'pub const with_kernels = true; pub const has_dsv41_port = true;' >"$D/options.zig"
"$ZIG" build-exe -OReleaseFast -lc --dep cuda -Mroot=zig/src/families/dsv41/port_main.zig \
    --dep kernel_options --dep fatbin_dsv41_port --dep stagger -Mcuda=zig/src/cuda/root.zig \
    -Mkernel_options="$D/options.zig" -Mfatbin_dsv41_port="$D/port75.fatbin" \
    -Mstagger=zig/src/core/stagger.zig -femit-bin="$D/check"
check_cuda "$D/check"

echo 'pub const with_kernels = false; pub const has_dsv41_port = false;' >"$D/empty.zig"
"$ZIG" test -lc --dep cuda --dep lanes --dep core --dep engine_api --dep fabric \
    -Mroot=zig/src/families/dsv41/dsv41.zig \
    --dep kernel_options --dep stagger -Mcuda=zig/src/cuda/root.zig \
    -Mkernel_options="$D/empty.zig" -Mstagger=zig/src/core/stagger.zig \
    -Mlanes=zig/src/core/lanes/lanes.zig --dep tokenizer -Mcore=zig/src/core/root.zig \
    -Mtokenizer=zig/src/core/tokenizer/tokenizer.zig --dep lanes -Mengine_api=zig/src/core/engine_api.zig \
    -Mfabric=zig/src/fabric/fabric.zig --test-filter 'CUDA spill CRC' --test-no-exec -femit-bin="$D/roundtrip"
check_cuda "$D/roundtrip"
