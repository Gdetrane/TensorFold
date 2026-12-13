#!/usr/bin/env bash
# Run from the repository root on the isolated sm_75 test workstation.
set -euo pipefail
export UV_OFFLINE=1 OMP_NUM_THREADS=2
m=wireproof/models/gb10_sm121_decode_mapped_topk
d=zig/src/families/dsv41
cu=zig/kernels/cuda/dsv41_tree_attn.cu
base=3ec641014d20d1489bf487435a91bfea62ce1030
tmp=$(mktemp -d)
printf 'Local receipts in %s\n' "$tmp"
py=(uv run --offline --no-project --python /usr/bin/python3 python -B)
nvcc=/opt/cuda/bin/nvcc
cross=(-Dtarget=aarch64-linux-gnu.2.39 -Doptimize=ReleaseFast -Dnvcc="$nvcc" -Dtree-nvcc="$nvcc" -Dsm=121 --summary all)

wireproof doctor --json
for doc in "$m"/parents/*.json "$m/child.json"; do wireproof validate "$doc"; done
wireproof bench-faults "$m/child.json"
wireproof emit-lean "$m/child.json" --out "$tmp/emit.lean" --manifest "$tmp/lock.json"
cmp "$m/lock.json" "$tmp/lock.json"
wireproof verify "$m/child.json" --lean-file "$m/proofs.lean" --lean lean
wireproof test-numeric "$m/numeric/check_spec.json" --composition "$m/child.json"
wireproof run "$m/workflow.toml" --lean lean --run-dir "$tmp/verified"
cmp "$m/child.json" "$tmp/verified/composition.json"
cmp "$m/proofs.lean" "$tmp/verified/candidate.lean"

zig fmt --check "$d"/{lanes,model,tree_gpu}.zig
git show "$base:$cu" >"$tmp/base.cu"
for arch in 75 121; do
    "$nvcc" -O3 -arch="sm_$arch" --cubin "$tmp/base.cu" -o "$tmp/base$arch.cubin"
    "$nvcc" -O3 -arch="sm_$arch" --cubin -Xptxas=-v "$cu" -o "$tmp/tree$arch.cubin" 2>"$tmp/tree$arch.ptxas"
done
export TF_DS_TEST_TREE_TARGET_IMAGE="$tmp/tree75.cubin"
TF_DS_TEST_PF_TBO=1 zig build test --cache-dir .zig-cache/r55-validation -j3 --summary all
opts=$(find .zig-cache/r55-validation/o -name options.zig -exec grep -l 'with_kernels.*false' {} + | head -1)
zig test --dep cuda --dep lanes --dep core --dep engine_api --dep fabric -Mroot="$d/dsv41.zig" \
    --dep kernel_options --dep stagger -Mcuda=zig/src/cuda/root.zig -Mlanes=zig/src/core/lanes/lanes.zig \
    --dep tokenizer -Mcore=zig/src/core/root.zig --dep lanes -Mengine_api=zig/src/core/engine_api.zig \
    -Mfabric=zig/src/fabric/fabric.zig -Mkernel_options="$opts" -Mstagger=zig/src/core/stagger.zig \
    -Mtokenizer=zig/src/core/tokenizer/tokenizer.zig -lc --test-filter 'mapped target' --test-no-exec -femit-bin="$tmp/focused"
for i in {1..10}; do "$tmp/focused"; done
for tool in memcheck racecheck; do
    TF_CUDA_PROC_ADDRESS=1 compute-sanitizer --error-exitcode 86 --tool "$tool" "$tmp/focused" 2>&1 | tee "$tmp/$tool.txt"
done
"${py[@]}" "$d/tree_keyed_test.py" "$tmp/tree75.cubin"
"${py[@]}" - "$d" "$tmp" <<'PY'
import hashlib
import sys
from pathlib import Path
import torch

sys.path.insert(0, sys.argv[1])
from tree_cuda_test import Driver, test_gpu_tree_builder, test_mvt_graph_boundary

assert torch.cuda.get_device_capability() == (7, 5)
scratch = Path(sys.argv[2])
driver = Driver(scratch / "tree75.cubin")
for priced in (False, True):
    test_mvt_graph_boundary(driver, priced=priced)
count, error, actual = test_gpu_tree_builder(driver)
_, _, expected = test_gpu_tree_builder(Driver(scratch / "base75.cubin"))
assert actual == expected and count == 20
data = b"".join(actual)
print(count, "cases, max LSE error", error, "packed output bytes", len(data), "sha256", hashlib.sha256(data).hexdigest())
PY

mkdir "$tmp/base"
git archive "$base" .zig-version build.zig build.zig.zon zig | tar -xf - -C "$tmp/base"
(cd "$tmp/base" && zig build fatbins dsv41-tree-fatbin -j2 "${cross[@]}")
zig build install native fatbins dsv41-tree-fatbin --cache-dir .zig-cache/r55-final --prefix "$tmp/out" -j4 "${cross[@]}"
"${py[@]}" "$m/audit.py" "$tmp/base/zig-out/fatbin" "$tmp/out/fatbin" "$tmp" | tee "$tmp/sass.txt"
cmp "$tmp/sass.txt" "$m/receipts/sass.txt"
(cd "$tmp/out" && sha256sum bin/tf-dsv41-lanes native/bin/tensorfold-native fatbin/dsv41_tree_attn.fatbin)
