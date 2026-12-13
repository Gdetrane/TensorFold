# Local verification

Use the repository root with Zig 0.17.0, nvcc 13.5.37, Compute Sanitizer 2026.4, wireproof 0.1.0, Lean 4.35.0 and uv on PATH. The GPU steps require an isolated Turing device. The trial used an RTX 2070 SUPER with driver 615.78.08. All hardware timings are reserved for the target.

| Local gate | Evidence |
|---|---|
| Model | Both parents and child validate. [8/8 faults](receipts/faults.json), no false positives, equivalent rewrite accepted. [10/10 locked theorems](certificate.json), standard axioms only. [10/10 numeric checks](numeric/receipt.json), 129 heights and 12,352 CTA footprints. |
| CUDA 121 | [ptxas](receipts/ptxas.txt) and [resource usage](receipts/resources.txt) show zero stack, spills and local bytes for 19 kernels. [SASS audit](receipts/audit.txt) finds zero LDL/STL and 17/17 original instruction streams unchanged, including scheduling bits. The archived resource text has trailing spaces removed. |
| New kernels | Rotation uses 36 registers, 16 KiB dynamic shared. Product uses 128 registers, 32 KiB dynamic shared, 3 LDGSTS, 32 FP8 QMMA and 236 BF16 HMMA static instructions. Two product CTAs × 256 threads × 128 registers consume the 65,536-register budget. Residency and overlap remain unmeasured. |
| CUDA 75 | [OFF](receipts/off.txt) matches the original and the unset flag. [ON](receipts/on.txt) matches serial BF16 for 12,054,528 outputs across nine sizes, including 1,441,792 at 352. Identical FP8 rotations and scales, intact guards, finite nondegenerate outputs, zero row, 8 vs 2 launches. [Memcheck](receipts/memcheck.txt) zero errors and unfiltered [racecheck](receipts/racecheck.txt) zero hazards or warnings. |
| Zig | [Build](receipts/build.txt) reports formatting clean, 25/25 host steps, 746 passed, nine skipped, zero failures. AArch64 GNU 2.39 install, native and tree image 62/62. The engine and tools use ReleaseFast. The project pins the HTTP wrapper, tokenizer and template to ReleaseSafe in `build.zig`. Both lane and native images contain the new flag. |

[Artifact hashes](receipts/artifacts.sha256) refer to the original build directory and include the raw SASS dumps, ptxas outputs, sanitizer logs, compiled binaries and cross-build log. Run `sha256sum -c "$M/receipts/artifacts.sha256"` from the original worktree while its ignored build outputs exist. Paths, timestamps and compile-time diagnostics can change log and debug binary hashes on rebuild. Recheck instruction streams, symbols and resource use for any new compiler.

## Formal and numeric gates

```bash
set -euo pipefail
M=wireproof/models/gb10_sm121_prefill_woa4
D=zig/kernels/cuda/dsv41_exl3_opt
SRC=zig/src/families/dsv41
T=$(mktemp -d)
mkdir -p "$T"/{base,candidate,local,original,test-tmp,cross-tmp}
wireproof doctor --json
wireproof validate "$M/parents/grid.json"
wireproof validate "$M/parents/poll.json"
wireproof mutate "$M/parents/grid.json" --with "$M/parents/poll.json" \
  --op "$M/mutation.json" --out "$T/child.json" --diff-out "$T/diff.json"
cmp "$M/child.json" "$T/child.json"
wireproof validate "$M/child.json"
wireproof bench-faults "$M/child.json"
wireproof emit-lean "$M/child.json" --out "$T/emitted.lean" --manifest "$T/lock.json"
cmp "$M/lock.json" "$T/lock.json"
wireproof verify "$M/child.json" --lean-file "$M/proofs.lean" --lean lean --out "$T/certificate.json"
wireproof test-numeric "$M/numeric/check_spec.json" --composition "$M/child.json"
wireproof run "$M/workflow.toml" --lean lean --run-dir "$T/proof"
```

The workflow rebuilds the two-parent mutation, checks the tactic-completed source against the emitted statements, and runs the numeric spec using uv. The direct Lean verifier requires no Lake project.

## Baseline and candidate

```bash
git archive 3ec641014 zig/kernels/cuda | tar -x -C "$T/original"
ARCH=sm_121 bash "$T/original/$D/build.sh" "$T/base" pfdense_v4
ARCH=sm_121 bash "$D/build.sh" "$T/candidate" pfdense_v4
uv run --offline --no-project python "$M/audit.py" "$T/base" "$T/candidate"
nvcc -O3 -std=c++17 -arch=sm_75 --fatbin "$T/original/$D/pfdense_v4.cu" -o "$T/base/base75.fatbin"
nvcc -O3 -std=c++17 -arch=sm_75 --fatbin "$D/pfdense_v4.cu" -o "$T/local/woa75.fatbin"
zig build-exe -lc -OReleaseSafe --dep cuda --dep ds -Mroot="$M/check.zig" \
  -Mcuda=zig/src/cuda/root.zig --dep cuda -Mds="$SRC/dsv41.zig" -femit-bin="$T/local/check"
(
  cd "$T/local"
  export TF_DS_PFDENSE_V4=1 TF_DS_PFDENSE_V4_EXT=0 TF_DS_PREFILL_TOPK=1 TF_DS_PF_WOA4=1
  TF_DS_PF_WOA4=0 ./check ../base/base75.fatbin > baseline.log 2>&1
  TF_DS_PF_WOA4=0 ./check woa75.fatbin > off.log 2>&1
  env -u TF_DS_PF_WOA4 ./check woa75.fatbin > unset.log 2>&1
  ./check woa75.fatbin > on.log 2>&1
  cmp baseline.log off.log
  cmp off.log unset.log
  diff -u off.log <(sed 's/batch_launches=2/batch_launches=0/' on.log)
  if ./check ../base/base75.fatbin 352 > stale.log 2>&1; then exit 1; fi
  grep -F 'dsv41_woa4_rot' stale.log
  if TF_DS_PFDENSE_V4=0 ./check woa75.fatbin 352 > nov4.log 2>&1; then exit 1; fi
  grep -F 'Woa4NeedsLanesV4' nov4.log
  compute-sanitizer --error-exitcode 73 --tool memcheck ./check woa75.fatbin 2>&1 | tee memcheck.log
  compute-sanitizer --error-exitcode 74 --tool racecheck ./check woa75.fatbin 2>&1 | tee race-all.log
)
```

`build.sh` uses `nvcc -O3 -std=c++17 -arch=sm_121 --fatbin --ptxas-options=-v`, `cuobjdump --dump-resource-usage` and `cuobjdump --dump-sass`. The GPU harness directly calls the production Zig loader, parameter packing and launch functions. It uses synthetic weights. Native FP8 instructions, model logits and the two-rank path remain target gates.

## Host and cross-build

```bash
zig fmt --check "$SRC"/{exl3_prefill,prompt,model}.zig "$M/check.zig"
TMPDIR="$T/test-tmp" TF_SPILL_TEST_DIR="$T/test-tmp" TF_DS_TEST_PF_TBO=1 \
  zig build test --cache-dir "$T/test-cache" -j2 --summary all
TMPDIR="$T/cross-tmp" zig build install native dsv41-tree-fatbin -j4 \
  -Dtarget=aarch64-linux-gnu.2.39 -Doptimize=ReleaseFast \
  -Dnvcc=/opt/cuda/bin/nvcc -Dtree-nvcc=/opt/cuda/bin/nvcc -Dsm=121 --summary all
zig build-exe -lc -target aarch64-linux-gnu.2.39 -OReleaseFast --dep cuda --dep ds \
  -Mroot="$M/check.zig" -Mcuda=zig/src/cuda/root.zig --dep cuda \
  -Mds="$SRC/dsv41.zig" -femit-bin="$T/candidate/check"
file zig-out/bin/tf-dsv41-lanes zig-out/native/bin/tensorfold-native "$T/candidate/check"
```

`TF_DS_TEST_PF_TBO` exercises a host test fixture only. It leaves the runtime TBO path disabled.
