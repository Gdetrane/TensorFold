#!/usr/bin/env bash
# Build and audit all 12 external runtime CUDA fatbins for DeepSeek-V4.1-Flash-1214
# on 2x NVIDIA DGX Spark (GB10, sm_121).
#
# Usage:
#   tools/dsv41-zig/build_spark_kernels.sh [OUT_DIR]
#
# Environment:
#   NVCC      CUDA compiler path (default: nvcc, or /usr/local/cuda/bin/nvcc)
#   SM        Target SM architecture number without prefix (default: 121 -> sm_121)
#   ARCH      Explicit nvcc -arch value (overrides SM, e.g. sm_121)
#   AUDIT     Set to 0 to skip cuobjdump resource/SASS audit (default: 1)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUT_DIR="${1:-$REPO_ROOT/zig-out/kernels}"
SM="${SM:-121}"
ARCH="${ARCH:-sm_${SM}}"
AUDIT="${AUDIT:-1}"

if [[ -n "${NVCC:-}" ]]; then
  NVCC_BIN="$NVCC"
elif command -v nvcc >/dev/null 2>&1; then
  NVCC_BIN="$(command -v nvcc)"
elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
  NVCC_BIN="/usr/local/cuda/bin/nvcc"
elif [[ -x /opt/cuda/bin/nvcc ]]; then
  NVCC_BIN="/opt/cuda/bin/nvcc"
else
  echo "build_spark_kernels.sh: nvcc not found (set NVCC=/path/to/nvcc)" >&2
  exit 1
fi

CUDA_BIN_DIR="$(dirname "$NVCC_BIN")"
CUOBJDUMP_BIN="${CUOBJDUMP:-$CUDA_BIN_DIR/cuobjdump}"
if [[ "$AUDIT" == "1" && ! -x "$CUOBJDUMP_BIN" ]]; then
  CUOBJDUMP_BIN="$(command -v cuobjdump || true)"
  if [[ -z "$CUOBJDUMP_BIN" ]]; then
    echo "build_spark_kernels.sh: cuobjdump not found alongside $NVCC_BIN" >&2
    exit 1
  fi
fi

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

build_kernel() {
  local out_name="$1"
  local rel_src="$2"
  shift 2
  local src="$REPO_ROOT/$rel_src"
  local image="$OUT_DIR/$out_name"
  local stem="${out_name%.fatbin}"
  local ptxas_log="$TMP_DIR/${stem}.ptxas"
  local res_log="$TMP_DIR/${stem}.resources"
  local sass_log="$TMP_DIR/${stem}.sass"

  if [[ ! -f "$src" ]]; then
    echo "build_spark_kernels.sh: missing source $src" >&2
    exit 1
  fi

  echo "[kernels] compiling ${out_name} (${ARCH}) from ${rel_src}..."
  (cd "$REPO_ROOT" && "$NVCC_BIN" -arch="$ARCH" --fatbin --ptxas-options=-v "$@" "$rel_src" -o "$image") >"$ptxas_log" 2>&1

  if [[ ! -s "$image" ]]; then
    echo "build_spark_kernels.sh: empty fatbin produced for ${out_name}" >&2
    exit 1
  fi

  if [[ "$AUDIT" == "1" && "$ARCH" != "sm_75" ]]; then
    "$CUOBJDUMP_BIN" --dump-resource-usage "$image" >"$res_log"
    "$CUOBJDUMP_BIN" --dump-sass "$image" >"$sass_log"
    local fp64_re='^\s*/\*[[:xdigit:]]+\*/\s+(@!?P[0-9]+ )?(DADD|DMUL|DFMA|DMMA|DSET|DSETP|DMNMX|DCHK|D2[FDI]|[FI]2D|MUFU\.(RCP64H|RSQ64H)|[A-Z0-9.]*\.F64)\b'
    local spill_re='^\s*/\*[[:xdigit:]]+\*/\s+(@!?P[0-9]+ )?(LDL|STL)\b'
    local audit_failed=0
    if grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$ptxas_log" ||
       grep -Eq '(LOCAL|STACK):[1-9]' "$res_log" ||
       grep -Eq "$spill_re" "$sass_log"; then
      audit_failed=1
    fi
    if [[ "$out_name" == "dsv41_tree_attn.fatbin" ]]; then
      # Wave r66 hedge_children / LiteTree decision kernels intentionally use IEEE FP64
      # 53-bit Gumbel/logsumexp to match the CPU verifier. Enforce zero FP64 strictly on
      # the hot 253-CTA MARKOV_Q8 and ctx_gate kernels.
      for fn in tf_tree_markov_fused_q8 tf_markov_bias_q8 tf_markov_pack_q8 tf_litetree_ctx_gate; do
        if "$CUOBJDUMP_BIN" --dump-sass -fun "$fn" "$image" | grep -Eq "$fp64_re"; then
          echo "build_spark_kernels.sh: unexpected FP64 in hot kernel ${fn} (${out_name})" >&2
          audit_failed=1
        fi
      done
    elif grep -Eq "$fp64_re" "$sass_log"; then
      audit_failed=1
    fi
    if [[ "$audit_failed" == "1" ]]; then
      echo "build_spark_kernels.sh: SASS/resource audit FAILED for ${out_name}:" >&2
      grep -En '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$ptxas_log" >&2 || true
      grep -En '(LOCAL|STACK):[1-9]' "$res_log" >&2 || true
      grep -En "$spill_re" "$sass_log" | head -n 20 >&2 || true
      if [[ "$out_name" != "dsv41_tree_attn.fatbin" ]]; then
        grep -En "$fp64_re" "$sass_log" | head -n 20 >&2 || true
      fi
      exit 1
    fi
  fi
}

# 1. Direct-FP8 / TFQ3 fused 385-expert MoE (v4 slot/dw/shared, ordered combine)
build_kernel dsv41_tfq3.fatbin zig/kernels/cuda/dsv41_tfq3.cu \
  -O3 --use_fast_math -std=c++17 \
  -DTFQ3_PF_ATOMICS=0 -DTFQ3_V4_GROUPED=0 -DTFQ3_V4_SLOT=1 -DTFQ3_V4_DW=1 -DTFQ3_V4_SHARED=1

# 2. Shared-expert / routed TFQ3 prefill join probe
build_kernel dsv41_tfq3_join.fatbin zig/kernels/cuda/dsv41_exl3_opt/prompt_moe.cu \
  -O3 -std=c++17 --use_fast_math -DDSV41_TFQ3_JOIN_PROBE

# 3. Blackwell sm_121 dense EXL3 decode v3
build_kernel dsv41_dense3.fatbin zig/kernels/cuda/dsv41_dense3/dense3.cu \
  -O3 -std=c++17

# 4. Blackwell sm_121 dense EXL3 decode v4 (bundles v3 + small-window banded decode kernels)
build_kernel dsv41_dense3_v4.fatbin zig/kernels/cuda/dsv41_dense3/dense3_v4.cu \
  -O3 -std=c++17

# 5. Blackwell sm_121 prefill dense v4 (includes batched WO_A4)
build_kernel dsv41_pfdense_v4.fatbin zig/kernels/cuda/dsv41_exl3_opt/pfdense_v4.cu \
  -O3 -std=c++17

# 6. Blackwell sm_121 EXL3 prefill v2
build_kernel dsv41_x3pf_v2.fatbin zig/kernels/cuda/dsv41_exl3_opt/x3pf.cu \
  -O3 -std=c++17 -DDSV41_X3PF_V2

# 7. Prompt MoE EXL3 prefill (L20-L22 EXL3 layers)
build_kernel dsv41_prompt_moe.fatbin zig/kernels/cuda/dsv41_exl3_opt/prompt_moe.cu \
  -O3 -std=c++17

# 8. Fused TP2 mHC prefill v2
build_kernel dsv41_mhc_pf_v2.fatbin zig/kernels/cuda/dsv41_mhc/mhc_pf_v2.cu \
  -O3 -std=c++17 -frandom-seed=mhc_pf_v2

# 9. Native packed FP4 prefill index scorer
build_kernel dsv41_index_score.fatbin zig/kernels/cuda/dsv41_index_score/score.cu \
  -O3 -std=c++17

# 10. Native sparse MLA prefill (v1 + H32 + v2 LDGSTS + v2 EF)
build_kernel dsv41_sparse_mla_pf.fatbin zig/kernels/cuda/dsv41_sparse_mla/prefill.cu \
  -O3 -std=c++17

# 11. Engram prefill (IEEE exact: no contraction, no FTZ)
build_kernel dsv41_engram_pf.fatbin zig/kernels/cuda/dsv41_engram/prefill.cu \
  -O3 --fmad=false --ftz=false

# 12. DSpark tree-speculation attention & mapped top-k readout
build_kernel dsv41_tree_attn.fatbin zig/kernels/cuda/dsv41_tree_attn.cu \
  -O3

(
  cd "$OUT_DIR"
  sha256sum \
    dsv41_tfq3.fatbin \
    dsv41_tfq3_join.fatbin \
    dsv41_dense3.fatbin \
    dsv41_dense3_v4.fatbin \
    dsv41_pfdense_v4.fatbin \
    dsv41_x3pf_v2.fatbin \
    dsv41_prompt_moe.fatbin \
    dsv41_mhc_pf_v2.fatbin \
    dsv41_index_score.fatbin \
    dsv41_sparse_mla_pf.fatbin \
    dsv41_engram_pf.fatbin \
    dsv41_tree_attn.fatbin > SHA256SUMS.kernels
)

echo "[kernels] built and verified 12 ${ARCH} fatbins in ${OUT_DIR}:"
cat "$OUT_DIR/SHA256SUMS.kernels"
