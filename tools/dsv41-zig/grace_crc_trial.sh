#!/usr/bin/env bash
# One local rank of an isolated two-GB10 trial. Start both ranks in lockstep.
# Inherit the reviewed r54 recipe and rank-local devices, weights and test port.
set -euo pipefail
: "${BIN_DIR:?}" "${KIT_DIR:?}" "${MODEL_DIR:?}" "${CACHE_DIR:?}" "${NVME_SCRATCH:?}"
: "${RANK:?}" "${MASTER_IP:?}" "${PORT:?}" "${POOL:?}" "${ENGRAM_DIR:?}" "${TOKEN_MAP:?}" "${RDMA_DEVICES:?}"
: "${TF_DS_RECIPE_PATCHES:?}" "${TF_DS_ENGRAM_REVISION:?}"
test -n "${TF_DS_RANK_CACHE_SHA:-${TF_DS_MODEL_REVISION:-}}"
[[ $RANK == 0 || $RANK == 1 ]]
run=$(mktemp -d "$NVME_SCRATCH/r55-rank$RANK.XXXXXXXX")
printf 'Rank %s evidence directory %s\n' "$RANK" "$run"
exe="$BIN_DIR/tf-dsv41-lanes"
TF_DS_ENGINE_ID=$(sha256sum "$exe" | cut -d' ' -f1)
export TF_DS_ENGINE_ID
uv run --offline --no-project python "$(dirname "$0")/spill_crc_probe.py" fixture >"$run/requests.json"
sha256sum "$exe" "$run/requests.json" "$KIT_DIR/dsv41_tree_attn.fatbin"
IFS=, read -ra rails <<<"$RDMA_DEVICES"
arms=(0 1 1 0 0 1 1 0 0 1 1 0)
for i in "${!arms[@]}"; do
  awk '/^MemAvailable:/ {ok = $2 >= 5242880} END {exit !ok}' /proc/meminfo
  scratch=$(mktemp -d "$run/spill$i.XXXXXXXX")
  printf 'leg %d rank %s ARM_CRC=%s\n' "$i" "$RANK" "${arms[i]}"
  env -u TF_DS_TREE_MVT_T1_BASE -u TF_DS_TREE_MVT_T1_DELTA \
    -u TF_DS_TREE_MVT_T2_BASE -u TF_DS_TREE_MVT_T2_DELTA -u TF_DS_MTP_CAPTURE_DIR \
    TF_DS_SPILL_ARM_CRC="${arms[i]}" TF_DS_SPILL_SLICED_CRC=1 TF_DS_SPILL_TIMING=1 \
    TF_DS_SPILL_PROFITABILITY_GATE=1 TF_DS_SPILL_URING=0 TF_DS_RDMA_CPUS=0 \
    TF_DS_TREE_SPEC=1 TF_DS_TREE_TEMP_ONLY=1 TF_DS_TREE_MAX_STREAMS=2 \
    TF_DS_TREE_TAU=0.15 TF_DS_TREE_MAX_DRAFT=8 TF_DS_TREE_MAX_BRANCH=3 \
    TF_DS_TREE_MVT=1 TF_DS_TREE_MVT_COSTS=3130 TF_DS_TREE_MVT_ADAPTIVE=0 \
    TF_DS_TREE_MVT_DEPTH=0 TF_DS_TREE_PATH_SAMPLE=1 TF_DS_TREE_FATBIN="$KIT_DIR/dsv41_tree_attn.fatbin" \
    TF_DS_TREE_MVT_KEYED=1 TF_DS_LOOP_THINK_ONLY=1 TF_DS_LOOP_MIN_THINK_TOKENS=1024 \
    TF_DS_THINK_BUDGET_GUARD=1 TF_DS_THINK_RESERVE_FRAC_BPS=500 TF_DS_LOOP_THINK_ESCAPE=1 \
    TF_DS_GRAPH_CAP=384 TF_DS_SAMPLED_CAL=0 TF_DS_DRAFT_TEMP_SCALE=1 TF_DS_MARKOV_TOPK=0 \
    TF_DS_HYBRID_SPARK=0 TF_DS_PF_TBO=0 TF_DS_PF_GATHER_FP16=1 TF_DS_IDX_SPLIT_BALANCED=1 \
    TF_DS_TFQ3_SHARED_JOIN=1 TF_DS_TFQ3_LAYERS=0-19,23-39 TF_DS_TFQ3_PF_SHARED_OVERLAP=1 \
    TF_DS_PREFILL_INTERLEAVE_CHUNK=352 \
    "$exe" "$MODEL_DIR" "$CACHE_DIR" "$RANK" 2 "$MASTER_IP" "$PORT" "$KIT_DIR" \
    --requests "$run/requests.json" --parallel 1 --streams 4 --pool "$POOL" --drafts 1 \
    --graphs 1 --graph-cap 384 --engram "$ENGRAM_DIR" --token-map "$TOKEN_MAP" \
    --rdma "$RDMA_DEVICES" --logits-sha 1 --decode-logits-sha 1 \
    --spill-dir "$scratch" --spill-gib 128 --spill-min-free-gib 50 \
    --spill-staging-mib 128 --spill-min-tokens "${TF_DS_SPILL_MIN_TOKENS:-8192}" \
    --prompt-cache-gib 8 >"$run/leg$i.$RANK.jsonl" 2>"$run/leg$i.$RANK.err"
  for rail in "${!rails[@]}"; do
    grep -Fq "RDMA rank $RANK peer $((1 - RANK)) rail $rail:" "$run/leg$i.$RANK.err" || {
      printf 'Missing RDMA connection for rail %s in leg %s\n' "$rail" "$i" >&2
      exit 1
    }
  done
done
