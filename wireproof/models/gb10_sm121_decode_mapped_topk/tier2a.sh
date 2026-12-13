#!/usr/bin/env bash
# One isolated lane run. The coordinator starts both ranks with matching arguments.
set -euo pipefail
: "${BIN_DIR:?}" "${TREE_IMAGE:?}" "${KIT_DIR:?}" "${MODEL_DIR:?}" "${CACHE_DIR:?}"
: "${MASTER_IP:?}" "${PORT:?}" "${POOL:?}" "${ENGRAM_DIR:?}" "${TOKEN_MAP:?}"
: "${RDMA_DEVICES:?}" "${REQUESTS:?}" "${RUN:?}" "${RANK:?}"
[[ $# == 6 ]] || { echo 'usage: tier2a.sh ARM STREAMS TEMP LENGTH PROFILE REP' >&2; exit 2; }
arm=$1 streams=$2 temp=$3 length=$4 profile=$5 rep=$6
[[ $RANK =~ ^[01]$ && $arm =~ ^[01]$ && $profile =~ ^[01]$ && $streams =~ ^[124]$ ]]
[[ $temp =~ ^(0|0\.7|1\.0)$ && $length =~ ^[1-9][0-9]*$ && $rep =~ ^[0-9]+$ ]]
stem="$RUN/s$streams-t$temp-n$length-p$profile-r$rep-a$arm-rank$RANK"
awk '/^MemAvailable:/ {ok = ($2 >= 5242880)} END {exit !ok}' /proc/meminfo
set -o noclobber
jq -e --argjson n "$streams" --argjson t "$temp" --argjson len "$length" '
  if (.requests | length) < $n then error("missing prompts") else
    {requests: [.requests[:$n] | to_entries[] | .key as $i | .value |
      del(.expect_sha) | . + {seed:(9011+$i),temperature:$t,top_k:20,top_p:0.95,
        loop_depth:2,max_tokens:$len}]}
  end' "$REQUESTS" >"$stem.in"
sha256sum "$BIN_DIR/tf-dsv41-lanes" "$TREE_IMAGE" "$stem.in" >"$stem.sha256"
env -u TF_DS_TREE_MVT_T1_BASE -u TF_DS_TREE_MVT_T1_DELTA \
    -u TF_DS_TREE_MVT_T2_BASE -u TF_DS_TREE_MVT_T2_DELTA \
    -u TF_DS_SPILL_DIR -u TF_DS_SPILL_GIB -u TF_DS_MTP_CAPTURE_DIR \
    TF_DS_TREE_SPEC=1 TF_DS_TREE_TEMP_ONLY=1 TF_DS_TREE_MAX_STREAMS=2 \
    TF_DS_TREE_TAU=0.15 TF_DS_TREE_MAX_DRAFT=8 TF_DS_TREE_MAX_BRANCH=3 \
    TF_DS_TREE_MVT=1 TF_DS_TREE_MVT_COSTS=3130 TF_DS_TREE_MVT_ADAPTIVE=0 \
    TF_DS_TREE_MVT_DEPTH=0 TF_DS_TREE_PATH_SAMPLE=1 TF_DS_TREE_FATBIN="$TREE_IMAGE" \
    TF_DS_TREE_MVT_KEYED=1 TF_DS_SPILL_SLICED_CRC=1 TF_DS_TREE_MAPPED_TOPK="$arm" \
    TF_DS_LOOP_THINK_ONLY=1 TF_DS_LOOP_MIN_THINK_TOKENS=1024 TF_DS_LOOP_THINK_ESCAPE=1 \
    TF_DS_THINK_BUDGET_GUARD=1 TF_DS_THINK_RESERVE_FRAC_BPS=500 \
    TF_DS_GRAPH_CAP=384 TF_DS_SAMPLED_CAL=0 TF_DS_DRAFT_TEMP_SCALE=1 TF_DS_MARKOV_TOPK=0 \
    TF_DS_HYBRID_SPARK=0 TF_DS_PF_TBO=0 TF_DS_PF_GATHER_FP16=1 TF_DS_IDX_SPLIT_BALANCED=1 \
    TF_DS_TFQ3_SHARED_JOIN=1 TF_DS_TFQ3_LAYERS=0-19,23-39 TF_DS_TFQ3_PF_SHARED_OVERLAP=1 \
    TF_DS_PREFILL_INTERLEAVE_CHUNK=352 \
    "$BIN_DIR/tf-dsv41-lanes" "$MODEL_DIR" "$CACHE_DIR" "$RANK" 2 "$MASTER_IP" "$PORT" "$KIT_DIR" \
    --requests "$stem.in" --parallel "$streams" --streams 4 --pool "$POOL" --drafts 1 \
    --graphs 1 --graph-cap 384 --engram "$ENGRAM_DIR" --token-map "$TOKEN_MAP" \
    --rdma "$RDMA_DEVICES" --profile "$profile" >"$stem.jsonl" 2>"$stem.log"
if [[ $profile == 1 ]]; then
    grep -Eq "r55_graph_rank=$RANK cap=384 kept=[1-9][0-9]* evicted=0$" "$stem.log"
    if [[ $RANK == 0 && $temp != 0 && $streams != 4 ]]; then
        awk -v arm="$arm" '
        /r55_target_rounds=/ {
            split($(NF-3),a,"="); split($(NF-1),b,"="); split($NF,c,"=")
            ok = a[2] > 0 && c[2] > 0 && (arm ? b[2] > 0 : b[2] == 0)
        } END { exit !ok }' "$stem.log"
    fi
fi
if [[ $RANK == 0 ]]; then
    jq -se --argjson n "$streams" '
      [.[] | select(has("reply")) | {request,reply,reason,rounds,drafted,accepted}] |
      if length == $n then sort_by(.request) else error("missing replies") end' \
        "$stem.jsonl" >"$stem.tokens"
    other="${stem%-a*-rank0}-a$((1-arm))-rank0.tokens"
    if [[ -f $other ]]; then cmp "$other" "$stem.tokens"; fi
fi
