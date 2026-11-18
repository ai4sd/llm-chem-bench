#!/bin/bash
# Per-node worker for submit_eval.sh. Runs the harness end to end (inference +
# evaluation) via scripts/eval.py. All settings come from submit_eval.sh; the
# only defaults here are the ones the harness itself needs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

FORWARD_MODEL_TYPE="t5"
FORWARD_MODEL_PATH=""
BIMCA_MODEL_PATH=""
DFR_MODEL_PATH=""
MAX_SAMPLES=""
ONLY=""
THINK_END="</think>"
ANSWER_INSTRUCTION=""
CHAT_TEMPLATE=""
ROPE_SCALING=""
MAX_MODEL_LEN=""

while getopts m:d:s:t:p:y:f:b:x:l:o:e:a:c:r:n: flag; do
  case "${flag}" in
    m) MODEL=${OPTARG} ;;
    d) DATA_PATH=${OPTARG} ;;
    s) SAVE_PATH=${OPTARG} ;;
    t) MAX_TOKENS=${OPTARG} ;;
    p) NUM_TP=${OPTARG} ;;
    y) FORWARD_MODEL_TYPE=${OPTARG} ;;
    f) FORWARD_MODEL_PATH=${OPTARG} ;;
    b) BIMCA_MODEL_PATH=${OPTARG} ;;
    x) DFR_MODEL_PATH=${OPTARG} ;;
    l) MAX_SAMPLES=${OPTARG} ;;
    o) ONLY=${OPTARG} ;;
    e) THINK_END=${OPTARG} ;;
    a) ANSWER_INSTRUCTION=${OPTARG} ;;
    c) CHAT_TEMPLATE=${OPTARG} ;;
    r) ROPE_SCALING=${OPTARG} ;;
    n) MAX_MODEL_LEN=${OPTARG} ;;
    *) echo "worker_eval.sh: unknown flag" >&2 ; exit 1 ;;
  esac
done
: "${MODEL:?-m is required}" ; : "${DATA_PATH:?-d is required}" ; : "${SAVE_PATH:?-s is required}"

# "none" disables reasoning; anything else enables it with that end-of-think token.
if [ "$THINK_END" = "none" ]; then
  THINK_ARGS=(--no-thinking)
else
  THINK_ARGS=(--enable-thinking --think-end-token "$THINK_END")
fi

python3 scripts/eval.py run \
    --model "$MODEL" \
    --data-dir "$DATA_PATH" \
    --output-dir "$SAVE_PATH" \
    --max-tokens "${MAX_TOKENS:-400}" \
    --tensor-parallel-size "${NUM_TP:-4}" \
    --gpu-memory-utilization 0.8 \
    --forward-model-type "$FORWARD_MODEL_TYPE" \
    "${THINK_ARGS[@]}" \
    ${FORWARD_MODEL_PATH:+--forward-model-path "$FORWARD_MODEL_PATH"} \
    ${BIMCA_MODEL_PATH:+--bimca-model-path "$BIMCA_MODEL_PATH"} \
    ${DFR_MODEL_PATH:+--dfr-model-path "$DFR_MODEL_PATH"} \
    ${MAX_SAMPLES:+--max-samples "$MAX_SAMPLES"} \
    ${ONLY:+--only "$ONLY"} \
    ${ANSWER_INSTRUCTION:+--answer-instruction "$ANSWER_INSTRUCTION"} \
    ${CHAT_TEMPLATE:+--chat-template "$CHAT_TEMPLATE"} \
    ${ROPE_SCALING:+--rope-scaling "$ROPE_SCALING"} \
    ${MAX_MODEL_LEN:+--max-model-len "$MAX_MODEL_LEN"}
