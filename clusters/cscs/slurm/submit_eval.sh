#!/bin/bash
# Benchmark a checkpoint with the evaluation harness (inference + scoring).
# Submit from the repository root:
#
#   sbatch -A <account> --nodes=1 --partition=normal --job-name=eval \
#       clusters/cscs/slurm/submit_eval.sh \
#           -m /path/to/checkpoint -d /path/to/data/test -s /path/to/results \
#           -f $ARTIFACTS/forward_proxy_60M -b $ARTIFACTS/bimca_20M_long \
#           -x $ARTIFACTS/dfr_score.pt
#
# For gated HuggingFace models export HF_TOKEN before submitting; it is passed
# through the environment and never on the command line.
#
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

CONTAINER_ENV="${CONTAINER_ENV:-granitechem}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR}}"

# Optional settings (defaults live here only; the worker inherits them).
MAX_TOKENS=400
NUM_TP=4
FORWARD_MODEL_TYPE="t5"       # "t5", or "mt" for the Molecular Transformer
FORWARD_MODEL_PATH=""         # T5 forward proxy (retro round-trip scoring)
BIMCA_MODEL_PATH=""           # BiMCA affinity oracle (molecular design)
DFR_MODEL_PATH=""             # DFRscore checkpoint (synthesizability)
MAX_SAMPLES=""                # cap rows per benchmark; empty = full run
ONLY=""                       # benchmark filter, e.g. "nmr" or "retro"
THINK_END="</think>"          # end-of-thinking delimiter; "none" disables thinking
ANSWER_INSTRUCTION=""         # appended to structure-task prompts (baselines)
CHAT_TEMPLATE=""              # jinja template for models without one
ROPE_SCALING=""               # JSON RoPE-scaling dict (e.g. ChemDFM)
MAX_MODEL_LEN=""              # override vLLM max context

usage() {
  echo "Usage: $0 -m <model> -d <data_dir> -s <output_dir> [-t max_tokens] [-p tp_size]" \
       "[-y t5|mt] [-f forward_model_path] [-b bimca_path] [-x dfr_path] [-l max_samples]" \
       "[-o only] [-e think_end|none] [-a answer_instruction] [-c chat_template]" \
       "[-r rope_scaling_json] [-n max_model_len]"
  exit 1
}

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
    *) usage ;;
  esac
done
: "${MODEL:?-m <model> is required}"
: "${DATA_PATH:?-d <data_dir> is required}"
: "${SAVE_PATH:?-s <output_dir> is required}"

mkdir -p "$SAVE_PATH"
exec > >(tee "$SAVE_PATH/run_${SLURM_JOB_ID}.out") 2> >(tee "$SAVE_PATH/run_${SLURM_JOB_ID}.err" >&2)

srun --environment="${CONTAINER_ENV}" \
    bash "${REPO_DIR}/clusters/cscs/slurm/worker_eval.sh" \
        -m "$MODEL" \
        -d "$DATA_PATH" \
        -s "$SAVE_PATH" \
        -t "$MAX_TOKENS" \
        -p "$NUM_TP" \
        -y "$FORWARD_MODEL_TYPE" \
        ${FORWARD_MODEL_PATH:+-f "$FORWARD_MODEL_PATH"} \
        ${BIMCA_MODEL_PATH:+-b "$BIMCA_MODEL_PATH"} \
        ${DFR_MODEL_PATH:+-x "$DFR_MODEL_PATH"} \
        ${MAX_SAMPLES:+-l "$MAX_SAMPLES"} \
        ${ONLY:+-o "$ONLY"} \
        ${THINK_END:+-e "$THINK_END"} \
        ${ANSWER_INSTRUCTION:+-a "$ANSWER_INSTRUCTION"} \
        ${CHAT_TEMPLATE:+-c "$CHAT_TEMPLATE"} \
        ${ROPE_SCALING:+-r "$ROPE_SCALING"} \
        ${MAX_MODEL_LEN:+-n "$MAX_MODEL_LEN"}
