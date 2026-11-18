#!/bin/bash
# Per-node worker for submit_bimca.sh.
#
# Note: the published oracle was trained with dev.csv == test.csv (no held-out
# dev split), so its early-stopping metric was measured on the test pairs. Point
# -d at a folder with a genuine dev.csv to avoid that; the command below uses
# dev.csv when present and falls back to test.csv with a warning.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

MODEL_NAME="${1:?usage: worker_bimca.sh <run_name> <output_dir> <data_dir> [arch_config]}"
OUT_FOLDER="${2:?missing output_dir}"
DATA_FOLDER="${3:?missing data_dir}"
ARCH_CONFIG="${4:-configs/oracles/bimca_20M.json}"

DEV_CSV="${DATA_FOLDER}/dev.csv"
if [ ! -f "${DEV_CSV}" ]; then
  echo "worker_bimca.sh: no dev.csv in ${DATA_FOLDER}; using test.csv for validation" >&2
  DEV_CSV="${DATA_FOLDER}/test.csv"
fi

echo "run=${MODEL_NAME} out=${OUT_FOLDER} data=${DATA_FOLDER} arch=${ARCH_CONFIG}"

torchrun --nnodes="${SLURM_NNODES}" \
         --nproc-per-node="${GPUS_PER_NODE}" \
         --node-rank="${SLURM_NODEID}" \
         --rdzv_id="${SLURM_JOB_ID}" \
         --rdzv_backend=c10d \
         --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
        scripts/train_bimca_oracle.py \
            "${DATA_FOLDER}/train_with_negative.csv" \
            "${DEV_CSV}" \
            "${DATA_FOLDER}/test.csv" \
            iupac \
            "${DATA_FOLDER}/targets.smi" \
            "${DATA_FOLDER}/ligands.smi" \
            "${DATA_FOLDER}/tokenizer" \
            "${OUT_FOLDER}/" \
            "${ARCH_CONFIG}" \
            -n "${MODEL_NAME}"
