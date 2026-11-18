#!/bin/bash
# Per-node worker for submit_sft.sh. Runs scripts/train_sft.py under torchrun.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

CONFIG_PATH="${1:?usage: worker_sft.sh <config.yaml>}"

torchrun --nnodes="${SLURM_NNODES}" \
         --nproc-per-node="${GPUS_PER_NODE}" \
         --node-rank="${SLURM_NODEID}" \
         --rdzv_id="${SLURM_JOB_ID}" \
         --rdzv_backend=c10d \
         --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
         scripts/train_sft.py "${CONFIG_PATH}"
