#!/bin/bash
# Per-node worker for submit_fwd_proxy.sh. Hyper-parameters are the ones the
# published 15M/60M proxies were trained with.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

ARCH_CONFIG="${1:?usage: worker_fwd_proxy.sh <arch_config.json> <train.parquet> <output_dir>}"
DATA_PATH="${2:?missing train.parquet}"
OUTPUT_FOLDER="${3:?missing output_dir}"

torchrun --nnodes="${SLURM_NNODES}" \
         --nproc-per-node="${GPUS_PER_NODE}" \
         --node-rank="${SLURM_NODEID}" \
         --rdzv_id="${SLURM_JOB_ID}" \
         --rdzv_backend=c10d \
         --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
         scripts/train_forward_proxy.py \
             --model_config "${ARCH_CONFIG}" \
             --data_path "${DATA_PATH}" \
             --output_dir "${OUTPUT_FOLDER}" \
             --batch_size 256 \
             --eval_batch_size 256 \
             --learning_rate 2.5e-4 \
             --warmup_steps 32 \
             --epochs 50 \
             --early_stopping_patience 20 \
             --max_input_length 256 \
             --max_target_length 256 \
             --fp16
