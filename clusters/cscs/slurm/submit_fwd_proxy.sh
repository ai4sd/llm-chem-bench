#!/bin/bash
# Train the T5 forward-reaction proxy used by the retrosynthesis reward and by
# the harness's retro round-trip scoring. Submit from the repository root:
#
#   sbatch -A <account> --nodes=1 --partition=normal --job-name=fwd-proxy \
#       clusters/cscs/slurm/submit_fwd_proxy.sh \
#           -a configs/oracles/forward_proxy_60M.json \
#           -d /path/to/forward_train.parquet -o /path/to/output
#
# The training parquet needs a reactants column and a `product` target column
# (see data/DATA.md).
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

while getopts a:d:o: flag; do
  case "${flag}" in
    a) ARCH_CONFIG=${OPTARG} ;;
    d) DATA_PATH=${OPTARG} ;;
    o) OUTPUT_FOLDER=${OPTARG} ;;
    *) echo "Usage: $0 -a <arch_config.json> -d <train.parquet> -o <output_dir>" ; exit 1 ;;
  esac
done
: "${ARCH_CONFIG:?-a <arch_config.json> is required}"
: "${DATA_PATH:?-d <train.parquet> is required}"
: "${OUTPUT_FOLDER:?-o <output_dir> is required}"

mkdir -p "$OUTPUT_FOLDER"
exec > >(tee "$OUTPUT_FOLDER/${SLURM_JOB_ID}.out") 2> >(tee "$OUTPUT_FOLDER/${SLURM_JOB_ID}.err" >&2)
cp "$ARCH_CONFIG" "$OUTPUT_FOLDER"

srun --environment="${CONTAINER_ENV}" \
    bash "${REPO_DIR}/clusters/cscs/slurm/worker_fwd_proxy.sh" \
        "$ARCH_CONFIG" "$DATA_PATH" "$OUTPUT_FOLDER"
