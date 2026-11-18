#!/bin/bash
# Train the BiMCA protein-ligand affinity oracle used as the molecular-design
# reward. Submit from the repository root:
#
#   sbatch -A <account> --nodes=1 --partition=normal --job-name=bimca \
#       clusters/cscs/slurm/submit_bimca.sh -n bimca_20M_long \
#           -o /path/to/output -d /path/to/bimca_reward_model \
#           -a configs/oracles/bimca_20M.json
#
# The data folder must contain (see data/DATA.md):
#   train_with_negative.csv  training pairs incl. sampled negatives
#   dev.csv, test.csv        validation and test pairs
#   targets.smi, ligands.smi protein and ligand sequence pools
#   tokenizer/              SMILES tokenizer directory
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
ARCH_CONFIG="configs/oracles/bimca_20M.json"

while getopts n:o:d:a: flag; do
  case "${flag}" in
    n) MODEL_NAME=${OPTARG} ;;
    o) OUTPUT_FOLDER=${OPTARG} ;;
    d) DATA_FOLDER=${OPTARG} ;;
    a) ARCH_CONFIG=${OPTARG} ;;
    *) echo "Usage: $0 -n <run_name> -o <output_dir> -d <data_dir> [-a arch_config.json]" ; exit 1 ;;
  esac
done
: "${MODEL_NAME:?-n <run_name> is required}"
: "${OUTPUT_FOLDER:?-o <output_dir> is required}"
: "${DATA_FOLDER:?-d <data_dir> is required}"

mkdir -p "$OUTPUT_FOLDER"
exec > >(tee "$OUTPUT_FOLDER/${SLURM_JOB_ID}.out") 2> >(tee "$OUTPUT_FOLDER/${SLURM_JOB_ID}.err" >&2)

srun --environment="${CONTAINER_ENV}" \
    bash "${REPO_DIR}/clusters/cscs/slurm/worker_bimca.sh" \
        "$MODEL_NAME" "$OUTPUT_FOLDER" "$DATA_FOLDER" "$ARCH_CONFIG"
