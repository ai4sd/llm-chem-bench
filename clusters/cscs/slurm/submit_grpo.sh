#!/bin/bash
# GRPO post-training (stages 3 and 4). Submit from the repository root:
#
#   sbatch -A <account> --nodes=4 --partition=normal --job-name=stage3 \
#       clusters/cscs/slurm/submit_grpo.sh -c configs/stage3_grpo_chem.yaml
#
# On timeout or failure the job requeues itself (up to MAX_RESTARTS) and the
# trainer resumes from the last checkpoint in `output_dir`.
#
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

CONTAINER_ENV="${CONTAINER_ENV:-granitechem}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR}}"

MAX_RESTARTS=${MAX_RESTARTS:-5}
RESTART_COUNT=${SLURM_RESTART_COUNT:-0}
echo "[resubmit] attempt $((RESTART_COUNT + 1)) (max ${MAX_RESTARTS})"

requeue_job() {
  local reason="$1"
  if [ "${RESTART_COUNT}" -ge "${MAX_RESTARTS}" ]; then
    echo "[resubmit] ${reason}: reached MAX_RESTARTS=${MAX_RESTARTS}, not requeueing."
    return 1
  fi
  echo "[resubmit] ${reason}: requeueing job ${SLURM_JOB_ID} ($((RESTART_COUNT + 1))/${MAX_RESTARTS})."
  scontrol requeue "${SLURM_JOB_ID}"
}

on_timeout() {
  echo "[resubmit] $(date): approaching wall-time limit; attempting requeue."
  requeue_job "TIMEOUT" || echo "[resubmit] not requeued; job will end."
  [ -n "${SRUN_PID:-}" ] && kill -TERM "${SRUN_PID}" 2>/dev/null
  exit 0
}
trap on_timeout USR1

while getopts c: flag; do
  case "${flag}" in
    c) CONFIG_PATH=${OPTARG} ;;
    *) echo "Usage: $0 -c <config.yaml>" ; exit 1 ;;
  esac
done
: "${CONFIG_PATH:?-c <config.yaml> is required}"

OUTPUT_FOLDER=$(python3 -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG_PATH")
mkdir -p "$OUTPUT_FOLDER"
exec > >(tee "$OUTPUT_FOLDER/${SLURM_JOB_ID}.out") 2> >(tee "$OUTPUT_FOLDER/${SLURM_JOB_ID}.err" >&2)
cp "$CONFIG_PATH" "$OUTPUT_FOLDER"

# Backgrounded so the USR1 trap can fire while srun is running.
srun --environment="${CONTAINER_ENV}" \
    bash "${REPO_DIR}/clusters/cscs/slurm/worker_grpo.sh" "$CONFIG_PATH" &
SRUN_PID=$!
wait "${SRUN_PID}"
EXIT_CODE=$?
echo "[resubmit] srun exited with code ${EXIT_CODE}."
if [ "${EXIT_CODE}" -ne 0 ]; then
  requeue_job "FAILURE (exit ${EXIT_CODE})" && sleep 5
fi
exit "${EXIT_CODE}"
