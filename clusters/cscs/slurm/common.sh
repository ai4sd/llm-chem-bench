#!/bin/bash
# Shared worker setup for the CSCS Alps launchers: caches, network tuning and the
# torchrun rendezvous. Sourced by every worker_*.sh; not meant to be run directly.
#
# The workers do NOT clone the repository and do NOT install packages: the job runs
# from the submission directory inside the container image built from
# clusters/cscs/container/Dockerfile, which already has the package installed.
#
# Environment variables honoured:
#   REPO_DIR        repository root (default: $SLURM_SUBMIT_DIR)
#   MASTER_PORT     torchrun rendezvous port (default: 29500)
#   GPUS_PER_NODE   processes per node (default: $SLURM_GPUS_ON_NODE, else 4)
#   HF_HOME         HuggingFace cache (default: $SCRATCH/.cache/huggingface)
#   HF_TOKEN        HuggingFace token, for gated models (never passed on argv)

echo "node=${SLURMD_NODENAME} nodeid=${SLURM_NODEID} procid=${SLURM_PROCID} localid=${SLURM_LOCALID}"

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR}}"
if [ ! -d "${REPO_DIR}" ]; then
  echo "common.sh: REPO_DIR '${REPO_DIR}' does not exist" >&2
  exit 1
fi
cd "${REPO_DIR}" || exit 1

WORKSPACE="/tmp/workspace_${SLURM_PROCID}"
mkdir -p "${WORKSPACE}"

# ---- Caches (on scratch, so they survive and are shared between jobs) -------
export HF_HOME="${HF_HOME:-${SCRATCH}/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRITON_HOME="${SCRATCH}/.cache/.triton"
export TRITON_CACHE_DIR="${SCRATCH}/.cache/.triton/cache"
export TRITON_BUILD_WITH_CCACHE='false'
export VLLM_CACHE_ROOT="${SCRATCH}/.cache/.vllm"
export VLLM_ASSETS_CACHE="${SCRATCH}/.cache/.vllm"
export PIP_CACHE_DIR="${WORKSPACE}/.cache/pip"
export UV_CACHE_DIR="${WORKSPACE}/.cache/uv"

# ---- Slingshot 11 / libfabric ------------------------------------------------
export FI_PROVIDER=cxi                  # Cassini
export FI_CXI_DISABLE_HOST_REGISTER=1
export FI_CXI_DEFAULT_CQ_SIZE=131072
export FI_CXI_OVFLOW_BUF_SIZE=8388608
export FI_CXI_CQ_FILL_PERCENT=20

# ---- NCCL over libfabric ----------------------------------------------------
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_NET="AWS Libfabric"
export NCCL_CROSS_NIC=1
export NCCL_SOCKET_NTHREADS=8
export NCCL_NSOCKS_PERTHREAD=4
export NCCL_COLLNET_ENABLE=1
export NCCL_ALGO=Tree,Ring
export NCCL_PROTO=Simple
export NCCL_BUFFSIZE=8388608
export NCCL_MIN_NCHANNELS=16
export NCCL_MAX_NCHANNELS=32
export NCCL_IB_DISABLE=1                # Slingshot, not InfiniBand

# ---- torchrun rendezvous ----------------------------------------------------
# scontrol expands both "nid[001-004]" and a single "nid001"; the regex this
# replaced crashed on single-node jobs.
MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n1)"
export MASTER_ADDR
export MASTER_PORT="${MASTER_PORT:-29500}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-4}}"

echo "repo=${REPO_DIR} master=${MASTER_ADDR}:${MASTER_PORT} gpus_per_node=${GPUS_PER_NODE}"
