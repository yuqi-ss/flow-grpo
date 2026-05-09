#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/single_node/grpo_hy_motion.sh
#   GPUS=8 CONFIG_NAME=hymotion_smoothness_8gpu bash scripts/single_node/grpo_hy_motion.sh
#   CONFIG_NAME=hymotion_smoothness_1gpu GPUS=1 bash scripts/single_node/grpo_hy_motion.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HYMOTION_REPO="${HYMOTION_REPO:-/home/yuqi/motion_generation/code/hy_motion}"
HYMOTION_PARENT="$(dirname "${HYMOTION_REPO}")"

# Activate conda env regardless of caller's shell state
CONDA_ENV="${CONDA_ENV:-flow_grpo}"
CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || echo /opt/miniconda3)}"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

# WoodenMesh in hy_motion uses a hardcoded relative path
# ("scripts/gradio/static/assets/dump_wooden"), so we must launch from
# HYMOTION_REPO. All flow_grpo paths below are absolute to compensate.
cd "${HYMOTION_REPO}"
export PYTHONPATH="${HYMOTION_PARENT}:${HYMOTION_REPO}:${REPO_ROOT}:${PYTHONPATH:-}"

# Silence the noisy "tokenizers got forked" warning (harmless).
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

GPUS="${GPUS:-4}"
CONFIG_NAME="${CONFIG_NAME:-hymotion_smoothness_4gpu}"
MASTER_PORT="${MASTER_PORT:-29503}"

# ----- W&B configuration -----
# Default to online; requires a one-time `wandb login <key>` on this machine.
# Override with `WANDB_MODE=offline` (no upload) or `WANDB_MODE=disabled`.
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-flow_grpo_hymotion}"
# Default to personal namespace; override to push runs to a team/org.
export WANDB_ENTITY="${WANDB_ENTITY:-yuqi_wang-personal}"
# Run name; defaults to "<config>_<timestamp>". Override with WANDB_RUN_NAME.
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-${CONFIG_NAME}_$(date +%Y%m%d_%H%M%S)}"
export WANDB_NAME="${WANDB_RUN_NAME}"

accelerate launch \
  --config_file "${REPO_ROOT}/scripts/accelerate_configs/multi_gpu.yaml" \
  --num_processes "${GPUS}" \
  --main_process_port "${MASTER_PORT}" \
  "${REPO_ROOT}/scripts/train_hy_motion.py" \
  --config "${REPO_ROOT}/config/grpo.py:${CONFIG_NAME}"
