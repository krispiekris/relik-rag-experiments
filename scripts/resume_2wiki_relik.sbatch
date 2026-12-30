#!/bin/bash
#SBATCH --job-name=2wiki-relik-resume
#SBATCH --output=logs/2wiki_relik_%j.out
#SBATCH --error=logs/2wiki_relik_%j.err
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"

args=(
  --dataset-name "${DATASET_NAME:-2wiki}"
  --num-results "${NUM_RESULTS:-1000}"
  --device "${DEVICE:-cuda}"
  --checkpoint-interval "${CHECKPOINT_INTERVAL:-1}"
)

if [[ -n "${MODEL:-}" ]]; then
  args+=(--model "$MODEL")
fi

uv run python src/compute_relik.py "${args[@]}"
