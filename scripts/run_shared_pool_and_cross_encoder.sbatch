#!/bin/bash
#SBATCH --job-name=shared-pool-cross-encoder
#SBATCH --output=logs/shared_pool_cross_encoder_%j.out
#SBATCH --error=logs/shared_pool_cross_encoder_%j.err
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"

args=(
  --dataset "${DATASET:-hotpotqa}"
  --pool-mode "${POOL_MODE:-shared}"
  --reranker-model "${RERANKER_MODEL:-BAAI/bge-reranker-large}"
  --top-k "${TOP_K:-50}"
  --device "${DEVICE:-cuda}"
)

if [[ -n "${SAVE_RANKINGS:-}" && "${SAVE_RANKINGS}" != "0" && "${SAVE_RANKINGS,,}" != "false" ]]; then
  args+=(--save-rankings)
fi

uv run python src/eval_shared_pool_and_cross_encoder.py "${args[@]}"
