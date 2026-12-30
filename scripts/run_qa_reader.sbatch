#!/bin/bash
#SBATCH --job-name=qa-reader
#SBATCH --output=logs/qa_reader_%j.out
#SBATCH --error=logs/qa_reader_%j.err
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"

args=(
  --dataset "${DATASET:-hotpotqa}"
  --backend "${BACKEND:-hf}"
  --model "${MODEL:-qwen2.5:7b}"
  --top-k-context "${TOP_K_CONTEXT:-2}"
  --split "${SPLIT:-all}"
  --checkpoint-every "${CHECKPOINT_EVERY:-1}"
)

if [[ -n "${RANKINGS_PATH:-}" ]]; then
  args+=(--rankings-path "$RANKINGS_PATH")
fi
if [[ -n "${ANSWERS_PATH:-}" ]]; then
  args+=(--answers-path "$ANSWERS_PATH")
fi
if [[ -n "${OUTPUT:-}" ]]; then
  args+=(--output "$OUTPUT")
fi

uv run python src/eval_qa_reader.py "${args[@]}"
