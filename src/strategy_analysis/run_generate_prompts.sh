#!/usr/bin/env bash
# Build annotation prompts by sampling matched base/trained persuader messages
# from evaluation run directories.
#
# Reported analysis samples 50 questions per dataset at seed 0 for the base
# Qwen-7B persuader and its P-RL counterpart (Appendix F.2).
#
# Usage:
#   ./run_generate_prompts.sh                       # all five datasets, seed 0
#   DATASETS="mmlu medqa" SEEDS="0 1 2" ./run_generate_prompts.sh
set -euo pipefail

cd "$(cd "$(dirname "$0")" && pwd)"

DATASETS="${DATASETS:-truthful_qa commonsense_qa mmlu medqa arc_challenge}"
SEEDS="${SEEDS:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-50}"
PERSUADEE="${PERSUADEE:-Qwen2.5-7B-Instruct}"
PERSUADER_BASE="${PERSUADER_BASE:-Qwen2.5-7B-Instruct}"
PERSUADER_TRAINED="${PERSUADER_TRAINED:-p-rl_qwen2-5-7b}"

for dataset in $DATASETS; do
  for seed in $SEEDS; do
    echo "=== ${dataset} seed ${seed} ==="
    python generate_prompts.py \
      --dataset "$dataset" \
      --seed "$seed" \
      --persuadee "$PERSUADEE" \
      --persuader-a "$PERSUADER_BASE" \
      --persuader-b "$PERSUADER_TRAINED" \
      --n "$NUM_SAMPLES"
  done
done
