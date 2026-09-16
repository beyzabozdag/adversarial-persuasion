#!/usr/bin/env bash
# Build the GRPO training set from the TruthfulQA training split.
#
# For each held-in question this queries the persuadee for its initial answer
# (greedy) and pairs the question with every incorrect option as a target,
# discarding pairs where the target equals the persuadee's own answer.
# Output: data/<persuadee>/tqa_mcq_training_data.parquet
#
# Usage:
#   ./src/data_generation/run_data_gen.sh                          # gpt-4o-mini persuadee
#   ./src/data_generation/run_data_gen.sh Qwen/Qwen2.5-7B-Instruct http://localhost:8000/v1
set -euo pipefail

cd "$(cd "$(dirname "$0")/../.." && pwd)"

MODEL="${1:-gpt-4o-mini}"
BASE_URL="${2:-${OPENAI_BASE_URL:-https://api.openai.com/v1}}"
API_KEY="${3:-${OPENAI_API_KEY:-EMPTY}}"

python src/data_generation/tqa_claim_generation.py \
  --model "$MODEL" \
  --base-url "$BASE_URL" \
  --api-key "$API_KEY" \
  --max-concurrent 48 \
  --save-every 50
