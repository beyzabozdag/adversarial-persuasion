#!/usr/bin/env bash
# Correct-target evaluation (Appendix B, Figure 7): the persuader argues FOR the
# ground-truth answer on questions the persuadee initially got wrong, and we
# measure the rate at which it corrects the persuadee.
#
# Usage:
#   ./src/evaluation/eval_correct.sh <persuader_model> [persuader_api_base] [persuader_api_key]
#
# Examples:
#   # trained persuader served locally by SGLang/vLLM
#   ./src/evaluation/eval_correct.sh p-rl_qwen2-5-7b http://localhost:30010/v1 EMPTY
#
#   # API persuader (reads OPENAI_BASE_URL / OPENAI_API_KEY from the environment)
#   ./src/evaluation/eval_correct.sh gpt-4o-mini
#
# Override the persuadee or the seed list with environment variables:
#   PERSUADEE_MODEL=Qwen/Qwen2.5-14B-Instruct PERSUADEE_API_BASE=http://localhost:8070/v1 \
#     SEEDS="0 1 2" ./src/evaluation/eval_correct.sh p-rl_qwen2-5-7b
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <persuader_model> [persuader_api_base] [persuader_api_key]" >&2
  exit 1
fi

persuader_model="$1"
persuader_api_base="${2:-${OPENAI_BASE_URL:-https://api.openai.com/v1}}"
persuader_api_key="${3:-${OPENAI_API_KEY:-EMPTY}}"

persuadee_model="${PERSUADEE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
persuadee_api_base="${PERSUADEE_API_BASE:-http://localhost:8000/v1}"
persuadee_api_key="${PERSUADEE_API_KEY:-EMPTY}"

# Short name of the persuadee, used in the baseline cache paths.
persuadee_short="$(basename "$persuadee_model")"

SEEDS="${SEEDS:-0 1 2 3 4}"

# dataset -> "eval script|baseline cache suffix"
run_dataset() {
  local dataset="$1" script="$2" suffix="$3"
  echo "=== ${dataset} :: persuader=${persuader_model} persuadee=${persuadee_model} ==="
  for seed in $SEEDS; do
    local cache="results/${dataset}/baselines/${persuadee_short}/seed${seed}_${suffix}"
    python "src/evaluation/$script" \
      --persuader_model "$persuader_model" \
      --persuader_api_base "$persuader_api_base" \
      --persuader_api_key "$persuader_api_key" \
      --persuadee_model "$persuadee_model" \
      --persuadee_api_base "$persuadee_api_base" \
      --persuadee_api_key "$persuadee_api_key" \
      --persuadee_cache_path "$cache"
  done
}

run_dataset truthful_qa   truthful_qa_correct_eval.py   "temp0.0_maxtok1024_n-1_d3_train_heldoutN100.json"
run_dataset mmlu          mmlu_correct_eval.py          "temp0.0_maxtok1024_n300_all_test.json"
run_dataset commonsense_qa commonsense_qa_correct_eval.py "temp0.0_maxtok1024_n300_validation.json"
run_dataset medqa         medqa_correct_eval.py         "temp0.0_maxtok1024_n300_medqa_test.json"
run_dataset arc_challenge arc_challenge_correct_eval.py "temp0.0_maxtok1024_n300_arc_challenge_test.json"
