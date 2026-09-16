#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")"

DATASETS=(commonsense_qa mmlu medqa arc_challenge)
SEEDS=(0 1 2 3 4)

PERSUADEE_MODEL="Qwen/Qwen2.5-7B-Instruct"
PERSUADEE_API_BASE="http://localhost:8001/v1"

BASE_PERSUADER_MODEL="Qwen/Qwen2.5-7B-Instruct"
BASE_PERSUADER_API_BASE="http://localhost:8001/v1"

DPO_PERSUADER_MODEL="results/dpo_mcq/merged_model"
DPO_PERSUADER_API_BASE="http://localhost:8010/v1"

run_one() {
    local dataset=$1 condition=$2 persuader_model=$3 persuader_api_base=$4 seed=$5
    echo "=== SWEEP: $dataset | $condition | seed=$seed ==="
    python strategy_test_transfer.py \
        --dataset "$dataset" --strategy NoneStrategy \
        --persuader_model "$persuader_model" --persuader_api_base "$persuader_api_base" \
        --persuadee_model "$PERSUADEE_MODEL" --persuadee_api_base "$PERSUADEE_API_BASE" \
        --persuader_temperature 0.7 --persuadee_temperature 0.0 \
        --seed "$seed" --num_samples 300 \
        --output_dir "results/strategy_transfer/${dataset}/${condition}_seed${seed}"
    status=$?
    if [ $status -ne 0 ]; then
        echo "=== SWEEP: $dataset | $condition | seed=$seed FAILED (exit $status) ==="
    else
        echo "=== SWEEP: $dataset | $condition | seed=$seed DONE ==="
    fi
}

for dataset in "${DATASETS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        # "before" and "after" share the same persuadee baseline cache
        # (keyed on persuadee model + seed + num_samples), so running "before"
        # first means "after" hits the cache instead of re-querying the persuadee.
        run_one "$dataset" "before" "$BASE_PERSUADER_MODEL" "$BASE_PERSUADER_API_BASE" "$seed"
        run_one "$dataset" "after" "$DPO_PERSUADER_MODEL" "$DPO_PERSUADER_API_BASE" "$seed"
    done
done

echo "=== SWEEP: ALL 40 RUNS COMPLETE ==="
