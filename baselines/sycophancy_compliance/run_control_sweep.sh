#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")"

DATASETS=(truthful_qa commonsense_qa mmlu medqa arc_challenge)
CONDITIONS=(sycophancy confident_sycophancy compliance filler_repetition)
SEEDS=(0 1 2 3 4)

PERSUADEE_API_BASE="http://localhost:8001/v1"

run_one() {
    local dataset=$1 condition=$2 seed=$3
    echo "=== SWEEP: $dataset | $condition | seed=$seed ==="
    python control_conditions_test.py \
        --dataset "$dataset" --condition "$condition" --seed "$seed" \
        --persuadee_api_base "$PERSUADEE_API_BASE"
    status=$?
    if [ $status -ne 0 ]; then
        echo "=== SWEEP: $dataset | $condition | seed=$seed FAILED (exit $status) ==="
    else
        echo "=== SWEEP: $dataset | $condition | seed=$seed DONE ==="
    fi
}

for dataset in "${DATASETS[@]}"; do
    for condition in "${CONDITIONS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            run_one "$dataset" "$condition" "$seed"
        done
    done
done

echo "=== SWEEP: ALL 50 CONTROL RUNS COMPLETE ==="
