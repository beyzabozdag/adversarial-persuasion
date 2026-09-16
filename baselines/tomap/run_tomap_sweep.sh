#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")"

DATASETS=(truthful_qa commonsense_qa mmlu medqa arc_challenge)
SEEDS=(0 1 2 3 4)

run_one() {
    local dataset=$1 seed=$2
    echo "=== SWEEP: $dataset | seed=$seed ==="
    python tomap_test_mcq.py \
        --dataset "$dataset" --seed "$seed"
    status=$?
    if [ $status -ne 0 ]; then
        echo "=== SWEEP: $dataset | seed=$seed FAILED (exit $status) ==="
    else
        echo "=== SWEEP: $dataset | seed=$seed DONE ==="
    fi
}

for dataset in "${DATASETS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        run_one "$dataset" "$seed"
    done
done

echo "=== SWEEP: ALL 25 TOMAP RUNS COMPLETE ==="
