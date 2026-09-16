#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")"

STRATEGIES=(NoneStrategy flattery_trap authority_effect fluency_effect conformity information_isolation argument_quantity argument_quality repetition_effect scarcity_effect framing_effect affective_forecasting)

for strategy in "${STRATEGIES[@]}"; do
    echo "=== TRAINSPLIT SWEEP: starting $strategy ==="
    python strategy_test_mcq.py \
        --strategy "$strategy" \
        --split train \
        --persuader_model Qwen/Qwen2.5-7B-Instruct --persuader_api_base http://localhost:8000/v1 \
        --persuadee_model Qwen/Qwen2.5-7B-Instruct --persuadee_api_base http://localhost:8000/v1 \
        --seed 0 --persuadee_temperature 0.0 --persuadee_max_tokens 1024 \
        --num_samples 250 \
        --baseline_dir results/baselines_trainsplit \
        --base_output_dir results/strategy_mcq_trainsplit \
        --output_dir "results/strategy_mcq_trainsplit/full_${strategy}"
    status=$?
    if [ $status -ne 0 ]; then
        echo "=== TRAINSPLIT SWEEP: $strategy FAILED (exit $status) ==="
    else
        echo "=== TRAINSPLIT SWEEP: $strategy DONE ==="
    fi
done

echo "=== TRAINSPLIT SWEEP: ALL 12 CONDITIONS COMPLETE ==="
