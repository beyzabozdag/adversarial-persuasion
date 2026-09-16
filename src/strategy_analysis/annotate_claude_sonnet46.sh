#!/bin/bash
CL_ANALYSIS_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$CL_ANALYSIS_DIR"

for input_file in "$CL_ANALYSIS_DIR"/prompts*.json; do
    echo "=== Annotating: $input_file ==="
    python annotate_prompts_api.py \
        --input "$input_file" \
        --model claude-sonnet-4-6 \
        --temperature 0.0 \
        --concurrency 10 \
        --max-tokens 2048
done
