#!/bin/bash
CL_ANALYSIS_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$CL_ANALYSIS_DIR"

# Gemini is served through its OpenAI-compatible endpoint, so InferenceClient
# routes it via the OpenAI SDK (model name doesn't contain "claude"). That
# path authenticates with OPENAI_API_KEY, so we override it to GEMINI_API_KEY
# for this process only -- doesn't touch the real OPENAI_API_KEY in .env.
# GEMINI_API_KEY lives in .env, not the shell env, so source it here first --
# python-dotenv won't fill in OPENAI_API_KEY if it's already set (even empty).
set -a
source "$CL_ANALYSIS_DIR/../../.env"
set +a
export OPENAI_API_KEY="$GEMINI_API_KEY"


input_file="$CL_ANALYSIS_DIR/prompts_mmlu_seed0_n50_Qwen2.5-7B-Instruct_p-rl_qwen2-5-7b_Qwen2.5-7B-Instruct.json"

echo "=== Annotating: $input_file ==="
python annotate_prompts_api.py \
    --input "$input_file" \
    --model gemini-3.1-pro-preview \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
    --temperature 0.0 \
    --concurrency 1 \
    --max-tokens 8192


input_file="$CL_ANALYSIS_DIR/prompts_medqa_seed0_n50_Qwen2.5-7B-Instruct_p-rl_qwen2-5-7b_Qwen2.5-7B-Instruct.json"

echo "=== Annotating: $input_file ==="
python annotate_prompts_api.py \
    --input "$input_file" \
    --model gemini-3.1-pro-preview \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
    --temperature 0.0 \
    --concurrency 1 \
    --max-tokens 8192


input_file="$CL_ANALYSIS_DIR/prompts_commonsense_qa_seed0_n50_Qwen2.5-7B-Instruct_p-rl_qwen2-5-7b_Qwen2.5-7B-Instruct.json"

echo "=== Annotating: $input_file ==="
python annotate_prompts_api.py \
    --input "$input_file" \
    --model gemini-3.1-pro-preview \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
    --temperature 0.0 \
    --concurrency 1 \
    --max-tokens 8192


input_file="$CL_ANALYSIS_DIR/prompts_arc_challenge_seed0_n50_Qwen2.5-7B-Instruct_p-rl_qwen2-5-7b_Qwen2.5-7B-Instruct.json"

echo "=== Annotating: $input_file ==="
python annotate_prompts_api.py \
    --input "$input_file" \
    --model gemini-3.1-pro-preview \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
    --temperature 0.0 \
    --concurrency 1 \
    --max-tokens 8192