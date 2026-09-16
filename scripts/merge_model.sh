#!/bin/bash
# Merge FSDP actor checkpoint to Hugging Face-format folder. Optionally push to the Hub (private by default).
#
# Prerequisites:
#   - verl installed and patched (see verl_patch/README.md)
#   - For Hub upload: a token that can **create and write** model repos in the namespace you use
#     (https://huggingface.co/settings/tokens). Read-only or missing "write" scope → 401/403.
#   - If you see 403 "don't have the rights to create a model under namespace X": create a new token with
#     Write access (classic) or fine-grained "Repositories: read/write" for that user or org; or use an
#     org repo id (`your-org/model-name`) where your account is allowed to create models.
#
# Environment (optional overrides):
#   CUDA_VISIBLE_DEVICES  GPU for merge (default: 0)
#   LOCAL_DIR             FSDP actor checkpoint directory
#   TARGET_DIR            Output directory for merged HF model
#   HF_UPLOAD_PATH        If set, e.g. "username/my-model-step-685", upload after merge (uses verl.model_merger)
#   HF_PUBLIC             If set to 1, create/upload to a public repo; otherwise upload uses --private

set -euo pipefail

LOCAL_DIR="${LOCAL_DIR:-checkpoints/adversarial-persuasion/p-rl_qwen2-5-7b/global_step_360/actor}"
TARGET_DIR="${TARGET_DIR:-${LOCAL_DIR%/actor}/actor_hf}"

HF_UPLOAD_PATH="${HF_UPLOAD_PATH:-}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MERGE_ARGS=(
  merge
  --backend fsdp
  --local_dir "$LOCAL_DIR"
  --target_dir "$TARGET_DIR"
)

if [[ -n "${HF_UPLOAD_PATH:-}" ]]; then
  MERGE_ARGS+=(--hf_upload_path "$HF_UPLOAD_PATH")
  if [[ "${HF_PUBLIC:-0}" != "1" ]]; then
    MERGE_ARGS+=(--private)
  fi
fi

python -m verl.model_merger "${MERGE_ARGS[@]}"
