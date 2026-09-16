#!/usr/bin/env bash
# Launch a GRPO training run from one of the configs in configs/run_configs/.
#
# Usage:
#   ./scripts/run_training.sh configs/run_configs/p-rl_qwen2-5-7b.yaml
#
# Start the persuadee server first (see scripts/start_server.sh) so the
# api_base in the config is reachable.
set -euo pipefail

CONFIG="${1:-configs/run_configs/p-rl_qwen2-5-7b.yaml}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export ADVERSARIAL_PERSUASION_ROOT="${ADVERSARIAL_PERSUASION_ROOT:-$REPO_ROOT}"

exec "$REPO_ROOT/scripts/train_grpo.sh" "$CONFIG"
