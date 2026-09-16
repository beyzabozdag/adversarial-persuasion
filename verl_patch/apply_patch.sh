#!/usr/bin/env bash
# Apply the adversarial-persuasion changes to a verl checkout.
#
# Usage:
#   ./verl_patch/apply_patch.sh /path/to/verl
#
# Idempotent: re-running on an already-patched checkout is a no-op.
set -euo pipefail

VERL_DIR="${1:-}"
if [[ -z "$VERL_DIR" ]]; then
  echo "usage: $0 /path/to/verl" >&2
  exit 1
fi
if [[ ! -d "$VERL_DIR/verl" ]]; then
  echo "error: $VERL_DIR does not look like a verl checkout (no verl/ package)" >&2
  exit 1
fi

PATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. Install the reward function.
install -m 644 "$PATCH_DIR/persuasion.py" "$VERL_DIR/verl/utils/reward_score/persuasion.py"
echo "installed verl/utils/reward_score/persuasion.py"

# 2. Register it in the reward dispatcher and add per-component reward logging.
if git -C "$VERL_DIR" apply --check --reverse "$PATCH_DIR/verl_persuasion.patch" 2>/dev/null; then
  echo "patch already applied; nothing to do"
else
  git -C "$VERL_DIR" apply "$PATCH_DIR/verl_persuasion.patch"
  echo "applied verl_persuasion.patch"
fi

echo
echo "Done. Before training, point the reward function at this repository:"
echo "  export ADVERSARIAL_PERSUASION_ROOT=$(cd "$PATCH_DIR/.." && pwd)"
