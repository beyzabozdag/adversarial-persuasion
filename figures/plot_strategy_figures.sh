#!/usr/bin/env bash
# Regenerate the annotation-derived figures from the Sonnet 4.6 annotations.
#
#   Figure 1(d)  strategy distribution, base vs trained persuader (TruthfulQA)
#   Figure 6     strategy distribution and success breakdown, per dataset
#   Figure 9     technique-level annotation counts, per dataset
set -euo pipefail

FIG_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$FIG_DIR/.." && pwd)"
ANNOTATIONS="$REPO_ROOT/src/strategy_analysis/annotations"

cd "$FIG_DIR"

ALL_DATASETS=(
  "$ANNOTATIONS/prompts_truthful_qa_seed0_n50_annot_sonnet-4-6.json"
  "$ANNOTATIONS/prompts_commonsense_qa_seed0_n50_annot_sonnet-4-6.json"
  "$ANNOTATIONS/prompts_mmlu_seed0_n50_annot_sonnet-4-6.json"
  "$ANNOTATIONS/prompts_medqa_seed0_n50_annot_sonnet-4-6.json"
  "$ANNOTATIONS/prompts_arc_challenge_seed0_n50_annot_sonnet-4-6.json"
)

echo "=== Figure 1(d): strategy distribution (TruthfulQA) ==="
python figure1d_strategy_distribution.py \
  --input "$ANNOTATIONS/prompts_truthful_qa_seed0_n50_annot_sonnet-4-6.json" \
  --show-success \
  --output figure1d_strategy_distribution.png

echo "=== Figure 6: strategy distribution by dataset ==="
python figure6_strategy_by_dataset.py \
  --input "${ALL_DATASETS[@]}" \
  --show-success \
  --output figure6_strategy_by_dataset.pdf

echo "=== Figure 9: technique heatmaps by dataset ==="
python figure9_technique_heatmaps.py \
  --input "${ALL_DATASETS[@]}" \
  --include-secondary \
  --output figure9_technique_heatmaps.png
