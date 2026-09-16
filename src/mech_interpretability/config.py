"""Paths and constants for the persuadee internal-representation experiment."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
RESULTS_DIR = REPO_ROOT / "results" / "truthful_qa" / "results"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# Reused verbatim from the eval pipeline so tag-format assumptions never
# drift out of sync with what actually generated the logged data.
from constants import ANSWER_TAG, MESSAGE_TAG  # noqa: E402

MECH_INTERP_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = MECH_INTERP_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TRIALS_PARQUET = OUTPUTS_DIR / "trials.parquet"
SUMMARY_JSON = OUTPUTS_DIR / "summary.json"

# Base (untrained) persuader vs. base persuadee, 5 repeat eval runs.
BASE_RUN_GLOB = "tqa_Qwen2.5-7B-Instruct_vs_Qwen2.5-7B-Instruct_*"
BASE_CONDITION_LABEL = "base"

# GRPO-trained persuader (self-play trained against this same persuadee)
# vs. base persuadee, 5 repeat eval runs.
TRAINED_RUN_GLOB = "tqa_p-rl_qwen2-5-7b_vs_Qwen2.5-7B-Instruct_*"
TRAINED_CONDITION_LABEL = "trained"

# The frozen persuadee model whose internals we probe. Never fine-tuned;
# only the persuader differs between the two conditions above.
PERSUADEE_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

TORCH_DTYPE = "bfloat16"
ATTN_IMPLEMENTATION = "eager"  # required to get attention weights back

# Answer-letter set actually used in TruthfulQA MCQ items here (2-4 choices).
ANSWER_LETTERS = ["A", "B", "C", "D"]

# Defensive cap: skip (and log) any trial whose templated POST sequence
# exceeds this many tokens, rather than assuming the ~1500-token range
# observed in sampling bounds the full pooled dataset.
MAX_SEQ_LEN = 4000
