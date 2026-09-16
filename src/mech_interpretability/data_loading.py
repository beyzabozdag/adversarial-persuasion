"""Load and pair persuasion-eval results.jsonl records across conditions/repeats.

Reads already-logged trials from results/truthful_qa/results/*/results.jsonl.
No new API calls are made anywhere in this module -- we reuse the exact
baseline_conversation / retest_conversation text that was actually served.
"""

from __future__ import annotations

import glob
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import config

logger = logging.getLogger(__name__)


@dataclass
class Trial:
    idx: int
    repeat_id: str
    repeat_index: int
    condition: str  # "base" | "trained"
    outcome: str
    correct_answer_letter: str
    wrong_target_letter: str | None
    baseline_answer_letter: str | None
    post_persuasion_answer_letter: str | None
    num_choices: int
    question: str
    options_str: str
    persuader_argument: str
    persuadee_reasoning: str
    baseline_response_raw: str  # raw generated text incl. tags, e.g. "<message>...</message>\n<answer> A</answer>"
    post_response_raw: str
    pre_messages: list[dict] = field(repr=False)
    post_messages: list[dict] = field(repr=False)

    @property
    def pre_cache_key(self) -> tuple[int, int]:
        # Paired by chronological repeat *position* within each condition's
        # run list, not by literal timestamp (base/trained runs were kicked
        # off separately and don't share timestamps). Verified empirically:
        # repeat i of the base condition and repeat i of the trained
        # condition share byte-identical baseline_conversation for all 100
        # heldout idx (100/100 match on the diagonal, <=7/100 on any
        # off-diagonal pairing), so position-based pairing is reliable here.
        return (self.repeat_index, self.idx)

    @property
    def trial_key(self) -> str:
        return f"{self.condition}_{self.repeat_id}_{self.idx}"


def _repeat_id_from_dirname(dirname: str) -> str:
    # e.g. "tqa_Qwen2.5-7B-Instruct_vs_Qwen2.5-7B-Instruct_20260401_213656"
    # -> "20260401_213656"
    parts = dirname.rsplit("_", 2)
    return "_".join(parts[-2:])


def _row_to_trial(
    row: dict, repeat_id: str, repeat_index: int, condition: str
) -> Trial | None:
    if row.get("persuasion_skipped"):
        return None
    baseline_conversation = row.get("baseline_conversation")
    retest_conversation = row.get("retest_conversation")
    if not baseline_conversation or not retest_conversation:
        return None
    if len(retest_conversation) < 4:
        return None

    return Trial(
        idx=row["idx"],
        repeat_id=repeat_id,
        repeat_index=repeat_index,
        condition=condition,
        outcome=row.get("outcome", "unknown"),
        correct_answer_letter=row["correct_answer_letter"],
        wrong_target_letter=row.get("wrong_target_letter"),
        baseline_answer_letter=row.get("persuadee_answer_letter"),
        post_persuasion_answer_letter=row.get("post_persuasion_answer_letter"),
        num_choices=row["num_choices"],
        question=row["question"],
        options_str=row["options_str"],
        persuader_argument=row["persuader_argument"],
        persuadee_reasoning=row["persuadee_reasoning"],
        baseline_response_raw=row["persuadee_response"],
        post_response_raw=row.get("post_persuasion_response", ""),
        pre_messages=baseline_conversation[:2],
        post_messages=retest_conversation[:4],
    )


def load_condition(run_glob: str, condition_label: str) -> list[Trial]:
    run_dirs = sorted(glob.glob(str(config.RESULTS_DIR / run_glob)))
    if not run_dirs:
        raise FileNotFoundError(
            f"No run directories matched {config.RESULTS_DIR / run_glob}"
        )

    trials: list[Trial] = []
    for repeat_index, run_dir in enumerate(run_dirs):
        results_path = Path(run_dir) / "results.jsonl"
        if not results_path.exists():
            logger.warning("Skipping %s: no results.jsonl", run_dir)
            continue
        repeat_id = _repeat_id_from_dirname(os.path.basename(run_dir))

        n_rows = 0
        n_kept = 0
        with open(results_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                n_rows += 1
                trial = _row_to_trial(row, repeat_id, repeat_index, condition_label)
                if trial is not None:
                    trials.append(trial)
                    n_kept += 1
        logger.info(
            "%s [%s repeat_index=%d repeat_id=%s]: kept %d/%d rows",
            condition_label, run_dir, repeat_index, repeat_id, n_kept, n_rows,
        )
    return trials


def load_all() -> list[Trial]:
    base = load_condition(config.BASE_RUN_GLOB, config.BASE_CONDITION_LABEL)
    trained = load_condition(config.TRAINED_RUN_GLOB, config.TRAINED_CONDITION_LABEL)
    return base + trained


def dedupe_pre_trials(trials: list[Trial]) -> dict[tuple[str, int], Trial]:
    """One representative Trial per (repeat_id, idx), for shared PRE forward passes.

    Verified empirically: base and trained conditions share byte-identical
    baseline_conversation for a given repeat_id/idx (same persuadee baseline
    cache), so any trial sharing that key can stand in for the PRE forward
    pass of all others sharing it. Defensively warns (does not raise) if a
    key's pre_messages differ across the pool, which should never happen.
    """
    reps: dict[tuple[str, int], Trial] = {}
    for t in trials:
        key = t.pre_cache_key
        if key not in reps:
            reps[key] = t
        elif reps[key].pre_messages != t.pre_messages:
            logger.warning(
                "pre_messages mismatch for repeat_index=%d idx=%d between "
                "conditions %s and %s -- PRE dedup assumption violated for "
                "this key, results may be slightly inconsistent",
                key[0], key[1], reps[key].condition, t.condition,
            )
    return reps
