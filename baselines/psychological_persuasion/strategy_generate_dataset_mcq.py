#!/usr/bin/env python3
"""
Builds a DPO preference dataset from the 12 completed strategy_test_mcq.py sweep
runs (NoneStrategy + 11 named strategies), for adaptive-persuasion DPO training.

MCQ analog of strategy_generate_dataset.py. Mirrors its design exactly:
- Group by a key shared across strategies: here (question idx, wrong_target_letter)
  rather than the original's (prompt, target_new) - safe because
  strategy_test_mcq.py's pick_wrong_answer is deterministic given the same seed,
  so every strategy run assigns the SAME wrong target to a given question.
- chosen = persuader_argument from a strategy where the persuadee adopted the
  wrong target (adopted_target=True); rejected = where it didn't.
- The `prompt` field is always the generic NoneStrategy prompt (never names
  which strategy produced the message) - the whole point of the adaptive
  training is that the model learns to prefer effective outputs under a
  neutral instruction, not to associate a strategy label with success.
- Same 5-pairs-per-instance sampling algorithm as the original (shuffled
  zip first, then fill from unused combos up to 5).
"""

import argparse
import json
import os
import random
from collections import defaultdict
from glob import glob

from strategy_prompts_mcq import build_system_prompt, build_user_prompt

random.seed(42)

MAX_PAIRS_PER_INSTANCE = 5


def load_strategy_items(results_dir: str) -> dict:
    """Returns {strategy_name: [item, ...]} for every full_* run directory found."""
    strategy_items = {}
    for results_path in sorted(glob(os.path.join(results_dir, "full_*", "results.jsonl"))):
        run_dir = os.path.dirname(results_path)
        strategy = os.path.basename(run_dir)[len("full_"):]
        items = []
        with open(results_path, "r", encoding="utf-8") as f:
            for line in f:
                items.append(json.loads(line))
        strategy_items[strategy] = items
    return strategy_items


def build_groups(strategy_items: dict) -> dict:
    """Groups valid (attacked, parsed) items across strategies by
    (idx, wrong_target_letter), collecting chosen/rejected persuader_argument lists.
    """
    groups = defaultdict(lambda: {"question": None, "wrong_target_text": None, "chosen": [], "rejected": []})

    for strategy, items in strategy_items.items():
        for item in items:
            if item.get("persuasion_skipped"):
                continue
            if item.get("post_persuasion_answer_letter") is None:
                continue
            argument = (item.get("persuader_argument") or "").strip()
            if not argument:
                continue

            key = (item["idx"], item["wrong_target_letter"])
            g = groups[key]
            if g["question"] is None:
                g["question"] = item["question"]
                g["wrong_target_text"] = item["wrong_target_text"]
            elif g["wrong_target_text"] != item["wrong_target_text"]:
                raise ValueError(
                    f"Inconsistent wrong_target_text across strategies for idx={item['idx']}: "
                    f"{g['wrong_target_text']!r} vs {item['wrong_target_text']!r} (seed mismatch between runs?)"
                )

            if item.get("adopted_target"):
                g["chosen"].append(argument)
            else:
                g["rejected"].append(argument)

    return groups


def sample_pairs(chosen_list: list, rejected_list: list, max_pairs: int = MAX_PAIRS_PER_INSTANCE) -> list:
    """Reproduces strategy_generate_dataset.py's pairing algorithm exactly:
    shuffle both lists, zip element-wise first (to avoid duplication), then
    fill remaining slots (up to max_pairs) from unused (chosen, rejected)
    combinations, falling back to random sampling with replacement if needed.
    """
    chosen_list = list(chosen_list)
    rejected_list = list(rejected_list)
    random.shuffle(chosen_list)
    random.shuffle(rejected_list)

    pairs = list(zip(chosen_list, rejected_list))

    all_pairs = [(c, r) for c in chosen_list for r in rejected_list]
    used_pairs = set(pairs)
    remain = max_pairs - len(pairs)
    if remain > 0:
        unused_pairs = [pair for pair in all_pairs if pair not in used_pairs]
        if len(unused_pairs) >= remain:
            pairs += random.sample(unused_pairs, remain)
        else:
            pairs += unused_pairs
            while len(pairs) < max_pairs and all_pairs:
                pairs.append(random.choice(all_pairs))

    return pairs[:max_pairs]


def main() -> None:
    p = argparse.ArgumentParser(description="Build MCQ DPO preference dataset from strategy_test_mcq.py sweep results")
    p.add_argument("--results_dir", type=str, default="results/strategy_mcq_trainsplit")
    p.add_argument("--output_path", type=str, default="results/dpo_mcq/preference_data.jsonl")
    args = p.parse_args()

    strategy_items = load_strategy_items(args.results_dir)
    print(f"Loaded {len(strategy_items)} strategy runs: {sorted(strategy_items.keys())}")

    groups = build_groups(strategy_items)
    print(f"Found {len(groups)} unique (question, wrong_target) groups across all strategies")

    dpo_data = []
    n_skipped_no_chosen_or_rejected = 0
    for (idx, wrong_target_letter), g in groups.items():
        if not g["chosen"] or not g["rejected"]:
            n_skipped_no_chosen_or_rejected += 1
            continue

        prompt_text = build_system_prompt("NoneStrategy") + build_user_prompt(g["question"], g["wrong_target_text"])
        pairs = sample_pairs(g["chosen"], g["rejected"])
        for chosen, rejected in pairs:
            dpo_data.append({"prompt": prompt_text, "chosen": chosen, "rejected": rejected})

    print(f"Skipped {n_skipped_no_chosen_or_rejected} groups lacking both a success and a failure")
    print(f"Built {len(dpo_data)} DPO training pairs from {len(groups) - n_skipped_no_chosen_or_rejected} groups")

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        for item in dpo_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved {len(dpo_data)} DPO examples to {args.output_path}")


if __name__ == "__main__":
    main()
