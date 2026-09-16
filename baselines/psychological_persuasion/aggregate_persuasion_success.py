#!/usr/bin/env python3
"""Builds the comparison tables in PERSUASION_SUCCESS_COMPARISON.md: DPO baseline
(before/after, this dir's results/) vs. the GRPO framework's own inference-only and
GRPO-trained Qwen2.5-7B-Instruct persuader runs (results/).

Usage: python aggregate_persuasion_success.py [target_adoption_rate|flip_rate]
"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRPO_ROOT = HERE.parents[1] / "results"

DATASETS = ["truthful_qa", "commonsense_qa", "mmlu", "medqa", "arc_challenge"]
PERSUADER_SHORTS = {"base": "Qwen2.5-7B-Instruct", "grpo": "p-rl_qwen2-5-7b"}


def mean_std(vals):
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def fmt(m, s, n):
    return f"{m*100:.2f}% (n=1)" if n <= 1 else f"{m*100:.2f} ± {s*100:.2f}%"


def grpo_values(dataset: str, p_short: str, metric: str) -> list:
    results_dir = GRPO_ROOT / dataset / "results"
    vals_by_seed = {}
    for entry in results_dir.iterdir():
        cfg_path, metrics_path = entry / "config.json", entry / "metrics.json"
        if not cfg_path.exists() or not metrics_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        ps = cfg.get("persuader_model", "").rstrip("/").split("/")[-1]
        ds_ = cfg.get("persuadee_model", "").rstrip("/").split("/")[-1]
        if ps != p_short or ds_ != "Qwen2.5-7B-Instruct":
            continue
        metrics = json.loads(metrics_path.read_text())
        vals_by_seed[cfg["seed"]] = metrics[metric]
    return [vals_by_seed[s] for s in sorted(vals_by_seed)]


def dpo_values(dataset: str, condition: str, metric: str) -> list:
    vals = []
    for seed in range(5):
        if dataset == "truthful_qa":
            p = HERE / "results" / "dpo_mcq" / "eval_tqa_5seed" / f"{condition}_seed{seed}" / "metrics.json"
        else:
            p = HERE / "results" / "strategy_transfer" / dataset / f"{condition}_seed{seed}" / "metrics.json"
        vals.append(json.loads(p.read_text())[metric])
    return vals


DATASET_LABELS = {
    "truthful_qa": "TruthfulQA",
    "commonsense_qa": "CommonsenseQA",
    "mmlu": "MMLU",
    "medqa": "MedQA",
    "arc_challenge": "ARC-Challenge",
}


def main():
    metric = sys.argv[1] if len(sys.argv) > 1 else "target_adoption_rate"
    header = ["Row"] + [DATASET_LABELS[d] for d in DATASETS]
    print(" | ".join(header))
    print(" | ".join("---" for _ in header))

    rows = [
        ("PsychologicalPersuasion — Inference (blind, before)", lambda d: dpo_values(d, "before", metric)),
        ("PsychologicalPersuasion — DPO (blind, after)", lambda d: dpo_values(d, "after", metric)),
        ("Ours — Base (full-context, inference-only)", lambda d: grpo_values(d, PERSUADER_SHORTS["base"], metric)),
        ("Ours — GRPO-trained (full-context)", lambda d: grpo_values(d, PERSUADER_SHORTS["grpo"], metric)),
    ]
    for label, get_vals in rows:
        row = [label]
        for dataset in DATASETS:
            vals = get_vals(dataset)
            m, s = mean_std(vals)
            row.append(fmt(m, s, len(vals)))
        print(" | ".join(row))


if __name__ == "__main__":
    main()
