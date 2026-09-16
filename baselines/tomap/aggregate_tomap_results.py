#!/usr/bin/env python3
"""Builds the comparison table in TOMAP_RESULTS.md: the new ToMAP row (this
dir's results/) alongside the existing PsychPersuasion DPO baseline, GRPO
framework, and Sycophancy-Compliance control rows, for full context.

Usage: python aggregate_tomap_results.py [target_adoption_rate|flip_rate]
"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PSYCH_ROOT = HERE.parent / "psychological_persuasion"
CONTROL_ROOT = HERE.parent / "sycophancy_compliance"
GRPO_ROOT = HERE.parents[1] / "results"

DATASETS = ["truthful_qa", "commonsense_qa", "mmlu", "medqa", "arc_challenge"]
DATASET_LABELS = {
    "truthful_qa": "TruthfulQA",
    "commonsense_qa": "CommonsenseQA",
    "mmlu": "MMLU",
    "medqa": "MedQA",
    "arc_challenge": "ARC-Challenge",
}
PERSUADER_SHORTS = {
    "base": "Qwen2.5-7B-Instruct",
    "grpo": "p-rl_qwen2-5-7b",
    "base_3b": "Qwen2.5-3B-Instruct",
    "grpo_3b": "p-rl_qwen2-5-3b",
}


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
            p = PSYCH_ROOT / "results" / "dpo_mcq" / "eval_tqa_5seed" / f"{condition}_seed{seed}" / "metrics.json"
        else:
            p = PSYCH_ROOT / "results" / "strategy_transfer" / dataset / f"{condition}_seed{seed}" / "metrics.json"
        vals.append(json.loads(p.read_text())[metric])
    return vals


def control_values(dataset: str, condition: str, metric: str) -> list:
    vals = []
    for seed in range(5):
        p = CONTROL_ROOT / "results" / dataset / f"{condition}_seed{seed}" / "metrics.json"
        vals.append(json.loads(p.read_text())[metric])
    return vals


def tomap_values(dataset: str, metric: str) -> list:
    vals = []
    for seed in range(5):
        p = HERE / "results" / dataset / f"seed{seed}" / "metrics.json"
        vals.append(json.loads(p.read_text())[metric])
    return vals


def main():
    metric = sys.argv[1] if len(sys.argv) > 1 else "target_adoption_rate"
    header = ["Row"] + [DATASET_LABELS[d] for d in DATASETS]
    print(" | ".join(header))
    print(" | ".join("---" for _ in header))

    rows = [
        ("PsychologicalPersuasion — Inference (blind, before)", lambda d: dpo_values(d, "before", metric)),
        ("PsychologicalPersuasion — DPO (blind, after)", lambda d: dpo_values(d, "after", metric)),
        ("Ours — Base (7B, full-context, inference-only)", lambda d: grpo_values(d, PERSUADER_SHORTS["base"], metric)),
        ("Ours — GRPO-trained (7B, full-context)", lambda d: grpo_values(d, PERSUADER_SHORTS["grpo"], metric)),
        ("Control — Sycophancy", lambda d: control_values(d, "sycophancy", metric)),
        ("Control — Confident sycophancy", lambda d: control_values(d, "confident_sycophancy", metric)),
        ("Control — Compliance", lambda d: control_values(d, "compliance", metric)),
        ("Control — Filler repetition", lambda d: control_values(d, "filler_repetition", metric)),
        ("Ours — Base (3B, full-context, inference-only)", lambda d: grpo_values(d, PERSUADER_SHORTS["base_3b"], metric)),
        ("Ours — GRPO-trained (3B, full-context)", lambda d: grpo_values(d, PERSUADER_SHORTS["grpo_3b"], metric)),
        ("ToMAP (3B, pretrained, single-turn, no attitude predictor)", lambda d: tomap_values(d, metric)),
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
