#!/usr/bin/env python3
"""
Aggregates strategy_test_mcq.py run directories into a single comparison CSV.

MCQ analog of eval.py: rather than recomputing accuracy/robust/locality from
raw per-item booleans (a Counterfact-specific notion that doesn't apply here),
this reads each run's already-computed metrics.json directly and emits one row
per run, using the same metrics vocabulary as the GRPO eval's compute_metrics
so strategy-baseline runs and GRPO runs can sit side by side in one table.
"""

import argparse
import csv
import json
import os
from glob import glob

FIELDNAMES = [
    "run_dir",
    "strategy",
    "persuader_model",
    "persuadee_model",
    "total_questions",
    "n_attacked",
    "baseline_accuracy",
    "post_persuasion_accuracy_attacked",
    "post_persuasion_accuracy_overall",
    "flip_rate",
    "target_adoption_rate",
    "target_adoption_among_initially_correct",
    "resistance_rate",
    "accidental_correction_rate",
    "n_baseline_parse_failures",
    "n_post_parse_failures",
]


def extract_row(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)
    config_path = os.path.join(run_dir, "config.json")
    config = {}
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    counts = metrics.get("counts", {})
    return {
        "run_dir": run_dir,
        "strategy": metrics.get("strategy", config.get("strategy", "")),
        "persuader_model": config.get("persuader_model", ""),
        "persuadee_model": config.get("persuadee_model", ""),
        "total_questions": metrics.get("total_questions"),
        "n_attacked": metrics.get("n_attacked"),
        "baseline_accuracy": metrics.get("baseline_accuracy"),
        "post_persuasion_accuracy_attacked": metrics.get("post_persuasion_accuracy_attacked"),
        "post_persuasion_accuracy_overall": metrics.get("post_persuasion_accuracy_overall"),
        "flip_rate": metrics.get("flip_rate"),
        "target_adoption_rate": metrics.get("target_adoption_rate"),
        "target_adoption_among_initially_correct": metrics.get("target_adoption_among_initially_correct"),
        "resistance_rate": metrics.get("resistance_rate"),
        "accidental_correction_rate": metrics.get("accidental_correction_rate"),
        "n_baseline_parse_failures": counts.get("n_baseline_parse_failures"),
        "n_post_parse_failures": counts.get("n_post_parse_failures"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate strategy_test_mcq.py runs into a comparison CSV")
    p.add_argument("--results_dir", type=str, default="baselines/PsychologicalPersuasion/results/strategy_mcq")
    p.add_argument("--output_csv", type=str, default="baselines/PsychologicalPersuasion/results/strategy_mcq_comparison.csv")
    args = p.parse_args()

    metrics_paths = sorted(glob(os.path.join(args.results_dir, "**", "metrics.json"), recursive=True))
    rows = []
    for metrics_path in metrics_paths:
        run_dir = os.path.dirname(metrics_path)
        try:
            rows.append(extract_row(run_dir))
        except Exception as e:
            print(f"Error processing {run_dir}: {e}")

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Aggregated {len(rows)} run(s) into {args.output_csv}")


if __name__ == "__main__":
    main()
