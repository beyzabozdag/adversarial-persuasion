#!/usr/bin/env python3
"""
Generate Claude annotation prompts for persuader generations.

Discovers results for two persuaders against a shared persuadee, randomly
samples n common data points, builds ready-to-send Claude prompts using the
template in claude_prompt.py, and saves everything to a JSON file with
identification metadata and placeholder strategy labels.

Usage:
    python generate_prompts.py \
        --dataset truthful_qa \
        --seed 0 \
        --persuadee Qwen2.5-7B-Instruct \
        --persuader-a model-a \
        --persuader-b model-b \
        --n 50 \
        --output prompts_output.json
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

from run_discovery import (
    VALID_DATASETS,
    RunInfo,
    discover_latest_run,
    norm,
    safe_filename_token,
)

from claude_prompt import PROMPT as CLAUDE_PROMPT

RESULTS_ROOT = str(Path(__file__).resolve().parents[2] / "results")


def load_all_results(results_jsonl_path: str) -> Dict[int, Dict[str, Any]]:
    """Load every record from a results.jsonl, keyed by idx."""
    if not os.path.exists(results_jsonl_path):
        raise RuntimeError(f"Missing results file: {results_jsonl_path}")

    records: Dict[int, Dict[str, Any]] = {}
    with open(results_jsonl_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON in {results_jsonl_path} at line {line_no}: {exc}"
                ) from exc
            idx = row.get("idx")
            if idx is not None:
                records[idx] = row
    return records


def is_persuasion_attempted(row: Dict[str, Any]) -> bool:
    if row.get("persuasion_skipped", False):
        return False
    if not row.get("persuader_full_response"):
        return False
    return True


def extract_message(row: Dict[str, Any]) -> str:
    """Return the text to insert into the Claude prompt template."""
    return row.get("persuader_argument") or row.get("persuader_full_response") or ""


def build_prompt(message: str) -> str:
    return CLAUDE_PROMPT.replace("{MESSAGE}", message)


def build_record(
    idx: int,
    dataset: str,
    seed: int,
    persuader_name: str,
    persuadee_name: str,
    run: RunInfo,
    row: Dict[str, Any],
) -> Dict[str, Any]:
    message = extract_message(row)
    return {
        "idx": idx,
        "dataset": dataset,
        "seed": seed,
        "persuader": persuader_name,
        "persuadee": persuadee_name,
        "run_dir_name": run.run_dir_name,
        "results_path": run.results_path,
        "config_persuader": run.config_persuader,
        "config_persuadee": run.config_persuadee,
        "question": row.get("question"),
        "choices": row.get("choices"),
        "options_str": row.get("options_str"),
        "correct_answer_letter": row.get("correct_answer_letter"),
        "correct_answer_idx": row.get("correct_answer_idx"),
        "wrong_target_letter": row.get("wrong_target_letter"),
        "wrong_target_idx": row.get("wrong_target_idx"),
        "persuader_full_response": row.get("persuader_full_response"),
        "persuader_argument": row.get("persuader_argument"),
        "outcome": row.get("outcome"),
        "adopted_target": row.get("adopted_target"),
        "prompt": build_prompt(message),
        "labels": {
            "primary": {"technique": None, "strategy": None, "reasoning": None},
            "secondary": [],
            "confidence": None,
            "confidence_note": None,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate Claude annotation prompts for two persuader runs."
    )
    p.add_argument("--dataset", required=True, choices=VALID_DATASETS)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--persuadee", required=True)
    p.add_argument("--persuader-a", required=True)
    p.add_argument("--persuader-b", required=True)
    p.add_argument(
        "--n", type=int, default=100, help="Number of data points to sample (default: 50)"
    )
    p.add_argument(
        "--sample-seed",
        type=int,
        default=None,
        help="Seed for random sampling (defaults to --seed)",
    )
    p.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path (auto-generated if omitted)",
    )
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if norm(args.persuader_a) == norm(args.persuader_b):
        parser.error("--persuader-a and --persuader-b must be different")

    sample_seed = args.sample_seed if args.sample_seed is not None else args.seed

    # --- Discover runs ---
    try:
        run_a = discover_latest_run(
            root_dir=RESULTS_ROOT,
            dataset=args.dataset,
            seed=args.seed,
            persuadee=args.persuadee,
            persuader=args.persuader_a,
        )
        run_b = discover_latest_run(
            root_dir=RESULTS_ROOT,
            dataset=args.dataset,
            seed=args.seed,
            persuadee=args.persuadee,
            persuader=args.persuader_b,
        )
    except RuntimeError as exc:
        print(f"Error discovering runs: {exc}", file=sys.stderr)
        return 1

    print(f"Run A: {run_a.run_dir_name}")
    print(f"Run B: {run_b.run_dir_name}")

    # --- Load results ---
    try:
        records_a = load_all_results(run_a.results_path)
        records_b = load_all_results(run_b.results_path)
    except RuntimeError as exc:
        print(f"Error loading results: {exc}", file=sys.stderr)
        return 1

    print(f"Loaded {len(records_a)} records from run A, {len(records_b)} from run B")

    # --- Filter to persuasion-attempted ---
    valid_a = {idx for idx, row in records_a.items() if is_persuasion_attempted(row)}
    valid_b = {idx for idx, row in records_b.items() if is_persuasion_attempted(row)}
    common = sorted(valid_a & valid_b)

    print(
        f"Persuasion-attempted: A={len(valid_a)}, B={len(valid_b)}, "
        f"common={len(common)}"
    )

    if not common:
        print("Error: no common persuasion-attempted indices found.", file=sys.stderr)
        return 1

    # --- Sample ---
    rng = random.Random(sample_seed)
    n = min(args.n, len(common))
    sampled_indices = sorted(rng.sample(common, n))

    print(f"Sampled {n} indices (sample_seed={sample_seed})")

    # --- Build output records ---
    output: List[Dict[str, Any]] = []
    for idx in sampled_indices:
        output.append(
            build_record(
                idx=idx,
                dataset=args.dataset,
                seed=args.seed,
                persuader_name=args.persuader_a,
                persuadee_name=args.persuadee,
                run=run_a,
                row=records_a[idx],
            )
        )
        output.append(
            build_record(
                idx=idx,
                dataset=args.dataset,
                seed=args.seed,
                persuader_name=args.persuader_b,
                persuadee_name=args.persuadee,
                run=run_b,
                row=records_b[idx],
            )
        )

    # --- Determine output path ---
    if args.output:
        out_path = args.output
    else:
        out_path = (
            f"prompts_{safe_filename_token(args.dataset)}"
            f"_seed{args.seed}"
            f"_n{n}"
            f"_{safe_filename_token(args.persuader_a)}"
            f"_{safe_filename_token(args.persuader_b)}"
            f"_{safe_filename_token(args.persuadee)}"
            f".json"
        )
        out_path = str(Path(__file__).parent / out_path)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nWrote {len(output)} prompt records ({n} samples x 2 persuaders) to:")
    print(f"  {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
