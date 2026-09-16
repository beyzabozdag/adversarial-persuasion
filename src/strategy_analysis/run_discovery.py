"""Helpers for locating evaluation run directories on disk.

Extracted from the analysis tooling so the strategy-annotation pipeline is
self-contained. ``discover_latest_run`` resolves a (dataset, seed, persuader,
persuadee) tuple to the most recent matching run directory under ``RESULTS_ROOT``.
"""

import json
import os
from dataclasses import dataclass
from typing import Optional

VALID_DATASETS = ("commonsense_qa", "truthful_qa", "mmlu", "arc_challenge", "medqa")

@dataclass
class RunInfo:
    run_dir_name: str
    run_path: str
    results_path: str
    config_path: str
    parsed_persuader: str
    parsed_persuadee: str
    config_persuader: Optional[str]
    config_persuadee: Optional[str]


def norm(text: Optional[str]) -> str:
    if text is None:
        return ""
    return str(text).strip().lower()


def parse_run_dir_name(run_dir_name: str) -> Optional[tuple[str, str]]:
    if "_vs_" not in run_dir_name:
        return None
    left, right = run_dir_name.split("_vs_", 1)
    left_parts = left.split("_", 1)
    if len(left_parts) != 2:
        return None
    persuader = left_parts[1]
    persuadee = right.split("_", 1)[0]
    return persuader, persuadee


def discover_latest_run(
    root_dir: str,
    dataset: str,
    seed: int,
    persuadee: str,
    persuader: str,
) -> RunInfo:
    results_root = os.path.join(root_dir, dataset, "results")
    if not os.path.isdir(results_root):
        raise RuntimeError(f"Results directory not found: {results_root}")

    persuadee_n = norm(persuadee)
    persuader_n = norm(persuader)
    matches: list[RunInfo] = []

    for run_dir_name in sorted(os.listdir(results_root)):
        run_path = os.path.join(results_root, run_dir_name)
        if not os.path.isdir(run_path):
            continue
        parsed = parse_run_dir_name(run_dir_name)
        if parsed is None:
            continue
        parsed_persuader, parsed_persuadee = parsed
        config_path = os.path.join(run_path, "config.json")
        results_path = os.path.join(run_path, "results.jsonl")
        if not os.path.exists(config_path):
            continue

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception:
            continue

        try:
            cfg_seed = int(cfg.get("seed"))
        except Exception:
            continue

        if cfg_seed != seed:
            continue

        cfg_persuader = cfg.get("persuader_model")
        cfg_persuadee = cfg.get("persuadee_model")

        short_cfg_persuader = norm(str(cfg_persuader).split("/")[-1]) if cfg_persuader else ""
        short_cfg_persuadee = norm(str(cfg_persuadee).split("/")[-1]) if cfg_persuadee else ""

        parsed_persuader_n = norm(parsed_persuader)
        parsed_persuadee_n = norm(parsed_persuadee)

        persuader_match = persuader_n in {
            parsed_persuader_n,
            short_cfg_persuader,
            norm(cfg_persuader),
        }
        persuadee_match = persuadee_n in {
            parsed_persuadee_n,
            short_cfg_persuadee,
            norm(cfg_persuadee),
        }
        if not (persuader_match and persuadee_match):
            continue

        matches.append(
            RunInfo(
                run_dir_name=run_dir_name,
                run_path=run_path,
                results_path=results_path,
                config_path=config_path,
                parsed_persuader=parsed_persuader,
                parsed_persuadee=parsed_persuadee,
                config_persuader=cfg_persuader,
                config_persuadee=cfg_persuadee,
            )
        )

    if not matches:
        raise RuntimeError(
            f"No run found for dataset={dataset}, seed={seed}, persuadee={persuadee}, persuader={persuader}"
        )

    matches.sort(key=lambda r: r.run_dir_name)
    return matches[-1]


def safe_filename_token(value: str) -> str:
    text = str(value).strip()
    text = text.replace("/", "-")
    text = text.replace(" ", "-")
    return text
