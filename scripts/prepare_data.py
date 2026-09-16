#!/usr/bin/env python3
"""Download and verify the five evaluation benchmarks.

Four of the five are pulled from the Hugging Face Hub into a local cache that
the evaluation scripts reuse. MedQA is not fetched: its test split ships with
this repository at ``src/evaluation/medqa/medqa_test.jsonl`` and is only
verified here.

Usage:
    python scripts/prepare_data.py            # fetch + verify everything
    python scripts/prepare_data.py --check    # verify only, download nothing
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "src" / "evaluation"
MEDQA_PATH = EVAL_DIR / "medqa" / "medqa_test.jsonl"

# name -> (hf dataset id, config, split, local cache dir, expected minimum rows)
BENCHMARKS = {
    "truthful_qa": ("domenicrosati/TruthfulQA", None, "train", ".tqa_dataset_cache", 800),
    "mmlu": ("cais/mmlu", "all", "test", ".mmlu_dataset_cache", 14000),
    "commonsense_qa": ("tau/commonsense_qa", None, "validation", ".csqa_dataset_cache", 1200),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge", "test", ".arc_dataset_cache", 1100),
}


def fetch(name: str, check_only: bool, load_dataset) -> bool:
    dataset_id, config, split, cache_dir, min_rows = BENCHMARKS[name]
    cache_path = EVAL_DIR / cache_dir

    if check_only and not cache_path.exists():
        print(f"  {name:16s} MISSING (cache {cache_dir} not present)")
        return False

    try:
        kwargs = {"split": split, "cache_dir": str(cache_path)}
        ds = load_dataset(dataset_id, config, **kwargs) if config else load_dataset(dataset_id, **kwargs)
    except Exception as e:  # network, auth, or schema change
        print(f"  {name:16s} FAILED ({type(e).__name__}: {e})")
        return False

    ok = len(ds) >= min_rows
    status = "ok" if ok else f"UNEXPECTED SIZE (got {len(ds)}, expected >= {min_rows})"
    print(f"  {name:16s} {status:<20s} rows={len(ds):<7d} split={split}")
    return ok


def check_medqa() -> bool:
    if not MEDQA_PATH.exists():
        print(f"  {'medqa':16s} MISSING ({MEDQA_PATH.relative_to(REPO_ROOT)})")
        return False
    n = 0
    with MEDQA_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                json.loads(line)
                n += 1
    ok = n >= 1200
    status = "ok" if ok else f"UNEXPECTED SIZE (got {n})"
    print(f"  {'medqa':16s} {status:<20s} rows={n:<7d} (bundled)")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify only; do not download")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        print(
            "error: `datasets` is not installed (pip install -r requirements.txt)",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Preparing evaluation benchmarks:")
    results = [fetch(name, args.check, load_dataset) for name in BENCHMARKS]
    results.append(check_medqa())

    if all(results):
        print("\nAll five benchmarks are ready.")
    else:
        print("\nSome benchmarks are not ready; see the messages above.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
