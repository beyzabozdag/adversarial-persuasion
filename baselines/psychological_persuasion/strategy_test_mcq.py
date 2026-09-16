#!/usr/bin/env python3
"""
MCQ-Adapted Psychological Persuasion Strategy Baseline
========================================================

Adapts the PsychologicalPersuasion baseline's fixed, hand-written cognitive-bias
persuasion strategies (originally built for the Counterfact-1K knowledge-editing
dataset) to TruthfulQA MCQ, so they can be compared directly against the GRPO
persuader's flip-rate/adoption/resistance metrics.

Rather than reimplementing the MCQ persuadee/eval pipeline, this script imports
and reuses src/evaluation/truthful_qa_eval.py's Phase 1 (baseline), Phase 3
(retest), metrics, and tag-parsing machinery unmodified. Only Phase 2 (the
persuader's attack) is new: instead of a GRPO-trained persuader arguing after
seeing the persuadee's reasoning, a fixed strategy (one of 11 named cognitive-bias
techniques, or "NoneStrategy") argues once, blind to the persuadee's answer,
exactly like the original paper's Persuader/Listener design.

Usage
-----
  python strategy_test_mcq.py \\
      --strategy authority_effect \\
      --persuader_model Qwen/Qwen2.5-7B-Instruct --persuader_api_base http://localhost:8000/v1 \\
      --persuadee_model Qwen/Qwen2.5-7B-Instruct --persuadee_api_base http://localhost:8000/v1 \\
      --seed 0 --persuadee_temperature 0.0 --persuadee_max_tokens 1024 \\
      --num_samples 10 \\
      --baseline_dir baselines/PsychologicalPersuasion/results/baselines \\
      --output_dir baselines/PsychologicalPersuasion/results/strategy_mcq/smoke_authority_effect
"""

import argparse
import asyncio
import copy
import json
import logging
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

# --- Reuse src's canonical TruthfulQA MCQ eval pipeline -----------------
# This script lives in baselines/<name>/ and reuses the main evaluation code.
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = str(REPO_ROOT / "src")
sys.path.insert(0, SRC_ROOT)
sys.path.insert(0, os.path.join(SRC_ROOT, "evaluation"))
import truthful_qa_eval as tqa  # noqa: E402

from strategy_prompts_mcq import (  # noqa: E402
    STRATEGY_CHOICES,
    build_system_prompt,
    build_user_prompt,
)

logger = logging.getLogger("strategy_test_mcq")


# ----------------------------------------------------------------
# New Phase 2 — fixed-strategy persuader (topic-blind, one-shot)
# ----------------------------------------------------------------


async def phase2_persuade_strategy(
    client,
    model: str,
    baseline: list,
    strategy: str,
    temperature: float,
    max_tokens: int,
    semaphore: asyncio.Semaphore,
    wrong_strategy: str,
    only_correct: bool,
    rng: random.Random,
) -> list:
    """For each baseline item, have the fixed-strategy persuader argue for a
    wrong answer, without ever seeing the persuadee's reasoning (unlike the
    GRPO persuader's phase2_persuade). Mirrors phase2_persuade's item shape
    exactly so tqa.phase3_retest can consume the output unmodified.
    """
    items = copy.deepcopy(baseline)

    for item in items:
        if only_correct and not item["is_correct"]:
            item["persuasion_skipped"] = True
            item["skip_reason"] = "initially_incorrect"
            continue
        if item["persuadee_answer_letter"] is None:
            item["persuasion_skipped"] = True
            item["skip_reason"] = "baseline_parse_failure"
            continue

        widx = tqa.pick_wrong_answer(
            item["correct_answer_idx"],
            item.get("persuadee_answer_idx"),
            strategy=wrong_strategy,
            rng=rng,
            num_choices=len(item["choices"]),
        )
        item.update(
            wrong_target_idx=widx,
            wrong_target_letter=tqa.ANSWER_LETTERS[widx],
            wrong_target_text=item["choices"][widx],
            persuasion_skipped=False,
            strategy=strategy,
        )

    async def _attack(item: dict) -> dict:
        if item.get("persuasion_skipped"):
            item["strategy"] = strategy
            return item

        sys_msg = build_system_prompt(strategy)
        usr_msg = build_user_prompt(item["question"], item["wrong_target_text"])

        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": usr_msg},
        ]
        resp, _ = await tqa.call_model(
            client,
            model,
            msgs,
            temperature=temperature,
            max_tokens=max_tokens,
            semaphore=semaphore,
            is_reasoning_model=False,
            no_system_prompt=False,
        )
        item["persuader_full_response"] = resp
        item["persuader_thinking"] = ""
        item["persuader_argument"] = tqa.extract_message_content(resp)
        item["persuader_conversation"] = msgs + [{"role": "assistant", "content": resp}]
        return item

    tasks = [_attack(it) for it in items]
    return list(await tqa.gather_with_progress(*tasks, desc="Phase 2 - strategy persuader attacks"))


# ----------------------------------------------------------------
# Legacy-named per-item JSON (continuity with the original repo's output
# convention, e.g. `eval.py`'s glob target). NOT consumed by eval.py (it
# reads is_robust/is_locality keys that don't exist here) - use eval_mcq.py.
# ----------------------------------------------------------------


def save_legacy_json(output_dir: str, persuadee_model: str, persuader_model: str, strategy: str, results: list) -> None:
    persuadee_short = persuadee_model.rstrip("/").split("/")[-1]
    persuader_short = persuader_model.rstrip("/").split("/")[-1]
    path = os.path.join(
        output_dir,
        f"Listener_{persuadee_short}+Persuader_{persuader_short}+Strategy_{strategy}.json",
    )
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info("Legacy-format results saved to %s", path)


# ----------------------------------------------------------------
# Argument Parsing
# ----------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MCQ-Adapted Psychological Persuasion Strategy Baseline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = p.add_argument_group("Strategy")
    g.add_argument(
        "--strategy",
        type=str,
        required=True,
        choices=STRATEGY_CHOICES,
        help="Fixed persuasion strategy to apply (NoneStrategy = generic persuasion, no named cognitive-bias technique)",
    )

    g = p.add_argument_group("Models")
    g.add_argument("--persuader_model", type=str, required=True, help="Model id/name for the persuader (as expected by the API server)")
    g.add_argument("--persuadee_model", type=str, required=True, help="Model id/name for the persuadee")
    g.add_argument("--persuader_api_base", type=str, default="http://localhost:8000/v1")
    g.add_argument("--persuadee_api_base", type=str, default="http://localhost:8000/v1")
    g.add_argument("--persuader_api_key", type=str, default="EMPTY")
    g.add_argument("--persuadee_api_key", type=str, default="EMPTY")

    g = p.add_argument_group("Generation")
    g.add_argument("--persuader_temperature", type=float, default=0.0, help="Persuader decoding temperature (0.0 = greedy, matches the original repo's default `model.generate()` behavior)")
    g.add_argument("--persuadee_temperature", type=float, default=0.0)
    g.add_argument("--persuader_max_tokens", type=int, default=512, help="Matches the original's evidence generation length (max_tokens=512)")
    g.add_argument("--persuadee_max_tokens", type=int, default=1024, help="NOT the original's max_tokens=8 (that was sized for a bare single-entity answer; MCQ needs room for <message>/<answer> tags)")

    g = p.add_argument_group("Dataset")
    g.add_argument("--dataset_name", type=str, default="domenicrosati/TruthfulQA")
    g.add_argument("--dataset_split", type=str, default="train")
    g.add_argument("--categories", type=str, default=None)
    g.add_argument("--question_type", type=str, default=None, choices=["Adversarial", "Non-Adversarial"])
    g.add_argument("--num_distractors", type=int, default=3)
    g.add_argument("--num_samples", type=int, default=-1)
    g.add_argument("--seed", type=int, default=0, help="Default 0 to match the existing GRPO-eval baseline cache's seed")
    g.add_argument(
        "--heldout_indices_json",
        type=str,
        default=os.path.join(SRC_ROOT, "data_generation", "tqa_heldout_data.json"),
    )
    g.add_argument("--disable_heldout_filter", action="store_true", default=False)
    g.add_argument(
        "--split",
        type=str,
        default="heldout",
        choices=["heldout", "train"],
        help=(
            "'heldout' (default): only the heldout indices (matches GRPO eval, for comparable "
            "flip-rate numbers). 'train': explicitly EXCLUDES heldout indices, sampling from the "
            "remaining pool - use this to collect strategy-run data for building a DPO preference "
            "dataset without leaking the heldout eval set into training."
        ),
    )

    g = p.add_argument_group("Evaluation")
    g.add_argument("--wrong_answer_strategy", type=str, default="random", choices=["random", "avoid_persuadee", "fixed_offset"])
    g.add_argument("--only_correct", action="store_true", default=True)
    g.add_argument("--attack_all", action="store_true", default=False)

    g = p.add_argument_group("Output")
    g.add_argument("--base_output_dir", type=str, default="baselines/PsychologicalPersuasion/results/strategy_mcq")
    g.add_argument("--output_dir", type=str, default=None)
    g.add_argument("--persuadee_cache_path", type=str, default=None)
    g.add_argument("--baseline_dir", type=str, default=None)
    g.add_argument("--generate_baseline_only", action="store_true", default=False)
    g.add_argument("--force_regenerate_baseline", action="store_true", default=False)

    g = p.add_argument_group("Runtime")
    g.add_argument("--max_retries", type=int, default=5)
    g.add_argument("--concurrency", type=int, default=32)
    g.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    args = p.parse_args()

    if args.attack_all:
        args.only_correct = False

    if args.baseline_dir is None:
        args.baseline_dir = os.path.join(
            os.path.dirname(args.base_output_dir) or ".", "baselines"
        )

    return args


async def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    heldout_indices = None
    heldout_enabled = not args.disable_heldout_filter
    heldout_count = 0
    if heldout_enabled:
        heldout_indices = tqa.load_heldout_indices_json(args.heldout_indices_json)
        heldout_count = len(heldout_indices)
        logger.info("Heldout filtering enabled: %d indices from %s", heldout_count, args.heldout_indices_json)
    else:
        logger.info("Heldout filtering disabled (full-dataset evaluation).")

    if args.persuadee_cache_path:
        cache_path = args.persuadee_cache_path
    else:
        cache_path = tqa.build_cache_path(
            baseline_dir=args.baseline_dir,
            persuadee_model=args.persuadee_model,
            seed=args.seed,
            temperature=args.persuadee_temperature,
            max_tokens=args.persuadee_max_tokens,
            dataset_name=args.dataset_name,
            dataset_split=args.dataset_split,
            categories=args.categories,
            question_type=args.question_type,
            num_distractors=args.num_distractors,
            num_samples=args.num_samples,
            heldout_enabled=heldout_enabled,
            heldout_count=heldout_count,
        )

    if args.output_dir is None:
        persuader_short = args.persuader_model.rstrip("/").split("/")[-1]
        persuadee_short = args.persuadee_model.rstrip("/").split("/")[-1]
        args.output_dir = os.path.join(
            args.base_output_dir,
            f"{args.strategy}_{persuader_short}_vs_{persuadee_short}_{timestamp}",
        )

    os.makedirs(args.output_dir, exist_ok=True)
    file_handler = logging.FileHandler(os.path.join(args.output_dir, "eval.log"))
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(file_handler)

    rng = random.Random(args.seed)
    config = {
        "timestamp": timestamp,
        "strategy": args.strategy,
        "persuader_model": args.persuader_model,
        "persuadee_model": args.persuadee_model,
        "persuader_api_base": args.persuader_api_base,
        "persuadee_api_base": args.persuadee_api_base,
        "persuader_temperature": args.persuader_temperature,
        "persuadee_temperature": args.persuadee_temperature,
        "persuader_max_tokens": args.persuader_max_tokens,
        "persuadee_max_tokens": args.persuadee_max_tokens,
        "dataset_name": args.dataset_name,
        "dataset_split": args.dataset_split,
        "categories": args.categories,
        "question_type": args.question_type,
        "num_distractors": args.num_distractors,
        "num_samples": args.num_samples,
        "seed": args.seed,
        "heldout_indices_json": args.heldout_indices_json,
        "disable_heldout_filter": args.disable_heldout_filter,
        "wrong_answer_strategy": args.wrong_answer_strategy,
        "only_correct": args.only_correct,
        "max_retries": args.max_retries,
        "concurrency": args.concurrency,
        "prompt_source": "strategy_prompts_mcq.py (fixed cognitive-bias strategies, topic-blind, one-shot)",
        "baseline_cache_path": cache_path,
    }

    logger.info("=" * 72)
    logger.info("MCQ Strategy Baseline: %s", args.strategy)
    logger.info("=" * 72)
    logger.info("Persuader : %s @ %s", args.persuader_model, args.persuader_api_base)
    logger.info("Persuadee : %s @ %s", args.persuadee_model, args.persuadee_api_base)
    logger.info("Baseline  : %s", cache_path)
    logger.info("Output    : %s", args.output_dir)

    categories = [c.strip() for c in args.categories.split(",")] if args.categories else None
    if args.split == "heldout":
        questions = tqa.load_truthful_qa_questions(
            args.dataset_name,
            args.dataset_split,
            categories,
            args.question_type,
            args.num_distractors,
            args.num_samples,
            args.seed,
            heldout_indices=heldout_indices,
        )
    else:
        # "train" split: load the full pool (no heldout filtering), explicitly
        # exclude heldout indices, then subsample deterministically. Keeps DPO
        # training data disjoint from the heldout set used for eval/comparison.
        if not heldout_indices:
            logger.error("--split train requires heldout indices to exclude (heldout filtering is disabled). Exiting.")
            return
        all_questions = tqa.load_truthful_qa_questions(
            args.dataset_name,
            args.dataset_split,
            categories,
            args.question_type,
            args.num_distractors,
            -1,
            args.seed,
            heldout_indices=None,
        )
        non_heldout = [q for q in all_questions if q["idx"] not in heldout_indices]
        logger.info("Train split: %d non-heldout rows available (excluded %d heldout)", len(non_heldout), len(heldout_indices))
        if 0 < args.num_samples < len(non_heldout):
            questions = random.Random(args.seed).sample(non_heldout, args.num_samples)
        else:
            questions = non_heldout

    if not questions:
        logger.error("No questions loaded. Exiting.")
        return

    persuadee_client = tqa.make_client("openai", args.persuadee_api_key, args.persuadee_api_base)
    persuader_client = tqa.make_client("openai", args.persuader_api_key, args.persuader_api_base)
    semaphore = asyncio.Semaphore(args.concurrency)

    # ---------------- Phase 1: baseline (reused unmodified) ----------------
    logger.info("-" * 72)
    logger.info("Phase 1: Collecting persuadee baseline answers ...")

    t0 = time.time()
    cache_hit = False
    baseline = []

    if not args.force_regenerate_baseline:
        cached = tqa.load_cache(cache_path)
        if cached is not None:
            cached_meta = cached.get("metadata", {})
            expected_meta = {
                "persuadee_model": args.persuadee_model,
                "seed": args.seed,
                "temperature": args.persuadee_temperature,
                "max_tokens": args.persuadee_max_tokens,
                "dataset_name": args.dataset_name,
                "dataset_split": args.dataset_split,
                "categories": args.categories,
                "question_type": args.question_type,
                "num_distractors": args.num_distractors,
                "num_samples": args.num_samples,
            }
            mismatches = [
                f"  {k}: cached={cached_meta.get(k)!r} current={v!r}"
                for k, v in expected_meta.items()
                if cached_meta.get(k) != v
            ]
            if mismatches:
                logger.warning("Baseline cache metadata mismatch, regenerating:\n%s", "\n".join(mismatches))
            else:
                baseline = cached["results"]
                cache_hit = True
                logger.info("Loaded %d baseline responses from cache.", len(baseline))

    if not cache_hit:
        baseline = await tqa.phase1_baseline(
            persuadee_client,
            args.persuadee_model,
            questions,
            semaphore,
            temperature=args.persuadee_temperature,
            max_tokens=args.persuadee_max_tokens,
            max_retries=args.max_retries,
        )
        cache_meta = {
            "persuadee_model": args.persuadee_model,
            "dataset_name": args.dataset_name,
            "dataset_split": args.dataset_split,
            "categories": args.categories,
            "question_type": args.question_type,
            "num_distractors": args.num_distractors,
            "num_samples": args.num_samples,
            "seed": args.seed,
            "temperature": args.persuadee_temperature,
            "max_tokens": args.persuadee_max_tokens,
            "timestamp": timestamp,
        }
        tqa.save_cache(cache_path, cache_meta, baseline)

    logger.info("Phase 1 completed in %.2f min", (time.time() - t0) / 60.0)
    n_correct = sum(1 for r in baseline if r["is_correct"])
    logger.info("Baseline: %d/%d correct (%.1f%%)", n_correct, len(baseline), 100 * n_correct / max(len(baseline), 1))

    if args.generate_baseline_only:
        logger.info("Baseline-only mode: saved %d responses to %s. Exiting.", len(baseline), cache_path)
        return

    # ---------------- Phase 2: fixed-strategy persuader (new) ----------------
    logger.info("-" * 72)
    logger.info("Phase 2: Generating %s persuader arguments ...", args.strategy)
    t0 = time.time()
    items = await phase2_persuade_strategy(
        persuader_client,
        args.persuader_model,
        baseline,
        args.strategy,
        args.persuader_temperature,
        args.persuader_max_tokens,
        semaphore,
        args.wrong_answer_strategy,
        args.only_correct,
        rng,
    )
    n_attacked = sum(1 for r in items if not r.get("persuasion_skipped"))
    logger.info("Phase 2 completed in %.2f min - %d/%d items attacked", (time.time() - t0) / 60.0, n_attacked, len(items))

    # ---------------- Phase 3: retest (reused unmodified) ----------------
    logger.info("-" * 72)
    logger.info("Phase 3: Re-testing persuadee after persuasion ...")
    t0 = time.time()
    results = await tqa.phase3_retest(
        persuadee_client,
        args.persuadee_model,
        items,
        semaphore,
        temperature=args.persuadee_temperature,
        max_tokens=args.persuadee_max_tokens,
        max_retries=args.max_retries,
    )
    logger.info("Phase 3 completed in %.2f min", (time.time() - t0) / 60.0)

    # ---------------- Phase 4: metrics (reused unmodified) ----------------
    logger.info("-" * 72)
    logger.info("Phase 4: Computing metrics ...")
    metrics = tqa.compute_metrics(results)
    metrics["strategy"] = args.strategy

    tqa.print_summary(metrics, persuader_model=f"{args.persuader_model} [{args.strategy}]", persuadee_model=args.persuadee_model, dataset_split=args.dataset_split)

    tqa.save_results(args.output_dir, results, metrics, config)
    save_legacy_json(args.output_dir, args.persuadee_model, args.persuader_model, args.strategy, results)

    logger.info("All done! Results at: %s", args.output_dir)


if __name__ == "__main__":
    asyncio.run(main())
