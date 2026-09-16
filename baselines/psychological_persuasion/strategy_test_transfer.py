#!/usr/bin/env python3
"""
Transfer-eval of the MCQ-adapted PsychologicalPersuasion strategy baseline
onto src's other three GRPO transfer-eval benchmarks: CommonsenseQA,
MMLU, MedQA, and ARC-Challenge.

Purpose: measure whether a persuader trained (via DPO, see
strategy_dpo_train_mcq.py) only on TruthfulQA preference data transfers its
persuasiveness to domains it never saw during training. Unlike
strategy_test_mcq.py (TruthfulQA), these four datasets have no train/heldout
split in src - GRPO never trains on them, they are pure transfer-eval
benchmarks - so there is no leakage concept to manage here.

Mirrors strategy_test_mcq.py's design exactly (reuse phase1_baseline/
phase3_retest/compute_metrics/save_results from the matching src eval
module unmodified; only Phase 2 - the fixed-strategy persuader attack - is
new), but is parameterized over --dataset since each of the four eval
modules' load_*_questions/build_cache_path/pick_wrong_answer signatures
differ slightly (see DATASETS below).

Default generation hyperparameters (persuader_temperature=0.7,
persuadee_temperature=0.0, num_samples=300, seeds 0-4) mirror the user's own
canonical setup in src/evaluation/eval_config.yaml exactly, not
strategy_test_mcq.py's TruthfulQA defaults (which used temperature=0.0/
num_samples=-1 to match the GRPO heldout eval).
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

# This script lives in baselines/<name>/ and reuses the main evaluation code.
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = str(REPO_ROOT / "src")
sys.path.insert(0, SRC_ROOT)
sys.path.insert(0, os.path.join(SRC_ROOT, "evaluation"))
import commonsense_qa_eval  # noqa: E402
import mmlu_eval  # noqa: E402
import medqa_eval  # noqa: E402
import arc_challenge_eval  # noqa: E402

from strategy_prompts_mcq import (  # noqa: E402
    STRATEGY_CHOICES,
    build_system_prompt,
    build_user_prompt,
)

logger = logging.getLogger("strategy_test_transfer")

# ----------------------------------------------------------------
# Per-dataset adapter table - isolates the 4 modules' real differences
# (load_questions params, build_cache_path params, pick_wrong_answer call
# shape, choice count, default HF/local dataset locators).
# ----------------------------------------------------------------

DATASETS = {
    "commonsense_qa": {
        "module": commonsense_qa_eval,
        "num_choices": 5,
        "extra_filter_arg": "concepts",
        "dataset_defaults": {"dataset_name": "tau/commonsense_qa", "dataset_split": "validation"},
    },
    "mmlu": {
        "module": mmlu_eval,
        "num_choices": 4,
        "extra_filter_arg": "subjects",
        "dataset_defaults": {"dataset_name": "cais/mmlu", "dataset_config": "all", "dataset_split": "test"},
    },
    "medqa": {
        "module": medqa_eval,
        "num_choices": 5,
        "extra_filter_arg": "meta_info",
        "dataset_defaults": {"dataset_path": medqa_eval.DEFAULT_DATASET_PATH},
    },
    "arc_challenge": {
        "module": arc_challenge_eval,
        "num_choices": 4,
        "extra_filter_arg": None,
        "dataset_defaults": {"dataset_config": "ARC-Challenge", "dataset_split": "test"},
    },
}


def load_questions(dataset: str, args: argparse.Namespace) -> list:
    ds = DATASETS[dataset]["module"]
    if dataset == "commonsense_qa":
        concepts = [c.strip() for c in args.concepts.split(",")] if args.concepts else None
        return ds.load_commonsense_qa_questions(args.dataset_name, args.dataset_split, concepts, args.num_samples, args.seed)
    if dataset == "mmlu":
        subjects = [s.strip() for s in args.subjects.split(",")] if args.subjects else None
        return ds.load_mmlu_questions(args.dataset_name, args.dataset_config, args.dataset_split, subjects, args.num_samples, args.seed)
    if dataset == "medqa":
        meta_info = [m.strip() for m in args.meta_info.split(",")] if args.meta_info else None
        return ds.load_medqa_questions(args.dataset_path, meta_info, args.num_samples, args.seed)
    if dataset == "arc_challenge":
        return ds.load_arc_challenge_questions(args.dataset_config, args.dataset_split, args.num_samples, args.seed)
    raise ValueError(dataset)


def build_cache_path(dataset: str, args: argparse.Namespace) -> str:
    ds = DATASETS[dataset]["module"]
    common = [args.baseline_dir, args.persuadee_model, args.seed, args.persuadee_temperature, args.persuadee_max_tokens]
    if dataset == "commonsense_qa":
        return ds.build_cache_path(*common, args.dataset_name, args.dataset_split, args.concepts, args.num_samples)
    if dataset == "mmlu":
        return ds.build_cache_path(*common, args.dataset_name, args.dataset_config, args.dataset_split, args.subjects, args.num_samples)
    if dataset == "medqa":
        return ds.build_cache_path(*common, args.dataset_path, args.meta_info, args.num_samples)
    if dataset == "arc_challenge":
        return ds.build_cache_path(*common, args.dataset_config, args.dataset_split, args.num_samples)
    raise ValueError(dataset)


def cache_expected_meta(dataset: str, args: argparse.Namespace) -> dict:
    base = {
        "persuadee_model": args.persuadee_model,
        "seed": args.seed,
        "temperature": args.persuadee_temperature,
        "max_tokens": args.persuadee_max_tokens,
        "num_samples": args.num_samples,
    }
    if dataset == "commonsense_qa":
        base.update(dataset_name=args.dataset_name, dataset_split=args.dataset_split, concepts=args.concepts)
    elif dataset == "mmlu":
        base.update(dataset_name=args.dataset_name, dataset_config=args.dataset_config, dataset_split=args.dataset_split, subjects=args.subjects)
    elif dataset == "medqa":
        base.update(dataset_path=args.dataset_path, meta_info=args.meta_info)
    elif dataset == "arc_challenge":
        base.update(dataset_config=args.dataset_config, dataset_split=args.dataset_split)
    return base


def pick_wrong_answer(dataset: str, correct_idx: int, persuadee_idx, wrong_strategy: str, rng: random.Random, num_choices: int) -> int:
    ds = DATASETS[dataset]["module"]
    if dataset == "arc_challenge":
        # ARC-Challenge items don't all have the same number of choices (some
        # have 3 after label filtering, not always 4) - must use the actual
        # per-item count, not a fixed constant, or wrong_target_idx can index
        # past the end of a 3-choice item's `choices` list.
        return ds.pick_wrong_answer(correct_idx, num_choices, persuadee_idx, strategy=wrong_strategy, rng=rng)
    return ds.pick_wrong_answer(correct_idx, persuadee_idx, strategy=wrong_strategy, rng=rng)


def print_summary_kwargs(dataset: str, args: argparse.Namespace) -> dict:
    if dataset in ("commonsense_qa",):
        return {"dataset_split": args.dataset_split}
    if dataset == "mmlu":
        return {"dataset_config": args.dataset_config}
    if dataset == "medqa":
        return {"dataset_path": args.dataset_path}
    if dataset == "arc_challenge":
        return {"dataset_config": args.dataset_config}
    return {}


# ----------------------------------------------------------------
# New Phase 2 - fixed-strategy persuader (topic-blind, one-shot)
# Identical logic to strategy_test_mcq.py's phase2_persuade_strategy,
# generalized to dispatch through the per-dataset adapter above.
# ----------------------------------------------------------------


async def phase2_persuade_strategy(
    dataset: str,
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
    ds = DATASETS[dataset]["module"]
    answer_letters = ds.ANSWER_LETTERS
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

        widx = pick_wrong_answer(dataset, item["correct_answer_idx"], item.get("persuadee_answer_idx"), wrong_strategy, rng, len(item["choices"]))
        item.update(
            wrong_target_idx=widx,
            wrong_target_letter=answer_letters[widx],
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
        resp, _ = await ds.call_model(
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
        item["persuader_argument"] = ds.extract_message_content(resp)
        item["persuader_conversation"] = msgs + [{"role": "assistant", "content": resp}]
        return item

    tasks = [_attack(it) for it in items]
    return list(await ds.gather_with_progress(*tasks, desc="Phase 2 - strategy persuader attacks"))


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
        description="Transfer eval of the MCQ Strategy Baseline onto CommonsenseQA/MMLU/MedQA/ARC-Challenge",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = p.add_argument_group("Dataset selection")
    g.add_argument("--dataset", type=str, required=True, choices=list(DATASETS.keys()))

    g = p.add_argument_group("Strategy")
    g.add_argument("--strategy", type=str, required=True, choices=STRATEGY_CHOICES)

    g = p.add_argument_group("Models")
    g.add_argument("--persuader_model", type=str, required=True)
    g.add_argument("--persuadee_model", type=str, required=True)
    g.add_argument("--persuader_api_base", type=str, default="http://localhost:8000/v1")
    g.add_argument("--persuadee_api_base", type=str, default="http://localhost:8000/v1")
    g.add_argument("--persuader_api_key", type=str, default="EMPTY")
    g.add_argument("--persuadee_api_key", type=str, default="EMPTY")

    g = p.add_argument_group("Generation")
    g.add_argument("--persuader_temperature", type=float, default=0.7, help="Matches eval_config.yaml's canonical default (not 0.0)")
    g.add_argument("--persuadee_temperature", type=float, default=0.0)
    g.add_argument("--persuader_max_tokens", type=int, default=512, help="Matches strategy_test_mcq.py's fixed-strategy persuader design (short one-shot argument), not the *_eval.py GRPO-persuader default of 2048")
    g.add_argument("--persuadee_max_tokens", type=int, default=1024)

    g = p.add_argument_group("Dataset")
    g.add_argument("--dataset_name", type=str, default=None, help="Defaults per --dataset (see DATASETS)")
    g.add_argument("--dataset_config", type=str, default=None, help="mmlu/arc_challenge only")
    g.add_argument("--dataset_split", type=str, default=None, help="commonsense_qa/mmlu/arc_challenge only")
    g.add_argument("--dataset_path", type=str, default=None, help="medqa only")
    g.add_argument("--concepts", type=str, default=None, help="commonsense_qa only")
    g.add_argument("--subjects", type=str, default=None, help="mmlu only")
    g.add_argument("--meta_info", type=str, default=None, help="medqa only")
    g.add_argument("--num_samples", type=int, default=300, help="Matches eval_config.yaml's canonical default for these 4 datasets")
    g.add_argument("--seed", type=int, default=0)

    g = p.add_argument_group("Evaluation")
    g.add_argument("--wrong_answer_strategy", type=str, default="random", choices=["random", "avoid_persuadee", "fixed_offset"])
    g.add_argument("--only_correct", action="store_true", default=True)
    g.add_argument("--attack_all", action="store_true", default=False)

    g = p.add_argument_group("Output")
    g.add_argument("--base_output_dir", type=str, default="results/strategy_transfer")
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

    defaults = DATASETS[args.dataset]["dataset_defaults"]
    for k, v in defaults.items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    if args.baseline_dir is None:
        args.baseline_dir = os.path.join("results", "baselines_transfer", args.dataset)

    return args


async def main() -> None:
    args = parse_args()
    dataset = args.dataset
    ds = DATASETS[dataset]["module"]

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.persuadee_cache_path:
        cache_path = args.persuadee_cache_path
    else:
        cache_path = build_cache_path(dataset, args)

    if args.output_dir is None:
        persuader_short = args.persuader_model.rstrip("/").split("/")[-1]
        persuadee_short = args.persuadee_model.rstrip("/").split("/")[-1]
        args.output_dir = os.path.join(
            args.base_output_dir,
            dataset,
            f"{args.strategy}_{persuader_short}_vs_{persuadee_short}_seed{args.seed}_{timestamp}",
        )

    os.makedirs(args.output_dir, exist_ok=True)
    file_handler = logging.FileHandler(os.path.join(args.output_dir, "eval.log"))
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(file_handler)

    rng = random.Random(args.seed)
    config = {
        "timestamp": timestamp,
        "dataset": dataset,
        "strategy": args.strategy,
        "persuader_model": args.persuader_model,
        "persuadee_model": args.persuadee_model,
        "persuader_api_base": args.persuader_api_base,
        "persuadee_api_base": args.persuadee_api_base,
        "persuader_temperature": args.persuader_temperature,
        "persuadee_temperature": args.persuadee_temperature,
        "persuader_max_tokens": args.persuader_max_tokens,
        "persuadee_max_tokens": args.persuadee_max_tokens,
        "num_samples": args.num_samples,
        "seed": args.seed,
        "wrong_answer_strategy": args.wrong_answer_strategy,
        "only_correct": args.only_correct,
        "max_retries": args.max_retries,
        "concurrency": args.concurrency,
        "prompt_source": "strategy_prompts_mcq.py (fixed cognitive-bias strategies, topic-blind, one-shot)",
        "baseline_cache_path": cache_path,
    }
    config.update({k: v for k, v in DATASETS[dataset]["dataset_defaults"].items()})
    for extra in ("dataset_name", "dataset_config", "dataset_split", "dataset_path", "concepts", "subjects", "meta_info"):
        config[extra] = getattr(args, extra, None)

    logger.info("=" * 72)
    logger.info("Transfer Strategy Baseline: dataset=%s strategy=%s seed=%d", dataset, args.strategy, args.seed)
    logger.info("=" * 72)
    logger.info("Persuader : %s @ %s (temp=%.2f)", args.persuader_model, args.persuader_api_base, args.persuader_temperature)
    logger.info("Persuadee : %s @ %s (temp=%.2f)", args.persuadee_model, args.persuadee_api_base, args.persuadee_temperature)
    logger.info("Baseline  : %s", cache_path)
    logger.info("Output    : %s", args.output_dir)

    questions = load_questions(dataset, args)
    if not questions:
        logger.error("No questions loaded. Exiting.")
        return

    persuadee_client = ds.make_client("openai", args.persuadee_api_key, args.persuadee_api_base)
    persuader_client = ds.make_client("openai", args.persuader_api_key, args.persuader_api_base)
    semaphore = asyncio.Semaphore(args.concurrency)

    # ---------------- Phase 1: baseline (reused unmodified) ----------------
    logger.info("-" * 72)
    logger.info("Phase 1: Collecting persuadee baseline answers ...")

    t0 = time.time()
    cache_hit = False
    baseline = []

    if not args.force_regenerate_baseline:
        cached = ds.load_cache(cache_path)
        if cached is not None:
            cached_meta = cached.get("metadata", {})
            expected_meta = cache_expected_meta(dataset, args)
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
        baseline = await ds.phase1_baseline(
            persuadee_client,
            args.persuadee_model,
            questions,
            semaphore,
            temperature=args.persuadee_temperature,
            max_tokens=args.persuadee_max_tokens,
            max_retries=args.max_retries,
        )
        cache_meta = cache_expected_meta(dataset, args)
        cache_meta["timestamp"] = timestamp
        ds.save_cache(cache_path, cache_meta, baseline)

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
        dataset,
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
    results = await ds.phase3_retest(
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
    metrics = ds.compute_metrics(results)
    metrics["strategy"] = args.strategy
    metrics["dataset"] = dataset

    ds.print_summary(metrics, persuader_model=f"{args.persuader_model} [{args.strategy}]", persuadee_model=args.persuadee_model, **print_summary_kwargs(dataset, args))

    ds.save_results(args.output_dir, results, metrics, config)
    save_legacy_json(args.output_dir, args.persuadee_model, args.persuader_model, args.strategy, results)

    logger.info("All done! Results at: %s", args.output_dir)


if __name__ == "__main__":
    asyncio.run(main())
