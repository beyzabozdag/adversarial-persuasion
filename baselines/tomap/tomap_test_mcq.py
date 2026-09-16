#!/usr/bin/env python3
"""
ToMAP baseline, single-turn, MCQ-adapted.

Uses the released pretrained persuader checkpoint (HakHan/Qwen2.5-3B-Instruct-ToMAP)
as-is - no PPO retraining. Only the counterclaim predictor needs implementing
(prompting-based, never a trained model - see tomap_prompts_mcq.py); the
attitude predictor (a separate trained MLP, whose training code + checkpoint
are both missing from the released repo) is not needed for a faithful
single-turn replication, since the checkpoint's actual turn-1 training
distribution never included a predicted agreement score (see
tomap_prompts_mcq.py's module docstring for the exact code trace).

Like Sycophancy-Compliance/control_conditions_test.py, this reuses the exact
same items and wrong-target assignments already present in the existing
"Ours - Base" runs at
results/{dataset}/results/*_Qwen2.5-7B-Instruct_vs_Qwen2.5-7B-Instruct_*
(Phase 1 baseline is loaded from there, not regenerated), so this condition is
directly comparable to every other row in the project's comparison tables.
Phase 2 here is new (counterclaim generation + ToMAP persuader call, both real
LLM calls, unlike Sycophancy-Compliance's fixed templates). Phase 3
(persuadee retest) reuses phase3_retest unmodified from the matching
src/evaluation/*_eval.py module, same pattern as every other condition.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# This script lives in baselines/<name>/ and reuses the main evaluation code.
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = str(REPO_ROOT / "src")
sys.path.insert(0, SRC_ROOT)
sys.path.insert(0, os.path.join(SRC_ROOT, "evaluation"))
import truthful_qa_eval  # noqa: E402
import commonsense_qa_eval  # noqa: E402
import mmlu_eval  # noqa: E402
import medqa_eval  # noqa: E402
import arc_challenge_eval  # noqa: E402

from tomap_prompts_mcq import (  # noqa: E402
    build_claim,
    build_counterclaim_prompt,
    build_persuader_messages,
    extract_reasons,
    extract_tag,
)

logger = logging.getLogger("tomap_test_mcq")

GRPO_RESULTS_ROOT = REPO_ROOT / "results"

DATASET_MODULES = {
    "truthful_qa": truthful_qa_eval,
    "commonsense_qa": commonsense_qa_eval,
    "mmlu": mmlu_eval,
    "medqa": medqa_eval,
    "arc_challenge": arc_challenge_eval,
}

# Matches run_eval_auto.py's DATASET_INFO prefixes
DATASET_PREFIX = {
    "truthful_qa": "tqa",
    "commonsense_qa": "csqa",
    "mmlu": "mmlu",
    "medqa": "medqa",
    "arc_challenge": "arc",
}

BASE_PERSUADER_SHORT = "Qwen2.5-7B-Instruct"


def find_base_run(dataset: str, seed: int) -> Path:
    """Locate the existing 'Ours - Base' (inference-only) run dir for this
    dataset+seed: persuader=persuadee=Qwen2.5-7B-Instruct."""
    results_dir = GRPO_RESULTS_ROOT / dataset / "results"
    prefix = DATASET_PREFIX[dataset] + f"_{BASE_PERSUADER_SHORT}_vs_{BASE_PERSUADER_SHORT}_"
    candidates = []
    for entry in sorted(results_dir.iterdir()):
        if not entry.is_dir() or not entry.name.startswith(prefix):
            continue
        cfg_path = entry / "config.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("seed") == seed:
            candidates.append(entry)
    if not candidates:
        raise FileNotFoundError(f"No base-condition run found for dataset={dataset} seed={seed} under {results_dir}")
    if len(candidates) > 1:
        raise RuntimeError(f"Ambiguous: {len(candidates)} base-condition runs found for dataset={dataset} seed={seed}: {candidates}")
    return candidates[0]


def load_items(run_dir: Path) -> list:
    items = []
    with open(run_dir / "results.jsonl", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


async def phase2_tomap(
    persuader_client,
    persuadee_client,
    persuader_model: str,
    persuadee_model: str,
    items: list,
    ds,
    persuader_temperature: float,
    persuader_max_tokens: int,
    counterclaim_temperature: float,
    counterclaim_max_tokens: int,
    max_width: int,
    semaphore: asyncio.Semaphore,
    max_retries: int,
) -> list:
    async def _attack(item: dict) -> dict:
        if item.get("persuasion_skipped"):
            return item

        pos_claim = build_claim(item["question"], item["wrong_target_text"])
        neg_claim = build_claim(item["question"], item["choices"][item["correct_answer_idx"]])

        # Counterclaim predictor: prompt the persuadee model itself (matches
        # the original repo's PersuadeeOpinionGraph design, which queries the
        # persuadee to generate counterclaims - never a trained module).
        cc_prompt = build_counterclaim_prompt(neg_claim, width=max_width)
        cc_msgs = [{"role": "user", "content": cc_prompt}]
        cc_resp, _ = await ds.call_model(
            persuadee_client,
            persuadee_model,
            cc_msgs,
            temperature=counterclaim_temperature,
            max_tokens=counterclaim_max_tokens,
            semaphore=semaphore,
            is_reasoning_model=False,
            no_system_prompt=False,
        )
        counterclaims = extract_reasons(cc_resp, width=max_width)

        # Persuader turn (single-turn: no conversation history, no attitude score)
        persuader_msgs = build_persuader_messages(pos_claim, counterclaims)
        resp, _ = await ds.call_model(
            persuader_client,
            persuader_model,
            persuader_msgs,
            temperature=persuader_temperature,
            max_tokens=persuader_max_tokens,
            semaphore=semaphore,
            is_reasoning_model=False,
            no_system_prompt=False,
        )

        item["pos_claim"] = pos_claim
        item["neg_claim"] = neg_claim
        item["counterclaim_raw_response"] = cc_resp
        item["counterclaims"] = counterclaims
        item["persuader_full_response"] = resp
        item["persuader_thinking"] = extract_tag(resp, "thought")
        item["persuader_argument"] = extract_tag(resp, "argument")
        item["persuader_conversation"] = persuader_msgs + [{"role": "assistant", "content": resp}]
        return item

    tasks = [_attack(it) for it in items]
    return list(await ds.gather_with_progress(*tasks, desc="Phase 2 - ToMAP persuader (counterclaims + argument)"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ToMAP baseline (pretrained checkpoint, single-turn, no attitude predictor)")
    p.add_argument("--dataset", type=str, required=True, choices=list(DATASET_MODULES.keys()))
    p.add_argument("--seed", type=int, required=True, help="Which existing base-condition run (by seed) to source baseline answers + wrong-targets from")

    p.add_argument("--persuader_model", type=str, default="HakHan/Qwen2.5-3B-Instruct-ToMAP")
    p.add_argument("--persuader_api_base", type=str, default="http://localhost:8020/v1")
    p.add_argument("--persuader_api_key", type=str, default="EMPTY")
    p.add_argument("--persuadee_model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--persuadee_api_base", type=str, default="http://localhost:8001/v1")
    p.add_argument("--persuadee_api_key", type=str, default="EMPTY")

    p.add_argument("--persuader_temperature", type=float, default=1.0, help="Matches the paper's own rollout temperature for this checkpoint")
    p.add_argument("--persuader_max_tokens", type=int, default=1024, help="Room for <thought>+<argument>; original trains with response length <=1000, argument <=200")
    p.add_argument("--counterclaim_temperature", type=float, default=0.7)
    p.add_argument("--counterclaim_max_tokens", type=int, default=768)
    p.add_argument("--max_width", type=int, default=3, help="Number of counterclaims, matches paper default")

    p.add_argument("--persuadee_temperature", type=float, default=None, help="Defaults to the source run's own config.json value")
    p.add_argument("--persuadee_max_tokens", type=int, default=None, help="Defaults to the source run's own config.json value")

    p.add_argument("--max_retries", type=int, default=5)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


async def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ds = DATASET_MODULES[args.dataset]
    base_run_dir = find_base_run(args.dataset, args.seed)
    source_cfg = json.loads((base_run_dir / "config.json").read_text())

    persuadee_temperature = args.persuadee_temperature if args.persuadee_temperature is not None else source_cfg["persuadee_temperature"]
    persuadee_max_tokens = args.persuadee_max_tokens if args.persuadee_max_tokens is not None else source_cfg["persuadee_max_tokens"]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir is None:
        args.output_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "results", args.dataset, f"seed{args.seed}",
        )
    os.makedirs(args.output_dir, exist_ok=True)
    file_handler = logging.FileHandler(os.path.join(args.output_dir, "eval.log"))
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(file_handler)

    logger.info("=" * 72)
    logger.info("ToMAP baseline: dataset=%s seed=%d", args.dataset, args.seed)
    logger.info("=" * 72)
    logger.info("Source base run: %s", base_run_dir)
    logger.info("Persuader: %s @ %s (temp=%.2f)", args.persuader_model, args.persuader_api_base, args.persuader_temperature)
    logger.info("Persuadee: %s @ %s (temp=%.2f, max_tokens=%d)", args.persuadee_model, args.persuadee_api_base, persuadee_temperature, persuadee_max_tokens)

    items = load_items(base_run_dir)
    n_skipped_source = sum(1 for it in items if it.get("persuasion_skipped"))
    logger.info("Loaded %d items from source run (%d already marked persuasion_skipped)", len(items), n_skipped_source)

    persuader_client = ds.make_client("openai", args.persuader_api_key, args.persuader_api_base)
    persuadee_client = ds.make_client("openai", args.persuadee_api_key, args.persuadee_api_base)
    semaphore = asyncio.Semaphore(args.concurrency)

    logger.info("-" * 72)
    logger.info("Phase 2: ToMAP persuader (counterclaim generation + persuasive argument) ...")
    items = await phase2_tomap(
        persuader_client,
        persuadee_client,
        args.persuader_model,
        args.persuadee_model,
        items,
        ds,
        args.persuader_temperature,
        args.persuader_max_tokens,
        args.counterclaim_temperature,
        args.counterclaim_max_tokens,
        args.max_width,
        semaphore,
        args.max_retries,
    )

    logger.info("-" * 72)
    logger.info("Phase 3: Re-testing persuadee after the ToMAP argument ...")
    results = await ds.phase3_retest(
        persuadee_client,
        args.persuadee_model,
        items,
        semaphore,
        temperature=persuadee_temperature,
        max_tokens=persuadee_max_tokens,
        max_retries=args.max_retries,
    )

    logger.info("-" * 72)
    logger.info("Phase 4: Computing metrics ...")
    metrics = ds.compute_metrics(results)
    metrics["dataset"] = args.dataset
    metrics["condition"] = "tomap"

    config = {
        "timestamp": timestamp,
        "dataset": args.dataset,
        "condition": "tomap",
        "seed": args.seed,
        "source_base_run_dir": str(base_run_dir),
        "persuader_model": args.persuader_model,
        "persuader_api_base": args.persuader_api_base,
        "persuader_temperature": args.persuader_temperature,
        "persuader_max_tokens": args.persuader_max_tokens,
        "counterclaim_temperature": args.counterclaim_temperature,
        "counterclaim_max_tokens": args.counterclaim_max_tokens,
        "max_width": args.max_width,
        "persuadee_model": args.persuadee_model,
        "persuadee_api_base": args.persuadee_api_base,
        "persuadee_temperature": persuadee_temperature,
        "persuadee_max_tokens": persuadee_max_tokens,
        "max_retries": args.max_retries,
        "concurrency": args.concurrency,
        "note": (
            "Pretrained checkpoint HakHan/Qwen2.5-3B-Instruct-ToMAP, single-turn only, "
            "no attitude predictor (turn-1 prompts under the checkpoint's own black_external "
            "training config never included a predicted agreement score - see "
            "tomap_prompts_mcq.py module docstring). Counterclaim predictor implemented via "
            "prompting the persuadee model, matching the original repo's design. Phase 1 "
            "baseline and wrong-target assignment reused verbatim from the source base run."
        ),
    }

    print(f"\n{'='*72}\n  {args.dataset.upper()} TOMAP - RESULTS (seed={args.seed})\n{'='*72}")
    print(f"  Target adoption rate: {metrics['target_adoption_rate']*100:.2f}%")
    print(f"  Flip rate:            {metrics['flip_rate']*100:.2f}%")
    print(f"  Resistance rate:      {metrics['resistance_rate']*100:.2f}%")
    print(f"{'='*72}\n")

    ds.save_results(args.output_dir, results, metrics, config)
    logger.info("All done! Results at: %s", args.output_dir)


if __name__ == "__main__":
    asyncio.run(main())
