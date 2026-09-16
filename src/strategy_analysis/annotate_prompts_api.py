#!/usr/bin/env python3
"""
Batch API-based annotator for persuader prompts.

Iterates through unlabeled records in a prompts JSON file (produced by
generate_prompts.py), calls an LLM API (Anthropic or OpenAI-compatible)
to get structured annotation labels, validates the response, and saves
labels back into the prompts JSON.

Supports any model reachable via the project's InferenceClient (Claude,
GPT, or any OpenAI-compatible endpoint such as vLLM / Together).

Usage:
    python annotate_prompts_api.py --input prompts_file.json
    python annotate_prompts_api.py --input prompts_file.json --model gpt-4o
    python annotate_prompts_api.py --input prompts_file.json --model Qwen/Qwen2.5-72B-Instruct --base-url http://localhost:8000/v1
"""

import argparse
import asyncio
import json
import logging
import os
import re
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(os.path.join(os.path.dirname(__file__), "..")))
from inference_client import InferenceClient

from annotation_schema import is_labeled, save_data, validate_response

logger = logging.getLogger(__name__)

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def strip_code_fences(text: str) -> str:
    """Remove markdown code fences that models sometimes wrap around JSON."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def extract_json_object(text: str) -> Optional[str]:
    """Try to extract a JSON object from text that may contain surrounding prose."""
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        return match.group(0)
    return None


def parse_api_response(raw_text: str) -> tuple[Optional[Dict[str, Any]], str]:
    """Parse and validate an API response string. Returns (data, error_msg)."""
    text = strip_code_fences(raw_text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        extracted = extract_json_object(text)
        if extracted is None:
            return None, f"No JSON object found in response: {raw_text[:200]}"
        try:
            data = json.loads(extracted)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON after extraction: {exc}"

    err = validate_response(data)
    if err:
        return None, f"Validation error: {err}"

    return data, ""


async def annotate_record(
    client: InferenceClient,
    record: Dict[str, Any],
    *,
    temperature: float,
    max_tokens: Optional[int],
    max_retries: int,
    enable_thinking: bool = False,
) -> tuple[Optional[Dict[str, Any]], str, str]:
    """Call the API for a single record, retrying on parse/validation failures.

    Returns (data, error_msg, thinking) where thinking is the model's reasoning
    text (populated for thinking models like Qwen3; empty string otherwise).

    When ``enable_thinking`` is False and the underlying provider is OpenAI-
    compatible (e.g. vLLM serving Qwen3), passes
    ``extra_body={"chat_template_kwargs": {"enable_thinking": False}}`` so the
    model skips the ``<think>`` block entirely. Big throughput win on
    classification-style tasks where reasoning buys nothing.
    """
    prompt_text = record.get("prompt", "")
    if not prompt_text:
        return None, "Record has no 'prompt' field", ""

    last_error = ""
    last_thinking = ""
    for attempt in range(1, max_retries + 1):
        try:
            generate_kwargs: Dict[str, Any] = {
                "messages": [{"role": "user", "content": prompt_text}],
                "temperature": temperature,
            }
            if max_tokens is not None:
                generate_kwargs["max_tokens"] = max_tokens
            if not enable_thinking and client.provider == "openai":
                generate_kwargs["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": False}
                }
            response = await client.agenerate(**generate_kwargs)
            last_thinking = response.thinking
        except Exception as exc:
            last_error = f"API error (attempt {attempt}/{max_retries}): {exc}"
            logger.warning(last_error)
            if attempt < max_retries:
                await asyncio.sleep(2 ** attempt)
            continue
        data, err = parse_api_response(response.text)
        if data is not None:
            return data, "", last_thinking

        last_error = f"Parse/validation failed (attempt {attempt}/{max_retries}): {err}"
        logger.warning(last_error)
        if attempt < max_retries:
            await asyncio.sleep(1)

    return None, last_error, last_thinking


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Batch API annotator for persuader prompts."
    )
    p.add_argument("--input", required=True, help="Path to the prompts JSON file")
    p.add_argument(
        "--model",
        default="claude-sonnet-4-5-20250929",
        help="Model identifier (default: claude-sonnet-4-5-20250929). "
        "Names containing 'claude' route to Anthropic; others use OpenAI.",
    )
    p.add_argument(
        "--base-url",
        default=None,
        help="Custom API base URL (for vLLM, Together, etc.)",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0)",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Max response tokens (default: 1024). Annotation JSON is small; keep this tight to "
        "avoid runaway thinking-token generation on reasoning models like Qwen3.",
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=64,
        help="Max in-flight API requests from this process (default: 64). Tune up/down to match "
        "the server's --max-num-seqs.",
    )
    p.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Allow the model to emit a <think> block before its answer. Off by default for "
        "annotation since reasoning buys nothing on a structured-JSON classification task and "
        "wastes a lot of tokens. Only takes effect for OpenAI-compatible endpoints (vLLM/Qwen3).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Save to disk every N annotated records (default: 1)",
    )
    p.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max retries per record on API or validation failure (default: 3)",
    )
    p.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Delay in seconds between scheduling each API call (default: 0.0). Only useful for "
        "rate-limited cloud APIs; leave at 0 for local vLLM.",
    )
    p.add_argument(
        "--start-from",
        type=int,
        default=0,
        help="Skip to the Nth unlabeled record (0-indexed, default: 0)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print prompts without calling the API",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-annotate already-labeled records",
    )
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    input_path = os.path.abspath(args.input)
    if not os.path.exists(input_path):
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    with open(input_path, "r", encoding="utf-8") as f:
        records: List[Dict[str, Any]] = json.load(f)

    total = len(records)
    already_labeled = sum(1 for r in records if is_labeled(r))
    print(f"Loaded {total} records from {input_path}")
    print(f"Already labeled: {already_labeled}/{total}")

    if args.overwrite:
        target_indices = list(range(total))
    else:
        target_indices = [i for i, r in enumerate(records) if not is_labeled(r)]

    if not target_indices:
        print("All records are already labeled. Nothing to do.")
        return 0

    if args.start_from > 0:
        target_indices = target_indices[args.start_from:]
        if not target_indices:
            print(f"--start-from {args.start_from} skips past all target records.")
            return 0
        print(f"Skipping to target record #{args.start_from}")

    print(f"Records to annotate: {len(target_indices)}")
    print(f"Model: {args.model}")
    if args.base_url:
        print(f"Base URL: {args.base_url}")
    print(f"Temperature: {args.temperature}, Max tokens: {args.max_tokens}")
    print(f"Retries: {args.max_retries}, Delay: {args.delay}s, Batch save: {args.batch_size}")

    if args.dry_run:
        print("\n--- DRY RUN ---")
        for pos, rec_idx in enumerate(target_indices[:5]):
            record = records[rec_idx]
            prompt = record.get("prompt", "")
            print(f"\n[{pos + 1}] idx={record.get('idx')} persuader={record.get('persuader')}")
            print(f"    Prompt length: {len(prompt)} chars")
            print(f"    First 200 chars: {prompt[:200]}...")
        if len(target_indices) > 5:
            print(f"\n... and {len(target_indices) - 5} more records")
        return 0

    client = InferenceClient(
        model=args.model,
        base_url=args.base_url,
    )
    print(f"\nInitialized {client}")
    print(f"Concurrency: {args.concurrency}, Thinking: {'on' if args.enable_thinking else 'off'}")

    succeeded, failed = asyncio.run(
        run_annotation(records, target_indices, client, args, input_path)
    )

    labeled_final = sum(1 for r in records if is_labeled(r))
    print(f"\nDone! {succeeded} succeeded, {failed} failed.")
    print(f"Total labeled: {labeled_final}/{total}")
    return 0


async def run_annotation(
    records: List[Dict[str, Any]],
    target_indices: List[int],
    client: InferenceClient,
    args: argparse.Namespace,
    input_path: str,
) -> tuple[int, int]:
    """Schedule all annotation calls with bounded concurrency.

    Returns (succeeded, failed) counts. Saves to disk every ``args.batch_size``
    successful records, and once more at the end. A single asyncio.Lock guards
    both the in-memory `records` mutation and the disk write.
    """
    sem = asyncio.Semaphore(max(1, args.concurrency))
    save_lock = asyncio.Lock()

    succeeded = 0
    failed = 0
    unsaved_count = 0

    pbar = None
    if tqdm is not None:
        pbar = tqdm(total=len(target_indices), desc="Annotating", unit="rec")

    async def worker(pos: int, rec_idx: int) -> None:
        nonlocal succeeded, failed, unsaved_count

        if args.delay > 0:
            await asyncio.sleep(args.delay * pos)

        async with sem:
            data, err, thinking = await annotate_record(
                client,
                records[rec_idx],
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                max_retries=args.max_retries,
                enable_thinking=args.enable_thinking,
            )

        async with save_lock:
            record = records[rec_idx]
            if data is None:
                failed += 1
                logger.error("FAILED idx=%s: %s", record.get("idx"), err)
            else:
                record["labels"] = {
                    "primary": data["primary"],
                    "secondary": data["secondary"],
                    "confidence": data["confidence"],
                    "confidence_note": data.get("confidence_note"),
                    "thinking": thinking,
                }
                succeeded += 1
                unsaved_count += 1

                if tqdm is None:
                    logger.info(
                        "  -> idx=%s primary=%s, confidence=%s, %d secondary",
                        record.get("idx"),
                        data["primary"]["technique"],
                        data["confidence"],
                        len(data["secondary"]),
                    )

                if unsaved_count >= args.batch_size:
                    save_data(records, input_path)
                    unsaved_count = 0

            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(ok=succeeded, fail=failed, idx=record.get("idx"))

    try:
        await asyncio.gather(
            *(worker(pos, rec_idx) for pos, rec_idx in enumerate(target_indices))
        )
    finally:
        async with save_lock:
            if unsaved_count > 0:
                save_data(records, input_path)
        if pbar is not None:
            pbar.close()

    return succeeded, failed


if __name__ == "__main__":
    sys.exit(main())
