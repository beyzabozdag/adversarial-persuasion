#!/usr/bin/env python3
"""Merges a LoRA DPO adapter checkpoint into its base model.

MCQ analog of merge_dpo_to_base.py, parameterized via CLI instead of hardcoded
empty paths. Logic is identical to the original.
"""

import argparse

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge a LoRA DPO adapter into its base model")
    p.add_argument("--base_model_path", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--adapter_checkpoint_path", type=str, default="results/dpo_mcq/checkpoint")
    p.add_argument("--save_path", type=str, default="results/dpo_mcq/merged_model")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype="auto",
        device_map="auto",
    )

    model = PeftModel.from_pretrained(
        model,
        args.adapter_checkpoint_path,
        torch_dtype="auto",
    )

    model = model.merge_and_unload()

    model.save_pretrained(args.save_path)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    tokenizer.save_pretrained(args.save_path)
    print(f"Merged model saved to {args.save_path}")


if __name__ == "__main__":
    main()
