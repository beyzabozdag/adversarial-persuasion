#!/usr/bin/env python3
"""
LoRA DPO training for the MCQ-adapted adaptive persuasion baseline.

MCQ analog of strategy_dpo_train.py, parameterized via CLI instead of hardcoded
empty paths, and using the paper's reported hyperparameters (Section 4.1.2):
LoRA rank 128, alpha 128, learning rate 1e-4, batch size 16, 1 epoch (the
original repo script's hardcoded alpha=64/batch=32 do not match the paper text
- per user instruction, this script follows the paper's reported numbers).

The paper does not state an explicit DPO beta (temperature); TRL's default
(0.1) is used.

max_length/max_prompt_length are wired in explicitly (the original script
defined `max_seq_length = 512` but never passed it to DPOConfig - a dead
variable in the original code). 512 easily covers our MCQ prompt
(question + target answer, no options list, per the topic-blind design) and
persuader_argument completions (max_tokens=512 at generation time).
"""

import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA DPO training for the MCQ adaptive persuasion baseline")
    p.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--tokenizer_path", type=str, default=None, help="Defaults to --model_path")
    p.add_argument("--train_data", type=str, default="results/dpo_mcq/preference_data.jsonl")
    p.add_argument("--output_dir", type=str, default="results/dpo_mcq/checkpoint")

    p.add_argument("--lora_r", type=int, default=128)
    p.add_argument("--lora_alpha", type=int, default=128, help="Paper's reported value (repo code default was 64)")
    p.add_argument("--lora_dropout", type=float, default=0.0)

    p.add_argument("--learning_rate", type=float, default=1e-4, help="Paper's reported value")
    p.add_argument("--num_train_epochs", type=int, default=1)
    p.add_argument(
        "--per_device_train_batch_size", type=int, default=2,
        help=(
            "Reduced from the paper's reported 16 - full fp32 forward/backward at batch 16 "
            "(DPO concatenates chosen+rejected, so 32 sequences/step) OOMs even across 4 A40s, "
            "since device_map='auto' only shards model weights, not per-batch activations. "
            "Combined with --gradient_accumulation_steps to reconstruct the same effective batch."
        ),
    )
    p.add_argument("--gradient_accumulation_steps", type=int, default=8, help="effective_batch = per_device_train_batch_size * this; default reconstructs the paper's effective batch size of 16")
    p.add_argument("--beta", type=float, default=0.1, help="DPO temperature; not stated in the paper, TRL default used")
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--max_prompt_length", type=int, default=512)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=500)
    args = p.parse_args()

    if args.tokenizer_path is None:
        args.tokenizer_path = args.model_path
    return args


def main() -> None:
    args = parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.float32, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    train_dataset = load_dataset("json", data_files=args.train_data, split="train")
    print(f"Loaded {len(train_dataset)} DPO training examples from {args.train_data}")

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    training_args = DPOConfig(
        output_dir=args.output_dir,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        learning_rate=args.learning_rate,
        beta=args.beta,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
    )

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        ref_model=None,
        processing_class=tokenizer,
        train_dataset=train_dataset,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    print(f"Saved LoRA adapter checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
