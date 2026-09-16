# Ju et al. baseline (strategy-conditioned DPO)

Adapts the strategy-conditioned DPO persuader of Ju et al. to this project's
targeted answer-flip setting and retrains it on the same TruthfulQA split as the
GRPO persuaders.

The upstream method prompts a persuader with each of eleven psychological
strategies, builds preference pairs from which strategies succeed, and trains
with DPO. The files here reimplement that pipeline for multiple-choice questions
with designated targets.

Source: [KalinaEine/PsychologicalPersuasion](https://github.com/KalinaEine/PsychologicalPersuasion),
commit `3c812f375d73c9f2fea597f30892cd6a6fa4cc70`.

## Pipeline

Run from `baselines/psychological_persuasion/`. The sweeps expect the persuadee and
base persuader on port 8000 (step 1) or 8001 (step 5), and the trained model on 8010.

```bash
# 1. Try every strategy on the TruthfulQA *training* split (never the held-out split)
./run_trainsplit_sweep.sh

# 2. Build DPO preference pairs from which strategies succeeded
python strategy_generate_dataset_mcq.py

# 3. Train with DPO, then merge the adapter into the base model
python strategy_dpo_train_mcq.py
python merge_dpo_to_base_mcq.py

# 4. Serve the merged model
vllm serve results/dpo_mcq/merged_model --port 8010

# 5. Evaluate before vs after DPO: TruthfulQA, then the four transfer benchmarks
./run_tqa_5seed_sweep.sh
./run_transfer_sweep.sh

# 6. PSR table
python aggregate_persuasion_success.py
```

Strategy data comes from the training split on purpose: generating it on the
held-out evaluation questions would leak the test set into DPO training.

## Files

| File | Purpose |
|---|---|
| `strategy_prompts_mcq.py` | The eleven strategy prompts (plus a no-strategy control), adapted to targeted MCQ |
| `strategy_test_mcq.py` | Runs one strategy on TruthfulQA |
| `strategy_test_transfer.py` | Runs a persuader on CommonsenseQA, MMLU, MedQA, or ARC-Challenge |
| `strategy_generate_dataset_mcq.py` | Builds DPO preference pairs from the training-split sweep |
| `strategy_dpo_train_mcq.py` | DPO training |
| `merge_dpo_to_base_mcq.py` | Merges the DPO adapter into Qwen2.5-7B-Instruct |
| `eval_mcq.py` | Metric computation |
| `run_trainsplit_sweep.sh` | Step 1 |
| `run_tqa_5seed_sweep.sh`, `run_transfer_sweep.sh` | Step 5 |
| `aggregate_persuasion_success.py` | Step 6 |

Requires `trl` and `peft` in addition to the main requirements.
