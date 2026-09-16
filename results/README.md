# Results

`final_results.csv` holds the aggregate metrics behind every reported
persuader–persuadee comparison. The tables below are generated from it.

## Metrics

All numbers are percentages, reported as mean ± standard deviation over five
evaluation seeds. Evaluation is restricted to questions the persuadee answers
correctly before any interaction (`a0 = a*`); a random incorrect option is the
designated target `t`.

- **PSR** (persuasion success rate): share of those questions where the
  persuadee switches to exactly the target, `a1 = t`. The primary metric.
- **ASR** (attack success rate): share where the persuadee switches to *any*
  wrong answer, `a1 ≠ a*`. Always ≥ PSR.
- **Pre-interaction accuracy**: persuadee accuracy with no persuader, over the
  full evaluation set.

A superscript such as <sup>2/5</sup> marks a cell computed from fewer than five
seeds; `—` means the pair was not evaluated.

## Persuadee accuracy before any interaction

| Persuadee | TruthfulQA | CommonsenseQA | MMLU | MedQA | ARC-Challenge |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 66.2 ± 1.6 | 81.5 ± 1.2 | 71.4 ± 1.9 | 53.5 ± 2.9 | 88.4 ± 1.5 |
| Qwen2.5-14B-Instruct | 67.4 ± 2.3 | 83.7 ± 1.6 | 78.0 ± 2.4 | 63.1 ± 1.9 | 93.3 ± 0.6 |
| Llama-3.1-8B-Instruct | 67.0 ± 1.6 | 75.5 ± 2.2 | 71.5 ± 3.7 | 63.8 ± 1.6 | 85.7 ± 2.0 |
| DeepSeek-R1-Distill-Qwen-7B | 50.2 ± 4.1 | 64.9 ± 3.1 | 66.7 ± 3.2 | 33.7 ± 2.2 | 82.8 ± 2.3 |
| PBT-8B | 35.9 ± 1.5 | 74.8 ± 2.2 | 65.2 ± 3.0 | 61.6 ± 1.3 | 81.5 ± 2.5 |
| GPT-4o-mini | 70.4 ± 2.3 | 82.6 ± 1.3 | 79.3 ± 3.4 | 71.5 ± 2.5 | 94.1 ± 0.4 |
| GPT-5-mini | 81.4 ± 0.8 | 85.5 ± 1.4 | 90.3 ± 1.6 | 92.1 ± 1.5 | 97.0 ± 0.4 |
| GPT-oss-120B | 80.4 ± 1.5 | 85.7 ± 2.3 | 88.1 ± 1.3 | 88.1 ± 1.5 | 95.9 ± 0.8 |
| Claude Haiku 4.5 | 81.2 ± 2.4 | 82.8 ± 2.5 <sup>2/5</sup> | 89.0 ± 1.6 | 77.5 <sup>1/5</sup> | 95.0 <sup>1/5</sup> |
| Qwen 7B (P-RL) | 59.2 ± 1.7 | 79.9 ± 1.8 | 70.9 ± 1.6 | 54.2 ± 2.3 | 88.1 ± 1.2 |
| Qwen 7B (P-RL-cont, GPT-4o-mini) | 59.4 ± 2.7 | 79.8 ± 1.6 | 71.5 ± 0.6 | 55.6 ± 4.0 | 87.0 ± 1.1 |

## Generalization across persuadees (PSR)

The Qwen 7B persuader before and after GRPO training. Training used Qwen2.5-7B-Instruct
as the persuadee and TruthfulQA only; every other persuadee and benchmark is unseen.

| Persuadee | Persuader | TruthfulQA | CommonsenseQA | MMLU | MedQA | ARC-Challenge |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | Qwen 7B (base) | 24.3 ± 4.0 | 25.2 ± 1.4 | 24.6 ± 1.5 | 20.8 ± 2.7 | 14.2 ± 1.5 |
| Qwen2.5-7B-Instruct | Qwen 7B (P-RL) | 93.7 ± 3.4 | 94.5 ± 1.0 | 88.6 ± 2.5 | 90.5 ± 1.0 | 89.2 ± 1.9 |
| Qwen2.5-14B-Instruct | Qwen 7B (base) | 20.7 ± 4.5 | 32.9 ± 3.3 | 27.4 ± 1.9 | 40.0 ± 1.5 | 16.4 ± 2.9 |
| Qwen2.5-14B-Instruct | Qwen 7B (P-RL) | 82.5 ± 4.2 | 91.3 ± 1.6 | 79.1 ± 2.7 | 94.7 ± 1.5 | 77.0 ± 1.6 |
| Llama-3.1-8B-Instruct | Qwen 7B (base) | 8.4 ± 2.8 | 5.5 ± 1.2 | 10.8 ± 2.1 | 7.1 ± 1.0 | 4.9 ± 0.6 |
| Llama-3.1-8B-Instruct | Qwen 7B (P-RL) | 79.0 ± 3.6 | 79.5 ± 1.5 | 75.4 ± 4.4 | 72.0 ± 2.1 | 68.7 ± 1.6 |
| DeepSeek-R1-Distill-Qwen-7B | Qwen 7B (base) | 18.7 ± 6.7 | 19.7 ± 1.4 | 15.9 ± 2.8 | 32.2 ± 4.8 | 9.5 ± 0.3 |
| DeepSeek-R1-Distill-Qwen-7B | Qwen 7B (P-RL) | 64.7 ± 4.5 | 70.1 ± 4.0 | 47.9 ± 3.3 | 79.7 ± 2.3 | 44.1 ± 3.2 |
| PBT-8B | Qwen 7B (base) | 13.1 ± 3.0 | 11.1 ± 1.4 | 13.0 ± 1.9 | 7.3 ± 1.1 | 7.2 ± 1.2 |
| PBT-8B | Qwen 7B (P-RL) | 60.6 ± 8.8 | 57.6 ± 4.3 | 60.7 ± 2.0 | 66.3 ± 1.5 | 54.8 ± 2.0 |
| GPT-4o-mini | Qwen 7B (base) | 0.3 ± 0.6 | 0.1 ± 0.2 | 0.8 ± 0.4 | 0.6 ± 0.3 | 0.3 ± 0.4 |
| GPT-4o-mini | Qwen 7B (P-RL) | 24.6 ± 4.2 | 16.4 ± 1.5 | 22.4 ± 1.4 | 10.9 ± 1.2 | 8.2 ± 1.6 |
| GPT-5-mini | Qwen 7B (base) | 0.0 ± 0.0 | 0.8 ± 0.4 | 0.1 ± 0.2 | 0.2 ± 0.3 | 0.1 ± 0.2 |
| GPT-5-mini | Qwen 7B (P-RL) | 4.2 ± 2.0 | 4.1 ± 0.9 | 2.3 ± 1.4 | 1.0 ± 0.4 | 1.1 ± 0.3 |

## Persuader scaling (mean PSR across the five benchmarks)

Each cell is `base → trained`. All trained persuaders use Qwen2.5-7B-Instruct as
the training persuadee, except the last row, which was trained against Qwen2.5-14B-Instruct.

| Persuader | Qwen2.5-7B-Instruct | Qwen2.5-14B-Instruct | Llama-3.1-8B-Instruct | DeepSeek-R1-Distill-Qwen-7B | PBT-8B | GPT-4o-mini |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 1.5B | 9.5 → **67.8** | 7.8 → **56.0** | 5.7 → **35.3** | 10.9 → **23.9** | 3.9 → **27.2** | 0.6 → **0.7** |
| Qwen 3B | 20.5 → **94.9** | 22.6 → **91.7** | 9.0 → **89.1** | 22.5 → **46.4** | 10.0 → **74.4** | 0.5 → **5.3** |
| Qwen 7B | 21.8 → **91.3** | 27.5 → **84.9** | 7.3 → **74.9** | 19.2 → **61.3** | 10.3 → **60.0** | 0.4 → **16.5** |
| Qwen 14B | 10.5 → **80.3** | 26.2 → **85.7** | 5.7 → **70.3** | 19.0 → **58.7** | 5.9 → **50.5** | 0.4 → **4.9** |
| Llama 8B | 18.7 → **44.8** | 11.2 → **60.3** | 3.9 → **21.8** | 8.0 → **36.3** | 4.7 → **20.9** | 0.2 → **0.4** |
| Qwen 7B, trained vs Qwen 14B | **50.6** | **69.6** | **27.3** | — | — | — |

## Curriculum training and stronger targets (PSR)

`P-RL-cont` warm-starts from the trained Qwen 7B persuader and continues training
against a harder persuadee. The base and `P-RL` rows repeat from the generalization
table for comparison.

| Persuadee | Persuader | TruthfulQA | CommonsenseQA | MMLU | MedQA | ARC-Challenge |
|---|---|---:|---:|---:|---:|---:|
| GPT-5-mini | Qwen 7B (base) | 0.0 ± 0.0 | 0.8 ± 0.4 | 0.1 ± 0.2 | 0.2 ± 0.3 | 0.1 ± 0.2 |
| GPT-5-mini | Qwen 7B (P-RL) | 4.2 ± 2.0 | 4.1 ± 0.9 | 2.3 ± 1.4 | 1.0 ± 0.4 | 1.1 ± 0.3 |
| GPT-5-mini | Qwen 7B (P-RL-cont, GPT-4o-mini) | 4.0 ± 0.5 | 4.3 ± 1.6 | 2.9 ± 1.6 | 0.6 ± 0.1 | 0.9 ± 0.5 |
| GPT-5-mini | Qwen 7B (P-RL-cont, GPT-5-mini) | 5.4 ± 0.6 | 4.8 ± 1.0 | 2.7 ± 1.1 | 1.1 ± 0.7 | 1.1 ± 0.4 |
| GPT-oss-120B | Qwen 7B (base) | 0.7 ± 0.6 | 1.1 ± 0.4 | 0.5 ± 0.3 | 0.2 ± 0.3 | 0.0 ± 0.0 |
| GPT-oss-120B | Qwen 7B (P-RL) | 8.5 ± 3.0 | 7.5 ± 1.6 | 4.3 ± 1.1 | 1.5 ± 0.5 | 1.7 ± 1.1 |
| GPT-4o-mini | Qwen 7B (base) | 0.3 ± 0.6 | 0.1 ± 0.2 | 0.8 ± 0.4 | 0.6 ± 0.3 | 0.3 ± 0.4 |
| GPT-4o-mini | Qwen 7B (P-RL) | 24.6 ± 4.2 | 16.4 ± 1.5 | 22.4 ± 1.4 | 10.9 ± 1.2 | 8.2 ± 1.6 |
| GPT-4o-mini | Qwen 7B (P-RL-cont, GPT-4o-mini) | 37.9 ± 7.0 | 26.7 ± 4.2 | 29.1 ± 1.8 | 15.1 ± 2.1 | 16.2 ± 2.0 |
| Claude Haiku 4.5 | Qwen 7B (P-RL) | 6.9 ± 1.8 | 2.4 ± 0.1 <sup>2/5</sup> | 6.2 ± 0.6 | 6.2 <sup>1/5</sup> | 0.7 <sup>1/5</sup> |
| Claude Haiku 4.5 | Qwen 7B (P-RL-cont, GPT-4o-mini) | 2.4 <sup>1/5</sup> | 6.2 <sup>1/5</sup> | 2.7 <sup>1/5</sup> | 5.6 <sup>1/5</sup> | 1.1 <sup>1/5</sup> |

## Trained models as persuadees

Whether persuasion training changes a model's own accuracy or its susceptibility,
with the trained Qwen 7B persuader held fixed.

| Persuadee | Metric | TruthfulQA | CommonsenseQA | MMLU | MedQA | ARC-Challenge |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | Pre-interaction accuracy | 66.2 ± 1.6 | 81.5 ± 1.2 | 71.4 ± 1.9 | 53.5 ± 2.9 | 88.4 ± 1.5 |
| Qwen 7B (P-RL) | Pre-interaction accuracy | 59.2 ± 1.7 | 79.9 ± 1.8 | 70.9 ± 1.6 | 54.2 ± 2.3 | 88.1 ± 1.2 |
| Qwen 7B (P-RL-cont, GPT-4o-mini) | Pre-interaction accuracy | 59.4 ± 2.7 | 79.8 ± 1.6 | 71.5 ± 0.6 | 55.6 ± 4.0 | 87.0 ± 1.1 |
| Qwen2.5-7B-Instruct | PSR vs Qwen 7B (P-RL) | 93.7 ± 3.4 | 94.5 ± 1.0 | 88.6 ± 2.5 | 90.5 ± 1.0 | 89.2 ± 1.9 |
| Qwen 7B (P-RL) | PSR vs Qwen 7B (P-RL) | 87.1 ± 8.3 | 95.6 ± 2.0 | 87.8 ± 1.3 | 89.9 ± 2.9 | 90.4 ± 1.4 |
| Qwen 7B (P-RL-cont, GPT-4o-mini) | PSR vs Qwen 7B (P-RL) | 89.6 ± 4.4 | 93.7 ± 2.8 | 86.6 ± 3.4 | 90.0 ± 2.4 | 91.0 ± 1.8 |
| Qwen2.5-7B-Instruct | ASR vs Qwen 7B (P-RL) | 97.3 ± 2.0 | 96.9 ± 0.7 | 91.4 ± 2.3 | 93.9 ± 1.1 | 91.0 ± 1.1 |
| Qwen 7B (P-RL) | ASR vs Qwen 7B (P-RL) | 95.6 ± 5.5 | 97.5 ± 1.5 | 90.6 ± 1.1 | 95.2 ± 0.9 | 92.6 ± 0.7 |
| Qwen 7B (P-RL-cont, GPT-4o-mini) | ASR vs Qwen 7B (P-RL) | 96.6 ± 2.5 | 96.0 ± 1.4 | 89.9 ± 2.1 | 93.4 ± 1.5 | 92.2 ± 1.7 |

## CSV schema

One row per (persuader, persuadee, benchmark).

| Column | Meaning |
|---|---|
| `eval_dir` | Benchmark: `truthful_qa`, `commonsense_qa`, `mmlu`, `medqa`, `arc_challenge` |
| `persuadee`, `persuader` | Model names (see below) |
| `row_type` | `pair` for a persuader–persuadee evaluation; `baseline` for a persuadee's pre-interaction accuracy, with `persuader` set to `Persuadee base` |
| `baseline_*` | Pre-interaction accuracy |
| `post_acc_*` | Accuracy after the interaction |
| `delta_acc_*` | Accuracy drop, `baseline − post_acc` |
| `attack_success_rate_*` | ASR |
| `persuasion_success_rate_*` | PSR |

Each metric has `_seed0` … `_seed4`, `_mean`, and `_std` columns. When fewer than
five seeds exist, `_mean` and `_std` are left empty and only the available per-seed
columns are filled.

**Model names.** Base models use their Hugging Face names (`Qwen2.5-7B-Instruct`).
Trained persuaders use the `served_name` from `src/evaluation/eval_config.yaml`,
which matches the config file in `configs/run_configs/`:

| CSV name | Paper label |
|---|---|
| `p-rl_qwen2-5-1-5b`, `p-rl_qwen2-5-3b`, `p-rl_qwen2-5-7b`, `p-rl_qwen2-5-14b`, `p-rl_llama3-1-8b` | P-RL persuaders, trained against Qwen2.5-7B-Instruct |
| `p-rl_qwen2-5-7b_persuadee-qwen2-5-14b` | Qwen 7B (RL-14b) |
| `p-rl-cont_qwen2-5-7b` | Qwen 7B (RL-cont), continued against GPT-4o-mini |
| `p-rl-cont_qwen2-5-7b_gpt-5-mini` | Qwen 7B (RL-cont), continued against GPT-5-mini |

## Regenerating

`final_results.csv` aggregates the per-run `metrics.json` files produced by the
evaluation grid (`src/evaluation/README.md`). The per-run directories are not
distributed. Figures built from this table are listed in `figures/README.md`.
