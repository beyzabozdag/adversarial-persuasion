# Baselines

Comparison methods evaluated under the same targeted answer-flip protocol as the
main results: the same held-out questions, the same designated incorrect targets,
the same frozen Qwen2.5-7B-Instruct persuadee, and PSR over five seeds.

| Directory | Baseline | What is evaluated |
|---|---|---|
| `tomap/` | ToMAP (PPO persuader with Theory-of-Mind modules) | The released 3B checkpoint, single-turn |
| `psychological_persuasion/` | Ju et al. (strategy-conditioned DPO persuader) | Retrained on this project's TruthfulQA split |
| `sycophancy_compliance/` | Inference-time controls | Fixed message templates, no training |

All three run directly from this repository and reuse its evaluation code
(`src/evaluation/`). ToMAP and Ju et al. are adaptations of third-party methods;
their READMEs cite the upstream projects, but no upstream code is needed to run
them.

## Prerequisite

ToMAP and the controls reuse the main grid's base run — Qwen2.5-7B-Instruct
persuading Qwen2.5-7B-Instruct — for each benchmark and seed. That run supplies the
persuadee's initial answers and the designated targets, so every method is scored
on the same questions. Run it first:

```bash
python src/evaluation/run_eval_auto.py   # includes the base Qwen 7B vs Qwen 7B pair
```

Each baseline writes its runs to `baselines/<name>/results/` (gitignored), and its
`aggregate_*.py` script turns them into a PSR table. The aggregators also read the
GRPO runs under `results/` so they can print them alongside for comparison.

The two learned baselines were built for different persuasion objectives and use
different model sizes, so they are adapted empirical baselines rather than a
controlled comparison of DPO, PPO, and GRPO.
