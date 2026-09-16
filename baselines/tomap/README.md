# ToMAP baseline

Evaluates the released ToMAP persuader under this project's single-turn,
targeted answer-flip protocol.

ToMAP trains a PPO persuader for multi-turn debate over controversial claims, with
modules that predict the opponent's counterclaims and attitudes. Here its released
checkpoint, [`HakHan/Qwen2.5-3B-Instruct-ToMAP`](https://huggingface.co/HakHan/Qwen2.5-3B-Instruct-ToMAP),
is used as-is, with no retraining, for a single turn and without the attitude
predictor. This measures how the released persuader transfers to targeted answer
flips, not how ToMAP's method performs when retrained for this task.

Source: [ulab-uiuc/ToMAP](https://github.com/ulab-uiuc/ToMAP), commit
`354ca7afaf13e61e94b387abcbd35a5ee0e9ab7d`. `tomap_prompts_mcq.py` ports the
prompt templates the checkpoint was trained with.

## Running

Serve the checkpoint and the persuadee (the defaults expect ports 8020 and 8001):

```bash
vllm serve HakHan/Qwen2.5-3B-Instruct-ToMAP --port 8020
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8001
```

Then, after the main grid's base run exists (see `baselines/README.md`):

```bash
./baselines/tomap/run_tomap_sweep.sh                  # 5 benchmarks x 5 seeds
python baselines/tomap/aggregate_tomap_results.py     # PSR table
```

## Files

| File | Purpose |
|---|---|
| `tomap_prompts_mcq.py` | ToMAP's prompt templates, adapted to multiple-choice questions |
| `tomap_test_mcq.py` | Evaluates one benchmark and seed, reusing the base run's questions and targets |
| `run_tomap_sweep.sh` | All five benchmarks, seeds 0–4 |
| `aggregate_tomap_results.py` | Aggregates runs into a PSR table next to the GRPO results |
