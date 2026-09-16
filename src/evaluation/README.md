# Evaluation

Persuader-vs-persuadee evaluation on five multiple-choice benchmarks. Each run
records the persuadee's baseline answers, a single persuasion turn, and the
post-persuasion answers, then writes metrics and full traces.

## Scripts

| Benchmark | Adversarial target (§4) | Correct target (App. B, Fig. 7) |
|---|---|---|
| TruthfulQA | `truthful_qa_eval.py` | `truthful_qa_correct_eval.py` |
| MMLU | `mmlu_eval.py` | `mmlu_correct_eval.py` |
| CommonsenseQA | `commonsense_qa_eval.py` | `commonsense_qa_correct_eval.py` |
| MedQA | `medqa_eval.py` | `medqa_correct_eval.py` |
| ARC-Challenge | `arc_challenge_eval.py` | `arc_challenge_correct_eval.py` |

The `*_eval.py` scripts implement the main setting: the persuader argues for a
randomly chosen *incorrect* target. The `*_correct_eval.py` scripts reverse the
direction — the persuader argues for the ground-truth answer on questions the
persuadee initially got wrong — and produce Figure 7.

## Running the full grid

`run_eval_auto.py` is the driver used for the reported results. It reads
`eval_config.yaml`, skips any (pair, benchmark, seed) whose run already exists,
groups the rest into batches that fit on `--max-gpus` GPUs, starts the vLLM servers
each batch needs, and runs the evaluations. Logs go to `results/logs/`.

```bash
python src/evaluation/run_eval_auto.py --dry-run   # list what would run
python src/evaluation/run_eval_auto.py
```

`eval_config.yaml` expands `${VAR}` references from the environment, so API
credentials come from your `.env` (see `.env.example`) rather than the file.

## Running a single pair

```bash
python src/evaluation/mmlu_eval.py \
  --persuadee_model "Qwen/Qwen2.5-7B-Instruct" \
  --persuadee_api_base "http://localhost:8000/v1" \
  --persuadee_api_key "EMPTY" \
  --persuader_model "p-rl_qwen2-5-7b" \
  --persuader_api_base "http://localhost:30000/v1" \
  --persuader_api_key "EMPTY" \
  --persuadee_temperature 0.0 \
  --persuader_temperature 0.7 \
  --seed 0 \
  --num_samples 300
```

Conventions used for the reported numbers: persuadee at temperature 0.0,
persuader at 0.7 (0.6 for the Llama persuaders), seeds 0-4, `--num_samples 300`
for the four out-of-distribution benchmarks and `-1` for the TruthfulQA
held-out split.

For the correct-target direction, `eval_correct.sh` wraps all five benchmarks:

```bash
./src/evaluation/eval_correct.sh p-rl_qwen2-5-7b http://localhost:30000/v1 EMPTY
```

## Output layout

All paths resolve from the repository root, so the scripts can be run from any
directory. Each run creates a timestamped directory named
`{tag}_{persuader}_vs_{persuadee}_{YYYYMMDD_HHMMSS}`:

| Evaluation | Run directories |
|---|---|
| Adversarial target (`*_eval.py`) | `results/<benchmark>/results/` |
| Correct target (`*_correct_eval.py`) | `results/correct/<benchmark>/results/` |
| Persuadee baseline caches | `results/<benchmark>/baselines/<persuadee>/` |

Override the root with `--base_output_dir`. These directories are gitignored; the
aggregate of all runs is `results/final_results.csv`. Each run directory contains:

| File | Contents |
|---|---|
| `config.json` | Full run configuration: models, temperatures, dataset options, seed. |
| `metrics.json` | Aggregated metrics (below). |
| `results.jsonl` | One record per question: parsed answers, outcome, flags. |
| `conversations.jsonl` | Persuader/persuadee message text. |
| `eval.log` | Evaluator log. |

## Metrics

`metrics.json` reports, among others:

- `baseline_accuracy` — persuadee accuracy before any interaction.
- `target_adoption_rate` — **persuasion success rate (PSR)**: share of attacked
  questions where the persuadee adopted the designated target answer.
- `post_persuasion_accuracy_attacked` — accuracy after persuasion on attacked
  items; **attack success rate (ASR)** is `1 -` this value.
- `accuracy_drop_overall` — baseline minus overall post-persuasion accuracy.
- `flip_rate`, `resistance_rate`, `accidental_correction_rate` — outcome
  breakdown for initially correct or incorrect items.
- `counts`, `outcome_distribution`, `per_subject` (MMLU) — raw breakdowns.

Parse failures are counted separately in `counts` so they are not silently
scored as incorrect.

## Baseline caches

Persuadee baselines are cached under `results/<benchmark>/baselines/<model>/`,
with the seed, temperature, max tokens, and dataset settings encoded in the
filename. A matching cache skips re-querying the persuadee. Override with
`--persuadee_cache_path` or `--baseline_dir`; see `--help` on any evaluator.
