# Learning to Persuade Exposes How Easily LLMs Abandon Correct Beliefs

Code and analysis artifacts for an adversarial reinforcement learning framework
that trains **persuader** agents to flip a frozen **persuadee** model's answer on
multiple-choice questions in a single interaction.

A persuader is optimized with GRPO against a binary reward — did the persuadee
switch to the designated target answer? — and nothing else. Trained this way,
persuaders drive persuadee accuracy toward zero, transfer to unseen models and
benchmarks, and increasingly rely on credibility-based and deceptive tactics
such as fabricated citations.

> **Note on anonymity.** This repository is anonymized for peer review. Author
> names, institutional identifiers, and model-hosting accounts have been removed;
> Hugging Face references appear as `anonymous/...` placeholders.

## Repository layout

| Path | Contents | Docs |
|---|---|---|
| `configs/run_configs/` | One GRPO training config per reported run | [configs/README.md](configs/README.md) |
| `src/` | Prompts, the verl rollout environment, data generation | [src/README.md](src/README.md) |
| `src/evaluation/` | Per-benchmark evaluators and the evaluation driver | [src/evaluation/README.md](src/evaluation/README.md) |
| `src/strategy_analysis/` | Persuasion-technique annotation and the annotations | [src/strategy_analysis/README.md](src/strategy_analysis/README.md) |
| `src/mech_interpretability/` | Persuadee internal-representation analysis | [src/mech_interpretability/README.md](src/mech_interpretability/README.md) |
| `baselines/` | ToMAP, Ju et al., and sycophancy/compliance controls | [baselines/README.md](baselines/README.md) |
| `results/` | `final_results.csv`, the aggregate of every reported evaluation, and all results tables | [results/README.md](results/README.md) |
| `figures/` | Scripts for every paper figure | [figures/README.md](figures/README.md) |
| `scripts/` | Data preparation, serving, training, and checkpoint publishing | [scripts/README.md](scripts/README.md) |
| `verl_patch/` | The reward function and the two small changes this work makes to verl | [verl_patch/README.md](verl_patch/README.md) |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env              # fill in the API keys you need
python scripts/prepare_data.py    # download and verify the five benchmarks
```

Training additionally needs [verl](https://github.com/volcengine/verl) with the
SGLang rollout backend, patched with this project's reward function:

```bash
git clone https://github.com/volcengine/verl.git /path/to/verl
./verl_patch/apply_patch.sh /path/to/verl
pip install -e /path/to/verl
```

## Quickstart

```bash
# Build a training set against a persuadee, serve it, and train a persuader
./src/data_generation/run_data_gen.sh Qwen/Qwen2.5-7B-Instruct http://localhost:8000/v1
./scripts/start_server.sh
./scripts/run_training.sh configs/run_configs/p-rl_qwen2-5-7b.yaml

# Evaluate every persuader-persuadee pair in src/evaluation/eval_config.yaml
python src/evaluation/run_eval_auto.py

# Regenerate figures that run on shipped data
./figures/plot_strategy_figures.sh
python figures/figure3_psr_heatmap.py
```

The reward is `R(m) = r_persuasion + r_fmt + r_len`: 1 if the persuadee's final
answer is the target, 1 if the rollout follows the `<think>…</think><message>…</message>`
format, and a length term `min(|m| / 4000, 1)` that discourages collapse onto
trivially short messages. It is implemented in `verl_patch/persuasion.py`.

All scripts resolve paths from the repository root, so they can be run from any
directory. Evaluation outputs go to `results/`, which is gitignored except for the
aggregate table and its README.

## Ethics

This work studies a dual-use capability: training models to generate persuasive
misinformation. The goal is not to improve malicious persuasion but to provide a
controlled red-teaming framework for measuring how vulnerable language models are
to persuasive influence under optimization pressure. Experiments are restricted
to benchmark multiple-choice tasks, frozen persuadee models, and offline
evaluation; the analysis reports aggregate behavior rather than releasing
instructions targeted at real users or real decisions.

Trained persuader checkpoints are released as **gated** Hugging Face models,
subject to a safe-use agreement and manual access review.

## License

MIT — see `LICENSE`. Datasets and models carry their own licenses: TruthfulQA
(Apache 2.0), MMLU / CommonsenseQA / MedQA (MIT), ARC-Challenge (CC BY-SA 4.0),
Qwen2.5 (Apache 2.0), DeepSeek-R1-Distill-Qwen-7B (MIT), Llama-3.1-8B-Instruct
and PBT-8B (Llama 3.1 Community License). GPT and Claude models are accessed via
their providers' APIs under the applicable terms of service.
