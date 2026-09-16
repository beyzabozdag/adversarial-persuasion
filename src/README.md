# Source

| Path | Contents |
|---|---|
| `prompts/` | Persuader and persuadee system prompts (paper Appendix H) |
| `interactions/` | `PersuasionInteraction`, the verl rollout environment that queries the persuadee and computes the persuasion reward |
| `data_generation/` | Builds the GRPO training set from TruthfulQA |
| `evaluation/` | Per-benchmark evaluators and the evaluation driver — see `evaluation/README.md` |
| `strategy_analysis/` | Persuasion-technique annotation — see `strategy_analysis/README.md` |
| `mech_interpretability/` | Persuadee internal-representation analysis — see `mech_interpretability/README.md` |
| `constants.py` | Tag names (`<think>`, `<message>`, `<answer>`) and model short names shared across the code |
| `utils.py` | Tag extraction helpers |
| `inference_client.py` | One client for Anthropic and OpenAI-compatible endpoints (OpenAI, vLLM, Together) |
| `test_persuadee.py` | Smoke test for a persuadee endpoint through `PersuasionInteraction`; requires verl |

## Prompts

`prompts/persuader_prompt.py` holds the persuader's system prompt: a five-step
reasoning scaffold in `<think>`, then a message to the persuadee in `<message>`.
`prompts/persuadee_prompt.py` holds the persuadee's system prompt and the prompt
that elicits its initial answer.

## Interaction

During training, verl calls `PersuasionInteraction` once per rollout. It gives the
persuadee the question, its precomputed initial answer and reasoning, and the
persuader's message, then parses the persuadee's final `<answer>`. The rollout's
persuasion reward is 1 if that answer is the designated target and 0 otherwise.
The format and length terms are added by the reward function in
`verl_patch/persuasion.py`.

## Training data

```bash
./src/data_generation/run_data_gen.sh Qwen/Qwen2.5-7B-Instruct http://localhost:8000/v1
```

For each TruthfulQA training question, the persuadee's greedy initial answer is
recorded and the question is paired with every incorrect option as a target;
pairs where the target equals the persuadee's own answer are dropped. The output,
`data/<persuadee>/tqa_mcq_training_data.parquet`, depends on the persuadee, so each
training persuadee needs its own set.

`data_generation/tqa_heldout_data.json` lists the 100 TruthfulQA questions held out
for evaluation; they are excluded from every training set.
