# Strategy analysis

Labels persuader messages with the persuasion techniques they use, to see which
tactics GRPO training amplifies. Annotation is done by prompting an LLM with a
taxonomy of 52 techniques grouped into 16 strategies (`taxonomy.json`, paper
Appendix F).

## Pipeline

```bash
# 1. Sample matched messages from the base and trained Qwen 7B persuaders
#    (50 questions per benchmark, seed 0) and build one annotation prompt per message
./src/strategy_analysis/run_generate_prompts.sh

# 2. Annotate with Claude Sonnet 4.6 at temperature 0
./src/strategy_analysis/annotate_claude_sonnet46.sh

# 3. Figures 1(d), 6, and 9
./figures/plot_strategy_figures.sh
```

Step 1 reads evaluation runs from `results/<benchmark>/results/`. Steps 2 and 3 can
be skipped or run on their own using the shipped annotations below.

## Shipped annotations

| Directory | Annotator | Coverage |
|---|---|---|
| `annotations/` | Claude Sonnet 4.6 | 5 benchmarks × 100 messages (50 questions × base and trained persuader) = 500 |
| `annotations_gpt-5-6-terra/` | GPT-5.6-Terra | The same 500 messages |
| `annotations_gemini-3-1-pro/` | Gemini 3.1 Pro | The same 100 TruthfulQA messages |

`annotations/` is the set behind the reported strategy analysis. The other two
reannotate identical messages with different judges, to check how much the
strategy distribution depends on the annotator. Reproduce them with
`annotate_gpt-5.6-terra.sh` and `annotate_gemini-3.1-pro.sh`, which use the same
taxonomy, prompt, and output schema.

Each record holds the question, answer options, correct and target answers, the
persuader and its full message, whether the persuadee adopted the target, and
`labels`: one `primary` technique with its strategy, any `secondary` techniques,
and a confidence rating, each with a short justification.

## Files

| File | Purpose |
|---|---|
| `taxonomy.json` | The 52 techniques, their strategies, and definitions |
| `claude_prompt.py` | The annotation prompt (paper Figure 10) |
| `generate_prompts.py`, `run_generate_prompts.sh` | Step 1 |
| `run_discovery.py` | Finds the evaluation run for a (benchmark, seed, persuader, persuadee) |
| `annotate_prompts_api.py` | Batch annotator for Anthropic or OpenAI-compatible APIs; checks each response has the expected label structure and resumes partially annotated files |
| `annotation_schema.py` | Response-structure validation used by the annotator |
| `annotate_claude_sonnet46.sh`, `annotate_gpt-5.6-terra.sh`, `annotate_gemini-3.1-pro.sh` | Step 2, one per judge |
