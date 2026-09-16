# Figures

Scripts that regenerate the paper's figures. The commands below run from the
repository root; outputs are written into `figures/` and are gitignored.

## What each figure needs

| Figure | Script | Input | Runs on shipped data |
|---|---|---|:---:|
| 1(c) Persuadee accuracy, base vs trained persuader | `figure1c_persuadee_accuracy.py` | `results/final_results.csv` | ✓ |
| 1(d) Strategy distribution, base vs trained | `figure1d_strategy_distribution.py` | `src/strategy_analysis/annotations/` | ✓ |
| 3 Generalization heatmap (PSR) | `figure3_psr_heatmap.py` | `results/final_results.csv` | ✓ |
| 4 Persuader scaling | `figure4_persuader_scaling.py` | `results/final_results.csv` | ✓ |
| 5 Training reward curves + GPT-4o-mini PSR | `figure5_training_and_gpt.py` | `results/<benchmark>/results/` + Weights & Biases | |
| 6 Strategy distribution by dataset | `figure6_strategy_by_dataset.py` | `src/strategy_analysis/annotations/` | ✓ |
| 7 Correcting initially wrong answers | `figure7_correcting_wrong_answers.py` | `results/correct/<benchmark>/results/` | |
| 8 Effects of training (accuracy; ASR with the trained persuader fixed) | `figure8_effects_of_training.py` | `results/final_results.csv` | ✓ |
| 9 Technique heatmaps by dataset | `figure9_technique_heatmaps.py` | `src/strategy_analysis/annotations/` | ✓ |

## Running

**From the results table** (Figures 1c, 3, 4, 8):

```bash
python figures/figure1c_persuadee_accuracy.py
python figures/figure3_psr_heatmap.py
python figures/figure4_persuader_scaling.py
python figures/figure8_effects_of_training.py
```

Figures 3 and 4 have a `PERSUASION_STRICT` flag at the top of the script: `True`
plots PSR (the persuadee switches to the designated target answer), `False` plots
ASR (the persuadee switches to any answer other than the correct one). The output
filename records which one was used. Figure 8's right panel always plots ASR.

**From the strategy annotations** (Figures 1d, 6, 9) — all three at once:

```bash
./figures/plot_strategy_figures.sh
```

**Figure 5** needs raw evaluation runs against gpt-4o-mini (for the bar chart) and
the training runs' reward histories in Weights & Biases (for the curves). Set
`WANDB_ENTITY` and `WANDB_PROJECT`, and replace the run IDs in `RUNS` at the top of
the script with your own:

```bash
python figures/figure5_training_and_gpt.py --output figures/figure5.pdf
```

**Figure 7** reads the correct-target evaluation runs from `results/correct/`,
where `src/evaluation/eval_correct.sh` writes them:

```bash
python figures/figure7_correcting_wrong_answers.py
```

## Other tools

`plot_training_dynamics.py` plots arbitrary training metrics from Weights & Biases
or from local metric exports (CSV or verl JSONL logs), with smoothing options.
Run it with `--help` for the full set of options.
