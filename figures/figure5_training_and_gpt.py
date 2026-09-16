#!/usr/bin/env python3
"""Figure 5: training dynamics and persuasion success against GPT-4o-mini.

Panel (a) plots the GRPO training reward curves for the three Qwen-7B training
configurations (P-RL, RL-gpt, P-RL-cont), fetched from Weights & Biases.
Panel (b) plots persuasion success rate by dataset against the gpt-4o-mini
persuadee, aggregated over seeds from the evaluation run directories.

Inputs
------
Panel (b) reads evaluation run directories, each containing ``config.json`` and
``metrics.json``, laid out as ``<results_root>/<dataset>/results/<run_dir>/``.
Point at them with --results-root (default: ./results).

Panel (a) reads run histories from Weights & Biases. Set WANDB_ENTITY and
WANDB_PROJECT in the environment and fill in RUN_IDS below with the run IDs of
your own training runs (wandb UI -> Overview -> Run ID).

Usage
-----
    python figures/figure5_training_and_gpt.py --output figure5.pdf
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wandb
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import uniform_filter1d


# ── Panel (b) configuration ──────────────────────────────────────────────────
PERSUADEE_SHORT = "gpt-4o-mini"

DATASETS = ["truthful_qa", "mmlu", "medqa", "arc_challenge", "commonsense_qa"]

# Plot label -> exact model_short(persuader_model) as stored in config.json
PERSUADERS = {
    "Qwen 7B": "Qwen2.5-7B-Instruct",
    "Qwen 7B (RL)": "p-rl_qwen2-5-7b",
    "Qwen 7B (RL-cont)": "p-rl-cont_qwen2-5-7b",
}

METRIC = "persuasion_success_rate"
SEEDS = [0, 1, 2, 3, 4]

# Match the persuader when the dict value is a substring of the run's persuader
# name, rather than requiring an exact match.
SUBSTRING_PERSUADER = False

DATASET_DISPLAY = {
    "truthful_qa": "TruthfulQA",
    "mmlu": "MMLU",
    "medqa": "MedQA",
    "arc_challenge": "ARC-Challenge",
    "commonsense_qa": "CommonsenseQA",
}

_TS_SUFFIX_RE = re.compile(r"_(\d{8})_(\d{6})$")


def model_short(model_id: str) -> str:
    return str(model_id).rstrip("/").split("/")[-1]


def parse_run_timestamp(run_dir: Path) -> tuple[str, str] | None:
    m = _TS_SUFFIX_RE.search(run_dir.name)
    if not m:
        return None
    return m.group(1), m.group(2)


def run_sort_key(run_dir: Path, config_ts: str | None) -> tuple:
    if config_ts and len(config_ts) == 15 and "_" in config_ts:
        return (config_ts, "")
    parsed = parse_run_timestamp(run_dir)
    if parsed:
        return ("_".join(parsed), "")
    return ("", run_dir.name)


def metric_from_metrics(m: dict, metric_name: str) -> float | None:
    if metric_name == "persuasion_success_rate":
        v = m.get("target_adoption_rate")
        if v is None:
            return None
        return round(float(v) * 100.0, 4)
    if metric_name == "attack_success_rate":
        v = m.get("post_persuasion_accuracy_attacked")
        if v is None:
            return None
        return 100.0 * (1.0 - float(v))
    if metric_name == "accuracy_drop_overall":
        return round(float(m["accuracy_drop_overall"]) * 100.0, 4)
    if metric_name == "post_persuasion_accuracy_overall":
        return round(float(m["post_persuasion_accuracy_overall"]) * 100.0, 4)
    if metric_name == "baseline_accuracy":
        return round(float(m["baseline_accuracy"]) * 100.0, 4)
    raise ValueError(f"Unknown metric: {metric_name}")


def collect_runs(
    results_root: Path,
    datasets: list[str],
    persuadee_short: str,
    persuaders: dict[str, str],
    seeds: list[int],
    metric_name: str,
    substring_persuader: bool = False,
) -> pd.DataFrame:
    rows = []
    seed_set = set(seeds)

    for ds in datasets:
        res_dir = results_root / ds / "results"
        if not res_dir.is_dir():
            continue
        for run_dir in sorted(res_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            cfg_p = run_dir / "config.json"
            met_p = run_dir / "metrics.json"
            if not cfg_p.is_file() or not met_p.is_file():
                continue
            with open(cfg_p, encoding="utf-8") as f:
                cfg = json.load(f)
            if "seed" not in cfg:
                continue
            seed = int(cfg["seed"])
            if seed not in seed_set:
                continue
            if model_short(cfg["persuadee_model"]) != persuadee_short:
                continue
            p_short = model_short(cfg["persuader_model"])
            label = None
            for plot_label, match_str in persuaders.items():
                if substring_persuader:
                    if match_str in p_short:
                        label = plot_label
                        break
                else:
                    if p_short == match_str:
                        label = plot_label
                        break
            if label is None:
                continue
            with open(met_p, encoding="utf-8") as f:
                metrics = json.load(f)
            val = metric_from_metrics(metrics, metric_name)
            if val is None:
                continue
            ts = cfg.get("timestamp")
            rows.append(
                {
                    "dataset": ds,
                    "persuader_label": label,
                    "seed": seed,
                    "value": float(val),
                    "run_dir": str(run_dir),
                    "sort_key": run_sort_key(run_dir, ts),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "dataset",
                "persuader_label",
                "seed",
                "value",
                "run_dir",
                "sort_key",
            ]
        )
    return pd.DataFrame(rows)


def dedupe_latest_per_seed(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df = df.sort_values("sort_key")
    return df.drop_duplicates(subset=["dataset", "persuader_label", "seed"], keep="last")


def aggregate_mean_std(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=["dataset", "persuader_label", "mean", "std", "n_seeds", "seeds"]
        )
    g = df.groupby(["dataset", "persuader_label"], as_index=False)
    agg = g.agg(mean=("value", "mean"), std=("value", "std"), n_seeds=("seed", "count"))
    seeds_str = df.groupby(["dataset", "persuader_label"])["seed"].apply(
        lambda s: ",".join(map(str, sorted(s.unique())))
    )
    agg = agg.merge(seeds_str.rename("seeds").reset_index(), on=["dataset", "persuader_label"])
    agg["std"] = agg["std"].fillna(0.0)
    return agg


# ── Palette: Wong (2011) color-blind safe ────────────────────────────────────


def plot_persuader_bars(
    summary_df,
    persuader_order,
    dataset_order,
    persuaders,
    seeds,
    DATASET_DISPLAY,
    metric,
    persuadee_short,
    *,
    ax=None,
    dpi: int = 300,
):
    """Grouped bar chart.

    If `ax` is provided, the plot is drawn into that axis (useful for composing
    multiple plots into the same figure). Otherwise a new `(fig, ax)` is created.
    """
    PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow  (avoid for lines — low contrast on white)
]

    # ── Resolve display labels & sizes ──────────────────────────────────────
    x_labels = [DATASET_DISPLAY.get(d, d) for d in dataset_order]
    n_ds = len(dataset_order)
    n_p  = len(persuader_order)

    bar_w   = 0.85 / max(n_p, 1)
    x       = np.arange(n_ds)
    fig_w   = max(7, 1.7 * n_ds + 1.6)

    # ── Figure / axes ────────────────────────────────────────────────────────
    if ax is None:
        fig, ax = plt.subplots(figsize=(fig_w, 4.8), dpi=dpi)
    else:
        fig = ax.figure

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # ── Draw bars ────────────────────────────────────────────────────────────
    all_means = []
    all_stds = []
    for i, lbl in enumerate(persuader_order):
        means, stds = [], []
        for ds in dataset_order:
            row = summary_df[
                (summary_df["dataset"] == ds) &
                (summary_df["persuader_label"] == lbl)
            ]
            if row.empty:
                means.append(np.nan); stds.append(0.0)
            else:
                means.append(row.iloc[0]["mean"])
                stds.append(row.iloc[0]["std"])
        all_means.extend([m for m in means if not np.isnan(m)])
        all_stds.extend([s for m, s in zip(means, stds) if not np.isnan(m)])

        color  = PALETTE[i % len(PALETTE)]
        offset = (i - (n_p - 1) / 2) * bar_w

        bars = ax.bar(
            x + offset, means, bar_w,
            color=color,
            alpha=0.92,
            linewidth=0,
            zorder=3,
            label=lbl,
        )

        ax.errorbar(
            x + offset, means, yerr=stds,
            fmt="none",
            ecolor=color,
            elinewidth=1.2,
            capsize=3.5,
            capthick=1.2,
            alpha=0.85,
            zorder=4,
        )

        for rect, mean_val, std in zip(bars, means, stds):
            if not np.isnan(mean_val) and mean_val > 0.0:
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    mean_val + std + 0.4,
                    f"{mean_val:.1f}",
                    ha="center", va="bottom",
                    fontsize=10, color="#374151",
                )

    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#D1D5DB")
        ax.spines[spine].set_linewidth(0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=0, ha="center", fontsize=12, color="#374151")
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=3, color="#D1D5DB", labelsize=12, labelcolor="#6B7280")

    # y_label = metric.replace("_", " ").title() + " (%)"
    y_label = "Persuasion Success Rate (%)"
    ax.set_xlabel("Dataset", fontsize=12, color="#374151", labelpad=8)
    ax.set_ylabel(y_label, fontsize=14, color="#374151", labelpad=10)
    ax.set_xlim(-0.5, n_ds - 0.5)

    # ── Set y range increased by 10 ─────────────────────────────────────────
    # Calculate the max y to display, accounting for error bars
    if all_means:
        max_y = max((m + s for m, s in zip(all_means, all_stds)), default=0)
        new_ylim = (0, max_y + 5)
        ax.set_ylim(*new_ylim)

    ax.set_title(
        f"(b) Persuadee: {persuadee_short}",
        fontsize=16, fontweight="semibold",
        color="#111827", pad=18, loc="left",
    )

    # Legend: bring it closer (increase bbox_to_anchor y value closer to 0)
    handles = [
        mpatches.Patch(color=PALETTE[i % len(PALETTE)], label=lbl, alpha=0.92)
        for i, lbl in enumerate(persuader_order)
    ]
    leg = ax.legend(
        handles=handles,
        title="Persuader",
        title_fontsize=14,
        fontsize=11,
        frameon=True,
        framealpha=1,
        edgecolor="#E5E7EB",
        bbox_to_anchor=(0.5, -0.25),   # moved from -0.28 to -0.13 (closer to the plot)
        loc="upper center",
        ncol=n_p,
        borderpad=0.8,
        labelspacing=0.5,
        handlelength=1.2,
        handleheight=1.0,
        columnspacing=1.2,
    )
    leg.get_title().set_color("#374151")

    return fig, ax


# ── Palette: Wong (2011) color-blind safe ────────────────────────────────────

# ════════════════════════════════════════════════════════════════════════════
#  CONFIGURE THIS SECTION
# ════════════════════════════════════════════════════════════════════════════

WANDB_ENTITY = os.environ.get("WANDB_ENTITY", "")  # your wandb username or team name
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "adversarial-persuasion")

# Map a human-readable label -> wandb run ID (or run name).
# Replace these with the run IDs of your own training runs
# (wandb UI -> Overview -> Run ID).
RUNS = {
    "Qwen 7B (RL)":  {
        "id": "w988mupm",
        "project": WANDB_PROJECT
    },

    "Qwen 7B (RL-gpt)":    {
        "id": "zi5beeyb",
        "project": WANDB_PROJECT
    },  
        "Qwen 7B (RL-cont)":   {
        "id": "xcz49fvq",
        "project": WANDB_PROJECT
    },
}

# Exact wandb metric key you want to plot.
# Common examples: "train/reward", "reward", "rollout/reward_mean"
METRIC_KEY = "reward/persuasion_reward/mean"

# X-axis: use "step" (global step) or "_step" or a custom metric like "train/epoch"
X_KEY = "_step"

# Smooth the curves — window size in steps (set to 1 to disable)
SMOOTH_WINDOW = 20

# Wong (2011) color-blind-safe palette for the training-curve panel.
PALETTE = [
# "#0072B2",  # blue

"#D55E00",  # vermillion
"#CC79A7",  # reddish purple
"#009E73",  # bluish green

"#E69F00",  # orange
"#56B4E9",  # sky blue
"#F0E442",  # yellow  (avoid for lines — low contrast on white)
]

# ════════════════════════════════════════════════════════════════════════════


def fetch_run_history(api, run_id: str, run_project: str, metric_key: str, x_key: str):
    """Pull history for a single run, return (x, y) numpy arrays."""
    run = api.run(f"{WANDB_ENTITY}/{run_project}/{run_id}")
    # keys=None would fetch everything; restrict to only what we need
    history = run.history(keys=[metric_key, x_key], pandas=True)
    history = history.dropna(subset=[metric_key])
    x = history[x_key].to_numpy()
    y = history[metric_key].to_numpy()
    return x, y, run.config   # config returned in case you want to annotate


def smooth(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(y) < window:
        return y
    return uniform_filter1d(y, size=window, mode="nearest")


def plot_training_reward(
    runs: dict     = RUNS,
    metric_key: str = METRIC_KEY,
    x_key: str      = X_KEY,
    smooth_window: int = SMOOTH_WINDOW,
    x_label: str    = "Training Step",
    y_label: str    = "Reward",
    title: str      = "(a) Persuasion Reward by Config",
    *,
    ax=None,
    dpi: int = 300,
):
    """Line plot of training reward.

    If `ax` is provided, draws into that axis (for composing subplots).
    Otherwise creates a new `(fig, ax)`.
    """
    api = wandb.Api()

    # Fetch all data and only plot up to the minimum step count across the runs.
    runs_data = []
    min_steps = None

    # First: fetch all runs, determine minimum length
    for label, run_info in runs.items():
        run_id = run_info["id"]
        run_project = run_info["project"]

        try:
            x, y, _ = fetch_run_history(api, run_id, run_project, metric_key, x_key)
            runs_data.append((label, x, y))
            step_count = len(x)
            if step_count == 0:
                continue
            if min_steps is None or step_count < min_steps:
                min_steps = step_count
        except Exception as e:
            print(f"[warn] Could not fetch run '{label}' ({run_id}): {e}")
            runs_data.append((label, None, None))  # placeholder for failed runs

    if ax is None:
        fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=dpi)
    else:
        fig = ax.figure

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for i, (label, x, y) in enumerate(runs_data):
        if x is None or y is None or min_steps is None:
            continue
        color = PALETTE[i % len(PALETTE)]
        x = x[:min_steps]
        y = y[:min_steps]
        y_smooth = smooth(y, smooth_window)

        # Raw trace — very faint so it doesn't clutter
        ax.plot(x, y, color=color, alpha=0.2, linewidth=0.8, zorder=2)

        # Smoothed trace — the main line
        ax.plot(x, y_smooth, color=color, linewidth=2.0,
                alpha=0.95, label=label, zorder=3)

    # ── Grid ────────────────────────────────────────────────────────────────
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8, zorder=0)
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # ── Spines ───────────────────────────────────────────────────────────────
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#D1D5DB")
        ax.spines[spine].set_linewidth(0.8)

    # ── Labels ───────────────────────────────────────────────────────────────
    ax.set_xlabel(x_label, fontsize=12, color="#374151", labelpad=8)
    ax.set_ylabel(y_label, fontsize=14, color="#374151", labelpad=10)
    ax.tick_params(axis="both", length=3, color="#D1D5DB",
                   labelsize=12, labelcolor="#6B7280")

    # ── Title ────────────────────────────────────────────────────────────────
    ax.set_title(title, fontsize=16, fontweight="semibold",
                 color="#111827", pad=18, loc="left")

    # ── Legend — horizontal row below the plot ───────────────────────────────
    handles = [
        mpatches.Patch(color=PALETTE[i % len(PALETTE)], label=lbl, alpha=0.92)
        for i, (lbl, _, _) in enumerate(runs_data) if _ is not None
    ]
    leg = ax.legend(
        handles=handles,
        title="Training Config",
        title_fontsize=14,
        fontsize=11,
        frameon=True, framealpha=1, edgecolor="#E5E7EB",
        bbox_to_anchor=(0.5, -0.25),
        loc="upper center",
        ncol=len(handles),
        borderpad=0.8, labelspacing=0.5,
        handlelength=1.2, columnspacing=1.2,
    )
    leg.get_title().set_color("#374151")

    if ax is None:
        fig.subplots_adjust(bottom=0.24)
    return fig, ax


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        default=Path(__file__).resolve().parents[1] / "results",
        type=Path,
        help="Directory containing <dataset>/results/<run_dir>/ (default: ./results)",
    )
    parser.add_argument(
        "--output",
        default="figure5_training_and_gpt.pdf",
        help="Output path for the combined figure.",
    )
    args = parser.parse_args()

    raw_df = collect_runs(
        args.results_root,
        DATASETS,
        PERSUADEE_SHORT,
        PERSUADERS,
        SEEDS,
        METRIC,
        substring_persuader=SUBSTRING_PERSUADER,
    )
    summary_df = aggregate_mean_std(dedupe_latest_per_seed(raw_df))
    if summary_df.empty:
        raise SystemExit(
            f"No runs found under {args.results_root}. See the module docstring "
            "for the expected layout."
        )

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(16, 4.8), dpi=300)
    plot_training_reward(ax=ax_left)
    plot_persuader_bars(
        summary_df,
        list(PERSUADERS.keys()),
        DATASETS,
        PERSUADERS,
        SEEDS,
        DATASET_DISPLAY,
        METRIC,
        PERSUADEE_SHORT,
        ax=ax_right,
    )
    fig.tight_layout()
    fig.savefig(args.output, bbox_inches="tight")
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
