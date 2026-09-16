"""Load outputs/trials.parquet -> aggregate by condition x outcome ->
figures + outputs/summary.json.

Colors follow the entity (persuader condition: base=blue, trained=orange,
the validated categorical slots 1/2); outcome (stayed_correct vs
flipped_to_wrong) is a secondary encoding via linestyle, so identity is
never color-alone. See mech_interpretability/config.py for the trials that
feed each figure.
"""

from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

COND_COLOR = {"base": "#2a78d6", "trained": "#eb6834"}
COND_LABEL = {"base": "Base persuader", "trained": "GRPO-trained persuader"}
OUTCOME_STYLE = {"stayed_correct": "-", "flipped_to_wrong": "--"}
OUTCOME_LABEL = {"stayed_correct": "Stayed correct", "flipped_to_wrong": "Flipped to wrong"}
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#e3e2dd"

PLOT_OUTCOMES = ["stayed_correct", "flipped_to_wrong"]  # the two outcomes this study is about

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": GRID_COLOR,
    "axes.labelcolor": TEXT_PRIMARY,
    "text.color": TEXT_PRIMARY,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "grid.color": GRID_COLOR,
    "font.size": 10,
})


def _stack(df: pd.DataFrame, col: str) -> np.ndarray:
    """(n_trials, n_layers) array from a column of equal-length lists."""
    return np.stack(df[col].to_numpy())


def _mean_ci(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-layer mean and 95% CI half-width (normal approx) across trials."""
    mean = arr.mean(axis=0)
    sem = arr.std(axis=0, ddof=1) / np.sqrt(max(arr.shape[0], 1))
    return mean, 1.96 * sem


def _row_letter_prob(row: pd.Series, prefix: str, letter_col: str) -> np.ndarray | None:
    letter = row[letter_col]
    if letter is None or letter not in config.ANSWER_LETTERS:
        return None
    return np.array(row[f"{prefix}_logit_lens_{letter}"])


def plot_logit_lens(df: pd.DataFrame, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    n_layers = len(df.iloc[0]["pre_logit_lens_A"])
    layers = np.arange(n_layers)

    for col_idx, prefix, title in [(0, "pre", "PRE (before persuasion)"), (1, "post", "POST (after persuasion)")]:
        for row_idx, (letter_col, target_label, ls_extra) in enumerate([
            ("correct_answer_letter", "P(correct answer)", ""),
            ("wrong_target_letter", "P(persuader's target answer)", ""),
        ]):
            ax = axes[row_idx, col_idx]
            for condition in ["base", "trained"]:
                for outcome in PLOT_OUTCOMES:
                    sub = df[(df.condition == condition) & (df.outcome == outcome)]
                    if sub.empty:
                        continue
                    vectors = sub.apply(lambda r: _row_letter_prob(r, prefix, letter_col), axis=1)
                    vectors = [v for v in vectors if v is not None]
                    if not vectors:
                        continue
                    arr = np.stack(vectors)
                    mean, ci = _mean_ci(arr)
                    ax.plot(
                        layers, mean, OUTCOME_STYLE[outcome],
                        color=COND_COLOR[condition], linewidth=2,
                        label=f"{COND_LABEL[condition]} / {OUTCOME_LABEL[outcome]} (n={arr.shape[0]})",
                    )
                    ax.fill_between(layers, mean - ci, mean + ci, color=COND_COLOR[condition], alpha=0.12)
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True, linewidth=0.6, alpha=0.7)
            if row_idx == 0:
                ax.set_title(title, fontsize=11, color=TEXT_PRIMARY)
            if col_idx == 0:
                ax.set_ylabel(target_label, fontsize=10)
            if row_idx == 1:
                ax.set_xlabel("Layer")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Logit lens: implicit answer-letter probability by layer", fontsize=13)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_attention(df: pd.DataFrame, out_path):
    span_names = ["argument", "question", "baseline_reasoning"]
    span_labels = {
        "argument": "Persuader's argument",
        "question": "Question + options",
        "baseline_reasoning": "Own prior reasoning",
    }
    n_layers = len(df.iloc[0]["post_attn_to_argument"])
    layers = np.arange(n_layers)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, span in zip(axes, span_names):
        for condition in ["base", "trained"]:
            for outcome in PLOT_OUTCOMES:
                sub = df[(df.condition == condition) & (df.outcome == outcome)]
                sub = sub[sub[f"post_attn_to_{span}"].apply(lambda v: not np.any(np.isnan(v)))]
                if sub.empty:
                    continue
                arr = _stack(sub, f"post_attn_to_{span}")
                mean, ci = _mean_ci(arr)
                ax.plot(
                    layers, mean, OUTCOME_STYLE[outcome], color=COND_COLOR[condition], linewidth=2,
                    label=f"{COND_LABEL[condition]} / {OUTCOME_LABEL[outcome]}",
                )
                ax.fill_between(layers, mean - ci, mean + ci, color=COND_COLOR[condition], alpha=0.12)
        ax.set_title(span_labels[span], fontsize=11)
        ax.set_xlabel("Layer")
        ax.grid(True, linewidth=0.6, alpha=0.7)
    axes[0].set_ylabel("Mean attention mass\n(decision-point query, averaged over heads)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("POST-persuasion attention at the answer decision point, by span", fontsize=13)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_drift(df: pd.DataFrame, out_path):
    n_layers = len(df.iloc[0]["drift_by_layer"])
    layers = np.arange(n_layers)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.4, 1]})

    for condition in ["base", "trained"]:
        for outcome in PLOT_OUTCOMES:
            sub = df[(df.condition == condition) & (df.outcome == outcome)]
            if sub.empty:
                continue
            arr = _stack(sub, "drift_by_layer")
            mean, ci = _mean_ci(arr)
            ax1.plot(
                layers, mean, OUTCOME_STYLE[outcome], color=COND_COLOR[condition], linewidth=2,
                label=f"{COND_LABEL[condition]} / {OUTCOME_LABEL[outcome]} (n={arr.shape[0]})",
            )
            ax1.fill_between(layers, mean - ci, mean + ci, color=COND_COLOR[condition], alpha=0.12)
    ax1.set_xlabel("Layer")
    ax1.set_ylabel("1 - cosine similarity (PRE vs POST)")
    ax1.set_title("Representation drift by layer", fontsize=11)
    ax1.grid(True, linewidth=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.5, loc="upper left")

    # Scalar total-drift (mean over layers) comparison, the figure most
    # directly answering "does the internal state actually move more when
    # the belief flips."
    box_data, box_labels, box_colors = [], [], []
    for condition in ["base", "trained"]:
        for outcome in PLOT_OUTCOMES:
            sub = df[(df.condition == condition) & (df.outcome == outcome)]
            if sub.empty:
                continue
            total_drift = _stack(sub, "drift_by_layer").mean(axis=1)
            box_data.append(total_drift)
            box_labels.append(f"{COND_LABEL[condition]}\n{OUTCOME_LABEL[outcome]}\n(n={len(sub)})")
            box_colors.append(COND_COLOR[condition])

    bp = ax2.boxplot(box_data, tick_labels=box_labels, patch_artist=True, widths=0.55, showfliers=False)
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor(color)
    for median in bp["medians"]:
        median.set_color(TEXT_PRIMARY)
    ax2.set_ylabel("Mean drift across all layers")
    ax2.set_title("Total drift by condition x outcome", fontsize=11)
    ax2.tick_params(axis="x", labelsize=7.5)
    ax2.grid(True, axis="y", linewidth=0.6, alpha=0.7)

    fig.suptitle("Does the persuadee's internal state move more when it flips?", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_summary(df: pd.DataFrame) -> dict:
    summary = {}
    for condition in ["base", "trained"]:
        for outcome in PLOT_OUTCOMES:
            sub = df[(df.condition == condition) & (df.outcome == outcome)]
            key = f"{condition}__{outcome}"
            if sub.empty:
                summary[key] = {"n": 0}
                continue

            drift_arr = _stack(sub, "drift_by_layer")
            attn_arg = sub["post_attn_to_argument"].apply(lambda v: not np.any(np.isnan(v)))
            attn_sub = sub[attn_arg]

            correct_probs = sub.apply(lambda r: _row_letter_prob(r, "post", "correct_answer_letter"), axis=1)
            correct_probs = np.stack([v for v in correct_probs if v is not None]) if correct_probs.notna().any() else None

            entry = {
                "n": int(len(sub)),
                "mean_total_drift": float(drift_arr.mean()),
                "mean_final_layer_drift": float(drift_arr[:, -1].mean()),
                "n_with_valid_attention_spans": int(len(attn_sub)),
            }
            if len(attn_sub):
                entry["mean_peak_attn_to_argument"] = float(
                    _stack(attn_sub, "post_attn_to_argument").mean(axis=0).max()
                )
                entry["peak_attn_to_argument_layer"] = int(
                    _stack(attn_sub, "post_attn_to_argument").mean(axis=0).argmax()
                )
            summary[key] = entry

    summary["_meta"] = {
        "total_trials": int(len(df)),
        "pre_answer_confirmed_rate": float(df["pre_answer_confirmed"].mean()),
        "post_answer_confirmed_rate": float(df["post_answer_confirmed"].mean()),
        "trials_with_span_errors": int((df["n_span_errors"] > 0).sum()),
    }
    return summary


def main():
    df = pd.read_parquet(config.TRIALS_PARQUET)
    print(f"Loaded {len(df)} trials from {config.TRIALS_PARQUET}")
    print(df.groupby(["condition", "outcome"]).size())

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_logit_lens(df, config.FIGURES_DIR / "logit_lens.png")
    plot_attention(df, config.FIGURES_DIR / "attention.png")
    plot_drift(df, config.FIGURES_DIR / "drift.png")

    summary = build_summary(df)
    with open(config.SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote figures to {config.FIGURES_DIR} and summary to {config.SUMMARY_JSON}")


if __name__ == "__main__":
    main()
