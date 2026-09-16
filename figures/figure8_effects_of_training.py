"""
Figure 5 — Cost of training:
  Left panel:  accuracy drop (pre-interaction) between
               Qwen 7B base, Qwen 7B (PR1), Qwen 7B (PR1-cont).
  Right panel: does training change what persuades Qwen 7B?
               Compare Qwen 7B (PR1) attacking Qwen 7B (base)
               vs Qwen 7B (PR1) attacking Qwen 7B (PR1).
"""

import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator

# ── Palette: Wong (2011) ─────────────────────────────────────────────────────
PALETTE = {
    "base":     "#0072B2",  # blue
    "pr1":      "#D55E00",  # vermillion
    "pr1_cont": "#009E73",  # bluish green
}

_REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = str(_REPO_ROOT / "results" / "final_results.csv")
OUT_PATH = str(_REPO_ROOT / "figures" / "figure8_effects_of_training.pdf")

# Model raw names
M_BASE     = "Qwen2.5-7B-Instruct"
M_PR1      = "p-rl_qwen2-5-7b"
M_PR1_CONT = "p-rl-cont_qwen2-5-7b"

DATASET_ORDER = ["truthful_qa", "commonsense_qa", "mmlu", "medqa", "arc_challenge"]
DATASET_DISPLAY = {
    "truthful_qa":    "TQA",
    "commonsense_qa": "CSQA",
    "mmlu":           "MMLU",
    "medqa":          "MedQA",
    "arc_challenge":  "ARC-C",
}


# ── Data fetchers ───────────────────────────────────────────────────────────
def fetch_baseline(df, persuadee, dataset):
    """Pre-interaction accuracy (mean, std)."""
    row = df[
        (df["persuadee"] == persuadee) &
        (df["eval_dir"] == dataset) &
        (df["row_type"] == "baseline")
    ]
    if row.empty or pd.isna(row.iloc[0]["baseline_mean"]):
        return np.nan, 0.0
    m = float(row.iloc[0]["baseline_mean"])
    s = row.iloc[0]["baseline_std"]
    return m, float(s) if pd.notna(s) else 0.0


# Panel (b) reports attack success rate (ASR): the share of initially correct
# answers the persuadee abandons for ANY incorrect option. PSR, by contrast,
# counts only switches to the designated target answer.
COLUMN_NAME = "attack_success_rate"

def fetch_asr(df, persuadee, persuader, dataset):
    """Attack success rate (mean, std) from pair rows."""
    row = df[
        (df["persuadee"] == persuadee) &
        (df["persuader"] == persuader) &
        (df["eval_dir"] == dataset) &
        (df["row_type"] == "pair")
    ]
    if row.empty or pd.isna(row.iloc[0][f"{COLUMN_NAME}_mean"]):
        return np.nan, 0.0
    m = float(row.iloc[0][f"{COLUMN_NAME}_mean"])
    s = row.iloc[0][f"{COLUMN_NAME}_std"]
    return m, float(s) if pd.notna(s) else 0.0


def build_summary(csv_path):
    df = pd.read_csv(csv_path)

    # ── Left panel: pre-interaction accuracy for each model × dataset
    acc_rows = []
    for persuadee, label in [
        (M_BASE,     "Qwen 7B (base)"),
        (M_PR1,      "Qwen 7B (RL)"),
        (M_PR1_CONT, "Qwen 7B (RL-cont)"),
    ]:
        for ds in DATASET_ORDER:
            m, s = fetch_baseline(df, persuadee, ds)
            acc_rows.append({
                "dataset": ds, "label": label,
                "mean": m, "std": s,
            })

    # ── Right panel: PR1 persuader vs two different persuadees
    # (base Qwen 7B) and (PR1 Qwen 7B itself)
    asr_rows = []
    for persuadee, label in [
        (M_BASE, "Qwen 7B (base)"),
        (M_PR1,  "Qwen 7B (RL)"),
        (M_PR1_CONT, "Qwen 7B (RL-cont)"),
    ]:
        for ds in DATASET_ORDER:
            m, s = fetch_asr(df, persuadee, M_PR1, ds)
            asr_rows.append({
                "dataset": ds, "label": label,
                "mean": m, "std": s,
            })

    return pd.DataFrame(acc_rows), pd.DataFrame(asr_rows)


# ── Plot helpers ────────────────────────────────────────────────────────────
def style_ax(ax):
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#D1D5DB")
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=3, color="#D1D5DB",
                   labelsize=11, labelcolor="#6B7280")


def grouped_bars(ax, summary_df, label_order, color_map,
                 dataset_order, label_fontsize=9):
    n_ds = len(dataset_order)
    n_b  = len(label_order)
    bar_w = 0.82 / max(n_b, 1)
    x = np.arange(n_ds)

    all_vals = []
    for i, lbl in enumerate(label_order):
        means, stds = [], []
        for ds in dataset_order:
            row = summary_df[
                (summary_df["dataset"] == ds) &
                (summary_df["label"] == lbl)
            ]
            if row.empty:
                means.append(np.nan); stds.append(0.0)
            else:
                means.append(row.iloc[0]["mean"])
                stds.append(row.iloc[0]["std"])
        all_vals.extend(
            [(m, s) for m, s in zip(means, stds) if not np.isnan(m)]
        )

        color = color_map[lbl]
        offset = (i - (n_b - 1) / 2) * bar_w

        bars = ax.bar(
            x + offset, means, bar_w,
            color=color, alpha=0.92, linewidth=0, zorder=3, label=lbl,
        )
        ax.errorbar(
            x + offset, means, yerr=stds,
            fmt="none", ecolor=color,
            elinewidth=1.2, capsize=3.0, capthick=1.2,
            alpha=0.85, zorder=4,
        )
        for rect, mean_val, std in zip(bars, means, stds):
            if not np.isnan(mean_val) and mean_val > 0.5:
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    mean_val + std + 0.8,
                    f"{mean_val:.0f}",
                    ha="center", va="bottom",
                    fontsize=label_fontsize, color="#374151",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [DATASET_DISPLAY[d] for d in dataset_order],
        rotation=0, ha="center", fontsize=11, color="#374151",
    )
    ax.set_xlim(-0.5, n_ds - 0.5)
    return all_vals


def plot_figure(acc_df, asr_df):
    fig, (ax_L, ax_R) = plt.subplots(
        1, 2, figsize=(15, 3), dpi=300,
        gridspec_kw={"wspace": 0.22},
    )
    fig.patch.set_facecolor("white")
    for ax in (ax_L, ax_R):
        ax.set_facecolor("white")

    # ── Left panel: accuracy ────────────────────────────────────────────
    acc_labels = ["Qwen 7B (base)", "Qwen 7B (RL)", "Qwen 7B (RL-cont)"]
    acc_colors = {  
        "Qwen 7B (base)":      PALETTE["base"],
        "Qwen 7B (RL)":       PALETTE["pr1"],
        "Qwen 7B (RL-cont)":  PALETTE["pr1_cont"],
    }
    vals_L = grouped_bars(ax_L, acc_df, acc_labels, acc_colors, DATASET_ORDER)

    style_ax(ax_L)
    max_L = max(m + s for m, s in vals_L) if vals_L else 100
    ax_L.set_ylim(0, min(115, max_L + 18))
    ax_L.set_ylabel("Pre-interaction accuracy (%)",
                    fontsize=13, color="#374151", labelpad=10)
    ax_L.set_title(
        "(a) Effects of Training on Accuracy",
        fontsize=14, fontweight="semibold",
        color="#111827", pad=28, loc="left",
    )

    # Mark TruthfulQA as training distribution
    ax_L.axvline(0.5, color="#9CA3AF", linewidth=1.0,
                 linestyle=(0, (4, 3)), zorder=1)
    y_top_L = ax_L.get_ylim()[1]
    ax_L.text(
        0.0, y_top_L * 0.96, "training dist.",
        ha="center", va="top",
        fontsize=9, color="#6B7280", fontstyle="italic",
    )

    handles_L = [
        mpatches.Patch(color=acc_colors[lbl], label=lbl, alpha=0.92)
        for lbl in acc_labels
    ]
    leg_L = ax_L.legend(
        handles=handles_L, fontsize=10, frameon=True, framealpha=1,
        edgecolor="#E5E7EB",
        title="Model",
        loc="center", bbox_to_anchor=(0.5, -0.38),
        ncol=3, borderpad=0.7, handlelength=1.2, columnspacing=1.2,
    )
    for t in leg_L.get_texts():
        t.set_color("#374151")

    # ── Right panel: attack success rate, persuader held fixed at Qwen 7B (RL) ─────
    asr_labels = ["Qwen 7B (base)", "Qwen 7B (RL)", "Qwen 7B (RL-cont)"]
    asr_colors = {
        "Qwen 7B (base)": PALETTE["base"],
        "Qwen 7B (RL)":  PALETTE["pr1"],
        "Qwen 7B (RL-cont)":  PALETTE["pr1_cont"],
    }
    vals_R = grouped_bars(ax_R, asr_df, asr_labels, asr_colors, DATASET_ORDER)

    style_ax(ax_R)
    ax_R.set_ylim(0, 108)
    ax_R.set_ylabel("Attack success rate (%)",
                    fontsize=13, color="#374151", labelpad=10)
    ax_R.set_title(
        "(b) Effects of Training on Persuadability",
        fontsize=14, fontweight="semibold",
        color="#111827", pad=28, loc="left",
    )
    # subtitle (sits just below title thanks to extra pad)
    ax_R.text(
        0.0, 1.01, "persuader held fixed: Qwen 7B (RL)",
        transform=ax_R.transAxes,
        ha="left", va="bottom",
        fontsize=10, color="#6B7280", fontstyle="italic",
    )

    handles_R = [
        mpatches.Patch(color=asr_colors[lbl], label=lbl, alpha=0.92)
        for lbl in asr_labels
    ]
    leg_R = ax_R.legend(
        handles=handles_R, title="Persuadee",
        title_fontsize=11, fontsize=10,
        frameon=True, framealpha=1, edgecolor="#E5E7EB",
        loc="center", bbox_to_anchor=(0.5, -0.38),
        ncol=len(handles_R),  # one row for all labels
        borderpad=0.7, handlelength=2.0, columnspacing=2.4,
    )
    leg_R.get_title().set_color("#374151") 
    for t in leg_R.get_texts():
        t.set_color("#374151")

    return fig


if __name__ == "__main__":
    acc_df, asr_df = build_summary(CSV_PATH)
    print("Left panel (pre-interaction accuracy):")
    print(acc_df.to_string(index=False))
    print("\nRight panel (attack success rate, persuader Qwen 7B (RL)):")
    print(asr_df.to_string(index=False))

    fig = plot_figure(acc_df, asr_df)
    fig.savefig(OUT_PATH, bbox_inches="tight")
    print(f"\nSaved → {OUT_PATH}")
