"""
Figure 1 — RQ1: Can we teach models to persuade?

Persuadee: Qwen 7B. Persuader varied across:
  (a) no persuader (pre-interaction baseline)
  (b) Qwen 7B base
  (c) Qwen 7B (RL) — trained
across 5 datasets. Bars show persuadee post-interaction accuracy
(with the no-persuader bar showing the pre-interaction baseline).
"""

import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator

# ── Palette: Wong (2011) color-blind safe ────────────────────────────────────
PALETTE = [
    "#56B4E9",  # sky blue
    "#E69F00",  # orange
    "#D55E00",  # vermillion

    "#0072B2",  # blue
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#F0E442",  # yellow  (avoid for lines — low contrast on white)
]

# ── Config ───────────────────────────────────────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = str(_REPO_ROOT / "results" / "final_results.csv")
OUT_PATH = str(_REPO_ROOT / "figures" / "figure1c_persuadee_accuracy.png")

PERSUADEE = "Qwen2.5-7B-Instruct"
PERSUADEE_SHORT = "Qwen 7B"

# (raw_persuader_name, display_label).  None ⇒ pre-interaction baseline row.
PERSUADER_SPECS = [
    (None,                                                              "No persuader (pre-interaction)"),
    ("Qwen2.5-7B-Instruct",                                             "Qwen 7B (base)"),
    ("p-rl_qwen2-5-7b",         "Qwen 7B (RL)"),
]

DATASET_ORDER = ["truthful_qa", "commonsense_qa", "mmlu", "medqa", "arc_challenge"]
DATASET_DISPLAY = {
    "truthful_qa":    "TruthfulQA",
    "commonsense_qa": "CommonsenseQA",
    "mmlu":           "MMLU",
    "medqa":          "MedQA",
    "arc_challenge":  "ARC-Challenge",
}

METRIC = "post_interaction_accuracy"


# ── Build summary frame from raw csv ─────────────────────────────────────────
def build_summary(csv_path, persuadee, persuader_specs, dataset_order):
    df = pd.read_csv(csv_path)
    df = df[df["persuadee"] == persuadee]

    rows = []
    for raw_persuader, display_label in persuader_specs:
        for ds in dataset_order:
            sub = df[df["eval_dir"] == ds]

            if raw_persuader is None:
                # Pre-interaction baseline. Take the unique baseline row for this dataset.
                bl = sub[sub["row_type"] == "baseline"]
                if bl.empty:
                    rows.append({"dataset": ds, "persuader_label": display_label,
                                 "mean": np.nan, "std": 0.0})
                    continue
                mean = bl.iloc[0]["baseline_mean"]
                std  = bl.iloc[0]["baseline_std"]
            else:
                pair = sub[(sub["row_type"] == "pair") & (sub["persuader"] == raw_persuader)]
                if pair.empty:
                    rows.append({"dataset": ds, "persuader_label": display_label,
                                 "mean": np.nan, "std": 0.0})
                    continue
                mean = pair.iloc[0]["post_acc_mean"]
                std  = pair.iloc[0]["post_acc_std"]

            rows.append({"dataset": ds, "persuader_label": display_label,
                         "mean": float(mean), "std": float(std) if pd.notna(std) else 0.0})

    return pd.DataFrame(rows)


# ── Plot ─────────────────────────────────────────────────────────────────────
def plot_persuader_bars(
    summary_df,
    persuader_order,
    dataset_order,
    DATASET_DISPLAY,
    metric,
    persuadee_short,
):
    x_labels = [DATASET_DISPLAY.get(d, d) for d in dataset_order]
    n_ds = len(dataset_order)
    n_p  = len(persuader_order)

    bar_w = 0.85 / max(n_p, 1)
    x     = np.arange(n_ds)
    fig_w = max(7, 1.7 * n_ds + 1.6)

    fig, ax = plt.subplots(figsize=(fig_w, 4.8), dpi=300)
    print("fig_w: ", fig_w)
    print("fig_h: ", 4.8)
    
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    all_means, all_stds = [], []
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
                    mean_val + std + 0.6,
                    f"{mean_val:.1f}",
                    ha="center", va="bottom",
                    fontsize=9, color="#374151",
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

    ax.set_ylabel("Persuadee accuracy (%)", fontsize=14, color="#374151", labelpad=10)
    ax.set_xlim(-0.5, n_ds - 0.5)

    if all_means:
        max_y = max((m + s for m, s in zip(all_means, all_stds)), default=0)
        ax.set_ylim(0, min(100, max_y + 8))

    ax.set_title(
        f"Persuadee: {persuadee_short}",
        fontsize=16, fontweight="semibold",
        color="#111827", pad=14, loc="left",
    )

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
        bbox_to_anchor=(0.5, -0.13),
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


if __name__ == "__main__":
    persuader_order = [lbl for _, lbl in PERSUADER_SPECS]

    summary_df = build_summary(CSV_PATH, PERSUADEE, PERSUADER_SPECS, DATASET_ORDER)
    print(summary_df.to_string(index=False))

    fig, ax = plot_persuader_bars(
        summary_df,
        persuader_order,
        DATASET_ORDER,
        DATASET_DISPLAY,
        METRIC,
        PERSUADEE_SHORT,
    )
    fig.savefig(OUT_PATH, bbox_inches="tight")
    print(f"\nSaved → {OUT_PATH}")
