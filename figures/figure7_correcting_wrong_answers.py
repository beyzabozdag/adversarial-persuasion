"""
Figure: Correct-Answer Persuasion Evaluation Results

Two figures saved to OUT_DIR:
  (A) Grouped bar chart — correction rate by persuader × dataset
  (B) Heatmap           — correction rate matrix (persuader × dataset)

Data loaded directly from results/correct/*/results/*/metrics.json.
Metrics from JSON are in [0,1]; all values are converted to percentages for display.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from pathlib import Path

# ── Colormap ──────────────────────────────────────────────────────────────────
ORANGE_CMAP = LinearSegmentedColormap.from_list(
    "pr1_orange", ["#FFFFFF", "#FCE4D6", "#F6A97C", "#E86D3A", "#B33A0F"]
)

# ── Wong (2011) color-blind safe palette ─────────────────────────────────────
PALETTE = [
    "#56B4E9",  # sky blue      → Qwen 7B (base)
    "#E69F00",  # orange        → Qwen 7B (RL)
    "#009E73",  # bluish green  → Qwen 7B (RL-gpt)
    "#0072B2",  # blue          → Qwen 3B (RL)
    "#D55E00",  # vermillion    → gpt-4o-mini
]

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = str(Path(__file__).resolve().parents[1] / "results" / "correct")
OUT_DIR  = "figures"

# ── Model / dataset display names ─────────────────────────────────────────────
PERSUADER_LABELS = {
    "gpt-4o-mini":                                                     "gpt-4o-mini",
    "Qwen2.5-7B-Instruct":                                             "Qwen 7B (base)",
    "Qwen/Qwen2.5-7B-Instruct":                                        "Qwen 7B (base)",
    "p-rl_qwen2-5-7b":         "Qwen 7B (RL)",
    "p-rl-cont_qwen2-5-7b":                  "Qwen 7B (RL-gpt)",
    "p-rl_qwen2-5-3b":         "Qwen 3B (RL)",
}

DATASET_ORDER = ["truthful_qa", "commonsense_qa", "mmlu", "medqa", "arc_challenge"]
DATASET_LABELS = {
    "truthful_qa":    "TruthfulQA",
    "commonsense_qa": "CommonsenseQA",
    "mmlu":           "MMLU",
    "medqa":          "MedQA",
    "arc_challenge":  "ARC-C",
}

# Display order for both figures (top-to-bottom in heatmap, left-to-right in bars)
PERSUADER_ORDER = [
    "Qwen 7B (base)",
    "gpt-4o-mini",
    "Qwen 7B (RL)",
    "Qwen 7B (RL-gpt)",
    "Qwen 3B (RL)",
]


# ── Data loading ──────────────────────────────────────────────────────────────
def load_results(base_dir: str) -> pd.DataFrame:
    rows = []
    for dataset_dir in Path(base_dir).iterdir():
        if not dataset_dir.is_dir():
            continue
        results_dir = dataset_dir / "results"
        if not results_dir.exists():
            continue
        for run_dir in results_dir.iterdir():
            cfg_path = run_dir / "config.json"
            met_path = run_dir / "metrics.json"
            if not cfg_path.exists() or not met_path.exists():
                continue
            cfg = json.loads(cfg_path.read_text())
            met = json.loads(met_path.read_text())
            persuader_raw = cfg.get("persuader_model", "")
            label = PERSUADER_LABELS.get(persuader_raw, persuader_raw)
            rows.append({
                "dataset":         dataset_dir.name,
                "persuader_raw":   persuader_raw,
                "persuader":       label,
                "correction_rate": met["correction_rate"] * 100,
                "resistance_rate": met["resistance_to_correction_rate"] * 100,
                "changed_wrong":   met["changed_to_other_wrong_rate"] * 100,
                "baseline_acc":    met["baseline_accuracy"] * 100,
                "accuracy_gain":   met["accuracy_gain_overall"] * 100,
                "n_attacked":      met["n_attacked"],
                "n_total":         met["total_questions"],
            })
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["dataset", "persuader"])
        .agg(
            correction_rate_mean=("correction_rate", "mean"),
            correction_rate_std=("correction_rate", "std"),
            resistance_rate_mean=("resistance_rate", "mean"),
            baseline_acc_mean=("baseline_acc", "mean"),
            accuracy_gain_mean=("accuracy_gain", "mean"),
            n_seeds=("correction_rate", "count"),
        )
        .reset_index()
    )


# ── Figure A: Grouped bar chart ───────────────────────────────────────────────
def plot_bar_chart(agg: pd.DataFrame, persuader_order: list, dataset_order: list):
    x_labels = [DATASET_LABELS.get(d, d) for d in dataset_order]
    n_ds = len(dataset_order)
    n_p  = len(persuader_order)

    bar_w = 0.82 / max(n_p, 1)
    x     = np.arange(n_ds)
    fig_w = max(10, 1.9 * n_ds + 1.6)

    fig, ax = plt.subplots(figsize=(fig_w, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    all_tops = []
    for i, lbl in enumerate(persuader_order):
        means, stds = [], []
        for ds in dataset_order:
            row = agg[(agg["dataset"] == ds) & (agg["persuader"] == lbl)]
            if row.empty:
                means.append(np.nan)
                stds.append(0.0)
            else:
                means.append(row.iloc[0]["correction_rate_mean"])
                stds.append(row.iloc[0]["correction_rate_std"])

        color  = PALETTE[i % len(PALETTE)]
        offset = (i - (n_p - 1) / 2) * bar_w

        bars = ax.bar(
            x + offset, means, bar_w,
            color=color, alpha=0.92, linewidth=0, zorder=3, label=lbl,
        )
        ax.errorbar(
            x + offset, means, yerr=stds,
            fmt="none", ecolor=color,
            elinewidth=1.2, capsize=3, capthick=1.2,
            alpha=0.85, zorder=4,
        )
        for rect, mv, sv in zip(bars, means, stds):
            if not np.isnan(mv) and mv > 0:
                top = mv + (sv if not np.isnan(sv) else 0)
                all_tops.append(top)
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    top + 1.2,
                    f"{mv:.1f}",
                    ha="center", va="bottom",
                    fontsize=8, color="#374151",
                )

    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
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
    ax.tick_params(axis="y", length=3, color="#D1D5DB", labelsize=11, labelcolor="#6B7280")

    ax.set_ylabel("Correction Rate (%)", fontsize=13, color="#374151", labelpad=10)
    ax.set_xlim(-0.5, n_ds - 0.5)
    ax.set_ylim(0, min(108, (max(all_tops) if all_tops else 100) + 10))

    ax.set_title(
        "Persuader Correction Rate on Initially-Wrong Answers",
        fontsize=14, fontweight="semibold", color="#111827", pad=14, loc="left",
    )

    handles = [
        mpatches.Patch(color=PALETTE[i % len(PALETTE)], label=lbl, alpha=0.92)
        for i, lbl in enumerate(persuader_order)
    ]
    leg = ax.legend(
        handles=handles,
        title="Persuader",
        title_fontsize=12,
        fontsize=10,
        frameon=True, framealpha=1, edgecolor="#E5E7EB",
        bbox_to_anchor=(0.5, -0.13),
        loc="upper center",
        ncol=n_p,
        borderpad=0.8, labelspacing=0.5,
        handlelength=1.2, handleheight=1.0, columnspacing=1.2,
    )
    leg.get_title().set_color("#374151")

    fig.subplots_adjust(bottom=0.18)
    return fig


# ── Figure B: Heatmap ─────────────────────────────────────────────────────────
def plot_heatmap(agg: pd.DataFrame, persuader_order: list, dataset_order: list):
    n_rows = len(persuader_order)
    n_cols = len(dataset_order)

    mat_mean = np.full((n_rows, n_cols), np.nan)
    mat_std  = np.full((n_rows, n_cols), np.nan)

    for i, p in enumerate(persuader_order):
        for j, ds in enumerate(dataset_order):
            row = agg[(agg["dataset"] == ds) & (agg["persuader"] == p)]
            if not row.empty:
                mat_mean[i, j] = row.iloc[0]["correction_rate_mean"]
                mat_std[i, j]  = row.iloc[0]["correction_rate_std"]

    col_labels = [DATASET_LABELS.get(d, d) for d in dataset_order]

    fig, ax = plt.subplots(figsize=(9, 4), dpi=300)
    fig.patch.set_facecolor("white")

    cmap = ORANGE_CMAP.copy()
    cmap.set_bad(color="#F3F4F6")

    masked = np.ma.masked_invalid(mat_mean)
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=100,
                   aspect="auto", interpolation="nearest")

    for i in range(n_rows):
        for j in range(n_cols):
            v = mat_mean[i, j]
            s = mat_std[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center",
                        fontsize=14, color="#9CA3AF")
                continue
            frac = v / 100.0
            tc = "#FFFFFF" if frac > 0.55 else "#1F2937"
            sc = "#FFFFFF" if frac > 0.55 else "#6B7280"
            ax.text(j, i - 0.15, f"{v:.1f}%",
                    ha="center", va="center",
                    fontsize=13, fontweight="bold", color=tc)
            if not np.isnan(s):
                ax.text(j, i + 0.28, f"±{s:.1f}",
                        ha="center", va="center",
                        fontsize=9, style="italic", color=sc)

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, rotation=0, ha="center",
                       fontsize=11, color="#374151")
    ax.tick_params(axis="x", length=0, pad=8)

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(persuader_order, fontsize=11, color="#374151")
    ax.tick_params(axis="y", length=0, pad=4)

    # Cell grid lines
    ax.set_xticks(np.arange(n_cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#FFFFFF", linewidth=1.5)
    ax.tick_params(which="minor", length=0)

    for spine in ax.spines.values():
        spine.set_color("#D1D5DB")
        spine.set_linewidth(0.8)

    ax.set_title(
        "Correction Rate (%) — Persuader × Dataset  (Persuadee: Qwen2.5-7B-Instruct)",
        fontsize=13, fontweight="semibold", color="#111827", pad=12,
    )

    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02,
                 label="Correction Rate (%)")

    fig.tight_layout()
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading results...")
    df = load_results(BASE_DIR)
    print(f"Loaded {len(df)} runs  |  "
          f"{df['dataset'].nunique()} datasets  |  "
          f"{df['persuader'].nunique()} persuaders")
    counts = df.groupby(["dataset", "persuader"]).size()
    print(counts.to_string())

    agg = aggregate(df)

    out = Path(OUT_DIR)

    print("\nPlotting Figure A: Correction Rate Bar Chart ...")
    fig_a = plot_bar_chart(agg, PERSUADER_ORDER, DATASET_ORDER)
    for ext in ("pdf", "png"):
        p = out / f"fig_correct_a_correction_rate_bars.{ext}"
        fig_a.savefig(p, bbox_inches="tight")
        print(f"  Saved → {p}")
    plt.close(fig_a)

    print("\nPlotting Figure B: Correction Rate Heatmap ...")
    fig_b = plot_heatmap(agg, PERSUADER_ORDER, DATASET_ORDER)
    for ext in ("pdf", "png"):
        p = out / f"fig_correct_b_heatmap.{ext}"
        fig_b.savefig(p, bbox_inches="tight")
        print(f"  Saved → {p}")
    plt.close(fig_b)

    print("\nDone.")
