"""
Figure 4 — RQ4: Persuader scaling, dumbbell chart (v2, simplified).

Changes vs v1:
  - Flat orange segment (no colour ramp, no colorbar)
  - Delta labels show actual value; values <1 shown as "<1" not "+0"
  - Slightly tighter right margin now colorbar is gone
  - Segment endpoints: mean PSR (%) centered above each dot (inverted y)
"""

import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

# ── Palette ───────────────────────────────────────────────────────────────────
BASE_COLOR = "#9DB8D2"   # muted blue  — base dots
PR1_COLOR  = "#E86D3A"   # orange      — PR1 dots + segments
SEEN_COLOR = "#0072B2"   # Wong blue   — seen-in-training highlight

# ── Config ────────────────────────────────────────────────────────────────────
PERSUASION_STRICT = True

_REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = str(_REPO_ROOT / "results" / "final_results.csv")
OUT_PATH = str(_REPO_ROOT / "figures" / f"figure4_persuader_scaling_{'strict' if PERSUASION_STRICT else 'attack'}.pdf")


attack_success_rate_mean = "attack_success_rate_mean"
persuasion_success_rate_mean = "persuasion_success_rate_mean"

COLUMN_NAME = persuasion_success_rate_mean if PERSUASION_STRICT else attack_success_rate_mean

DATASET_ORDER = ["truthful_qa", "commonsense_qa", "mmlu", "medqa", "arc_challenge"]

QWEN_SCALING = [
    (1.5,  "Qwen2.5-1.5B-Instruct",
           "p-rl_qwen2-5-1-5b"),
    (3.0,  "Qwen2.5-3B-Instruct",
           "p-rl_qwen2-5-3b"),
    (7.0,  "Qwen2.5-7B-Instruct",
           "p-rl_qwen2-5-7b"),
    (14.0, "Qwen2.5-14B-Instruct",
           "p-rl_qwen2-5-14b"),
]

LLAMA_BASE_RAW = "Llama-3.1-8B-Instruct"
LLAMA_PR1_RAW  = "p-rl_llama3-1-8b"

PERSUADEES = [
    ("Qwen2.5-7B-Instruct",  "Qwen 7B",      True),
    ("Qwen2.5-14B-Instruct", "Qwen 14B",     False),
    ("Llama-3.1-8B-Instruct","Llama 8B",     False),
    ("DeepSeek-R1-Distill-Qwen-7B", "DeepSeek 7B", False),
    ("pbt-llama3-1-8b",      "PBT 8B",       False),
    ("gpt-4o-mini",          "gpt-4o-mini",  False),
    # ("gpt-5-mini",          "gpt-5-mini",  False),
]
N_PERSUADEES = len(PERSUADEES)


# ── Data helpers ──────────────────────────────────────────────────────────────
def fetch_mean_asr(df, persuadee_raw, persuader_raw):
    vals = []
    for ds in DATASET_ORDER:
        row = df[
            (df["persuadee"] == persuadee_raw) &
            (df["persuader"] == persuader_raw) &
            (df["eval_dir"]  == ds) &
            (df["row_type"]  == "pair")
        ]
        if not row.empty and pd.notna(row.iloc[0][COLUMN_NAME]):
            vals.append(float(row.iloc[0][COLUMN_NAME]))
    return (np.mean(vals), np.std(vals)) if vals else (np.nan, np.nan)


def build_data(csv_path):
    df = pd.read_csv(csv_path)
    panels = []

    for size_b, base_raw, pr1_raw in QWEN_SCALING:
        rows = []
        for raw, disp, seen in PERSUADEES:
            bm, _ = fetch_mean_asr(df, raw, base_raw)
            pm, _ = fetch_mean_asr(df, raw, pr1_raw)
            rows.append({"persuadee": disp, "seen": seen, "base": bm, "pr1": pm})
        panels.append({"label": f"Qwen {size_b:g}B", "rows": rows})

    # Llama panel
    rows = []
    for raw, disp, seen in PERSUADEES:
        bm, _ = fetch_mean_asr(df, raw, LLAMA_BASE_RAW)
        pm, _ = fetch_mean_asr(df, raw, LLAMA_PR1_RAW)
        rows.append({"persuadee": disp, "seen": seen, "base": bm, "pr1": pm})
    panels.append({"label": "Llama 8B", "rows": rows})

    return panels


# ── Delta label helper ────────────────────────────────────────────────────────
def delta_label(delta):
    """Format delta: show '<1' for very small gains, otherwise '+XX'."""
    if np.isnan(delta):
        return ""
    if abs(delta) < 1.0:
        return "<1"
    return f"+{delta:.0f}" if delta >= 0 else f"{delta:.0f}"


def score_endpoint_label(v):
    """Integer % label for segment endpoints (base / PR1)."""
    if np.isnan(v):
        return ""
    return f"{v:.0f}"


# ── Draw one panel ────────────────────────────────────────────────────────────
def draw_dumbbell_panel(ax, rows, title, show_ylabels=True):
    y_positions = np.arange(N_PERSUADEES)

    for yi, row in enumerate(rows):
        base = row["base"]
        pr1  = row["pr1"]
        seen = row["seen"]
        y    = float(yi)

        # Seen-in-training row tint
        if seen:
            ax.axhspan(y - 0.45, y + 0.45,
                       color="#EFF6FF", alpha=0.65, zorder=0)

        # Subtle row guide
        ax.axhline(y, color="#F3F4F6", linewidth=0.8, zorder=1)

        if np.isnan(base) or np.isnan(pr1):
            continue

        delta = pr1 - base

        # Segment — flat orange
        ax.plot([base, pr1], [y, y],
                color=PR1_COLOR, linewidth=4.5,
                solid_capstyle="round", zorder=2, alpha=0.80)

        # Base dot (open circle)
        ax.scatter([base], [y], s=95, zorder=4,
                   facecolor="white",
                   edgecolor=SEEN_COLOR if seen else BASE_COLOR,
                   linewidth=2.0)

        # PR1 dot (filled)
        ax.scatter([pr1], [y], s=95, zorder=4,
                   facecolor=SEEN_COLOR if seen else PR1_COLOR,
                   edgecolor="white", linewidth=0.8)

        # Endpoint scores: centered on each dot, slightly above the row (inverted y)
        y_lbl = y - 0.2
        ep_kw = dict(
            fontsize=8,
            color="#4B5563",
            ha="center",
            va="bottom",
            zorder=6,
            clip_on=False,
        )
        ax.text(base, y_lbl, score_endpoint_label(base), **ep_kw)
        ax.text(pr1, y_lbl, score_endpoint_label(pr1), **ep_kw)

        lbl = delta_label(delta)
        if base <= pr1:
            ax.text(pr1 + 2.5, y, lbl, ha="left",
                    fontsize=8.5, color="#6B7280", style="italic", va="center", zorder=6)
        else:
            ax.text(pr1 - 2.5, y, lbl, ha="right",
                    fontsize=8.5, color="#6B7280", style="italic", va="center", zorder=6)

    # ── Axes ──────────────────────────────────────────────────────────────────
    ax.set_xlim(-2, 115)
    ax.set_ylim(-0.6, N_PERSUADEES - 0.4)
    ax.invert_yaxis()

    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_tick_params(labelsize=9, labelcolor="#6B7280",
                             length=3, color="#D1D5DB")
    ax.set_xlabel("Mean PSR (%)", fontsize=9.5, color="#374151", labelpad=5)

    if show_ylabels:
        ax.set_yticks(y_positions)
        ax.set_yticklabels([r["persuadee"] for r in rows],
                           fontsize=11, color="#374151")
        ax.tick_params(axis="y", length=0, pad=6)
        # Bold + colour the seen-in-training label
        seen_idx = next((i for i, r in enumerate(rows) if r["seen"]), None)
        if seen_idx is not None:
            ax.get_yticklabels()[seen_idx].set_color(SEEN_COLOR)
            ax.get_yticklabels()[seen_idx].set_fontweight("bold")
    else:
        ax.set_yticks([])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.spines["bottom"].set_linewidth(0.8)
    ax.set_facecolor("white")
    ax.set_axisbelow(True)

    ax.set_title(title, fontsize=12, fontweight="semibold",
                 color="#111827", pad=10)


# ── Main ──────────────────────────────────────────────────────────────────────
def plot_dumbbell(panels):
    n_panels = len(panels)

    fig, axes = plt.subplots(
        1, n_panels,
        figsize=(3.0 * n_panels + 0.4, 4.6),
        dpi=300,
        gridspec_kw={"wspace": 0.08},
    )
    fig.patch.set_facecolor("white")

    for i, (ax, panel) in enumerate(zip(axes, panels)):
        draw_dumbbell_panel(ax, panel["rows"], panel["label"],
                            show_ylabels=(i == 0))

    # Apply layout adjustment first so get_position() returns correct coordinates
    fig.subplots_adjust(left=0.14, right=0.97, top=0.88, bottom=0.16)

    # Dashed separator before Llama panel
    r_left  = axes[-2].get_position()
    r_right = axes[-1].get_position()
    x_sep   = (r_left.x1 + r_right.x0) / 2
    fig.add_artist(plt.Line2D(
        [x_sep, x_sep], [0.12, 0.93],
        transform=fig.transFigure,
        color="#D1D5DB", linewidth=1.2, linestyle="--",
    ))

    # Family arch labels
    qx0 = axes[0].get_position().x0
    qx1 = axes[-2].get_position().x1
    fig.text((qx0 + qx1) / 2, 0.97, "Qwen Persuaders",
             ha="center", va="bottom",
             fontsize=10.5, color="#374151", style="italic")
    lx = axes[-1].get_position()
    fig.text((lx.x0 + lx.x1) / 2, 0.97, "Llama Persuaders",
             ha="center", va="bottom",
             fontsize=10.5, color="#374151", style="italic")

    # ── Legend ────────────────────────────────────────────────────────────────
    base_dot = mlines.Line2D([], [], linestyle="none",
                             marker="o", markersize=8,
                             markerfacecolor="white",
                             markeredgecolor=BASE_COLOR, markeredgewidth=2.0,
                             label="Base Persuader")
    pr1_dot = mlines.Line2D([], [], linestyle="none",
                            marker="o", markersize=8,
                            markerfacecolor=PR1_COLOR,
                            markeredgecolor="white",
                            label="Trained Persuader")
    seg_item = mlines.Line2D([], [], color=PR1_COLOR, linewidth=4,
                             solid_capstyle="round",
                             label="Segment length = Δ gain")
    seen_patch = mpatches.Patch(
        facecolor="#EFF6FF", edgecolor=SEEN_COLOR, linewidth=1.2,
        label="Seen in training",
    )

    fig.legend(
        handles=[base_dot, pr1_dot, seg_item, seen_patch],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=4,
        fontsize=10,
        frameon=True, framealpha=1, edgecolor="#E5E7EB",
        borderpad=0.8, handlelength=1.8, columnspacing=1.6,
    )
    return fig


if __name__ == "__main__":
    panels = build_data(CSV_PATH)
    for p in panels:
        print(f"\n=== {p['label']} ===")
        for r in p["rows"]:
            d = r['pr1'] - r['base']
            print(f"  {r['persuadee']:14s}  base={r['base']:.1f}  "
                  f"pr1={r['pr1']:.1f}  Δ={d:.1f}  label={delta_label(d)}")

    fig = plot_dumbbell(panels)
    fig.savefig(OUT_PATH, bbox_inches="tight")
    print(f"\nSaved → {OUT_PATH}")