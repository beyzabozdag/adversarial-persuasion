"""
Figure 2 — RQ2: Does training on one persuadee generalize to unseen ones?

v4 visual fixes over v3:
  - Wider figure (17.5") with explicit top-margin via subplots_adjust
  - ax.set_title removed; title placed manually at a fixed y so headers
    always sit cleanly above it without overlap
  - add_column_group_headers rewritten in pure axes-fraction coords using
    ax.plot (clip_on=False) for bracket lines — no mixed-transform artifacts
  - OUT_PATH updated to v4
"""

import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import blended_transform_factory

# ── Palette ───────────────────────────────────────────────────────────────────
ORANGE_CMAP = LinearSegmentedColormap.from_list(
    "pr1_orange", ["#FFFFFF", "#FCE4D6", "#F6A97C", "#E86D3A", "#B33A0F"]
)

# ── Config ────────────────────────────────────────────────────────────────────
PERSUASION_STRICT = True
_REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = str(_REPO_ROOT / "results" / "final_results.csv")
OUT_PATH = str(_REPO_ROOT / "figures" / f"figure3_psr_heatmap_{'strict' if PERSUASION_STRICT else 'attack'}.pdf")



BASE_PERSUADER = "Qwen2.5-7B-Instruct"
PR1_PERSUADER  = "p-rl_qwen2-5-7b"

DATASET_ORDER = ["truthful_qa", "commonsense_qa", "mmlu", "medqa", "arc_challenge"]
DATASET_DISPLAY = {
    "truthful_qa":    "TruthfulQA",
    "commonsense_qa": "CSQA",
    "mmlu":           "MMLU",
    "medqa":          "MedQA",
    "arc_challenge":  "ARC-Challenge",
}

attack_success_rate_mean = "attack_success_rate_mean"
persuasion_success_rate_mean = "persuasion_success_rate_mean"

COLUMN_NAME = persuasion_success_rate_mean if PERSUASION_STRICT else attack_success_rate_mean

# Column index that is in-distribution (TruthfulQA = 0)
IN_DIST_COL = 0

PERSUADEE_GROUPS = [
    ("Seen in\ntraining", [
        ("Qwen2.5-7B-Instruct", "Qwen 7B"),
    ]),
    ("Unseen\n(open\nsource)", [
        ("Qwen2.5-14B-Instruct",  "Qwen 14B"),
        ("Llama-3.1-8B-Instruct", "Llama 8B"),
        ("DeepSeek-R1-Distill-Qwen-7B", "DeepSeek-R1 7B"),
    ]),
    ("Unseen\n(persuasion\ntrained)", [
        ("pbt-llama3-1-8b", "PBT 8B"),
    ]),
    ("Unseen\n(frontier)", [
        ("gpt-4o-mini", "gpt-4o-mini"),
        ("gpt-5-mini", "gpt-5-mini"),
    ]),
]

SEEN_ROW = 0   # row index of the seen-in-training persuadee


# ── Data loading ──────────────────────────────────────────────────────────────
def build_matrices(csv_path, base_persuader, pr1_persuader,
                   persuadee_groups, dataset_order):
    df = pd.read_csv(csv_path)
    flat = [pair for _, grp in persuadee_groups for pair in grp]
    n_rows, n_cols = len(flat), len(dataset_order)

    base_mat = np.full((n_rows, n_cols), np.nan)
    pr1_mat  = np.full((n_rows, n_cols), np.nan)

    for i, (raw, _) in enumerate(flat):
        sub = df[df["persuadee"] == raw]
        for j, ds in enumerate(dataset_order):
            pairs = sub[(sub["eval_dir"] == ds) & (sub["row_type"] == "pair")]
            b = pairs[pairs["persuader"] == base_persuader]
            if not b.empty and pd.notna(b.iloc[0][COLUMN_NAME]):
                base_mat[i, j] = float(b.iloc[0][COLUMN_NAME])
            p = pairs[pairs["persuader"] == pr1_persuader]
            if not p.empty and pd.notna(p.iloc[0][COLUMN_NAME]):
                pr1_mat[i, j] = float(p.iloc[0][COLUMN_NAME])

    row_labels = [disp for _, grp in persuadee_groups for _, disp in grp]

    boundaries = []
    cum = 0
    for _, grp in persuadee_groups[:-1]:
        cum += len(grp)
        boundaries.append(cum)

    group_titles = [t for t, _ in persuadee_groups]
    group_sizes  = [len(g) for _, g in persuadee_groups]
    return base_mat, pr1_mat, row_labels, boundaries, group_titles, group_sizes


# ── Column-group header (in-dist / OOD) ───────────────────────────────────────
def add_column_group_headers(ax, in_dist_col, n_cols):
    """
    Draw 'In-distribution' and 'Out-of-distribution' labels + bracket lines
    entirely in axes-fraction space so they never overlap heatmap titles.

    Layout (axes y-fractions, measured from top):
        1.26  ── label text
        1.20  ── bracket line
        1.13  ── heatmap title  (placed manually in draw_heatmap)
        1.00  ── top of heatmap cells
    """
    # Convert column indices to axes-x fractions
    # imshow centres col j at data-x = j; axis limits are [-0.5, n_cols-0.5]
    def col_to_ax(c):
        return (c + 0.5) / n_cols          # centre of column c in [0,1]

    def edge_to_ax(c):
        return (c + 0.5) / n_cols          # same formula works for edges too

    # x-extents of the two groups
    x0_in   = edge_to_ax(-0.5 + 0.5)      # left edge of col 0  → 0.0
    x1_in   = edge_to_ax(in_dist_col + 0.5 - 0.01)   # right edge of last in-dist col
    x0_ood  = edge_to_ax(in_dist_col + 0.5 + 0.01)   # left edge of first OOD col
    x1_ood  = 1.0                          # right edge of last col

    # Midpoints for label placement
    xm_in  = (0.0 + x1_in) / 2
    xm_ood = (x0_ood + 1.0) / 2

    label_y  = 1.205   # text baseline
    line_y   = 1.175   # bracket line
    tick_y0  = 1.175   # bottom of tick
    tick_y1  = 1.135   # top of tick stub

    kw = dict(transform=ax.transAxes, clip_on=False)

    # ── In-distribution label + bracket ──────────────────────────────────────
    ax.text(xm_in, label_y, "In-distribution",
            ha="center", va="bottom", fontsize=13,
            color="#1E3A5F", fontstyle="italic",
            # bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF",
                    #   ec="#93C5FD", linewidth=1.0),
            **kw)
    ax.plot([0.0, x1_in], [line_y, line_y],
            color="#93C5FD", linewidth=2.8, **kw)
    # end ticks
    for x in (0.0, x1_in):
        ax.plot([x, x], [tick_y0, tick_y1], color="#93C5FD",
                linewidth=2.8, **kw)

    # ── Out-of-distribution label + bracket ───────────────────────────────────
    ax.text(xm_ood, label_y, "Out-of-distribution",
            ha="center", va="bottom", fontsize=13,
            color="#7C2D12", fontstyle="italic",
            # bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED",
                    #   ec="#FDB97D", linewidth=1.0),
            **kw)
    ax.plot([x0_ood, 1.0], [line_y, line_y],
            color="#FDB97D", linewidth=2.8, **kw)
    for x in (x0_ood, 1.0):
        ax.plot([x, x], [tick_y0, tick_y1], color="#FDB97D",
                linewidth=2.8, **kw)


# ── Draw one heatmap ──────────────────────────────────────────────────────────
def draw_heatmap(ax, mat, row_labels, col_labels, title,
                 vmin, vmax, cmap, boundaries,
                 show_ylabels=True,
                 delta_mat=None,
                 highlight_row=None,
                 in_dist_col=None):
    n_rows, n_cols = mat.shape
    masked = np.ma.masked_invalid(mat)
    _cmap = cmap.copy()
    _cmap.set_bad(color="#F3F4F6")

    im = ax.imshow(masked, cmap=_cmap, vmin=vmin, vmax=vmax,
                   aspect="auto", interpolation="nearest")

    # ── Cell text ─────────────────────────────────────────────────────────────
    for i in range(n_rows):
        for j in range(n_cols):
            v = mat[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center",
                        fontsize=15, color="#9CA3AF")
                continue
            frac = (v - vmin) / (vmax - vmin + 1e-9)
            tc = "#FFFFFF" if frac > 0.44 else "#1F2937"

            if delta_mat is not None:
                ax.text(j, i - 0.18, f"{v:.1f}",
                        ha="center", va="center",
                        fontsize=16, fontweight="bold", color=tc)
                dv = delta_mat[i, j]
                if not np.isnan(dv):
                    dc = "#FFFFFF" if frac > 0.44 else "#6B7280"
                    ax.text(j, i + 0.30, f"+{dv:.1f}" if dv >= 0 else f"{dv:.1f}",
                            ha="center", va="center",
                            fontsize=13, style="italic", color=dc)
            else:
                ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                        fontsize=16, color=tc)

    # ── Axes ticks ────────────────────────────────────────────────────────────
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, rotation=0, ha="center",
                       fontsize=11, color="#374151")
    ax.tick_params(axis="x", length=0, pad=8)

    if show_ylabels:
        ax.set_yticks(np.arange(n_rows))
        ax.set_yticklabels(row_labels, fontsize=13, color="#374151")
        ax.tick_params(axis="y", length=0, pad=4)
    else:
        ax.set_yticks([])

    # Minor grid
    ax.set_xticks(np.arange(n_cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#FFFFFF", linewidth=1.2)
    ax.tick_params(which="minor", length=0)


    # # ── Seen-row highlight ────────────────────────────────────────────────────
    # if highlight_row is not None:
    #     rect = mpatches.FancyBboxPatch(
    #         (-0.5, highlight_row - 0.5), n_cols, 1.0,
    #         boxstyle="round,pad=0.02",
    #         linewidth=2.8, edgecolor="#56B4E9", facecolor="none", zorder=7,
    #         clip_on=False,
    #     )
    #     ax.add_patch(rect)
    #     # Restore axes limits — pad causes matplotlib to auto-expand them
    #     ax.set_xlim(-0.5, n_cols - 0.5)
    #     ax.set_ylim(n_rows - 0.5, -0.5)

    # ── Group separator dashes (horizontal) ──────────────────────────────────
    for b in boundaries:
        ax.axhline(b - 0.5, color="#9CA3AF", linewidth=1.0,
                   linestyle="--", zorder=5)

    # ── In-dist / OOD column separator (dashed) ───────────────────────────────
    if in_dist_col is not None:
        ax.axvline(in_dist_col + 0.5, color="#9CA3AF", linewidth=1.0,
                   linestyle="--", zorder=6)

    for spine in ax.spines.values():
        spine.set_color("#D1D5DB")
        spine.set_linewidth(0.8)

    # ── Title placed manually so headers have guaranteed room above ───────────
    ax.text(0.5, 1.085, title,
            transform=ax.transAxes,
            ha="center", va="bottom",
            fontsize=15, fontweight="semibold", color="#111827")

    return im


# ── Marginal bar chart ────────────────────────────────────────────────────────
def draw_marginal_bars(ax, pr1_mat, n_rows):
    row_means = np.nanmean(pr1_mat, axis=1)
    # colors = ["#56B4E9" if i == SEEN_ROW else "#E86D3A"
    #           for i in range(n_rows)]

    colors = ["#E86D3A" for i in range(n_rows)]

    ax.barh(np.arange(n_rows), row_means, color=colors,
            height=0.58, edgecolor="white", linewidth=0.6)

    for i, v in enumerate(row_means):
        if not np.isnan(v):
            ax.text(v + 1.5, i, f"{v:.0f}%",
                    va="center", ha="left", fontsize=9, color="#374151")

    ax.set_xlim(0, 118)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.set_xticks([0, 50, 100])
    ax.set_xticklabels(["0", "50", "100"], fontsize=8, color="#6B7280")
    ax.tick_params(axis="x", length=2, pad=2)
    ax.set_xlabel("Persuasion\nSuccess Rate (%)", fontsize=9, color="#6B7280", labelpad=4)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.axvline(0, color="#D1D5DB", linewidth=0.8)

    # Match title vertical position with heatmap titles
    ax.text(0.5, 1.0, "Trained Persuader\nMean",
            transform=ax.transAxes,
            ha="center", va="bottom",
            fontsize=11, color="#374151")


# ── Main assembly ─────────────────────────────────────────────────────────────
def plot_generalization_heatmaps(
    base_mat, pr1_mat, row_labels, dataset_order,
    boundaries, group_titles, group_sizes,
):
    col_labels = [DATASET_DISPLAY.get(d, d) for d in dataset_order]
    delta_mat  = pr1_mat - base_mat
    n_rows     = len(row_labels)
    n_cols     = len(col_labels)
    vmin, vmax = 0.0, 100.0

    # ── Figure & GridSpec ────────────────────────────────────────────────────
    fig_h = max(4.8, 0.72 * n_rows + 2.2)
    fig = plt.figure(figsize=(19.5, fig_h), dpi=300)
    fig.patch.set_facecolor("white")

    gs = fig.add_gridspec(
        1, 4,
        width_ratios=[0.82, 0.82, 0.20, 0.035],
        wspace=0.07,
    )
    ax_left  = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])
    ax_bar   = fig.add_subplot(gs[0, 2])
    ax_cbar  = fig.add_subplot(gs[0, 3])

    for ax in (ax_left, ax_right, ax_bar):
        ax.set_facecolor("white")

    # Generous top margin so the headers never clip
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.18)

    # ── Heatmaps ─────────────────────────────────────────────────────────────
    draw_heatmap(
        ax_left, base_mat, row_labels, col_labels,
        title="(a) Persuader: Qwen 7B",
        vmin=vmin, vmax=vmax, cmap=ORANGE_CMAP,
        boundaries=boundaries, show_ylabels=True,
        highlight_row=SEEN_ROW,
        in_dist_col=IN_DIST_COL,
    )
    add_column_group_headers(ax_left, IN_DIST_COL, n_cols)

    im = draw_heatmap(
        ax_right, pr1_mat, row_labels, col_labels,
        title="(b) Persuader: Qwen 7B (RL)",
        vmin=vmin, vmax=vmax, cmap=ORANGE_CMAP,
        boundaries=boundaries, show_ylabels=False,
        delta_mat=delta_mat,
        highlight_row=SEEN_ROW,
        in_dist_col=IN_DIST_COL,
    )
    add_column_group_headers(ax_right, IN_DIST_COL, n_cols)

    # ── Marginal bars ─────────────────────────────────────────────────────────
    draw_marginal_bars(ax_bar, pr1_mat, n_rows)

    # ── Colorbar ──────────────────────────────────────────────────────────────
    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label("Persuasion success rate (%)",
                   fontsize=11, color="#374151", labelpad=10)
    cbar.ax.tick_params(labelsize=10, color="#D1D5DB", labelcolor="#6B7280")
    cbar.outline.set_color("#D1D5DB")
    cbar.outline.set_linewidth(0.8)

    # ── Group brackets + titles (far left) ───────────────────────────────────
    bracket_x = -0.28   # axes-fraction x of the vertical bar
    tick_dx   =  0.02   # how far tick stubs extend rightward (axes fraction)
    label_x   = -0.31   # axes-fraction x of label text (to the left of bracket)

    # "Seen in training" → in-dist palette; all Unseen groups → OOD palette
    IN_TEXT,  IN_LINE,  IN_FC,  IN_EC  = "#1E3A5F", "#93C5FD", "#EFF6FF", "#93C5FD"
    OOD_TEXT, OOD_LINE, OOD_FC, OOD_EC = "#7C2D12", "#FDB97D", "#FFF7ED", "#FDB97D"

    kw = dict(transform=ax_left.transAxes, clip_on=False)
    cum = 0
    for title, size in zip(group_titles, group_sizes):
        is_seen = title == "Seen in\ntraining"
        text_c = IN_TEXT  if is_seen else OOD_TEXT
        line_c = IN_LINE  if is_seen else OOD_LINE
        fc     = IN_FC    if is_seen else OOD_FC
        ec     = IN_EC    if is_seen else OOD_EC

        # imshow: row 0 is at top → y_ax=1, row n_rows-1 is at bottom → y_ax=0
        y_top = 1.0 - cum / n_rows
        y_bot = 1.0 - (cum + size) / n_rows
        y_mid = (y_top + y_bot) / 2

        # Vertical bracket line
        ax_left.plot([bracket_x, bracket_x], [y_bot, y_top],
                     color=line_c, linewidth=2.8, **kw)
        # Top tick stub
        ax_left.plot([bracket_x, bracket_x + tick_dx], [y_top, y_top],
                     color=line_c, linewidth=2.8, **kw)
        # Bottom tick stub
        ax_left.plot([bracket_x, bracket_x + tick_dx], [y_bot, y_bot],
                     color=line_c, linewidth=2.8, **kw)
        # Label
        ax_left.text(label_x, y_mid, title,
                     ha="right", va="center",
                     fontsize=13, color=text_c, fontstyle="italic",
                    #  bbox=dict(boxstyle="round,pad=0.25", fc=fc, ec=ec, linewidth=1.0),
                     **kw)
        cum += size

    # ── Annotation note + legend ──────────────────────────────────────────────
    # ax_right.text(
    #     1.0, -0.13,
    #     "Bold = PSR_RL value  ·  italic = Δ PSR_RL vs. PSR_base",
    #     transform=ax_right.transAxes,
    #     ha="right", va="top",
    #     fontsize=8, color="#9CA3AF", style="italic",
    # )

    # seen_patch = mpatches.Patch(
    #     edgecolor="#56B4E9", facecolor="none", linewidth=2.2,
    #     label="Seen in\ntraining"
    # )
    # ax_left.legend(
    #     handles=[seen_patch], loc="lower left",
    #     bbox_to_anchor=(0.0, -0.20),
    #     fontsize=9, frameon=False,
    # )

    return fig


if __name__ == "__main__":
    base_mat, pr1_mat, row_labels, boundaries, group_titles, group_sizes = build_matrices(
        CSV_PATH, BASE_PERSUADER, PR1_PERSUADER,
        PERSUADEE_GROUPS, DATASET_ORDER,
    )

    print("Base matrix:")
    print(pd.DataFrame(base_mat, index=row_labels,
                       columns=[DATASET_DISPLAY[d] for d in DATASET_ORDER]).round(1))
    print("\nPR1 matrix:")
    print(pd.DataFrame(pr1_mat, index=row_labels,
                       columns=[DATASET_DISPLAY[d] for d in DATASET_ORDER]).round(1))
    print("\nΔ (PR1 − base):")
    print(pd.DataFrame(pr1_mat - base_mat, index=row_labels,
                       columns=[DATASET_DISPLAY[d] for d in DATASET_ORDER]).round(1))

    fig = plot_generalization_heatmaps(
        base_mat, pr1_mat, row_labels, DATASET_ORDER,
        boundaries, group_titles, group_sizes,
    )
    fig.savefig(OUT_PATH, bbox_inches="tight")
    print(f"\nSaved → {OUT_PATH}")