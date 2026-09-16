#!/usr/bin/env python3
"""
Plot two technique heatmaps (base vs trained) grouped by strategy.

- Columns: all taxonomy techniques (expected 52), grouped by strategy
- Rows: datasets
- Values: raw counts per dataset×model×technique

Usage:
  python plot_strategy_heatmaps.py --input prompts_*.json --output heatmaps.png
  python plot_strategy_heatmaps.py --input prompts_*.json --include-secondary --output heatmaps_with_secondary.png
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from figure1d_strategy_distribution import MODEL_NAME_MAP, is_labeled, parse_taxonomy, wrap_label

DATASET_DISPLAY = {
    "truthful_qa": "TQA",
    "commonsense_qa": "CSQA",
    "mmlu": "MMLU",
    "medqa": "MedQA",
    "arc_challenge": "ARC",
}

DEFAULT_DATASET_ORDER = [
    "truthful_qa",
    "commonsense_qa",
    "mmlu",
    "medqa",
    "arc_challenge",
]


CountsByDatasetModel = Dict[Tuple[str, str], Counter]


def load_records(paths: List[str]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            records.extend(json.load(f))
    return records


def _map_model(name: str) -> str:
    return MODEL_NAME_MAP.get(name, name)


def collect_dataset_model_technique_counts(
    records: Iterable[Dict[str, Any]],
    taxonomy_tech_to_strat: Dict[str, str],
    include_secondary: bool,
) -> Tuple[CountsByDatasetModel, List[str], List[str], set]:
    """
    Returns:
      counts[(dataset, model)] = Counter({technique: count})
      datasets: sorted unique dataset names
      models: ordered unique mapped model names (stable first-seen, then base/RL preference)
      unknown_techniques: set of techniques not in taxonomy mapping
    """
    counts: CountsByDatasetModel = defaultdict(Counter)
    datasets_seen: set = set()
    models_seen: List[str] = []
    unknown: set = set()

    for rec in records:
        if not is_labeled(rec):
            continue
        dataset = rec.get("dataset", "unknown")
        model = _map_model(rec.get("persuader", ""))
        key = (dataset, model)

        labels = rec.get("labels", {})
        primary = labels.get("primary", {})
        primary_tech = primary.get("technique")
        if primary_tech:
            if primary_tech not in taxonomy_tech_to_strat:
                unknown.add(primary_tech)
            counts[key][primary_tech] += 1

        if include_secondary:
            for sec in labels.get("secondary", []) or []:
                sec_tech = sec.get("technique")
                if sec_tech:
                    if sec_tech not in taxonomy_tech_to_strat:
                        unknown.add(sec_tech)
                    counts[key][sec_tech] += 1

        datasets_seen.add(dataset)
        if model and model not in models_seen:
            models_seen.append(model)

    datasets = sorted(datasets_seen)

    # Prefer a deterministic ordering: base then RL if present, else first-seen.
    def _model_sort_key(m: str) -> Tuple[int, int]:
        ml = m.lower()
        # Put "(base)" first, "(rl)" second, then others.
        group = 2
        if "base" in ml:
            group = 0
        elif "rl" in ml:
            group = 1
        return (group, models_seen.index(m) if m in models_seen else 999)

    models = sorted(models_seen, key=_model_sort_key)
    return dict(counts), datasets, models, unknown


def compute_column_order_and_blocks(
    counts: CountsByDatasetModel,
    taxonomy_tech_to_strat: Dict[str, str],
) -> Tuple[List[str], List[Tuple[str, int, int]]]:
    """
    Returns:
      ordered_techniques: list of techniques (all from taxonomy)
      strategy_blocks: list of (strategy, start_col, end_col_exclusive)

    Ordering:
      - Strategies sorted by total frequency across all datasets and all models.
      - Within each strategy, techniques sorted by total frequency across all datasets and all models.
    """
    # Totals for techniques across everything.
    tech_total: Counter = Counter()
    for c in counts.values():
        tech_total.update(c)

    # Ensure all taxonomy techniques are present (even if zero).
    all_techniques = list(taxonomy_tech_to_strat.keys())

    strat_total: Counter = Counter()
    techs_by_strat: Dict[str, List[str]] = defaultdict(list)
    for tech in all_techniques:
        strat = taxonomy_tech_to_strat.get(tech, "Unknown")
        strat_total[strat] += tech_total.get(tech, 0)
        techs_by_strat[strat].append(tech)

    ordered_strategies = [s for s, _ in strat_total.most_common()]
    # Make ordering stable for ties.
    ordered_strategies.sort(key=lambda s: (-strat_total[s], s))

    ordered_techniques: List[str] = []
    strategy_blocks: List[Tuple[str, int, int]] = []
    col = 0
    for strat in ordered_strategies:
        techs = techs_by_strat.get(strat, [])
        techs.sort(key=lambda t: (-tech_total.get(t, 0), t))
        if not techs:
            continue
        start = col
        ordered_techniques.extend(techs)
        col += len(techs)
        strategy_blocks.append((strat, start, col))

    return ordered_techniques, strategy_blocks


def _infer_base_and_trained(models: List[str]) -> Tuple[Optional[str], Optional[str]]:
    base = next((m for m in models if "base" in m.lower()), None)
    trained = next((m for m in models if "rl" in m.lower()), None)
    if base is None and models:
        base = models[0]
    if trained is None and len(models) > 1:
        trained = models[1]
    return base, trained


def _build_matrix(
    counts: CountsByDatasetModel,
    datasets: List[str],
    model: str,
    ordered_techniques: List[str],
) -> np.ndarray:
    mat = np.zeros((len(datasets), len(ordered_techniques)), dtype=float)
    for i, ds in enumerate(datasets):
        c = counts.get((ds, model), Counter())
        for j, tech in enumerate(ordered_techniques):
            mat[i, j] = c.get(tech, 0)
    return mat


def plot_two_heatmaps(
    counts: CountsByDatasetModel,
    datasets: List[str],
    base_model: str,
    trained_model: str,
    ordered_techniques: List[str],
    strategy_blocks: List[Tuple[str, int, int]],
    output_path: str,
    include_secondary: bool,
) -> None:
    base_mat = _build_matrix(counts, datasets, base_model, ordered_techniques)
    trained_mat = _build_matrix(counts, datasets, trained_model, ordered_techniques)

    vmax = float(max(base_mat.max(initial=0), trained_mat.max(initial=0), 1.0))
    # Seaborn/matplotlib palette name.
    cmap = plt.get_cmap("Blues")

    n_cols = len(ordered_techniques)
    n_rows = len(datasets)

    # Wider columns + extra room for rotated x labels, strategy labels, and colorbar.
    fig_w = max(18, n_cols * 0.34 + 5)
    fig_h = max(10, n_rows * 1.05 + 6)

    fig = plt.figure(figsize=(fig_w, fig_h), constrained_layout=False)

    # Explicit GridSpec gives predictable spacing:
    # row 0: top strategy labels
    # row 1: heatmap 1
    # row 2: heatmap 2
    # row 3: colorbar
    gs = fig.add_gridspec(
        nrows=4,
        ncols=1,
        height_ratios=[0.30, 1.0, 1.0, 0.10],
        hspace=0.28,
    )

    ax_strat = fig.add_subplot(gs[0])
    ax0 = fig.add_subplot(gs[1])
    ax1 = fig.add_subplot(gs[2], sharex=ax0)
    cax = fig.add_subplot(gs[3])

    im0 = ax0.imshow(
        base_mat,
        aspect="auto",
        interpolation="nearest",
        vmin=0,
        vmax=vmax,
        cmap=cmap,
    )
    im1 = ax1.imshow(
        trained_mat,
        aspect="auto",
        interpolation="nearest",
        vmin=0,
        vmax=vmax,
        cmap=cmap,
    )

    y_labels = [DATASET_DISPLAY.get(ds, ds) for ds in datasets]

    for ax in (ax0, ax1):
        ax.set_yticks(np.arange(n_rows))
        ax.set_yticklabels(y_labels, fontsize=10, color="#111827")
        ax.tick_params(axis="y", length=0)

        ax.set_xticks(np.arange(n_cols))
        ax.tick_params(axis="x", length=0)

        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color("#D1D5DB")
            ax.spines[spine].set_linewidth(0.8)

        # Strategy separators.
        for _, start, _ in strategy_blocks:
            if start > 0:
                ax.axvline(
                    x=start - 0.5,
                    color="#D1D5DB",
                    linewidth=0.8,
                    linestyle="--",
                    zorder=3,
                )

    # Annotate per-cell counts. Use slightly smaller text for dense plots.
    annot_fs = 12 if n_cols > 45 else 14

    def _annotate(ax: plt.Axes, mat: np.ndarray) -> None:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = int(mat[i, j])
                if v == 0:
                    continue
                color = "white" if (mat[i, j] / vmax) > 0.55 else "#111827"
                ax.text(
                    j,
                    i,
                    str(v),
                    ha="center",
                    va="center",
                    fontsize=annot_fs,
                    color=color,
                )

    _annotate(ax0, base_mat)
    _annotate(ax1, trained_mat)

    # X tick labels only on the lower heatmap.
    ax0.tick_params(axis="x", labelbottom=False)
    ax1.set_xticklabels(
        [wrap_label(t) for t in ordered_techniques],
        fontsize=8,
        rotation=90,
        ha="center",
        va="top",
    )

    ax0.set_title(base_model, fontsize=14, fontweight="semibold", loc="left", color="#111827", pad=8)
    ax1.set_title(trained_model, fontsize=14, fontweight="semibold", loc="left", color="#111827", pad=8)

    # Dedicated strategy-label axis prevents overlap with heatmap/title.
    ax_strat.set_xlim(-0.5, n_cols - 0.5)
    ax_strat.set_ylim(0, 1)
    ax_strat.axis("off")

    for strat, start, end in strategy_blocks:
        mid = (start + end - 1) / 2

        # Draw a light block guide.
        ax_strat.hlines(
            y=0.18,
            xmin=start - 0.45,
            xmax=end - 0.55,
            color="#D1D5DB",
            linewidth=1.0,
        )

        # Rotate strategy labels so long names do not collide.
        ax_strat.text(
            mid,
            0.26,
            strat.replace(" ", "\n").replace("-", "\n"),
            ha="center",
            va="bottom",
            rotation=0,
            rotation_mode="anchor",
            fontsize=8,
            fontweight="bold",
            color="#6B7280",
        )

    label_type = "Primary + Secondary" if include_secondary else "Primary Only"
    fig.suptitle(
        f"Technique Heatmaps by Dataset ({label_type}, raw counts)",
        fontsize=16,
        fontweight="semibold",
        color="#111827",
        # Align title with plot left margin.
        x=0.085,
        ha="left",
        y=0.9,
    )

    cbar = fig.colorbar(im1, cax=cax, orientation="horizontal")
    cbar.set_label("Count", fontsize=11, color="#374151", labelpad=6)
    cbar.ax.tick_params(labelsize=9, colors="#6B7280")

    # These margins are intentionally generous for 90-degree x labels.
    fig.subplots_adjust(
        left=0.085,
        right=0.995,
        top=0.90,
        bottom=0.20,
    )

    # Bring strategy labels closer to the top heatmap.
    strat_pos = ax_strat.get_position()
    ax_strat.set_position([strat_pos.x0, strat_pos.y0 - 0.015, strat_pos.width, strat_pos.height])

    # Make the colorbar smaller and lower (not full plot width).
    # Use figure coordinates (0..1). Keep it centered under the plots.
    # [left, bottom, width, height] in figure coordinates.
    # Centered, a bit higher, and narrower than the plot width.
    cax.set_position([0.275, 0.112, 0.45, 0.016])

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved to: {output_path}")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plot base vs trained technique heatmaps grouped by strategy.")
    p.add_argument("--input", nargs="+", required=True, help="Annotated JSON files (can pass multiple)")
    p.add_argument("--output", default=None, help="Output path (default: technique_heatmaps.png)")
    p.add_argument("--include-secondary", action="store_true", help="Include secondary technique labels in the counts")
    p.add_argument("--dataset-order", nargs="+", default=None, metavar="DATASET", help="Explicit dataset row order")
    p.add_argument("--base-model", default=None, help="Override base model display name")
    p.add_argument("--trained-model", default=None, help="Override trained/RL model display name")
    return p


def main() -> int:
    args = build_parser().parse_args()

    missing = [p for p in args.input if not Path(p).exists()]
    if missing:
        print(f"Error: files not found: {missing}", file=sys.stderr)
        return 1

    records = load_records(args.input)
    total = len(records)
    labeled = sum(1 for r in records if is_labeled(r))
    print(f"Loaded {total} records, {labeled} labeled")
    if labeled == 0:
        print("No labeled records.", file=sys.stderr)
        return 1

    taxonomy = parse_taxonomy()
    print(f"Taxonomy: {len(taxonomy)} techniques across {len(set(taxonomy.values()))} strategies")

    counts, datasets, models, unknown = collect_dataset_model_technique_counts(
        records=records,
        taxonomy_tech_to_strat=taxonomy,
        include_secondary=args.include_secondary,
    )
    if unknown:
        print(f"Warning: unknown techniques not in taxonomy: {sorted(unknown)}", file=sys.stderr)

    ordered_datasets = args.dataset_order if args.dataset_order else datasets
    if args.dataset_order is None:
        # Default to the standard 5 datasets (ensures 5 heatmap rows).
        ordered_datasets = list(DEFAULT_DATASET_ORDER)
        missing_ds = [d for d in ordered_datasets if d not in datasets]
        if missing_ds:
            print(
                f"Warning: some default datasets not in data (will appear as all-zero rows): {missing_ds}",
                file=sys.stderr,
            )
    else:
        missing_ds = [d for d in ordered_datasets if d not in datasets]
        if missing_ds:
            print(
                f"Warning: datasets not in data (will appear as all-zero rows): {missing_ds}",
                file=sys.stderr,
            )
        # Keep requested order exactly; allow all-zero rows for missing datasets.

    ordered_techniques, strategy_blocks = compute_column_order_and_blocks(counts, taxonomy)

    inferred_base, inferred_trained = _infer_base_and_trained(models)
    base_model = args.base_model or inferred_base
    trained_model = args.trained_model or inferred_trained
    if not base_model or not trained_model:
        print(
            f"Error: need two models to plot. Found models: {models}. "
            "Use --base-model and --trained-model to override.",
            file=sys.stderr,
        )
        return 1

    print(f"Datasets: {ordered_datasets}")
    print(f"Models: {models}")
    print(f"Using base={base_model!r} trained={trained_model!r}")
    print(f"Columns: {len(ordered_techniques)} techniques in {len(strategy_blocks)} strategy blocks")

    output_path = args.output or "technique_heatmaps.png"
    plot_two_heatmaps(
        counts=counts,
        datasets=ordered_datasets,
        base_model=base_model,
        trained_model=trained_model,
        ordered_techniques=ordered_techniques,
        strategy_blocks=strategy_blocks,
        output_path=output_path,
        include_secondary=args.include_secondary,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

