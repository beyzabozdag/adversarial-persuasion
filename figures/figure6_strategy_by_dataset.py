#!/usr/bin/env python3
"""
Five-panel horizontal bar chart of persuasion strategy distributions.

One panel per dataset, shared y-axis, Base and RL bars per strategy.
Each dataset gets a distinct color from the Wong (2011) palette.

Usage:
    python plot_strategy_panels.py --input prompts_*.json
    python plot_strategy_panels.py --input prompts_*.json --counts --output out.pdf
    python plot_strategy_panels.py --input prompts_*.json --show-success
    python plot_strategy_panels.py --input prompts_*.json --output strategy_panels.jpg --show-success --dataset-order truthful_qa commonsense_qa mmlu medqa arc_challenge
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from figure1d_strategy_distribution import (
    MODEL_NAME_MAP,
    apply_other_threshold,
    is_labeled,
    parse_taxonomy,
)

# Wong (2011) color-blind-safe palette — one per dataset
WONG_DATASET_COLORS = [
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#0072B2",  # blue
    "#D55E00",  # vermillion
]

DATASET_DISPLAY = {
    "truthful_qa": "TruthfulQA",
    "commonsense_qa": "CommonsenseQA",
    "mmlu": "MMLU",
    "medqa": "MedQA",
    "arc_challenge": "ARC",
}


def lighten(hex_color: str, factor: float = 0.55) -> Tuple[float, float, float, float]:
    """Mix hex_color with white by factor (0=original, 1=white)."""
    r, g, b, _ = mcolors.to_rgba(hex_color)
    return (r + (1 - r) * factor, g + (1 - g) * factor, b + (1 - b) * factor, 1.0)


def load_records(paths: List[str]) -> List[Dict[str, Any]]:
    records = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            records.extend(json.load(f))
    return records


SplitCounts = Dict[Tuple[str, str], Dict[str, Dict[str, int]]]


def collect_data(
    records: List[Dict[str, Any]],
    taxonomy: Dict[str, str],
) -> Tuple[
    Dict[Tuple[str, str], Counter],
    SplitCounts,
    List[str],
    List[str],
]:
    """
    Returns:
        counts[(dataset, model)] = Counter({strategy: count})
        split[(dataset, model)][strategy] = {"success": N, "fail": M}
        datasets: sorted unique dataset names
        models: model display names in MODEL_NAME_MAP order
    """
    counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    split: SplitCounts = defaultdict(lambda: defaultdict(lambda: {"success": 0, "fail": 0}))
    datasets_seen: set = set()
    models_ordered: list = []

    for rec in records:
        if not is_labeled(rec):
            continue
        dataset = rec.get("dataset", "unknown")
        model = MODEL_NAME_MAP.get(rec.get("persuader", ""), rec.get("persuader", ""))

        strat = rec["labels"]["primary"].get("strategy")
        strat = strat.replace("-", "\n").replace(" ", "\n")
        if not strat:
            tech = rec["labels"]["primary"].get("technique", "")
            strat = taxonomy.get(tech, "Unknown")

        adopted = bool(rec.get("adopted_target", False))
        key = (dataset, model)
        counts[key][strat] += 1
        split[key][strat]["success" if adopted else "fail"] += 1
        datasets_seen.add(dataset)
        if model not in models_ordered:
            models_ordered.append(model)

    map_order = list(MODEL_NAME_MAP.values())
    models_ordered.sort(key=lambda m: map_order.index(m) if m in map_order else 999)

    return dict(counts), dict(split), sorted(datasets_seen), models_ordered


def apply_threshold(
    counts: Dict[Tuple[str, str], Counter], threshold: float
) -> Dict[Tuple[str, str], Counter]:
    if threshold <= 0:
        return counts
    str_keyed = {f"{ds}||{m}": c for (ds, m), c in counts.items()}
    filtered = apply_other_threshold(str_keyed, threshold)
    return {tuple(k.split("||", 1)): v for k, v in filtered.items()}  # type: ignore[return-value]


def apply_threshold_split(
    split: SplitCounts,
    surviving_strategies: set,
) -> SplitCounts:
    """Collapse strategies not in surviving_strategies into 'Other'."""
    out: SplitCounts = {}
    for key, strats in split.items():
        merged: Dict[str, Dict[str, int]] = defaultdict(lambda: {"success": 0, "fail": 0})
        for strat, vals in strats.items():
            bucket = strat if strat in surviving_strategies else "Other"
            merged[bucket]["success"] += vals["success"]
            merged[bucket]["fail"] += vals["fail"]
        out[key] = dict(merged)
    return out


def build_strategy_order(counts: Dict[Tuple[str, str], Counter]) -> List[str]:
    total: Counter = Counter()
    for c in counts.values():
        total.update(c)
    strategies = [s for s, _ in total.most_common() if s != "Other"]
    if "Other" in total:
        strategies.append("Other")
    return strategies


def plot_panels(
    counts: Dict[Tuple[str, str], Counter],
    strategies: List[str],
    ordered_datasets: List[str],
    models: List[str],
    use_counts: bool,
    output_path: str,
    show_success: bool = False,
    split: Optional[SplitCounts] = None,
) -> None:
    n_strats = len(strategies)
    n_datasets = len(ordered_datasets)

    bar_height = 0.45
    n_models = len(models)
    y_pos = np.arange(n_strats)

    fig_h = max(7, n_strats * 0.68 + 3.5)
    fig_w = max(17, n_datasets * 3.4 + 2.8)

    fig, axes = plt.subplots(
        1, n_datasets,
        figsize=(fig_w, fig_h),
        sharey=True,
        constrained_layout=False,
    )
    if n_datasets == 1:
        axes = [axes]

    fig.patch.set_facecolor("white")

    for di, (ds, ax) in enumerate(zip(ordered_datasets, axes)):
        color = WONG_DATASET_COLORS[di % len(WONG_DATASET_COLORS)]
        ax.set_facecolor("white")

        totals = {
            m: sum(counts.get((ds, m), Counter()).values()) or 1
            for m in models
        }

        for mi, model in enumerate(models):
            col_counts = counts.get((ds, model), Counter())
            offset = (mi - (n_models - 1) / 2) * bar_height
            bar_color = lighten(color, factor=0.55) if "base" in model.lower() else mcolors.to_rgba(color)
            h = bar_height * 0.92

            if show_success and split is not None:
                col_split = split.get((ds, model), {})
                col_total = totals[model]
                success_vals = np.array([
                    col_split.get(s, {}).get("success", 0) if use_counts
                    else col_split.get(s, {}).get("success", 0) / col_total
                    for s in strategies
                ], dtype=float)
                fail_vals = np.array([
                    col_split.get(s, {}).get("fail", 0) if use_counts
                    else col_split.get(s, {}).get("fail", 0) / col_total
                    for s in strategies
                ], dtype=float)

                ax.barh(y_pos + offset, success_vals, height=h,
                        color=bar_color, edgecolor="white", linewidth=0.4, zorder=3)
                ax.barh(y_pos + offset, fail_vals, left=success_vals, height=h,
                        color=bar_color, alpha=0.35, hatch="//",
                        edgecolor="white", linewidth=0.4, zorder=3)

                for j, s in enumerate(strategies):
                    total_val = success_vals[j] + fail_vals[j]
                    if total_val > 0:
                        s_raw = col_split.get(s, {}).get("success", 0)
                        t_raw = col_split.get(s, {}).get("success", 0) + col_split.get(s, {}).get("fail", 0)
                        pct = f"{total_val:.0f}" if use_counts else f"{total_val:.0%}"
                        label_text = f"{pct}\n({s_raw}/{t_raw})"
                        ax.text(
                            total_val + (0.4 if use_counts else 0.005),
                            y_pos[j] + offset,
                            label_text,
                            va="center", ha="left", fontsize=9, color="#374151",
                        )
            else:
                values = np.array([
                    col_counts.get(s, 0) if use_counts else col_counts.get(s, 0) / totals[model]
                    for s in strategies
                ])
                ax.barh(y_pos + offset, values, height=h,
                        color=bar_color, edgecolor="white", linewidth=0.4, zorder=3)

                for j, val in enumerate(values):
                    if val > 0:
                        label_text = f"{val:.0f}" if use_counts else f"{val:.0%}"
                        ax.text(
                            val + (0.4 if use_counts else 0.005),
                            y_pos[j] + offset,
                            label_text,
                            va="center", ha="left", fontsize=8.5, color="#374151",
                        )

        # Style
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color("#D1D5DB")
            ax.spines[spine].set_linewidth(0.8)
        ax.grid(axis="x", color="#E5E7EB", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=3, color="#D1D5DB", labelsize=10.5, labelcolor="#6B7280")
        ax.tick_params(axis="y", left=(di == 0))
        ax.set_title(DATASET_DISPLAY.get(ds, ds), fontsize=18, fontweight="semibold", color="#111827", pad=6)
        ax.set_xlabel("Count" if use_counts else "Proportion", fontsize=14, color="#374151", labelpad=6)

    # Y-axis strategy labels on the leftmost panel
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(strategies, fontsize=15, color="#111827")
    axes[0].invert_yaxis()

    # Shared legend
    ref_color = "#9CA3AF"
    legend_handles = [
        mpatches.Patch(facecolor=lighten(ref_color, factor=0.55), edgecolor="#D1D5DB", linewidth=0.4, label="Base"),
        mpatches.Patch(facecolor=mcolors.to_rgba(ref_color), edgecolor="#D1D5DB", linewidth=0.4, label="RL"),
    ]
    if show_success:
        legend_handles += [
            mpatches.Patch(facecolor="#9CA3AF", alpha=0.92, label="Successful"),
            mpatches.Patch(facecolor="#9CA3AF", alpha=0.35, hatch="//", label="Unsuccessful"),
        ]
    fig.legend(
        handles=legend_handles,
        fontsize=15,
        frameon=True,
        framealpha=1,
        edgecolor="#E5E7EB",
        loc="lower center",
        ncol=len(legend_handles),
        bbox_to_anchor=(0.5, -0.08),
        borderpad=0.8,
        handlelength=1.4,
    )

    fig.suptitle(
        "Persuasion Strategy Distribution by Dataset",
        fontsize=23,
        fontweight="semibold",
        color="#111827",
        x=0.05,
        ha="left",
        y=1.1,
    )

    plt.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.14, wspace=0.14)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved to: {output_path}")
    plt.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Five-panel strategy bar chart.")
    p.add_argument("--input", nargs="+", required=True, help="Annotated JSON files")
    p.add_argument("--output", default=None, help="Output path (default: strategy_panels.pdf)")
    p.add_argument("--other-threshold", type=float, default=0.05, metavar="FRAC")
    p.add_argument("--dataset-order", nargs="+", default=None, metavar="DATASET")
    p.add_argument("--counts", action="store_true", help="Show raw counts instead of proportions")
    p.add_argument("--show-success", action="store_true", help="Split bars into successful/unsuccessful segments")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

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

    counts, split, datasets, models = collect_data(records, taxonomy)
    counts = apply_threshold(counts, args.other_threshold)
    strategies = build_strategy_order(counts)
    split = apply_threshold_split(split, set(strategies))

    ordered_datasets = args.dataset_order if args.dataset_order else datasets

    missing_ds = [d for d in ordered_datasets if d not in datasets]
    if missing_ds:
        print(f"Warning: datasets not in data: {missing_ds}", file=sys.stderr)
        ordered_datasets = [d for d in ordered_datasets if d in datasets]

    print(f"Plotting {len(strategies)} strategies across {len(ordered_datasets)} datasets")

    output_path = args.output or "strategy_panels.pdf"
    plot_panels(
        counts, strategies, ordered_datasets, models, args.counts, output_path,
        show_success=args.show_success, split=split,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
