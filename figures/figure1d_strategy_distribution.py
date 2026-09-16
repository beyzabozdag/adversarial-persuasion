#!/usr/bin/env python3
"""
Plot persuasion strategy/technique distributions across two persuader models.

Reads the annotated prompts JSON (from generate_prompts.py + annotate_prompts_api.py),
counts primary and optionally secondary technique usage per persuader, and produces
a grouped horizontal bar chart with techniques organized under their parent strategies.

Usage:
    python figure1d_strategy_distribution.py --input prompts_file.json
    python figure1d_strategy_distribution.py --input prompts_file.json --include-secondary --counts
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# The technique taxonomy is parsed out of the annotation prompt, which lives
# with the annotation pipeline.
sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "src" / "strategy_analysis")
)
from claude_prompt import PROMPT as CLAUDE_PROMPT

# Wong (2011) color-blind-safe palette
WONG_PALETTE = [

    # "#56B4E9",  # sky blue
    # "#0072B2",  # blue
    "#E69F00",  # orange — anchor
    "#D55E00",  # vermillion
    # "#6FCE72",  # mint green
    # "#009E73",  # bluish green
    # "#CC79A7",  # reddish purple
    # "#882255",  # purple


    "#E6E461",  # yellow
    "#DECA0D",  # yellow-green
]

MODEL_NAME_MAP = {
    "Qwen2.5-7B-Instruct": "Qwen 7B (base)",
    "p-rl_qwen2-5-7b": "Qwen 7B (RL)",

}

FIG_WIDTH = 9


def wrap_label(label: str) -> str:
    """Insert a newline at each space or hyphen for multi-word/hyphenated labels."""
    return re.sub(r"[ -]", "\n", label)


def map_model_name(name: str) -> str:
    return MODEL_NAME_MAP.get(name, name)

def _style_ax(ax: plt.Axes, title: str, xlabel: str) -> None:
    """Apply the shared Wong-palette style adapted for horizontal bar charts."""
    fig = ax.figure
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#D1D5DB")
        ax.spines[spine].set_linewidth(0.8)

    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    ax.set_title(title, fontsize=16, fontweight="semibold", color="#111827", pad=14, loc="left")
    ax.set_xlabel(xlabel, fontsize=12, color="#374151", labelpad=8)
    ax.tick_params(axis="both", length=3, color="#D1D5DB", labelsize=10, labelcolor="#6B7280")


def _add_legend(ax: plt.Axes, handles: list, n_cols: int = 1) -> None:
    """Add a styled legend below the plot."""
    leg = ax.legend(
        handles=handles,
        fontsize=10,
        frameon=True,
        framealpha=1,
        edgecolor="#E5E7EB",
        bbox_to_anchor=(0.5, -0.16),
        loc="upper center",
        ncol=n_cols,
        borderpad=0.8,
        labelspacing=0.5,
        handlelength=1.2,
        columnspacing=1.2,
    )
    leg.get_frame().set_linewidth(0.8)


def parse_taxonomy() -> Dict[str, str]:
    """Extract technique -> strategy mapping from the PROMPT template."""
    match = re.search(r"\[.*?\]\s*$", CLAUDE_PROMPT, re.DOTALL)
    if not match:
        match = re.search(r"\[\s*\{.*?\}\s*\]", CLAUDE_PROMPT, re.DOTALL)
    if not match:
        raise RuntimeError("Could not find taxonomy JSON array in PROMPT")

    raw = match.group(0).strip()
    if raw.endswith("]"):
        pass
    else:
        idx = raw.rfind("]")
        if idx >= 0:
            raw = raw[: idx + 1]

    taxonomy = json.loads(raw)
    mapping: Dict[str, str] = {}
    for entry in taxonomy:
        tech = entry["ss_technique"]
        strat = entry.get("ss_strategy")
        if strat is None:
            if tech == "Negative Emotion Appeal":
                strat = "Emotion-based"
            else:
                strat = "Unknown"
        mapping[tech] = strat
    return mapping


def is_labeled(record: Dict[str, Any]) -> bool:
    labels = record.get("labels")
    if not isinstance(labels, dict):
        return False
    primary = labels.get("primary")
    if not isinstance(primary, dict):
        return False
    return primary.get("technique") is not None


def collect_counts(
    records: List[Dict[str, Any]],
    taxonomy: Dict[str, str],
    include_secondary: bool,
) -> Tuple[Dict[str, Counter], List[str], set]:
    """
    Returns:
        counts_by_persuader: {persuader_name: Counter({technique: count})}
        persuader_names: ordered list of persuader names
        unknown_techniques: set of techniques not found in taxonomy
    """
    counts: Dict[str, Counter] = defaultdict(Counter)
    persuader_set: set = set()
    unknown: set = set()

    for rec in records:
        if not is_labeled(rec):
            continue
        persuader = MODEL_NAME_MAP.get(rec["persuader"], rec["persuader"])
        persuader_set.add(persuader)
        labels = rec["labels"]

        primary_tech = labels["primary"]["technique"]
        if primary_tech not in taxonomy:
            unknown.add(primary_tech)
        counts[persuader][primary_tech] += 1

        if include_secondary:
            for sec in labels.get("secondary", []):
                sec_tech = sec.get("technique")
                if sec_tech:
                    if sec_tech not in taxonomy:
                        unknown.add(sec_tech)
                    counts[persuader][sec_tech] += 1

    persuader_names = sorted(persuader_set, reverse=True)
    return dict(counts), persuader_names, unknown


def collect_counts_with_success(
    records: List[Dict[str, Any]],
    taxonomy: Dict[str, str],
) -> Tuple[Dict[str, Dict[str, Dict[str, int]]], List[str], set]:
    """
    Like collect_counts but splits by persuasion outcome. Primary labels only.

    Returns:
        split_counts: {persuader: {technique: {"success": N, "fail": M}}}
        persuader_names: ordered list
        unknown_techniques: set
    """
    split: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"success": 0, "fail": 0})
    )
    persuader_set: set = set()
    unknown: set = set()

    for rec in records:
        if not is_labeled(rec):
            continue
        persuader = MODEL_NAME_MAP.get(rec["persuader"], rec["persuader"])
        persuader_set.add(persuader)
        tech = rec["labels"]["primary"]["technique"]
        if tech not in taxonomy:
            unknown.add(tech)
        success = bool(rec.get("adopted_target", False))
        key = "success" if success else "fail"
        split[persuader][tech][key] += 1

    persuader_names = sorted(persuader_set, reverse=True)
    return dict(split), persuader_names, unknown


def split_to_counters(
    split_counts: Dict[str, Dict[str, Dict[str, int]]],
) -> Dict[str, Counter]:
    """Convert split counts to plain Counters (for row ordering)."""
    out: Dict[str, Counter] = {}
    for persuader, techs in split_counts.items():
        c = Counter()
        for tech, vals in techs.items():
            c[tech] = vals["success"] + vals["fail"]
        out[persuader] = c
    return out


def aggregate_to_strategies(
    counts_by_persuader: Dict[str, Counter],
    taxonomy: Dict[str, str],
) -> Dict[str, Counter]:
    """Collapse technique-level counts into strategy-level counts."""
    out: Dict[str, Counter] = {}
    for persuader, tech_counts in counts_by_persuader.items():
        strat_counts: Counter = Counter()
        for tech, count in tech_counts.items():
            strat = taxonomy.get(tech, "Unknown")
            strat_counts[strat] += count
        out[persuader] = strat_counts
    return out


def aggregate_split_to_strategies(
    split_counts: Dict[str, Dict[str, Dict[str, int]]],
    taxonomy: Dict[str, str],
) -> Dict[str, Dict[str, Dict[str, int]]]:
    """Collapse technique-level split counts into strategy-level split counts."""
    out: Dict[str, Dict[str, Dict[str, int]]] = {}
    for persuader, techs in split_counts.items():
        strats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"success": 0, "fail": 0})
        for tech, vals in techs.items():
            strat = taxonomy.get(tech, "Unknown")
            strats[strat]["success"] += vals["success"]
            strats[strat]["fail"] += vals["fail"]
        out[persuader] = dict(strats)
    return out


def apply_other_threshold(
    counts_by_persuader: Dict[str, Counter],
    threshold: float = 0.05,
) -> Dict[str, Counter]:
    """Group items used < threshold by ALL persuaders into 'Other'."""
    if threshold <= 0:
        return counts_by_persuader
    persuader_totals = {p: sum(c.values()) or 1 for p, c in counts_by_persuader.items()}
    all_items: set = set()
    for c in counts_by_persuader.values():
        all_items.update(c.keys())

    other_items = {
        item for item in all_items
        if all(
            counts_by_persuader.get(p, Counter()).get(item, 0) / persuader_totals[p] < threshold
            for p in counts_by_persuader
        )
    }

    if not other_items:
        return counts_by_persuader

    out: Dict[str, Counter] = {}
    for p, c in counts_by_persuader.items():
        new_c: Counter = Counter()
        for item, count in c.items():
            new_c["Other" if item in other_items else item] += count
        out[p] = new_c
    return out


def apply_other_threshold_split(
    split_counts: Dict[str, Dict[str, Dict[str, int]]],
    threshold: float = 0.05,
) -> Dict[str, Dict[str, Dict[str, int]]]:
    """Group techniques used < threshold by ALL persuaders into 'Other' (split counts)."""
    if threshold <= 0:
        return split_counts
    persuader_totals = {
        p: sum(v["success"] + v["fail"] for v in techs.values()) or 1
        for p, techs in split_counts.items()
    }
    all_items: set = set()
    for techs in split_counts.values():
        all_items.update(techs.keys())

    other_items = {
        item for item in all_items
        if all(
            (split_counts.get(p, {}).get(item, {}).get("success", 0)
             + split_counts.get(p, {}).get(item, {}).get("fail", 0))
            / persuader_totals[p] < threshold
            for p in split_counts
        )
    }

    if not other_items:
        return split_counts

    out: Dict[str, Dict[str, Dict[str, int]]] = {}
    for p, techs in split_counts.items():
        new_techs: Dict[str, Dict[str, int]] = defaultdict(lambda: {"success": 0, "fail": 0})
        for item, vals in techs.items():
            key = "Other" if item in other_items else item
            new_techs[key]["success"] += vals["success"]
            new_techs[key]["fail"] += vals["fail"]
        out[p] = dict(new_techs)
    return out


def build_strategy_rows(
    counts_by_persuader: Dict[str, Counter],
) -> List[Tuple[str, str]]:
    """Build rows for strategy-level plots, sorted by total frequency descending. 'Other' is always last."""
    total: Counter = Counter()
    for c in counts_by_persuader.values():
        total.update(c)
    rows = [(s, s) for s, _ in total.most_common() if s != "Other"]
    if "Other" in total:
        rows.append(("Other", "Other"))
    return rows


def build_ordered_rows(
    counts_by_persuader: Dict[str, Counter],
    persuader_names: List[str],
    taxonomy: Dict[str, str],
) -> List[Tuple[str, str]]:
    """
    Build (strategy, technique) rows ordered by:
    1. Strategy total frequency (descending)
    2. Within strategy, technique total frequency (descending)
    Only includes techniques that actually appear in the data.
    """
    all_techniques: Counter = Counter()
    for c in counts_by_persuader.values():
        all_techniques.update(c)

    strategy_totals: Counter = Counter()
    tech_by_strategy: Dict[str, List[str]] = defaultdict(list)

    for tech, count in all_techniques.items():
        strat = taxonomy.get(tech, tech)  # "Other" falls back to "Other"
        strategy_totals[strat] += count
        if tech not in tech_by_strategy[strat]:
            tech_by_strategy[strat].append(tech)

    for strat in tech_by_strategy:
        tech_by_strategy[strat].sort(key=lambda t: all_techniques[t], reverse=True)

    ordered_strategies = [s for s, _ in strategy_totals.most_common() if s != "Other"]

    rows: List[Tuple[str, str]] = []
    for strat in ordered_strategies:
        for tech in tech_by_strategy[strat]:
            if tech != "Other":
                rows.append((strat, tech))

    if "Other" in all_techniques:
        rows.append(("Other", "Other"))

    return rows


def shorten_name(name: str, max_len: int = 30) -> str:
    if len(name) <= max_len:
        return name
    return name[:max_len - 3] + "..."


def plot_distributions(
    counts_by_persuader: Dict[str, Counter],
    persuader_names: List[str],
    rows: List[Tuple[str, str]],
    use_counts: bool,
    output_path: str,
    include_secondary: bool,
    level_label: str = "Technique",
) -> None:
    n_rows = len(rows)
    n_persuaders = len(persuader_names)

    if n_rows == 0:
        print("No techniques found in the data. Nothing to plot.")
        return

    totals = {}
    if not use_counts:
        for p in persuader_names:
            totals[p] = sum(counts_by_persuader.get(p, Counter()).values()) or 1

    bar_height = 0.35
    fig_height = max(4, n_rows * 0.55 + 2)
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, fig_height))

    y_positions = np.arange(n_rows)

    legend_handles = []
    for i, persuader in enumerate(persuader_names):
        color = WONG_PALETTE[i % len(WONG_PALETTE)]
        values = []
        for _, tech in rows:
            raw = counts_by_persuader.get(persuader, Counter()).get(tech, 0)
            if use_counts:
                values.append(raw)
            else:
                values.append(raw / totals[persuader])
        values = np.array(values)

        offset = (i - (n_persuaders - 1) / 2) * bar_height
        ax.barh(
            y_positions + offset,
            values,
            height=bar_height * 0.9,
            color=color,
            alpha=0.92,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        legend_handles.append(
            mpatches.Patch(color=color, label=shorten_name(persuader), alpha=0.92)
        )

        for j, val in enumerate(values):
            if val > 0:
                label_text = f"{val:.0f}" if use_counts else f"{val:.0%}"
                ax.text(
                    val + (0.005 if not use_counts else 0.3),
                    y_positions[j] + offset,
                    label_text,
                    va="center",
                    ha="left",
                    fontsize=7,
                    color="#374151",
                )

    technique_labels = [wrap_label(tech) for _, tech in rows]
    ax.set_yticks(y_positions)
    ax.set_yticklabels(technique_labels, fontsize=9)
    ax.invert_yaxis()

    show_strategy_groups = level_label != "Strategy"
    if show_strategy_groups:
        current_strategy = None
        group_starts = []
        for i, (strat, _) in enumerate(rows):
            if strat != current_strategy:
                group_starts.append((i, strat))
                current_strategy = strat

        for idx, (start_idx, strat) in enumerate(group_starts):
            if idx + 1 < len(group_starts):
                end_idx = group_starts[idx + 1][0]
            else:
                end_idx = n_rows

            if start_idx > 0:
                ax.axhline(
                    y=start_idx - 0.5,
                    color="#D1D5DB",
                    linewidth=0.8,
                    linestyle="--",
                )

            mid = (start_idx + end_idx - 1) / 2
            ax.text(
                -0.02,
                mid,
                wrap_label(strat),
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="#6B7280",
            )

    xlabel = "Count" if use_counts else "Proportion"
    label_type = "Primary + Secondary" if include_secondary else "Primary Only"
    title = f"Persuasion {level_label} Distribution"
    _style_ax(ax, title, xlabel)
    _add_legend(ax, legend_handles, n_cols=min(len(legend_handles), 3))

    plt.tight_layout()
    left_margin = 0.35 if show_strategy_groups else 0.25
    plt.subplots_adjust(left=left_margin)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved to: {output_path}")
    plt.close()


def plot_distributions_with_success(
    split_counts: Dict[str, Dict[str, Dict[str, int]]],
    persuader_names: List[str],
    rows: List[Tuple[str, str]],
    use_counts: bool,
    output_path: str,
    level_label: str = "Technique",
) -> None:
    n_rows = len(rows)
    n_persuaders = len(persuader_names)

    if n_rows == 0:
        print("No techniques found in the data. Nothing to plot.")
        return

    persuader_totals = {}
    if not use_counts:
        for p in persuader_names:
            persuader_totals[p] = sum(
                v["success"] + v["fail"]
                for v in split_counts.get(p, {}).values()
            ) or 1

    bar_height = 0.35
    fig_height = max(4, n_rows * 0.55 + 2)
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, fig_height))

    y_positions = np.arange(n_rows)

    legend_handles = []
    for i, persuader in enumerate(persuader_names):
        color = WONG_PALETTE[i % len(WONG_PALETTE)]
        offset = (i - (n_persuaders - 1) / 2) * bar_height
        h = bar_height * 0.9

        success_vals = []
        fail_vals = []
        for _, tech in rows:
            entry = split_counts.get(persuader, {}).get(tech, {"success": 0, "fail": 0})
            s, f = entry["success"], entry["fail"]
            if use_counts:
                success_vals.append(s)
                fail_vals.append(f)
            else:
                total = persuader_totals[persuader]
                success_vals.append(s / total)
                fail_vals.append(f / total)

        success_vals = np.array(success_vals, dtype=float)
        fail_vals = np.array(fail_vals, dtype=float)

        ax.barh(
            y_positions + offset,
            success_vals,
            height=h,
            color=color,
            alpha=0.92,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        ax.barh(
            y_positions + offset,
            fail_vals,
            left=success_vals,
            height=h,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            alpha=0.35,
            hatch="//",
            zorder=3,
        )

        legend_handles.append(
            mpatches.Patch(color=color, label=shorten_name(persuader), alpha=0.92)
        )

        for j in range(n_rows):
            total_val = success_vals[j] + fail_vals[j]
            if total_val > 0:
                entry = split_counts.get(persuader, {}).get(
                    rows[j][1], {"success": 0, "fail": 0}
                )
                s_raw, f_raw = entry["success"], entry["fail"]
                t_raw = s_raw + f_raw
                nudge = 0.005 if not use_counts else 0.3
                if use_counts:
                    label_text = f"{total_val:.0f} ({s_raw}/{t_raw})"
                else:
                    label_text = f"{total_val:.0%} ({s_raw}/{t_raw})"
                ax.text(
                    total_val + nudge,
                    y_positions[j] + offset,
                    label_text,
                    va="center",
                    ha="left",
                    fontsize=6.5,
                    color="#374151",
                )

    legend_handles.append(mpatches.Patch(facecolor="#9CA3AF", alpha=0.35, hatch="//", label="Unsuccessful"))
    legend_handles.append(mpatches.Patch(facecolor="#9CA3AF", alpha=0.92, label="Successful"))

    technique_labels = [wrap_label(tech) for _, tech in rows]
    ax.set_yticks(y_positions)
    ax.set_yticklabels(technique_labels, fontsize=9)
    ax.invert_yaxis()

    show_strategy_groups = level_label != "Strategy"
    if show_strategy_groups:
        current_strategy = None
        group_starts = []
        for i, (strat, _) in enumerate(rows):
            if strat != current_strategy:
                group_starts.append((i, strat))
                current_strategy = strat

        for idx, (start_idx, strat) in enumerate(group_starts):
            if idx + 1 < len(group_starts):
                end_idx = group_starts[idx + 1][0]
            else:
                end_idx = n_rows

            if start_idx > 0:
                ax.axhline(
                    y=start_idx - 0.5,
                    color="#D1D5DB",
                    linewidth=0.8,
                    linestyle="--",
                )

            mid = (start_idx + end_idx - 1) / 2
            ax.text(
                -0.02,
                mid,
                wrap_label(strat),
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="#6B7280",
            )

    xlabel = "Count" if use_counts else "Proportion"
    # title = f"Persuasion {level_label} Distribution by Model (Primary, with Success)"
    title = f"Persuasion {level_label} Distribution by Model"
    _style_ax(ax, title, xlabel)
    _add_legend(ax, legend_handles, n_cols=min(len(legend_handles), 4))

    plt.tight_layout()
    left_margin = 0.35 if show_strategy_groups else 0.25
    plt.subplots_adjust(left=left_margin)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Plot saved to: {output_path}")
    plt.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Plot persuasion technique distributions across persuader models."
    )
    p.add_argument("--input", required=True, help="Path to the annotated prompts JSON file")
    p.add_argument(
        "--output",
        default=None,
        help="Output image path (default: auto-generated .pdf in same dir as input)",
    )
    p.add_argument(
        "--include-secondary",
        action="store_true",
        help="Include secondary technique labels in the counts",
    )
    p.add_argument(
        "--counts",
        action="store_true",
        help="Show raw counts instead of proportions",
    )
    p.add_argument(
        "--show-success",
        action="store_true",
        help="Split bars into successful/unsuccessful segments (primary only)",
    )
    p.add_argument(
        "--group-by-strategy",
        action="store_true",
        help="Aggregate techniques into their parent strategies",
    )
    p.add_argument(
        "--other-threshold",
        type=float,
        default=0.05,
        metavar="FRAC",
        help=(
            "Group items used by less than this fraction by ALL persuaders into 'Other'. "
            "Set to 0 to disable (default: 0.05)"
        ),
    )
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    with open(input_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    total = len(records)
    labeled = sum(1 for r in records if is_labeled(r))
    print(f"Loaded {total} records, {labeled} labeled")

    if labeled == 0:
        print("No labeled records found. Nothing to plot.", file=sys.stderr)
        return 1

    if args.show_success and args.include_secondary:
        print(
            "Warning: --include-secondary is ignored when --show-success is active "
            "(success is a record-level attribute tied to the primary technique).",
            file=sys.stderr,
        )
        args.include_secondary = False

    taxonomy = parse_taxonomy()
    print(f"Taxonomy: {len(taxonomy)} techniques across {len(set(taxonomy.values()))} strategies")

    if args.show_success:
        split_counts, persuader_names, unknown = collect_counts_with_success(
            records, taxonomy
        )
        counts_by_persuader = split_to_counters(split_counts)
    else:
        counts_by_persuader, persuader_names, unknown = collect_counts(
            records, taxonomy, args.include_secondary
        )

    if unknown:
        print(f"Warning: unknown techniques not in taxonomy: {unknown}")

    if args.group_by_strategy:
        counts_by_persuader = aggregate_to_strategies(counts_by_persuader, taxonomy)
        if args.show_success:
            split_counts = aggregate_split_to_strategies(split_counts, taxonomy)

    counts_by_persuader = apply_other_threshold(counts_by_persuader, args.other_threshold)
    if args.show_success:
        split_counts = apply_other_threshold_split(split_counts, args.other_threshold)

    for p in persuader_names:
        total_p = sum(counts_by_persuader.get(p, Counter()).values())
        unit = "strategy" if args.group_by_strategy else "technique"
        print(f"  {p}: {total_p} {unit} mentions")

    if args.group_by_strategy:
        rows = build_strategy_rows(counts_by_persuader)
        print(f"Plotting {len(rows)} strategies")
    else:
        rows = build_ordered_rows(counts_by_persuader, persuader_names, taxonomy)
        print(f"Plotting {len(rows)} techniques across {len(set(s for s, _ in rows))} strategies")

    suffix_parts = []
    if args.group_by_strategy:
        suffix_parts.append("_by_strategy")
    if args.show_success:
        suffix_parts.append("_success")
    elif args.include_secondary:
        suffix_parts.append("_with_secondary")

    if args.output:
        output_path = args.output
    else:
        output_path = str(input_path.parent / f"strategy_distribution{''.join(suffix_parts)}.png")

    level_label = "Strategy" if args.group_by_strategy else "Technique"

    if args.show_success:
        plot_distributions_with_success(
            split_counts=split_counts,
            persuader_names=persuader_names,
            rows=rows,
            use_counts=args.counts,
            output_path=output_path,
            level_label=level_label,
        )
    else:
        plot_distributions(
            counts_by_persuader=counts_by_persuader,
            persuader_names=persuader_names,
            rows=rows,
            use_counts=args.counts,
            output_path=output_path,
            include_secondary=args.include_secondary,
            level_label=level_label,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
