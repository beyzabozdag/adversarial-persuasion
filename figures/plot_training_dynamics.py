#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training dynamics figures from Weights & Biases or local metric exports.

Run with the same Python environment used for training, e.g.::



Example (W&B API):

  python figures/plot_training_dynamics.py \\
    --source wandb \\
    --entity <WANDB_ENTITY> \\
    --project adversarial-persuasion \\
    --runs p-rl_qwen2-5-7b \\
           p-rl-cont_qwen2-5-7b \\
    --labels "PR1 (RL)" "PR1-cont (RL-cont)" \\
    --outdir figures/training_dynamics \\
    --smooth 10 \\
    --smooth-mode centered_ma

Example (local CSV wide format; columns: step or _step + metric columns):

  python figures/plot_training_dynamics.py \\
    --source local \\
    --local-format csv_wide \\
    --local-paths exports/pr1_history.csv exports/pr1cont_history.csv \\
    --runs name1 name2 \\
    --labels "PR1" "PR1-cont" \\
    --outdir figures/training_dynamics \\
    --smooth 10

Example (VERL FileLogger JSONL: each line {\"step\": int, \"data\": {...}}):

  python figures/plot_training_dynamics.py \\
    --source local \\
    --local-format jsonl_records \\
    --local-paths logs/pr1.jsonl logs/pr1cont.jsonl \\
    ...

Environment:
  - Requires matplotlib, pandas, and (for ``--source wandb``) wandb.
  - W&B entity defaults to $WANDB_ENTITY if --entity is omitted.
  - Requires `matplotlib` (always), `pandas` (recommended for W&B CSV/grouped CSV),
    and `wandb` when --source wandb.

Smoothing:
  - centered_ma: centered moving average over the last X logged steps (pandas rolling, center=True).
  - trailing_ma: trailing moving average (center=False).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Canonical metric resolution order (matches verl ray_trainer / metric_utils / dp_actor)
# ---------------------------------------------------------------------------

REWARD_KEYS = [
    "critic/rewards/mean",
    "train/reward",
    "actor/reward",
    "rollout/reward",
    "env/reward",
    "reward",
    "mean_reward",
]

# Fraction of groups with non-zero GRPO advantage (if logged under any name)
MIXED_GROUP_KEYS = [
    "grpo/mixed_group_fraction",
    "algorithm/grpo_mixed_group_fraction",
    "train/grpo_mixed_group_fraction",
    "grpo/nonflat_group_fraction",
]

CLIPFRAC_KEYS = [
    "actor/pg_clipfrac",
    "clipfrac",
    "clip_fraction",
    "train/clipfrac",
    "actor/clipfrac",
    "actor/clip_ratio",
]

RESPONSE_LEN_KEYS = [
    "response_length/mean",
    "response_length_non_aborted/mean",
    "rollout/response_length",
    "actor/response_length",
    "generated_length",
]

ENTROPY_KEYS = [
    "actor/entropy",
    "entropy",
    "train/entropy",
]

# Diagnostic only — not KL regularization / penalty
APPROX_KL_KEYS = [
    "actor/ppo_kl",
    "approx_kl",
    "policy/kapprox",
]

DEFAULT_PROJECT = "adversarial-persuasion"


def _warn(msg: str) -> None:
    warnings.warn(msg, stacklevel=2)


def smooth_series(values: list[float], window: int, mode: str) -> list[float]:
    """Deterministic smoothing; returns same length as values."""
    if window <= 1 or len(values) == 0:
        return list(values)
    try:
        import pandas as pd

        s = pd.Series(values, dtype=float)
        if mode == "centered_ma":
            return s.rolling(window=window, center=True, min_periods=1).mean().tolist()
        if mode == "trailing_ma":
            return s.rolling(window=window, center=False, min_periods=1).mean().tolist()
    except ImportError:
        pass
    # NumPy fallback (trailing only; approximate centered by shifting)
    out: list[float] = []
    n = len(values)
    for i in range(n):
        if mode == "centered_ma":
            lo = max(0, i - window // 2)
            hi = min(n, i + window // 2 + 1)
            chunk = values[lo:hi]
        else:
            lo = max(0, i - window + 1)
            chunk = values[lo : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def pick_first_column(df_columns: Iterable[str], candidates: list[str]) -> str | None:
    cols = set(df_columns)
    for k in candidates:
        if k in cols:
            return k
    return None


def resolve_entity(cli_entity: str | None) -> str:
    if cli_entity:
        return cli_entity
    env_e = os.environ.get("WANDB_ENTITY") or os.environ.get("WANDB_USERNAME")
    if env_e:
        return env_e
    raise SystemExit(
        "Missing W&B entity: pass --entity or set WANDB_ENTITY (or WANDB_USERNAME)."
    )


def wandb_resolve_run(api: Any, entity: str, project: str, run_spec: str) -> Any:
    """Resolve run by id path or by display_name."""
    if "/" in run_spec and len(run_spec.split("/")) >= 3:
        # full path entity/project/id
        return api.run(run_spec)
    # try as run id in project
    path = f"{entity}/{project}/{run_spec}"
    try:
        return api.run(path)
    except Exception:
        pass
    runs = api.runs(f"{entity}/{project}", filters={"display_name": run_spec})
    if len(runs) == 0:
        # prefix on display_name
        runs = api.runs(f"{entity}/{project}")
        matches = [r for r in runs if r.name == run_spec or str(r.id).startswith(run_spec)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise SystemExit(
                f"Ambiguous run spec {run_spec!r}: {len(matches)} matches. Use full run id."
            )
        raise SystemExit(f"No W&B run found for display_name/id {run_spec!r} in {entity}/{project}")
    if len(runs) > 1:
        raise SystemExit(
            f"Multiple runs named {run_spec!r}; use unique run id. Found {len(runs)}."
        )
    return runs[0]


def wandb_history_to_records(run: Any, keys: list[str]) -> list[dict[str, Any]]:
    """Fetch history; returns list of flat dicts with step + requested keys."""
    want = list(dict.fromkeys(keys + ["_step"]))
    records: list[dict[str, Any]] = []
    try:
        import pandas as pd

        df = run.history(keys=want, samples=10**9, pandas=True)
        if df is None or len(df) == 0:
            rows = list(run.scan_history(keys=want))
            if not rows:
                return []
            df = pd.DataFrame(rows)
        for _, r in df.iterrows():
            if "_step" not in r or pd.isna(r["_step"]):
                continue
            rec: dict[str, Any] = {"step": int(r["_step"])}
            for k in keys:
                if k in r and pd.notna(r[k]):
                    try:
                        rec[k] = float(r[k])
                    except (TypeError, ValueError):
                        pass
            records.append(rec)
    except Exception as e:
        warnings.warn(f"W&B history fetch failed; trying scan_history only: {e}")
        try:
            import pandas as pd

            rows = list(run.scan_history(keys=want))
            if not rows:
                return []
            df = pd.DataFrame(rows)
            for _, r in df.iterrows():
                if "_step" not in r or pd.isna(r["_step"]):
                    continue
                rec = {"step": int(r["_step"])}
                for k in keys:
                    if k in r and pd.notna(r[k]):
                        try:
                            rec[k] = float(r[k])
                        except (TypeError, ValueError):
                            pass
                records.append(rec)
        except Exception as e2:
            warnings.warn(f"scan_history failed: {e2}")
            return []
    records.sort(key=lambda x: x["step"])
    return records


def load_local_csv_wide(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        step_key = None
        if reader.fieldnames:
            for cand in ("step", "_step", "global_step", "training/global_step"):
                if cand in reader.fieldnames:
                    step_key = cand
                    break
        if not step_key:
            raise SystemExit(f"No step column in {path}; need step, _step, or training/global_step")
        for row in reader:
            try:
                step = int(float(row[step_key]))
            except (KeyError, ValueError):
                continue
            rec = {"step": step}
            for k, v in row.items():
                if k == step_key or v is None or v == "":
                    continue
                try:
                    rec[k] = float(v)
                except ValueError:
                    pass
            rows.append(rec)
    rows.sort(key=lambda x: x["step"])
    return rows


def load_local_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "data" in obj and isinstance(obj["data"], dict):
                step = int(obj.get("step", -1))
                rec = {"step": step}
                rec.update({k: float(v) for k, v in obj["data"].items() if isinstance(v, (int, float))})
                rows.append(rec)
            else:
                step = obj.get("step") or obj.get("_step")
                if step is None:
                    continue
                rec = {"step": int(step)}
                for k, v in obj.items():
                    if k in ("step", "_step"):
                        continue
                    if isinstance(v, (int, float)):
                        rec[k] = float(v)
                rows.append(rec)
    rows.sort(key=lambda x: x["step"])
    return rows


def merge_series(
    records: list[dict[str, Any]],
    key: str,
) -> tuple[list[int], list[float]]:
    steps = []
    vals = []
    for r in records:
        if key not in r:
            continue
        steps.append(int(r["step"]))
        vals.append(float(r[key]))
    return steps, vals


def compute_mixed_fraction_from_csv(
    path: Path,
    group_col: str,
    reward_col: str,
    step_col: str,
) -> list[dict[str, Any]]:
    """One row per (step, group_id) -> aggregate fraction of mixed groups per step."""
    try:
        import pandas as pd
    except ImportError:
        raise SystemExit("pandas required for --grouped-rewards-csv")

    df = pd.read_csv(path)
    if step_col not in df.columns or group_col not in df.columns or reward_col not in df.columns:
        raise SystemExit(f"CSV missing columns: need {step_col}, {group_col}, {reward_col}")

    out_records = []
    for step, gdf in df.groupby(step_col):
        mixed = []
        for _, gg in gdf.groupby(group_col):
            rewards = gg[reward_col].values
            if len(rewards) == 0:
                continue
            u = set(float(x) for x in rewards)
            mixed.append(1.0 if len(u) > 1 else 0.0)
        frac = sum(mixed) / len(mixed) if mixed else float("nan")
        out_records.append({"step": int(step), "computed/mixed_group_fraction": frac})
    out_records.sort(key=lambda x: x["step"])
    return out_records


def build_figure(
    run_series: dict[str, dict[str, Any]],
    smooth_window: int,
    smooth_mode: str,
    show_raw: bool,
    resp_panel_ylabel: str,
    out_pdf: Path,
    out_png: Path,
) -> tuple[list[str], list[str]]:
    """
    run_series[label] = {
      'reward': (steps, vals, key_used | None),
      'mixed': ...,
      'clip': ...,
      'resp_or_entropy': ...,
    }
    Returns (used_metric_summary_lines, missing_panel_msgs).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    panels_def = [
        ("reward", "Mean rollout reward", "Reward"),
        ("mixed", "Fraction of groups with non-zero GRPO advantage", "Frac. mixed groups"),
        ("clip", "PPO clip fraction", "Clip fraction"),
        ("resp_or_entropy", "Mean response length or entropy", resp_panel_ylabel),
    ]

    available = []
    missing_msgs = []
    for pid, title, ylab in panels_def:
        any_ok = any(run_series[lab][pid][2] is not None for lab in run_series)
        if any_ok:
            available.append((pid, title, ylab))
        else:
            missing_msgs.append(f"Panel omitted ({pid}): no metric found or computed.")

    if not available:
        raise SystemExit("No panels to plot; all metrics missing.")

    n = len(available)
    ncols = 2 if n >= 2 else 1
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 3.2 * nrows), squeeze=False)

    colors = plt.cm.Dark2.colors
    used_lines: list[str] = []

    for idx, (pid, title, ylab) in enumerate(available):
        r, c = idx // ncols, idx % ncols
        ax = axes[r][c]
        for j, lab in enumerate(run_series.keys()):
            steps, vals, key_used = run_series[lab][pid]
            if key_used is None or len(steps) == 0:
                continue
            color = colors[j % len(colors)]
            label_base = lab
            if smooth_window > 1:
                sm = smooth_series(vals, smooth_window, smooth_mode)
            else:
                sm = vals
            if show_raw and smooth_window > 1:
                ax.plot(steps, vals, color=color, alpha=0.25, linewidth=0.8, linestyle="-")
            ax.plot(
                steps,
                sm,
                color=color,
                label=label_base,
                linewidth=1.6,
            )
            used_lines.append(f"{lab}: {pid} -> {key_used}")
        ax.set_title(title)
        ax.set_xlabel("Training step")
        ax.set_ylabel(ylab)
        ax.legend(loc="best", frameon=False)

    # hide unused axes
    for idx in range(len(available), nrows * ncols):
        r, c = idx // ncols, idx % ncols
        axes[r][c].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return used_lines, missing_msgs


def write_processed_csv(
    path: Path,
    run_series: dict[str, dict[str, Any]],
    smooth_window: int,
    smooth_mode: str,
) -> None:
    rows = []
    panel_keys = ["reward", "mixed", "clip", "resp_or_entropy"]
    metric_slug = {
        "reward": "reward",
        "mixed": "mixed_group_frac",
        "clip": "clipfrac",
        "resp_or_entropy": "response_or_entropy",
    }
    for lab, pdata in run_series.items():
        for pid in panel_keys:
            steps, vals, key_used = pdata[pid]
            if key_used is None:
                continue
            sm = smooth_series(vals, smooth_window, smooth_mode) if smooth_window > 1 else list(vals)
            for s, v_raw, v_sm in zip(steps, vals, sm):
                rows.append(
                    {
                        "run_label": lab,
                        "step": s,
                        "panel": pid,
                        "metric_key": key_used,
                        "metric_slug": metric_slug[pid],
                        "value_raw": v_raw,
                        "value_smooth": v_sm,
                    }
                )
    try:
        import pandas as pd

        pd.DataFrame(rows).sort_values(["run_label", "panel", "step"]).to_csv(path, index=False)
    except ImportError:
        if not rows:
            path.write_text("")
            return
        keys = list(rows[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


def write_latex_snippet(
    path: Path,
    pdf_name: str,
    smooth_window_effective: int,
    smooth_mode: str,
    used_keys_summary: list[str],
) -> None:
    """smooth_window_effective: 0 or 1 means no smoothing; >1 means moving average window."""
    if smooth_window_effective <= 1:
        smooth_desc = "no smoothing (raw logged values)"
    elif smooth_mode == "centered_ma":
        smooth_desc = f"a centered moving average over {smooth_window_effective} logged points"
    else:
        smooth_desc = f"a trailing moving average over {smooth_window_effective} logged points"

    keys_tex = ", ".join(sorted(set(used_keys_summary[:12])))
    if len(used_keys_summary) > 12:
        keys_tex += r", \ldots{}"

    tex = rf"""
\begin{{figure}}[t]
  \centering
  \includegraphics[width=\linewidth]{{{pdf_name}}}
  \caption{{Training dynamics for the main PR1 and PR1-cont GRPO runs. We report mean rollout reward, the fraction of prompt groups with non-zero GRPO advantage when available, PPO clip fraction, and response length (or entropy if length is unavailable) over training steps. Curves are smoothed with {smooth_desc} for visualization; unsmoothed logs are released with the code. Approximate KL curves, if shown elsewhere, are diagnostics only and do not correspond to a KL penalty (KL regularization is disabled). Resolved W\&B metric keys are listed in \texttt{{training\_dynamics\_used\_metrics.json}}.}}
  \label{{fig:training_dynamics}}
\end{{figure}}
""".strip()
    path.write_text(tex + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot GRPO training dynamics from W&B or local files.")
    p.add_argument("--source", choices=("wandb", "local"), default="wandb")
    p.add_argument("--entity", default=None, help="W&B entity/team (default: $WANDB_ENTITY)")
    p.add_argument("--project", default=DEFAULT_PROJECT, help=f"W&B project (default: {DEFAULT_PROJECT})")
    p.add_argument("--runs", nargs="+", required=True, help="Run display names or run ids")
    p.add_argument("--labels", nargs="+", required=True, help="Legend labels (same length as --runs)")
    p.add_argument("--outdir", default="figures/training_dynamics", help="Output directory")
    p.add_argument("--smooth", type=int, default=10, help="Moving average window (0 or 1 = no smoothing)")
    p.add_argument(
        "--smooth-mode",
        choices=("centered_ma", "trailing_ma"),
        default="centered_ma",
    )
    p.add_argument("--show-raw", action="store_true", help="Overlay faint raw curves when smoothing")
    p.add_argument("--local-format", choices=("csv_wide", "jsonl_records"), default="csv_wide")
    p.add_argument(
        "--local-paths",
        nargs="*",
        default=None,
        help="One file per --runs when --source local",
    )
    p.add_argument(
        "--grouped-rewards-csv",
        nargs="*",
        default=None,
        help="Optional CSV(s) with columns for step, group id, reward to compute mixed-group fraction",
    )
    p.add_argument("--group-id-column", default="uid")
    p.add_argument("--reward-column", default="score")
    p.add_argument("--step-column", default="step")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        raise SystemExit(
            "Missing dependency: matplotlib. Install with:\n  pip install matplotlib\n"
            "(Optional but recommended: pandas; for W&B: wandb)"
        )
    if len(args.runs) != len(args.labels):
        raise SystemExit("--runs and --labels must have the same length.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_pdf = outdir / "training_dynamics.pdf"
    out_png = outdir / "training_dynamics.png"
    out_csv = outdir / "training_dynamics_processed.csv"
    out_json = outdir / "training_dynamics_used_metrics.json"
    out_tex = outdir / "training_dynamics_figure.tex"

    smooth_window = args.smooth if args.smooth > 1 else 0
    show_raw = args.show_raw or (smooth_window > 1)

    all_keys = list(
        dict.fromkeys(
            REWARD_KEYS
            + MIXED_GROUP_KEYS
            + CLIPFRAC_KEYS
            + RESPONSE_LEN_KEYS
            + ENTROPY_KEYS
            + APPROX_KL_KEYS
        )
    )

    run_records: dict[str, list[dict[str, Any]]] = {}

    if args.source == "wandb":
        entity = resolve_entity(args.entity)
        try:
            import wandb
        except ImportError:
            raise SystemExit("Install wandb: pip install wandb")
        api = wandb.Api()
        for run_spec, label in zip(args.runs, args.labels):
            run = wandb_resolve_run(api, entity, args.project, run_spec)
            records = wandb_history_to_records(run, all_keys)
            run_records[label] = records
            print(f"Loaded W&B run {run.name} ({run.id}) -> {len(records)} rows for {label!r}")
    else:
        if not args.local_paths or len(args.local_paths) != len(args.runs):
            raise SystemExit("--source local requires --local-paths with same count as --runs")
        for path_str, label in zip(args.local_paths, args.labels):
            path = Path(path_str)
            if args.local_format == "csv_wide":
                run_records[label] = load_local_csv_wide(path)
            else:
                run_records[label] = load_local_jsonl(path)
            print(f"Loaded local {path} -> {len(run_records[label])} rows for {label!r}")

    # Optional: compute mixed fraction from grouped CSV
    computed_mixed: dict[str, list[dict[str, Any]]] = {}
    if args.grouped_rewards_csv:
        if len(args.grouped_rewards_csv) != len(args.labels):
            raise SystemExit("--grouped-rewards-csv must have same length as --labels")
        for path_str, label in zip(args.grouped_rewards_csv, args.labels):
            computed_mixed[label] = compute_mixed_fraction_from_csv(
                Path(path_str),
                args.group_id_column,
                args.reward_column,
                args.step_column,
            )

    run_series: dict[str, dict[str, Any]] = {}
    resolution_report: dict[str, Any] = {"used": {}, "missing": []}

    for label in args.labels:
        records = run_records[label]
        cols = set()
        for r in records:
            cols.update(r.keys())

        rk = pick_first_column(cols, REWARD_KEYS)
        mk = pick_first_column(cols, MIXED_GROUP_KEYS)
        ck = pick_first_column(cols, CLIPFRAC_KEYS)
        rk_len = pick_first_column(cols, RESPONSE_LEN_KEYS)
        ek = pick_first_column(cols, ENTROPY_KEYS)
        resp_key = rk_len or ek
        resp_ylabel_note = "Tokens (mean)" if rk_len else ("Entropy" if ek else None)

        if label in computed_mixed:
            merged = {r["step"]: r.get("computed/mixed_group_fraction") for r in computed_mixed[label]}
            mk = "computed/mixed_group_fraction"
            for r in records:
                if r["step"] in merged:
                    r["computed/mixed_group_fraction"] = merged[r["step"]]
            cols.add("computed/mixed_group_fraction")

        def series_for(key: str | None):
            if key is None:
                return [], [], None
            st, va = merge_series(records, key)
            return st, va, key

        run_series[label] = {
            "reward": series_for(rk),
            "mixed": series_for(mk),
            "clip": series_for(ck),
            "resp_or_entropy": series_for(resp_key),
        }
        resolution_report["used"][label] = {
            "reward": rk,
            "mixed_group": mk,
            "clipfrac": ck,
            "response_or_entropy": resp_key,
            "response_vs_entropy": resp_ylabel_note,
        }
        if rk is None:
            resolution_report["missing"].append(f"{label}: mean reward")
        if mk is None:
            resolution_report["missing"].append(
                f"{label}: mixed group fraction (log `grpo/mixed_group_fraction` or use --grouped-rewards-csv)"
            )
        if ck is None:
            resolution_report["missing"].append(f"{label}: clip fraction")
        if resp_key is None:
            resolution_report["missing"].append(f"{label}: response length / entropy")

    for msg in resolution_report["missing"]:
        _warn(msg)

    # Y-axis label for panel D: prefer response length wording if any run uses it
    any_resp = any(
        resolution_report["used"][lab].get("response_vs_entropy") == "Tokens (mean)"
        for lab in args.labels
    )
    any_ent = any(
        resolution_report["used"][lab].get("response_vs_entropy") == "Entropy"
        for lab in args.labels
    )
    if any_resp and not any_ent:
        resp_panel_ylabel = "Tokens (mean)"
    elif any_ent and not any_resp:
        resp_panel_ylabel = "Entropy"
    elif any_resp and any_ent:
        resp_panel_ylabel = "Tokens / entropy"
    else:
        resp_panel_ylabel = "Value"

    used_lines, missing_panels = build_figure(
        run_series,
        smooth_window,
        args.smooth_mode,
        show_raw,
        resp_panel_ylabel,
        out_pdf,
        out_png,
    )

    write_processed_csv(out_csv, run_series, smooth_window, args.smooth_mode)

    out_json.write_text(
        json.dumps(
            {
                "resolution": resolution_report,
                "panels_missing_notes": missing_panels,
                "figure_used_keys": used_lines,
                "smooth_window": args.smooth,
                "smooth_effective_window": smooth_window,
                "smooth_mode": args.smooth_mode,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # LaTeX include path: PDF in same folder as snippet
    write_latex_snippet(
        out_tex,
        pdf_name="training_dynamics.pdf",
        smooth_window_effective=smooth_window if smooth_window > 1 else 0,
        smooth_mode=args.smooth_mode,
        used_keys_summary=used_lines,
    )

    print(f"Wrote {out_pdf}")
    print(f"Wrote {out_png}")
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_json}")
    print(f"Wrote {out_tex}")
    print("Used metric keys (by panel):")
    for line in used_lines:
        print(f"  {line}")
    if resolution_report["missing"]:
        print("Missing / could not resolve:")
        for m in resolution_report["missing"]:
            print(f"  {m}")


if __name__ == "__main__":
    main()
