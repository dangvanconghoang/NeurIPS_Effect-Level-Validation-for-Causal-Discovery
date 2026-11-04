from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path("experiment/replication/results")
DAG_FAMILY = {"pc", "grasp", "boss"}


def load_runs() -> pd.DataFrame:
    frames = []
    for path in sorted(RESULTS.glob("runs_*.csv")):
        label = path.stem[len("runs_"):]

        if label.startswith(("loo_", "c4_")):
            continue
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frame["label"] = label

        match = re.match(r"wow_w(\d+)(?:_r(\d+))?$", label)
        frame["dataset"] = "WoWAH" if match else "Web3 RPG"
        frame["window_h"] = int(match.group(1)) if match else np.nan
        frame["draw"] = int(match.group(2)) if match and match.group(2) else 0
        frames.append(frame)
    if not frames:
        raise SystemExit(f"no runs_*.csv under {RESULTS}")
    runs = pd.concat(frames, ignore_index=True)
    runs["identifiable"] = runs.status.eq("ok") & runs.effect.notna()

    runs["usable"] = runs.identifiable & runs.effect.abs().le(1.0)
    return runs


def per_run_summary(runs: pd.DataFrame, dag_only: bool) -> pd.DataFrame:

    subset = runs[runs.algorithm.isin(DAG_FAMILY)] if dag_only else runs
    grouped = subset.groupby(["dataset", "window_h", "draw", "label", "constraint"], dropna=False)
    return grouped.apply(
        lambda group: pd.Series({
            "runs": len(group),
            "identifiable_rate": group.identifiable.mean(),
            "usable_rate": group.usable.mean(),
            "mean_ate": group.effect.where(group.usable).mean(),
            "sd_ate": group.effect.where(group.usable).std(ddof=0),
            "implausible": (group.identifiable & ~group.usable).sum(),
            "nonconverged": group.status.astype(str).str.startswith(("timeout", "nonconverged", "nonterminating")).sum(),
        }),
        include_groups=False,
    ).reset_index()


def collapse(summary: pd.DataFrame) -> pd.DataFrame:

    grouped = summary.groupby(["dataset", "window_h", "constraint"], dropna=False)
    return grouped.agg(
        draws=("identifiable_rate", "size"),
        identifiable_mean=("identifiable_rate", "mean"),
        usable_mean=("usable_rate", "mean"),
        implausible=("implausible", "sum"),
        ate_mean=("mean_ate", "mean"),
        ate_sd_within=("sd_ate", "mean"),
    ).reset_index()


def render(table: pd.DataFrame, title: str) -> None:
    print(f"\n=== {title} ===")
    for _, row in table.iterrows():
        window = "" if pd.isna(row.window_h) else f" w{int(row.window_h)}h"
        ate = "n/a" if pd.isna(row.ate_mean) else f"{row.ate_mean:+.3f}"
        print(f"  {row.dataset + window:<16s} {row.constraint}  "
              f"identifiable {row.identifiable_mean:6.1%}   usable {row.usable_mean:6.1%}   "
              f"implausible {int(row.implausible):>2d}   mean ATE {ate:>7s}")


def main() -> None:
    runs = load_runs()
    print(f"loaded {len(runs):,} runs across {runs.label.nunique()} datasets")
    print("statuses: " + ", ".join(f"{key}={value}" for key, value in runs.status.value_counts().items()))

    for dag_only, title in ((False, "all 9 algorithms"), (True, "DAG-returning only (PC, GRaSP, BOSS)")):
        summary = per_run_summary(runs, dag_only)
        table = collapse(summary)
        render(table, title)
        summary.to_csv(RESULTS / f"summary_{'dag' if dag_only else 'all'}.csv", index=False)
        table.to_csv(RESULTS / f"comparison_{'dag' if dag_only else 'all'}.csv", index=False)

    print("\n=== which algorithm families survive the gate (C3, all datasets) ===")
    c3 = runs[runs.constraint == "C3"]
    family = c3.assign(family=np.where(c3.algorithm.isin(DAG_FAMILY), "DAG", "PAG/FCI"))
    pivot = family.pivot_table(index=["dataset", "window_h"], columns="family",
                               values="identifiable", aggfunc="mean", dropna=False)
    print(pivot.to_string(float_format=lambda value: f"{value:.1%}"))
    print(f"\nwrote {RESULTS}/comparison_*.csv")


if __name__ == "__main__":
    main()
