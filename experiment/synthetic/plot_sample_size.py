from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path("experiment/synthetic/results")
SOURCES = {500: RESULTS / "n500", 1280: RESULTS, 5000: RESULTS / "n5000"}
REGIME = "identifiable"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#dcdbd6"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
MARKERS = ("o", "s", "^")


def load() -> pd.DataFrame:
    rows = []
    for size, directory in SOURCES.items():
        runs = pd.read_csv(directory / "known_truth_runs.csv")
        runs = runs[runs.regime == REGIME]
        dag = runs[runs.algorithm != "fci"]
        passing = dag[dag.gate_status == "pass"]
        checked = passing[passing.all_checks_pass]
        rows.append(
            {
                "n": size,
                "mae_pp": passing.absolute_ate_error.mean() * 100,
                "p25_pp": passing.absolute_ate_error.quantile(0.25) * 100,
                "p75_pp": passing.absolute_ate_error.quantile(0.75) * 100,
                "gate_rejects": 1 - len(passing) / len(dag),
                "wrong_despite_checks": (~checked.safe).mean() if len(checked) else np.nan,
                "evalue_rejects": 1 - passing.evalue_pass.mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("n").reset_index(drop=True)


def style(axis: plt.Axes, table: pd.DataFrame) -> None:
    axis.set_facecolor(SURFACE)
    axis.set_xscale("log")
    axis.set_xticks(table.n)
    axis.set_xticklabels([f"{value:,}" for value in table.n])
    axis.set_xlim(table.n.min() * 0.78, table.n.max() * 1.5)
    axis.set_xlabel("Sample size (log scale)", color=INK_MUTED, fontsize=9)
    axis.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(colors=INK_MUTED, labelsize=9, length=0)


def render(table: pd.DataFrame, destination: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), constrained_layout=True)
    figure.patch.set_facecolor(SURFACE)

    left = axes[0]
    style(left, table)
    left.fill_between(table.n, table.p25_pp, table.p75_pp, color=SERIES[0], alpha=0.14, zorder=1)
    left.plot(table.n, table.mae_pp, color=SERIES[0], linewidth=2.0, marker=MARKERS[0], markersize=8, zorder=3)
    for _, row in table.iterrows():
        left.annotate(
            f"{row.mae_pp:.2f}",
            (row.n, row.mae_pp),
            textcoords="offset points",
            xytext=(0, 11),
            ha="center",
            fontsize=9,
            color=INK,
        )
    left.set_ylim(0, max(table.p75_pp) * 1.30)
    left.set_ylabel("Absolute ATE error (percentage points)", color=INK_MUTED, fontsize=9)
    left.set_title(
        "Estimation error shrinks with sample size",
        color=INK,
        fontsize=11,
        loc="left",
        pad=10,
    )
    left.annotate(
        "shaded band: interquartile range",
        (table.n.iloc[0], table.p75_pp.iloc[0]),
        textcoords="offset points",
        xytext=(6, 8),
        fontsize=8,
        color=INK_MUTED,
    )

    right = axes[1]
    style(right, table)
    series = [
        ("Gate rejects the graph", table.gate_rejects, 0, 7),
        ("E-value check rejects a correct effect", table.evalue_rejects, 1, -3),
        ("Wrong answer despite passing every check", table.wrong_despite_checks, 2, -11),
    ]
    for label, values, slot, offset in series:
        right.plot(
            table.n,
            values,
            color=SERIES[slot],
            linewidth=2.0,
            marker=MARKERS[slot],
            markersize=8,
            label=label,
            zorder=3,
        )
        right.annotate(
            f"{values.iloc[-1]:.1%}",
            (table.n.iloc[-1], values.iloc[-1]),
            textcoords="offset points",
            xytext=(9, offset),
            fontsize=9,
            color=INK,
        )
    right.set_ylim(-0.05, 0.62)
    right.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    right.set_ylabel("Fraction of DAG discovery runs", color=INK_MUTED, fontsize=9)
    right.set_title(
        "Sample size fixes two failure modes, not the third",
        color=INK,
        fontsize=11,
        loc="left",
        pad=10,
    )
    legend = right.legend(fontsize=8.5, frameon=False, loc="upper left", labelcolor=INK)
    for text in legend.get_texts():
        text.set_color(INK)

    figure.savefig(destination, dpi=220, facecolor=SURFACE)


def main() -> None:
    table = load()
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    destination = RESULTS / "sample_size_curve.png"
    render(table, destination)
    table.to_csv(RESULTS / "sample_size_curve.csv", index=False)
    print(f"\nwrote {destination}")


if __name__ == "__main__":
    main()
