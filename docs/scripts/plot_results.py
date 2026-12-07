# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""Regenerate the README plot: uv run docs/scripts/plot_results.py."""

import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    """Plot the dashboard's held-out test results and paired baselines."""
    data = json.loads(subprocess.check_output(["node", ROOT / "docs/scripts/dashboard_plot_data.cjs"], text=True))
    plt.rcParams.update({"font.size": 10, "svg.hashsalt": "experimenter-results"})
    figure, axis = plt.subplots(figsize=(13, 7))
    colors = {"Codex": "#3076AD", "AutoSaddler": "#9A5B9D", "Experimentalist": "#568C00"}
    names = {"dabstep": "DABstep", "tau-banking": "Tau Banking", "gaia2": "GAIA2"}
    baseline_color = "#87929C"
    row = 0
    for benchmark in data:
        axis.text(
            -0.32,
            row,
            names[benchmark["benchmark"]],
            transform=axis.get_yaxis_transform(),
            fontsize=13,
            weight="bold",
            va="center",
        )
        row += 1
        for result in benchmark["series"]:
            baseline = result["baseline"] * 100
            final = result["score"] * 100
            color = colors[result["label"]]
            axis.plot([baseline, final], [row, row], color=color, linewidth=2, zorder=2)
            for value, stats, point_color in (
                (baseline, result["baselineStats"], baseline_color),
                (final, result["resultStats"], color),
            ):
                if stats:
                    axis.errorbar(value, row, xerr=stats["sd"] * 100, color=point_color, capsize=3, zorder=3)
                axis.scatter(value, row, color=point_color, s=42, zorder=4)
            axis.text(-0.30, row, result["label"], transform=axis.get_yaxis_transform(), va="center")
            axis.text(1.03, row, f"{baseline:.2f}% → {final:.2f}%", transform=axis.get_yaxis_transform(), va="center")
            axis.text(
                1.34,
                row,
                f"{result['delta']:+.2f} pp",
                transform=axis.get_yaxis_transform(),
                color=color,
                weight="bold",
                va="center",
            )
            axis.text(1.52, row, f"n={result['n']}", transform=axis.get_yaxis_transform(), va="center", color="#46515B")
            row += 1
        row += 0.5
    axis.set_xlim(0, 100)
    axis.set_ylim(row - 0.5, -1)
    axis.set_xticks(range(0, 101, 20), [f"{value}%" for value in range(0, 101, 20)])
    axis.set_xlabel("Held-out test score")
    axis.set_yticks([])
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=0.2)
    axis.spines[["top", "left", "right"]].set_visible(False)
    axis.tick_params(axis="x", length=0, pad=7)
    figure.legend(
        handles=[
            Line2D([], [], color=baseline_color, marker="o", linestyle="none", label="Measured baseline"),
            Line2D([], [], color="#568C00", marker="o", linestyle="none", label="Result"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=2,
        frameon=False,
    )
    figure.text(
        0.5,
        0.015,
        "Equal weight per run; whiskers show ±1 sample SD across runs when available. pp = percentage points.",
        ha="center",
        fontsize=9,
        color="#46515B",
    )
    figure.subplots_adjust(left=0.22, right=0.70, top=0.94, bottom=0.18)
    path = ROOT / "docs/assets/optimization-results.svg"
    figure.savefig(path, metadata={"Date": None}, facecolor="white")
    plt.close(figure)
    header = (
        "<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->\n"
        "<!-- SPDX-License-Identifier: Apache-2.0 -->\n"
    )
    svg = path.read_text().replace("<svg ", header + "<svg ", 1)
    path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n")


if __name__ == "__main__":
    main()
