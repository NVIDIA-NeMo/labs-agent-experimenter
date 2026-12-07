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
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    """Plot the dashboard's held-out test results and paired baselines."""
    data = json.loads(subprocess.check_output(["node", ROOT / "docs/scripts/dashboard_plot_data.cjs"], text=True))
    plt.rcParams.update({"font.size": 10, "svg.hashsalt": "experimenter-stacked"})
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=True)
    colors = {
        "Codex Plain": "#3076AD",
        "AutoSaddler": "#9A5B9D",
        "Experimenter": "#568C00",
        "Experimenter Skill": "#D28732",
    }
    names = {"dabstep": "DABstep", "tau-banking": "Tau Banking", "gaia2": "GAIA2"}
    baseline_color = "#DEE3E8"
    for axis, benchmark in zip(axes, data, strict=True):
        for position, result in enumerate(benchmark["series"]):
            baseline = result["baseline"] * 100
            final = result["score"] * 100
            gain = result["delta"]
            color = colors[result["label"]]
            axis.bar(position, baseline, width=0.62, color=baseline_color)
            axis.bar(position, final - baseline, bottom=baseline, width=0.62, color=color)
            axis.text(position, baseline / 2, f"{baseline:.2f}%", ha="center", va="center", color="#46515B")
            axis.text(position, final + 1.5, f"{final:.2f}%", ha="center", va="bottom", weight="bold")
            axis.text(position, final + 6, f"{gain:+.2f} pp", ha="center", va="bottom", color=color)
            if result["resultStats"]:
                axis.errorbar(position, final, yerr=result["resultStats"]["sd"] * 100, color="#46515B", capsize=3)
            if result["baselineStats"]:
                axis.errorbar(position, baseline, yerr=result["baselineStats"]["sd"] * 100, color="#46515B", capsize=3)
        axis.set_title(names[benchmark["benchmark"]], fontsize=15, pad=16)
        axis.set_xticks(
            range(len(benchmark["series"])), [f"{item['label']}\n(n={item['n']})" for item in benchmark["series"]]
        )
        axis.set_xlim(-0.65, len(benchmark["series"]) - 0.35)
        axis.set_ylim(0, 100)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="x", length=0, pad=9, labelsize=9)
    axes[0].set_ylabel("Held-out test score (%)")
    figure.legend(
        handles=[
            Patch(color=baseline_color, label="Measured baseline"),
            *[Patch(color=color, label=method) for method, color in colors.items()],
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=5,
        frameon=False,
    )
    figure.text(
        0.5,
        0.01,
        "Equal weight per run; bars show ±1 sample SD across runs when available. pp = percentage points.",
        ha="center",
        fontsize=9,
        color="#46515B",
    )
    figure.tight_layout(rect=(0, 0.14, 1, 1))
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
