# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""Regenerate the README plot: uv run docs/scripts/plot_results.py."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
RUNS = {
    "DABstep": {
        "Codex": "dabstep/20261001T153753Z-dabstep-langchain-deepseek-codex-e61ecb92",
        "Experimenter": "dabstep/20261001T085830Z-dabstep-langchain-deepseek-v4-flash-terra-consolidation-fc9b95f9",
    },
    "GAIA2": {
        "Codex": "gaia2/20260922T202821Z-gaia2-nooa-deepseek-v4-flash-autosaddler-coding-agent-codex-d211b5a8",
        "Experimenter": "gaia2/20261001T083213Z-gaia2-nooa-experimenter-deepseek-v4-flash-autosaddler-v1-6c44aece",
    },
    "τ²-bench": {
        "Codex": "tau2-bench/20260915T095221Z-tau2-banking-knowledge-nooa-deepseek-v4-flash-hosted-coding-agent-824960e0",
        "AutoSaddler": "tau2-bench/20260930T210251Z-tau2-banking-knowledge-nooa-deepseek-v4-flash-hosted-autosaddler-26a540a0",
        "Experimenter": "tau2-bench/20260912T105638Z-tau2-banking-knowledge-nooa-deepseek-v4-flash-local-experimenter-0cb90298",
    },
    "DiG-bench": {
        "AutoSaddler": "digbench/20261001T003332Z-digbench-nooa-deepseek-v4-flash-autosaddler-6a8fe38b",
        "Experimenter": "digbench/20260919T001308Z-digbench-nooa-deepseek-v4-flash-hosted-experimenter-c954fe99",
    },
    "DataSpace": {
        "AutoSaddler": "dataspace/20261003T073842Z-dataspace-nooa-qwen3-5-397b-a17b-autosaddler-eaa26f96",
        "Experimenter": "dataspace/20260913T174827Z-dataspace-nooa-experimenter-qwen3-5-397b-a17b-v1-4f2afad7",
    },
}


def main() -> None:
    """Stack improvement above each run's recorded baseline."""
    plt.rcParams.update({"font.size": 11, "svg.hashsalt": "experimenter-stacked"})
    figure, grid = plt.subplots(2, 3, figsize=(14, 9), sharey=True)
    axes = grid.flat
    grid[1, 2].set_visible(False)
    colors = {"Codex": "#3076AD", "AutoSaddler": "#9A5B9D", "Experimenter": "#568C00"}
    baseline_color = "#DEE3E8"
    for axis, (benchmark, runs) in zip(list(axes)[:5], RUNS.items(), strict=True):
        for position, (method, run) in enumerate(runs.items()):
            color = colors[method]
            record = json.loads((ROOT / "experiments/results" / run / "result.json").read_text())
            search = record["optimization"]
            candidates = {candidate["id"]: candidate for candidate in search["candidates"]}
            baseline, final = [
                100 * candidates[search[role]]["evaluations"]["test"]["score"] for role in ("baseline", "winner")
            ]
            gain = final - baseline
            if gain < 0:
                raise ValueError("This stacked plot requires nonnegative improvements.")
            axis.bar(position, baseline, width=0.62, color=baseline_color)
            axis.bar(position, gain, bottom=baseline, width=0.62, color=color)
            axis.text(position, baseline / 2, f"{baseline:.2f}%", ha="center", va="center", color="#46515B")
            axis.text(
                position,
                final + 2,
                f"{final:.2f}%" + ("*" if benchmark == "DataSpace" and method == "AutoSaddler" else ""),
                ha="center",
                va="bottom",
                weight="bold",
            )
            axis.text(position, final + 8, f"+{gain:.2f} pp", ha="center", va="bottom", color=color)
        axis.set_title(benchmark, fontsize=15, pad=16)
        axis.set_xticks(range(len(runs)), list(runs))
        axis.set_xlim(-0.65, len(runs) - 0.35)
        axis.set_ylim(0, 100)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="x", length=0, pad=9)
    for axis in grid[:, 0]:
        axis.set_ylabel("Held-out test score (%)")
    figure.legend(
        handles=[
            Patch(color=baseline_color, label="Measured baseline"),
            *[Patch(color=color, label=f"{method} improvement") for method, color in colors.items()],
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=4,
        frameon=False,
    )
    figure.text(
        0.5,
        0.045,
        "Each bar uses the baseline recorded for that run. Total height = final score; pp = percentage points.",
        ha="center",
        fontsize=10,
        color="#46515B",
    )
    figure.text(
        0.5,
        0.018,
        "* DataSpace AutoSaddler: search ended with an error; validation-selected candidate tested afterward.",
        ha="center",
        fontsize=10,
        color="#46515B",
    )
    figure.tight_layout(rect=(0, 0.13, 1, 1), h_pad=3)
    destination = ROOT / "docs/assets/optimization-results"
    figure.savefig(destination.with_suffix(".svg"), metadata={"Date": None}, facecolor="white")
    plt.close(figure)
    path = destination.with_suffix(".svg")
    header = (
        "<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->\n"
        "<!-- SPDX-License-Identifier: Apache-2.0 -->\n"
    )
    svg = path.read_text().replace("<svg ", header + "<svg ", 1)
    path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n")


if __name__ == "__main__":
    main()
