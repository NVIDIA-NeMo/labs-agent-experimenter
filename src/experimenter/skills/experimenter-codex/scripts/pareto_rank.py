#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rank persisted Experimentalist candidates using only deterministic arithmetic.

Mirrors the standard loop's Pareto ranking (``src/experimenter/experimenter/components/models.py``) and its
selector's ranking and winner (``src/experimenter/experimenter/components/selector.py``), so both loops rank alike:

    pareto_rank.py --candidates-dir candidates --objective reward:maximize
        front, the full ranking of the live pool (survivor input), missing scores
    pareto_rank.py --candidates-dir candidates --objective reward:maximize --winner \\
        [--regression latency:minimize]
        the run's winner over every measured candidate, killed ones included

Discarded candidates (``discarded: true``) are left out of both, as the standard loop's
``StrategyContext.candidates`` leaves them out of its population.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

Objectives = list[tuple[str, str]]


def _metric(candidate: dict[str, Any], name: str, channel: str = "validation") -> float | None:
    rewards = candidate.get("rewards")
    if not isinstance(rewards, dict):
        return None
    reward = rewards.get(channel)
    metrics = reward.get("metrics") if isinstance(reward, dict) else None
    value = metrics.get(name) if isinstance(metrics, dict) else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def objectives_of(candidate: dict[str, Any], objectives: Objectives, channel: str = "validation") -> dict[str, float]:
    """``pareto_objectives``: maximize-normalized values, or {} if any objective is missing."""
    projected: dict[str, float] = {}
    for name, direction in objectives:
        value = _metric(candidate, name, channel)
        if value is None:
            return {}
        projected[name] = value if direction == "maximize" else -value
    return projected


def _dominates(left: dict[str, float], right: dict[str, float]) -> bool:
    """``_dominates``: an empty side is incomparable, never dominated."""
    if not left or not right or left.keys() != right.keys():
        return False
    return all(left[key] >= right[key] for key in left) and any(left[key] > right[key] for key in left)


def pareto_front(
    candidates: list[dict[str, Any]], objectives: Objectives, channel: str = "validation"
) -> list[dict[str, Any]]:
    scores = [objectives_of(candidate, objectives, channel) for candidate in candidates]
    return [
        candidate
        for index, candidate in enumerate(candidates)
        if not any(_dominates(scores[other], scores[index]) for other in range(len(candidates)) if other != index)
    ]


def pareto_sort(candidates: list[dict[str, Any]], objectives: Objectives) -> list[dict[str, Any]]:
    """``pareto_sort``: front 0 first, then front 1, and so on."""
    remaining, ordered = list(candidates), []
    while remaining:
        front = pareto_front(remaining, objectives)
        ordered.extend(front)
        remaining = [candidate for candidate in remaining if not any(candidate is chosen for chosen in front)]
    return ordered


def creation_order(candidate: dict[str, Any]) -> tuple[int, int, str]:
    """``_creation_order``: generation, then the label's numeric suffix (agent-2 before agent-10)."""
    label = str(candidate.get("label", ""))
    _, _, suffix = label.rpartition("-")
    return (int(candidate.get("generation") or 0), int(suffix) if suffix.isdigit() else 0, label)


def undiscarded(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The population without discarded (rolled-back) candidates."""
    return [candidate for candidate in candidates if not candidate.get("discarded", False)]


def rank(candidates: list[dict[str, Any]], objectives: Objectives) -> dict[str, Any]:
    """Return the measured Pareto front, the ranking of the live pool, and missing scores."""
    candidates = undiscarded(candidates)
    missing: dict[str, list[str]] = {}
    measured: list[dict[str, Any]] = []
    for candidate in candidates:
        label = candidate.get("label")
        if not isinstance(label, str):
            raise ValueError("Every candidate requires a string label")
        absent = [name for name, _ in objectives if _metric(candidate, name) is None]
        if absent:
            missing[label] = absent
        else:
            measured.append(candidate)
    live = [candidate for candidate in candidates if candidate.get("killed_generation") is None]
    return {
        "pareto_front": sorted(candidate["label"] for candidate in pareto_front(measured, objectives)),
        "ranked_pool": [candidate["label"] for candidate in pareto_sort(live, objectives)],
        "missing_objectives": missing,
    }


def winner(candidates: list[dict[str, Any]], objectives: Objectives, regressions: Objectives) -> str | None:
    """The run's winner over every candidate, killed ones included.

    Measured candidates only; the baseline (generation 0, else the oldest measured) is the
    regression reference; regressing candidates are dropped unless that drops all; the
    primary Pareto front is grouped by equal objective scores. Within each group,
    trajectory aggregate precedes train objectives. A stage is skipped if any tied
    candidate lacks its measurements. Remaining ties and primary tradeoffs go to
    the oldest candidate.
    """
    measured = [candidate for candidate in undiscarded(candidates) if objectives_of(candidate, objectives)]
    if not measured:
        return None
    baseline = next((candidate for candidate in measured if int(candidate.get("generation") or 0) == 0), None)
    reference = baseline if baseline is not None else min(measured, key=creation_order)

    def regresses(candidate: dict[str, Any]) -> bool:
        if candidate is reference:
            return False
        for name, direction in regressions:
            was, now = _metric(reference, name), _metric(candidate, name)
            if was is None or now is None:
                continue
            if (now < was) if direction == "maximize" else (now > was):
                return True
        return False

    kept = [candidate for candidate in measured if not regresses(candidate)]
    front = pareto_front(kept or measured, objectives)
    tied: dict[tuple[tuple[str, float], ...], list[dict[str, Any]]] = {}
    for candidate in front:
        tied.setdefault(tuple(sorted(objectives_of(candidate, objectives).items())), []).append(candidate)
    finalists: list[dict[str, Any]] = []
    for group in tied.values():
        trajectory = [_metric(candidate, "aggregate", "validation-trajectory") for candidate in group]
        if all(value is not None for value in trajectory):
            best = max(value for value in trajectory if value is not None)
            group = [candidate for candidate, value in zip(group, trajectory, strict=True) if value == best]
        if all(objectives_of(candidate, objectives, "train") for candidate in group):
            group = pareto_front(group, objectives, "train")
        finalists.extend(group)
    return str(min(finalists, key=creation_order)["label"])


def _parse(items: list[str] | None, flag: str) -> Objectives:
    parsed: Objectives = []
    for item in items or []:
        name, separator, direction = item.rpartition(":")
        if not separator or not name or direction not in {"maximize", "minimize"}:
            raise ValueError(f"{flag} must be NAME:maximize or NAME:minimize")
        parsed.append((name, direction))
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates-dir", type=Path, required=True)
    parser.add_argument("--objective", action="append", required=True, help="NAME:maximize or NAME:minimize")
    parser.add_argument("--regression", action="append", help="NAME:maximize or NAME:minimize (winner only)")
    parser.add_argument("--winner", action="store_true", help="print the run's winner instead of the ranking")
    arguments = parser.parse_args()
    objectives = _parse(arguments.objective, "--objective")
    candidates = [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(arguments.candidates_dir.glob("*.json"))
    ]
    if arguments.winner:
        result: dict[str, Any] = {
            "winner": winner(candidates, objectives, _parse(arguments.regression, "--regression"))
        }
    else:
        result = rank(candidates, objectives)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
