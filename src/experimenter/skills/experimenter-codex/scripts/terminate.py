#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The deterministic part of the stop check (``src/experimenter/experimenter/components/terminator.py``).

Mirrors ``ConvergenceTerminator.run``: objective reached first; then, before round
``min_rounds_before_stopping``, continue without any other check; then (only with a prior
round analysis) convergence. Convergence is gated on ``min_rounds_before_stopping`` scored
generations and stops when the Pareto front has not moved since the cutoff generation. Only
when the front DID move does the decision need judgment: then ``qualitative_check`` is true
and the terminator role subagent must judge ``prior_analysis`` for a qualitative plateau.
Discarded candidates are left out, as the standard loop's population excludes them.

    terminate.py --run run.json --candidates-dir candidates --round <round_num> \
        [--prior-analysis analysis/round-<N-1>.md]

Prints ``{"stop": bool, "reason": str | null, "stop_reason": str | null, "qualitative_check": bool}``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# Run from this directory, as every skill script is: its siblings are importable there.
from pareto_rank import Objectives, objectives_of, pareto_front, undiscarded  # ty: ignore[unresolved-import]

# EvolutionaryOptimizerConfig.min_rounds_before_stopping's default.
MIN_ROUNDS_BEFORE_STOPPING = 3


def _validation(candidate: dict[str, Any]) -> dict[str, Any]:
    validation = (candidate.get("rewards") or {}).get("validation") or {}
    metrics = validation.get("metrics") if isinstance(validation, dict) else None
    return metrics if isinstance(metrics, dict) else {}


def _satisfied(value: Any, direction: str, target: float) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    return value >= target if direction == "maximize" else value <= target


def decide(
    candidates: list[dict[str, Any]],
    objective_function: list[dict[str, Any]],
    min_rounds_before_stopping: int,
    prior_analysis: str | None,
    round_num: int,
) -> dict[str, Any]:
    candidates = undiscarded(candidates)
    objectives: Objectives = [(str(t["name"]), str(t.get("direction", "maximize"))) for t in objective_function]
    targets = [t for t in objective_function if t.get("target") is not None]
    if targets:
        for candidate in candidates:
            # A live candidate, or the generation-0 baseline even if selection killed it.
            if candidate.get("killed_generation") is not None and int(candidate.get("generation") or 0) != 0:
                continue
            metrics = _validation(candidate)
            if all(
                _satisfied(metrics.get(t["name"]), str(t.get("direction", "maximize")), float(t["target"]))
                for t in targets
            ):
                return {
                    "stop": True,
                    "reason": f"objective reached by {candidate.get('label')}",
                    "stop_reason": "objective_reached",
                    "qualitative_check": False,
                }
    # Round 0 is the baseline, not a completed optimization round: count rounds, not scored generations.
    if round_num < min_rounds_before_stopping:
        return {
            "stop": False,
            "reason": f"round {round_num} is before min_rounds_before_stopping ({min_rounds_before_stopping})",
            "stop_reason": None,
            "qualitative_check": False,
        }
    if prior_analysis is None:
        return {"stop": False, "reason": "no prior round analysis", "stop_reason": None, "qualitative_check": False}

    scored = [candidate for candidate in candidates if _validation(candidate)]
    generations = sorted({int(candidate.get("generation") or 0) for candidate in scored})
    young = {
        "stop": False,
        "reason": f"{len(generations)} scored generation(s), fewer than min_rounds_before_stopping "
        f"({min_rounds_before_stopping})",
        "stop_reason": None,
        "qualitative_check": False,
    }
    if len(generations) < min_rounds_before_stopping:
        return young
    cutoff = generations[-min_rounds_before_stopping]
    scored = [candidate for candidate in scored if objectives_of(candidate, objectives)]
    old = [candidate for candidate in scored if int(candidate.get("generation") or 0) <= cutoff]
    if not scored or not old:
        return {**young, "reason": "no measured candidate at or before the cutoff generation"}
    old_front = {candidate["label"] for candidate in pareto_front(old, objectives)}
    full_front = {candidate["label"] for candidate in pareto_front(scored, objectives)}
    if full_front <= old_front:
        return {
            "stop": True,
            "reason": f"optimization converged (Pareto front stagnated since generation {cutoff})",
            "stop_reason": "converged",
            "qualitative_check": False,
        }
    return {
        "stop": False,
        "reason": f"Pareto front moved since generation {cutoff}; judge the prior analysis for a plateau",
        "stop_reason": None,
        "qualitative_check": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="eval-and-optimize/run.json")
    parser.add_argument("--candidates-dir", type=Path, required=True)
    parser.add_argument("--round", dest="round_num", type=int, required=True, help="the round about to start")
    parser.add_argument("--prior-analysis", type=Path, help="analysis/round-<N-1>.md; omit in round 0")
    arguments = parser.parse_args()
    snapshot = json.loads(arguments.run.read_text(encoding="utf-8")).get("config_snapshot") or {}
    objective_function = snapshot.get("objective_function") or [{"name": "reward", "direction": "maximize"}]
    prior = (
        arguments.prior_analysis.read_text(encoding="utf-8")
        if arguments.prior_analysis is not None and arguments.prior_analysis.is_file()
        else None
    )
    candidates = [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(arguments.candidates_dir.glob("*.json"))
    ]
    # ``is None``, not ``or``: 0 is a valid setting and must stay 0.
    min_rounds = snapshot.get("min_rounds_before_stopping")
    result = decide(
        candidates,
        objective_function,
        MIN_ROUNDS_BEFORE_STOPPING if min_rounds is None else int(min_rounds),
        prior,
        arguments.round_num,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
