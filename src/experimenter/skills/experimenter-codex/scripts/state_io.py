#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Secret-safe JSON helpers for an Experimenter Codex run.

This asset intentionally uses only the standard library: it runs inside the
sandbox, which has no package index. It records the harness's evaluation results
as reward channels in the JSON shape of the Experimenter's entities.

    state_io.py --candidate candidates/<label>.json --channel <channel> --evaluation-result <result_path>
        records a finished evaluation
    state_io.py --candidate candidates/<label>.json --channel <channel> --failed <error type>
        records an evaluation that failed after its retry as an empty result carrying
        ``metadata.infrastructure_error``, as the standard loop's ``_evaluate_agent`` does;
        refused for the baseline, whose failed evaluation ends the run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def atomic_write_json(path: Path, value: object) -> None:
    """Write JSON atomically so a stopped run remains resumable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _evaluation_metadata(evaluation: dict[str, Any]) -> dict[str, Any]:
    """Error-aware views (trial counts, reward including/excluding errors) as every evaluator attaches them."""
    metadata = evaluation.get("metadata")
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValueError("Evaluation result metadata must be an object")
    return {key: metadata[key] for key in ("trial_counts", "reward_metrics") if key in metadata}


def reward_record_from_evaluation(evaluation: dict[str, Any]) -> dict[str, Any]:
    """Adapt the harness's ``EvaluationResult`` JSON to a ``RewardRecord``.

    The harness already returns entity-shaped trials (with their trace references), so
    they are kept verbatim; only the aggregate and the error-aware metadata are mapped.
    """
    metrics = evaluation.get("aggregate_metrics")
    trials = evaluation.get("trials")
    if not isinstance(metrics, dict) or not isinstance(trials, list):
        raise ValueError("Evaluation result must contain object aggregate_metrics and list trials")
    for trial in trials:
        if not isinstance(trial, dict) or not isinstance(trial.get("task_id"), str):
            raise ValueError("Evaluation result trial must be an object with a task_id")
    return {
        "metrics": {name: float(value) for name, value in metrics.items() if isinstance(value, (int, float))},
        "summary": None,
        "trials": trials,
        "metadata": {"eval_path": "experimenter-codex-harness", **_evaluation_metadata(evaluation)},
    }


def failed_reward_record(error_type: str) -> dict[str, Any]:
    """The ``RewardRecord`` of an evaluation that gave up: no metrics, no trials, the error's type."""
    if not error_type.strip():
        raise ValueError("a failed evaluation needs its error type")
    return {"metrics": {}, "summary": None, "trials": [], "metadata": {"infrastructure_error": error_type.strip()}}


def write_reward(
    candidate_path: Path,
    evaluation_result: Path | None,
    *,
    channel: str,
    replace: bool = False,
    failed: str | None = None,
) -> None:
    """Add exactly one reward channel to a candidate, refusing overwrite.

    ``replace`` is for batch mode only: there the loop re-evaluates every survivor on each
    round's train batch and records the new result over the last round's, so only the
    ``train`` channel may be replaced. ``failed`` records a failed evaluation in place of
    ``evaluation_result``.
    """
    if (evaluation_result is None) == (failed is None):
        raise ValueError("record either an evaluation result or a failed evaluation")
    if replace and channel != "train":
        raise ValueError("only the train channel is replaced, by a round's train batch")
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if (
        not isinstance(candidate, dict)
        or not isinstance(candidate.get("run_id"), str)
        or not isinstance(candidate.get("label"), str)
    ):
        raise ValueError(f"Invalid candidate record: {candidate_path}")
    rewards = candidate.setdefault("rewards", {})
    if not isinstance(rewards, dict):
        raise ValueError(f"Candidate rewards must be an object: {candidate_path}")
    if channel in rewards and not replace:
        raise ValueError(f"Reward channel already exists and may not be overwritten: {channel}")
    if failed is not None:
        if candidate.get("ancestor") is None:
            raise ValueError("the baseline's evaluation may not fail: stop the run and rerun it to resume")
        rewards[channel] = failed_reward_record(failed)
    else:
        assert evaluation_result is not None
        raw_result = json.loads(evaluation_result.read_text(encoding="utf-8"))
        if not isinstance(raw_result, dict):
            raise ValueError(f"Evaluation result must be an object: {evaluation_result}")
        rewards[channel] = reward_record_from_evaluation(raw_result)
    atomic_write_json(candidate_path, candidate)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    outcome = parser.add_mutually_exclusive_group(required=True)
    outcome.add_argument(
        "--evaluation-result",
        type=Path,
        help="the `result.result_path` the harness's `wait` tool returned for this evaluation",
    )
    outcome.add_argument(
        "--failed",
        metavar="ERROR_TYPE",
        help="the evaluation failed after its retry: record an empty result with this error type (not the baseline)",
    )
    parser.add_argument("--channel", choices=("train", "validation"), required=True)
    parser.add_argument(
        "--replace", action="store_true", help="batch mode only: replace the train channel with this round's batch"
    )
    arguments = parser.parse_args()
    write_reward(
        arguments.candidate,
        arguments.evaluation_result,
        channel=arguments.channel,
        replace=arguments.replace,
        failed=arguments.failed,
    )


if __name__ == "__main__":
    main()
