# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Docker-backed outcome coverage for trusted native Harbor orchestration."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from experimenter.entities import DatasetRef, EvaluationResult
from experimenter.experimenter.components.evaluator.factory import (
    DatasetFactory,
    EvaluatorFactory,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.integration,
    pytest.mark.timeout(300),
    pytest.mark.xdist_group("harbor-evaluator-parity"),
]

_FIXTURE_ROOT = Path(__file__).parents[1] / "fixtures" / "harbor_evaluator_parity"


def _require_docker() -> None:
    """Skip locally, but fail CI, when the real Harbor runtime is unavailable."""
    try:
        completed = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        reason = f"Docker is unavailable for the real Harbor evaluator parity test: {exc}"
    else:
        if completed.returncode == 0:
            return
        reason = "Docker is unavailable for the real Harbor evaluator parity test"
        if completed.stderr.strip():
            reason = f"{reason}: {completed.stderr.strip()}"

    if os.environ.get("CI"):
        pytest.fail(reason)
    pytest.skip(reason)


def _assert_golden_outcomes(result: EvaluationResult) -> None:
    """Pin the independently hand-derived optimizer-facing outcome."""
    # Three attempted trials: one correct, one incorrect, and one runtime error.
    # Failed attempts contribute zero instead of shrinking the denominator.
    assert result.aggregate_metrics == {"format_ok": 2 / 3, "reward": 1 / 3}
    expected_tokens = {"n_input_tokens": 7, "n_output_tokens": 3, "n_cache_tokens": 1}

    trials = {trial.task_id: trial for trial in result.trials}
    assert len(result.trials) == len(trials)
    assert set(trials) == {
        "completed-correct-answer",
        "completed-incorrect-answer",
        "debug-agent-runtime-error",
    }
    assert {task_id: trial.metadata for task_id, trial in trials.items()} == {
        task_id: expected_tokens for task_id in trials
    }

    completed_correct = trials["completed-correct-answer"]
    assert completed_correct.status == "completed"
    assert completed_correct.error is None
    assert {name: metric.value for name, metric in completed_correct.metrics.items()} == {
        "format_ok": 1,
        "reward": 1,
    }
    assert completed_correct.trace is not None

    completed_incorrect = trials["completed-incorrect-answer"]
    assert completed_incorrect.status == "completed"
    assert completed_incorrect.error is None
    assert {name: metric.value for name, metric in completed_incorrect.metrics.items()} == {
        "format_ok": 1,
        "reward": 0,
    }
    assert completed_incorrect.trace is not None

    runtime_error = trials["debug-agent-runtime-error"]
    assert runtime_error.status == "failed"
    assert runtime_error.metrics == {}
    assert runtime_error.trace is None
    assert runtime_error.error is not None
    assert runtime_error.error["type"] == "RuntimeError"
    message = runtime_error.error["message"]
    assert isinstance(message, str)
    assert "exit code 127:" in message


async def test_native_harbor_evaluator_preserves_real_runtime_outcomes(
    tmp_path: Path,
) -> None:
    """Native orchestration must expose the independently derived trial semantics."""
    _require_docker()

    dataset_ref = DatasetRef(uri=str(_FIXTURE_ROOT / "dataset" / "validation"))
    dataset = DatasetFactory().build_dataset("harbor-native", dataset_ref)
    evaluator_factory = EvaluatorFactory()

    native_result = await evaluator_factory.build_evaluator(
        "harbor-native",
        {"jobs_dir": Path("jobs"), "n_concurrent_trials": 1, "quiet": True},
        experiment_dir=tmp_path / "native-experiment",
    ).run(_FIXTURE_ROOT / "agent", dataset)
    _assert_golden_outcomes(native_result)
