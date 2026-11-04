# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Human-readable benchmark output contracts."""

import json
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from benchmarks import commands


def _app() -> typer.Typer:
    app = typer.Typer()
    commands.register_commands(app)
    return app


def test_configured_keeps_long_paths_intact(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("COLUMNS", "60")
    output = tmp_path / ("output-" + "x" * 90)
    cache = tmp_path / ("cache-" + "y" * 90)
    monkeypatch.setattr(commands.submission_store, "configure", lambda *_: (output, cache))

    result = CliRunner().invoke(
        _app(), ["benchmark", "configure", "--output-root", str(output), "--cache-root", str(cache)]
    )

    assert result.exit_code == 0, result.output
    assert str(output) in result.stdout
    assert str(cache) in result.stdout
    assert "Next:" not in result.output  # optional guidance is terminal-only


def test_evaluation_result_shows_scores_and_incomplete_trials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "summary.json"
    path.write_text(
        json.dumps(
            {
                "experiment": "exp_fixture",
                "agent": "baseline",
                "split": "validation",
                "job_name": "baseline-validation",
                "expected_trials": 3,
                "observed_trials": 2,
                "missing_trials": 1,
                "harness_error_count": 1,
                "harness_errors": [{"task_id": "task-b", "error": "timed out"}],
                "aggregate_metrics": {"accuracy": 0.5},
                "tokens": {"input_tokens": 10, "output_tokens": 3, "cache_tokens": 0},
                "token_coverage": {"input_tokens": 2},
                "elapsed_seconds": 12.5,
            }
        ),
        encoding="utf-8",
    )

    async def evaluate(*_: object, **__: object) -> Path:
        return path

    monkeypatch.setattr(commands.manage, "evaluate", evaluate)
    result = CliRunner().invoke(
        _app(), ["benchmark", "evaluate", "baseline", "--split", "validation", "--experiment", "exp_fixture"]
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[0] == str(path)
    for expected in (
        "exp_fixture",
        "baseline",
        "validation",
        "2/3",
        "12.5s",
        "accuracy",
        "0.5",
        "Warning:",
        "1 expected trial",
        "task-b",
        "timed out",
    ):
        assert expected in result.stderr


def test_publication_is_not_a_benchmark_command() -> None:
    result = CliRunner().invoke(_app(), ["benchmark", "publish", "exp_fixture"])
    assert result.exit_code == 2
    assert "No such command" in result.output


def test_evaluations_warn_about_failed_and_pending_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {
            "iteration": 0,
            "evaluation": "baseline-validation",
            "candidate": "baseline",
            "state": "running",
            "completed": 10,
            "total": 15,
            "errors": 1,
            "reward": None,
            "tasks": [
                {"task_id": "a", "state": "completed", "completed": 5, "total": 5, "errors": 0, "reward": 1.0},
                {"task_id": "b", "state": "failed", "completed": 5, "total": 5, "errors": 1, "reward": 0.8},
                {"task_id": "c", "state": "pending", "completed": 0, "total": 5, "errors": 0, "reward": None},
            ],
        }
    ]
    monkeypatch.setattr(commands.overview, "evaluations", lambda _: rows)

    result = CliRunner().invoke(_app(), ["benchmark", "evaluations", "exp_fixture", "--tasks"])

    assert result.exit_code == 0, result.output
    for expected in (
        "baseline-validation",
        "Tasks",
        "Trials",
        "10/15",
        "5/5",
        "failed",
        "pending",
        "1 harness errors and 5 pending",
        "Warning:",
    ):
        assert expected in result.output
