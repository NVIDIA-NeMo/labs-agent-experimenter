# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Submitted-run overview and artifact boundary tests."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest
from typer.testing import CliRunner

from benchmarks import config, manage, overview, source, submissions
from benchmarks import runner as benchmark_runner
from benchmarks.submissions import SubmissionError


def _codex_snapshot(directory: Path, *, iteration: str = "iteration-0001") -> Path:
    experiment = directory / "output/benchmark/profile/nooa/iterations" / iteration / "experiment"
    live = experiment / "openshell-live"
    (live / "eval-and-optimize").mkdir(parents=True)
    (live / "eval-and-optimize/run.json").write_text(
        json.dumps(
            {
                "strategy": "coding-agent-control",
                "status": "running",
                "progress_completed": 0,
                "progress_total": None,
                "progress_unit": "step",
                "progress_note": None,
            }
        )
    )
    return experiment


def _codex_job(
    experiment: Path, request: str, *, completed: bool = False, trials: int = 22, modified: int = 1, native: bool = True
) -> None:
    root = experiment / "openshell-runtime/host/bridge/jobs" / request
    root.mkdir(parents=True)
    submission = {
        "request_id": request,
        "candidate_label": "agent-1",
        "candidate": {"digest": "source-digest"},
        "envelope": {"tasks": [{"task_id": "task-a"}]},
    }
    path = root / "submission.json"
    path.write_text(json.dumps(submission))
    os.utime(path, (modified, modified))
    if not native:
        return
    job = root / "results" / request
    job.mkdir(parents=True)
    (job / "config.json").write_text(json.dumps({"n_attempts": 25}))
    for number in range(trials):
        trial = job / f"task-a__{number}"
        trial.mkdir()
        (trial / "result.json").write_text(
            json.dumps({"trial_name": trial.name, "finished_at": "2026-10-23T07:00:00Z"})
        )
    if completed:
        (job / "result.json").write_text(json.dumps({"finished_at": "2026-10-23T07:01:00Z"}))


def _codex_control_state(experiment: Path, request: str, status: str, *, invocation: int = 3) -> None:
    live = experiment / "openshell-live"
    (live / ".coding-agent-evaluation-state.json").write_text(
        json.dumps({"status": status, "split": "validation", "invocation": invocation})
    )
    metadata = live / f"eval-and-optimize/results/agent-1-validation-control-{invocation:04d}/agent-1-validation"
    metadata.mkdir(parents=True)
    (metadata / "metadata.json").write_text(json.dumps({"request_id": request}))


@pytest.fixture
def run_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[str, Path]:
    monkeypatch.setenv("EXPERIMENTER_EXPERIMENTS_DIR", str(tmp_path))
    run_id = "exp_" + "a" * 32
    directory = submissions._directory(run_id)
    directory.mkdir(parents=True)
    submissions._write_record(
        directory,
        {
            "id": run_id,
            "state": "running",
            "profile": "terminal-bench-ii-nooa",
            "created_at": "2026-09-23T00:00:00+00:00",
            "attempts": [{"number": 1, "log": "attempt-1.log", "pid": 123}],
        },
    )
    (directory / "worker.lock").touch()
    (directory / "attempt-1.log").write_text("started\n", encoding="utf-8")
    return run_id, directory


def test_status_reads_progress_winner_and_failed_pairing(run_dir: tuple[str, Path]) -> None:
    run_id, directory = run_dir
    output = directory / "output"
    iteration = output / "terminal-bench-ii@2.1" / "profile" / "nooa" / "iterations" / "iteration-0001"
    experiment = iteration / "experiment" / "openshell-live" / "eval-and-optimize"
    experiment.mkdir(parents=True)
    (experiment / "run.json").write_text(
        json.dumps(
            {
                "progress_completed": 3,
                "progress_total": 15,
                "progress_unit": "round",
                "progress_note": "scoring",
                "winner_agent": "agent-2",
            }
        ),
        encoding="utf-8",
    )
    (output / "index.json").write_text(
        json.dumps({"pairings": [{"status": "running", "profile": "terminal-bench-ii-nooa"}]}), encoding="utf-8"
    )
    result = overview.status(run_id)
    assert result["state"] == "interrupted"
    assert result["phase"] == "scoring"
    assert result["progress"]["completed"] == 3
    assert result["winner"] == "agent-2"
    assert overview.list_runs()[0]["id"] == run_id

    (output / "index.json").write_text(
        json.dumps({"pairings": [{"status": "failed", "error": "test failure"}]}), encoding="utf-8"
    )
    assert overview.status(run_id)["error"] == "test failure"


def test_codex_status_projects_active_native_evaluation_and_revision(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console
    from rich.spinner import Spinner

    from benchmarks.commands import _progress, _watch_candidate, _watch_phase, _watch_render

    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    experiment = _codex_snapshot(directory)
    request = "agent-1-validation-candidate-candidate_02_declarative"
    _codex_job(experiment, request)
    # The periodically synchronized state can still describe an older request.
    _codex_control_state(experiment, "agent-1-validation-candidate-baseline_initial", "running", invocation=1)
    row = overview.status(run_id)
    assert row["phase"] == "codex: evaluating validation"
    assert _watch_phase(row) == "Codex control · evaluating validation"
    assert _progress(row) == "-"
    assert [(item["completed"], item["total"]) for item in row["trial_progress"]] == [(22, 25)]
    assert _watch_candidate(row["trial_progress"][0]) == "candidate_02_declarative · validation"
    console = Console(record=True, width=120)
    console.print(_watch_render(row, Spinner("dots"), 125, 12))
    rendered = console.export_text()
    assert "Codex control · evaluating validation" in rendered
    assert "candidate_02_declarative" in rendered and "22/25 trials finished" in rendered
    assert "Preparing experiment" not in rendered and "0/? step" not in rendered


@pytest.mark.parametrize("native", [False, True], ids=["queued", "finished"])
def test_codex_status_does_not_revive_older_orphaned_jobs(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    experiment = _codex_snapshot(directory)
    old = "agent-1-validation-candidate-cancelled_baseline"
    latest = "agent-1-validation-candidate-baseline_retry"
    _codex_job(experiment, old, modified=1, trials=2)
    _codex_job(experiment, latest, modified=2, native=native, completed=True, trials=25)
    _codex_control_state(experiment, old, "running", invocation=1)
    row = overview.status(run_id)
    assert row["phase"] == ("codex: optimizing between evaluations" if native else "codex: preparing evaluation")
    assert row["trial_progress"] == []
    assert all("cancelled_baseline" not in event["message"] for event in row["recent_activity"])
    if native:
        assert "baseline_retry" in row["recent_activity"][0]["message"]


@pytest.mark.parametrize("state", ["failed", "cancelled"])
@pytest.mark.parametrize("native", [False, True])
def test_codex_status_honors_exact_control_failure_without_native_summary(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, state: str, native: bool
) -> None:
    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    experiment = _codex_snapshot(directory)
    request = "agent-1-validation-candidate-stopped"
    _codex_job(experiment, request, native=native)
    _codex_control_state(experiment, request, state)
    row = overview.status(run_id)
    assert row["phase"] == "codex: optimizing between evaluations"
    assert row["trial_progress"] == []


def test_codex_status_ignores_failure_state_for_an_older_request(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    experiment = _codex_snapshot(directory)
    _codex_job(experiment, "agent-1-validation-candidate-current")
    _codex_control_state(experiment, "agent-1-validation-candidate-older", "cancelled")
    assert overview.status(run_id)["phase"] == "codex: evaluating validation"


@pytest.mark.parametrize("optional", [None, "malformed"])
def test_codex_status_handles_missing_or_malformed_optional_state(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, optional: str | None
) -> None:
    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    experiment = _codex_snapshot(directory)
    if optional:
        (experiment / "openshell-live/.coding-agent-evaluation-state.json").write_text("{")
    row = overview.status(run_id)
    assert row["phase"] == "codex: optimizing between evaluations"
    assert row["trial_progress"] == []


def test_codex_status_binds_jobs_to_the_latest_run_snapshot(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    previous = _codex_snapshot(directory)
    _codex_job(previous, "agent-1-validation-candidate-older_iteration")
    current = _codex_snapshot(directory, iteration="iteration-0002")
    _codex_job(current, "agent-1-validation-candidate-current_iteration", trials=3)
    row = overview.status(run_id)
    assert [item["evaluation"] for item in row["trial_progress"]] == ["agent-1-validation-candidate-current_iteration"]


def test_codex_status_identifies_final_automatic_verification(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    experiment = _codex_snapshot(directory)
    _codex_job(experiment, "agent-1-train-control-final")
    row = overview.status(run_id)
    assert row["phase"] == "codex: final verification on train"


def test_codex_status_does_not_infer_baseline_from_a_stale_pending_record(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    experiment = _codex_snapshot(directory)
    request = "agent-1-validation-candidate-retry"
    _codex_job(experiment, request)
    (experiment / "openshell-live/coding-agent-baseline.json").write_text(
        json.dumps(
            {
                "status": "pending",
                "source_digest": "source-digest",
                "envelope": {"tasks": [{"task_id": "task-a"}]},
            }
        )
    )
    row = overview.status(run_id)
    assert row["phase"] == "codex: evaluating validation"
    assert row["trial_progress"][0]["display_name"] == "retry"


@pytest.mark.parametrize(
    "state",
    [
        {"invocation": 3, "split": [], "status": "cancelled"},
        {"invocation": 3, "split": {}, "status": "cancelled"},
        {"invocation": 3, "split": "validation", "status": []},
        {"invocation": 3, "split": "validation", "status": {}},
        {"invocation": True, "split": "validation", "status": "cancelled"},
    ],
)
def test_codex_status_ignores_malformed_control_state_fields(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, state: dict[str, Any]
) -> None:
    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    experiment = _codex_snapshot(directory)
    request = "agent-1-validation-candidate-current"
    _codex_job(experiment, request)
    _codex_control_state(experiment, request, "cancelled")
    (experiment / "openshell-live/.coding-agent-evaluation-state.json").write_text(json.dumps(state))
    assert overview.status(run_id)["phase"] == "codex: evaluating validation"


def test_codex_status_does_not_read_control_state_outside_output(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    experiment = _codex_snapshot(directory)
    request = "agent-1-validation-candidate-current"
    _codex_job(experiment, request)
    _codex_control_state(experiment, request, "cancelled")
    path = experiment / "openshell-live/.coding-agent-evaluation-state.json"
    outside = tmp_path / "outside-state.json"
    path.rename(outside)
    path.symlink_to(outside)
    assert overview.status(run_id)["phase"] == "codex: evaluating validation"


@pytest.mark.parametrize("heldout", [False, True])
def test_codex_status_preserves_completed_run_and_heldout_phase_precedence(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, heldout: bool
) -> None:
    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    experiment = _codex_snapshot(directory)
    checkpoint = experiment / "openshell-live/eval-and-optimize/run.json"
    run = json.loads(checkpoint.read_text())
    run["status"] = "completed"
    run["winner_agent"] = "agent-1"
    checkpoint.write_text(json.dumps(run))
    if heldout:
        job = experiment.parent / "baseline/heldout-results/heldout-baseline"
        job.mkdir(parents=True)
        (job / "config.json").write_text(json.dumps({"datasets": [{"task_names": ["task-a"]}]}))
    row = overview.status(run_id)
    assert row["phase"] == ("final evaluation" if heldout else "preparing final evaluation")


@pytest.mark.parametrize("state", ["failed", "cancelled", "interrupted"])
def test_codex_status_preserves_terminal_submission_state(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    from benchmarks.commands import _watch_phase

    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: state != "interrupted")
    if state != "interrupted":
        record = submissions._record(directory)
        record["state"] = state
        submissions._write_record(directory, record)
    experiment = _codex_snapshot(directory)
    _codex_job(experiment, "agent-1-validation-candidate-unfinished")
    row = overview.status(run_id)
    assert row["state"] == row["phase"] == state
    assert row["trial_progress"] == []
    assert _watch_phase(row) == state.capitalize()


def test_cancel_marker_distinguishes_interrupted_from_cancelled(run_dir: tuple[str, Path]) -> None:
    run_id, directory = run_dir
    assert overview.status(run_id)["state"] == "interrupted"
    (directory / "cancel.requested").touch()
    assert overview.status(run_id)["state"] == "cancelled"


def test_status_counts_repeated_live_trials_and_errors(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    job = (
        directory
        / "output/benchmark/profile/nooa/iterations/iteration-0001/experiment/openshell-runtime/host/bridge/jobs/agent-0-validation"
    )
    job.mkdir(parents=True)
    (job / "submission.json").write_text(
        json.dumps(
            {
                "request_id": "agent-0-validation",
                "candidate_label": "agent-0",
                "envelope": {"tasks": [{"task_id": "task-a"}, {"task_id": "task-b"}]},
            }
        )
    )
    results = job / "results/agent-0-validation"
    results.mkdir(parents=True)
    (results / "config.json").write_text(json.dumps({"n_attempts": 5}))
    for trial, finished, error in (
        ("task-a__one", True, False),
        ("task-a__two", True, True),
        ("task-b__one", False, False),
        ("unknown__one", True, False),
    ):
        trial_dir = results / trial
        trial_dir.mkdir()
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "trial_name": trial,
                    "finished_at": "2026-10-15T14:00:00Z" if finished else None,
                    "exception_info": {"exception_type": "RuntimeError"} if error else None,
                }
            )
        )
    (results / "partial__one").mkdir()
    (results / "partial__one/result.json").write_text('{"trial_name":')
    progress = overview.status(run_id)["trial_progress"]
    assert [
        {key: item[key] for key in ("evaluation", "candidate", "completed", "total", "errors", "state")}
        for item in progress
    ] == [
        {
            "evaluation": "agent-0-validation",
            "candidate": "agent-0",
            "completed": 2,
            "total": 10,
            "errors": 1,
            "state": "running",
        }
    ]
    (results / "result.json").write_text(json.dumps({"finished_at": "2026-10-15T14:01:00Z"}))
    finished = overview.status(run_id)
    assert finished["trial_progress"][0]["state"] == "completed"
    assert finished["trial_progress"][0]["completed"] == 2
    assert finished["recent_activity"][0]["kind"] == "error"


def test_watch_terminal_layout_is_compact() -> None:
    from rich.console import Console
    from rich.spinner import Spinner

    from benchmarks.commands import _watch_render

    console = Console(record=True, width=100)
    row = {
        "id": "exp_example",
        "state": "running",
        "phase": "baseline",
        "progress": {"completed": 0, "total": 3, "unit": "round"},
        "trial_progress": [{"evaluation": "agent-0-validation", "completed": 4, "total": 15, "errors": 1}],
    }
    console.print(_watch_render(row, Spinner("dots"), 125, 12))
    rendered = console.export_text()
    assert rendered.splitlines()[0] == "Experiment: exp_example"
    assert "Baseline · evaluating agent-0 on validation" in rendered
    assert "4/15 trials finished" in rendered
    assert "Elapsed 2m 05s" in rendered
    assert "last progress change 12s ago" in rendered
    assert "Ctrl+C to stop watching" in rendered
    assert "Artifacts" not in rendered
    assert len(rendered.splitlines()) <= 8


@pytest.mark.parametrize("attempts", [1, 5])
def test_final_test_comparison_reads_host_trials(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, attempts: int
) -> None:
    from rich.console import Console
    from rich.spinner import Spinner

    from benchmarks.commands import _watch_render

    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    iteration = directory / "output/benchmark/profile/nooa/iterations/iteration-0001"
    checkpoint = iteration / "experiment/eval-and-optimize"
    checkpoint.mkdir(parents=True)
    (checkpoint / "run.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "winner_agent": "agent-17",
                "progress_note": "evaluating candidates",
                "progress_completed": 10,
                "progress_total": 10,
                "progress_unit": "round",
            }
        )
    )
    (iteration / "optimizer.json").write_text(json.dumps({"winner_label": "agent-17"}))
    for role, count in (("baseline", 2 * attempts), ("winner", attempts + (attempts > 1))):
        job = iteration / role / "heldout-results" / f"heldout-{role}"
        job.mkdir(parents=True)
        config = {"datasets": [{"task_names": ["task-a", "task-b"]}]}
        if attempts != 1:
            config["n_attempts"] = attempts
        (job / "config.json").write_text(json.dumps(config))
        for number in range(count):
            trial = f"{'task-a' if number < attempts else 'task-b'}__{number}"
            (job / trial).mkdir()
            (job / trial / "result.json").write_text(
                json.dumps(
                    {
                        "trial_name": trial,
                        "finished_at": "2026-10-15T14:00:00Z",
                        "verifier_result": {"rewards": {"reward": float(number % 2)}},
                    }
                )
            )
        if role == "baseline":
            (job / "result.json").write_text(json.dumps({"finished_at": "2026-10-15T14:01:00Z"}))
    before = {path: path.read_bytes() for path in iteration.rglob("*") if path.is_file()}
    row = overview.status(run_id)
    assert row["phase"] == "final evaluation"
    assert row["winner"] == "agent-17"
    assert {item["role"]: (item["candidate"], item["completed"], item["total"]) for item in row["trial_progress"]} == {
        "baseline": ("agent-0", 2 * attempts, 2 * attempts),
        "winner": ("agent-17", attempts + (attempts > 1), 2 * attempts),
    }
    assert row["recent_activity"][0]["kind"] == "completed"
    console = Console(record=True, width=110)
    console.print(_watch_render(row, Spinner("dots"), 125, 12))
    output = console.export_text()
    assert "Final evaluation · comparing baseline and agent-17 on test" in output
    assert "Baseline agent-0" in output and "Winner agent-17" in output
    assert f"{2 * attempts}/{2 * attempts} trials finished" in output
    assert f"{attempts + (attempts > 1)}/{2 * attempts} trials finished" in output
    assert "Recent activity" in output
    assert "Harness errors: 0" in output
    evaluations = {item["evaluation"]: item for item in overview.evaluations(run_id)}
    baseline = evaluations["heldout-baseline"]
    winner = evaluations["heldout-winner"]
    assert (baseline["candidate"], baseline["completed"], baseline["total"], baseline["reward"]) == (
        "agent-0",
        2 * attempts,
        2 * attempts,
        0.5,
    )
    assert (winner["candidate"], winner["completed"], winner["total"], winner["reward"]) == (
        "agent-17",
        attempts + (attempts > 1),
        2 * attempts,
        None,
    )
    assert baseline["iteration"] == winner["iteration"] == "iteration-0001"
    assert [task["completed"] for task in winner["tasks"]] == [attempts, int(attempts > 1)]
    assert before == {path: path.read_bytes() for path in iteration.rglob("*") if path.is_file()}


@pytest.mark.parametrize("phase", ["evaluating candidates", "round 5: evaluating candidates on validation"])
def test_watch_round_and_parallel_candidate_rows(phase: str) -> None:
    from rich.console import Console
    from rich.spinner import Spinner

    from benchmarks.commands import _watch_render

    row = {
        "id": "exp_parallel",
        "state": "running",
        "phase": phase,
        "progress": {"completed": 5, "total": 10, "unit": "round"},
        "trial_progress": [
            {
                "evaluation": f"agent-{number}-validation",
                "candidate": f"agent-{number}",
                "split": "validation",
                "completed": count,
                "total": 15,
                "errors": 0,
            }
            for number, count in ((9, 10), (10, 6))
        ],
        "recent_activity": [
            {"id": str(number), "message": f"Round {number} complete", "kind": "completed"} for number in range(5)
        ],
    }
    console = Console(record=True, width=110)
    console.print(_watch_render(row, Spinner("dots"), 125, 12))
    output = console.export_text()
    assert "Round 5 of at most 10 · evaluating candidates on validation" in output
    assert "agent-9 · validation" in output and "agent-10 · validation" in output
    assert "10/15 trials finished" in output and "6/15 trials finished" in output
    assert "Round 0 complete" not in output
    assert "Round 4 complete" in output


def test_watch_phase_history_is_bounded_and_deduplicated(monkeypatch: pytest.MonkeyPatch) -> None:
    import typer

    from benchmarks import commands

    app = typer.Typer()
    commands.register_commands(app)
    phases = [
        "preparing",
        "baseline",
        "round 1: analyzing results",
        "round 1: proposing improvements",
        "round 1: building candidates",
        "evaluating candidates",
    ]
    rows = [
        {
            "id": "exp_history",
            "state": "running",
            "phase": phase,
            "progress": {"completed": 1, "total": 3, "unit": "round"},
        }
        for phase in phases
    ]
    rows.append({**rows[-1], "state": "completed"})
    snapshots = iter(rows)
    rendered = []
    monkeypatch.setattr(commands.overview, "status", lambda _: next(snapshots))
    monkeypatch.setattr(commands.time, "sleep", lambda _: None)

    class Live:
        def __init__(self, **kwargs: object) -> None:
            pass

        def __enter__(self) -> "Live":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def update(self, value: object) -> None:
            rendered.append(value)

    monkeypatch.setattr(commands, "Live", Live)
    original = commands._watch_render

    def render(row: dict[str, Any], *args: Any) -> object:
        rendered.append(row)
        return original(row, *args)

    monkeypatch.setattr(commands, "_watch_render", render)
    from experimenter.presentation import Output

    monkeypatch.setattr(Output, "interactive", lambda self, **kwargs: True)
    result = CliRunner().invoke(app, ["benchmark", "watch", "exp_history"])
    assert result.exit_code == 0, result.output
    snapshots = [item for item in rendered if isinstance(item, dict)]
    assert len(snapshots[-1]["recent_activity"]) == 4
    messages = [event["message"] for event in snapshots[-1]["recent_activity"]]
    assert "Preparing experiment" not in messages
    assert "Round 1 of at most 3 · building candidates" in messages


@pytest.mark.parametrize("state,exit_code", [("completed", 0), ("failed", 1), ("cancelled", 1), ("interrupted", 1)])
def test_watch_prints_compact_progress_and_heartbeat(
    monkeypatch: pytest.MonkeyPatch, state: str, exit_code: int
) -> None:
    import typer

    from benchmarks import commands

    app = typer.Typer()
    commands.register_commands(app)
    running = {
        "id": "exp_test",
        "state": "running",
        "phase": "baseline",
        "progress": {"completed": 0, "total": 3, "unit": "round"},
        "trial_progress": [{"evaluation": "agent-0-validation", "completed": 2, "total": 15, "errors": 1}],
    }
    terminal = {**running, "state": state, "error": "Example failure" if state == "failed" else None}
    rows = iter([running, running, terminal])
    monkeypatch.setattr(commands.overview, "status", lambda _: next(rows))
    clock = iter([0.0, 0.0, 31.0, 32.0])
    monkeypatch.setattr(commands.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(commands.time, "sleep", lambda _: None)
    result = CliRunner().invoke(app, ["benchmark", "watch", "exp_test"])
    assert result.exit_code == exit_code, result.output
    assert result.output.count("2/15 trials finished") == 3
    assert "Baseline | evaluating agent-0 on validation" in result.stderr
    assert "Overall: 0/3 round" in result.output
    assert "last progress change 31s ago" in result.output
    assert "1 harness errors" in result.output
    assert "Benchmark submission" not in result.output
    assert "Artifacts" not in result.output
    assert "Next:" not in result.output
    assert f"Run exp_test  {state.upper()}" in result.stdout
    if state == "failed":
        assert "Example failure" in result.stderr


def test_artifact_listing_and_download_are_confined_to_run(run_dir: tuple[str, Path], tmp_path: Path) -> None:
    run_id, directory = run_dir
    trace = directory / "output" / "trace.jsonl"
    trace.parent.mkdir()
    trace.write_text("trace\n", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    (directory / "output" / "escape.txt").symlink_to(outside)

    assert overview.artifacts(run_id) == ["attempt-1.log", "output/trace.jsonl"]
    assert overview.artifacts(run_id, prefix="output/") == ["output/trace.jsonl"]
    destination = tmp_path / "copied.jsonl"
    assert overview.download(run_id, "output/trace.jsonl", destination) == destination
    assert destination.read_text() == "trace\n"
    with pytest.raises(submissions.SubmissionError):
        overview.download(run_id, "output/escape.txt", tmp_path / "escape-copy")
    with pytest.raises(submissions.SubmissionError):
        overview.download(run_id, "../secret.txt", tmp_path / "traversal-copy")
    with pytest.raises(submissions.SubmissionError, match="already exists"):
        overview.download(run_id, "output/trace.jsonl", destination)


def test_cli_lists_and_inspects_submitted_run(run_dir: tuple[str, Path]) -> None:
    from experimenter import cli

    run_id, _ = run_dir
    runner = CliRunner()
    app = cli.ExperimenterCLI().get_cli()
    listed = runner.invoke(app, ["benchmark", "list"])
    assert listed.exit_code == 0
    assert run_id in listed.output
    inspected = runner.invoke(app, ["benchmark", "status", run_id])
    assert inspected.exit_code == 0
    assert "interrupted" in inspected.output
    artifacts = runner.invoke(app, ["benchmark", "artifacts", run_id])
    assert artifacts.exit_code == 0
    assert "attempt-1.log" in artifacts.output
    watched = runner.invoke(app, ["benchmark", "watch", run_id])
    assert watched.exit_code == 1
    assert "interrupted" in watched.output


def test_active_lock_and_watch_completion(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os

    from experimenter import cli

    run_id, directory = run_dir
    fd = submissions._lock(directory)
    try:
        assert overview.status(run_id)["state"] == "running"
        (directory / "cancel.requested").touch()
        assert overview.status(run_id)["state"] == "cancelling"
    finally:
        os.close(fd)
    (directory / "cancel.requested").unlink()
    record = submissions._record(directory)
    record["state"] = "completed"
    submissions._write_record(directory, record)
    monkeypatch.chdir(tmp_path)
    watched = CliRunner().invoke(cli.ExperimenterCLI().get_cli(), ["benchmark", "watch", run_id])
    assert watched.exit_code == 0
    assert "completed" in watched.output


def test_benchmark_entrypoint_lists_runs(run_dir: tuple[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    from benchmarks import manage

    run_id, _ = run_dir
    assert manage.main(["list"]) == 0
    assert run_id in capsys.readouterr().out
    assert manage.main(["status", run_id]) == 0
    assert "interrupted" in capsys.readouterr().out


def test_evaluations_show_pending_failures_and_task_rewards(
    run_dir: tuple[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    from experimenter import cli

    run_id, directory = run_dir
    results = (
        directory
        / "output"
        / "terminal-bench-ii@2.1"
        / "profile"
        / "nooa"
        / "iterations"
        / "iteration-0001"
        / "experiment"
        / "openshell-live"
        / "eval-and-optimize"
        / "results"
        / "agent-0-validation"
    )
    results.mkdir(parents=True)
    (results / "metadata.json").write_text(
        json.dumps(
            {
                "candidate_label": "agent-0",
                "envelope": {"tasks": [{"task_id": task} for task in ("task-a", "task-b", "digbench__p-7")]},
            }
        ),
        encoding="utf-8",
    )

    def save_result(task: str, reward: float | None) -> None:
        path = results / "artifacts" / "results" / "request-1" / f"{task}__trial" / "result.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "trial_name": f"{task}__trial",
                    "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
                    "exception_info": None if reward is not None else "crashed",
                }
            ),
            encoding="utf-8",
        )

    save_result("task-a", 1.0)
    save_result("task-b", None)
    row = overview.evaluations(run_id)[0]
    assert (row["state"], row["completed"], row["total"], row["reward"]) == ("running", 2, 3, None)
    assert [task["state"] for task in row["tasks"]] == ["completed", "failed", "pending"]
    assert [task["reward"] for task in row["tasks"]] == [1.0, 0.0, None]

    save_result("digbench__p-7", 1.0)
    row = overview.evaluations(run_id)[0]
    assert (row["state"], row["completed"], row["reward"]) == ("completed", 3, pytest.approx(2 / 3))
    output = CliRunner().invoke(cli.ExperimenterCLI().get_cli(), ["benchmark", "evaluations", run_id, "--tasks"])
    assert output.exit_code == 0, output.output
    assert "agent-0-validation" in output.output
    assert "task-b" in output.output
    assert "failed" in output.output
    assert "0.000" in output.output
    assert "digbench__p-7" in output.output
    assert "1.000" in output.output
    from benchmarks import manage

    assert manage.main(["evaluations", run_id, "--tasks"]) == 0
    assert "agent-0-validation" in capsys.readouterr().out


@pytest.mark.parametrize("count_source", ["runtime", "checkpoint", "job"])
def test_evaluations_keep_all_five_attempts_and_expected_denominator(
    run_dir: tuple[str, Path], count_source: str
) -> None:
    from experimenter import cli

    run_id, directory = run_dir
    iteration = directory / "output/benchmark/profile/nooa/iterations/iteration-0001"
    results = iteration / "experiment/eval-and-optimize/results/agent-0-validation"
    results.mkdir(parents=True)
    request = "agent-0-validation"
    (results / "metadata.json").write_text(
        json.dumps(
            {
                "candidate_label": "agent-0",
                "request_id": request,
                "run_profile": "standard",
                "envelope": {"tasks": [{"task_id": task} for task in ("task-a", "task-b", "task-c")]},
            }
        )
    )
    if count_source == "runtime":
        config = iteration / "experiment/openshell-runtime/host/bridge/runtime-config.json"
        payload = {"standard_attempts": 5}
    elif count_source == "checkpoint":
        config = iteration / "experiment/eval-and-optimize/run.json"
        payload = {"config_snapshot": {"outcome_evaluator_config": {"n_attempts": 5}}}
    else:
        config = results / f"artifacts/results/{request}/config.json"
        payload = {"n_attempts": 5}
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(payload))

    def save(task: str, number: int, *, folder: str | None = None, warmup: bool = False) -> None:
        trial = f"{task}__{number}"
        job = f"{request}-setup-cache" if warmup else request
        path = results / "artifacts/results" / job / (folder or trial) / "result.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "trial_name": trial,
                    "verifier_result": {"rewards": {"reward": 0.0 if task == "task-a" and number == 0 else 1.0}},
                    "finished_at": "2026-10-15T14:00:00Z",
                }
            )
        )

    for task in ("task-a", "task-b", "task-c"):
        for number in range(5 if task != "task-c" else 4):
            save(task, number)
    save("task-a", 0, folder="duplicate-copy")
    save("task-a", 99, warmup=True)
    save("unselected-task", 0)
    partial = results / f"artifacts/results/{request}/task-c__4/result.json"
    partial.parent.mkdir(parents=True)
    partial.write_text('{"trial_name":')
    row = overview.evaluations(run_id)[0]
    assert (row["completed"], row["total"], row["state"], row["reward"]) == (14, 15, "running", None)
    assert row["tasks"][0]["reward"] == pytest.approx(0.8)
    assert row["tasks"][2]["state"] == "running"
    save("task-c", 4)
    row = overview.evaluations(run_id)[0]
    assert (row["completed"], row["total"], row["state"]) == (15, 15, "completed")
    assert row["reward"] == pytest.approx(14 / 15)
    assert [task["completed"] for task in row["tasks"]] == [5, 5, 5]
    output = CliRunner().invoke(cli.ExperimenterCLI().get_cli(), ["benchmark", "evaluations", run_id, "--tasks"])
    assert output.exit_code == 0, output.output
    assert "Trials" in output.output and "15/15" in output.output
    assert "5/5" in output.output and "0.933" in output.output


def test_smoke_attempt_count_does_not_inherit_standard_five_attempts(tmp_path: Path) -> None:
    iteration = tmp_path / "iteration"
    config = iteration / "experiment/openshell-runtime/host/bridge/runtime-config.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"standard_attempts": 5}))
    assert overview._evaluation_attempts(iteration, tmp_path, {"run_profile": "smoke"}) == 1


def test_evaluations_reject_output_symlink(run_dir: tuple[str, Path], tmp_path: Path) -> None:
    run_id, directory = run_dir
    outside = tmp_path / "outside"
    outside.mkdir()
    (directory / "output").symlink_to(outside)
    with pytest.raises(submissions.SubmissionError, match="inside its run directory"):
        overview.evaluations(run_id)


@pytest.mark.parametrize(
    "identity",
    [
        pytest.param("path", id="full-task-path"),
        pytest.param("name", id="namespaced-task-name"),
        pytest.param("plain-name", id="plain-task-name"),
        pytest.param("legacy", id="legacy-trial-name"),
    ],
)
def test_baseline_trial_identity(run_dir: tuple[str, Path], identity: str) -> None:
    run_id, directory = run_dir
    job = directory / "output/benchmark/profile/nooa/baseline/results/baseline-full"
    job.mkdir(parents=True)
    task = "cve-auditor-25-08-cve-2024-10907-0629ae568d4f"
    other_task = "cve-auditor-25-08-cve-2024-10907-different"
    (job / "config.json").write_text(json.dumps({"n_attempts": 2, "datasets": [{"task_names": [task, other_task]}]}))
    for number, selected in enumerate([task, task, "unselected"]):
        trial = f"{selected if identity == 'legacy' else selected[:29]}__{number}"
        result: dict[str, Any] = {
            "trial_name": trial,
            "finished_at": "2026-10-29T10:00:00Z",
            "verifier_result": {"rewards": {"reward": 1.0}},
            "exception_info": {"exception_type": "RuntimeError"} if number == 1 else None,
        }
        if identity == "path":
            result["task_id"] = {"path": f"/datasets/{selected}"}
            result["task_name"] = "namespace/ignored"
        elif identity == "name":
            result["task_id"] = {"path": None}
            result["task_name"] = f"nvidia/{selected}"
        elif identity == "plain-name":
            result["task_id"] = "invalid-reference"
            result["task_name"] = selected
        else:
            result["task_name"] = ""
        path = job / trial / "result.json"
        path.parent.mkdir()
        path.write_text(json.dumps(result))

    before = {path: path.read_bytes() for path in job.rglob("*") if path.is_file()}
    progress = overview.status(run_id)["trial_progress"][0]
    assert (progress["completed"], progress["total"], progress["errors"]) == (2, 4, 1)
    evaluation = overview.evaluations(run_id)[0]
    assert (evaluation["completed"], evaluation["total"], evaluation["errors"]) == (2, 4, 1)
    assert [(item["task_id"], item["completed"]) for item in evaluation["tasks"]] == [(task, 2), (other_task, 0)]
    assert before == {path: path.read_bytes() for path in job.rglob("*") if path.is_file()}


def test_standalone_baseline_shows_live_progress_and_all_attempts(
    run_dir: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from rich.console import Console
    from rich.spinner import Spinner

    from benchmarks.commands import _watch_render
    from experimenter import cli

    run_id, directory = run_dir
    monkeypatch.setattr(overview, "_active", lambda _: True)
    job = directory / "output/benchmark/profile/nooa/baseline/results/baseline-full"
    job.mkdir(parents=True)
    task_ids = ["fix-git", "build-pmars", "build-cython-ext", "large-scale-text-editing", "polyglot-rust-c"]
    # Duplicate split selections must not turn a 25-trial corpus into 40 trials.
    config = {"n_attempts": 5, "datasets": [{"task_names": task_ids}, {"task_names": task_ids[:3]}]}
    (job / "config.json").write_text(json.dumps(config))

    def save(task: str, number: int, *, finished: bool = True) -> None:
        trial = f"{task}__{number}"
        path = job / trial / "result.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "trial_name": trial,
                    "finished_at": "2026-10-15T14:00:00Z" if finished else None,
                    "verifier_result": {"rewards": {"reward": 0.0 if number == 0 else 1.0}},
                    "exception_info": {"exception_type": "RuntimeError"} if task == "fix-git" and number == 0 else None,
                }
            )
        )

    save("fix-git", 0)
    save("fix-git", 1, finished=False)
    save("unselected", 0)
    (job / "partial__0").mkdir()
    (job / "partial__0/result.json").write_text('{"trial_name":')
    # Neither a job nor a trial symlink may expose results outside this run.
    outside = tmp_path / "external-job"
    outside.mkdir()
    (outside / "config.json").write_text(json.dumps(config))
    (job.parent / "external-job").symlink_to(outside, target_is_directory=True)
    outside_trial = tmp_path / "external-trial"
    outside_trial.mkdir()
    (outside_trial / "result.json").write_text(
        json.dumps(
            {
                "trial_name": "fix-git__external",
                "finished_at": "2026-10-15T14:00:00Z",
                "verifier_result": {"rewards": {"reward": 1.0}},
            }
        )
    )
    (job / "external-trial").symlink_to(outside_trial, target_is_directory=True)

    row = overview.status(run_id)
    assert row["phase"] == "baseline-full"
    assert [(item["completed"], item["total"], item["errors"]) for item in row["trial_progress"]] == [(1, 25, 1)]
    console = Console(record=True, width=110)
    console.print(_watch_render(row, Spinner("dots"), 125, 12))
    rendered = console.export_text()
    assert "evaluating agent-0 on all selected tasks" in rendered
    assert "1/25 trials finished" in rendered
    evaluation = overview.evaluations(run_id)[0]
    assert (evaluation["completed"], evaluation["total"], evaluation["reward"]) == (1, 25, None)

    for task in task_ids:
        for number in range(5):
            save(task, number)
    (job / "result.json").write_text(json.dumps({"finished_at": "2026-10-15T14:01:00Z"}))
    before = {path: path.read_bytes() for path in job.rglob("*") if path.is_file()}
    rows = overview.evaluations(run_id)
    assert len(rows) == 1
    evaluation = rows[0]
    assert (evaluation["candidate"], evaluation["completed"], evaluation["total"], evaluation["errors"]) == (
        "agent-0",
        25,
        25,
        1,
    )
    assert evaluation["reward"] == pytest.approx(0.8)
    assert [task["task_id"] for task in evaluation["tasks"]] == task_ids
    assert all(task["completed"] == task["total"] == 5 for task in evaluation["tasks"])
    result = CliRunner().invoke(cli.ExperimenterCLI().get_cli(), ["benchmark", "evaluations", run_id, "--tasks"])
    assert result.exit_code == 0, result.output
    assert "25/25" in result.output and "5/5" in result.output and "0.800" in result.output
    assert overview.status(run_id)["recent_activity"][-1]["kind"] == "error"
    assert before == {path: path.read_bytes() for path in job.rglob("*") if path.is_file()}


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["completed", "running"], ids=["completed-run", "running-run"])
async def test_evaluate_selects_split_and_confines_saved_agent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, state: str, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("VERIFIER_ONLY_SECRET", "host-only-value")
    contract = SimpleNamespace(
        envs_from_host=["VERIFIER_ONLY_SECRET"],
        registry_url="url",
        registry_sha="a" * 40,
        cache_dir=tmp_path / "cache",
        benchmark_name="example@1",
        baselines=["baseline@1"],
        required_benchmark_images=[],
        profile_name="profile",
        iteration=1,
        allowed_hosts=[],
        environment={},
        profile=SimpleNamespace(
            evaluation_attempts=2,
            evaluation_concurrency=3,
            agent_timeout_multiplier=1.0,
            optimizer=SimpleNamespace(outcome_evaluator_config={"trace_dir": "/app/traces"}),
            model_dump=lambda **_kwargs: {"evaluation_attempts": 2},
        ),
    )
    loaded = SimpleNamespace(repository="url", resolved_commit="a" * 40, root=tmp_path)
    benchmark = SimpleNamespace(id="example", reference="example@1")
    baseline = SimpleNamespace(id="baseline", reference="baseline@1")
    snapshot = tmp_path / "benchmark.yaml"
    snapshot.write_text("saved benchmark", encoding="utf-8")
    monkeypatch.setattr(submissions, "_directory", lambda _id: tmp_path)
    monkeypatch.setattr(
        submissions,
        "_record",
        lambda _dir: {"state": state, "config_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest()},
    )
    monkeypatch.setattr(config, "load_experiment_config", lambda _path: contract)
    monkeypatch.setattr(source, "load_registries", lambda *_args: (loaded, tmp_path))
    monkeypatch.setattr(benchmark_runner, "validate_registry_links", lambda *_args: None)
    monkeypatch.setattr(benchmark_runner, "select_benchmarks", lambda *_args: [benchmark])
    monkeypatch.setattr(benchmark_runner, "select_baselines", lambda *_args: [baseline])
    monkeypatch.setattr(benchmark_runner, "validate_required_images", lambda *_args: None)
    monkeypatch.setattr(benchmark_runner, "_dataset_metadata", AsyncMock(return_value="metadata"))
    monkeypatch.setattr(
        benchmark_runner, "_selected_tasks", lambda *_args: {"train": ["t"], "validation": ["v"], "test": ["x"]}
    )
    monkeypatch.setattr(
        benchmark_runner, "_materialize_baseline", lambda *_args: SimpleNamespace(agent_dir=tmp_path / "baseline")
    )
    monkeypatch.setattr(benchmark_runner, "_materialize_dataset", AsyncMock(return_value=tmp_path / "dataset"))
    monkeypatch.setattr(benchmark_runner, "_hydrate_git_task_sources", lambda path, *_args, **_kwargs: path)
    monkeypatch.setattr(
        benchmark_runner,
        "_materialize_role_datasets",
        lambda *_args: {"train": tmp_path / "train", "validation": tmp_path / "validation", "test": tmp_path / "test"},
    )
    from_ref = Mock(side_effect=lambda ref: ref)
    monkeypatch.setattr(manage.HarborDataset, "from_ref", from_ref)
    monkeypatch.setattr(benchmark_runner, "_build_required_images", lambda *_args: None)
    monkeypatch.setattr(benchmark_runner, "_validate_datasets", AsyncMock())
    evaluator = AsyncMock(return_value={"expected_trials": 2, "observed_trials": 2})
    monkeypatch.setattr(benchmark_runner, "_evaluate_split", evaluator)
    experiment = "exp_" + "a" * 32
    path = await manage.evaluate("agent-0", split="test", experiment=experiment)
    assert json.loads(path.read_text())["split"] == "test"
    assert path == tmp_path / "output/evaluations/agent-0/test/summary.json"
    assert from_ref.call_args.args[0].uri == str(tmp_path / "test")
    assert evaluator.call_args.kwargs["agent_dir"] == tmp_path / "baseline"
    assert evaluator.call_args.kwargs["attempts"] == 2
    assert evaluator.call_args.kwargs["job_name"] == "agent-0-test"
    assert evaluator.call_args.kwargs["trace_dir"] == "/app/traces"
    assert evaluator.call_args.kwargs["agent_env"] == {}
    assert evaluator.call_args.kwargs["root"] == path.parent
    assert await manage.evaluate("agent-0", split="test", experiment=experiment) == path
    assert evaluator.await_count == 1
    assert "Reusing saved evaluation" in capsys.readouterr().err

    # A setup-only failure is reused until an explicit full rerun is requested.
    failed_summary = {"expected_trials": 2, "observed_trials": 2, "harness_error_count": 2}
    path.write_text(json.dumps(failed_summary))
    (path.parent / "trial.log").write_text("setup failure")
    before = {p.relative_to(path.parent): p.read_bytes() for p in path.parent.rglob("*") if p.is_file()}
    assert await manage.evaluate("agent-0", split="test", experiment=experiment) == path
    assert evaluator.await_count == 1
    assert "use --rerun to retry" in capsys.readouterr().err
    await manage.evaluate("agent-0", split="test", experiment=experiment, rerun=True)
    assert "Preserved previous evaluation" in capsys.readouterr().err
    history = path.parent.parent / "test-history"
    archived = next(history.iterdir())
    assert before == {p.relative_to(archived): p.read_bytes() for p in archived.rglob("*") if p.is_file()}
    assert archived.name == f"attempt-{json.loads((archived / 'attempt.json').read_text())['attempt_id']}"
    rerun_summary = json.loads(path.read_text())
    assert rerun_summary["rerun"] is True
    assert rerun_summary["attempt_id"] != json.loads((archived / "attempt.json").read_text())["attempt_id"]
    assert rerun_summary["config_sha256"] == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert rerun_summary["registry_commit"] == loaded.resolved_commit
    assert evaluator.await_count == 2
    assert evaluator.call_args.kwargs["attempts"] == 2
    assert evaluator.call_args.kwargs["concurrency"] == 3
    assert evaluator.call_args.kwargs["agent_timeout_multiplier"] == 1.0
    assert await manage.evaluate("agent-0", split="test", experiment=experiment) == path
    assert evaluator.await_count == 2

    # A duplicate recorded ID must not replace an existing history directory.
    duplicate = history / f"attempt-{rerun_summary['attempt_id']}"
    duplicate.mkdir()
    current_summary = path.read_bytes()
    with pytest.raises(SubmissionError, match="refusing to overwrite"):
        await manage.evaluate("agent-0", split="test", experiment=experiment, rerun=True)
    assert duplicate.is_dir()
    assert path.read_bytes() == current_summary
    assert evaluator.await_count == 2
    duplicate.rmdir()

    # Cancellation must keep the attempt locked until asynchronous cleanup finishes.
    started, cleaning, cleaned = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def blocked_evaluation(**kwargs: object) -> dict[str, int]:
        root = cast(Path, kwargs["root"])
        (root / "partial.txt").write_text("cancelled evaluation")
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await cleaned.wait()
            (root / "cleanup.txt").write_text("cleanup finished")
        raise AssertionError("Evaluation should have been cancelled")

    monkeypatch.setattr(benchmark_runner, "_evaluate_split", blocked_evaluation)
    pending = asyncio.create_task(manage.evaluate("agent-0", split="test", experiment=experiment, rerun=True))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        for rerun in (False, True):
            with pytest.raises(SubmissionError, match="already active"):
                await manage.evaluate("agent-0", split="test", experiment=experiment, rerun=rerun)
        pending.cancel()
        await asyncio.wait_for(cleaning.wait(), timeout=5)
        with pytest.raises(SubmissionError, match="already active"):
            await manage.evaluate("agent-0", split="test", experiment=experiment, rerun=True)
    finally:
        if not pending.cancelling():
            pending.cancel()
        cleaned.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert len(list(history.iterdir())) == 2
    assert not path.exists()
    assert (path.parent / "cleanup.txt").read_text() == "cleanup finished"
    with pytest.raises(SubmissionError, match="Use --rerun"):
        await manage.evaluate("agent-0", split="test", experiment=experiment)
    monkeypatch.setattr(benchmark_runner, "_evaluate_split", evaluator)
    await manage.evaluate("agent-0", split="test", experiment=experiment, rerun=True)
    assert len(list(history.iterdir())) == 3
    cancelled = next(attempt for attempt in history.iterdir() if (attempt / "cleanup.txt").exists())
    assert cancelled.name == f"attempt-{json.loads((cancelled / 'attempt.json').read_text())['attempt_id']}"
    assert (cancelled / "partial.txt").read_text() == "cancelled evaluation"
    assert not (cancelled / "summary.json").exists()
    assert json.loads(path.read_text())["observed_trials"] == 2

    agents = tmp_path / "output/example/profile/baseline/iterations/iteration-0001/experiment/eval-and-optimize/agents"
    (agents / "agent-1").mkdir(parents=True)
    await manage.evaluate("agent-1", split="test", experiment=experiment)
    assert evaluator.call_args.kwargs["agent_dir"] == agents / "agent-1"
    (agents / "agent-2").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(SubmissionError, match="not found"):
        await manage.evaluate("agent-2", split="test", experiment=experiment)

    (agents / "agent-3").mkdir()

    async def fail_evaluation(**kwargs: object) -> dict:
        root = cast(Path, kwargs["root"])
        (root / "partial.txt").write_text("incomplete", encoding="utf-8")
        raise RuntimeError("evaluation failed")

    monkeypatch.setattr(benchmark_runner, "_evaluate_split", fail_evaluation)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        await manage.evaluate("agent-3", split="test", experiment=experiment)
    failed_parent = tmp_path / "output/evaluations/agent-3"
    assert (failed_parent / "test/partial.txt").read_text() == "incomplete"
    assert not (failed_parent / "test/summary.json").exists()
    with pytest.raises(SubmissionError, match="Use --rerun"):
        await manage.evaluate("agent-3", split="test", experiment=experiment)
    monkeypatch.setattr(benchmark_runner, "_evaluate_split", evaluator)
    await manage.evaluate("agent-3", split="test", experiment=experiment, rerun=True)
    interrupted = next((failed_parent / "test-history").iterdir())
    assert (interrupted / "partial.txt").read_text() == "incomplete"
    assert not (interrupted / "summary.json").exists()

    (agents / "agent-4").mkdir()
    (tmp_path / "output/evaluations/agent-4").mkdir()
    (tmp_path / "output/evaluations/agent-4/test").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(SubmissionError, match="symlink"):
        await manage.evaluate("agent-4", split="test", experiment=experiment)

    (agents / "agent-5").mkdir()
    stale = tmp_path / "output/evaluations/agent-5/test"
    stale.mkdir(parents=True)
    (stale / "partial.txt").write_text("old attempt", encoding="utf-8")
    monkeypatch.setattr(benchmark_runner, "_evaluate_split", AsyncMock(return_value={"expected_trials": 2}))
    with pytest.raises(SubmissionError, match="Use --rerun"):
        await manage.evaluate("agent-5", split="test", experiment=experiment)
    await manage.evaluate("agent-5", split="test", experiment=experiment, rerun=True)
    assert (stale / "summary.json").is_file()
    assert not (stale / "partial.txt").exists()
    assert (next((stale.parent / "test-history").iterdir()) / "partial.txt").read_text() == "old attempt"

    legacy_output = tmp_path / "output"
    (legacy_output / "index.json").write_text(
        json.dumps(
            {
                "iteration": 1,
                "registry_commit": "a" * 40,
                "pairings": [{"benchmark": "example@1", "baseline": "baseline@1", "profile": "profile"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SubmissionError, match="requires --config"):
        await manage.evaluate("agent-0", split="validation", experiment=str(legacy_output))
    (legacy_output / "index.json").write_text('{"pairings": []}', encoding="utf-8")
    with pytest.raises(SubmissionError, match="does not match"):
        await manage.evaluate("agent-0", split="validation", experiment=str(legacy_output), config_path=snapshot)
    (legacy_output / "index.json").write_text(
        json.dumps(
            {
                "iteration": 1,
                "registry_commit": "a" * 40,
                "pairings": [{"benchmark": "example@1", "baseline": "baseline@1", "profile": "profile"}],
            }
        ),
        encoding="utf-8",
    )
    family_config = legacy_output / "example/profile/baseline/resolved-config.yaml"
    with pytest.raises(SubmissionError, match="missing its resolved config"):
        await manage.evaluate("agent-0", split="validation", experiment=str(legacy_output), config_path=snapshot)
    family_config.parent.mkdir(parents=True, exist_ok=True)
    family_config.write_text("profile: {}\ntask_ids: {}\n", encoding="utf-8")
    with pytest.raises(SubmissionError, match="saved profile or tasks"):
        await manage.evaluate("agent-0", split="validation", experiment=str(legacy_output), config_path=snapshot)
    family_config.write_text(
        "profile: {evaluation_attempts: 2}\ntask_ids:\n  train: [t]\n  validation: [v]\n  test: [x]\n",
        encoding="utf-8",
    )
    legacy_summary = await manage.evaluate(
        "agent-0", split="validation", experiment=str(legacy_output), config_path=snapshot
    )
    assert legacy_summary == legacy_output / "evaluations/agent-0/validation/summary.json"
    assert json.loads(legacy_summary.read_text())["split"] == "validation"


@pytest.mark.parametrize("rerun", [False, True])
def test_legacy_evaluate_cli_passes_original_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rerun: bool
) -> None:
    original_config = tmp_path / "benchmark.yaml"
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps({"experiment": str(tmp_path), "agent": "agent-0", "split": "test"}))

    async def fake_evaluate(
        agent: str, *, split: str, experiment: str, config_path: Path | None, env_file: Path | None, rerun: bool
    ) -> Path:
        assert (agent, split, experiment, config_path) == ("agent-0", "test", str(tmp_path), original_config)
        assert rerun == expected_rerun
        return summary_path

    monkeypatch.setattr(manage, "evaluate", fake_evaluate)
    expected_rerun = rerun
    assert (
        manage.main(
            ["evaluate", "agent-0", "--split", "test", "--experiment", str(tmp_path), "--config", str(original_config)]
            + (["--rerun"] if rerun else [])
        )
        == 0
    )


@pytest.mark.asyncio
async def test_legacy_output_requires_index(tmp_path: Path) -> None:
    with pytest.raises(SubmissionError, match="no index.json"):
        await manage.evaluate(
            "agent-0", split="test", experiment=str(tmp_path), config_path=tmp_path / "benchmark.yaml"
        )


@pytest.mark.asyncio
async def test_evaluate_rejects_changed_saved_benchmark(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    snapshot = tmp_path / "benchmark.yaml"
    snapshot.write_text("changed benchmark", encoding="utf-8")
    monkeypatch.setattr(submissions, "_directory", lambda _id: tmp_path)
    monkeypatch.setattr(submissions, "_record", lambda _dir: {"state": "completed", "config_sha256": "0" * 64})
    load = Mock()
    monkeypatch.setattr(config, "load_experiment_config", load)

    with pytest.raises(SubmissionError, match="Saved benchmark configuration changed"):
        await manage.evaluate("agent-0", split="test", experiment="exp_" + "a" * 32)
    load.assert_not_called()


def _save_history(directory: Path, filename: str, *, scope: bool = True, published: bool = False) -> Path:
    experiment = directory / "output/benchmark/profile/nooa/iterations/iteration-0001/experiment"
    root = experiment if published else experiment / "openshell-live"
    path = root / "coding-agent-evaluations" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "id": "agent-1-validation",
                "aggregate_metrics": {"reward": 0.25},
                "metadata": {
                    "coding_agent": {
                        "candidate": "agent-1",
                        "revision": "revision-a",
                        "task_ids": ["task-a", "task-b"],
                        "attempts": 2,
                    }
                }
                if scope
                else {},
                "trials": [
                    {
                        "id": "one",
                        "task_id": "task-a",
                        "status": "completed",
                        "metrics": {"reward": {"name": "reward", "value": 1}},
                    },
                    {"id": "two", "task_id": "task-a", "status": "failed", "error": {"message": "timeout"}},
                ],
            }
        )
    )
    return path


def test_codex_history_reads_self_contained_results(run_dir: tuple[str, Path]) -> None:
    run_id, directory = run_dir
    _save_history(directory, "0001-validation.json")
    _save_history(directory, "0002-validation.json")
    _save_history(directory, "final-validation.json")
    rows = overview.evaluations(run_id)
    assert [row["history"] for row in rows] == ["0001-validation", "0002-validation", "final-validation"]
    first = rows[0]
    assert (first["candidate"], first["completed"], first["total"], first["errors"], first["reward"]) == (
        "agent-1",
        2,
        4,
        1,
        0.25,
    )
    assert first["state"] == "incomplete"
    assert first["tasks"][0]["reward"] == 0.5
    assert first["tasks"][1]["state"] == "pending"


def test_codex_history_legacy_scope_is_unknown_and_cli_handles_it(run_dir: tuple[str, Path]) -> None:
    from experimenter import cli

    run_id, directory = run_dir
    _save_history(directory, "0001-validation.json", scope=False)
    row = overview.evaluations(run_id)[0]
    assert row["total"] is None
    assert row["candidate"] is None
    assert row["state"] == "unknown"
    assert row["reward"] == 0.25
    result = CliRunner().invoke(cli.ExperimenterCLI().get_cli(), ["benchmark", "evaluations", run_id, "--tasks"])
    assert result.exit_code == 0, result.output
    assert "2/?" in result.output
    assert "unknown" in result.output.lower()


def test_codex_history_prefers_valid_published_copy_and_skips_duplicate_metadata(run_dir: tuple[str, Path]) -> None:
    run_id, directory = run_dir
    live = _save_history(directory, "0001-validation.json")
    published = _save_history(directory, "0001-validation.json", published=True)
    document = json.loads(published.read_text())
    document["aggregate_metrics"]["reward"] = 0.75
    published.write_text(json.dumps(document))
    metadata = published.parents[1] / "eval-and-optimize/results/agent-1-validation-control-0001/metadata.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(json.dumps({"candidate_label": "agent-1", "envelope": {"tasks": [{"task_id": "task-a"}]}}))
    assert len(overview.evaluations(run_id)) == 1
    assert overview.evaluations(run_id)[0]["reward"] == 0.75
    published.write_text("invalid")
    assert overview.evaluations(run_id)[0]["reward"] == 0.25
    live.unlink()
    assert len(overview.evaluations(run_id)) == 1  # Existing metadata reader remains the fallback.


@pytest.mark.parametrize("invalid", ["duplicate-trial", "duplicate-task", "external-link"])
def test_codex_history_ignores_invalid_published_copy(run_dir: tuple[str, Path], invalid: str) -> None:
    run_id, directory = run_dir
    _save_history(directory, "0001-validation.json")
    published = _save_history(directory, "0001-validation.json", published=True)
    document = json.loads(published.read_text())
    document["aggregate_metrics"]["reward"] = 0.99
    if invalid == "duplicate-trial":
        document["trials"].append(document["trials"][0])
    elif invalid == "duplicate-task":
        document["metadata"]["coding_agent"]["task_ids"] = ["task-a", "task-a"]
    else:
        external = directory / "external.json"
        external.write_text(json.dumps(document))
        published.unlink()
        published.symlink_to(external)
    if invalid != "external-link":
        published.write_text(json.dumps(document))
    assert overview.evaluations(run_id)[0]["reward"] == 0.25


def test_codex_history_extra_trials_do_not_establish_coverage(run_dir: tuple[str, Path]) -> None:
    run_id, directory = run_dir
    path = _save_history(directory, "0001-validation.json")
    document = json.loads(path.read_text())
    document["trials"].append({"id": "extra", "task_id": "unexpected", "status": "completed"})
    path.write_text(json.dumps(document))
    row = overview.evaluations(run_id)[0]
    assert (row["total"], row["completed"], row["state"]) == (4, 3, "incomplete")
    assert row["tasks"][-1]["task_id"] == "unexpected"
