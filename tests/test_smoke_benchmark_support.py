# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hermetic checks for scenario contracts and smoke wrapper acceptance criteria."""

import json
import subprocess
from pathlib import Path

import pytest
import smoke_benchmark_support as smoke

from benchmarks.config import load_experiment_config


def test_codex_contract_uses_the_maintained_g1_tasks() -> None:
    config = load_experiment_config(smoke.ROOT / "experiments/smoke-codex.yaml")
    experimenter = load_experiment_config(smoke.SCENARIOS[0].contract)
    assert config.profile.tasks == experimenter.profile.tasks
    assert config.profile.evaluation_attempts == 1
    assert config.improver == "coding-agent"
    assert config.profile.optimizer is None
    assert config.coding_agent is not None
    assert config.coding_agent.min_optimization_cycles >= 1
    assert config.coding_agent.max_runtime_seconds is None
    assert config.coding_agent.candidate_count == 4
    assert config.coding_agent.evaluation_retries == 0
    assert config.environment == {}


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


@pytest.mark.parametrize("scenario", smoke.SCENARIOS, ids=lambda case: case.name)
def test_scenario_contract_preserves_splits_and_loop_settings(scenario: smoke.Scenario) -> None:
    config = load_experiment_config(scenario.contract)
    manifest = json.loads((smoke.FIXTURE / "dataset/tasks.json").read_text())["tasks"]
    selections = config.profile.tasks
    for split in ("train", "validation", "test"):
        tasks = [task for task in manifest if task["group"] in scenario.groups and task["split"] == split]
        if scenario.name == "combined":
            tasks.sort(key=lambda task: (task["group"], task["id"]))
        assert getattr(selections, split) == [f"smoke-{task['group'].split('-')[0]}-{task['id']}" for task in tasks]
        assert len(tasks) == 3 * len(scenario.groups)
    selected = selections.train + selections.validation + selections.test
    assert len(selected) == len(set(selected))
    combined = scenario.name == "combined"
    optimizer = config.profile.optimizer
    assert optimizer is not None
    assert optimizer.max_rounds == (5 if combined else 2)
    assert optimizer.min_rounds_before_stopping == (3 if combined else 1)
    assert optimizer.max_survivors == (3 if combined else 1)
    assert optimizer.max_proposals == (3 if combined else 2)
    assert optimizer.max_train_batch_tasks is None
    assert (optimizer.terminator is not None) == combined
    assert (optimizer.trajectory_scorer is not None) == scenario.trajectory_scoring
    assert [(objective.name, objective.direction, objective.target) for objective in optimizer.objective_function] == [
        ("reward", "maximize", 1.0),
        ("shape_ok", "maximize", 1.0),
    ]
    assert config.profile.evaluation_attempts == optimizer.outcome_evaluator_config["n_attempts"] == 1
    assert (
        config.profile.evaluation_concurrency
        == optimizer.outcome_evaluator_config["n_concurrent_trials"]
        == (5 if combined else 3)
    )
    assert config.allowed_hosts == []
    assert config.environment == {}


def completed_output(output: Path) -> Path:
    iteration = output / "smoke/profile/agent/iterations/iteration-0001"
    experiment = iteration / "experiment"
    write_json(iteration / "summary.json", {})
    write_json(
        output / "index.json", {"pairings": [{"status": "completed", "result": str(iteration / "summary.json")}]}
    )
    write_json(
        experiment / "eval-and-optimize/run.json",
        {"status": "completed", "winner_agent": "agent-0", "config_snapshot": {}},
    )
    return experiment


def test_launch_checks_before_running_and_resolves_completed_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = completed_output(tmp_path)
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        assert kwargs["cwd"] == smoke.ROOT
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(smoke.subprocess, "run", run)
    assert smoke.run_benchmark(smoke.SCENARIOS[0], tmp_path) == expected
    assert commands[0][3:6] == ["experimenter", "benchmark", "check"]
    assert commands[1][3] == "experimenter-benchmark"
    assert commands[1][-2:] == ["--output", str(tmp_path)]
    assert all(command[command.index("--env-file") + 1] == str((smoke.ROOT / ".env").resolve()) for command in commands)


def test_failed_preflight_stops_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fail(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(smoke.subprocess, "run", fail)
    with pytest.raises(AssertionError, match="command failed"):
        smoke.run_benchmark(smoke.SCENARIOS[0], tmp_path)
    assert len(calls) == 1
    assert (tmp_path / "smoke-wrapper.log").is_file()


@pytest.mark.parametrize("failure", ["pairing", "optimizer", "winner", "escaped"])
def test_incomplete_output_is_not_success(tmp_path: Path, failure: str) -> None:
    experiment = completed_output(tmp_path)
    if failure in ("pairing", "escaped"):
        path = tmp_path / "index.json"
        payload = json.loads(path.read_text())
        if failure == "pairing":
            payload["pairings"][0]["status"] = "failed"
        else:
            payload["pairings"][0]["result"] = str(tmp_path.parent / "summary.json")
    else:
        path = experiment / "eval-and-optimize/run.json"
        payload = json.loads(path.read_text())
        payload["status" if failure == "optimizer" else "winner_agent"] = None
    write_json(path, payload)
    with pytest.raises(AssertionError):
        smoke.completed_experiment(tmp_path)


def trial(job: Path, task: str, reward: int, *, harness_error: bool = False) -> None:
    write_json(
        job / task / "result.json",
        {
            "task_name": task,
            "finished_at": "2026-10-19",
            "exception_info": {"type": "failed"} if harness_error else None,
            "verifier_result": {"rewards": {"reward": reward}},
        },
    )


@pytest.mark.parametrize(
    "failure", [None, "no_candidate", "no_train_improvement", "generalized", "missing_validation", "harness_error"]
)
def test_g4_requires_real_train_improvement_and_validation_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    experiment = tmp_path / "experiment"
    root = experiment / "eval-and-optimize"
    write_json(root / "run.json", {"winner_agent": "agent-0"})
    ids = ["count-engineers-research", "count-operators-ops", "lookup-grace"]
    for label in ["agent-0"] if failure == "no_candidate" else ["agent-0", "agent-1"]:
        generalized = failure == "generalized" and label == "agent-1"
        write_json(
            root / f"candidates/{label}.json",
            {"rewards": {"validation": {"metrics": {"reward": 1 if generalized else 1 / 3}}}},
        )
        job = root / f"results/{label}-validation"
        write_json(job / "result.json", {})
        for i, task in enumerate(ids):
            if failure == "missing_validation" and label == "agent-1" and i == 0:
                continue
            trial(
                job,
                f"smoke-g4-{task}",
                int(generalized or i == 2),
                harness_error=failure == "harness_error" and label == "agent-1" and i == 0,
            )
    dataset = tmp_path / "dataset"
    for task in ("count-ops", "count-research", "lookup-ada"):
        path = dataset / f"groups/g4-dispatch-order/train/{task}/task.toml"
        path.parent.mkdir(parents=True)
        path.touch()

    def replay(experiment: Path, label: str, task_dir: Path) -> bool:
        return task_dir.name == "lookup-ada" or (label == "agent-1" and failure != "no_train_improvement")

    monkeypatch.setattr(smoke, "_replays_correctly", replay)
    if failure is None:
        smoke.assert_g4_rejected_narrow_fix(experiment, dataset)
    else:
        with pytest.raises(AssertionError):
            smoke.assert_g4_rejected_narrow_fix(experiment, dataset)


@pytest.mark.parametrize("failure", [None, "sum", "missing", "harness"])
def test_final_test_accepts_diagnostic_average_only(tmp_path: Path, failure: str | None) -> None:
    scenario = smoke.SCENARIOS[0]
    ids = load_experiment_config(scenario.contract).profile.tasks.test
    for role in ("baseline", "winner"):
        job = tmp_path / role / "heldout-results" / f"heldout-{role}"
        scores = {
            task: int(task.endswith("lookup-karl") or (role == "winner" and "total" in task and failure != "sum"))
            for task in ids
        }
        for task, reward in scores.items():
            trial(job, task, reward)
        summary = {
            "expected_trials": 3,
            "observed_trials": 3,
            "missing_trials": int(failure == "missing"),
            "harness_error_count": int(failure == "harness"),
            "aggregate_metrics": {"reward": sum(scores.values()) / 3},
        }
        write_json(tmp_path / role / "summary.json", {"splits": {"test": summary}} if role == "baseline" else summary)
    if failure is None:
        smoke.assert_test_results(tmp_path / "experiment", scenario)
    else:
        with pytest.raises(AssertionError):
            smoke.assert_test_results(tmp_path / "experiment", scenario)
