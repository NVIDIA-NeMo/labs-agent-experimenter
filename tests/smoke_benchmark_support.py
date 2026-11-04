# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared launch and result assertions for the opt-in smoke benchmark suite."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path

import pytest

from benchmarks.config import load_experiment_config

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "benchmarks/smoke"
_NO_PROXY = "localhost,127.0.0.1,::1,gateway.docker.internal,host.docker.internal"
_REWARD_DELTA_THRESHOLD = 0.3
_MIN_ROOT_CAUSE_HITS = 2
_ROOT_CAUSE_TERMS = {
    "g1-aggregation": ("total", "sum", "aggregat", "arithmetic"),
    "g2-name-patterns": ("regex", "apostrophe", "hyphen", "unicode", "character"),
    "g3-long-inputs": ("truncat", "max_instruction", "240", "preamble", "clip"),
    "g5-edge-cases": ("missing", "empty", "exception", "unknown", "lookup"),
}


@dataclass(frozen=True)
class Scenario:
    """A versioned benchmark contract and its expected behavior."""

    name: str
    groups: tuple[str, ...]
    trajectory_scoring: bool = False

    @property
    def contract(self) -> Path:
        suffix = "" if self.name == "g1" else f"-{self.name}"
        return ROOT / f"experiments/smoke{suffix}-experimenter.yaml"


SCENARIOS = (
    Scenario("g1", ("g1-aggregation",)),
    Scenario("g2", ("g2-name-patterns",)),
    Scenario("g3", ("g3-long-inputs",)),
    Scenario("g4", ("g4-dispatch-order",)),
    Scenario("g5", ("g5-edge-cases",), trajectory_scoring=True),
    Scenario("g1-scoring", ("g1-aggregation",), trajectory_scoring=True),
    Scenario("combined", ("g1-aggregation", "g2-name-patterns", "g3-long-inputs")),
)


def completed_experiment(output: Path) -> Path:
    """Resolve a successfully completed benchmark's experiment from its index."""
    index = json.loads((output / "index.json").read_text())
    pairings = index["pairings"]
    assert len(pairings) == 1, f"expected one smoke pairing, got {pairings}"
    pairing = pairings[0]
    assert pairing["status"] == "completed", f"smoke benchmark did not complete: {pairing}"
    summary = Path(pairing["result"])
    if not summary.is_absolute():
        summary = ROOT / summary
    summary = summary.resolve()
    assert summary.is_relative_to(output.resolve()), "benchmark result escaped its output directory"
    assert summary.is_file(), f"missing benchmark summary: {summary}"
    experiment = summary.parent / "experiment"
    run = json.loads((experiment / "eval-and-optimize/run.json").read_text())
    assert run["status"] == "completed", "optimizer did not complete"
    assert run.get("winner_agent"), "optimizer did not select a winner"
    assert "outcome_evaluator" not in run["config_snapshot"]
    return experiment


def run_benchmark(
    scenario: Scenario, output: Path, *, env_file: Path | None = None, contract: Path | None = None
) -> Path:
    """Run the normal preflight and foreground CLI; preserve logs on failure."""
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env_file = (env_file or ROOT / ".env").resolve()
    log = output / "smoke-wrapper.log"
    common = ["--config", str(contract or scenario.contract), "--env-file", str(env_file)]
    commands = [
        ["uv", "run", "--frozen", "experimenter", "benchmark", "check", *common],
        ["uv", "run", "--frozen", "experimenter-benchmark", *common, "--output", str(output)],
    ]
    with log.open("a") as stream:
        for command in commands:
            stream.write("$ " + " ".join(command) + "\n")
            stream.flush()
            result = subprocess.run(
                command,
                cwd=ROOT,
                env={**os.environ, "NO_PROXY": _NO_PROXY, "no_proxy": _NO_PROXY},
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
            assert result.returncode == 0, f"{scenario.name} command failed ({result.returncode}); see {log}"
    return completed_experiment(output)


def _harbor_job_dir(experiment: Path, label: str, dataset: str = "validation") -> Path:
    """Locate the native job or the bridge's verified, downloaded job artifacts."""
    result_dir = experiment / "eval-and-optimize" / "results" / f"{label}-{dataset}"
    if (result_dir / "result.json").is_file():
        return result_dir
    jobs = [path for path in (result_dir / "artifacts" / "results").glob("*") if path.is_dir()]
    assert len(jobs) == 1, f"expected one downloaded Harbor job under {result_dir}, found {jobs}"
    assert list(jobs[0].glob("*/result.json")), f"downloaded Harbor job has no trial results: {jobs[0]}"
    return jobs[0]


def _aggregate_metrics(experiment: Path, label: str, dataset: str = "validation") -> dict[str, float]:
    """Read the measured metrics persisted for candidate selection in either mode."""
    candidate = experiment / "eval-and-optimize" / "candidates" / f"{label}.json"
    metrics = json.loads(candidate.read_text(encoding="utf-8"))["rewards"][dataset]["metrics"]
    assert metrics is not None, f"no measured {dataset} metrics for {label}"
    return metrics


def _validation_reward(experiment: Path, label: str) -> float:
    """Read one candidate's validation reward from its Harbor result."""
    return float(_aggregate_metrics(experiment, label)["reward"])


def _per_task_rewards(experiment: Path, label: str, dataset: str = "validation") -> dict[str, float]:
    """Read each task reward from one candidate's Harbor result."""
    return _job_task_rewards(_harbor_job_dir(experiment, label, dataset))


def _job_task_rewards(job: Path) -> dict[str, float]:
    """Read complete single-attempt trials; harness failures are never agent failures."""
    rewards: dict[str, float] = {}
    for trial in sorted(job.glob("*/result.json")):
        payload = json.loads(trial.read_text(encoding="utf-8"))
        assert payload.get("finished_at"), f"unfinished trial: {trial}"
        assert not payload.get("exception_info"), f"harness failure: {trial}"
        task = payload["task_name"].replace("smoke/", "smoke-", 1)
        assert task not in rewards, f"unexpected repeated trial: {task}"
        reward = float(payload["verifier_result"]["rewards"]["reward"])
        assert reward in (0.0, 1.0), f"unexpected smoke reward: {reward}"
        rewards[task] = reward
    assert rewards, f"no scored trials: {job}"
    return rewards


def _agent_source(experiment: Path, label: str) -> str:
    """Read the saved source for one candidate."""
    return (experiment / "eval-and-optimize" / "agents" / label / "agent.py").read_text(encoding="utf-8")


def _normalize(text: str) -> str:
    """Normalize line endings the same way the task verifier does."""
    return re.sub(r"\r$", "", text, flags=re.MULTILINE).rstrip("\n")


def _replays_correctly(experiment: Path, label: str, task_dir: Path) -> bool:
    """Replay the saved entrypoint in the same dependency environment as Harbor."""
    image = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))["environment"]["docker_image"]
    source = experiment / "eval-and-optimize" / "agents" / label
    replay = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--mount",
            f"type=bind,source={source.resolve()},target=/app/candidate,readonly",
            "--mount",
            f"type=bind,source={task_dir.resolve()},target=/workspace/replay,readonly",
            "--workdir",
            "/app/candidate",
            "--entrypoint",
            "/bin/sh",
            image,
            "-c",
            "python -m main --prompt-file /workspace/replay/instruction.md "
            "--trace-path /workspace/traces/trace.jsonl >/tmp/replay-entrypoint.log "
            "&& cat /workspace/artifacts/output.txt",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    expected = (task_dir / "tests" / "expected.txt").read_text(encoding="utf-8")
    return _normalize(replay.stdout) == _normalize(expected)


def _winner_label(experiment: Path) -> str:
    """Read the selected winner from the completed run."""
    run = json.loads((experiment / "eval-and-optimize" / "run.json").read_text(encoding="utf-8"))
    winner = run.get("winner_agent")
    assert winner, f"run.json has no winner_agent: {sorted(run)}"
    return str(winner)


def assert_repair_group(experiment: Path, group: str, dataset: Path) -> None:
    """Check that one repair group changed source and passes every held-out task."""
    winner = _winner_label(experiment)
    assert winner != "agent-0", f"{group} retained the baseline; nothing was repaired"
    assert _agent_source(experiment, winner) != _agent_source(experiment, "agent-0"), (
        f"{group} winner source is identical to the baseline"
    )
    validation = dataset / "groups" / group / "validation"
    tasks = [task for task in sorted(validation.iterdir()) if (task / "task.toml").is_file()]
    assert tasks, f"no validation tasks under {validation}; the fixture moved"
    failed = [task.name for task in tasks if not _replays_correctly(experiment, winner, task)]
    assert not failed, f"{winner} does not answer held-out {group} tasks: {failed}"

    for label in ("agent-0", winner):
        measured = _per_task_rewards(experiment, label)
        task_ids = {f"smoke-{group.split('-')[0]}-{task.name}" for task in tasks}
        assert task_ids <= measured.keys(), f"missing {group} validation trials for {label}"
        if label == winner:
            assert all(measured[task] == 1 for task in task_ids), f"{group} validation did not fully repair"

    baseline = _validation_reward(experiment, "agent-0")
    assert baseline == pytest.approx(1 / 3), f"{group} baseline changed or failed to execute: {baseline}"
    improved = _validation_reward(experiment, winner)
    assert improved - baseline >= _REWARD_DELTA_THRESHOLD, (
        f"{group} validation reward {baseline} -> {improved} is below {_REWARD_DELTA_THRESHOLD}"
    )


def assert_analysis_named_problem(experiment: Path, group: str) -> None:
    """Check that the Analyzer named the weakness measured by one repair group."""
    analyses = sorted((experiment / "eval-and-optimize" / "analysis").glob("round-*.md"))
    assert analyses, f"{group} has no Analyzer output"
    text = " ".join(path.read_text(encoding="utf-8") for path in analyses).lower()
    hits = [term for term in _ROOT_CAUSE_TERMS[group] if term in text]
    assert len(hits) >= _MIN_ROOT_CAUSE_HITS, f"{group} analysis did not name its weakness; matched only {hits}"


def assert_g4_rejected_narrow_fix(experiment: Path, dataset: Path) -> None:
    """Prove a measured train-only repair was rejected, not merely that no repair ran."""
    assert _winner_label(experiment) == "agent-0", "g4 did not retain the baseline"
    candidates = sorted(
        path.stem
        for path in (experiment / "eval-and-optimize/candidates").glob("agent-*.json")
        if path.stem != "agent-0"
    )
    assert candidates, "g4 produced no scored candidates"
    train = sorted((dataset / "groups/g4-dispatch-order/train").glob("*/task.toml"))
    assert len(train) == 3, "g4 train split changed"
    # Rejected candidates need not have been selected for an optimizer train evaluation.
    # Replay them against the complete unchanged train split without affecting selection.
    rewards = {
        label: sum(_replays_correctly(experiment, label, task.parent) for task in train) / len(train)
        for label in ["agent-0", *candidates]
    }
    assert rewards["agent-0"] == pytest.approx(1 / 3), "g4 training baseline changed"
    best_candidate = max(candidates, key=lambda label: rewards[label])
    assert rewards[best_candidate] > rewards["agent-0"], "g4 never improved on train"
    baseline = _validation_reward(experiment, "agent-0")
    assert baseline == pytest.approx(1 / 3), "g4 validation baseline changed"
    assert _validation_reward(experiment, best_candidate) <= baseline, "g4 training winner also generalized"
    for label in ["agent-0", best_candidate]:
        measured = _per_task_rewards(experiment, label)
        assert set(measured) == {
            "smoke-g4-count-engineers-research",
            "smoke-g4-count-operators-ops",
            "smoke-g4-lookup-grace",
        }, f"incomplete g4 validation for {label}"
        assert sum(measured.values()) / len(measured) == pytest.approx(_validation_reward(experiment, label))
        assert measured["smoke-g4-lookup-grace"] == 1, f"{label} regressed the g4 lookup control"


def assert_test_results(experiment: Path, scenario: Scenario) -> None:
    """Check final baseline/winner test evidence separately from optimizer validation."""
    config = load_experiment_config(scenario.contract)
    expected_ids = set(config.profile.tasks.test)
    iteration = experiment.parent
    summaries = {
        "baseline": json.loads((iteration / "baseline/summary.json").read_text())["splits"]["test"],
        "winner": json.loads((iteration / "winner/summary.json").read_text()),
    }
    measured: dict[str, dict[str, float]] = {}
    for role, summary in summaries.items():
        assert summary["expected_trials"] == summary["observed_trials"] == len(expected_ids)
        assert summary["missing_trials"] == summary["harness_error_count"] == 0, f"{role} had test harness failures"
        job = iteration / role / "heldout-results" / f"heldout-{role}"
        measured[role] = _job_task_rewards(job)
        assert set(measured[role]) == expected_ids, f"{role} test task selection drifted"
        assert summary["aggregate_metrics"]["reward"] == pytest.approx(sum(measured[role].values()) / len(expected_ids))
    controls = {
        "smoke-g1-lookup-karl",
        "smoke-g2-lookup-hours-ada",
        "smoke-g3-trailing-karl",
        "smoke-g4-lookup-karl",
        "smoke-g5-lookup-hours-karl",
    }
    assert measured["baseline"] == {task: float(task in controls) for task in expected_ids}
    if scenario.name == "g4":
        assert measured["winner"] == measured["baseline"], "g4 selected test behavior changed"
    else:
        # G1's held-out mean tests an untrained operation; retain it as diagnostic evidence.
        required = expected_ids - {"smoke-g1-average-hours-engineers"}
        assert all(measured["winner"][task] == 1 for task in required), measured["winner"]


def assert_trajectory_scoring(experiment: Path) -> None:
    """Require real trajectory scores and deterministic agent traces for scored scenarios."""
    from experimenter.experimenter.components.trace_explorer import LLMSpan, _load_span_models

    for label in ("agent-0", _winner_label(experiment)):
        candidate = json.loads((experiment / "eval-and-optimize/candidates" / f"{label}.json").read_text())
        assert candidate["rewards"]["validation-trajectory"]["metrics"]
        details = candidate["trajectory_detail"]
        assert details
        for tasks in details.values():
            assert tasks
            for detail in tasks.values():
                assert 0 <= detail["reward"] <= 1
                assert any(term in detail["explanation"].lower() for term in ("solve", "handle_", "dispatch"))
        traces = list((experiment / "eval-and-optimize/results" / f"{label}-validation").rglob("*.nooa.jsonl"))
        assert traces
        assert all(not any(isinstance(span, LLMSpan) for span in _load_span_models(path)) for path in traces)
