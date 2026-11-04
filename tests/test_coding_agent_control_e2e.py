# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in real Codex/OpenShell/Harbor benchmark and final test comparison."""

import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import pytest
from smoke_benchmark_support import FIXTURE, ROOT, SCENARIOS, assert_test_results, run_benchmark

from benchmarks.config import load_experiment_config
from benchmarks.environment import load_environment_file
from experimenter.entities import Candidate, EvaluationResult
from experimenter.harbor_bridge.contracts import EvaluationEnvelope, EvaluationSubmission
from experimenter.harbor_bridge.envelopes import transport_tree_digest

pytestmark = [pytest.mark.e2e, pytest.mark.openshell_e2e, pytest.mark.timeout(3600)]

CONTRACT = ROOT / "experiments/smoke-codex.yaml"


def _assert_complete_result(result: EvaluationResult, task_ids: list[str]) -> None:
    assert Counter(trial.task_id for trial in result.trials) == Counter(task_ids)
    assert len({trial.id for trial in result.trials}) == len(task_ids)
    assert all(trial.status == "completed" and trial.error is None for trial in result.trials)
    assert all("reward" in trial.metrics for trial in result.trials)


def _source_contents(root: Path) -> dict[str, tuple[bytes, int]]:
    """Compare authored contents and executable bits across Git-exported modes."""
    ignored = {".git", ".venv", "__pycache__"}
    return {
        path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mode & 0o111)
        for path in root.rglob("*")
        if path.is_file() and not ignored.intersection(path.relative_to(root).parts)
    }


def test_codex_repairs_smoke_benchmark(tmp_path: Path) -> None:
    """Measure the unchanged baseline, repair G1, and finish both held-out evaluations."""
    assert not os.environ.get("SANDBOX_VM_ID"), "Run on the trusted OpenShell host without SANDBOX_VM_ID"
    load_environment_file(ROOT / ".env")
    assert os.environ.get("INFERENCE_API_KEY"), "Configure INFERENCE_API_KEY in the repository-root .env"
    for command in (["docker", "info"], ["openshell", "status"]):
        result = subprocess.run(command, capture_output=True, check=False, timeout=30)
        assert result.returncode == 0, f"Required prerequisite failed: {' '.join(command)}"
    build_log = tmp_path / "build.log"
    command = ["uv", "run", "--no-project", str(FIXTURE / "scripts/build_image.py")]
    if os.environ.get("SMOKE_AGENT_IMAGE_BUILT") == "1":
        command.append("--skip-build")
    with build_log.open("w") as stream:
        prepared = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    assert prepared.returncode == 0, f"Task image preparation failed; see {build_log}"

    authored_digest = transport_tree_digest(FIXTURE / "agent")
    experiment = run_benchmark(SCENARIOS[0], tmp_path / "benchmark", contract=CONTRACT)
    assert_codex_result(experiment, fixture_digest=authored_digest)


def assert_codex_result(experiment: Path, *, fixture_digest: str) -> None:
    """Validate saved evidence from a real completed smoke-Codex benchmark."""
    config = load_experiment_config(CONTRACT)
    output = experiment / "eval-and-optimize"
    run = json.loads((output / "run.json").read_text())
    assert run["strategy"] == "coding-agent-control"
    assert config.coding_agent is not None
    assert config.coding_agent.candidate_count == 4
    assert run["runtime_metadata"]["candidates_tried"] == 4
    assert run["runtime_metadata"]["codex_thread_id"] not in (None, "unknown", "")
    assert run["usage"]["input_tokens"] > 0
    # Publication moves eval-and-optimize to the experiment root. Other control
    # artifacts remain in the retained OpenShell snapshot.
    control_output = experiment / "openshell-live"
    assert (control_output / "coding-agent/codex.jsonl").is_file()
    baseline = Candidate.model_validate_json((output / "candidates/agent-0.json").read_text())
    winner = Candidate.model_validate_json((output / "candidates/agent-1.json").read_text())
    assert transport_tree_digest(FIXTURE / "agent") == fixture_digest, "Authored fixture source changed"
    # Git exports tracked file modes (typically 0644), which can differ from the
    # checkout's group-write bits. Identity must match the actual prepared input.
    prepared_source = experiment / "openshell-runtime/input/agent"
    assert _source_contents(prepared_source) == _source_contents(FIXTURE / "agent"), (
        "Prepared baseline differs from authored source contents or executable bits"
    )
    source_digest = transport_tree_digest(prepared_source)
    snapshots = sorted((control_output / "coding-agent-candidates").glob("candidate-*/agent-1"))
    assert len(snapshots) == 4
    snapshot_digests = {transport_tree_digest(path) for path in snapshots}
    assert {json.loads((path.parent / "candidate.json").read_text())["name"] for path in snapshots} == {
        "c1",
        "c2",
        "c3",
        "c4",
    }
    assert transport_tree_digest(output / "agents/agent-1") in snapshot_digests
    assert transport_tree_digest(output / "agents/agent-0") == source_digest, "Saved baseline source changed"
    assert transport_tree_digest(output / "agents/agent-1") != source_digest, "Codex made no candidate change"

    # The control's initial validation measurement is attached to agent-0,
    # and the automatic final train/validation checks are attached to agent-1.
    for label, candidate in (("agent-0", baseline), ("agent-1", winner)):
        for split in ("validation",) if label == "agent-0" else ("train", "validation"):
            reward = candidate.rewards[split]
            result = EvaluationResult(
                id=f"{label}-{split}", aggregate_metrics=reward.metrics or {}, trials=reward.trials or []
            )
            _assert_complete_result(result, getattr(config.profile.tasks, split))
    assert baseline.rewards["validation"].metrics["reward"] == pytest.approx(1 / 3)
    assert winner.rewards["validation"].metrics["reward"] == pytest.approx(1.0)
    assert winner.rewards["train"].metrics["reward"] == pytest.approx(1.0)
    baseline_record = json.loads((control_output / "coding-agent-baseline.json").read_text())
    assert baseline_record["schema_version"] == 1
    assert baseline_record["status"] == "completed"
    assert baseline_record["source_digest"] == source_digest
    assert baseline_record["objectives"] == ["reward"]
    policy = baseline_record["policy"]
    assert policy["n_attempts"] == config.profile.evaluation_attempts
    assert policy["n_concurrent_trials"] == config.profile.evaluation_concurrency
    assert policy["force_build"] == config.profile.force_build
    invocation = baseline_record["invocation"]
    assert isinstance(invocation, int) and invocation >= 1
    history = control_output / "coding-agent-evaluations" / f"{invocation:04d}-validation.json"
    assert baseline_record["result_digest"] == hashlib.sha256(history.read_bytes()).hexdigest()
    initial = EvaluationResult.model_validate_json(history.read_text())
    _assert_complete_result(initial, config.profile.tasks.validation)
    assert initial.trials == baseline.rewards["validation"].trials
    later_validations = [
        EvaluationResult.model_validate_json(path.read_text())
        for path in sorted((control_output / "coding-agent-evaluations").glob("[0-9]*-validation.json"))
        if int(path.name.split("-", maxsplit=1)[0]) > invocation
    ]
    assert len(later_validations) == 4, "The mechanics smoke must measure each of four candidates once"
    assert not list((control_output / "coding-agent-evaluations").glob("[0-9]*-train.json"))
    for measured in later_validations:
        _assert_complete_result(measured, config.profile.tasks.validation)
    assert any(
        measured.aggregate_metrics["reward"] > initial.aggregate_metrics["reward"] for measured in later_validations
    )
    submission = EvaluationSubmission.model_validate(baseline_record["submission"])
    assert submission.candidate.digest == source_digest
    assert submission.envelope == EvaluationEnvelope.model_validate(baseline_record["envelope"])
    assert submission.run_profile == policy["run_profile"]
    assert [task.task_id for task in submission.envelope.tasks] == config.profile.tasks.validation
    assert_test_results(experiment, SCENARIOS[0])
