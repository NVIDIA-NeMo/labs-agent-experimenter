# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Baseline identity across real control-helper retry and finalization paths."""

import asyncio
import json
from concurrent.futures import CancelledError as FutureCancelledError
from pathlib import Path
from unittest.mock import Mock

import pytest

from experimenter.coding_agent import control
from experimenter.coding_agent.config import CodingAgentConfig
from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import Dataset, MetricResult, TrialResult
from experimenter.experimenter.components.evaluator.base import EvaluatorConfig
from experimenter.experimenter.components.evaluator.remote_harbor import (
    RemoteHarborDataset,
    RemoteHarborDatasetBinding,
    RemoteHarborEvaluatorConfig,
    RemoteHarborOutcomeEvaluator,
    RemoteHarborTaskBinding,
)
from experimenter.harbor_bridge.contracts import (
    ArchiveReference,
    EnvelopeTask,
    EvaluationEnvelope,
    EvaluationSubmission,
)
from experimenter.harbor_bridge.envelopes import transport_tree_digest
from experimenter.openshell.preparation import SandboxRunManifest


def test_baseline_retry_policy_has_stable_exception_order() -> None:
    options = RemoteHarborEvaluatorConfig(
        bridge_url="http://bridge.test",
        retry={
            "max_retries": 0,
            "include_exceptions": {"ZError", "AError"},
            "exclude_exceptions": {"YError", "BError"},
        },
    )
    policy = control._baseline_policy(options)
    assert policy["retry"]["max_retries"] == 0
    assert policy["retry"]["include_exceptions"] == ["AError", "ZError"]
    assert policy["retry"]["exclude_exceptions"] == ["BError", "YError"]


@pytest.mark.asyncio
async def test_cancelled_baseline_retry_finalizes_from_second_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retry the unchanged source, then edit it; never bless a later edited result."""
    source = tmp_path / "input/agent"
    source.mkdir(parents=True)
    (source / "main.py").write_text("print('baseline')\n")
    binding = RemoteHarborDatasetBinding(
        dataset_id="validation",
        envelope_id="validation-fixture",
        envelope_digest="sha256:" + "a" * 64,
        tasks=[RemoteHarborTaskBinding(task_id="task-a")],
    )
    (source.parent / "validation.json").write_text(binding.model_dump_json())
    manifest = source.parent / "run.json"
    manifest.write_text(
        SandboxRunManifest(
            improver="coding-agent",
            coding_agent=CodingAgentConfig(
                inference_base_url="https://inference.example.test/v1",
                model="openai/openai/gpt-5.6-terra",
                evaluation_timeout_sec=300,
                min_optimization_cycles=1,
                max_evaluations=5,
            ),
            agent="agent",
            train_dataset="unused-by-fixture",
            validation_dataset="validation.json",
            config=EvolutionaryOptimizerConfig(outcome_evaluator_config={"n_attempts": 2}),
            framework_skills_dirs=[],
        ).model_dump_json()
    )
    output = tmp_path / "output"
    agents = tmp_path / "agents"
    monkeypatch.setattr(control, "AGENTS_ROOT", agents)
    monkeypatch.setenv(control._BRIDGE_URL_ENV, "http://bridge.test")
    original_dataset = control._dataset

    def dataset_for_split(path: Path, run: SandboxRunManifest, split: str) -> Dataset:
        if split == "train":
            validation = original_dataset(path, run, "validation")
            return RemoteHarborDataset(id="train", tasks=validation.tasks)
        return original_dataset(path, run, "validation")

    monkeypatch.setattr(control, "_dataset", dataset_for_split)
    calls: list[str] = []
    labels: list[str] = []

    class Evaluator(RemoteHarborOutcomeEvaluator):
        async def _run(self, agent: Path, dataset: Dataset, options: EvaluatorConfig) -> list[TrialResult]:
            assert isinstance(options, RemoteHarborEvaluatorConfig)
            calls.append(dataset.id)
            labels.append(agent.name)
            self._write_submission_metadata(
                self._result_dir(agent, dataset, options),
                EvaluationSubmission(
                    request_id=options.job_name or f"request-{len(calls)}",
                    candidate_label=agent.name,
                    envelope=EvaluationEnvelope(
                        id=binding.envelope_id,
                        digest=binding.envelope_digest,
                        tasks=[EnvelopeTask(task_id="task-a")],
                    ),
                    candidate=ArchiveReference(digest=transport_tree_digest(agent)),
                    run_profile=options.run_profile,
                ),
            )
            if len(calls) == 1:
                raise asyncio.CancelledError
            baseline = (agent / "main.py").read_text() == "print('baseline')\n"
            return [
                TrialResult(
                    id=f"{dataset.id}-one",
                    task_id="task-a",
                    status="completed",
                    metrics={"reward": MetricResult(name="reward", value=1)},
                ),
                TrialResult(
                    id=f"{dataset.id}-two",
                    task_id="task-a",
                    status="failed" if baseline else "completed",
                    metrics={} if baseline else {"reward": MetricResult(name="reward", value=1)},
                    error={"type": "AgentTimeoutError"} if baseline else None,
                ),
            ]

    monkeypatch.setattr(control, "RemoteHarborOutcomeEvaluator", Evaluator)
    monkeypatch.setattr(control, "bundled_codex_path", lambda: Path("/app/codex"))
    monkeypatch.setattr(control, "_write_codex_config", Mock())
    loop = asyncio.get_running_loop()

    def codex_session(*_args: object, **_kwargs: object) -> tuple[str, str]:
        with pytest.raises(FutureCancelledError):
            asyncio.run_coroutine_threadsafe(
                control.evaluate("validation", manifest_path=manifest, output=output, name="initial"), loop
            ).result(timeout=10)
        retry = asyncio.run_coroutine_threadsafe(
            control.evaluate("validation", manifest_path=manifest, output=output, name="initial-retry"), loop
        ).result(timeout=10)
        assert retry.aggregate_metrics["reward"] == 0.5
        (agents / "agent-1/main.py").write_text("print('improved')\n")
        return "complete", "thread-fixture"

    monkeypatch.setattr(control, "_run_codex_app_server", codex_session)

    await control.run_control(manifest, output=output)

    assert calls == ["validation", "validation", "train", "validation"]
    assert labels == ["agent-0", "agent-0", "agent-1", "agent-1"]
    assert not (output / "coding-agent-evaluations/0001-validation.json").exists()
    assert (output / "coding-agent-evaluations/0002-validation.json").is_file()
    baseline = json.loads((output / "eval-and-optimize/candidates/agent-0.json").read_text())
    candidate = json.loads((output / "eval-and-optimize/candidates/agent-1.json").read_text())
    run = json.loads((output / "eval-and-optimize/run.json").read_text())
    assert baseline["rewards"]["validation"]["metrics"]["reward"] == 0.5
    assert candidate["rewards"]["validation"]["metrics"]["reward"] == 1.0
    assert run["status"] == "completed"
    assert (agents / "agent-0/main.py").read_text() == "print('baseline')\n"


def _record_and_result() -> tuple[control._BaselineRecord, control.EvaluationResult]:
    record = control._BaselineRecord(
        source_digest="sha256:" + "b" * 64,
        envelope=EvaluationEnvelope(
            id="validation", digest="sha256:" + "a" * 64, tasks=[EnvelopeTask(task_id="task-a")]
        ),
        policy=control._baseline_policy(RemoteHarborEvaluatorConfig(bridge_url="http://bridge.test", n_attempts=2)),
        objectives=["reward"],
    )
    result = control.EvaluationResult(
        id="agent-1-validation",
        aggregate_metrics={"reward": 0.5},
        trials=[
            TrialResult(
                id="one", task_id="task-a", status="completed", metrics={"reward": MetricResult(name="reward", value=1)}
            ),
            TrialResult(id="two", task_id="task-a", status="failed", error={"type": "AgentTimeoutError"}),
        ],
    )
    return record, result


def test_shared_validation_uses_its_recorded_attempt_count() -> None:
    record, result = _record_and_result()
    record.policy["n_attempts"] = 1
    result.metadata["baseline_evaluation_policy"] = {"attempts": 2}
    control._validate_baseline_result(record, result)
    result.trials.pop()
    with pytest.raises(RuntimeError, match="coverage"):
        control._validate_baseline_result(record, result)


def test_complete_baseline_accepts_error_attempt_in_denominator() -> None:
    record, result = _record_and_result()
    control._validate_baseline_result(record, result)
    assert result.aggregate_metrics["reward"] == 0.5
    assert result.trials[1].status == "failed"


@pytest.mark.parametrize(
    "defect",
    ["missing", "extra", "wrong-task", "duplicate-id", "duplicate-attempt", "missing-metric", "nonfinite-metric"],
)
def test_invalid_baseline_measurement_is_rejected(defect: str) -> None:
    record, result = _record_and_result()
    if defect == "missing":
        result.trials.pop()
    elif defect == "extra":
        result.trials.append(result.trials[0].model_copy(update={"id": "three"}))
    elif defect == "wrong-task":
        result.trials[1].task_id = "task-b"
    elif defect == "duplicate-id":
        result.trials[1].id = result.trials[0].id
    elif defect == "duplicate-attempt":
        for trial in result.trials:
            trial.attempt = 1
    elif defect == "missing-metric":
        result.aggregate_metrics.clear()
    else:
        result.aggregate_metrics["reward"] = float("nan")
    with pytest.raises(RuntimeError, match="coverage|finite objective"):
        control._validate_baseline_result(record, result)


def test_baseline_loader_rejects_changed_history(tmp_path: Path) -> None:
    record, result = _record_and_result()
    history = tmp_path / "coding-agent-evaluations/0002-validation.json"
    history.parent.mkdir()
    history.write_text(result.model_dump_json())
    submission = EvaluationSubmission(
        request_id="initial-retry",
        candidate_label="agent-1",
        envelope=record.envelope,
        candidate=ArchiveReference(digest=record.source_digest),
        run_profile="standard",
    )
    metadata = tmp_path / "metadata.json"
    metadata.write_text(submission.model_dump_json())
    control._write_baseline(tmp_path, record)
    control._complete_baseline(
        output=tmp_path,
        invocation=2,
        result=result,
        metadata_path=metadata,
        history_path=history,
        options=RemoteHarborEvaluatorConfig(bridge_url="http://bridge.test", n_attempts=2),
    )
    assert control._initial_validation_result(tmp_path) == result
    history.write_text(result.model_copy(update={"aggregate_metrics": {"reward": 1.0}}).model_dump_json())
    with pytest.raises(RuntimeError, match="result changed"):
        control._initial_validation_result(tmp_path)


@pytest.mark.parametrize("defect", ["source", "envelope", "policy"])
def test_baseline_rejects_mismatched_submission(tmp_path: Path, defect: str) -> None:
    record, result = _record_and_result()
    history = tmp_path / "validation.json"
    history.write_text(result.model_dump_json())
    submission = EvaluationSubmission(
        request_id="initial",
        candidate_label="agent-1",
        envelope=record.envelope,
        candidate=ArchiveReference(digest=record.source_digest),
        run_profile="standard",
    )
    if defect == "source":
        submission.candidate.digest = "sha256:" + "c" * 64
    elif defect == "envelope":
        submission.envelope = submission.envelope.model_copy(update={"id": "other-validation"})
    metadata = tmp_path / "metadata.json"
    metadata.write_text(submission.model_dump_json())
    control._write_baseline(tmp_path, record)
    options = RemoteHarborEvaluatorConfig(bridge_url="http://bridge.test", n_attempts=1 if defect == "policy" else 2)
    with pytest.raises(RuntimeError, match="submission|policy"):
        control._complete_baseline(
            output=tmp_path,
            invocation=2,
            result=result,
            metadata_path=metadata,
            history_path=history,
            options=options,
        )
    pending = control._BaselineRecord.model_validate_json((tmp_path / "coding-agent-baseline.json").read_text())
    assert pending.status == "pending"
    assert pending.invocation is None
