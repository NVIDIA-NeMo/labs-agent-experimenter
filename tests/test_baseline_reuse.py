# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reuse completed baseline attempts without reusing diagnoses or running Harbor."""

import json
import shutil
from pathlib import Path

import pytest
import yaml
from harbor.models.job.config import AgentConfig, ArtifactConfig, DatasetConfig, JobConfig, RetryConfig
from harbor.models.trial.config import EnvironmentConfig

from benchmarks import runner as benchmark_runner
from benchmarks.config import RunProfile as BenchmarkRunProfile
from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import DatasetRef
from experimenter.experimenter.components.evaluator.harbor import HarborDataset
from experimenter.harbor_bridge.baseline_reuse import (
    agent_source_digest,
    reuse_baseline_evaluation,
    stage_baseline_evaluations,
    stage_standalone_baseline,
)
from experimenter.harbor_bridge.contracts import (
    ArchiveReference,
    BridgeRuntimeConfig,
    EnvelopeTask,
    EvaluationEnvelope,
    EvaluationSubmission,
    RunProfile,
)
from experimenter.harbor_bridge.envelopes import local_dataset_digest
from experimenter.harbor_bridge.runner import HarborBridgeRunner
from experimenter.model_clients import ConfiguredModelRefs, ModelConnection
from experimenter.openshell.preparation import PreparedOpenShellRun


def _snapshot(
    tmp_path: Path, *, validation_only: bool = False, request_id: str = "agent-0-validation"
) -> tuple[Path, EvaluationSubmission, RunProfile, Path, HarborDataset]:
    source = tmp_path / "old-experiment"
    bridge = source / "openshell-runtime/host/bridge"
    bridge.mkdir(parents=True)
    runtime = BridgeRuntimeConfig(standard_attempts=1, standard_concurrency=1, standard_force_build=False)
    (bridge / "runtime-config.json").write_text(runtime.model_dump_json())
    profile = RunProfile(
        attempts=1,
        concurrency=1,
        retry=runtime.standard_retry,
        quiet=False,
        force_build=False,
        agent_timeout_multiplier=1.0,
        verifier_timeout_multiplier=1.0,
        setup_timeout_multiplier=1.0,
        build_timeout_multiplier=1.0,
    )
    request = EvaluationSubmission(
        request_id=request_id,
        candidate_label="agent-0",
        run_profile="standard",
        candidate=ArchiveReference(digest="sha256:" + "0" * 64),
        envelope=EvaluationEnvelope(
            id="validation-1111111111111111", digest="sha256:" + "1" * 64, tasks=[EnvelopeTask(task_id="task")]
        ),
    )
    job = bridge / "jobs" / request.request_id
    (job / "candidate").mkdir(parents=True)
    (job / "candidate/main.py").write_text("print('baseline')\n")
    (job / "candidate/architecture.md").write_text("Old documentation\n")
    (job / "submission.json").write_text(request.model_dump_json())
    (job / "results" / request.request_id).mkdir(parents=True)
    (job / "results" / request.request_id / "config.json").write_text('{"environment":{"force_build":false}}')
    native_trial = job / "results" / request.request_id / "task__attempt"
    native_trial.mkdir()
    (native_trial / "result.json").write_text('{"config":{"environment":{"force_build":false}}}')
    trial = (
        source
        / "eval-and-optimize/results"
        / request.request_id
        / "artifacts/results"
        / request.request_id
        / "task__attempt"
    )
    (trial / "verifier").mkdir(parents=True)
    (trial / "result.json").write_text(
        json.dumps(
            {
                "trial_name": "task__attempt",
                "task_name": "task",
                "verifier_result": {"rewards": {"reward": 0.0}},
            }
        )
    )
    (trial / "verifier/test-stdout.txt").write_text("Evidence of task failure\n")
    (trial / "artifacts/traces").mkdir(parents=True)
    (trial / "artifacts/traces/trace.jsonl").write_text('{"resourceSpans":[]}\n')
    task = tmp_path / "dataset/task"
    (task / "environment").mkdir(parents=True)
    (task / "task.toml").write_text('[environment]\ntype="docker"\n')
    (task / "environment/Dockerfile").write_text("FROM python:3.13-slim\n")
    dataset = HarborDataset.from_ref(DatasetRef(uri=task.parent.as_uri()))
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "main.py").write_text("print('baseline')\n")
    (candidate / "architecture.md").write_text("New documentation\n")
    root = tmp_path / "staged"
    stage_baseline_evaluations(source, root, validation_only=validation_only)
    return root, request, profile, candidate, dataset


@pytest.fixture
def standalone_baseline(tmp_path: Path) -> tuple[Path, EvaluationSubmission, RunProfile, Path, HarborDataset]:
    _, request, profile, candidate, dataset = _snapshot(tmp_path)
    source = tmp_path / "shared-baseline"
    job = source / "baseline/results/baseline-full"
    job.mkdir(parents=True)
    config = {
        "task_ids": {"train": ["task"], "validation": ["task"]},
        "profile": {"evaluation_attempts": 2},
        "baseline": {"sha256": agent_source_digest(candidate)},
        "benchmark": {"dataset": str(tmp_path / "dataset")},
        "registry": {"digests": {"local_dataset": local_dataset_digest(tmp_path / "dataset")}},
    }
    (source / "resolved-config.yaml").write_text(yaml.safe_dump(config))
    (source / "baseline/summary.json").write_text(
        json.dumps({"splits": {split: {"job_name": "baseline-full"} for split in ("train", "validation")}})
    )
    (job / "config.json").write_text(
        JobConfig(
            job_name="baseline-full",
            n_attempts=2,
            n_concurrent_trials=9,
            quiet=True,
            agent_timeout_multiplier=3.0,
            agent_setup_timeout_multiplier=2.0,
            environment_build_timeout_multiplier=2.0,
            environment=EnvironmentConfig(force_build=False),
            artifacts=["extra.txt", ArtifactConfig(source="/traces", destination="traces")],
            agents=[AgentConfig(extra_allowed_hosts=["models.example"], env={"API_KEY": "secret-token"})],
        ).model_dump_json()
    )
    for task, attempt, failed in [
        ("task", 0, False),
        ("task", 1, True),
        ("train-only", 0, False),
        ("test-only", 0, False),
    ]:
        trial = job / f"{task}__{attempt}"
        trial.mkdir()
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "trial_name": trial.name,
                    "task_name": task,
                    "exception_info": {"exception_type": "AgentTimeoutError"} if failed else None,
                    "verifier_result": {"rewards": {"reward": 1.0}} if not failed else None,
                }
            )
        )
        (trial / "verifier").mkdir()
        (trial / "verifier/test-stdout.txt").write_text("Private verifier evidence\n")
        (trial / "artifacts").mkdir(exist_ok=True)
        (trial / "artifacts/output.json").write_text('{"private":true}\n')
        if not failed:
            (trial / "artifacts/traces").mkdir(parents=True)
            (trial / "artifacts/traces/trace.jsonl").write_text('{"resourceSpans":[]}\n')
    return source, request, profile, candidate, dataset


@pytest.mark.parametrize(
    "change",
    ["current-task", "historical-task", "missing-inputs", "missing-digest"],
    ids=[
        "same-id-changed-contents",
        "historical-inputs-changed",
        "historical-inputs-unavailable",
        "unverifiable-history",
    ],
)
def test_standalone_reuse_verifies_task_contents(
    tmp_path: Path,
    standalone_baseline: tuple[Path, EvaluationSubmission, RunProfile, Path, HarborDataset],
    change: str,
) -> None:
    source, request, _, candidate, _ = standalone_baseline
    copied = tmp_path / "current-dataset"
    shutil.copytree(tmp_path / "dataset", copied)
    dataset = HarborDataset.from_path(copied)
    config_path = source / "resolved-config.yaml"
    config = yaml.safe_load(config_path.read_text())
    if change == "current-task":
        (copied / "task/instruction.md").write_text("Different task with the same ID\n")
    elif change == "historical-task":
        (tmp_path / "dataset/task/instruction.md").write_text("Changed historical input\n")
    elif change == "missing-inputs":
        config["benchmark"]["dataset"] = str(tmp_path / "missing")
    else:
        del config["registry"]["digests"]["local_dataset"]
    config_path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="Shared baseline validation"):
        stage_standalone_baseline(
            source,
            tmp_path / "verified-staging",
            agent_dir=candidate,
            dataset=dataset,
            envelope=request.envelope,
        )
    assert not (tmp_path / "verified-staging/agent-0-validation").exists()


def test_standalone_reuse_ignores_task_runtime_caches(
    tmp_path: Path,
    standalone_baseline: tuple[Path, EvaluationSubmission, RunProfile, Path, HarborDataset],
) -> None:
    source, request, _, candidate, _ = standalone_baseline
    copied = tmp_path / "current-dataset"
    shutil.copytree(tmp_path / "dataset", copied)
    cache = copied / "task/__pycache__"
    cache.mkdir()
    (cache / "runtime.pyc").write_bytes(b"cache")
    stage_standalone_baseline(
        source,
        tmp_path / "verified-staging",
        agent_dir=candidate,
        dataset=HarborDataset.from_path(copied),
        envelope=request.envelope,
    )
    assert (tmp_path / "verified-staging/agent-0-validation/metadata.json").is_file()


@pytest.mark.parametrize(
    "change",
    [
        "missing-provenance",
        "commit",
        "digest",
        "missing-commit",
        "bad-digest",
        "changed-task",
        "missing-inputs",
        "ambiguous-inputs",
    ],
    ids=[
        "unverified-registry",
        "different-registry-commit",
        "different-registry-digest",
        "unpinned-registry",
        "invalid-registry-digest",
        "changed-task-with-same-id",
        "historical-inputs-unavailable",
        "ambiguous-history",
    ],
)
def test_registry_baseline_rejects_unverified_or_changed_inputs(
    tmp_path: Path,
    standalone_baseline: tuple[Path, EvaluationSubmission, RunProfile, Path, HarborDataset],
    change: str,
) -> None:
    source, request, _, candidate, _ = standalone_baseline
    provenance = {"dataset": "example@1", "resolved_commit": "a" * 40, "digests": {"registry.json": "b" * 64}}
    config_path = source / "resolved-config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["benchmark"]["dataset"] = provenance["dataset"]
    config["registry"] = {"resolved_commit": provenance["resolved_commit"], "digests": provenance["digests"]}
    if change == "missing-commit":
        config["registry"]["resolved_commit"] = None
        provenance["resolved_commit"] = None
    elif change == "bad-digest":
        config["registry"]["digests"] = {"registry.json": "bad"}
        provenance["digests"] = {"registry.json": "bad"}
    config_path.write_text(yaml.safe_dump(config))
    job_path = source / "baseline/results/baseline-full/config.json"
    job = JobConfig.model_validate_json(job_path.read_text())
    path = tmp_path / ("missing" if change == "missing-inputs" else "dataset")
    job.datasets = [DatasetConfig(path=path)]
    if change == "ambiguous-inputs":
        job.datasets.append(DatasetConfig(path=path))
    job_path.write_text(job.model_dump_json())
    current = tmp_path / "current-dataset"
    shutil.copytree(tmp_path / "dataset", current)
    if change == "changed-task":
        (current / "task/instruction.md").write_text("Different task with the same ID\n")
    elif change == "commit":
        provenance["resolved_commit"] = "c" * 40
    elif change == "digest":
        provenance["digests"] = {"registry.json": "d" * 64}
    with pytest.raises(ValueError, match="Shared baseline validation"):
        stage_standalone_baseline(
            source,
            tmp_path / "registry-staging",
            agent_dir=candidate,
            dataset=HarborDataset.from_path(current),
            envelope=request.envelope,
            registry_provenance=None if change == "missing-provenance" else provenance,
        )
    assert not (tmp_path / "registry-staging/agent-0-validation").exists()


async def test_standalone_validation_is_the_common_starting_point(
    tmp_path: Path,
    standalone_baseline: tuple[Path, EvaluationSubmission, RunProfile, Path, HarborDataset],
) -> None:
    source, request, profile, candidate, dataset = standalone_baseline
    root = tmp_path / "staged-validation"
    partial = root / "agent-0-validation"
    partial.mkdir(parents=True)
    (partial / "incomplete").write_text("interrupted copy")
    stage_standalone_baseline(source, root, agent_dir=candidate, dataset=dataset, envelope=request.envelope)
    stage_standalone_baseline(source, root, agent_dir=candidate, dataset=dataset, envelope=request.envelope)
    for method in ("evolutionary", "autosaddler", "control"):
        result = await reuse_baseline_evaluation(
            root,
            submission=request.model_copy(update={"request_id": f"{method}-validation"}),
            profile=profile,
            candidate_dir=candidate,
            dataset=dataset,
            work_dir=tmp_path / method,
        )
        assert result is not None
        assert result.aggregate_metrics == {"reward": 0.5}
        assert len(result.trials) == 2
        assert [trial.status for trial in result.trials] == ["completed", "failed"]
        assert result.trials[0].trace is not None
        assert result.metadata["baseline_evaluation_policy"]["attempts"] == 2
        assert result.metadata["baseline_evaluation_policy"]["concurrency"] == 9
        assert result.metadata["baseline_evaluation_policy"]["agent_timeout_multiplier"] == 3.0
    copied = root / "agent-0-validation/trials"
    assert sorted(path.name for path in copied.iterdir()) == ["task__0", "task__1"]
    assert not list(copied.rglob("test-stdout.txt"))
    assert not list(copied.rglob("output.json"))
    assert "secret-token" not in (root / "agent-0-validation/metadata.json").read_text()
    assert not (source / "iterations").exists()


def test_standalone_validation_rejects_external_trace_and_removes_partial_copy(
    tmp_path: Path,
    standalone_baseline: tuple[Path, EvaluationSubmission, RunProfile, Path, HarborDataset],
) -> None:
    source, request, _, candidate, dataset = standalone_baseline
    external = tmp_path / "outside.jsonl"
    external.write_text('{"resourceSpans":[]}\n')
    trace = source / "baseline/results/baseline-full/task__0/artifacts/traces/trace.jsonl"
    trace.unlink()
    trace.symlink_to(external)
    root = tmp_path / "staged-validation"
    with pytest.raises(ValueError):
        stage_standalone_baseline(source, root, agent_dir=candidate, dataset=dataset, envelope=request.envelope)
    assert not (root / "agent-0-validation").exists()


@pytest.mark.parametrize("registry_backed", [False, True], ids=["local-dataset", "pinned-registry-dataset"])
async def test_optimizer_starts_from_standalone_baseline_without_donor_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    standalone_baseline: tuple[Path, EvaluationSubmission, RunProfile, Path, HarborDataset],
    registry_backed: bool,
) -> None:
    source, request, requested_profile, candidate, _ = standalone_baseline
    provenance = None
    if registry_backed:
        provenance = {"dataset": "example@1", "resolved_commit": "a" * 40, "digests": {"registry.json": "b" * 64}}
        config_path = source / "resolved-config.yaml"
        config = yaml.safe_load(config_path.read_text())
        config["benchmark"]["dataset"] = provenance["dataset"]
        config["registry"] = {"resolved_commit": provenance["resolved_commit"], "digests": provenance["digests"]}
        config_path.write_text(yaml.safe_dump(config))
        job_path = source / "baseline/results/baseline-full/config.json"
        job = JobConfig.model_validate_json(job_path.read_text())
        job.datasets = [DatasetConfig(path=tmp_path / "dataset")]
        job_path.write_text(job.model_dump_json())
    specification = tmp_path / "spec.md"
    specification.write_text("# Baseline agent\n")
    prepared_runs: list[PreparedOpenShellRun] = []
    monkeypatch.setattr(
        benchmark_runner, "launch_openshell_run", lambda prepared, **kwargs: prepared_runs.append(prepared)
    )
    reference = DatasetRef(uri=(tmp_path / "dataset").as_uri(), metadata={"id": "validation"})
    profile = BenchmarkRunProfile(
        schema_version=1,
        evaluation_attempts=2,
        evaluation_concurrency=9,
        tasks={"allow_task_overlap": True, "train": ["task"], "validation": ["task"], "test": ["test-only"]},
        optimizer=EvolutionaryOptimizerConfig(outcome_evaluator_config={"n_attempts": 1}),
    )
    await benchmark_runner._run_optimizer(
        baseline_dir=candidate,
        agent_spec_path=specification,
        train=reference,
        validation=reference,
        experiment_dir=tmp_path / "consumer",
        allowed_hosts=[],
        agent_env={},
        profile=profile,
        framework_skills=[],
        runtime_image_source=None,
        baseline_family=source,
        registry_provenance=provenance,
        model_refs=ConfiguredModelRefs(
            default=ModelConnection(model="optimizer", endpoint="https://models.example/v1")
        ),
    )
    assert len(prepared_runs) == 1
    prepared = prepared_runs[0]
    root = prepared.root / "host/bridge/baseline-reuse"
    metadata = json.loads((root / "agent-0-validation/metadata.json").read_text())
    request = request.model_copy(update={"envelope": EvaluationEnvelope.model_validate(metadata["envelope"])})
    result = await HarborBridgeRunner(baseline_reuse_root=root).run(
        submission=request,
        profile=requested_profile,
        candidate_dir=prepared.sandbox_input / "agent",
        dataset_dir=tmp_path / "dataset",
        work_dir=tmp_path / "consumer-baseline",
    )
    assert result.aggregate_metrics == {"reward": 0.5}
    assert len(result.trials) == 2
    assert result.metadata["baseline_reuse"] == str(source)


@pytest.mark.parametrize(
    "change",
    ["order", "attempt", "trace", "job-name", "agent", "environment"],
    ids=[
        "wrong-task-order",
        "missing-attempt",
        "missing-trace",
        "invalid-job-name",
        "different-agent",
        "different-model-settings",
    ],
)
def test_standalone_validation_rejects_incompatible_evidence(
    tmp_path: Path,
    standalone_baseline: tuple[Path, EvaluationSubmission, RunProfile, Path, HarborDataset],
    change: str,
) -> None:
    source, request, _, candidate, dataset = standalone_baseline
    if change == "order":
        request = request.model_copy(
            update={"envelope": request.envelope.model_copy(update={"tasks": [EnvelopeTask(task_id="other")]})}
        )
    elif change == "attempt":
        (source / "baseline/results/baseline-full/task__1/result.json").unlink()
    elif change == "trace":
        (source / "baseline/results/baseline-full/task__0/artifacts/traces/trace.jsonl").unlink()
    elif change == "agent":
        (candidate / "main.py").write_text("print('different agent')\n")
    elif change == "environment":
        path = source / "resolved-config.yaml"
        config = yaml.safe_load(path.read_text())
        config["environment"] = {"AUT_MODEL_NAME": "different-model"}
        path.write_text(yaml.safe_dump(config))
    else:
        (source / "baseline/summary.json").write_text(
            json.dumps({"splits": {"validation": {"job_name": "../outside"}}})
        )
    with pytest.raises(ValueError, match="Shared baseline validation"):
        stage_standalone_baseline(
            source, tmp_path / "staged-validation", agent_dir=candidate, dataset=dataset, envelope=request.envelope
        )


@pytest.fixture
def training_baseline(
    tmp_path: Path,
    standalone_baseline: tuple[Path, EvaluationSubmission, RunProfile, Path, HarborDataset],
) -> tuple[Path, EvaluationSubmission, RunProfile, Path, HarborDataset]:
    source, request, profile, candidate, _ = standalone_baseline
    task_ids = ["train-a", "train-b", "train-c"]
    config_path = source / "resolved-config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["task_ids"]["train"] = task_ids
    for task_id in task_ids:
        task = tmp_path / "train-dataset" / task_id
        (task / "environment").mkdir(parents=True)
        (task / "task.toml").write_text('[environment]\ntype="docker"\n')
        (task / "environment/Dockerfile").write_text("FROM python:3.13-slim\n")
        shutil.copytree(task, tmp_path / "dataset" / task_id)
        for attempt in range(2):
            trial = source / "baseline/results/baseline-full" / f"{task_id}__{attempt}"
            (trial / "verifier").mkdir(parents=True)
            failed = task_id == "train-a" and attempt == 1
            (trial / "result.json").write_text(
                json.dumps(
                    {
                        "trial_name": trial.name,
                        "task_name": task_id,
                        "exception_info": {"exception_type": "AgentTimeoutError"} if failed else None,
                        "verifier_result": None if failed else {"rewards": {"reward": float(task_id != "train-b")}},
                    }
                )
            )
            (trial / "verifier/test-stdout.txt").write_text(f"Training evidence for {task_id}\n")
            (trial / "artifacts").mkdir(exist_ok=True)
            (trial / "artifacts/output.json").write_text(f'{{"task":"{task_id}"}}\n')
            if not failed:
                (trial / "artifacts/traces").mkdir(parents=True)
                (trial / "artifacts/traces/trace.jsonl").write_text('{"resourceSpans":[]}\n')
    config["registry"]["digests"]["local_dataset"] = local_dataset_digest(tmp_path / "dataset")
    config_path.write_text(yaml.safe_dump(config))
    dataset = HarborDataset.from_ref(DatasetRef(uri=(tmp_path / "train-dataset").as_uri()))
    envelope = EvaluationEnvelope(
        id="train-fixture",
        digest="sha256:" + "2" * 64,
        tasks=[EnvelopeTask(task_id=task_id) for task_id in task_ids],
    )
    request = request.model_copy(update={"request_id": "agent-0-train", "envelope": envelope})
    return source, request, profile, candidate, dataset


@pytest.mark.parametrize(
    ("task_ids", "profile_name", "reward"),
    [
        pytest.param(["train-a", "train-b", "train-c"], "standard", 0.5, id="full-train"),
        pytest.param(["train-a", "train-c"], "standard", 0.75, id="minibatch-with-failed-attempt"),
        pytest.param(["train-b"], "standard", 0.0, id="zero-reward-task"),
        pytest.param(["train-c", "train-a"], "standard", 0.75, id="requested-task-order"),
        pytest.param(["train-c"], "smoke", 1.0, id="smoke-reuses-recorded-evidence"),
    ],
)
async def test_agent_zero_train_reuses_only_requested_tasks(
    tmp_path: Path,
    training_baseline: tuple[Path, EvaluationSubmission, RunProfile, Path, HarborDataset],
    task_ids: list[str],
    profile_name: str,
    reward: float,
) -> None:
    source, request, profile, candidate, dataset = training_baseline
    root = tmp_path / "staged"
    stage_standalone_baseline(
        source, root, agent_dir=candidate, dataset=dataset, envelope=request.envelope, split="train"
    )
    request = request.model_copy(
        update={
            "request_id": "train-minibatch",
            "run_profile": profile_name,
            "envelope": request.envelope.model_copy(
                update={"tasks": [EnvelopeTask(task_id=task_id) for task_id in task_ids]}
            ),
        }
    )
    work = tmp_path / "consumer"
    result = await HarborBridgeRunner(baseline_reuse_root=root).run(
        submission=request,
        profile=profile,
        candidate_dir=candidate,
        dataset_dir=tmp_path / "train-dataset",
        work_dir=work,
    )
    assert result.aggregate_metrics["reward"] == reward
    assert [trial.task_id for trial in result.trials] == [task_id for task_id in task_ids for _ in range(2)]
    assert result.metadata["baseline_evaluation_policy"]["attempts"] == 2
    assert sorted(path.name for path in (work / "reused-baseline").iterdir()) == sorted(
        f"{task_id}__{attempt}" for task_id in task_ids for attempt in range(2)
    )
    for trial in result.trials:
        log = trial.resources["log:verifier/test-stdout.txt"]
        assert Path(log.uri.removeprefix("file://")).read_text() == f"Training evidence for {trial.task_id}\n"
        artifact = trial.resources["artifact:output.json"]
        assert json.loads(Path(artifact.uri.removeprefix("file://")).read_text()) == {"task": trial.task_id}


@pytest.mark.parametrize(
    "change", ["digest", "task", "snapshot"], ids=["changed-envelope", "unknown-task", "missing-train-snapshot"]
)
async def test_agent_zero_train_rejects_incompatible_shared_evidence(
    tmp_path: Path,
    training_baseline: tuple[Path, EvaluationSubmission, RunProfile, Path, HarborDataset],
    change: str,
) -> None:
    source, request, profile, candidate, dataset = training_baseline
    root = tmp_path / "staged"
    if change != "snapshot":
        stage_standalone_baseline(
            source, root, agent_dir=candidate, dataset=dataset, envelope=request.envelope, split="train"
        )
    if change == "digest":
        request = request.model_copy(
            update={"envelope": request.envelope.model_copy(update={"digest": "sha256:" + "3" * 64})}
        )
    elif change == "task":
        request = request.model_copy(
            update={"envelope": request.envelope.model_copy(update={"tasks": [EnvelopeTask(task_id="unknown")]})}
        )
    with pytest.raises(ValueError, match="Reusable baseline"):
        await reuse_baseline_evaluation(
            root,
            submission=request,
            profile=profile,
            candidate_dir=candidate,
            dataset=dataset,
            work_dir=tmp_path / "consumer",
        )


async def test_baseline_reuse_preserves_failed_attempt_and_copies_trace(tmp_path: Path) -> None:
    root, request, profile, candidate, dataset = _snapshot(tmp_path)
    work = tmp_path / "new-job"
    result = await reuse_baseline_evaluation(
        root, submission=request, profile=profile, candidate_dir=candidate, dataset=dataset, work_dir=work
    )
    assert result is not None
    assert result.aggregate_metrics == {"reward": 0.0}
    assert len(result.trials) == 1
    assert result.trials[0].trace is not None
    assert Path(result.trials[0].trace.uri.removeprefix("file://")).is_relative_to(work)
    assert (
        "failure"
        in Path(result.trials[0].resources["log:verifier/test-stdout.txt"].uri.removeprefix("file://")).read_text()
    )


async def test_baseline_reuse_with_only_result_and_trace(tmp_path: Path) -> None:
    root, request, profile, candidate, dataset = _snapshot(tmp_path)
    trial = root / request.request_id / "trials/task__attempt"
    (trial / "verifier/test-stdout.txt").unlink()
    (trial / "verifier").rmdir()
    result = await reuse_baseline_evaluation(
        root,
        submission=request,
        profile=profile,
        candidate_dir=candidate,
        dataset=dataset,
        work_dir=tmp_path / "new-job",
    )
    assert result is not None
    assert result.aggregate_metrics == {"reward": 0.0}
    assert result.trials[0].trace is not None
    assert "result" in result.trials[0].resources
    assert not any(key.startswith("log:") for key in result.trials[0].resources)


@pytest.mark.parametrize("validation_only", [False, True], ids=["full-baseline", "validation-only"])
@pytest.mark.parametrize(
    "change",
    ["agent", "tasks", "policy", "attempts", "run-profile"],
    ids=["source", "tasks", "policy", "attempts", "nonstandard-profile"],
)
async def test_baseline_reuse_rejects_incompatible_or_incomplete_evidence(
    tmp_path: Path, change: str, validation_only: bool
) -> None:
    root, request, profile, candidate, dataset = _snapshot(tmp_path, validation_only=validation_only)
    if change == "agent":
        (candidate / "main.py").write_text("print('changed')\n")
    elif change == "tasks":
        request = request.model_copy(
            update={"envelope": request.envelope.model_copy(update={"digest": "sha256:" + "2" * 64})}
        )
    elif change == "policy":
        profile = profile.model_copy(update={"retry": RetryConfig(max_retries=9)})
    elif change == "run-profile":
        path = root / request.request_id / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["submission"]["run_profile"] = "smoke"
        path.write_text(json.dumps(metadata))
    else:
        (root / request.request_id / "trials/task__attempt/result.json").unlink()
    with pytest.raises(ValueError, match="Reusable baseline"):
        await reuse_baseline_evaluation(
            root,
            submission=request,
            profile=profile,
            candidate_dir=candidate,
            dataset=dataset,
            work_dir=tmp_path / "new-job",
        )


async def test_reuse_does_not_apply_to_changed_candidates(tmp_path: Path) -> None:
    root, request, profile, candidate, dataset = _snapshot(tmp_path)
    request = request.model_copy(update={"candidate_label": "agent-1"})
    assert (
        await reuse_baseline_evaluation(
            root,
            submission=request,
            profile=profile,
            candidate_dir=candidate,
            dataset=dataset,
            work_dir=tmp_path / "new-job",
        )
        is None
    )


@pytest.mark.parametrize(
    ("label", "request_id"),
    [
        pytest.param("agent-0", "agent-0-validation", id="evolutionary"),
        pytest.param("agent-0", "seed_validation_001", id="autosaddler"),
        pytest.param("agent-0", "agent-1-validation-control-0001", id="coding-agent-control"),
    ],
)
async def test_validation_reuse_shares_scores_and_traces_across_methods(
    tmp_path: Path, label: str, request_id: str
) -> None:
    root, request, profile, candidate, _ = _snapshot(tmp_path, validation_only=True, request_id="seed_validation_donor")
    source = tmp_path / "old-experiment"
    # Neither training evidence nor a completed held-out test is required.
    stage_baseline_evaluations(source, root, validation_only=True)
    assert sorted(path.name for path in root.iterdir()) == ["agent-0-validation"]
    request = request.model_copy(update={"candidate_label": label, "request_id": request_id})
    result = await HarborBridgeRunner(baseline_reuse_root=root).run(
        submission=request,
        profile=profile,
        candidate_dir=candidate,
        dataset_dir=tmp_path / "dataset",
        work_dir=tmp_path / "consumer",
    )
    assert result is not None
    assert result.aggregate_metrics == {"reward": 0.0}
    assert result.metadata["baseline_reuse"] == str(source)
    assert result.trials[0].trace is not None
    trace = Path(result.trials[0].trace.uri.removeprefix("file://"))
    assert trace.read_text() == '{"resourceSpans":[]}\n'
    assert trace.is_relative_to(tmp_path / "consumer")


@pytest.mark.parametrize(
    ("label", "split", "changed"),
    [
        pytest.param("agent-1", "train", False, id="control-training"),
        pytest.param("agent-1", "validation", True, id="modified-first-candidate"),
        pytest.param("agent-2", "validation", False, id="later-candidate"),
    ],
)
async def test_baseline_reuse_leaves_changed_candidates_fresh(
    tmp_path: Path, label: str, split: str, changed: bool
) -> None:
    root, request, profile, candidate, dataset = _snapshot(tmp_path, validation_only=True)
    if changed:
        (candidate / "main.py").write_text("print('improved')\n")
    request = request.model_copy(
        update={
            "candidate_label": label,
            "request_id": f"{label}-{split}-fresh",
            "envelope": request.envelope.model_copy(update={"id": f"{split}-1111111111111111"}),
        }
    )
    assert (
        await reuse_baseline_evaluation(
            root,
            submission=request,
            profile=profile,
            candidate_dir=candidate,
            dataset=dataset,
            work_dir=tmp_path / "consumer",
        )
        is None
    )


@pytest.mark.parametrize("profile_name", ["standard", "smoke"], ids=["standard-evaluation", "smoke-evaluation"])
@pytest.mark.parametrize("available", [True, False], ids=["cache-present", "cache-absent"])
async def test_unrelated_envelope_does_not_require_shared_baseline(
    tmp_path: Path, profile_name: str, available: bool
) -> None:
    root, request, profile, candidate, dataset = _snapshot(tmp_path)
    request = request.model_copy(
        update={
            "run_profile": profile_name,
            "request_id": f"agent-0-fixture-{profile_name}",
            "envelope": request.envelope.model_copy(update={"id": "fixture-1111111111111111"}),
        }
    )
    assert (
        await reuse_baseline_evaluation(
            root if available else None,
            submission=request,
            profile=profile,
            candidate_dir=candidate,
            dataset=dataset,
            work_dir=tmp_path / "consumer",
        )
        is None
    )


@pytest.mark.parametrize("extra", ["train", "smoke", "changed"], ids=["training", "smoke-profile", "changed-candidate"])
def test_stage_validation_ignores_unrelated_evaluations(tmp_path: Path, extra: str) -> None:
    _, request, _, _, _ = _snapshot(tmp_path)
    if extra == "train":
        request = request.model_copy(update={"envelope": request.envelope.model_copy(update={"id": "train-fixture"})})
    elif extra == "smoke":
        request = request.model_copy(update={"run_profile": "smoke"})
    else:
        request = request.model_copy(update={"candidate_label": "agent-1"})
    source = tmp_path / "old-experiment"
    extra_job = source / "openshell-runtime/host/bridge/jobs/extra"
    extra_job.mkdir()
    (extra_job / "submission.json").write_text(request.model_dump_json())
    root = tmp_path / "validation"
    stage_baseline_evaluations(source, root, validation_only=True)
    assert sorted(path.name for path in root.iterdir()) == ["agent-0-validation"]


@pytest.mark.parametrize("count", [0, 2], ids=["missing-validation", "ambiguous-validation"])
def test_stage_validation_requires_one_baseline(tmp_path: Path, count: int) -> None:
    _, request, _, _, _ = _snapshot(tmp_path)
    source = tmp_path / "old-experiment"
    jobs = source / "openshell-runtime/host/bridge/jobs"
    if count == 0:
        (jobs / request.request_id / "submission.json").unlink()
    else:
        (jobs / "extra").mkdir()
        (jobs / "extra/submission.json").write_text(request.model_dump_json())
    with pytest.raises(ValueError, match="exactly one"):
        stage_baseline_evaluations(source, tmp_path / "validation", validation_only=True)


@pytest.mark.parametrize(
    "status", ["pending", "completed"], ids=["pending-control-baseline", "completed-control-baseline"]
)
def test_stage_validation_uses_control_baseline_provenance(tmp_path: Path, status: str) -> None:
    _, request, _, _, _ = _snapshot(tmp_path)
    source = tmp_path / "old-experiment"
    request = request.model_copy(update={"candidate_label": "agent-1"})
    (source / "openshell-runtime/host/bridge/jobs" / request.request_id / "submission.json").write_text(
        request.model_dump_json()
    )
    (source / "coding-agent-baseline.json").write_text(
        json.dumps({"status": status, "submission": request.model_dump(mode="json")})
    )
    if status == "pending":
        with pytest.raises(ValueError, match="exactly one"):
            stage_baseline_evaluations(source, tmp_path / "validation", validation_only=True)
    else:
        retry = source / "openshell-runtime/host/bridge/jobs/failed-initial-attempt"
        retry.mkdir()
        (retry / "submission.json").write_text(
            request.model_copy(
                update={"candidate_label": "agent-0", "request_id": "failed-initial-attempt"}
            ).model_dump_json()
        )
        stage_baseline_evaluations(source, tmp_path / "validation", validation_only=True)
        assert (tmp_path / "validation/agent-0-validation/metadata.json").is_file()


async def test_validation_reuse_rejects_missing_snapshot(tmp_path: Path) -> None:
    root, request, profile, candidate, dataset = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="validation evidence is missing"):
        await reuse_baseline_evaluation(
            root / "missing",
            submission=request,
            profile=profile,
            candidate_dir=candidate,
            dataset=dataset,
            work_dir=tmp_path / "consumer",
        )


@pytest.mark.parametrize("exports", [0, 1, 2], ids=["missing-export", "method-independent-export", "ambiguous-export"])
def test_stage_validation_uses_published_host_export(tmp_path: Path, exports: int) -> None:
    _, request, _, _, _ = _snapshot(tmp_path, request_id="seed_validation_donor")
    source = tmp_path / "old-experiment"
    original = source / "eval-and-optimize/results" / request.request_id / "artifacts/results" / request.request_id
    for index in range(exports):
        target = (
            source
            / "openshell-runtime/host/bridge/jobs"
            / request.request_id
            / f"artifacts-export-{index}/results"
            / request.request_id
        )
        shutil.copytree(original, target)
    shutil.rmtree(original)
    destination = tmp_path / "validation"
    if exports != 1:
        with pytest.raises(ValueError, match="missing or ambiguous"):
            stage_baseline_evaluations(source, destination, validation_only=True)
    else:
        stage_baseline_evaluations(source, destination, validation_only=True)
        assert (destination / "agent-0-validation/trials/task__attempt/artifacts/traces/trace.jsonl").is_file()


async def test_shared_validation_rejects_smoke_profile(tmp_path: Path) -> None:
    root, request, profile, candidate, dataset = _snapshot(tmp_path)
    request = request.model_copy(update={"run_profile": "smoke"})
    with pytest.raises(ValueError, match="requires the standard evaluation profile"):
        await reuse_baseline_evaluation(
            root,
            submission=request,
            profile=profile,
            candidate_dir=candidate,
            dataset=dataset,
            work_dir=tmp_path / "evaluation",
        )
    assert not (tmp_path / "evaluation").exists()


@pytest.mark.parametrize("profile_name", ["standard", "smoke"], ids=["standard-validation", "smoke-validation"])
async def test_direct_validation_without_shared_evidence(tmp_path: Path, profile_name: str) -> None:
    _, request, profile, candidate, dataset = _snapshot(tmp_path)
    request = request.model_copy(update={"run_profile": profile_name})
    assert (
        await reuse_baseline_evaluation(
            None,
            submission=request,
            profile=profile,
            candidate_dir=candidate,
            dataset=dataset,
            work_dir=tmp_path / "fresh-evaluation",
        )
        is None
    )
    assert not (tmp_path / "fresh-evaluation").exists()


@pytest.mark.parametrize("profile_name", ["standard", "smoke"], ids=["standard-training", "smoke-training"])
async def test_direct_training_without_shared_evidence(tmp_path: Path, profile_name: str) -> None:
    _, request, profile, candidate, dataset = _snapshot(tmp_path)
    request = request.model_copy(
        update={"envelope": request.envelope.model_copy(update={"id": "train-fixture"}), "run_profile": profile_name}
    )
    assert (
        await reuse_baseline_evaluation(
            None,
            submission=request,
            profile=profile,
            candidate_dir=candidate,
            dataset=dataset,
            work_dir=tmp_path / "training",
        )
        is None
    )


async def test_optimizer_stages_validation_from_active_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, request, policy, candidate, dataset = _snapshot(tmp_path)
    specification = tmp_path / "spec.md"
    specification.write_text("# Agent contract\n")
    prepared_runs: list[PreparedOpenShellRun] = []
    monkeypatch.setattr(
        benchmark_runner, "launch_openshell_run", lambda prepared, **kwargs: prepared_runs.append(prepared)
    )
    reference = DatasetRef(uri=(tmp_path / "dataset").as_uri(), metadata={"id": "validation"})
    await benchmark_runner._run_optimizer(
        baseline_dir=candidate,
        agent_spec_path=specification,
        train=reference,
        validation=reference,
        experiment_dir=tmp_path / "consumer",
        allowed_hosts=[],
        agent_env={},
        profile=BenchmarkRunProfile(
            schema_version=1,
            evaluation_attempts=1,
            evaluation_concurrency=1,
            tasks={"allow_task_overlap": True, "train": ["task"], "validation": ["task"], "test": ["test-only"]},
            optimizer=EvolutionaryOptimizerConfig(
                outcome_evaluator_config={"n_attempts": 1, "n_concurrent_trials": 1, "force_build": False}
            ),
        ),
        framework_skills=[],
        runtime_image_source=None,
        baseline_family=tmp_path / "old-experiment",
        baseline_validation_only=True,
        model_refs=ConfiguredModelRefs(
            default=ModelConnection(model="optimizer", endpoint="https://models.example/v1")
        ),
    )
    assert len(prepared_runs) == 1
    prepared = prepared_runs[0]
    result = await reuse_baseline_evaluation(
        prepared.root / "host/bridge/baseline-reuse",
        submission=request,
        profile=policy,
        candidate_dir=prepared.sandbox_input / "agent",
        dataset=dataset,
        work_dir=tmp_path / "verified",
    )
    assert result is not None
    assert [trial.id for trial in result.trials] == ["task__attempt"]
    assert result.trials[0].trace is not None
    assert not (tmp_path / "old-experiment/optimizer.json").exists()


@pytest.mark.parametrize("concurrency", [2, 32], ids=["small-resource-change", "resumed-run"])
async def test_baseline_reuse_preserves_original_policy_when_concurrency_changes(
    tmp_path: Path, concurrency: int
) -> None:
    root, request, profile, candidate, dataset = _snapshot(tmp_path, validation_only=True)
    result = await reuse_baseline_evaluation(
        root,
        submission=request,
        profile=profile.model_copy(update={"concurrency": concurrency}),
        candidate_dir=candidate,
        dataset=dataset,
        work_dir=tmp_path / "continued-job",
    )
    assert result is not None
    assert result.aggregate_metrics == {"reward": 0.0}
    assert len(result.trials) == 1
    assert (
        result.metadata["baseline_evaluation_policy"]
        == json.loads((root / request.request_id / "metadata.json").read_text())["profile"]
    )
    assert RunProfile.model_validate(result.metadata["baseline_evaluation_policy"]) == profile


@pytest.mark.parametrize(
    "field",
    [
        "attempts",
        "agent_timeout_multiplier",
        "verifier_timeout_multiplier",
        "setup_timeout_multiplier",
        "build_timeout_multiplier",
        "force_build",
        "allowed_hosts",
    ],
    ids=str,
)
async def test_concurrency_change_does_not_relax_other_baseline_guards(tmp_path: Path, field: str) -> None:
    root, request, profile, candidate, dataset = _snapshot(tmp_path, validation_only=True)
    replacement = {"force_build": True, "allowed_hosts": ("different.example",)}.get(field, 2)
    changed = profile.model_copy(update={"concurrency": 32, field: replacement})
    with pytest.raises(ValueError, match="policy differs"):
        await reuse_baseline_evaluation(
            root,
            submission=request,
            profile=changed,
            candidate_dir=candidate,
            dataset=dataset,
            work_dir=tmp_path / "continued-job",
        )
