# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import asyncio
import json
import logging
import os
import shutil
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from harbor.models.job.config import ArtifactConfig, JobConfig

from experimenter.entities import (
    CommandSpec,
    Dataset,
    DatasetRef,
    DependencyCommandResult,
    DependencyContext,
    DependencyRuntime,
    DependencyRuntimeError,
    MetricResult,
    MetricSpec,
    ResourceRef,
    Task,
    TrialResult,
    local_path_from_uri,
    run_dependency_command,
    subset_dataset_id,
)
from experimenter.experimenter.components.evaluator.harbor import (
    DEFAULT_TRACE_ARTIFACT_SOURCE,
    HarborDataset,
    HarborDependencyContext,
    HarborDependencyRuntime,
    HarborVerifierValidationError,
    _collected_trace_path,
    _python_findings,
    _shell_syntax_failure,
    _trial_error,
    _trial_metric_spec,
    _trial_metrics,
    _trial_resources,
    _trial_token_metadata,
    trials_from_job_dir,
)
from experimenter.experimenter.components.evaluator.harbor_native import (
    _TRACE_ARTIFACT_DESTINATION,
    HarborEvaluatorConfig,
    HarborNativeOutcomeEvaluator,
    _cleanup_scoped_imports,
    _ensure_package,
    _safe_identifier,
    _scoped_import_path,
    _validated_job_dir,
    _with_trace_artifact,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, data: dict) -> None:
    _write(path, json.dumps(data))


@pytest.mark.asyncio
async def test_aggregate_preserves_harbor_reward_with_agent_error(tmp_path: Path) -> None:
    for index in range(10):
        _write_json(
            tmp_path / f"task-{index}__trial" / "result.json",
            {
                "task_name": f"task-{index}",
                "verifier_result": {"rewards": {"reward": float(index < 7)}},
                "exception_info": {
                    "exception_type": "NonZeroAgentExitCodeError",
                    "exception_message": "Agent exited with nonzero exit code",
                }
                if index == 6
                else None,
            },
        )

    trials = trials_from_job_dir(tmp_path, [])
    evaluator = HarborNativeOutcomeEvaluator(options=HarborEvaluatorConfig())

    assert await evaluator.aggregate_results(trials) == {"reward": 0.7}
    failed = next(trial for trial in trials if trial.status == "failed")
    assert failed.metrics["reward"].value == 1.0
    assert failed.error["type"] == "NonZeroAgentExitCodeError"


def _write_task_config(task_dir: Path, verifier_dir: str = "test") -> None:
    _write(
        task_dir / "task.toml",
        f"""
schema_version = "1.3"
artifacts = ["/tmp/output.txt"]

[task]
name = "harbor/{task_dir.name}"
description = "Synthetic Harbor task."

[metadata]
difficulty = "easy"

[agent]
timeout_sec = 10.0

[environment]
build_timeout_sec = 42.0
cpus = 1
memory_mb = 2048

[verifier]
directory = "{verifier_dir}"
timeout_sec = 5.0
""".lstrip(),
    )


def _recording_job(job_dir: Path):
    class RecordingJob:
        create_calls = 0
        run_calls = 0

        def __init__(self, config) -> None:
            self.config = config
            self.job_dir = job_dir

        @classmethod
        async def create(cls, config):
            cls.create_calls += 1
            job_dir.mkdir(parents=True, exist_ok=True)
            return cls(config)

        async def run(self):
            type(self).run_calls += 1
            return SimpleNamespace(id="job-id", stats=None)

    return RecordingJob


class _BlockingProcess:
    def __init__(self) -> None:
        self.returncode = None
        self.communicate_calls = 0
        self.killed = False
        self.started = asyncio.Event()

    async def communicate(self, _input=None):
        self.communicate_calls += 1
        if self.communicate_calls == 1:
            self.started.set()
            await asyncio.Event().wait()
        self.returncode = -9
        return b"", b""

    def kill(self) -> None:
        self.killed = True


def test_harbor_dataset_from_path_maps_task_output(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "harbor-dataset"
    task_dir = dataset_dir / "task-a"
    _write_task_config(task_dir)
    _write(task_dir / "instruction.md", "Solve the task.\n")
    _write(task_dir / "README.md", "README text.\n")
    _write(task_dir / "environment" / "docker-compose.yaml", "services: {}\n")
    _write(task_dir / "environment" / "nested" / "ignored.txt", "nested\n")
    _write(task_dir / "test" / "test.sh", "echo 1 > /logs/verifier/reward.json\n")
    _write(task_dir / "solution" / "solution.sh", "touch /tmp/output.txt\n")

    dataset = HarborDataset.from_path(dataset_dir)

    environment_description = (
        "Harbor task environment directory. Contains the container definition and supporting files Harbor uses "
        "to create the task environment, such as Dockerfile, docker-compose.yaml, singularity-compose.yaml, "
        "and dependency files."
    )
    verifier_description = (
        "Harbor verifier tests directory. Harbor copies this directory into the task environment at /tests "
        "after the agent phase, discovers test.{sh,ps1,cmd,bat}, and expects rewards under /logs/verifier "
        "as reward.txt or reward.json."
    )
    oracle_description = (
        "Harbor oracle solution directory. Harbor's OracleAgent copies this directory into the task environment "
        "at /solution and discovers solve.{sh,ps1,cmd,bat} as the reference solution script."
    )
    readme_ref = ResourceRef(uri=(task_dir / "README.md").resolve().as_uri(), description="Task README.")
    expected_config = {
        "schema_version": "1.3",
        "artifacts": ["/tmp/output.txt"],
        "task": {
            "name": "harbor/task-a",
            "description": "Synthetic Harbor task.",
        },
        "metadata": {"difficulty": "easy"},
        "agent": {"timeout_sec": 10.0},
        "environment": {
            "build_timeout_sec": 42.0,
            "cpus": 1,
            "memory_mb": 2048,
        },
        "verifier": {
            "directory": "test",
            "timeout_sec": 5.0,
        },
    }
    expected_task = Task(
        uri=task_dir.resolve().as_uri(),
        description="Harbor task root directory.",
        id="task-a",
        inputs={
            "instruction": "Solve the task.\n",
            "config": expected_config,
            "readme": readme_ref,
        },
        resources={
            "instruction": ResourceRef(
                uri=(task_dir / "instruction.md").resolve().as_uri(),
                description="Task instruction shown to the benchmark agent.",
            ),
            "readme": readme_ref,
            "task_dir": ResourceRef(uri=task_dir.resolve().as_uri(), description="Harbor task root directory."),
            "task_config": ResourceRef(
                uri=(task_dir / "task.toml").resolve().as_uri(),
                description="Harbor task configuration file.",
            ),
            "environment_dir": ResourceRef(
                uri=(task_dir / "environment").resolve().as_uri(),
                description=environment_description,
            ),
            "verifier_dir": ResourceRef(uri=(task_dir / "test").resolve().as_uri(), description=verifier_description),
            "oracle_dir": ResourceRef(uri=(task_dir / "solution").resolve().as_uri(), description=oracle_description),
        },
        metric_specs={
            "reward": MetricSpec(
                name="reward",
                description="Harbor verifier reward emitted for harbor/task-a.",
                ref=ResourceRef(uri=(task_dir / "test").resolve().as_uri(), description=verifier_description),
            )
        },
    )

    assert dataset.id == "harbor-dataset"
    assert dataset.source == ResourceRef(
        uri=dataset_dir.resolve().as_uri(),
        description="Harbor dataset root directory.",
    )
    assert dataset.tasks == [expected_task]
    assert dataset.metadata == {}


def test_harbor_dataset_from_plain_path_ref_and_sparse_task_output(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset-root"
    ignored_dir = dataset_dir / "not-a-task"
    ignored_dir.mkdir(parents=True)
    task_dir = dataset_dir / "task-b"
    _write(task_dir / "task.toml", "")
    _write(task_dir / "readme.md", "lowercase readme\n")

    dataset = HarborDataset.from_ref(DatasetRef(uri=str(dataset_dir), metadata={}))

    readme_ref = ResourceRef(uri=(task_dir / "readme.md").resolve().as_uri(), description="Task README.")
    expected_task = Task(
        uri=task_dir.resolve().as_uri(),
        description="Harbor task root directory.",
        id="task-b",
        inputs={"readme": readme_ref},
        resources={
            "readme": readme_ref,
            "task_dir": ResourceRef(uri=task_dir.resolve().as_uri(), description="Harbor task root directory."),
            "task_config": ResourceRef(
                uri=(task_dir / "task.toml").resolve().as_uri(),
                description="Harbor task configuration file.",
            ),
        },
        metric_specs={
            "reward": MetricSpec(
                name="reward",
                description="Harbor verifier reward emitted for this task.",
            )
        },
    )

    assert dataset.id == "dataset-root"
    assert dataset.source == ResourceRef(
        uri=dataset_dir.resolve().as_uri(),
        description="Harbor dataset root directory.",
    )
    assert dataset.tasks == [expected_task]
    assert dataset.metadata == {}


def test_harbor_dataset_from_ref_selects_task_ids(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset-root"
    for task_id in ("task-c", "task-a", "task-b"):
        _write(dataset_dir / task_id / "task.toml", "")

    dataset = HarborDataset.from_ref(
        DatasetRef(
            uri=str(dataset_dir),
            metadata={"id": "canonical-suite", "task_ids": ["task-b", "task-a"]},
        )
    )

    assert [task.id for task in dataset.list_tasks()] == ["task-a", "task-b"]
    assert dataset.id == subset_dataset_id("canonical-suite", ["task-a", "task-b"])
    assert dataset.source == ResourceRef(
        uri=dataset_dir.resolve().as_uri(),
        description="Harbor dataset root directory.",
    )


def test_harbor_dataset_from_ref_rejects_missing_task_ids(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset-root"
    _write(dataset_dir / "task-a" / "task.toml", "")

    with pytest.raises(ValueError, match=r"Task id\(s\) not found.*task-missing"):
        HarborDataset.from_ref(
            DatasetRef(
                uri=str(dataset_dir),
                metadata={"task_ids": ["task-a", "task-missing"]},
            )
        )


@pytest.mark.parametrize(
    "task_ids",
    ["task-a", [], ["task-a", 7], [""], ["task-a", "task-a"]],
    ids=["not-list", "empty", "non-string", "empty-string", "duplicate"],
)
def test_harbor_dataset_from_ref_validates_task_ids(tmp_path: Path, task_ids: object) -> None:
    dataset_dir = tmp_path / "dataset-root"
    _write(dataset_dir / "task-a" / "task.toml", "")

    with pytest.raises(ValueError, match="task_ids"):
        HarborDataset.from_ref(
            DatasetRef(
                uri=str(dataset_dir),
                metadata={"task_ids": task_ids},  # type: ignore[dict-item]
            )
        )


def test_harbor_dataset_maps_step_edge_cases(tmp_path: Path) -> None:
    task_dir = tmp_path / "dataset" / "step-edge-task"
    _write(
        task_dir / "task.toml",
        """
[task]
name = "plain-task-name"

[[steps]]

[[steps]]
name = ""

[[steps]]
name = "missing-instruction"
""".lstrip(),
    )

    dataset = HarborDataset.from_path(task_dir.parent)

    expected_task = Task(
        uri=task_dir.resolve().as_uri(),
        description="Harbor task root directory.",
        id="step-edge-task",
        inputs={
            "steps": [
                {
                    "name": "missing-instruction",
                    "instruction": None,
                    "config": {"name": "missing-instruction"},
                }
            ],
            "instruction": "",
            "config": {
                "task": {"name": "plain-task-name"},
                "steps": [{}, {"name": ""}, {"name": "missing-instruction"}],
            },
        },
        resources={
            "task_dir": ResourceRef(uri=task_dir.resolve().as_uri(), description="Harbor task root directory."),
            "task_config": ResourceRef(
                uri=(task_dir / "task.toml").resolve().as_uri(),
                description="Harbor task configuration file.",
            ),
        },
        metric_specs={
            "reward": MetricSpec(
                name="reward",
                description="Harbor verifier reward emitted for plain-task-name.",
            )
        },
    )

    assert dataset.tasks == [expected_task]


def test_harbor_dataset_from_ref_and_multistep_output(tmp_path: Path) -> None:
    task_dir = tmp_path / "dataset" / "multi-step-task"
    _write(
        task_dir / "task.toml",
        """
version = "1.0"

[[steps]]
name = "create-file"

[steps.agent]
timeout_sec = 10.0

[[steps]]
name = "append-content"

[steps.verifier]
timeout_sec = 5.0
""".lstrip(),
    )
    _write(task_dir / "steps" / "create-file" / "instruction.md", "Create a file.\n")
    _write(task_dir / "steps" / "append-content" / "instruction.md", "Append content.\n")
    _write(task_dir / "tests" / "test.sh", "echo 1 > /logs/verifier/reward.json\n")

    dataset = HarborDataset.from_ref(
        DatasetRef(
            uri=task_dir.parent.resolve().as_uri(),
            metadata={"id": "custom-id"},
        )
    )

    verifier_description = (
        "Harbor verifier tests directory. Harbor copies this directory into the task environment at /tests "
        "after the agent phase, discovers test.{sh,ps1,cmd,bat}, and expects rewards under /logs/verifier "
        "as reward.txt or reward.json."
    )
    steps_description = (
        "Harbor multi-step task directory. Contains one subdirectory per [[steps]] entry; each step can provide "
        "instruction.md plus step-specific tests/ and solution/ directories that Harbor uses like the top-level "
        "verifier and oracle directories."
    )
    expected_config = {
        "version": "1.0",
        "steps": [
            {"name": "create-file", "agent": {"timeout_sec": 10.0}},
            {"name": "append-content", "verifier": {"timeout_sec": 5.0}},
        ],
    }
    expected_task = Task(
        uri=task_dir.resolve().as_uri(),
        description="Harbor task root directory.",
        id="multi-step-task",
        inputs={
            "steps": [
                {
                    "name": "create-file",
                    "instruction": "Create a file.",
                    "config": {"name": "create-file", "agent": {"timeout_sec": 10.0}},
                },
                {
                    "name": "append-content",
                    "instruction": "Append content.",
                    "config": {"name": "append-content", "verifier": {"timeout_sec": 5.0}},
                },
            ],
            "instruction": (
                "## Step 1: create-file\n\nCreate a file.\n\n---\n\n## Step 2: append-content\n\nAppend content."
            ),
            "config": expected_config,
        },
        resources={
            "step_1_instruction": ResourceRef(
                uri=(task_dir / "steps" / "create-file" / "instruction.md").resolve().as_uri(),
                description="Instruction for Harbor task step create-file.",
            ),
            "step_2_instruction": ResourceRef(
                uri=(task_dir / "steps" / "append-content" / "instruction.md").resolve().as_uri(),
                description="Instruction for Harbor task step append-content.",
            ),
            "task_dir": ResourceRef(uri=task_dir.resolve().as_uri(), description="Harbor task root directory."),
            "task_config": ResourceRef(
                uri=(task_dir / "task.toml").resolve().as_uri(),
                description="Harbor task configuration file.",
            ),
            "verifier_dir": ResourceRef(uri=(task_dir / "tests").resolve().as_uri(), description=verifier_description),
            "steps_dir": ResourceRef(uri=(task_dir / "steps").resolve().as_uri(), description=steps_description),
        },
        metric_specs={
            "reward": MetricSpec(
                name="reward",
                description="Harbor verifier reward emitted for this task.",
                ref=ResourceRef(uri=(task_dir / "tests").resolve().as_uri(), description=verifier_description),
            )
        },
    )

    assert dataset.id == "custom-id"
    assert dataset.source == ResourceRef(
        uri=task_dir.parent.resolve().as_uri(),
        description="Harbor dataset root directory.",
    )
    assert dataset.tasks == [expected_task]
    assert dataset.metadata == {}

    subset = dataset.subset(["multi-step-task"])
    assert subset.id == subset_dataset_id("custom-id", ["multi-step-task"])
    assert subset.tasks == [expected_task]


def test_harbor_dataset_rejects_invalid_refs_and_paths(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Harbor dataset path not found"):
        HarborDataset.from_path(tmp_path / "missing")

    file_path = tmp_path / "not-a-directory"
    file_path.write_text("not a dataset", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        HarborDataset.from_path(file_path)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="contains no Harbor task directories"):
        HarborDataset.from_path(empty_dir)

    # Harbor reads task.toml as a file, so a directory by that name is no task of ours either.
    (empty_dir / "task-a" / "task.toml").mkdir(parents=True)
    with pytest.raises(ValueError, match="contains no Harbor task directories"):
        HarborDataset.from_path(empty_dir)

    with pytest.raises(ValueError, match="metadata field 'id' must be a string"):
        HarborDataset.from_ref(DatasetRef(uri=str(tmp_path), metadata={"id": 1}))

    with pytest.raises(ValueError, match="Harbor dataset reference file URI must be local"):
        HarborDataset.from_ref(DatasetRef(uri="file://remote-host/tmp/dataset"))

    with pytest.raises(ValueError, match="URI scheme 's3'"):
        HarborDataset.from_ref(DatasetRef(uri="s3://bucket/dataset"))


def test_task_directory_is_a_template_not_a_dataset(tmp_path: Path) -> None:
    """Harbor's job config enumerates the task directories a dataset holds, and
    nothing else, so only a template reads its own directory as one task."""
    task_dir = tmp_path / "train"
    _write(task_dir / "task.toml", "")

    with pytest.raises(ValueError, match="itself a task directory") as exc_info:
        HarborDataset.from_path(task_dir)
    assert str(task_dir) in str(exc_info.value)

    template = HarborDataset.from_path(task_dir, single_task=True)

    assert [task.id for task in template.list_tasks()] == ["train"]


def test_harbor_dataset_rejects_missing_task_ids(tmp_path: Path) -> None:
    task_dir = tmp_path / "dataset" / "task-a"
    _write(task_dir / "task.toml", "")
    dataset = HarborDataset.from_path(task_dir.parent)

    with pytest.raises(ValueError, match="Task id not found"):
        dataset.get_task("missing")

    with pytest.raises(ValueError, match="Task id\\(s\\) not found"):
        dataset.subset(["missing"])


@pytest.mark.asyncio
async def test_harbor_trial_metric_spec_uses_task_verifier_dir(tmp_path: Path) -> None:
    task_dir = tmp_path / "dataset" / "task-a"
    _write(task_dir / "task.toml", "")
    _write(task_dir / "tests" / "test.sh", "echo reward")

    trial_dir = tmp_path / "job" / "task-a__0"
    _write_json(
        trial_dir / "result.json",
        {
            "task_name": "terminal-bench/task-a",
            "trial_name": "task-a__0",
            "task_id": {"path": str(task_dir.resolve())},
            "verifier_result": {"rewards": {"reward": 0.5}},
            "exception_info": None,
        },
    )
    _write(trial_dir / "verifier" / "reward.txt", "0.5")

    trials = await HarborNativeOutcomeEvaluator()._trials_from_dir(
        tmp_path / "job",
        [Task(id="task-a", metric_specs={"reward": MetricSpec(name="reward", description="reward")})],
    )

    verifier_description = (
        "Harbor verifier tests directory. Harbor copies this directory into the task environment at /tests "
        "after the agent phase, discovers test.{sh,ps1,cmd,bat}, and expects rewards under /logs/verifier "
        "as reward.txt or reward.json."
    )
    metric_spec = MetricSpec(
        name="reward",
        description="Harbor verifier reward emitted for terminal-bench/task-a.",
        ref=ResourceRef(uri=(task_dir / "tests").resolve().as_uri(), description=verifier_description),
    )
    assert trials == [
        TrialResult(
            id="task-a__0",
            task_id="task-a",
            attempt=0,
            status="completed",
            resources={
                "trial_dir": ResourceRef(
                    uri=trial_dir.resolve().as_uri(),
                    description=(
                        "Harbor trial output directory for one task attempt. Contains config.json, result.json, "
                        "trial.log, agent logs, verifier logs, and collected artifacts."
                    ),
                ),
                "result": ResourceRef(
                    uri=(trial_dir / "result.json").resolve().as_uri(),
                    description=(
                        "Harbor trial result JSON. Contains task and trial identifiers, agent info, verifier rewards, "
                        "exception info, phase timings, and token or cost usage."
                    ),
                ),
                "log:verifier/reward.txt": ResourceRef(
                    uri=(trial_dir / "verifier" / "reward.txt").resolve().as_uri(),
                    description=(
                        "Verifier scalar reward file written under /logs/verifier. Harbor parses this file as the "
                        "reward metric."
                    ),
                ),
            },
            metrics={
                "reward": MetricResult(
                    name="reward",
                    value=0.5,
                    spec=metric_spec,
                )
            },
        )
    ]


@pytest.mark.asyncio
async def test_harbor_evaluator_runs_job_and_maps_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evaluator = HarborNativeOutcomeEvaluator()
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    dataset_dir = tmp_path / "dataset"
    task_a = dataset_dir / "task-a"
    task_b = dataset_dir / "task-b"
    _write(task_a / "task.toml", "")
    _write(task_a / "test" / "test.sh", "echo 1")
    _write(task_b / "task.toml", "")
    harbor_dataset = HarborDataset.from_path(dataset_dir)

    job_dir = tmp_path / "jobs" / "agent-0-validation"
    trial_a = job_dir / "task-a__0"
    _write_json(
        trial_a / "result.json",
        {
            "task_name": "harbor/task-a",
            "trial_name": "task-a__0",
            "trial_uri": trial_a.resolve().as_uri(),
            "task_id": {"path": str(task_a.resolve())},
            "verifier_result": {"rewards": {"reward": 1.0}},
            "exception_info": None,
        },
    )
    _write(trial_a / "config.json", "{}")
    _write(trial_a / "trial.log", "ok")
    _write(trial_a / "agent" / "setup" / "stdout.txt", "setup")
    _write(trial_a / "agent" / "command-0" / "stdout.txt", "command")
    _write(trial_a / "verifier" / "reward.txt", "1.0")
    _write(trial_a / "verifier" / "test-stdout.txt", "stdout")
    _write(trial_a / "verifier" / "test-stderr.txt", "stderr")
    trace_path = trial_a / "artifacts" / "traces" / "trace.jsonl"
    _write(trace_path, "{}")
    _write(trial_a / "artifacts" / "logs" / "artifacts" / "output.txt", "published")
    _write(trial_a / "artifacts" / "manifest.json", "[]")

    trial_b = job_dir / "task-b__1"
    _write_json(
        trial_b / "result.json",
        {
            "task_name": "harbor/task-b",
            "trial_name": "task-b__1",
            "trial_uri": trial_b.resolve().as_uri(),
            "verifier_result": None,
            "exception_info": {
                "exception_type": "ValueError",
                "exception_message": "bad task",
                "exception_traceback": "traceback",
            },
        },
    )

    trial_c = job_dir / "task-c__abc"
    _write_json(
        trial_c / "result.json",
        {
            "trial_name": "task-c__abc",
            "trial_uri": trial_c.resolve().as_uri(),
            "verifier_result": None,
            "exception_info": None,
        },
    )
    _write_json(trial_c / "verifier" / "reward.json", {"reward": 0.25})

    trial_d = job_dir / "task-d__2"
    _write_json(
        trial_d / "result.json",
        {
            "task_name": "harbor/task-d",
            "trial_name": "task-d__2",
            "trial_uri": trial_d.resolve().as_uri(),
            "verifier_result": None,
            "exception_info": None,
        },
    )
    _write(trial_d / "verifier" / "reward.txt", "0.75")

    (job_dir / "not-a-trial").mkdir(parents=True)

    class FakeStats:
        def model_dump(self, mode: str) -> dict:
            return {
                "evals": {
                    "agent__dataset": {
                        "metrics": [{"mean": 0.5}],
                        "reward_stats": {},
                        "exception_stats": {},
                    }
                }
            }

    class FakeJob:
        created_config = None

        def __init__(self, config) -> None:
            self.config = config
            self.job_dir = job_dir

        @classmethod
        async def create(cls, config):
            cls.created_config = config
            return cls(config)

        async def run(self):
            return SimpleNamespace(id="job-id", stats=FakeStats())

    monkeypatch.setattr("experimenter.experimenter.components.evaluator.harbor_native.Job", FakeJob)

    result = await evaluator.run(
        agent=tmp_path / "agent",
        dataset=harbor_dataset,
        options=HarborEvaluatorConfig(
            import_path="harbor_wrapper:WrappedAgent",
            jobs_dir=tmp_path / "jobs",
            allowed_hosts=["inference.example.com"],
        ),
    )

    assert result.id == "agent-dataset"
    assert result.aggregate_metrics["reward"] == pytest.approx(2 / 4)
    assert str((tmp_path / "agent").resolve()) not in sys.path
    assert "harbor_wrapper" not in sys.modules
    config = FakeJob.created_config
    assert config is not None
    assert config.agents[0].import_path.startswith("_experimenter_eval_agents.")
    assert config.agents[0].import_path.endswith(".harbor_wrapper:WrappedAgent")
    assert config.agents[0].extra_allowed_hosts == ["inference.example.com"]
    assert config.environment.extra_allowed_hosts == []
    assert config.environment.force_build is True
    assert config.datasets[0].path == dataset_dir.resolve()
    assert config.datasets[0].task_names == ["task-a", "task-b"]
    trace_artifacts = [
        artifact
        for artifact in config.artifacts
        if isinstance(artifact, ArtifactConfig) and artifact.destination == "traces"
    ]
    assert [artifact.source for artifact in trace_artifacts] == ["/workspace/traces"]
    # Verifiers read traces from TRACE_DIR; without it every trace-based metric scores blind.
    assert config.verifier.env == {"TRACE_DIR": "/workspace/traces"}
    # The agent under test reads the same path it is collected from, so a wrapper never
    # has to hardcode a literal the evaluator is free to override.
    assert config.agents[0].env["TRACE_DIR"] == "/workspace/traces"

    first_trial = result.trials[0]
    assert first_trial.id == "task-a__0"
    assert first_trial.task_id == "task-a"
    assert first_trial.attempt == 0
    assert first_trial.status == "completed"
    assert first_trial.metrics["reward"].value == 1.0
    assert first_trial.metrics["reward"].spec is not None
    assert first_trial.metrics["reward"].spec.ref is not None
    assert first_trial.metrics["reward"].spec.ref.uri == (task_a / "test").resolve().as_uri()
    assert first_trial.trace is not None
    assert first_trial.trace.uri == trace_path.resolve().as_uri()
    assert set(first_trial.resources) >= {
        "artifact:logs/artifacts/output.txt",
        "artifact:manifest.json",
        "config",
        "log:agent/command-0/stdout.txt",
        "log:agent/setup/stdout.txt",
        "log:trial.log",
        "log:verifier/reward.txt",
        "log:verifier/test-stderr.txt",
        "log:verifier/test-stdout.txt",
        "result",
        "trace:traces/trace.jsonl",
        "trial_dir",
    }
    expected_resource_descriptions = {
        "trial_dir": (
            "Harbor trial output directory for one task attempt. Contains config.json, result.json, trial.log, agent "
            "logs, verifier logs, and collected artifacts."
        ),
        "config": (
            "Harbor trial configuration snapshot. Records the task, agent, environment, verifier, artifact collection, "
            "and job id used for this attempt."
        ),
        "result": (
            "Harbor trial result JSON. Contains task and trial identifiers, agent info, verifier rewards, exception "
            "info, phase timings, and token or cost usage."
        ),
        "trace:traces/trace.jsonl": "Agent execution OTLP or NOOA journal trace JSONL for traces/trace.jsonl.",
        "log:agent/command-0/stdout.txt": "Agent command stdout captured while Harbor runs the benchmark agent.",
        "log:agent/setup/stdout.txt": (
            "Agent setup stdout captured while Harbor uploads the agent and installs dependencies."
        ),
        "log:trial.log": (
            "Harbor trial orchestration log covering environment setup, agent execution, verifier execution, artifact "
            "collection, and cleanup."
        ),
        "log:verifier/reward.txt": (
            "Verifier scalar reward file written under /logs/verifier. Harbor parses this file as the reward metric."
        ),
        "log:verifier/test-stderr.txt": (
            "Verifier stderr captured while Harbor runs the task tests from the /tests directory."
        ),
        "log:verifier/test-stdout.txt": (
            "Verifier stdout captured while Harbor runs the task tests from the /tests directory."
        ),
        "artifact:manifest.json": (
            "Harbor artifact manifest. Lists collected artifact files and the environment paths they were copied from."
        ),
        "artifact:logs/artifacts/output.txt": "Collected Harbor artifact logs/artifacts/output.txt.",
    }
    assert {key: first_trial.resources[key].description for key in expected_resource_descriptions} == (
        expected_resource_descriptions
    )

    second_trial = result.trials[1]
    assert second_trial.id == "task-b__1"
    assert second_trial.status == "failed"
    assert second_trial.error == {
        "type": "ValueError",
        "message": "bad task",
        "traceback": "traceback",
    }

    third_trial = result.trials[2]
    assert third_trial.id == "task-c__abc"
    assert third_trial.task_id == "task-c"
    assert third_trial.attempt is None
    assert third_trial.metrics["reward"].value == 0.25
    assert third_trial.metrics["reward"].spec is not None
    assert third_trial.metrics["reward"].spec.ref is not None
    assert third_trial.metrics["reward"].spec.ref.uri == (trial_c / "verifier").resolve().as_uri()
    assert (
        third_trial.resources["log:verifier/reward.json"].uri
        == (trial_c / "verifier" / "reward.json").resolve().as_uri()
    )

    fourth_trial = result.trials[3]
    assert fourth_trial.id == "task-d__2"
    assert fourth_trial.metrics["reward"].value == 0.75


@pytest.mark.asyncio
async def test_harbor_evaluator_rejects_invalid_python_verifiers_before_job_create(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    dataset_dir = tmp_path / "dataset"
    invalid_source = "def check():\n    try:\n        pass\n"
    for task_id in ("task-a", "task-b"):
        task_dir = dataset_dir / task_id
        _write(task_dir / "task.toml", "")
        _write(task_dir / "tests" / "check_tool_hallucination.py", invalid_source)

    dataset = HarborDataset.from_path(dataset_dir)
    fake_job = _recording_job(tmp_path / "jobs" / "preflight")
    monkeypatch.setattr("experimenter.experimenter.components.evaluator.harbor_native.Job", fake_job)
    parse_calls = 0
    original_parse = ast.parse

    def counting_parse(source, *args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return original_parse(source, *args, **kwargs)

    monkeypatch.setattr(ast, "parse", counting_parse)

    with pytest.raises(HarborVerifierValidationError) as exc_info:
        await HarborNativeOutcomeEvaluator()._run(agent_dir, dataset, HarborEvaluatorConfig())

    message = str(exc_info.value)
    assert "task 'task-a'" in message
    assert "task 'task-b'" in message
    assert message.count("check_tool_hallucination.py:3:13") == 2
    assert "SyntaxError: expected 'except' or 'finally' block" in message
    assert parse_calls == 1
    assert fake_job.create_calls == 0
    assert fake_job.run_calls == 0


@pytest.mark.asyncio
async def test_validate_rejects_verifier_evidence_that_cannot_resolve_in_the_container(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    blind_source = (
        "import pathlib\n"
        'instruction = pathlib.Path("/tests/instruction.md").read_text()\n'
        'climbed = pathlib.Path("/tests/../instruction.md").read_text()\n'
        'expected = pathlib.Path("/tests/expected.txt").read_text()\n'
    )
    _write(dataset_dir / "blind" / "task.toml", "")
    _write(dataset_dir / "blind" / "tests" / "check_coverage.py", blind_source)
    _write(dataset_dir / "blind" / "tests" / "expected.txt", "40\n")
    _write(dataset_dir / "blind" / "instruction.md", "Total the hours.\n")

    with pytest.raises(HarborVerifierValidationError) as exc_info:
        await HarborDataset.from_path(dataset_dir).validate()

    message = str(exc_info.value)
    # instruction.md sits beside the task, not in tests/, so /tests/instruction.md is empty
    # at run time, and climbing to it with .. reaches it on the host but not in the
    # container. expected.txt is in tests/, which Harbor does mount, so it must pass.
    assert "check_coverage.py:2: reads /tests/instruction.md, which no file provides" in message
    assert "check_coverage.py:3: reads /tests/../instruction.md, which no file provides" in message
    assert "expected.txt" not in message


@pytest.mark.asyncio
async def test_validate_rejects_a_verifier_that_defaults_instead_of_raising_on_a_failed_read(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    swallowing_source = (
        "import pathlib\n"
        "def read_text(path):\n"
        "    try:\n"
        "        return path.read_text(encoding='utf-8')\n"
        "    except Exception:\n"
        '        return ""\n'
        "def find_total(rows):\n"
        "    try:\n"
        "        return rows['total']\n"
        "    except KeyError:\n"
        "        return None\n"
    )
    _write(dataset_dir / "swallows" / "task.toml", "")
    _write(dataset_dir / "swallows" / "tests" / "check_coverage.py", swallowing_source)

    with pytest.raises(HarborVerifierValidationError) as exc_info:
        await HarborDataset.from_path(dataset_dir).validate()

    message = str(exc_info.value)
    # An empty string stands in for the file that was never read, and every metric
    # computed from it reports a measurement that never happened. A handler naming the
    # exception it expects is a deliberate sentinel, not a swallowed read.
    assert "check_coverage.py:6: catches every exception and returns ''" in message
    assert message.count("catches every exception") == 1


@pytest.mark.asyncio
async def test_validate_accepts_a_verifier_reading_evidence_the_task_ships(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    source = (
        "import os, pathlib\n"
        'rubric = pathlib.Path("/tests/judge_rubric.md").read_text()\n'
        'traces = pathlib.Path(os.environ["TRACE_DIR"])\n'
    )
    _write(dataset_dir / "sighted" / "task.toml", "")
    _write(dataset_dir / "sighted" / "tests" / "check_coverage.py", source)
    _write(dataset_dir / "sighted" / "tests" / "judge_rubric.md", "Answer states the total.\n")

    await HarborDataset.from_path(dataset_dir).validate()


@pytest.mark.asyncio
async def test_validate_accepts_a_verifier_that_only_names_a_missing_tests_path_in_prose(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    # The contract names /tests/instruction.md to rule it out, so a verifier explaining
    # why it reads something else quotes that path without ever opening it.
    python_source = (
        '"""Score the total. The instruction is a prompt, not /tests/instruction.md."""\n'
        "import os, pathlib\n"
        "# Nothing provides /tests/instruction.md, so the rubric carries the reference.\n"
        'rubric = pathlib.Path("/tests/judge_rubric.md").read_text()\n'
        'traces = pathlib.Path(os.environ["TRACE_DIR"])\n'
    )
    shell_source = "#!/usr/bin/env bash\n# /tests/instruction.md is never mounted.\npython /tests/check_coverage.py\n"
    _write(dataset_dir / "prose" / "task.toml", "")
    _write(dataset_dir / "prose" / "tests" / "check_coverage.py", python_source)
    _write(dataset_dir / "prose" / "tests" / "test.sh", shell_source)
    _write(dataset_dir / "prose" / "tests" / "judge_rubric.md", "Answer states the total.\n")

    await HarborDataset.from_path(dataset_dir).validate()


def test_python_findings_report_recursion_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_recursion_error(_source, **_kwargs):
        raise RecursionError("maximum recursion depth exceeded during compilation")

    monkeypatch.setattr(ast, "parse", raise_recursion_error)

    failure, swallowed, references = _python_findings("deeply nested source", tmp_path / "check.py")

    assert swallowed == []
    assert references == []
    assert failure is not None
    assert failure.error == "RecursionError: maximum recursion depth exceeded during compilation"
    assert failure.line is None
    assert failure.column is None


@pytest.mark.asyncio
async def test_shell_syntax_failure_kills_process_on_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    process = _BlockingProcess()
    process_args = []
    process_options = {}

    async def create_process(*_args, **_kwargs):
        process_args.extend(_args)
        process_options.update(_kwargs)
        return process

    monkeypatch.setenv("NVIDIA_API_KEY", "secret")
    monkeypatch.setattr("asyncio.create_subprocess_exec", create_process)
    monkeypatch.setattr(
        "experimenter.experimenter.components.evaluator.harbor._SHELL_SYNTAX_TIMEOUT_SEC",
        0.01,
    )

    with pytest.raises(TimeoutError):
        await _shell_syntax_failure("echo valid\n")

    assert process.killed
    assert process.communicate_calls == 2
    assert "-n" in process_args
    assert process_options["env"] == {"LC_ALL": "C", "PATH": os.defpath, "SHELLOPTS": "noexec"}
    assert "NVIDIA_API_KEY" not in process_options["env"]


@pytest.mark.asyncio
async def test_shell_noexec_environment_prevents_execution_without_n_flag() -> None:
    bash_path = shutil.which("bash", path=os.defpath)
    assert bash_path is not None
    process = await asyncio.create_subprocess_exec(
        bash_path,
        "--noprofile",
        "--norc",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={"LC_ALL": "C", "PATH": os.defpath, "SHELLOPTS": "noexec"},
    )

    stdout, _ = await process.communicate(b"printf 'EXECUTED\\n'\n")

    assert process.returncode == 0
    assert stdout == b""


@pytest.mark.asyncio
async def test_shell_syntax_failure_kills_process_on_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    process = _BlockingProcess()

    async def create_process(*_args, **_kwargs):
        return process

    monkeypatch.setattr("asyncio.create_subprocess_exec", create_process)

    validation = asyncio.create_task(_shell_syntax_failure("echo valid\n"))
    await process.started.wait()
    validation.cancel()

    with pytest.raises(asyncio.CancelledError):
        await validation

    assert process.killed
    assert process.communicate_calls == 2


@pytest.mark.asyncio
async def test_harbor_evaluator_accepts_valid_python_verifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    task_dir = tmp_path / "dataset" / "task-a"
    _write(task_dir / "task.toml", "")
    _write(task_dir / "tests" / "check.py", "def check():\n    return True\n")
    dataset = HarborDataset.from_path(task_dir.parent)
    fake_job = _recording_job(tmp_path / "jobs" / "valid-python")
    monkeypatch.setattr("experimenter.experimenter.components.evaluator.harbor_native.Job", fake_job)

    trials = await HarborNativeOutcomeEvaluator()._run(agent_dir, dataset, HarborEvaluatorConfig())

    assert trials == []
    assert fake_job.create_calls == 1
    assert fake_job.run_calls == 1


@pytest.mark.asyncio
async def test_harbor_evaluator_rejects_invalid_configured_test_sh_before_job_create(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    task_dir = tmp_path / "dataset" / "task-a"
    _write_task_config(task_dir, verifier_dir="test")
    _write(task_dir / "tests" / "test.sh", "echo ignored\n")
    _write(task_dir / "test" / "test.sh", "if true; then\n  echo broken\n")
    dataset = HarborDataset.from_path(task_dir.parent)
    fake_job = _recording_job(tmp_path / "jobs" / "invalid-shell")
    monkeypatch.setattr("experimenter.experimenter.components.evaluator.harbor_native.Job", fake_job)

    with pytest.raises(HarborVerifierValidationError) as exc_info:
        await HarborNativeOutcomeEvaluator()._run(agent_dir, dataset, HarborEvaluatorConfig())

    message = str(exc_info.value)
    assert "task 'task-a'" in message
    assert str((task_dir / "test" / "test.sh").resolve()) in message
    assert "syntax error" in message
    assert fake_job.create_calls == 0
    assert fake_job.run_calls == 0


@pytest.mark.asyncio
async def test_harbor_evaluator_accepts_valid_legacy_test_sh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    task_dir = tmp_path / "dataset" / "task-a"
    _write(task_dir / "task.toml", "")
    _write(task_dir / "test" / "test.sh", "if true; then\n  echo valid\nfi\n")
    dataset = HarborDataset.from_path(task_dir.parent)
    fake_job = _recording_job(tmp_path / "jobs" / "valid-shell")
    monkeypatch.setattr("experimenter.experimenter.components.evaluator.harbor_native.Job", fake_job)

    trials = await HarborNativeOutcomeEvaluator()._run(agent_dir, dataset, HarborEvaluatorConfig())

    assert trials == []
    assert fake_job.create_calls == 1
    assert fake_job.run_calls == 1


@pytest.mark.asyncio
async def test_harbor_evaluator_rejects_invalid_inputs(tmp_path: Path) -> None:
    evaluator = HarborNativeOutcomeEvaluator()
    task_dir = tmp_path / "dataset" / "task-a"
    _write(task_dir / "task.toml", "")
    harbor_dataset = HarborDataset.from_path(task_dir.parent)

    with pytest.raises(ValueError, match="Dataset must be a Harbor dataset"):
        await evaluator.run(agent=tmp_path, dataset=Dataset(id="base"), options={"import_path": "agent:Agent"})

    with pytest.raises(ValueError, match="Harbor dataset source is required"):
        await evaluator.run(agent=tmp_path, dataset=HarborDataset(id="manual"), options={"import_path": "agent:Agent"})

    with pytest.raises(FileNotFoundError, match="Harbor agent path not found"):
        await evaluator.run(
            agent=tmp_path / "nonexistent",
            dataset=harbor_dataset,
            options=HarborEvaluatorConfig(),
        )


# ── harbor.py additional coverage ────────────────────────────────────────────


def test_harbor_dependency_runtime_context():
    runtime = HarborDependencyRuntime(task_path=ResourceRef(uri="file:///tmp/task", description=""))
    ctx = runtime.context()
    assert isinstance(ctx, HarborDependencyContext)


@pytest.mark.asyncio
async def test_harbor_dependency_context_enter_exit(monkeypatch):
    runtime = HarborDependencyRuntime(task_path=ResourceRef(uri="file:///tmp/task", description=""))

    async def fake_start(self):
        pass

    async def fake_stop(self):
        pass

    monkeypatch.setattr(HarborDependencyContext, "_start_harbor_runtime", fake_start)
    monkeypatch.setattr(HarborDependencyContext, "_stop_started_runtime", fake_stop)

    ctx = HarborDependencyContext(runtime)
    entered = await ctx.__aenter__()
    assert entered is runtime
    result = await ctx.__aexit__(None, None, None)
    assert result is False


@pytest.mark.asyncio
async def test_harbor_dependency_runtime_executes_through_active_context(monkeypatch):
    runtime = HarborDependencyRuntime(task_path=ResourceRef(uri="file:///tmp/task", description=""))

    class FakeChannel:
        async def execute(self, command, *, stdin, timeout):
            assert command == "cat /app/data/records.json"
            assert stdin is None
            assert timeout == 12
            return DependencyCommandResult(stdout="records", stderr="", returncode=0)

    async def fake_start(self):
        self._channel = FakeChannel()

    async def fake_stop(self):
        self._channel = None

    monkeypatch.setattr(HarborDependencyContext, "_start_harbor_runtime", fake_start)
    monkeypatch.setattr(HarborDependencyContext, "_stop_started_runtime", fake_stop)

    with pytest.raises(DependencyRuntimeError, match="not running"):
        await runtime.execute("true")

    async with runtime.context() as entered:
        result = await entered.execute("cat /app/data/records.json", timeout=12)

    assert result.stdout == "records"
    assert result.stderr == ""
    assert result.returncode == 0
    with pytest.raises(DependencyRuntimeError, match="not running"):
        await runtime.execute("true")


@pytest.mark.asyncio
async def test_harbor_dependency_context_enter_failure_calls_stop(monkeypatch):
    runtime = HarborDependencyRuntime(task_path=ResourceRef(uri="file:///tmp/task", description=""))
    stop_called = []

    async def fake_start(self):
        raise RuntimeError("start failed")

    async def fake_stop(self):
        stop_called.append(True)

    monkeypatch.setattr(HarborDependencyContext, "_start_harbor_runtime", fake_start)
    monkeypatch.setattr(HarborDependencyContext, "_stop_started_runtime", fake_stop)

    ctx = HarborDependencyContext(runtime)
    with pytest.raises(RuntimeError, match="start failed"):
        await ctx.__aenter__()
    assert stop_called


@pytest.mark.asyncio
async def test_harbor_dependency_context_aexit_suppresses_stop_error_when_exc_active(monkeypatch):
    runtime = HarborDependencyRuntime(task_path=ResourceRef(uri="file:///tmp/task", description=""))

    async def fake_start(self):
        pass

    async def fake_stop(self):
        raise RuntimeError("stop failed")

    monkeypatch.setattr(HarborDependencyContext, "_start_harbor_runtime", fake_start)
    monkeypatch.setattr(HarborDependencyContext, "_stop_started_runtime", fake_stop)

    ctx = HarborDependencyContext(runtime)
    await ctx.__aenter__()
    result = await ctx.__aexit__(ValueError, ValueError("original"), None)
    assert result is False


@pytest.mark.asyncio
async def test_harbor_dependency_context_stop_started_runtime_no_environment(monkeypatch):
    runtime = HarborDependencyRuntime(task_path=ResourceRef(uri="file:///tmp/task", description=""))
    ctx = HarborDependencyContext(runtime)
    await ctx._stop_started_runtime()


@pytest.mark.asyncio
async def test_harbor_dependency_context_stop_started_trial(monkeypatch):
    runtime = HarborDependencyRuntime(task_path=ResourceRef(uri="file:///tmp/task", description=""), delete=True)
    ctx = HarborDependencyContext(runtime)
    closed: list[bool] = []

    class FakeChannel:
        async def close(self):
            closed.append(True)

    ctx._channel = FakeChannel()
    ctx._trial_task = asyncio.create_task(asyncio.sleep(0))
    await ctx._stop_started_runtime()
    assert closed == [True]
    assert ctx._channel is None


@pytest.mark.asyncio
async def test_harbor_dependency_context_runs_commands_inside_normal_trial(tmp_path, monkeypatch):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    runtime = HarborDependencyRuntime(
        task_path=ResourceRef(uri=task_dir.resolve().as_uri(), description=""),
        force_build=True,
        allowed_hosts=("inference.example.test",),
        agent_env={"SAFE_TEST_VALUE": "present"},
    )
    captured = {}

    class FakeEnv:
        session_id = "fake-harbor-environment"

        async def upload_file(self, source, target):
            captured["instruction"] = (source.read_text(), target)

        async def exec(self, command, *, env=None, timeout_sec=None, **kwargs):
            del kwargs
            captured["exec"] = (command, env, timeout_sec)
            return SimpleNamespace(stdout="inside trial", stderr="", return_code=0)

    class FakeTrial:
        def __init__(self, config):
            self.config = config
            self.paths = SimpleNamespace(trial_dir=tmp_path / "trials" / config.trial_name)
            self.agent_environment = FakeEnv()

        async def run(self):
            module_name, attribute = self.config.agent.import_path.split(":", 1)
            adapter_type = getattr(__import__(module_name, fromlist=[attribute]), attribute)
            logs = tmp_path / "logs"
            logs.mkdir()
            adapter = adapter_type(logs_dir=logs)
            await adapter.run("the task instruction", self.agent_environment, SimpleNamespace(metadata=None))
            return SimpleNamespace(exception_info=None)

    async def fake_create(config):
        captured["config"] = config
        return FakeTrial(config)

    monkeypatch.setattr(
        "experimenter.experimenter.components.evaluator.harbor.HarborTrial.create",
        staticmethod(fake_create),
    )

    async with runtime.context() as entered:
        result = await entered.execute("pwd", timeout=12)

    config = captured["config"]
    assert config.task.path == task_dir
    assert config.agent.extra_allowed_hosts == ["inference.example.test"]
    assert config.agent.env == {"SAFE_TEST_VALUE": "present"}
    assert config.environment.force_build is True
    assert config.verifier.disable is True
    assert captured["instruction"] == ("the task instruction", "/workspace/input/instruction.md")
    assert captured["exec"] == (
        "pwd",
        {
            "EXPERIMENTER_INPUT_DIR": "/workspace/input",
            "ARTIFACTS_DIR": "/workspace/artifacts",
            "TRACE_DIR": "/workspace/traces",
        },
        12,
    )
    assert result == DependencyCommandResult(stdout="inside trial", stderr="", returncode=0)


def test_safe_identifier_empty():
    assert _safe_identifier("") == "path"


def test_safe_identifier_starts_with_digit():
    assert _safe_identifier("123abc") == "_123abc"


def test_safe_identifier_normal():
    assert _safe_identifier("hello world") == "hello_world"


@pytest.mark.parametrize(
    "import_path",
    [":SomeClass", "harbor_wrapper", "harbor_wrapper:", "harbor_wrapper:WrappedAgent:extra"],
)
def test_scoped_import_path_requires_module_and_attribute(tmp_path, import_path):
    with pytest.raises(ValueError, match="import_path must be <module>:<attribute>"):
        _scoped_import_path(tmp_path, import_path)


def test_cleanup_scoped_imports_removes_parent_attr():
    _ensure_package("_test_root_xyz.sub")
    assert "_test_root_xyz" in sys.modules
    _cleanup_scoped_imports("_test_root_xyz.sub")
    assert "_test_root_xyz" not in sys.modules


def test_trial_metric_spec_uses_trial_verifier_dir(tmp_path):
    trial_dir = tmp_path / "trial"
    verifier_dir = trial_dir / "verifier"
    verifier_dir.mkdir(parents=True)
    spec = _trial_metric_spec(trial_dir, {})
    assert spec.ref is not None
    assert spec.ref.uri == verifier_dir.resolve().as_uri()


def test_trial_metric_spec_task_dir_verifier(tmp_path):
    task_dir = tmp_path / "task"
    verifier_dir = task_dir / "tests"
    verifier_dir.mkdir(parents=True)
    trial_dir = tmp_path / "trial"
    trial_dir.mkdir()
    trial_data = {"task_id": {"path": str(task_dir)}}
    spec = _trial_metric_spec(trial_dir, trial_data)
    assert spec.ref is not None
    assert spec.ref.uri == verifier_dir.resolve().as_uri()


def test_with_trace_artifact_already_has_source():
    from harbor.models.job.config import ArtifactConfig

    existing = ArtifactConfig(source=DEFAULT_TRACE_ARTIFACT_SOURCE, destination="traces")
    result = _with_trace_artifact([existing], DEFAULT_TRACE_ARTIFACT_SOURCE)
    assert result == [existing]


def test_with_trace_artifact_already_has_destination():
    from harbor.models.job.config import ArtifactConfig

    existing = ArtifactConfig(source="/other", destination=_TRACE_ARTIFACT_DESTINATION)
    result = _with_trace_artifact([existing], DEFAULT_TRACE_ARTIFACT_SOURCE)
    assert result == [existing]


def test_with_trace_artifact_adds_when_missing():
    from harbor.models.job.config import ArtifactConfig

    other = ArtifactConfig(source="/other", destination="other")
    result = _with_trace_artifact([other], DEFAULT_TRACE_ARTIFACT_SOURCE)
    assert len(result) == 2
    assert result[0].source == DEFAULT_TRACE_ARTIFACT_SOURCE


def test_trial_error_non_dict():
    result = _trial_error("some string error")
    assert result == {"exception_info": "some string error"}


def test_trial_token_metadata_accepts_all_token_keys():
    assert _trial_token_metadata(
        {
            "agent_result": {
                "n_input_tokens": 7,
                "n_output_tokens": 3,
                "n_cache_tokens": 1,
            }
        }
    ) == {"n_input_tokens": 7, "n_output_tokens": 3, "n_cache_tokens": 1}


def test_trial_token_metadata_retains_zero_and_omits_unset_keys():
    assert _trial_token_metadata({"agent_result": {"n_input_tokens": 0}}) == {"n_input_tokens": 0}


def test_trial_token_metadata_rejects_boolean_values():
    assert _trial_token_metadata(
        {
            "agent_result": {
                "n_input_tokens": True,
                "n_output_tokens": False,
                "n_cache_tokens": 2,
            }
        }
    ) == {"n_cache_tokens": 2}


def test_trial_token_metadata_rejects_float_and_string_values():
    assert _trial_token_metadata(
        {
            "agent_result": {
                "n_input_tokens": 7.0,
                "n_output_tokens": "3",
                "n_cache_tokens": 1,
            }
        }
    ) == {"n_cache_tokens": 1}


def test_trial_token_metadata_skips_negative_values(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING):
        metadata = _trial_token_metadata(
            {
                "trial_name": "task-a__0",
                "agent_result": {"n_input_tokens": -1, "n_output_tokens": 3},
            }
        )

    assert metadata == {"n_output_tokens": 3}
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "task-a__0" in warnings[0]
    assert "n_input_tokens=-1" in warnings[0]


def test_trial_token_metadata_omits_null_values():
    assert _trial_token_metadata({"agent_result": {"n_input_tokens": None}}) == {}


def test_trial_token_metadata_omits_missing_agent_result():
    assert _trial_token_metadata({}) == {}


def test_trial_token_metadata_omits_non_dict_agent_result():
    assert _trial_token_metadata({"agent_result": ["not", "a", "mapping"]}) == {}
    assert _trial_token_metadata({"agent_result": "not a mapping"}) == {}


def test_trial_token_metadata_excludes_cost():
    assert _trial_token_metadata({"agent_result": {"n_input_tokens": 2, "cost_usd": 0.25}}) == {"n_input_tokens": 2}


def test_trial_token_metadata_sums_multi_step_values(tmp_path: Path):
    trial_dir = tmp_path / "job" / "task-a__0"
    _write_json(
        trial_dir / "result.json",
        {
            "trial_name": "task-a__0",
            "agent_result": None,
            "step_results": [
                {"agent_result": {"n_input_tokens": 4, "n_output_tokens": 1}},
                {"agent_result": {"n_input_tokens": 3, "n_output_tokens": None, "n_cache_tokens": 1}},
            ],
            "exception_info": None,
        },
    )

    trials = trials_from_job_dir(tmp_path / "job", [])

    assert len(trials) == 1
    assert trials[0].metadata == {"n_input_tokens": 7, "n_output_tokens": 1, "n_cache_tokens": 1}


def test_trial_token_metadata_sums_multi_step_zero_and_null_values():
    assert _trial_token_metadata(
        {
            "agent_result": None,
            "step_results": [
                {"agent_result": {"n_input_tokens": 0, "n_output_tokens": None}},
                {"agent_result": {"n_input_tokens": None}},
            ],
        }
    ) == {"n_input_tokens": 0}


def test_trial_token_metadata_top_level_empty_agent_result_ignores_steps():
    assert (
        _trial_token_metadata(
            {
                "agent_result": {},
                "step_results": [{"agent_result": {"n_input_tokens": 7}}],
            }
        )
        == {}
    )


def test_trials_from_job_dir_maps_token_metadata(tmp_path: Path):
    trial_dir = tmp_path / "job" / "task-a__0"
    _write_json(
        trial_dir / "result.json",
        {
            "trial_name": "task-a__0",
            "agent_result": {"n_input_tokens": 7, "n_output_tokens": 3, "n_cache_tokens": 1},
            "exception_info": None,
        },
    )

    trials = trials_from_job_dir(tmp_path / "job", [])

    assert len(trials) == 1
    assert trials[0].metadata == {"n_input_tokens": 7, "n_output_tokens": 3, "n_cache_tokens": 1}


def test_trials_from_job_dir_keeps_completed_trials_with_negative_token_value(tmp_path: Path):
    bad_trial_dir = tmp_path / "job" / "bad-task__0"
    _write_json(
        bad_trial_dir / "result.json",
        {
            "trial_name": "bad-task__0",
            "agent_result": None,
            "step_results": [
                {"agent_result": {"n_input_tokens": 4}},
                {"agent_result": {"n_input_tokens": -1, "n_output_tokens": 2}},
            ],
            "verifier_result": {"rewards": {"reward": 1.0}},
            "exception_info": None,
        },
    )
    good_trial_dir = tmp_path / "job" / "good-task__0"
    _write_json(
        good_trial_dir / "result.json",
        {
            "trial_name": "good-task__0",
            "agent_result": {"n_input_tokens": 7, "n_output_tokens": 3},
            "verifier_result": {"rewards": {"reward": 0.5}},
            "exception_info": None,
        },
    )

    trials = trials_from_job_dir(tmp_path / "job", [])

    assert [trial.id for trial in trials] == ["bad-task__0", "good-task__0"]
    assert [trial.status for trial in trials] == ["completed", "completed"]
    assert [{name: metric.value for name, metric in trial.metrics.items()} for trial in trials] == [
        {"reward": 1.0},
        {"reward": 0.5},
    ]
    assert [trial.metadata for trial in trials] == [
        {"n_input_tokens": 4, "n_output_tokens": 2},
        {"n_input_tokens": 7, "n_output_tokens": 3},
    ]


def test_trial_metrics_skips_non_numeric(tmp_path):
    spec = MetricSpec(name="reward", description="")
    result = _trial_metrics(
        tmp_path,
        {"verifier_result": {"rewards": {"reward": "not-a-number", "score": 1.0}}},
        spec,
    )
    assert "reward" not in result
    assert result["score"].value == 1.0


def test_trial_resources_fallback_artifact(tmp_path):
    unknown_file = tmp_path / "some_unknown_file.txt"
    unknown_file.write_text("data")
    resources, _trace = _trial_resources(tmp_path)
    assert "artifact:some_unknown_file.txt" in resources


def test_harbor_dataset_get_task_found(tmp_path):
    task_dir = tmp_path / "dataset" / "task-a"
    _write(task_dir / "task.toml", "")
    dataset = HarborDataset.from_path(task_dir.parent)
    task = dataset.get_task("task-a")
    assert task.id == "task-a"


@pytest.mark.asyncio
async def test_harbor_evaluator_force_rerun(tmp_path, monkeypatch):
    evaluator = HarborNativeOutcomeEvaluator()
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    task_dir = tmp_path / "dataset" / "task-a"
    _write(task_dir / "task.toml", "")
    harbor_dataset = HarborDataset.from_path(task_dir.parent)

    jobs_dir = tmp_path / "jobs"
    job_name = f"agent-{harbor_dataset.id}"
    job_dir = jobs_dir / job_name
    job_dir.mkdir(parents=True)
    (job_dir / "existing_file.txt").write_text("old result")

    rmtree_calls = []

    def fake_rmtree(path, **kwargs):
        rmtree_calls.append(path)

    monkeypatch.setattr("experimenter.experimenter.components.evaluator.harbor_native.shutil.rmtree", fake_rmtree)

    class FakeJob:
        created_config = None

        def __init__(self, config):
            self.config = config
            self.job_dir = job_dir

        @classmethod
        async def create(cls, config):
            cls.created_config = config
            return cls(config)

        async def run(self):
            return SimpleNamespace(id="job-id", stats=None)

    monkeypatch.setattr("experimenter.experimenter.components.evaluator.harbor_native.Job", FakeJob)

    trials = await evaluator._run(
        agent=agent_dir,
        dataset=harbor_dataset,
        options=HarborEvaluatorConfig(
            import_path="harbor_wrapper:WrappedAgent",
            jobs_dir=jobs_dir,
            force_rerun=True,
        ),
    )
    assert trials == []
    assert len(rmtree_calls) == 1
    assert rmtree_calls[0] == job_dir.resolve()


def test_validated_job_dir_rejects_parent_escape(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    with pytest.raises(ValueError, match="strict descendant"):
        _validated_job_dir(jobs_dir, "../outside")


@pytest.mark.asyncio
async def test_harbor_evaluator_force_rerun_rejects_job_name_outside_jobs_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluator = HarborNativeOutcomeEvaluator()
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    task_dir = tmp_path / "dataset" / "task-a"
    _write(task_dir / "task.toml", "")
    harbor_dataset = HarborDataset.from_path(task_dir.parent)

    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "keep.txt"
    marker.write_text("do not delete", encoding="utf-8")

    rmtree_calls: list[Path] = []

    def fake_rmtree(path: Path, **kwargs: object) -> None:
        rmtree_calls.append(path)

    monkeypatch.setattr(
        "experimenter.experimenter.components.evaluator.harbor_native.shutil.rmtree",
        fake_rmtree,
    )
    monkeypatch.setattr(
        "experimenter.experimenter.components.evaluator.harbor_native.Job",
        object,
    )

    with pytest.raises(ValueError, match="strict descendant"):
        await evaluator._run(
            agent=agent_dir,
            dataset=harbor_dataset,
            options=HarborEvaluatorConfig(
                import_path="harbor_wrapper:WrappedAgent",
                jobs_dir=tmp_path / "jobs",
                job_name="../outside",
                force_rerun=True,
            ),
        )

    assert rmtree_calls == []
    assert marker.read_text(encoding="utf-8") == "do not delete"


@pytest.mark.asyncio
async def test_harbor_trials_from_dir_trial_id_fallback(tmp_path):
    job_dir = tmp_path / "job"
    trial_dir = job_dir / "task-x__0"
    _write_json(
        trial_dir / "result.json",
        {
            "verifier_result": {"rewards": {"reward": 0.5}},
            "exception_info": None,
        },
    )

    evaluator = HarborNativeOutcomeEvaluator()
    trials = await evaluator._trials_from_dir(job_dir, [Task(id="task-x", metric_specs={})])
    assert trials[0].id == trial_dir.name


# ── models.py additional coverage ────────────────────────────────────────────


def test_dependency_runtime_context():
    runtime = DependencyRuntime()
    ctx = runtime.context()
    assert isinstance(ctx, DependencyContext)


def test_local_path_from_uri_decodes_file_uri(tmp_path: Path):
    path = tmp_path / "directory with spaces"

    assert local_path_from_uri(path.as_uri()) == path


def test_local_path_from_uri_rejects_non_file_scheme():
    with pytest.raises(ValueError, match="URI scheme 's3'"):
        local_path_from_uri("s3://bucket/path")


def test_local_path_from_uri_rejects_remote_file_uri():
    with pytest.raises(ValueError, match="file URI must be local"):
        local_path_from_uri("file://remote-host/path")


@pytest.mark.asyncio
async def test_run_dependency_command_success(tmp_path):
    spec = CommandSpec(argv=["echo", "hello"], cwd=ResourceRef(uri=tmp_path.resolve().as_uri(), description=""))
    await run_dependency_command(spec, "test")


@pytest.mark.asyncio
async def test_run_dependency_command_failure():
    spec = CommandSpec(argv=["false"])
    with pytest.raises(RuntimeError, match="failed with exit code"):
        await run_dependency_command(spec, "test")


@pytest.mark.asyncio
async def test_run_dependency_command_timeout():
    spec = CommandSpec(argv=["sleep", "10"], timeout_sec=0)
    with pytest.raises(TimeoutError):
        await run_dependency_command(spec, "test")


@pytest.mark.asyncio
async def test_run_dependency_command_empty_argv():
    spec = CommandSpec(argv=[])
    with pytest.raises(ValueError, match="empty argv"):
        await run_dependency_command(spec, "test")


@pytest.mark.asyncio
async def test_dependency_context_with_none_runtime():
    ctx = DependencyContext(None)
    assert ctx._runtime is None
    entered = await ctx.__aenter__()
    assert entered is None
    result = await ctx.__aexit__(None, None, None)
    assert result is False


@pytest.mark.asyncio
async def test_dependency_context_with_real_runtime(tmp_path):
    spec_start = CommandSpec(argv=["echo", "start"], cwd=ResourceRef(uri=tmp_path.resolve().as_uri(), description=""))
    spec_stop = CommandSpec(argv=["echo", "stop"], cwd=ResourceRef(uri=tmp_path.resolve().as_uri(), description=""))
    runtime = DependencyRuntime(start=spec_start, stop=spec_stop)
    ctx = DependencyContext(runtime)
    entered = await ctx.__aenter__()
    assert entered is runtime
    result = await ctx.__aexit__(None, None, None)
    assert result is False


@pytest.mark.asyncio
async def test_dependency_context_cleanup_on_start_failure(tmp_path):
    spec_start = CommandSpec(argv=["false"])
    spec_stop = CommandSpec(argv=["echo", "stop"])
    runtime = DependencyRuntime(start=spec_start, stop=spec_stop)
    ctx = DependencyContext(runtime)
    with pytest.raises(RuntimeError):
        await ctx.__aenter__()


@pytest.mark.asyncio
async def test_dependency_context_aexit_stop_raises_no_original_exc(tmp_path):
    spec_start = CommandSpec(argv=["echo", "start"])
    spec_stop = CommandSpec(argv=["false"])
    runtime = DependencyRuntime(start=spec_start, stop=spec_stop)
    ctx = DependencyContext(runtime)
    await ctx.__aenter__()
    with pytest.raises(RuntimeError):
        await ctx.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_dependency_context_aexit_stop_raises_with_original_exc(tmp_path):
    spec_start = CommandSpec(argv=["echo", "start"])
    spec_stop = CommandSpec(argv=["false"])
    runtime = DependencyRuntime(start=spec_start, stop=spec_stop)
    ctx = DependencyContext(runtime)
    await ctx.__aenter__()
    result = await ctx.__aexit__(ValueError, ValueError("orig"), None)
    assert result is False


def test_dataset_subset_missing_raises():
    class ConcreteDataset(Dataset):
        @classmethod
        def from_ref(cls, ref):
            return cls(id="test")

    ds = ConcreteDataset(id="ds", tasks=[Task(id="t1")])
    with pytest.raises(ValueError, match="not found in dataset"):
        ds.subset(["t1", "missing"])


def test_dataset_from_ref_not_implemented():
    from experimenter.entities import DatasetRef

    class ConcreteDataset(Dataset):
        pass

    with pytest.raises(NotImplementedError):
        ConcreteDataset.from_ref(DatasetRef(uri="/tmp"))


def test_dataset_subset_success():
    class ConcreteDataset(Dataset):
        @classmethod
        def from_ref(cls, ref):
            return cls(id="test")

    ds = ConcreteDataset(id="ds", tasks=[Task(id="t1"), Task(id="t2")])
    sub = ds.subset(["t1"])
    assert len(sub.list_tasks()) == 1
    assert sub.tasks[0].id == "t1"


@pytest.mark.asyncio
async def test_dependency_context_start_none_raises_on_no_start():
    runtime = DependencyRuntime(start=None)
    ctx = DependencyContext(runtime)
    with pytest.raises(ValueError, match="requires start"):
        await ctx.__aenter__()


@pytest.mark.asyncio
async def test_dependency_context_with_readiness(tmp_path):
    spec_start = CommandSpec(argv=["echo", "start"])
    spec_readiness = CommandSpec(argv=["echo", "ready"])
    spec_stop = CommandSpec(argv=["echo", "stop"])
    runtime = DependencyRuntime(start=spec_start, readiness=spec_readiness, stop=spec_stop)
    ctx = DependencyContext(runtime)
    entered = await ctx.__aenter__()
    assert entered is runtime
    await ctx.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_dependency_context_start_failure_stop_also_fails():
    spec_start = CommandSpec(argv=["false"])
    spec_stop = CommandSpec(argv=["false"])
    runtime = DependencyRuntime(start=spec_start, stop=spec_stop)
    ctx = DependencyContext(runtime)
    with pytest.raises(RuntimeError):
        await ctx.__aenter__()


# ── harbor.py additional coverage (round 2) ─────────────────────────────────


@pytest.mark.asyncio
async def test_harbor_dependency_context_aenter_readiness_real(monkeypatch):
    runtime = HarborDependencyRuntime(
        task_path=ResourceRef(uri="file:///tmp/task", description=""),
        readiness=CommandSpec(argv=["echo", "ready"]),
    )

    async def fake_start(self):
        pass

    async def fake_stop(self):
        pass

    monkeypatch.setattr(HarborDependencyContext, "_start_harbor_runtime", fake_start)
    monkeypatch.setattr(HarborDependencyContext, "_stop_started_runtime", fake_stop)

    ctx = HarborDependencyContext(runtime)
    entered = await ctx.__aenter__()
    assert entered is runtime


@pytest.mark.asyncio
async def test_harbor_dependency_context_aenter_start_fails_stop_also_fails(monkeypatch):
    runtime = HarborDependencyRuntime(task_path=ResourceRef(uri="file:///tmp/task", description=""))

    async def fake_start(self):
        raise RuntimeError("start failed")

    async def fake_stop(self):
        raise RuntimeError("stop also failed")

    monkeypatch.setattr(HarborDependencyContext, "_start_harbor_runtime", fake_start)
    monkeypatch.setattr(HarborDependencyContext, "_stop_started_runtime", fake_stop)

    ctx = HarborDependencyContext(runtime)
    with pytest.raises(RuntimeError, match="start failed"):
        await ctx.__aenter__()


@pytest.mark.asyncio
async def test_harbor_dependency_context_aexit_stop_raises_no_exc(monkeypatch):
    runtime = HarborDependencyRuntime(task_path=ResourceRef(uri="file:///tmp/task", description=""))

    async def fake_start(self):
        pass

    async def fake_stop(self):
        raise RuntimeError("stop failed")

    monkeypatch.setattr(HarborDependencyContext, "_start_harbor_runtime", fake_start)
    monkeypatch.setattr(HarborDependencyContext, "_stop_started_runtime", fake_stop)

    ctx = HarborDependencyContext(runtime)
    await ctx.__aenter__()
    with pytest.raises(RuntimeError, match="stop failed"):
        await ctx.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_harbor_dependency_context_stop_runtime_trial_raises(monkeypatch):
    runtime = HarborDependencyRuntime(task_path=ResourceRef(uri="file:///tmp/task", description=""), delete=True)
    ctx = HarborDependencyContext(runtime)

    class FakeChannel:
        async def close(self):
            raise RuntimeError("trial stop failed")

    ctx._channel = FakeChannel()
    with pytest.raises(RuntimeError, match="trial stop failed"):
        await ctx._stop_started_runtime()
    assert ctx._channel is None


@pytest.mark.asyncio
async def test_harbor_dependency_context_stop_runtime_with_stop_command(tmp_path):
    runtime = HarborDependencyRuntime(
        task_path=ResourceRef(uri="file:///tmp/task", description=""),
        stop=CommandSpec(argv=["echo", "stop"]),
    )
    ctx = HarborDependencyContext(runtime)
    await ctx._stop_started_runtime()


@pytest.mark.asyncio
async def test_harbor_dependency_context_stop_runtime_trial_and_stop_command_both_fail():
    runtime = HarborDependencyRuntime(
        task_path=ResourceRef(uri="file:///tmp/task", description=""),
        delete=True,
        stop=CommandSpec(argv=["false"]),
    )
    ctx = HarborDependencyContext(runtime)

    class FakeChannel:
        async def close(self):
            raise RuntimeError("trial stop failed")

    ctx._channel = FakeChannel()
    with pytest.raises(RuntimeError, match="trial stop failed"):
        await ctx._stop_started_runtime()
    assert ctx._channel is None


@pytest.mark.asyncio
async def test_harbor_dependency_context_stop_runtime_stop_command_fails_no_env_error():
    runtime = HarborDependencyRuntime(
        task_path=ResourceRef(uri="file:///tmp/task", description=""),
        stop=CommandSpec(argv=["false"]),
    )
    ctx = HarborDependencyContext(runtime)
    with pytest.raises(RuntimeError):
        await ctx._stop_started_runtime()


@pytest.mark.asyncio
async def test_harbor_dependency_context_stop_runtime_with_temp_dir(tmp_path, monkeypatch):
    import tempfile

    runtime = HarborDependencyRuntime(task_path=ResourceRef(uri="file:///tmp/task", description=""))
    ctx = HarborDependencyContext(runtime)
    temp = tempfile.TemporaryDirectory()
    ctx._temp_dir = temp
    await ctx._stop_started_runtime()
    assert ctx._temp_dir is None


def test_cleanup_scoped_imports_with_sibling_prevents_parent_removal():
    _ensure_package("_test_multi_abc.child1")
    _ensure_package("_test_multi_abc.child2")
    assert "_test_multi_abc" in sys.modules
    _cleanup_scoped_imports("_test_multi_abc.child1")
    assert "_test_multi_abc" in sys.modules
    _cleanup_scoped_imports("_test_multi_abc.child2")
    assert "_test_multi_abc" not in sys.modules


def test_cleanup_scoped_imports_tolerates_sys_modules_mutation():
    """Harbor and xdist mutate sys.modules while cleanup walks parent packages."""
    _ensure_package("_test_race_xyz.sub")
    stop = threading.Event()
    started = threading.Event()

    def mutate() -> None:
        i = 0
        while not stop.is_set():
            name = f"_test_race_xyz_noise_{i}"
            sys.modules[name] = ModuleType(name)
            started.set()
            sys.modules.pop(name, None)
            i += 1

    thread = threading.Thread(target=mutate, daemon=True)
    thread.start()
    try:
        assert started.wait(timeout=2)
        for _ in range(200):
            _ensure_package("_test_race_xyz.sub")
            _cleanup_scoped_imports("_test_race_xyz.sub")
    finally:
        stop.set()
        thread.join(timeout=2)
        assert not thread.is_alive()
    assert "_test_race_xyz" not in sys.modules


def test_trial_task_path_from_config_dict():
    from experimenter.experimenter.components.evaluator.harbor import _trial_task_path

    trial_data = {"config": {"task": {"path": "/tmp/task-x"}}}
    result = _trial_task_path(trial_data)
    assert result is not None
    assert result.name == "task-x"


def test_resolve_trial_task_id_invalid_uri_in_task(tmp_path):
    from experimenter.experimenter.components.evaluator.harbor import _resolve_trial_task_id

    task_map = {"task-x": Task(id="task-x", uri="s3://bad-uri/task-x")}
    trial_data = {"task_id": {"path": str(tmp_path / "task-x")}}
    result = _resolve_trial_task_id("task-x__0", trial_data, task_map)
    assert result == "task-x"


def test_resolve_trial_task_id_fallback_to_trial_base():
    from experimenter.experimenter.components.evaluator.harbor import _resolve_trial_task_id

    task_map = {"task-x": Task(id="task-x")}
    trial_data = {"task_name": "unknown/nonexistent"}
    result = _resolve_trial_task_id("task-x__0", trial_data, task_map)
    assert result == "task-x"


def test_with_trace_artifact_string_match():
    result = _with_trace_artifact([DEFAULT_TRACE_ARTIFACT_SOURCE], DEFAULT_TRACE_ARTIFACT_SOURCE)
    assert result == [DEFAULT_TRACE_ARTIFACT_SOURCE]


def test_with_trace_artifact_string_destination_match():
    result = _with_trace_artifact([_TRACE_ARTIFACT_DESTINATION], DEFAULT_TRACE_ARTIFACT_SOURCE)
    assert result == [_TRACE_ARTIFACT_DESTINATION]


def test_direct_harbor_defaults_to_the_agent_trace_directory():
    assert DEFAULT_TRACE_ARTIFACT_SOURCE == "/workspace/traces"
    assert HarborEvaluatorConfig().trace_dir == "/workspace/traces"


def test_failed_configured_trace_collection_is_visible(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    trial_dir = tmp_path / "job" / "task-a__0"
    _write_json(
        trial_dir / "result.json",
        {
            "trial_name": "task-a__0",
            "verifier_result": {"rewards": {"reward": 0.0}},
            "exception_info": None,
        },
    )
    _write(
        trial_dir / "artifacts" / "manifest.json",
        json.dumps(
            [
                {
                    "source": "/workspace/traces",
                    "destination": "artifacts/traces",
                    "type": "directory",
                    "status": "failed",
                    "service": None,
                }
            ]
        ),
    )

    with caplog.at_level(logging.WARNING):
        trials_from_job_dir(tmp_path / "job", [])

    assert "task-a__0" in caplog.text
    assert "/workspace/traces" in caplog.text
    assert "trace_dir" in caplog.text
    assert "failed" in caplog.text.lower()


def test_corrupt_trace_artifact_manifest_does_not_hide_trial_results(tmp_path: Path):
    trial_dir = tmp_path / "job" / "task-a__0"
    _write_json(
        trial_dir / "result.json",
        {
            "trial_name": "task-a__0",
            "verifier_result": {"rewards": {"reward": 1.0}},
            "exception_info": None,
        },
    )
    manifest = trial_dir / "artifacts" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes(b"\xff\xfe")

    trials = trials_from_job_dir(tmp_path / "job", [])

    assert len(trials) == 1
    assert trials[0].metrics["reward"].value == 1.0


# ---------------------------------------------------------------------------
# trace format discovery
# ---------------------------------------------------------------------------


def _trial_dir_with_traces(tmp_path: Path) -> Path:
    trial_dir = tmp_path / "trial-1"
    traces = trial_dir / "artifacts" / "traces"
    traces.mkdir(parents=True)
    (traces / "trace.jsonl").write_text('{"resourceSpans": []}\n', encoding="utf-8")
    (traces / "trajectory.json").write_text('{"steps": []}', encoding="utf-8")
    (traces / "trajectory-abc123.atif.json").write_text(
        '{"schema_version": "ATIF-v1.7", "session_id": "abc123"}', encoding="utf-8"
    )
    return trial_dir


def test_trial_resources_defaults_to_the_otlp_trace(tmp_path):
    _, trace = _trial_resources(_trial_dir_with_traces(tmp_path))
    assert trace is not None
    assert trace.uri.endswith("trace.jsonl")
    assert trace.metadata["trace_format"] == "otlp"


def test_trial_resources_keeps_trajectory_files_as_generic_artifacts(tmp_path):
    resources, trace = _trial_resources(_trial_dir_with_traces(tmp_path))
    assert trace is not None
    assert "trace:traces/trace.jsonl" in resources
    assert "artifact:traces/trajectory.json" in resources
    assert "artifact:traces/trajectory-abc123.atif.json" in resources
    assert not any(key.startswith("trace:") and key.endswith(".json") for key in resources)


def test_trial_resources_registers_only_the_declared_trace_artifact(tmp_path: Path):
    trial_dir = tmp_path / "trial-duplicate"
    canonical = trial_dir / "artifacts" / "traces" / "trace.jsonl"
    legacy = trial_dir / "artifacts" / "logs" / "artifacts" / "traces" / "trace.jsonl"
    _write(canonical, '{"resourceSpans": []}\n')
    _write(legacy, canonical.read_text(encoding="utf-8"))

    resources, trace = _trial_resources(trial_dir)

    assert trace is not None
    assert trace.uri == canonical.resolve().as_uri()
    assert [name for name in resources if name.startswith("trace:")] == ["trace:traces/trace.jsonl"]


def test_trial_resources_returns_no_trace_for_a_trajectory_artifact(tmp_path):
    trial_dir = tmp_path / "trial-2"
    traces = trial_dir / "artifacts" / "traces"
    traces.mkdir(parents=True)
    (traces / "trajectory.json").write_text('{"steps": []}', encoding="utf-8")

    resources, trace = _trial_resources(trial_dir)
    assert trace is None
    assert "artifact:traces/trajectory.json" in resources


def test_trial_resources_is_quiet_when_no_traces_exist_at_all(tmp_path, caplog):
    trial_dir = tmp_path / "trial-4"
    (trial_dir / "artifacts").mkdir(parents=True)

    with caplog.at_level(logging.WARNING):
        _, trace = _trial_resources(trial_dir)

    assert trace is None
    assert "trace_format" not in caplog.text


def test_harbor_config_accepts_only_otlp_trace_format():
    from pydantic import ValidationError

    assert HarborEvaluatorConfig().trace_format == "otlp"
    with pytest.raises(ValidationError, match="trace_format"):
        HarborEvaluatorConfig.model_validate({"trace_format": "atif"})


def test_trace_format_is_not_passed_to_harbor_job_config():
    # JobConfig rejects unknown keys; trace_format must be popped in _run.
    from harbor.models.job.config import JobConfig

    assert "trace_format" not in JobConfig.model_fields


# ---------------------------------------------------------------------------
# multi-step trials and silent trace loss
# ---------------------------------------------------------------------------


def _trace_manifest(status: str, source: str = "/workspace/traces") -> str:
    return json.dumps(
        [
            {
                "source": source,
                "destination": "artifacts/traces",
                "type": "directory",
                "status": status,
                "service": None,
            }
        ]
    )


def test_collected_trace_path_accepts_both_harbor_trial_layouts():
    # Harbor relocates a [[steps]] trial's collected artifacts under steps/<step>/.
    assert _collected_trace_path("artifacts/traces/trace.jsonl") == "traces/trace.jsonl"
    assert _collected_trace_path("steps/solve/artifacts/traces/trace.jsonl") == "steps/solve/traces/trace.jsonl"


def test_collected_trace_path_rejects_undeclared_trace_directories():
    # Only the evaluator's declared artifact is the collection contract; a copy an
    # agent made by hand elsewhere in the trial tree stays an ordinary artifact.
    assert _collected_trace_path("artifacts/logs/artifacts/traces/trace.jsonl") is None
    assert _collected_trace_path("agent/traces/trace.jsonl") is None
    assert _collected_trace_path("artifacts/traces") is None


def test_multi_step_trial_traces_are_discovered(tmp_path: Path):
    # Without step-aware matching a [[steps]] task scores with trace=None and the
    # Analyzer and Coder see no trajectory at all.
    trial_dir = tmp_path / "trial-steps"
    _write(trial_dir / "steps" / "solve" / "artifacts" / "traces" / "trace.jsonl", '{"resourceSpans": []}\n')

    resources, trace = _trial_resources(trial_dir)

    assert trace is not None
    assert trace.metadata["trace_format"] == "otlp"
    assert "trace:steps/solve/traces/trace.jsonl" in resources


def test_multi_step_failed_trace_collection_is_visible(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    # A multi-step trial has no top-level artifacts/manifest.json, so reading only
    # that one makes the warning no-op in exactly the case it exists for.
    trial_dir = tmp_path / "job" / "task-a__0"
    _write_json(trial_dir / "result.json", {"trial_name": "task-a__0", "exception_info": None})
    _write(trial_dir / "steps" / "solve" / "artifacts" / "manifest.json", _trace_manifest("failed"))

    with caplog.at_level(logging.WARNING):
        trials_from_job_dir(tmp_path / "job", [])

    assert "task-a__0" in caplog.text
    assert "/workspace/traces" in caplog.text
    assert "trace_dir" in caplog.text


def test_successful_but_empty_trace_collection_is_visible(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    # Harbor records status "ok" for a source directory that exists but holds no
    # traces, which is what an agent writing to a different path looks like here.
    trial_dir = tmp_path / "job" / "task-a__0"
    _write_json(trial_dir / "result.json", {"trial_name": "task-a__0", "exception_info": None})
    _write(trial_dir / "artifacts" / "manifest.json", _trace_manifest("ok"))
    (trial_dir / "artifacts" / "traces").mkdir(parents=True)

    with caplog.at_level(logging.WARNING):
        trials = trials_from_job_dir(tmp_path / "job", [])

    assert trials[0].trace is None
    assert "collected no trace file" in caplog.text
    assert "/workspace/traces" in caplog.text


def test_collected_traces_produce_no_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    trial_dir = tmp_path / "job" / "task-a__0"
    _write_json(trial_dir / "result.json", {"trial_name": "task-a__0", "exception_info": None})
    _write(trial_dir / "artifacts" / "manifest.json", _trace_manifest("ok"))
    _write(trial_dir / "artifacts" / "traces" / "trace.jsonl", '{"resourceSpans": []}\n')

    with caplog.at_level(logging.WARNING):
        trials = trials_from_job_dir(tmp_path / "job", [])

    assert trials[0].trace is not None
    assert caplog.text == ""


def test_trials_without_a_declared_trace_artifact_are_not_reported(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    # Not every Harbor run collects traces. Warning there would train readers to
    # ignore the message that matters.
    trial_dir = tmp_path / "job" / "task-a__0"
    _write_json(trial_dir / "result.json", {"trial_name": "task-a__0", "exception_info": None})
    _write(
        trial_dir / "artifacts" / "manifest.json",
        json.dumps([{"source": "/app/artifacts", "destination": "artifacts/output", "status": "ok"}]),
    )

    with caplog.at_level(logging.WARNING):
        trials_from_job_dir(tmp_path / "job", [])

    assert caplog.text == ""


def test_trajectory_only_trace_collection_reports_missing_jsonl(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    trial_dir = tmp_path / "job" / "task-a__0"
    _write_json(trial_dir / "result.json", {"trial_name": "task-a__0", "exception_info": None})
    _write(trial_dir / "artifacts" / "manifest.json", _trace_manifest("ok"))
    _write(trial_dir / "artifacts" / "traces" / "trajectory.json", '{"steps": []}\n')

    with caplog.at_level(logging.WARNING):
        trials = trials_from_job_dir(tmp_path / "job", [])

    assert trials[0].trace is None
    assert "artifact:traces/trajectory.json" in trials[0].resources
    assert "collected no trace file" in caplog.text
    assert "trace_format" not in caplog.text


class _StopRun(Exception):
    """Abort a Harbor run once its JobConfig has been captured."""


@pytest.mark.asyncio
async def test_agent_env_cannot_override_the_collected_trace_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A TRACE_DIR in agent_env that disagrees with trace_dir would put the agent's
    # writes outside the declared artifact — the silent loss this contract prevents.
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    dataset_dir = tmp_path / "dataset"
    _write(dataset_dir / "task-a" / "task.toml", "")
    _write(dataset_dir / "task-a" / "test" / "test.sh", "echo 1")
    harbor_dataset = HarborDataset.from_path(dataset_dir)

    captured: list[JobConfig] = []

    class FakeJob:
        @classmethod
        async def create(cls, config: JobConfig) -> None:
            captured.append(config)
            raise _StopRun

    monkeypatch.setattr("experimenter.experimenter.components.evaluator.harbor_native.Job", FakeJob)

    evaluator = HarborNativeOutcomeEvaluator()
    with pytest.raises(_StopRun):
        await evaluator.run(
            agent=agent_dir,
            dataset=harbor_dataset,
            options=HarborEvaluatorConfig(
                import_path="harbor_wrapper:WrappedAgent",
                jobs_dir=tmp_path / "jobs",
                trace_dir="/benchmark/traces",
                agent_env={"TRACE_DIR": "/somewhere/else", "OTHER": "kept"},
            ),
        )

    config = captured[0]
    assert config.retry.max_retries == 2
    assert "AgentTimeoutError" not in (config.retry.exclude_exceptions or ())
    assert config.agents[0].env["TRACE_DIR"] == "/benchmark/traces"
    assert config.agents[0].env["OTHER"] == "kept"
    assert config.verifier.env == {"TRACE_DIR": "/benchmark/traces"}
