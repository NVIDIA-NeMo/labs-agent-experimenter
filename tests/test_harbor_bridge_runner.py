# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trusted adapter and Harbor job-construction tests."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import shutil
import sys
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from harbor.environments.base import BaseEnvironment
from harbor.job import JobConfig
from harbor.models.agent.context import AgentContext
from harbor.models.job.config import RetryConfig
from harbor.models.task.config import TaskConfig as HarborTaskConfig

from experimenter.entities import (
    DatasetRef,
    DependencyRuntimeError,
    EvaluationResult,
)
from experimenter.experimenter.components.evaluator import harbor_native
from experimenter.experimenter.components.evaluator.harbor import (
    HarborDataset,
)
from experimenter.experimenter.components.evaluator.harbor_native import (
    HarborEvaluatorConfig,
    HarborNativeOutcomeEvaluator,
)
from experimenter.harbor_bridge.contracts import (
    ArchiveReference,
    EnvelopeTask,
    EvaluationEnvelope,
    EvaluationSubmission,
    RunProfile,
)
from experimenter.harbor_bridge.runner import HarborBridgeRunner
from experimenter.harbor_bridge.task_shell_trial import InteractiveTaskShellAgent, TaskShellChannel
from experimenter.harbor_bridge.trusted_agent import (
    CANDIDATE_RUN_TIMEOUT_SEC,
    SETUP_CACHE_SEED_ENV,
    TrustedCandidateAgent,
    candidate_agent_import,
)


def _candidate(tmp_path: Path) -> Path:
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "main.py").write_text(
        "raise AssertionError('candidate was imported on the host')\n",
        encoding="utf-8",
    )
    (candidate / "pyproject.toml").write_text(
        '[project]\nname = "candidate"\nversion = "0.0.0"\nrequires-python = ">=3.12"\n',
        encoding="utf-8",
    )
    (candidate / "uv.lock").write_text('version = 1\nrevision = 3\nrequires-python = ">=3.12"\n')
    return candidate


def _dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "dataset"
    task = dataset / "generated-task"
    (task / "environment").mkdir(parents=True)
    (task / "task.toml").write_text(
        """
[task]
name = "fixture/generated-task"

[environment]
type = "docker"
env = { INFERENCE_API_KEY = "task-key", AUT_MODEL_NAME = "task-model" }

[verifier]
""".lstrip(),
        encoding="utf-8",
    )
    (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
    return dataset


def _submission() -> EvaluationSubmission:
    digest = f"sha256:{'0' * 64}"
    return EvaluationSubmission(
        request_id="candidate-001",
        candidate_label="agent-1",
        envelope=EvaluationEnvelope(
            id="fixture-envelope",
            digest=digest,
            tasks=[EnvelopeTask(task_id="generated-task")],
        ),
        candidate=ArchiveReference(digest=digest),
        run_profile="smoke",
    )


def _profile(
    *,
    allowed_hosts: tuple[str, ...] = (),
    verifier_timeout_multiplier: float = 0.25,
    retry: RetryConfig | None = None,
) -> RunProfile:
    return RunProfile(
        attempts=1,
        concurrency=1,
        retry=retry or RetryConfig(max_retries=0),
        quiet=False,
        agent_timeout_multiplier=0.25,
        verifier_timeout_multiplier=verifier_timeout_multiplier,
        setup_timeout_multiplier=0.5,
        build_timeout_multiplier=0.5,
        allowed_hosts=allowed_hosts,
    )


def test_candidate_adapter_import_never_executes_candidate_python(tmp_path: Path) -> None:
    """Verify candidate adapter import never executes candidate python."""
    candidate = _candidate(tmp_path)
    with candidate_agent_import(candidate, candidate_label="agent-1") as import_path:
        module_name, attribute = import_path.split(":", 1)
        module = importlib.import_module(module_name)
        adapter = getattr(module, attribute)
        assert issubclass(adapter, TrustedCandidateAgent)
        assert adapter.candidate_dir == candidate
        assert adapter.candidate_label == "agent-1"


def test_candidate_adapter_rejects_links(tmp_path: Path) -> None:
    """Verify candidate adapter rejects links."""
    candidate = _candidate(tmp_path)
    (candidate / "link.py").symlink_to(candidate / "main.py")
    with pytest.raises(RuntimeError, match="symbolic link"):
        with candidate_agent_import(candidate, candidate_label="agent-1"):
            pass


async def test_candidate_install_accepts_checkpoint_hard_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale cp -al checkpoint stage must not prevent candidate uploads."""
    candidate = _candidate(tmp_path)
    staging = tmp_path / ".openshell-live.sync.fixture"
    shutil.copytree(candidate, staging, copy_function=os.link)
    before = {path.name: path.read_bytes() for path in candidate.iterdir()}
    assert all(path.stat().st_nlink == 2 for path in candidate.iterdir())
    uv_binary = tmp_path / "uv"
    uv_binary.write_bytes(b"uv")
    monkeypatch.setattr("experimenter.harbor_bridge.trusted_agent._cached_uv_binary", lambda _architecture: uv_binary)
    uploaded: dict[str, bytes] = {}

    class Environment:
        async def exec(self, _command: str) -> SimpleNamespace:
            return SimpleNamespace(return_code=0, stdout="Linux\nx86_64\n", stderr="")

        async def upload_file(self, source: Path, target: str) -> None:
            uploaded[target] = source.read_bytes()

    with candidate_agent_import(candidate, candidate_label="agent-5") as import_path:
        module_name, attribute = import_path.split(":", 1)
        adapter = getattr(importlib.import_module(module_name), attribute)(logs_dir=tmp_path / "logs")
        monkeypatch.setattr(adapter, "exec_as_root", AsyncMock())
        monkeypatch.setattr(adapter, "exec_as_agent", AsyncMock())
        await adapter.install(cast(Any, Environment()))

    assert uploaded == {
        "/installed-agent/bin/uv": b"uv",
        **{f"/workspace/agents/agent-5/{name}": content for name, content in before.items()},
    }
    assert {path.name: path.read_bytes() for path in candidate.iterdir()} == before
    assert {path.name: path.read_bytes() for path in staging.iterdir()} == before
    assert all(path.stat().st_nlink == 2 for path in candidate.iterdir())


@pytest.mark.parametrize("explicit_key", [True, False])
def test_candidate_task_shell_matches_evaluation_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit_key: bool,
) -> None:
    """A full candidate smoke check must use evaluation's model and credentials."""
    monkeypatch.setenv("INFERENCE_API_KEY", "host-inference-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "host-openai-secret")
    adapter_type = type(
        "TaskShellEnvironmentAgent",
        (TrustedCandidateAgent,),
        {"candidate_dir": _candidate(tmp_path), "candidate_label": "agent-1"},
    )
    adapter = adapter_type(
        logs_dir=tmp_path / "logs",
        model_name="openai/configured-model",
        extra_env={
            "AUT_MODEL_NAME": "ignored-model",
            "AUT_REASONING_EFFORT": "high",
            "OPENAI_BASE_URL": "https://inference.example/v1",
            "CUSTOM_AGENT_SETTING": "configured",
            **({"INFERENCE_API_KEY": "explicit-inference-key"} if explicit_key else {}),
        },
    )
    environment = adapter.task_shell_env()

    assert environment == adapter._execution_env()
    assert environment["INFERENCE_API_KEY"] == ("explicit-inference-key" if explicit_key else "host-inference-secret")
    if not explicit_key:
        assert "INFERENCE_API_KEY" not in adapter.extra_env
    assert "OPENAI_API_KEY" not in environment
    assert environment["EXPERIMENTER_AGENT_ROOT"] == "/workspace/agents/agent-1"
    assert environment["EXPERIMENTER_AGENT_PYTHON"] == "/installed-agent/venv/bin/python"
    assert environment["AUT_MODEL_NAME"] == "openai/configured-model"
    assert environment["AUT_REASONING_EFFORT"] == "high"
    assert environment["OPENAI_BASE_URL"] == "https://inference.example/v1"
    assert environment["CUSTOM_AGENT_SETTING"] == "configured"
    assert "PATH" not in environment
    assert "VIRTUAL_ENV" not in environment


def test_task_shell_without_candidate_exposes_only_task_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Task-only shells have canonical task paths but no fictional candidate root."""
    monkeypatch.setenv("INFERENCE_API_KEY", "host-inference-secret")
    adapter = TrustedCandidateAgent(logs_dir=tmp_path / "logs")

    environment = adapter.task_shell_env()

    assert environment == {
        "EXPERIMENTER_INPUT_DIR": "/workspace/input",
        "ARTIFACTS_DIR": "/workspace/artifacts",
        "TRACE_DIR": "/workspace/traces",
    }


@pytest.mark.parametrize("stdin", [None, "input payload"])
async def test_task_shell_commands_preserve_task_workdir(tmp_path: Path, stdin: str | None) -> None:
    """Task shells inherit the task directory, including when piping stdin."""
    captured: dict[str, Any] = {}
    task_directory = tmp_path / "personal site"
    task_directory.mkdir()

    class Environment:
        async def exec(self, command: str, **kwargs: Any) -> SimpleNamespace:
            captured["command"] = command
            captured.update(kwargs)
            process = await asyncio.create_subprocess_exec(
                "bash",
                "-c",
                command,
                cwd=kwargs.get("cwd", task_directory),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await process.communicate()
            return SimpleNamespace(return_code=process.returncode, stdout=stdout.decode(), stderr=stderr.decode())

    channel = TaskShellChannel()
    serving = asyncio.create_task(
        channel.serve(cast(Any, Environment()), env={"EXPERIMENTER_INPUT_DIR": "/workspace/input"})
    )
    await channel.ready
    try:
        result = await channel.execute("pwd", stdin=stdin)
    finally:
        await channel.close()
        await serving

    assert result.returncode == 0
    assert result.stdout == f"{task_directory}\n"
    assert "cwd" not in captured
    assert captured["env"] == {"EXPERIMENTER_INPUT_DIR": "/workspace/input"}


async def test_interactive_candidate_can_run_with_inference_settings_without_returning_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise a real entrypoint, task PATH, outputs, errors and response redaction."""
    candidate = _candidate(tmp_path)
    (candidate / "main.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "assert os.environ['INFERENCE_API_KEY'] == 'synthetic-inference-key'\n"
        "assert os.environ['AUT_MODEL_NAME'] == 'openai/configured-model'\n"
        "assert os.environ['AUT_REASONING_EFFORT'] == 'high'\n"
        "assert os.environ['OPENAI_BASE_URL'] == 'https://inference.example/v1'\n"
        "Path('answer.json').write_text(json.dumps({'answer': 'ok', 'cwd': str(Path.cwd())}))\n"
        "print(os.environ['INFERENCE_API_KEY'])\n"
        "print(os.environ['INFERENCE_API_KEY'], file=sys.stderr)\n"
        "sys.exit(7)\n",
    )
    task_directory = tmp_path / "task workspace"
    task_directory.mkdir()
    channel = TaskShellChannel()
    adapter_type = type(
        "InteractiveCandidate",
        (InteractiveTaskShellAgent,),
        {"candidate_dir": candidate, "candidate_label": "agent-1", "channel": channel},
    )
    # Translate only container paths to this hermetic process fixture.
    monkeypatch.setattr(adapter_type, "_remote_project", classmethod(lambda cls: str(candidate)))
    monkeypatch.setattr("experimenter.harbor_bridge.trusted_agent.REMOTE_VENV", str(Path(sys.executable).parent.parent))
    monkeypatch.setenv("INFERENCE_API_KEY", "synthetic-inference-key")
    (tmp_path / "logs").mkdir()
    adapter = adapter_type(
        logs_dir=tmp_path / "logs",
        model_name="openai/configured-model",
        extra_env={"AUT_REASONING_EFFORT": "high", "OPENAI_BASE_URL": "https://inference.example/v1"},
    )

    class Environment:
        async def upload_file(self, source: Path, target: str) -> None:
            assert source.read_text() == "task instruction"
            assert target == "/workspace/input/instruction.md"

        async def exec(self, command: str, **kwargs: Any) -> SimpleNamespace:
            process = await asyncio.create_subprocess_exec(
                "bash",
                "-c",
                command,
                cwd=task_directory,
                env={**os.environ, **kwargs["env"]},
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await process.communicate()
            return SimpleNamespace(return_code=process.returncode, stdout=stdout.decode(), stderr=stderr.decode())

    context = AgentContext()
    serving = asyncio.create_task(adapter.run("task instruction", Environment(), context))
    await channel.ready
    try:
        result = await channel.execute('"$EXPERIMENTER_AGENT_PYTHON" -m main')
        path = await channel.execute('printf %s "$PATH"')
    finally:
        await channel.close()
        await serving
    assert result.returncode == 7
    assert result.stdout == "[REDACTED]\n"
    assert result.stderr == "[REDACTED]\n"
    assert path.stdout == os.environ["PATH"]
    assert context.metadata == {"task_shell": "closed"}
    assert "INFERENCE_API_KEY" not in adapter.extra_env
    assert json.loads((task_directory / "answer.json").read_text()) == {"answer": "ok", "cwd": str(task_directory)}


async def test_task_shell_execution_errors_redact_credentials() -> None:
    class Environment:
        async def exec(self, command: str, **kwargs: Any) -> SimpleNamespace:
            raise RuntimeError(f"execution failed: {kwargs['env']['INFERENCE_API_KEY']}")

    channel = TaskShellChannel()
    serving = asyncio.create_task(
        channel.serve(cast(Any, Environment()), env={"INFERENCE_API_KEY": "synthetic-inference-key"})
    )
    await channel.ready
    try:
        with pytest.raises(DependencyRuntimeError, match=r"^RuntimeError: execution failed: \[REDACTED\]$"):
            await channel.execute("candidate")
    finally:
        await channel.close()
        await serving


@pytest.mark.parametrize("explicit_key", [True, False])
async def test_candidate_execution_has_finite_environment_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit_key: bool,
) -> None:
    """Verify candidate execution has finite environment timeout."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setenv("UNRELATED_BRIDGE_SECRET", "must-not-cross-boundary")
    monkeypatch.setenv("INFERENCE_API_KEY", "host-inference-key")
    adapter = type("TestCandidateAgent", (TrustedCandidateAgent,), {"candidate_label": "agent-1"})
    agent = adapter(
        logs_dir=logs_dir,
        extra_env={
            "CUSTOM_AGENT_ENV": "contract-value",
            **({"INFERENCE_API_KEY": "dedicated-key"} if explicit_key else {}),
        },
    )
    captured: dict[str, Any] = {}

    class Environment:
        async def upload_file(self, source: Path, target: str) -> None:
            captured["upload"] = (source, target)

    async def execute(_environment: object, **kwargs: Any) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(return_code=0, stdout="ok", stderr="")

    monkeypatch.setattr(agent, "exec_as_agent", execute)

    await agent.run("trusted prompt", Environment(), AgentContext())

    assert captured["timeout_sec"] == CANDIDATE_RUN_TIMEOUT_SEC
    assert "cwd" not in captured
    assert captured["command"].startswith("/installed-agent/venv/bin/python -m main ")
    assert captured["env"]["INFERENCE_API_KEY"] == ("dedicated-key" if explicit_key else "host-inference-key")
    if not explicit_key:
        assert "INFERENCE_API_KEY" not in agent.extra_env
    assert "INFERENCE_API_KEY" not in agent.task_shell_env()
    assert captured["env"]["CUSTOM_AGENT_ENV"] == "contract-value"
    assert "UNRELATED_BRIDGE_SECRET" not in captured["env"]
    # The evaluator declares /workspace/traces as the trial's 'traces' artifact.
    # Mirroring it here too would land a second copy at artifacts/logs/artifacts/
    # traces, which nothing collects and which doubles the trace bytes per trial.
    assert "/logs/artifacts/traces" not in captured["command"]
    assert "/logs/artifacts/output" in captured["command"]


async def test_candidate_run_does_not_mirror_traces_into_the_convention_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Traces reach the host through the trace artifact, so a second copy is waste.

    Mirroring them into ``/logs/artifacts`` duplicated every result tree, and the
    copy ran after the agent, so Harbor killing a timed-out agent skipped it.
    """
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    adapter = type("TestCandidateAgent", (TrustedCandidateAgent,), {"candidate_label": "agent-1"})
    agent = adapter(logs_dir=logs_dir)
    captured: dict[str, Any] = {}

    class Environment:
        async def upload_file(self, source: Path, target: str) -> None:
            captured["upload"] = (source, target)

    async def execute(_environment: object, **kwargs: Any) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(return_code=0, stdout="ok", stderr="")

    monkeypatch.setattr(agent, "exec_as_agent", execute)

    await agent.run("trusted prompt", Environment(), AgentContext())

    command = captured["command"]
    assert "/logs/artifacts/traces" not in command
    # The candidate's own outputs still need the convention directory: nothing
    # else collects /workspace/artifacts.
    assert "cp -r /workspace/artifacts/. /logs/artifacts/output/" in command


async def test_candidate_install_copies_read_only_setup_cache_into_trial_local_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = _candidate(tmp_path)
    uv_binary = tmp_path / "uv"
    uv_binary.write_bytes(b"uv")
    monkeypatch.setattr(
        "experimenter.harbor_bridge.trusted_agent._cached_uv_binary",
        lambda _architecture: uv_binary,
    )
    adapter = type(
        "SeededCandidateAgent",
        (TrustedCandidateAgent,),
        {"candidate_dir": candidate, "candidate_label": "agent-1"},
    )
    agent = adapter(logs_dir=tmp_path / "logs", extra_env={SETUP_CACHE_SEED_ENV: "1"})
    root_commands: list[str] = []
    install_commands: list[str] = []

    class Environment:
        async def exec(self, _command: str) -> SimpleNamespace:
            return SimpleNamespace(return_code=0, stdout="Linux\nx86_64\n", stderr="")

        async def upload_file(self, _source: Path, _target: str) -> None:
            return None

    async def execute_as_root(_environment: object, *, command: str, **_kwargs: Any) -> SimpleNamespace:
        root_commands.append(command)
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    async def execute_as_agent(*_args: object, **_kwargs: Any) -> SimpleNamespace:
        install_commands.append(_kwargs["command"])
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    monkeypatch.setattr(agent, "exec_as_root", execute_as_root)
    monkeypatch.setattr(agent, "exec_as_agent", execute_as_agent)

    await agent.install(cast(Any, Environment()))

    setup_command = root_commands[0]
    assert "chmod -R a+rwx /installed-agent " not in setup_command
    assert "/installed-agent/setup-cache" not in setup_command
    assert any(
        "cp -a /installed-agent/setup-cache/uv-cache/. /installed-agent/uv-cache/" in command
        and "cp -a /installed-agent/setup-cache/python/. /installed-agent/python/" in command
        for command in root_commands
    )
    assert SETUP_CACHE_SEED_ENV not in agent._execution_env()
    assert len(install_commands) == 1
    assert "python install 3.13" in install_commands[0]
    assert "--python 3.13 --frozen --no-dev" in install_commands[0]


def test_harbor_final_merge_preserves_bridge_paths_and_contract_environment(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    adapter = type("TestCandidateAgent", (TrustedCandidateAgent,), {"candidate_label": "agent-1"})
    agent = adapter(
        logs_dir=logs_dir,
        extra_env={
            "INFERENCE_API_KEY": "dedicated-key",
            "OPENAI_BASE_URL": "https://inference.example.test/v1",
            "TASK_RUNTIME_SETTING": "enabled",
            "PYTHONPATH": "/benchmark/override",
            "TRACE_DIR": "/benchmark/traces",
        },
    )

    merge_environment = cast(
        BaseEnvironment,
        SimpleNamespace(
            _persistent_env={},
            _exec_env_overlays=ContextVar("test_exec_env_overlays", default=()),
        ),
    )
    with BaseEnvironment.scoped_exec_env(merge_environment, agent.extra_env):
        env = BaseEnvironment._merge_env(merge_environment, agent._execution_env())

    assert env is not None
    assert env["INFERENCE_API_KEY"] == "dedicated-key"
    assert env["OPENAI_BASE_URL"] == "https://inference.example.test/v1"
    assert env["TASK_RUNTIME_SETTING"] == "enabled"
    assert env["PYTHONPATH"] == "/workspace/agents/agent-1"
    assert env["TRACE_DIR"] == "/workspace/traces"


class _FakeEvaluator:
    config: HarborEvaluatorConfig | None = None

    def __init__(self, options: HarborEvaluatorConfig, experiment_dir: Path) -> None:
        self.__class__.config = options
        self.experiment_dir = experiment_dir

    async def run(self, candidate_dir: Path, dataset: HarborDataset) -> EvaluationResult:
        assert candidate_dir.is_dir()
        assert dataset.get_task("generated-task")
        return EvaluationResult(id="result")


@pytest.mark.parametrize("split", ["train", "validation"], ids=["baseline-training", "baseline-validation"])
async def test_runner_uses_only_trusted_adapter_and_preserves_verifier_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    split: str,
) -> None:
    """Verify runner uses only trusted adapter and preserves verifier mode."""
    candidate = _candidate(tmp_path)
    dataset = _dataset(tmp_path)
    task_toml = dataset / "generated-task" / "task.toml"
    before = task_toml.read_text(encoding="utf-8")
    task_config = HarborTaskConfig.model_validate_toml(before)
    assert task_config.environment.env == {
        "INFERENCE_API_KEY": "task-key",
        "AUT_MODEL_NAME": "task-model",
    }
    monkeypatch.setattr(
        "experimenter.harbor_bridge.runner.HarborNativeOutcomeEvaluator",
        _FakeEvaluator,
    )
    runner = HarborBridgeRunner(
        agent_env={"OPENAI_API_KEY": "bridge-test-key"},
        setup_cache=tmp_path / "setup-cache",
        max_concurrent_agent_setups=8,
    )
    result = await runner.run(
        submission=_submission().model_copy(
            update={
                "candidate_label": "agent-0",
                "envelope": _submission().envelope.model_copy(update={"id": f"{split}-fixture"}),
            }
        ),
        profile=_profile(
            retry=RetryConfig(
                max_retries=2,
                include_exceptions={"TimeoutError"},
                min_wait_sec=1.5,
                wait_multiplier=3.0,
            )
        ).model_copy(update={"quiet": True, "force_build": False, "trace_format": "otlp", "artifacts": ("output",)}),
        candidate_dir=candidate,
        dataset_dir=dataset,
        work_dir=tmp_path / "work",
    )
    assert result.id == "result"
    assert task_toml.read_text(encoding="utf-8") == before
    config = _FakeEvaluator.config
    assert config is not None
    assert config.scope_import_path is False
    assert config.import_path.startswith("experimenter.harbor_bridge._candidate_")
    assert config.trace_dir == "/workspace/traces"
    assert config.agent_model_name is None
    assert config.quiet is True
    assert config.force_build is False
    assert config.trace_format == "otlp"
    assert config.artifacts == ["output"]
    assert config.agent_env == {"OPENAI_API_KEY": "bridge-test-key"}
    assert config.setup_cache == tmp_path / "setup-cache"
    assert config.max_concurrent_agent_setups == 8
    assert config.retry.max_retries == 2
    assert config.retry.include_exceptions == {"TimeoutError"}
    assert config.retry.min_wait_sec == 1.5
    assert config.retry.wait_multiplier == 3.0


async def test_runner_reuses_harbor_import_and_job_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Harbor's config lock must match when a bridge request is resumed."""
    monkeypatch.setattr(
        "experimenter.harbor_bridge.runner.HarborNativeOutcomeEvaluator",
        _FakeEvaluator,
    )
    runner = HarborBridgeRunner()
    kwargs = {
        "submission": _submission(),
        "profile": _profile(),
        "candidate_dir": _candidate(tmp_path),
        "dataset_dir": _dataset(tmp_path),
        "work_dir": tmp_path / "work",
    }
    await runner.run(**kwargs)
    first = _FakeEvaluator.config
    await runner.run(**kwargs)
    second = _FakeEvaluator.config

    assert first is not None and second is not None
    assert first.job_name == second.job_name == kwargs["submission"].request_id
    assert first.import_path == second.import_path


async def test_runner_passes_run_profile_allowed_hosts_to_harbor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify run-profile allowlist additions reach Harbor's agent configuration."""
    monkeypatch.setattr(
        "experimenter.harbor_bridge.runner.HarborNativeOutcomeEvaluator",
        _FakeEvaluator,
    )

    await HarborBridgeRunner().run(
        submission=_submission(),
        profile=_profile(allowed_hosts=("inference.example.com",)),
        candidate_dir=_candidate(tmp_path),
        dataset_dir=_dataset(tmp_path),
        work_dir=tmp_path / "work",
    )

    config = _FakeEvaluator.config
    assert config is not None
    assert config.allowed_hosts == ["inference.example.com"]


async def test_runner_passes_verifier_timeout_multiplier_to_harbor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify a raised verifier-phase timeout multiplier reaches Harbor's evaluator config.

    GAIA2's judge cost grows with trajectory size, so a task's own verifier
    timeout can truncate verification and lose the trial with no reward. The
    multiplier must survive the trip from the run profile into Harbor.
    """
    monkeypatch.setattr(
        "experimenter.harbor_bridge.runner.HarborNativeOutcomeEvaluator",
        _FakeEvaluator,
    )

    await HarborBridgeRunner().run(
        submission=_submission(),
        profile=_profile(verifier_timeout_multiplier=4.0),
        candidate_dir=_candidate(tmp_path),
        dataset_dir=_dataset(tmp_path),
        work_dir=tmp_path / "work",
    )

    config = _FakeEvaluator.config
    assert config is not None
    assert config.verifier_timeout_multiplier == 4.0


class _FakeJob:
    def __init__(self, config: JobConfig, job_dir: Path) -> None:
        self.config = config
        self.job_dir = job_dir

    async def run(self) -> SimpleNamespace:
        self.job_dir.mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(stats=SimpleNamespace(n_errored_trials=0))


async def test_harbor_evaluator_does_not_scope_bridge_owned_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify harbor evaluator does not scope bridge owned import."""
    candidate = _candidate(tmp_path)
    dataset_path = _dataset(tmp_path)
    dataset = HarborDataset.from_ref(DatasetRef(uri=dataset_path.as_uri()))
    captured: list[JobConfig] = []

    async def create_job(config: JobConfig) -> _FakeJob:
        captured.append(config)
        return _FakeJob(config, tmp_path / "results")

    def fail_scoping(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("bridge-owned import path must not be scoped through candidate files")

    monkeypatch.setattr(harbor_native.Job, "create", create_job)
    monkeypatch.setattr(harbor_native, "_scoped_import_path", fail_scoping)
    evaluator = HarborNativeOutcomeEvaluator(
        HarborEvaluatorConfig(
            import_path="trusted.module:Adapter",
            scope_import_path=False,
            agent_model_name="fixture-model",
            agent_env={"RUNTIME_URL": "http://localhost:8000/mcp"},
            jobs_dir=Path("results"),
        ),
        experiment_dir=tmp_path,
    )
    result = await evaluator.run(candidate, dataset)
    assert result.trials == []
    config = captured[0]
    assert isinstance(config, JobConfig)
    assert config.agents[0].import_path == "trusted.module:Adapter"
    assert config.agents[0].model_name == "fixture-model"
    # The evaluator adds TRACE_DIR so the agent writes where the trial collects.
    assert config.agents[0].env == {
        "RUNTIME_URL": "http://localhost:8000/mcp",
        "TRACE_DIR": "/workspace/traces",
    }
    assert config.environment.env == {}
    assert config.environment.delete is True
    assert config.environment.mounts is None


@pytest.mark.parametrize("prebuilt", [False, True])
@pytest.mark.parametrize("force_build", [False, True])
async def test_harbor_evaluator_mounts_shared_agent_setup_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prebuilt: bool,
    force_build: bool,
) -> None:
    candidate = _candidate(tmp_path)
    dataset_path = _dataset(tmp_path)
    if prebuilt:
        task_config = dataset_path / "generated-task" / "task.toml"
        task_config.write_text(
            task_config.read_text().replace("[environment]\n", '[environment]\ndocker_image = "example/task:pinned"\n')
        )
    dataset = HarborDataset.from_ref(DatasetRef(uri=dataset_path.as_uri()))
    captured: list[JobConfig] = []

    async def create_job(config: JobConfig) -> _FakeJob:
        captured.append(config)
        return _FakeJob(config, tmp_path / "results" / config.job_name)

    monkeypatch.setattr(harbor_native.Job, "create", create_job)
    setup_cache = tmp_path / "setup-cache"
    evaluator = HarborNativeOutcomeEvaluator(
        HarborEvaluatorConfig(
            import_path="trusted.module:Adapter",
            scope_import_path=False,
            jobs_dir=Path("results"),
            setup_cache=setup_cache,
            force_build=force_build,
        ),
        experiment_dir=tmp_path,
    )

    await evaluator.run(candidate, dataset)

    assert len(captured) == 2
    warmup, evaluated = captured
    assert warmup.install_only is True
    assert warmup.n_attempts == 1
    assert warmup.n_concurrent_trials == 1
    assert warmup.environment.force_build is force_build
    assert warmup.environment.mounts == [
        {
            "type": "bind",
            "source": str((setup_cache / "uv-cache").resolve()),
            "target": "/installed-agent/uv-cache",
        },
        {
            "type": "bind",
            "source": str((setup_cache / "python").resolve()),
            "target": "/installed-agent/python",
        },
    ]
    assert evaluated.environment.mounts == [
        {
            "type": "bind",
            "source": str((setup_cache / "uv-cache").resolve()),
            "target": "/installed-agent/setup-cache/uv-cache",
            "read_only": True,
        },
        {
            "type": "bind",
            "source": str((setup_cache / "python").resolve()),
            "target": "/installed-agent/setup-cache/python",
            "read_only": True,
        },
    ]
    assert evaluated.environment.force_build is force_build
    assert "EXPERIMENTER_SETUP_CACHE_SEED" not in warmup.agents[0].env
    assert evaluated.agents[0].env["EXPERIMENTER_SETUP_CACHE_SEED"] == "1"
    assert (setup_cache / "uv-cache").is_dir()
    assert (setup_cache / "python").is_dir()


class _HookJob:
    def __init__(self) -> None:
        self.environment_started: Any = None
        self.agent_started: Any = None
        self.cancelled: Any = None
        self.ended: Any = None

    def on_environment_started(self, callback: Any) -> _HookJob:
        self.environment_started = callback
        return self

    def on_agent_started(self, callback: Any) -> _HookJob:
        self.agent_started = callback
        return self

    def on_trial_cancelled(self, callback: Any) -> _HookJob:
        self.cancelled = callback
        return self

    def on_trial_ended(self, callback: Any) -> _HookJob:
        self.ended = callback
        return self


async def test_setup_limiter_waits_before_timed_setup_and_caps_concurrency() -> None:
    jobs = [_HookJob() for _ in range(4)]
    events = [SimpleNamespace(trial_id=uuid4()) for _ in jobs]
    for job in jobs:
        harbor_native._limit_agent_setups(cast(Any, job), 2)

    acquisitions = [asyncio.create_task(job.environment_started(event)) for job, event in zip(jobs, events)]
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert sum(task.done() for task in acquisitions) == 2

    for job, event, task in zip(jobs[:2], events[:2], acquisitions[:2]):
        await task
        await job.agent_started(event)
    await asyncio.gather(*acquisitions[2:])

    for job, event in zip(jobs[2:], events[2:]):
        await job.ended(event)


def test_setup_limiter_is_unbounded_when_unset() -> None:
    job = _HookJob()
    harbor_native._limit_agent_setups(cast(Any, job), None)
    assert job.environment_started is None
    assert job.agent_started is None
