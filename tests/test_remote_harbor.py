# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Remote evaluator and dependency-session boundary tests."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import AnyHttpUrl, ValidationError

import experimenter.harbor_bridge.dependencies as dependency_module
from experimenter.entities import (
    DatasetRef,
    DependencyRuntimeError,
    EvaluationResult,
    MetricResult,
    ResourceRef,
    TrialResult,
)
from experimenter.experimenter.components.evaluator.factory import EvaluatorFactory
from experimenter.experimenter.components.evaluator.harbor import (
    HarborDataset,
)
from experimenter.experimenter.components.evaluator.remote_harbor import (
    BRIDGE_TOKEN_ENV,
    RemoteHarborDataset,
    RemoteHarborDatasetBinding,
    RemoteHarborDependencyContext,
    RemoteHarborDependencyRuntime,
    RemoteHarborEvaluatorConfig,
    RemoteHarborOutcomeEvaluator,
    RemoteHarborTaskBinding,
    _bridge_headers,
    _evaluation_request_id,
    _EvaluationDeadline,
    _get_bridge_response,
)
from experimenter.experimenter.run import _validate_run_inputs
from experimenter.harbor_bridge.archives import create_directory_archive
from experimenter.harbor_bridge.contracts import (
    IDENTIFIER_MAX_LENGTH,
    ArchiveReference,
    DependencyExecResponse,
    DependencyStartRequest,
    EnvelopeTask,
    EvaluationEnvelope,
    EvaluationSubmission,
)
from experimenter.harbor_bridge.dependencies import HarborDependencySessionManager
from experimenter.harbor_bridge.envelopes import (
    RegisteredEnvelope,
    register_dataset_envelope,
    transport_tree_digest,
)
from experimenter.harbor_bridge.service import HarborBridgeSettings, create_app
from experimenter.model_clients import ConfiguredModelRefs, ModelConnection

_TOKEN = "remote-bridge-token-long-enough"
_BRIDGE_URL = AnyHttpUrl("http://bridge.test")


def _registered_dataset(
    tmp_path: Path,
    *,
    single_task_root: bool = False,
    dependency_access: bool = True,
) -> RegisteredEnvelope:
    dataset = tmp_path / "source"
    task = dataset if single_task_root else dataset / "base-task"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text(
        '[task]\nname = "fixture/base-task"\n[environment]\ntype = "docker"\n[verifier]\n',
        encoding="utf-8",
    )
    (task / "instruction.md").write_text("trusted instruction\n", encoding="utf-8")
    (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
    (task / "tests" / "test.sh").write_text("#!/bin/sh\n", encoding="utf-8")

    return register_dataset_envelope(
        dataset,
        catalog_root=tmp_path / "catalog",
        restricted=False,
        name="fixture",
        dependency_access=dependency_access,
    )


class _RecordingRunner:
    """Return one deterministic result while recording bridge inputs."""

    def __init__(self) -> None:
        self.calls = 0
        self.instructions: list[str] = []

    async def run(self, **kwargs: Any) -> EvaluationResult:
        self.calls += 1
        dataset_dir = cast(Path, kwargs["dataset_dir"])
        candidate_dir = cast(Path, kwargs["candidate_dir"])
        work_dir = cast(Path, kwargs["work_dir"])
        assert (candidate_dir / "main.py").is_file()
        self.instructions.append((dataset_dir / "base-task" / "instruction.md").read_text(encoding="utf-8"))
        trace = work_dir / "results" / "trace.jsonl"
        trace.parent.mkdir(exist_ok=True)
        trace.write_text('{"resourceSpans":[]}\n', encoding="utf-8")
        return EvaluationResult(
            id="bridge-result",
            metadata={
                "baseline_reuse": "shared-baseline",
                "baseline_evaluation_policy": {"attempts": 1},
            },
            trials=[
                TrialResult(
                    id="base-task__0",
                    task_id="base-task",
                    attempt=0,
                    status="completed",
                    trace=ResourceRef(uri=trace.as_uri(), description="trace"),
                    metrics={"reward": MetricResult(name="reward", value=1.0)},
                )
            ],
        )


async def test_remote_evaluator_submits_and_translates_trials(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Submit sandbox inputs through the bridge and return its normalized trial result."""
    monkeypatch.chdir(tmp_path)
    registered = _registered_dataset(tmp_path)
    sandbox_dataset = tmp_path / "sandbox-dataset"
    shutil.copytree(registered.dataset_path, sandbox_dataset)
    (sandbox_dataset / "base-task" / "instruction.md").write_text("changed\n", encoding="utf-8")
    candidates = [tmp_path / "agent-0", tmp_path / "agent-1"]
    for candidate in candidates:
        candidate.mkdir()
        (candidate / "main.py").write_text("raise AssertionError('host import')\n", encoding="utf-8")
    runner = _RecordingRunner()
    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=tmp_path / "jobs",
            catalog_root=tmp_path / "catalog",
            token=_TOKEN,
        ),
        runner=runner,
    )
    monkeypatch.setenv(BRIDGE_TOKEN_ENV, _TOKEN)
    config = RemoteHarborEvaluatorConfig(
        bridge_url=_BRIDGE_URL,
        run_profile="smoke",
        poll_interval_sec=0.01,
        max_archive_bytes=1_048_576,
    )
    evaluator = RemoteHarborOutcomeEvaluator(
        config,
        experiment_dir=Path("experiment"),
        transport=httpx.ASGITransport(app=app),
    )
    dataset = HarborDataset.from_ref(DatasetRef(uri=sandbox_dataset.as_uri()))

    baseline_result = await evaluator.run(candidates[0], dataset)
    result = await evaluator.run(candidates[1], dataset)
    binding_path = tmp_path / "validation.binding.json"
    binding_path.write_text(
        RemoteHarborDatasetBinding(
            dataset_id="validation",
            envelope_id=registered.manifest.envelope_id,
            envelope_digest=registered.manifest.envelope_digest,
            tasks=[
                RemoteHarborTaskBinding(
                    task_id=task.task_id,
                )
                for task in registered.manifest.tasks
            ],
        ).model_dump_json(),
        encoding="utf-8",
    )
    held_out_dataset = RemoteHarborDataset.from_ref(
        DatasetRef(uri=binding_path.as_uri(), metadata={"id": "validation", "remote_harbor_binding": True})
    )
    held_out_result = await evaluator.run(candidates[1], held_out_dataset)

    assert runner.calls == 3
    assert runner.instructions == ["trusted instruction\n"] * 3
    assert baseline_result.aggregate_metrics == {"reward": 1.0}
    assert baseline_result.metadata["baseline_reuse"] == "shared-baseline"
    assert baseline_result.metadata["baseline_evaluation_policy"] == {"attempts": 1}
    assert result.aggregate_metrics == {"reward": 1.0}
    assert result.trials[0].task_id == "base-task"
    assert held_out_result.trials[0].task_id == "base-task"
    assert result.trials[0].trace is not None
    assert Path(result.trials[0].trace.uri.removeprefix("file://")).read_text(encoding="utf-8") == (
        '{"resourceSpans":[]}\n'
    )
    runtime = evaluator._dependency_runtime(dataset, dataset.tasks[0])
    assert isinstance(runtime, RemoteHarborDependencyRuntime)
    assert runtime.max_archive_bytes == 1_048_576

    result_dir = tmp_path / "experiment" / "eval-and-optimize" / "results" / f"agent-1-{dataset.id}"
    first_request_id = json.loads((result_dir / "metadata.json").read_text(encoding="utf-8"))["request_id"]
    resumed = RemoteHarborOutcomeEvaluator(
        config,
        experiment_dir=Path("experiment"),
        transport=httpx.ASGITransport(app=app),
    )
    await resumed.run(candidates[1], dataset)
    assert runner.calls == 4  # The fake runner cannot skip Harbor trials.
    second_request_id = json.loads((result_dir / "metadata.json").read_text(encoding="utf-8"))["request_id"]
    assert first_request_id != second_request_id
    assert (tmp_path / "jobs" / first_request_id / "submission.json").is_file()
    assert (tmp_path / "jobs" / second_request_id / "submission.json").is_file()
    assert list((tmp_path / "jobs").glob("agent-1-validation-*/submission.json"))

    changed_candidate = tmp_path / "agent-2"
    shutil.copytree(candidates[1], changed_candidate)
    (changed_candidate / "main.py").write_text("print('changed')\n", encoding="utf-8")
    await resumed.run(changed_candidate, dataset)
    batch = dataset.subset(["base-task"])
    await resumed.run(candidates[1], batch)
    assert list((tmp_path / "jobs").glob(f"agent-1-{batch.id}-*/submission.json"))
    assert runner.calls == 6

    for invocation in (1, 2):
        (candidates[1] / "main.py").write_text(f"print('revision {invocation}')\n", encoding="utf-8")
        job_name = f"agent-1-train-candidate-revision-{invocation}"
        options = config.model_copy(update={"job_name": job_name, "jobs_dir": tmp_path / job_name})
        await resumed.run(candidates[1], dataset, options=options)
        submission = json.loads((tmp_path / "jobs" / job_name / "submission.json").read_text(encoding="utf-8"))
        assert submission["request_id"] == job_name
    assert runner.calls == 8


def test_remote_evaluation_request_ids_are_unique_and_bounded() -> None:
    first = _evaluation_request_id("agent-1", "train")
    second = _evaluation_request_id("agent-1", "train")
    assert first != second
    assert first.startswith("agent-1-train-")
    assert len(_evaluation_request_id("a" * 200, "d" * 200)) <= IDENTIFIER_MAX_LENGTH


@pytest.mark.asyncio
async def test_remote_evaluator_cancels_bridge_job_when_run_budget_expires(tmp_path: Path, monkeypatch) -> None:
    registered = _registered_dataset(tmp_path)
    candidate = tmp_path / "agent-0"
    candidate.mkdir()
    (candidate / "main.py").write_text("pass\n", encoding="utf-8")
    requests: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.method)
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "agent-0-test", "state": "pending"})
        if request.method == "GET":
            return httpx.Response(200, json={"job_id": "agent-0-test", "state": "running"})
        return httpx.Response(204)

    monkeypatch.setenv(BRIDGE_TOKEN_ENV, _TOKEN)
    evaluator = RemoteHarborOutcomeEvaluator(
        RemoteHarborEvaluatorConfig(
            bridge_url=_BRIDGE_URL,
            poll_interval_sec=0.01,
            evaluation_timeout_sec=1.0,
            max_archive_bytes=1_048_576,
        ),
        experiment_dir=tmp_path / "experiment",
        transport=httpx.MockTransport(respond),
    )
    dataset = HarborDataset.from_ref(DatasetRef(uri=registered.dataset_path.as_uri()))

    with pytest.raises(TimeoutError, match="Harbor bridge evaluation timed out"):
        await evaluator.run(candidate, dataset)

    assert requests[0] == "POST"
    assert "GET" in requests
    assert requests[-1] == "DELETE"


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup", ["complete", "reject", "timeout"])
async def test_remote_cancellation_is_owned_bounded_and_preserves_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, cleanup: str
) -> None:
    registered = _registered_dataset(tmp_path)
    candidate = tmp_path / "agent-0"
    candidate.mkdir()
    (candidate / "main.py").write_text("pass\n")
    polling = asyncio.Event()
    deleting = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    interrupted = asyncio.Event()
    original: list[BaseException] = []
    cleanup_timeouts: list[asyncio.Timeout] = []
    configured_deadlines: list[float | None] = []
    real_timeout = asyncio.timeout

    def controlled_timeout(delay: float | None) -> asyncio.Timeout:
        current = asyncio.current_task()
        if cleanup == "timeout" and current is not None and current.get_name() == "harbor-cancel-cancel-test":
            configured_deadlines.append(delay)
            deadline = real_timeout(None)
            cleanup_timeouts.append(deadline)
            return deadline
        return real_timeout(delay)

    monkeypatch.setattr(asyncio, "timeout", controlled_timeout)

    async def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "cancel-test", "state": "pending"})
        if request.method == "GET":
            polling.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError as error:
                original.append(error)
                raise
        deleting.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            interrupted.set()
            raise
        finished.set()
        return httpx.Response(503 if cleanup == "reject" else 204)

    monkeypatch.setenv(BRIDGE_TOKEN_ENV, _TOKEN)
    evaluator = RemoteHarborOutcomeEvaluator(
        RemoteHarborEvaluatorConfig(bridge_url=_BRIDGE_URL, request_timeout_sec=1),
        experiment_dir=tmp_path / "experiment",
        transport=httpx.MockTransport(respond),
    )
    dataset = HarborDataset.from_ref(DatasetRef(uri=registered.dataset_path.as_uri()))
    before = asyncio.all_tasks()
    task = asyncio.create_task(evaluator.run(candidate, dataset))
    await asyncio.wait_for(polling.wait(), 3)
    task.cancel()
    await asyncio.wait_for(deleting.wait(), 3)
    if cleanup == "timeout":
        # Control expiration while retaining asyncio's actual timeout/cancellation
        # mechanism, so scheduler load cannot make a wall-clock assertion flaky.
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done(), "Repeated cancellation abandoned remote cleanup"
        assert configured_deadlines == [1]
        assert len(cleanup_timeouts) == 1
        cleanup_timeouts[0].reschedule(asyncio.get_running_loop().time())
    else:
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done(), "Repeated cancellation abandoned remote cleanup"
        release.set()
    async with asyncio.timeout(2):
        with pytest.raises(asyncio.CancelledError) as raised:
            await task
    assert raised.value is original[0]
    assert not [pending for pending in asyncio.all_tasks() - before if not pending.done()]
    if cleanup == "timeout":
        assert configured_deadlines == [1], "Repeated cancellation restarted the cleanup deadline"
        assert len(cleanup_timeouts) == 1 and cleanup_timeouts[0].expired()
        assert interrupted.is_set() and not finished.is_set()
        assert "TimeoutError" in caplog.text
    else:
        assert finished.is_set() and not interrupted.is_set()
        assert ("HTTP 503" in caplog.text) == (cleanup == "reject")


def test_remote_dataset_binding_has_no_validation_task_content(tmp_path: Path) -> None:
    """A held-out binding supplies bridge identity without copying Harbor tasks."""
    registered = _registered_dataset(tmp_path)
    binding = RemoteHarborDatasetBinding(
        dataset_id="validation",
        envelope_id=registered.manifest.envelope_id,
        envelope_digest=registered.manifest.envelope_digest,
        tasks=[
            RemoteHarborTaskBinding(
                task_id=task.task_id,
            )
            for task in registered.manifest.tasks
        ],
    )
    binding_path = tmp_path / "validation.binding.json"
    binding_path.write_text(binding.model_dump_json(), encoding="utf-8")

    model = ModelConnection(model="served", endpoint="https://models.example/v1")
    refs = ConfiguredModelRefs(default=model)
    held_out = DatasetRef(uri=binding_path.as_uri(), metadata={"id": "validation", "remote_harbor_binding": True})
    assert (
        _validate_run_inputs(
            tmp_path,
            DatasetRef(uri=tmp_path.as_uri()),
            held_out,
            refs,
        )
        is refs
    )

    dataset = RemoteHarborDataset.from_ref(
        DatasetRef(uri=binding_path.as_uri(), metadata={"id": "validation", "remote_harbor_binding": True})
    )
    task = dataset.tasks[0]
    runtime = RemoteHarborOutcomeEvaluator(RemoteHarborEvaluatorConfig(bridge_url=_BRIDGE_URL))._dependency_runtime(
        dataset, task
    )

    assert runtime.task_id == task.id
    assert task.inputs == {}
    assert task.resources == {}
    assert "trusted instruction" not in binding_path.read_text(encoding="utf-8")


async def test_dependency_command_extends_client_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dependency command extends client timeout."""
    captured_timeout: dict[str, float] = {}

    def respond(request: httpx.Request) -> httpx.Response:
        captured_timeout.update(request.extensions["timeout"])
        return httpx.Response(200, json={"stdout": "", "stderr": "", "returncode": 0})

    monkeypatch.setenv(BRIDGE_TOKEN_ENV, _TOKEN)
    registered = _registered_dataset(tmp_path)
    config = RemoteHarborEvaluatorConfig(
        bridge_url=_BRIDGE_URL,
        request_timeout_sec=5,
    )
    evaluator = RemoteHarborOutcomeEvaluator(config, transport=httpx.MockTransport(respond))
    dataset = HarborDataset.from_ref(DatasetRef(uri=registered.dataset_path.as_uri()))
    runtime = evaluator._dependency_runtime(dataset, dataset.tasks[0])
    assert isinstance(runtime, RemoteHarborDependencyRuntime)
    runtime._session_id = "dependency-session"
    runtime._capability = "capability"

    await runtime.execute("pwd", timeout=120)

    assert captured_timeout["read"] == 130


async def test_bridge_poll_retries_a_transient_disconnect() -> None:
    """A dropped status connection must not terminate an in-progress evaluation."""
    calls = 0

    def respond(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response")
        return httpx.Response(200, json={"state": "running"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        response = await _get_bridge_response(
            client,
            "http://bridge.test/v1/evaluations/eval-1",
            headers={"Authorization": "Bearer token"},
            retries=3,
            retry_delay_sec=0.001,
        )

    assert response.status_code == 200
    assert calls == 3


def test_queued_time_does_not_consume_the_run_budget() -> None:
    """Waiting for bridge capacity must not spend the evaluation's running budget."""
    deadline = _EvaluationDeadline(queue_timeout_sec=1000.0, run_timeout_sec=10.0, now=0.0)

    # Queued well past the run budget: only the queue budget applies while pending.
    assert deadline.expired(900.0) is None

    deadline.started(900.0)

    assert deadline.expired(909.0) is None
    assert deadline.expired(910.0) == "Harbor bridge evaluation timed out"


def test_evaluation_that_never_starts_still_times_out() -> None:
    """A permanently queued evaluation fails on its own budget instead of hanging."""
    deadline = _EvaluationDeadline(queue_timeout_sec=100.0, run_timeout_sec=10.0, now=0.0)

    assert deadline.expired(99.0) is None
    assert deadline.expired(100.0) == "Harbor bridge evaluation timed out while queued"


def test_run_budget_starts_once_and_is_not_extended() -> None:
    """Later running polls must not keep pushing the run deadline out."""
    deadline = _EvaluationDeadline(queue_timeout_sec=1000.0, run_timeout_sec=10.0, now=0.0)

    deadline.started(100.0)
    deadline.started(105.0)

    assert deadline.expired(110.0) == "Harbor bridge evaluation timed out"


def test_remote_evaluator_binds_static_template_to_bridge_runtime(tmp_path: Path) -> None:
    """Verify remote evaluator binds static template to bridge runtime."""
    registered = _registered_dataset(tmp_path, single_task_root=True)
    generated_suite = tmp_path / "generated"
    shutil.copytree(registered.dataset_path, generated_suite / "source")

    evaluator = RemoteHarborOutcomeEvaluator(RemoteHarborEvaluatorConfig(bridge_url=_BRIDGE_URL))
    dataset = HarborDataset.from_ref(DatasetRef(uri=generated_suite.as_uri()))
    runtime = evaluator._dependency_runtime(dataset, dataset.tasks[0])
    assert isinstance(runtime, RemoteHarborDependencyRuntime)
    assert runtime.task_id == "source"


def test_factory_selects_remote_evaluator_without_local_fallback() -> None:
    """Verify factory selects remote evaluator without local fallback."""
    evaluator = EvaluatorFactory().build_evaluator("remote-harbor", {"bridge_url": "http://bridge.test"})

    assert isinstance(evaluator, RemoteHarborOutcomeEvaluator)


def test_factory_fails_closed_when_bridge_url_is_missing() -> None:
    """Verify factory fails closed when bridge URL is missing."""
    with pytest.raises(ValidationError, match="bridge_url"):
        EvaluatorFactory().build_evaluator("remote-harbor", {})


def test_openshell_bridge_request_uses_provider_placeholder(monkeypatch) -> None:
    """Verify openshell bridge request uses provider placeholder."""
    placeholder = "openshell:resolve:env:EXPERIMENTER_HARBOR_BRIDGE_TOKEN"
    monkeypatch.setenv(BRIDGE_TOKEN_ENV, placeholder)

    assert _bridge_headers(BRIDGE_TOKEN_ENV) == {"Authorization": f"Bearer {placeholder}"}


def test_openshell_bridge_request_fails_without_provider_placeholder(monkeypatch) -> None:
    """Verify openshell bridge request fails without provider placeholder."""
    monkeypatch.delenv(BRIDGE_TOKEN_ENV, raising=False)

    with pytest.raises(DependencyRuntimeError, match=BRIDGE_TOKEN_ENV):
        _bridge_headers(BRIDGE_TOKEN_ENV)


async def test_dependency_shutdown_preserves_body_error_and_clears_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Close timeouts are diagnostic, while body errors and state cleanup are preserved."""

    class StartedContext(RemoteHarborDependencyContext):
        async def __aenter__(self) -> RemoteHarborDependencyRuntime:
            return self.runtime

    def timeout(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setenv(BRIDGE_TOKEN_ENV, _TOKEN)
    registered = _registered_dataset(tmp_path)
    config = RemoteHarborEvaluatorConfig(bridge_url=_BRIDGE_URL)
    evaluator = RemoteHarborOutcomeEvaluator(config, transport=httpx.MockTransport(timeout))
    dataset = HarborDataset.from_ref(DatasetRef(uri=registered.dataset_path.as_uri()))
    runtime = evaluator._dependency_runtime(dataset, dataset.tasks[0])
    assert isinstance(runtime, RemoteHarborDependencyRuntime)
    context = StartedContext(runtime)

    runtime._session_id = "dependency-session"
    runtime._capability = "capability"
    with pytest.raises(httpx.ReadTimeout, match="timed out"):
        async with context:
            pass
    assert runtime._session_id is None
    assert runtime._capability is None

    runtime._session_id = "dependency-session"
    runtime._capability = "capability"
    with pytest.raises(RuntimeError, match="body failed"):
        async with context:
            raise RuntimeError("body failed")
    assert runtime._session_id is None
    assert runtime._capability is None
    assert caplog.text.count("Harbor dependency shutdown failed while preserving the task-shell body error") == 1


async def test_dependency_shutdown_uses_its_explicit_extended_read_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Harbor close gets time to stop containers without extending other I/O phases."""
    captured_timeout: dict[str, float] = {}

    def respond(request: httpx.Request) -> httpx.Response:
        captured_timeout.update(request.extensions["timeout"])
        return httpx.Response(204)

    monkeypatch.setenv(BRIDGE_TOKEN_ENV, _TOKEN)
    registered = _registered_dataset(tmp_path)
    config = RemoteHarborEvaluatorConfig(
        bridge_url=_BRIDGE_URL,
        request_timeout_sec=5,
        dependency_close_read_timeout_sec=90,
    )
    evaluator = RemoteHarborOutcomeEvaluator(config, transport=httpx.MockTransport(respond))
    dataset = HarborDataset.from_ref(DatasetRef(uri=registered.dataset_path.as_uri()))
    runtime = evaluator._dependency_runtime(dataset, dataset.tasks[0])
    context = RemoteHarborDependencyContext(runtime)
    runtime._session_id = "dependency-session"
    runtime._capability = "capability"

    assert await context.__aexit__(None, None, None) is False

    assert captured_timeout == {"connect": 5, "read": 90, "write": 5, "pool": 5}


async def test_dependency_setup_uses_its_explicit_extended_read_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Harbor setup gets time to build containers without extending other I/O phases."""
    captured_timeout: dict[str, float] = {}

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            captured_timeout.update(request.extensions["timeout"])
            return httpx.Response(
                201,
                json={"session_id": "dependency-session", "capability_token": "c" * 32},
            )
        return httpx.Response(204)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(BRIDGE_TOKEN_ENV, _TOKEN)
    registered = _registered_dataset(tmp_path)
    config = RemoteHarborEvaluatorConfig(
        bridge_url=_BRIDGE_URL,
        request_timeout_sec=5,
        dependency_setup_read_timeout_sec=90,
    )
    evaluator = RemoteHarborOutcomeEvaluator(config, transport=httpx.MockTransport(respond))
    dataset = HarborDataset.from_ref(DatasetRef(uri=registered.dataset_path.as_uri()))
    runtime = evaluator._dependency_runtime(dataset, dataset.tasks[0])

    async with runtime.context():
        pass

    assert captured_timeout == {"connect": 5, "read": 90, "write": 5, "pool": 5}


async def test_dependency_setup_retries_with_the_same_request_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lost creation response is recovered through the bridge's idempotency key."""
    request_ids: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/dependencies":
            request_id = json.loads(parse_qs(request.content.decode())["metadata"][0])["request_id"]
            request_ids.append(request_id)
            if len(request_ids) == 1:
                raise httpx.RemoteProtocolError("response was lost")
            return httpx.Response(
                201,
                json={"session_id": "dependency-session", "capability_token": "c" * 32},
            )
        if request.method == "DELETE":
            return httpx.Response(204)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    monkeypatch.setenv(BRIDGE_TOKEN_ENV, _TOKEN)
    registered = _registered_dataset(tmp_path)
    config = RemoteHarborEvaluatorConfig(
        bridge_url=_BRIDGE_URL,
        bridge_request_retries=1,
        poll_interval_sec=0.01,
    )
    evaluator = RemoteHarborOutcomeEvaluator(config, transport=httpx.MockTransport(respond))
    dataset = HarborDataset.from_ref(DatasetRef(uri=registered.dataset_path.as_uri()))
    runtime = evaluator._dependency_runtime(dataset, dataset.tasks[0])

    async with runtime.context():
        pass

    assert len(request_ids) == 2
    assert len(set(request_ids)) == 1


@pytest.mark.parametrize("force_build", [False, True])
@pytest.mark.parametrize("with_candidate", [False, True])
async def test_dependency_session_id_is_bounded_and_runtime_is_stopped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    force_build: bool,
    with_candidate: bool,
) -> None:
    """Verify dependency session id is bounded and runtime is stopped."""
    contexts: list[Any] = []
    runtimes: list[Any] = []

    class FakeContext:
        def __init__(self, runtime: Any, *, temp_root: Path) -> None:
            del temp_root
            self.stopped = False
            contexts.append(self)
            runtimes.append(runtime)

        async def __aenter__(self) -> FakeContext:
            return self

        async def __aexit__(self, *args: object) -> bool:
            del args
            self.stopped = True
            return False

    monkeypatch.setattr(dependency_module, "HarborDependencyContext", FakeContext)
    manager = HarborDependencySessionManager(agent_env={"INFERENCE_API_KEY": "test-key"}, force_build=force_build)
    request = DependencyStartRequest(
        request_id="r" * IDENTIFIER_MAX_LENGTH,
        envelope_id="envelope",
        envelope_digest=f"sha256:{'0' * 64}",
        task_id="task",
        candidate_label="agent-0" if with_candidate else None,
        candidate=ArchiveReference(digest=f"sha256:{'1' * 64}") if with_candidate else None,
    )

    session_id = await manager.start(
        request,
        task_dir=tmp_path / "task",
        work_dir=tmp_path / "work",
        candidate_dir=tmp_path / "candidate" if with_candidate else None,
    )

    assert len(session_id) == IDENTIFIER_MAX_LENGTH
    assert session_id.startswith("r")
    assert runtimes[0].force_build is (force_build if with_candidate else False)
    assert runtimes[0].agent_env == {"INFERENCE_API_KEY": "test-key"}
    await manager.stop(session_id)
    assert contexts[0].stopped is True


async def test_dependency_session_capacity_wait_is_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A forgotten session must not make the next start wait forever."""

    class FakeContext:
        def __init__(self, runtime: Any, *, temp_root: Path) -> None:
            del runtime, temp_root

        async def __aenter__(self) -> FakeContext:
            return self

        async def __aexit__(self, *args: object) -> bool:
            del args
            return False

    monkeypatch.setattr(dependency_module, "HarborDependencyContext", FakeContext)
    manager = HarborDependencySessionManager(max_concurrent_sessions=1, capacity_wait_timeout_sec=0.01)
    request = DependencyStartRequest(
        request_id="capacity",
        envelope_id="envelope",
        envelope_digest=f"sha256:{'0' * 64}",
        task_id="task",
    )
    session_id = await manager.start(request, task_dir=tmp_path / "task", work_dir=tmp_path / "first")

    with pytest.raises(dependency_module.DependencyCapacityError, match="Timed out"):
        await manager.start(request, task_dir=tmp_path / "task", work_dir=tmp_path / "second")

    await manager.stop(session_id)


class _FakeDependencySessions:
    def __init__(self) -> None:
        self.started: DependencyStartRequest | None = None
        self.start_calls = 0
        self.stopped: str | None = None
        self.candidate_source: str | None = None

    async def start(
        self,
        request: DependencyStartRequest,
        *,
        task_dir: Path,
        work_dir: Path,
        candidate_dir: Path | None = None,
    ) -> str:
        self.start_calls += 1
        assert task_dir.is_dir()
        assert work_dir.is_dir()
        if request.candidate is None:
            assert candidate_dir is None
        else:
            assert candidate_dir is not None and candidate_dir.is_dir()
            self.candidate_source = (candidate_dir / "main.py").read_text(encoding="utf-8")
        self.started = request
        return "dependency-session"

    async def execute(self, session_id: str, request) -> DependencyExecResponse:
        assert session_id == "dependency-session"
        return DependencyExecResponse(stdout=request.command, stderr="", returncode=0)

    async def stop(self, session_id: str) -> None:
        self.stopped = session_id

    async def close(self) -> None:
        return None


def test_dependency_api_uses_opaque_capability_and_rejects_authority(tmp_path: Path) -> None:
    """Verify dependency API uses opaque capability and rejects authority."""
    registered = _registered_dataset(tmp_path)
    sessions = _FakeDependencySessions()
    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=tmp_path / "jobs",
            catalog_root=tmp_path / "catalog",
            token=_TOKEN,
        ),
        dependency_sessions=cast(Any, sessions),
    )
    metadata = DependencyStartRequest(
        request_id="dependency-test",
        envelope_id=registered.manifest.envelope_id,
        envelope_digest=registered.manifest.envelope_digest,
        task_id="base-task",
    )
    auth = {"Authorization": f"Bearer {_TOKEN}"}
    with TestClient(app) as client:
        rejected = metadata.model_dump()
        rejected["image"] = "attacker/image:latest"
        assert (
            client.post(
                "/v1/dependencies",
                data={"metadata": json.dumps(rejected)},
                headers=auth,
            ).status_code
            == 422
        )

        started = client.post(
            "/v1/dependencies",
            data={"metadata": metadata.model_dump_json()},
            headers=auth,
        )
        assert started.status_code == 201
        capability = started.json()["capability_token"]
        assert (
            client.post(
                "/v1/dependencies/dependency-session/exec",
                json={"command": "pwd"},
                headers=auth,
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/v1/dependencies/dependency-session/exec",
                json={"command": "pwd"},
                headers=[
                    (b"Authorization", f"Bearer {_TOKEN}".encode()),
                    (b"X-Experimenter-Dependency-Capability", "café".encode("latin-1")),
                ],
            ).status_code
            == 403
        )
        executed = client.post(
            "/v1/dependencies/dependency-session/exec",
            json={"command": "pwd"},
            headers={**auth, "X-Experimenter-Dependency-Capability": capability},
        )
        assert executed.json() == {"stdout": "pwd", "stderr": "", "returncode": 0}
        stopped = client.delete(
            "/v1/dependencies/dependency-session",
            headers={**auth, "X-Experimenter-Dependency-Capability": capability},
        )
        assert stopped.status_code == 204
    assert sessions.started == metadata
    assert sessions.stopped == "dependency-session"


def test_dependency_api_reuses_a_session_for_the_same_request_id(tmp_path: Path) -> None:
    """A retried creation request returns the original session and capability."""
    registered = _registered_dataset(tmp_path)
    sessions = _FakeDependencySessions()
    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=tmp_path / "jobs",
            catalog_root=tmp_path / "catalog",
            token=_TOKEN,
        ),
        dependency_sessions=cast(Any, sessions),
    )
    metadata = DependencyStartRequest(
        request_id="dependency-idempotent",
        envelope_id=registered.manifest.envelope_id,
        envelope_digest=registered.manifest.envelope_digest,
        task_id="base-task",
    )
    auth = {"Authorization": f"Bearer {_TOKEN}"}

    with TestClient(app) as client:
        first = client.post(
            "/v1/dependencies",
            data={"metadata": metadata.model_dump_json()},
            headers=auth,
        )
        retried = client.post(
            "/v1/dependencies",
            data={"metadata": metadata.model_dump_json()},
            headers=auth,
        )
        conflicting = client.post(
            "/v1/dependencies",
            data={"metadata": metadata.model_copy(update={"task_id": "another-task"}).model_dump_json()},
            headers=auth,
        )
        stopped = client.delete(
            f"/v1/dependencies/{first.json()['session_id']}",
            headers={**auth, "X-Experimenter-Dependency-Capability": first.json()["capability_token"]},
        )

    assert first.status_code == 201
    assert retried.status_code == 201
    assert retried.json() == first.json()
    assert conflicting.status_code == 409
    assert sessions.start_calls == 1
    assert stopped.status_code == 204


def test_dependency_api_clears_capability_and_work_dir_when_stop_fails(tmp_path: Path) -> None:
    """A runtime cleanup failure must not retain capability state or candidate data."""

    class FailingStopSessions(_FakeDependencySessions):
        async def stop(self, session_id: str) -> None:
            self.stopped = session_id
            raise RuntimeError("cleanup failed")

    registered = _registered_dataset(tmp_path)
    sessions = FailingStopSessions()
    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=tmp_path / "jobs",
            catalog_root=tmp_path / "catalog",
            token=_TOKEN,
        ),
        dependency_sessions=cast(Any, sessions),
    )
    metadata = DependencyStartRequest(
        request_id="dependency-cleanup",
        envelope_id=registered.manifest.envelope_id,
        envelope_digest=registered.manifest.envelope_digest,
        task_id="base-task",
    )
    auth = {"Authorization": f"Bearer {_TOKEN}"}
    with TestClient(app, raise_server_exceptions=False) as client:
        started = client.post(
            "/v1/dependencies",
            data={"metadata": metadata.model_dump_json()},
            headers=auth,
        )
        capability = started.json()["capability_token"]
        stopped = client.delete(
            "/v1/dependencies/dependency-session",
            headers={**auth, "X-Experimenter-Dependency-Capability": capability},
        )
        assert stopped.status_code == 500
        assert (
            client.post(
                "/v1/dependencies/dependency-session/exec",
                json={"command": "pwd"},
                headers={**auth, "X-Experimenter-Dependency-Capability": capability},
            ).status_code
            == 404
        )

    assert not list((tmp_path / "jobs").glob("dependency-*"))


def test_dependency_api_accepts_verified_candidate_snapshot(tmp_path: Path) -> None:
    """Candidate source crosses the bridge only with matching label and tree digest."""
    registered = _registered_dataset(tmp_path)
    candidate = tmp_path / "agent-7"
    candidate.mkdir()
    (candidate / "main.py").write_text("print('snapshot')\n", encoding="utf-8")
    archive = tmp_path / "candidate.tar.gz"
    create_directory_archive(candidate, archive)
    metadata = DependencyStartRequest(
        request_id="dependency-candidate",
        envelope_id=registered.manifest.envelope_id,
        envelope_digest=registered.manifest.envelope_digest,
        task_id="base-task",
        candidate_label="agent-7",
        candidate=ArchiveReference(digest=transport_tree_digest(candidate)),
    )
    sessions = _FakeDependencySessions()
    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=tmp_path / "jobs",
            catalog_root=tmp_path / "catalog",
            token=_TOKEN,
        ),
        dependency_sessions=cast(Any, sessions),
    )
    bad_metadata = metadata.model_copy(update={"candidate": ArchiveReference(digest=f"sha256:{'0' * 64}")})
    with TestClient(app) as client:
        with archive.open("rb") as candidate_handle:
            rejected = client.post(
                "/v1/dependencies",
                data={"metadata": bad_metadata.model_dump_json()},
                files={"candidate": ("candidate.tar.gz", candidate_handle, "application/gzip")},
                headers={"Authorization": f"Bearer {_TOKEN}"},
            )
        with archive.open("rb") as candidate_handle:
            response = client.post(
                "/v1/dependencies",
                data={"metadata": metadata.model_dump_json()},
                files={"candidate": ("candidate.tar.gz", candidate_handle, "application/gzip")},
                headers={"Authorization": f"Bearer {_TOKEN}"},
            )
    assert rejected.status_code == 422
    assert response.status_code == 201
    assert sessions.candidate_source == "print('snapshot')\n"


def test_dependency_api_rejects_envelope_without_runtime_access(tmp_path: Path) -> None:
    """A sandbox cannot turn a validation-only envelope into a task shell."""
    registered = _registered_dataset(tmp_path, dependency_access=False)
    metadata = DependencyStartRequest(
        request_id="dependency-forged",
        envelope_id=registered.manifest.envelope_id,
        envelope_digest=registered.manifest.envelope_digest,
        task_id="base-task",
    )
    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=tmp_path / "jobs",
            catalog_root=tmp_path / "catalog",
            token=_TOKEN,
        ),
        dependency_sessions=cast(Any, _FakeDependencySessions()),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/dependencies",
            data={"metadata": metadata.model_dump_json()},
            headers={"Authorization": f"Bearer {_TOKEN}"},
        )
    assert response.status_code == 422


@pytest.mark.parametrize("endpoint", ["evaluations", "dependencies"])
@pytest.mark.parametrize("transport", ["metadata", "multipart"])
def test_bridge_rejects_task_overlay_authority(tmp_path: Path, endpoint: str, transport: str) -> None:
    registered = _registered_dataset(tmp_path)
    candidate = tmp_path / "agent-1"
    candidate.mkdir()
    (candidate / "main.py").write_text("print('answer')\n")
    archive = tmp_path / "candidate.tar.gz"
    create_directory_archive(candidate, archive)
    if endpoint == "evaluations":
        metadata = EvaluationSubmission(
            request_id="overlay-test",
            candidate_label="agent-1",
            envelope=EvaluationEnvelope(
                id=registered.manifest.envelope_id,
                digest=registered.manifest.envelope_digest,
                tasks=[EnvelopeTask(task_id="base-task")],
            ),
            candidate=ArchiveReference(digest=transport_tree_digest(candidate)),
        ).model_dump(mode="json")
        files = {"candidate": ("candidate.tar.gz", archive.read_bytes(), "application/gzip")}
        model = EvaluationSubmission
        removed_field = "overlay"
    else:
        metadata = DependencyStartRequest(
            request_id="overlay-test",
            envelope_id=registered.manifest.envelope_id,
            envelope_digest=registered.manifest.envelope_digest,
            task_id="base-task",
        ).model_dump(mode="json")
        files = {}
        model = DependencyStartRequest
        removed_field = "overlay_digest"
    model.model_validate(metadata)  # Prove the request is otherwise valid.
    if transport == "metadata":
        metadata[removed_field] = (
            {"digest": transport_tree_digest(candidate)}
            if endpoint == "evaluations"
            else transport_tree_digest(candidate)
        )
    else:
        files["overlay"] = ("overlay.tar.gz", archive.read_bytes(), "application/gzip")
    runner = _RecordingRunner()
    sessions = _FakeDependencySessions()
    app = create_app(
        settings=HarborBridgeSettings(storage_root=tmp_path / "jobs", catalog_root=tmp_path / "catalog", token=_TOKEN),
        runner=runner,
        dependency_sessions=cast(Any, sessions),
    )
    with TestClient(app) as client:
        response = client.post(
            f"/v1/{endpoint}",
            data={"metadata": json.dumps(metadata)},
            files=files or None,
            headers={"Authorization": f"Bearer {_TOKEN}"},
        )
    assert response.status_code == 422
    assert runner.calls == 0
    if transport == "metadata":
        assert response.json()["detail"] == f"Invalid evaluation metadata at: {removed_field}"
