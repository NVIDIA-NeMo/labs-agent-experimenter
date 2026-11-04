# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Job API tests with a deterministic runner and no Docker."""

from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
from fastapi.testclient import TestClient
from harbor.models.job.config import RetryConfig
from pydantic import ValidationError

from experimenter.entities import (
    EvaluationResult,
    MetricResult,
    ResourceRef,
    TrialResult,
)
from experimenter.harbor_bridge.archives import (
    create_directory_archive,
    extract_directory_archive,
)
from experimenter.harbor_bridge.contracts import (
    ArchiveReference,
    BridgeRuntimeConfig,
    EnvelopeTask,
    EvaluationEnvelope,
    EvaluationSubmission,
    default_standard_retry,
    standard_retry_from_config,
)
from experimenter.harbor_bridge.envelopes import (
    RegisteredEnvelope,
    register_dataset_envelope,
    transport_tree_digest,
)
from experimenter.harbor_bridge.service import (
    RUN_PROFILES,
    HarborBridgeSettings,
    RunProfile,
    _bridge_agent_env,
    create_app,
    main,
)

_TOKEN = "bridge-token-long-enough"
_SERVICE_LOGGER = "uvicorn.error.experimenter.harbor_bridge"


def test_bridge_rejects_atif_profiles_and_settings(tmp_path: Path) -> None:
    profile = RUN_PROFILES["standard"].model_dump()
    profile["trace_format"] = "atif"
    with pytest.raises(ValidationError, match="trace_format"):
        RunProfile.model_validate(profile)

    settings = {"storage_root": tmp_path, "catalog_root": tmp_path, "token": _TOKEN}
    HarborBridgeSettings.model_validate(settings)
    with pytest.raises(ValidationError, match="standard_trace_format"):
        HarborBridgeSettings.model_validate({**settings, "standard_trace_format": "atif"})


def test_standard_profile_preserves_existing_defaults_with_partial_retry_override(tmp_path: Path) -> None:
    assert RUN_PROFILES["standard"].attempts == 3
    assert RUN_PROFILES["standard"].concurrency == 4
    assert default_standard_retry().max_retries == 2
    assert default_standard_retry().exclude_exceptions == RetryConfig().exclude_exceptions - {"AgentTimeoutError"}
    assert RUN_PROFILES["standard"].retry == default_standard_retry()
    assert BridgeRuntimeConfig().standard_attempts == 3
    assert BridgeRuntimeConfig().standard_retry == default_standard_retry()
    retry = standard_retry_from_config({"exclude_exceptions": []})
    assert retry.max_retries == 2
    assert retry.include_exceptions is None
    assert retry.min_wait_sec == 1.0
    assert retry.wait_multiplier == 1.0
    assert retry.exclude_exceptions == set()
    runtime = BridgeRuntimeConfig.model_validate({"standard_retry": {"max_retries": 2}})
    assert runtime.standard_retry == standard_retry_from_config({"max_retries": 2})
    settings = HarborBridgeSettings.model_validate(
        {
            "storage_root": tmp_path / "jobs",
            "catalog_root": tmp_path / "catalog",
            "token": _TOKEN,
            "standard_retry": {"max_retries": 2},
        }
    )
    assert settings.standard_retry == runtime.standard_retry
    with pytest.raises(ValueError, match="Unknown Harbor retry fields: max_retry"):
        standard_retry_from_config({"max_retry": 3})


def test_bridge_agent_env_is_strict_json_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only string task environment entries may cross into the trusted bridge."""
    monkeypatch.setenv("EXPERIMENTER_HARBOR_BRIDGE_AGENT_ENV_JSON", '{"OPENAI_API_KEY":"test-key"}')
    assert _bridge_agent_env() == {"OPENAI_API_KEY": "test-key"}
    monkeypatch.setenv("EXPERIMENTER_HARBOR_BRIDGE_AGENT_ENV_JSON", '["test-key"]')
    with pytest.raises(SystemExit, match="expected a mapping of strings"):
        _bridge_agent_env()


def test_bridge_module_invokes_cli_entrypoint() -> None:
    """Verify bridge module invokes cli entrypoint."""
    result = subprocess.run(
        [sys.executable, "-m", "experimenter.harbor_bridge.service", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "--runtime-config" in result.stdout


def test_bridge_defaults_to_unlimited_archive_bytes(tmp_path: Path) -> None:
    settings = HarborBridgeSettings(
        storage_root=tmp_path / "jobs",
        catalog_root=tmp_path / "catalog",
        token=_TOKEN,
    )

    assert settings.max_archive_bytes is None
    assert settings.max_archive_files is None


def test_bridge_main_uses_default_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the bridge starts without an explicit runtime configuration."""
    captured: dict[str, Any] = {}
    dependency_options: dict[str, Any] = {}

    class FakeDependencySessions:
        def __init__(self, **kwargs: Any) -> None:
            dependency_options.update(kwargs)

    def run_uvicorn(app, **kwargs: Any) -> None:
        captured["app"] = app
        captured["kwargs"] = kwargs

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EXPERIMENTER_HARBOR_BRIDGE_TOKEN", _TOKEN)
    monkeypatch.setenv("EXPERIMENTER_HARBOR_BRIDGE_AGENT_ENV_JSON", '{"INFERENCE_API_KEY":"test-key"}')
    monkeypatch.setattr(sys, "argv", ["harbor-bridge"])
    monkeypatch.setattr(
        "experimenter.harbor_bridge.service.HarborDependencySessionManager",
        FakeDependencySessions,
    )
    monkeypatch.setattr("experimenter.harbor_bridge.service.uvicorn.run", run_uvicorn)

    main()

    assert captured["kwargs"] == {
        "host": "0.0.0.0",
        "port": 8000,
        "log_level": "info",
        "access_log": True,
        "timeout_graceful_shutdown": 0,
    }
    assert dependency_options["agent_env"] == {"INFERENCE_API_KEY": "test-key"}
    assert Path("/tmp/harbor-bridge/catalog").is_dir()


@pytest.mark.parametrize(("log_level", "access_log"), [("info", False), ("debug", True)])
def test_bridge_main_configures_uvicorn_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    log_level: Literal["info", "debug"],
    access_log: bool,
) -> None:
    """Verify the bridge configures its log level and access logging."""
    catalog = tmp_path / "catalog"
    catalog.mkdir()
    runtime_config_path = tmp_path / "runtime-config.json"
    runtime_config_path.write_text(
        BridgeRuntimeConfig(
            host="127.0.0.1",
            port=8765,
            storage_root=tmp_path / "jobs",
            catalog_root=catalog,
            standard_attempts=5,
            standard_concurrency=1,
            log_level=log_level,
            access_log=access_log,
        ).model_dump_json(),
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def run_uvicorn(app, **kwargs: Any) -> None:
        captured["app"] = app
        captured["kwargs"] = kwargs

    monkeypatch.setenv("EXPERIMENTER_HARBOR_BRIDGE_TOKEN", _TOKEN)
    monkeypatch.setattr(sys, "argv", ["harbor-bridge", "--runtime-config", str(runtime_config_path)])
    monkeypatch.setattr("experimenter.harbor_bridge.service.uvicorn.run", run_uvicorn)

    main()

    assert captured["kwargs"]["log_level"] == log_level
    assert captured["kwargs"]["access_log"] is access_log


def _source_dataset(tmp_path: Path) -> RegisteredEnvelope:
    dataset = tmp_path / "source"
    task = dataset / "base-task"
    (task / "environment").mkdir(parents=True)
    (task / "task.toml").write_text(
        '[task]\nname = "fixture/base-task"\n[environment]\ntype = "docker"\n[verifier]\n',
        encoding="utf-8",
    )
    (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
    return register_dataset_envelope(dataset, catalog_root=tmp_path / "catalog", name="fixture", restricted=False)


def _request_parts(
    tmp_path: Path,
    registered,
    run_profile: Literal["smoke", "standard"] = "smoke",
    request_id: str = "candidate-001",
) -> tuple[dict[str, str], dict[str, tuple[str, bytes, str]]]:
    candidate = tmp_path / "candidate"
    candidate.mkdir(exist_ok=True)
    (candidate / "main.py").write_text("print('answer')\n", encoding="utf-8")
    archive = tmp_path / "candidate.tar.gz"
    create_directory_archive(candidate, archive)
    metadata = EvaluationSubmission(
        request_id=request_id,
        candidate_label="agent-1",
        envelope=EvaluationEnvelope(
            id=registered.manifest.envelope_id,
            digest=registered.manifest.envelope_digest,
            tasks=[EnvelopeTask(task_id="base-task")],
        ),
        candidate=ArchiveReference(digest=transport_tree_digest(candidate)),
        run_profile=run_profile,
    )
    return (
        {"metadata": metadata.model_dump_json()},
        {"candidate": ("candidate.tar.gz", archive.read_bytes(), "application/gzip")},
    )


def _wait_terminal(client: TestClient, job_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        response = client.get(
            f"/v1/evaluations/{job_id}",
            headers={"Authorization": f"Bearer {_TOKEN}"},
        )
        payload = response.json()
        if payload["state"] not in ("pending", "running"):
            return payload
        time.sleep(0.01)
    raise AssertionError("bridge job did not finish")


class RecordingRunner:
    def __init__(self, *, fail_with: str | None = None) -> None:
        self.fail_with = fail_with
        self.calls = 0
        self.profile: RunProfile | None = None
        self.candidate_dir: Path | None = None
        self.dataset_dir: Path | None = None

    async def run(self, *, submission, profile, candidate_dir, dataset_dir, work_dir) -> EvaluationResult:
        del submission
        self.calls += 1
        self.profile = profile
        self.candidate_dir = candidate_dir
        self.dataset_dir = dataset_dir
        if self.fail_with is not None:
            raise RuntimeError(self.fail_with)
        return EvaluationResult(
            id="result",
            metadata={
                "work_dir": str(work_dir),
                "token": _TOKEN,
            },
            trials=[],
        )


class ArtifactRunner:
    async def run(self, *, submission, profile, candidate_dir, dataset_dir, work_dir) -> EvaluationResult:
        del submission, profile, candidate_dir, dataset_dir
        trace = work_dir / "results" / "trial-task" / "attempt-0" / "traces" / "trace.jsonl"
        trace.parent.mkdir(parents=True)
        trace.write_text('{"resourceSpans":[]}\n', encoding="utf-8")
        sibling_trace = trace.with_name("summary.json")
        sibling_trace.write_text('{"summary":"complete"}\n', encoding="utf-8")
        return EvaluationResult(
            id="artifact-result",
            trials=[
                TrialResult(
                    id="trial-task__0",
                    task_id="trial-task",
                    attempt=0,
                    status="completed",
                    trace=ResourceRef(uri=trace.as_uri(), description="trace"),
                    outputs={
                        "host_path": str(work_dir / "results"),
                        "token": _TOKEN,
                    },
                    resources={
                        "trace-directory": ResourceRef(uri=trace.parent.as_uri(), description="trace directory"),
                        "same-trace-directory": ResourceRef(uri=trace.parent.as_uri(), description="same directory"),
                        "sibling-trace": ResourceRef(uri=sibling_trace.as_uri(), description="sibling trace"),
                        "outside": ResourceRef(uri=Path("/etc/hosts").as_uri(), description="must not escape"),
                    },
                )
            ],
        )


def _client(tmp_path: Path, runner: RecordingRunner) -> TestClient:
    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=tmp_path / "jobs",
            catalog_root=tmp_path / "catalog",
            token=_TOKEN,
            allowed_hosts=("inference.example.com",),
            max_concurrent_dependency_sessions=20,
            sensitive_values=(_TOKEN,),
        ),
        runner=runner,
    )
    return TestClient(app)


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_shutdown_cleans_running_jobs_and_dependencies(tmp_path: Path, cleanup_fails: bool) -> None:
    started = threading.Event()
    cleaned = threading.Event()
    sessions_closed = threading.Event()

    class WaitingRunner(RecordingRunner):
        async def run(self, **kwargs: Any) -> EvaluationResult:
            self.calls += 1
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.01)
                cleaned.set()
                if cleanup_fails:
                    raise RuntimeError("cleanup failed")
            raise AssertionError("unreachable")

    class Sessions:
        async def close(self) -> None:
            assert cleaned.is_set()
            sessions_closed.set()

    registered = _source_dataset(tmp_path)
    runner = WaitingRunner()
    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=tmp_path / "jobs",
            catalog_root=tmp_path / "catalog",
            token=_TOKEN,
            max_concurrent_evaluations=1,
        ),
        runner=runner,
        dependency_sessions=Sessions(),
    )

    def exercise() -> None:
        with TestClient(app) as client:
            for request_id in ("active", "queued"):
                data, files = _request_parts(tmp_path, registered, request_id=request_id)
                response = client.post(
                    "/v1/evaluations",
                    data=data,
                    files=files,
                    headers={"Authorization": f"Bearer {_TOKEN}"},
                )
                assert response.status_code == 202
                assert started.wait(timeout=3)

    if cleanup_fails:
        with pytest.raises(ExceptionGroup, match="Failed to clean up Harbor evaluations"):
            exercise()
        assert app.state.shutdown_failed
    else:
        exercise()
    assert runner.calls == 1
    assert cleaned.is_set()
    assert sessions_closed.is_set()


@pytest.mark.asyncio
@pytest.mark.timeout(10)
@pytest.mark.parametrize("interruption", ["repeat-delete", "request-cancel", "shutdown"])
async def test_cancellation_cleanup_survives_repeated_delete_and_shutdown(tmp_path: Path, interruption: str) -> None:
    started = asyncio.Event()
    other_started = asyncio.Event()
    cleaning = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    interrupted = asyncio.Event()
    second_request = asyncio.Event()
    delete_requests = 0

    class WaitingRunner(RecordingRunner):
        async def run(self, **kwargs: Any) -> EvaluationResult:
            submission = kwargs["submission"]
            if submission.request_id == "independent":
                other_started.set()
                await asyncio.Future()
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cleaning.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    interrupted.set()
                    raise
                finished.set()
                raise
            raise AssertionError("unreachable")

    async def observe_request(request: httpx.Request) -> None:
        nonlocal delete_requests
        if request.method == "DELETE":
            delete_requests += 1
            if delete_requests == 2:
                second_request.set()

    registered = _source_dataset(tmp_path)
    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=tmp_path / "jobs",
            catalog_root=tmp_path / "catalog",
            token=_TOKEN,
            max_concurrent_evaluations=2,
        ),
        runner=WaitingRunner(),
    )
    lifecycle = app.router.lifespan_context(app)
    await lifecycle.__aenter__()
    shutdown = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app),
            base_url="http://bridge.test",
            headers={"Authorization": f"Bearer {_TOKEN}"},
            event_hooks={"request": [observe_request]},
        ) as client:
            for request_id in ("target", "independent"):
                data, files = _request_parts(tmp_path, registered, request_id=request_id)
                assert (await client.post("/v1/evaluations", data=data, files=files)).status_code == 202
            await started.wait()
            await other_started.wait()
            first = asyncio.create_task(client.delete("/v1/evaluations/target"))
            await cleaning.wait()
            if interruption == "shutdown":
                shutdown = asyncio.create_task(lifecycle.__aexit__(None, None, None))
                await asyncio.sleep(0)
                release.set()
                await shutdown
            else:
                if interruption == "request-cancel":
                    first.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await first
                second = asyncio.create_task(client.delete("/v1/evaluations/target"))
                await second_request.wait()
                release.set()
                assert (await second).status_code == 204
                assert (await client.get("/v1/evaluations/independent")).json()["state"] == "running"
            if interruption != "request-cancel":
                assert (await first).status_code == 204
            assert finished.is_set() and not interrupted.is_set(), "Cleanup was cancelled a second time"
            assert (await client.get("/v1/evaluations/target")).json()["state"] == "cancelled"
    finally:
        release.set()
        if shutdown is None:
            await lifecycle.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_delete_reports_failed_cancellation_cleanup(tmp_path: Path) -> None:
    started = asyncio.Event()

    class FailingCleanupRunner(RecordingRunner):
        async def run(self, **kwargs: Any) -> EvaluationResult:
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                raise RuntimeError("private cleanup details") from None
            raise AssertionError("unreachable")

    registered = _source_dataset(tmp_path)
    app = create_app(
        settings=HarborBridgeSettings(storage_root=tmp_path / "jobs", catalog_root=tmp_path / "catalog", token=_TOKEN),
        runner=FailingCleanupRunner(),
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app),
            base_url="http://bridge.test",
            headers={"Authorization": f"Bearer {_TOKEN}"},
        ) as client:
            data, files = _request_parts(tmp_path, registered, request_id="failed-cleanup")
            assert (await client.post("/v1/evaluations", data=data, files=files)).status_code == 202
            await started.wait()
            response = await client.delete("/v1/evaluations/failed-cleanup")
            assert response.status_code == 500
            assert response.json() == {"detail": "Evaluation cancellation cleanup failed"}
            assert (await client.get("/v1/evaluations/failed-cleanup")).json()["state"] == "failed"
            # An already-terminal job remains an idempotent no-op.
            assert (await client.delete("/v1/evaluations/failed-cleanup")).status_code == 204


def test_bridge_main_reports_shutdown_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failed_shutdown(app: Any, **kwargs: Any) -> None:
        app.state.shutdown_failed = True

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EXPERIMENTER_HARBOR_BRIDGE_TOKEN", _TOKEN)
    monkeypatch.setattr(sys, "argv", ["harbor-bridge"])
    monkeypatch.setattr("experimenter.harbor_bridge.service.uvicorn.run", failed_shutdown)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1


def test_standard_profile_uses_configured_verifier_timeout_and_retry(
    tmp_path: Path,
) -> None:
    """Use trusted settings for standard evaluations without changing the smoke profile."""
    registered = _source_dataset(tmp_path)
    data, files = _request_parts(tmp_path, registered, run_profile="standard")
    runner = RecordingRunner()
    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=tmp_path / "jobs",
            catalog_root=tmp_path / "catalog",
            token=_TOKEN,
            standard_attempts=5,
            standard_concurrency=20,
            standard_verifier_timeout_multiplier=4.0,
            standard_agent_timeout_multiplier=25.0,
            standard_setup_timeout_multiplier=3.0,
            standard_build_timeout_multiplier=5.0,
            standard_quiet=True,
            standard_force_build=False,
            standard_trace_format="otlp",
            standard_artifacts=("output",),
            standard_retry=RetryConfig(
                max_retries=2,
                include_exceptions={"TimeoutError"},
                min_wait_sec=1.5,
                wait_multiplier=3.0,
            ),
            sensitive_values=(_TOKEN,),
        ),
        runner=runner,
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/evaluations",
            data=data,
            files=files,
            headers={"Authorization": f"Bearer {_TOKEN}"},
        )
        assert response.status_code == 202
        _wait_terminal(client, response.json()["job_id"])

    assert runner.profile is not None
    assert runner.profile.attempts == 5
    assert runner.profile.concurrency == 20
    assert runner.profile.verifier_timeout_multiplier == 4.0
    assert runner.profile.agent_timeout_multiplier == 25.0
    assert runner.profile.setup_timeout_multiplier == 3.0
    assert runner.profile.build_timeout_multiplier == 5.0
    assert runner.profile.quiet is True
    assert runner.profile.force_build is False
    assert runner.profile.trace_format == "otlp"
    assert runner.profile.artifacts == ("output",)
    assert runner.profile.retry.max_retries == 2
    assert runner.profile.retry.include_exceptions == {"TimeoutError"}
    assert runner.profile.retry.min_wait_sec == 1.5
    assert runner.profile.retry.wait_multiplier == 3.0


def test_job_api_maps_profile_server_side_and_sanitizes_metadata(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify job API maps profile server side and sanitizes metadata."""
    registered = _source_dataset(tmp_path)
    data, files = _request_parts(tmp_path, registered)
    runner = RecordingRunner()
    with caplog.at_level(logging.INFO, logger=_SERVICE_LOGGER):
        with _client(tmp_path, runner) as client:
            response = client.post(
                "/v1/evaluations",
                data=data,
                files=files,
                headers={"Authorization": f"Bearer {_TOKEN}"},
            )
            assert response.status_code == 202
            assert response.json()["state"] == "pending"
            payload = _wait_terminal(client, response.json()["job_id"])

    assert payload["state"] == "completed"
    assert payload["result"]["metadata"] == {
        "work_dir": "[HOST_PATH_REDACTED]",
        "token": "[REDACTED]",
        "bridge_diagnostics": {
            "queue_wait_sec": pytest.approx(0, abs=1),
            "evaluation_duration_sec": pytest.approx(0, abs=1),
            "active_evaluations_at_start": 1,
            "evaluation_capacity": 3,
            "dependency_session_capacity": 20,
            "trial_concurrency": 1,
        },
    }
    assert runner.profile is not None
    assert runner.profile.attempts == 1
    assert runner.profile.concurrency == 1
    assert runner.profile.retry.max_retries == 0
    assert runner.profile.quiet is False
    assert runner.profile.trace_format == "otlp"
    assert runner.profile.artifacts == ()
    assert runner.profile.build_timeout_multiplier == 1.0
    assert runner.profile.allowed_hosts == ("inference.example.com",)
    assert runner.candidate_dir is not None and (runner.candidate_dir / "main.py").is_file()
    assert runner.dataset_dir is not None and (runner.dataset_dir / "base-task" / "task.toml").is_file()
    messages = [record.getMessage() for record in caplog.records if record.name == _SERVICE_LOGGER]
    assert any("accepted" in message and "state=pending" in message for message in messages)
    assert any("started" in message and "tasks=1" in message for message in messages)
    assert any("completed" in message and "trials=0" in message for message in messages)


@pytest.mark.parametrize("reward", [0, 1])
def test_job_api_reuses_a_job_for_a_retried_submission(tmp_path: Path, reward: int) -> None:
    """A caller that lost the POST response can safely submit the same request again."""
    registered = _source_dataset(tmp_path)
    data, files = _request_parts(tmp_path, registered)

    class CompletedRunner(RecordingRunner):
        async def run(self, **kwargs: Any) -> EvaluationResult:
            await super().run(**kwargs)
            return EvaluationResult(
                id="result",
                trials=[
                    TrialResult(
                        id="trial-task__0",
                        task_id="trial-task",
                        status="completed",
                        metrics={"reward": MetricResult(name="reward", value=reward)},
                    )
                ],
            )

    runner = CompletedRunner()
    auth = {"Authorization": f"Bearer {_TOKEN}"}
    with _client(tmp_path, runner) as client:
        first = client.post("/v1/evaluations", data=data, files=files, headers=auth)
        first_payload = _wait_terminal(client, first.json()["job_id"])
        second = client.post("/v1/evaluations", data=data, files=files, headers=auth)
        assert first.status_code == 202
        assert second.status_code == 202
        assert first.json()["job_id"] == second.json()["job_id"]
        payload = _wait_terminal(client, first.json()["job_id"])
        changed = EvaluationSubmission.model_validate_json(data["metadata"]).model_copy(
            update={"candidate_label": "agent-2"}
        )
        assert (
            client.post(
                "/v1/evaluations", data={"metadata": changed.model_dump_json()}, files=files, headers=auth
            ).status_code
            == 409
        )

    assert payload["state"] == "completed"
    assert payload == first_payload
    assert payload["result"]["trials"][0]["metrics"]["reward"]["value"] == reward
    assert runner.profile is not None
    assert runner.calls == 1


def test_bridge_restart_resumes_the_same_harbor_job_directory(tmp_path: Path) -> None:
    """A new bridge process must hand Harbor the prior job directory."""
    registered = _source_dataset(tmp_path)
    data, files = _request_parts(tmp_path, registered)
    runner = RecordingRunner()
    auth = {"Authorization": f"Bearer {_TOKEN}"}

    with _client(tmp_path, runner) as client:
        first = client.post("/v1/evaluations", data=data, files=files, headers=auth)
        assert _wait_terminal(client, first.json()["job_id"])["state"] == "completed"
    first_candidate_dir = runner.candidate_dir
    assert first_candidate_dir is not None
    first_candidate_mtime = (first_candidate_dir / "main.py").stat().st_mtime_ns

    with _client(tmp_path, runner) as client:
        resumed = client.post("/v1/evaluations", data=data, files=files, headers=auth)
        assert _wait_terminal(client, resumed.json()["job_id"])["state"] == "completed"

    assert first.json()["job_id"] == resumed.json()["job_id"] == "candidate-001"
    assert runner.candidate_dir == first_candidate_dir
    assert (first_candidate_dir / "main.py").stat().st_mtime_ns == first_candidate_mtime
    assert runner.calls == 2  # The fake runner has no Harbor cache; Harbor itself skips completed trials.


def test_bridge_restart_recovers_an_unaccepted_submission(tmp_path: Path) -> None:
    """A crash during upload must not strand the stable job directory."""
    registered = _source_dataset(tmp_path)
    data, files = _request_parts(tmp_path, registered)
    interrupted = tmp_path / "jobs" / "candidate-001"
    interrupted.mkdir(parents=True)
    (interrupted / "candidate.tar.gz").write_bytes(b"partial")

    with _client(tmp_path, RecordingRunner()) as client:
        response = client.post(
            "/v1/evaluations",
            data=data,
            files=files,
            headers={"Authorization": f"Bearer {_TOKEN}"},
        )
        assert _wait_terminal(client, response.json()["job_id"])["state"] == "completed"

    assert (interrupted / "submission.json").is_file()


def test_failed_trials_are_submitted_again_for_harbor_to_retry(tmp_path: Path) -> None:
    """A completed bridge response with a failed trial must reach Harbor again."""
    registered = _source_dataset(tmp_path)
    data, files = _request_parts(tmp_path, registered)

    class FailOnceRunner(RecordingRunner):
        async def run(self, **kwargs: Any) -> EvaluationResult:
            await super().run(**kwargs)
            return EvaluationResult(
                id="result",
                trials=[
                    TrialResult(
                        id="trial-task__0",
                        task_id="trial-task",
                        status="failed" if self.calls == 1 else "completed",
                    )
                ],
            )

    runner = FailOnceRunner()
    auth = {"Authorization": f"Bearer {_TOKEN}"}
    with _client(tmp_path, runner) as client:
        first = client.post("/v1/evaluations", data=data, files=files, headers=auth)
        assert _wait_terminal(client, first.json()["job_id"])["result"]["trials"][0]["status"] == "failed"
        second = client.post("/v1/evaluations", data=data, files=files, headers=auth)
        assert _wait_terminal(client, second.json()["job_id"])["result"]["trials"][0]["status"] == "completed"

    assert runner.calls == 2


def test_job_api_exports_only_job_owned_artifacts(tmp_path: Path) -> None:
    """Verify job API exports only job owned artifacts."""
    registered = _source_dataset(tmp_path)
    data, files = _request_parts(tmp_path, registered)
    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=tmp_path / "jobs",
            catalog_root=tmp_path / "catalog",
            token=_TOKEN,
            sensitive_values=(_TOKEN,),
        ),
        runner=ArtifactRunner(),
    )
    auth = {"Authorization": f"Bearer {_TOKEN}"}
    with TestClient(app) as client:
        response = client.post("/v1/evaluations", data=data, files=files, headers=auth)
        payload = _wait_terminal(client, response.json()["job_id"])
        artifact_response = client.get(
            f"/v1/evaluations/{response.json()['job_id']}/artifacts",
            headers=auth,
        )

    trial = payload["result"]["trials"][0]
    assert trial["trace"]["uri"] == (
        "experimenter-harbor-bridge:///artifacts/results/trial-task/attempt-0/traces/trace.jsonl"
    )
    assert trial["resources"]["trace-directory"]["uri"] == (
        "experimenter-harbor-bridge:///artifacts/results/trial-task/attempt-0/traces"
    )
    assert trial["resources"]["same-trace-directory"]["uri"] == (
        "experimenter-harbor-bridge:///artifacts/results/trial-task/attempt-0/traces"
    )
    assert trial["resources"]["sibling-trace"]["uri"] == (
        "experimenter-harbor-bridge:///artifacts/results/trial-task/attempt-0/traces/summary.json"
    )
    assert trial["resources"]["outside"]["uri"].startswith("experimenter-harbor-bridge:///unavailable/")
    assert trial["outputs"] == {
        "host_path": "[HOST_PATH_REDACTED]",
        "token": "[REDACTED]",
    }
    assert str(tmp_path) not in str(payload)
    assert artifact_response.status_code == 200
    assert artifact_response.headers["X-Experimenter-Artifact-Digest"].startswith("sha256:")
    archive = tmp_path / "downloaded-artifacts.tar.gz"
    archive.write_bytes(artifact_response.content)
    extracted = tmp_path / "downloaded-artifacts"
    extract_directory_archive(archive, extracted)
    trace_path = extracted / "results" / "trial-task" / "attempt-0" / "traces" / "trace.jsonl"
    assert trace_path.read_text(encoding="utf-8") == '{"resourceSpans":[]}\n'
    assert (trace_path.parent / "summary.json").read_text(encoding="utf-8") == '{"summary":"complete"}\n'


def test_artifact_digest_ignores_special_permissions_stripped_during_transport(tmp_path: Path) -> None:
    """A setgid artifact directory has the same digest after safe extraction."""
    source = tmp_path / "source"
    nested = source / "nested"
    nested.mkdir(parents=True)
    nested.chmod(0o2775)
    (nested / "result.json").write_text('{"reward":1}\n', encoding="utf-8")
    archive = tmp_path / "artifacts.tar"
    create_directory_archive(source, archive, compress=False)
    extracted = tmp_path / "extracted"

    extract_directory_archive(archive, extracted)

    assert nested.stat().st_mode & 0o7777 == 0o2775
    assert (extracted / "nested").stat().st_mode & 0o7777 == 0o775
    assert transport_tree_digest(source) == transport_tree_digest(extracted)


@pytest.mark.parametrize(
    "field,value",
    [
        ("image", "attacker/image:latest"),
        ("mounts", ["/Users/ryan:/host"]),
        ("env", {"NVIDIA_API_KEY": "secret"}),
        ("agent_import_path", "candidate.module:Agent"),
        ("verifier_mode", "shared"),
        ("docker", {"privileged": True}),
    ],
)
def test_job_api_returns_422_for_unknown_authority(tmp_path: Path, field: str, value: object) -> None:
    """Verify job API returns 422 for unknown authority."""
    registered = _source_dataset(tmp_path)
    data, files = _request_parts(tmp_path, registered)
    metadata = EvaluationSubmission.model_validate_json(data["metadata"]).model_dump()
    metadata[field] = value
    with _client(tmp_path, RecordingRunner()) as client:
        response = client.post(
            "/v1/evaluations",
            data={"metadata": __import__("json").dumps(metadata)},
            files=files,
            headers={"Authorization": f"Bearer {_TOKEN}"},
        )
    assert response.status_code == 422


def test_job_api_rejects_unexpected_multipart_authority(tmp_path: Path) -> None:
    """Verify job API rejects unexpected multipart authority."""
    registered = _source_dataset(tmp_path)
    data, files = _request_parts(tmp_path, registered)
    files["docker"] = ("config.json", b"{}", "application/json")
    with _client(tmp_path, RecordingRunner()) as client:
        response = client.post(
            "/v1/evaluations",
            data=data,
            files=files,
            headers={"Authorization": f"Bearer {_TOKEN}"},
        )
    assert response.status_code == 422


def test_job_api_rejects_digest_mismatch(tmp_path: Path) -> None:
    """Verify job API rejects digest mismatch."""
    registered = _source_dataset(tmp_path)
    data, files = _request_parts(tmp_path, registered)
    metadata = EvaluationSubmission.model_validate_json(data["metadata"])
    data["metadata"] = metadata.model_copy(
        update={"candidate": ArchiveReference(digest=f"sha256:{'0' * 64}")}
    ).model_dump_json()
    with _client(tmp_path, RecordingRunner()) as client:
        response = client.post(
            "/v1/evaluations",
            data=data,
            files=files,
            headers={"Authorization": f"Bearer {_TOKEN}"},
        )
    assert response.status_code == 422


def test_job_api_rejects_malformed_archive_and_removes_work_dir(tmp_path: Path) -> None:
    """Verify job API rejects malformed archive and removes work dir."""
    registered = _source_dataset(tmp_path)
    data, files = _request_parts(tmp_path, registered)
    files["candidate"] = ("candidate.tar.gz", b"not-a-tar-archive", "application/gzip")
    with _client(tmp_path, RecordingRunner()) as client:
        response = client.post(
            "/v1/evaluations",
            data=data,
            files=files,
            headers={"Authorization": f"Bearer {_TOKEN}"},
        )
    assert response.status_code == 422
    assert not (tmp_path / "jobs" / "candidate-001").exists()


def test_job_error_does_not_expose_secret_or_host_path(tmp_path: Path) -> None:
    """Verify job error does not expose secret or host path."""
    registered = _source_dataset(tmp_path)
    data, files = _request_parts(tmp_path, registered)
    sensitive = f"{_TOKEN} {tmp_path}"
    with _client(tmp_path, RecordingRunner(fail_with=sensitive)) as client:
        response = client.post(
            "/v1/evaluations",
            data=data,
            files=files,
            headers={"Authorization": f"Bearer {_TOKEN}"},
        )
        payload = _wait_terminal(client, response.json()["job_id"])
    assert payload["state"] == "failed"
    assert _TOKEN not in payload["error"]
    assert str(tmp_path) not in payload["error"]


def test_job_api_requires_authentication(tmp_path: Path) -> None:
    """Verify job API requires authentication."""
    _source_dataset(tmp_path)
    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=tmp_path / "jobs",
            catalog_root=tmp_path / "catalog",
            token=_TOKEN,
        ),
        runner=RecordingRunner(),
    )
    with TestClient(app) as client:
        assert client.get("/v1/evaluations/missing").status_code == 401
        assert (
            client.get(
                "/v1/evaluations/missing",
                headers=[(b"Authorization", "Bearer café".encode("latin-1"))],
            ).status_code
            == 401
        )


def test_max_concurrent_evaluations_serializes_cohort_evaluations(tmp_path: Path) -> None:
    """Verify the bridge runs one evaluation at a time when capacity is 1.

    A candidate cohort submits one Harbor job per candidate and those jobs run
    concurrently by default. Against a single inference server that only
    multiplies the trials contending for its execution batch, which queues and
    drives agents past their timeout rather than raising throughput.
    """
    registered = _source_dataset(tmp_path)
    overlap = {"max": 0, "current": 0}

    class OverlapRunner:
        async def run(self, *, submission, profile, candidate_dir, dataset_dir, work_dir) -> EvaluationResult:
            del submission, profile, candidate_dir, dataset_dir
            overlap["current"] += 1
            overlap["max"] = max(overlap["max"], overlap["current"])
            await asyncio.sleep(0.05)
            overlap["current"] -= 1
            return EvaluationResult(id="result", metadata={"work_dir": str(work_dir)}, trials=[])

    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=tmp_path / "jobs",
            catalog_root=tmp_path / "catalog",
            token=_TOKEN,
            max_concurrent_evaluations=1,
            sensitive_values=(_TOKEN,),
        ),
        runner=OverlapRunner(),
    )
    job_ids = []
    with TestClient(app) as client:
        for index in range(3):
            data, files = _request_parts(tmp_path, registered, request_id=f"candidate-{index:03d}")
            response = client.post(
                "/v1/evaluations", data=data, files=files, headers={"Authorization": f"Bearer {_TOKEN}"}
            )
            assert response.status_code == 202
            job_ids.append(response.json()["job_id"])
        for job_id in job_ids:
            _wait_terminal(client, job_id)

    assert overlap["max"] == 1, f"expected serialized evaluations, saw {overlap['max']} running at once"
