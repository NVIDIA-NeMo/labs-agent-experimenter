# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authenticated Harbor bridge with persistent host-side job directories."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import logging
import os
import shutil
import signal
import stat
import tarfile
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal, Protocol, cast
from urllib.parse import unquote, urlparse
from uuid import uuid4

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from harbor.models.job.config import RetryConfig
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from starlette.datastructures import FormData, UploadFile
from starlette.responses import FileResponse

from experimenter.entities import (
    DataValue,
    EvaluationResult,
    ResourceRef,
)
from experimenter.harbor_bridge.archives import (
    create_directory_archive,
    extract_directory_archive,
)
from experimenter.harbor_bridge.contracts import (
    BRIDGE_AGENT_ENV_JSON_ENV,
    BridgeRuntimeConfig,
    DependencyExecRequest,
    DependencyExecResponse,
    DependencySession,
    DependencyStartRequest,
    EnvelopeTask,
    EvaluationAccepted,
    EvaluationState,
    EvaluationStatus,
    EvaluationSubmission,
    RunProfile,
    default_standard_retry,
    standard_retry_from_config,
)
from experimenter.harbor_bridge.dependencies import (
    DependencyCapacityError,
    HarborDependencySessionManager,
)
from experimenter.harbor_bridge.envelopes import (
    TrustedEnvelopeCatalog,
    transport_tree_digest,
)

logger = logging.getLogger("uvicorn.error.experimenter.harbor_bridge")


RUN_PROFILES: dict[Literal["smoke", "standard"], RunProfile] = {
    "smoke": RunProfile(
        attempts=1,
        concurrency=1,
        retry=RetryConfig(max_retries=0),
        quiet=False,
        agent_timeout_multiplier=0.25,
        verifier_timeout_multiplier=0.25,
        setup_timeout_multiplier=0.5,
        build_timeout_multiplier=1.0,
    ),
    "standard": RunProfile(
        attempts=3,
        concurrency=4,
        retry=default_standard_retry(),
        quiet=False,
        agent_timeout_multiplier=1.0,
        verifier_timeout_multiplier=1.0,
        setup_timeout_multiplier=1.0,
        build_timeout_multiplier=1.0,
    ),
}


def _bridge_agent_env() -> dict[str, str]:
    """Read task credentials injected only into the trusted bridge process."""
    raw = os.environ.get(BRIDGE_AGENT_ENV_JSON_ENV, "{}")
    try:
        agent_env = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid {BRIDGE_AGENT_ENV_JSON_ENV}") from exc
    if not isinstance(agent_env, dict) or not all(
        isinstance(name, str) and isinstance(value, str) for name, value in agent_env.items()
    ):
        raise SystemExit(f"Invalid {BRIDGE_AGENT_ENV_JSON_ENV}: expected a mapping of strings")
    return agent_env


class HarborBridgeSettings(BaseModel):
    """Trusted host limits and resources for one bridge process.

    Evaluation requests queue at their concurrency limit. Dependency requests
    wait only for a bounded interval so forgotten agent-side sessions cannot
    deadlock every Builder.
    """

    model_config = ConfigDict(extra="forbid")

    storage_root: Path = Field(description="Host directory that owns per-job bridge data.")
    catalog_root: Path = Field(description="Host directory containing trusted task envelopes.")
    token: str = Field(min_length=16, description="Bearer token required by every bridge request.")
    max_archive_bytes: int | None = Field(
        default=None,
        ge=1,
        description="Optional archive byte limit; omit it to retain complete evaluation artifacts.",
    )
    max_archive_files: int | None = Field(
        default=None,
        ge=1,
        description="Optional archive entry limit; omit it to retain complete evaluation artifacts.",
    )
    max_concurrent_evaluations: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Maximum running Harbor evaluations; additional accepted jobs wait in the bridge queue.",
    )
    setup_cache: Path | None = Field(
        default=None,
        description="Optional host directory whose uv cache and managed Python install are shared by trials.",
    )
    max_concurrent_agent_setups: int | None = Field(
        default=None,
        ge=1,
        description="Maximum concurrent candidate-agent installs; omit to leave setup concurrency unbounded.",
    )
    max_concurrent_dependency_sessions: int = Field(
        default=os.cpu_count() or 4,
        ge=1,
        description="Maximum running dependency sessions.",
    )
    dependency_capacity_wait_timeout_sec: float = Field(
        default=30.0,
        gt=0,
        description="Maximum wait for dependency-session capacity before rejecting the request.",
    )
    standard_attempts: int = Field(
        default=3,
        ge=1,
        description="Attempts assigned to standard-profile Harbor evaluations.",
    )
    standard_concurrency: int = Field(
        default=os.cpu_count() or 4,
        ge=1,
        description="Parallel trial limit assigned to standard-profile Harbor evaluations.",
    )
    standard_retry: RetryConfig = Field(
        default_factory=default_standard_retry,
        description="Harbor retry policy assigned to standard-profile evaluations.",
    )
    standard_quiet: bool = Field(default=False, strict=True, description="Suppress Harbor trial progress output.")
    standard_force_build: bool = Field(default=True, strict=True, description="Rebuild task images from source.")
    standard_agent_timeout_multiplier: float = Field(default=1.0, gt=0.0)
    standard_setup_timeout_multiplier: float = Field(default=1.0, gt=0.0)
    standard_build_timeout_multiplier: float = Field(default=1.0, gt=0.0)
    standard_trace_format: Literal["otlp"] = "otlp"
    standard_artifacts: tuple[str, ...] = ()
    standard_verifier_timeout_multiplier: float = Field(
        default=1.0,
        gt=0.0,
        le=20.0,
        description="Verifier-phase timeout multiplier assigned to standard-profile Harbor evaluations.",
    )
    allowed_hosts: tuple[str, ...] = Field(
        default=(),
        description="Host-approved additions to the Harbor task-agent allowlist for this bridge run.",
    )
    sensitive_values: tuple[str, ...] = Field(
        default=(),
        description="Host values redacted from evaluation results and exported artifacts.",
    )

    @field_validator("standard_retry", mode="before")
    @classmethod
    def merge_standard_retry_defaults(cls, value: object) -> object:
        if isinstance(value, dict):
            return standard_retry_from_config(cast(dict[str, object], value))
        return value


class EvaluationRunner(Protocol):
    """Trusted adapter from validated bridge state to Harbor."""

    async def run(
        self,
        *,
        submission: EvaluationSubmission,
        profile: RunProfile,
        candidate_dir: Path,
        dataset_dir: Path,
        work_dir: Path,
    ) -> EvaluationResult:
        """Execute a fully server-constructed Harbor job."""
        ...


class UnconfiguredRunner:
    """Fail loudly until the trusted Harbor runner is wired."""

    async def run(
        self,
        *,
        submission: EvaluationSubmission,
        profile: RunProfile,
        candidate_dir: Path,
        dataset_dir: Path,
        work_dir: Path,
    ) -> EvaluationResult:
        """Run the configured operation and return its normalized result."""
        del submission, profile, candidate_dir, dataset_dir, work_dir
        raise RuntimeError("Trusted Harbor runner is not configured")


@dataclass
class _Job:
    job_id: str
    work_dir: Path
    request_id: str
    accepted_at: float = field(default_factory=time.monotonic)
    state: EvaluationState = EvaluationState.PENDING
    result: EvaluationResult | None = None
    error: str | None = None
    artifact_archive: Path | None = None
    artifact_digest: str | None = None
    task: asyncio.Task[None] | None = None

    def status(self) -> EvaluationStatus:
        """Status for this  Job."""
        return EvaluationStatus(
            job_id=self.job_id,
            state=self.state,
            result=self.result,
            error=self.error,
        )


def _request_cancellation(task: asyncio.Task[None]) -> None:
    """Request cancellation once so an existing cleanup can finish."""
    if not task.done() and not task.cancelling():
        task.cancel()


@dataclass(frozen=True)
class _DependencySessionRecord:
    """One idempotent dependency-session creation result."""

    request_id: str
    request_digest: str
    session: DependencySession
    work_dir: Path


async def _require_form_parts(
    request: Request,
    *,
    required: set[str],
    optional: set[str],
) -> FormData:
    form = await request.form()
    keys = [key for key, _value in form.multi_items()]
    allowed = required | optional
    unexpected = sorted(set(keys) - allowed)
    missing = sorted(required - set(keys))
    duplicated = sorted(key for key in allowed if keys.count(key) > 1)
    if unexpected or missing or duplicated:
        raise HTTPException(status_code=422, detail="Invalid multipart evaluation request")
    return form


async def _save_upload(upload: UploadFile, destination: Path, *, max_bytes: int | None) -> None:
    total = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("xb") as output:
            while chunk := await upload.read(1024 * 1024):
                total += len(chunk)
                if max_bytes is not None and total > max_bytes:
                    raise ValueError("Compressed archive exceeds bridge limit")
                output.write(chunk)
    finally:
        await upload.close()


def _resource_refs(result: EvaluationResult) -> Iterator[ResourceRef]:
    for trial in result.trials:
        if trial.trace is not None:
            yield trial.trace
        yield from trial.resources.values()
        for output in trial.outputs.values():
            if isinstance(output, ResourceRef):
                yield output
        for metric in trial.metrics.values():
            if metric.spec is not None and metric.spec.ref is not None:
                yield metric.spec.ref


def _redact_value(value: DataValue, sensitive: tuple[str, ...]) -> DataValue:
    if isinstance(value, str):
        redacted = value
        for secret in sensitive:
            if secret:
                redacted = redacted.replace(secret, "[REDACTED]")
        if redacted.startswith("/") or urlparse(redacted).scheme == "file":
            return "[HOST_PATH_REDACTED]"
        return redacted
    if isinstance(value, list):
        return [_redact_value(item, sensitive) for item in value]
    if isinstance(value, dict):
        return {key: _redact_value(item, sensitive) for key, item in value.items()}
    return value


def _constant_time_equal(value: str, expected: str) -> bool:
    return hmac.compare_digest(value.encode("utf-8"), expected.encode("utf-8"))


def _copy_result_resource(
    source: Path,
    destination: Path,
    *,
    scratch: Path,
    max_bytes: int | None,
    max_files: int | None,
) -> Path:
    """Copy one result-owned resource into the export tree without links.

    Regular files are copied directly. Directories make a safe archive/extract
    round trip, which reuses the same link, special-file, traversal, count, and
    byte-limit checks enforced for bridge transport archives.

    Args:
        source: Result-owned file or directory below the bridge job directory.
        destination: Export-tree location for the copied resource.
        scratch: Temporary directory for directory archive round trips.
        max_bytes: Maximum bytes permitted for one resource tree, or ``None``
            for no byte limit.
        max_files: Maximum entries permitted for one resource tree, or ``None``
            for no file limit.

    Returns:
        The copied resource path under ``destination``.

    Raises:
        ValueError: If the resource is a link, special file, or exceeds a limit.
    """
    mode = source.lstat().st_mode
    if stat.S_ISLNK(mode):
        raise ValueError("Harbor result resource must not be a symbolic link")
    if stat.S_ISREG(mode):
        if source.stat().st_nlink > 1:
            raise ValueError("Harbor result resource must not be hard linked")
        if max_bytes is not None and source.stat().st_size > max_bytes:
            raise ValueError("Harbor result resource exceeds the bridge artifact limit")
        target = destination / source.name
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return target
    if not stat.S_ISDIR(mode):
        raise ValueError("Harbor result resource must be a regular file or directory")
    archive = scratch / f"{uuid4().hex}.tar"
    create_directory_archive(source, archive, max_bytes=max_bytes, max_files=max_files, compress=False)
    if destination.exists():
        extracted = scratch / uuid4().hex
        try:
            extract_directory_archive(archive, extracted, max_bytes=max_bytes, max_files=max_files)
            shutil.copytree(extracted, destination, dirs_exist_ok=True)
        finally:
            shutil.rmtree(extracted, ignore_errors=True)
    else:
        extract_directory_archive(archive, destination, max_bytes=max_bytes, max_files=max_files)
    archive.unlink(missing_ok=True)
    return destination


def _export_result(
    result: EvaluationResult,
    *,
    job_id: str,
    work_dir: Path,
    sensitive: tuple[str, ...],
    max_bytes: int | None,
    max_files: int | None,
    restricted: bool = True,
) -> tuple[EvaluationResult, Path, str]:
    """Create the only artifact archive that may cross from host to sandbox.

    Restricted results retain only per-trial result.json and execution traces
    before copying. Unrestricted results retain their diagnostic resources.
    A result resource is exported only when it resolves below this bridge job's
    ``work_dir`` and is an ordinary file or directory. Its host URI is replaced
    with a bridge-relative URI; all other resource URIs become unavailable.
    The returned result is redacted, while the generated artifact archive contains only
    the copied export tree and its directory-tree digest. Neither this archive
    nor the per-resource copies are compressed: they only ever travel from the
    host to a sandbox on the same machine, where gzip costs far more CPU time
    than the bytes it saves.

    Args:
        result: Harbor evaluation result before redaction and URI rewriting.
        job_id: Bridge job identifier used only for result ownership context.
        work_dir: Bridge-owned job directory that bounds exportable resources.
        sensitive: Values to redact from result metadata and outputs.
        max_files: Maximum entries permitted in the exported archive tree, or
            ``None`` for no file limit.
        restricted: Host-owned envelope policy; defaults to results and traces only.

    Returns:
        A redacted result, the tar artifact path, and its tree digest.

    Raises:
        ValueError: If an otherwise exportable resource is unsafe or exceeds a limit.
    """
    sanitized = EvaluationResult.model_validate_json(result.model_dump_json())
    if restricted:
        for trial in sanitized.trials:
            trial.resources = {
                key: ref
                for key, ref in trial.resources.items()
                if (key == "result" and Path(urlparse(ref.uri).path).name == "result.json")
                or (key.startswith("trace:") and Path(urlparse(ref.uri).path).suffix == ".jsonl")
            }
            trial.outputs = {}
            for metric in trial.metrics.values():
                if metric.spec is not None:
                    metric.spec.ref = None
    sanitized.metadata = {key: _redact_value(value, sensitive) for key, value in sanitized.metadata.items()}
    export_id = uuid4().hex
    export_root = work_dir / f"artifacts-export-{export_id}"
    scratch = work_dir / f"artifacts-scratch-{export_id}"
    export_root.mkdir()
    scratch.mkdir()
    for index, resource in enumerate(_resource_refs(sanitized)):
        parsed = urlparse(resource.uri)
        raw_source = Path(unquote(parsed.path)) if parsed.scheme in ("", "file") else None
        source = raw_source.resolve() if raw_source is not None and not raw_source.is_symlink() else None
        if (
            source is not None
            and parsed.netloc in ("", "localhost")
            and source != work_dir
            and source.is_relative_to(work_dir)
            and source.exists()
        ):
            source_relative = source.relative_to(work_dir)
            destination = export_root / (source_relative if source.is_dir() else source_relative.parent)
            copied = _copy_result_resource(
                source,
                destination,
                scratch=scratch,
                max_bytes=max_bytes,
                max_files=max_files,
            )
            relative = copied.relative_to(export_root).as_posix()
            resource.uri = f"experimenter-harbor-bridge:///artifacts/{relative}"
        else:
            resource.uri = f"experimenter-harbor-bridge:///unavailable/{index}"
        resource.metadata = {key: _redact_value(value, sensitive) for key, value in resource.metadata.items()}
    for trial in sanitized.trials:
        trial.metadata = {key: _redact_value(value, sensitive) for key, value in trial.metadata.items()}
        trial.outputs = {
            key: value if isinstance(value, ResourceRef) else _redact_value(value, sensitive)
            for key, value in trial.outputs.items()
        }
        if trial.error is not None:
            trial.error = {"type": "trial_failed", "message": "See retained Harbor trial logs"}
        for metric in trial.metrics.values():
            metric.metadata = {key: _redact_value(value, sensitive) for key, value in metric.metadata.items()}
    shutil.rmtree(scratch)
    artifact_archive = work_dir / f"artifacts-{export_id}.tar"
    create_directory_archive(
        export_root,
        artifact_archive,
        max_bytes=max_bytes,
        max_files=max_files,
        compress=False,
    )
    return sanitized, artifact_archive, transport_tree_digest(export_root)


def _validation_detail(exc: ValidationError) -> str:
    locations = sorted({".".join(str(part) for part in error["loc"]) for error in exc.errors(include_input=False)})
    return f"Invalid evaluation metadata at: {', '.join(locations[:12])}"


def create_app(
    *,
    settings: HarborBridgeSettings,
    runner: EvaluationRunner | None = None,
    catalog: TrustedEnvelopeCatalog | None = None,
    dependency_sessions: HarborDependencySessionManager | None = None,
    agent_env: dict[str, str] | None = None,
) -> FastAPI:
    """Create one run-scoped bridge application."""
    service_runner = runner or UnconfiguredRunner()
    trusted_catalog = catalog or TrustedEnvelopeCatalog(settings.catalog_root)
    storage_root = settings.storage_root.expanduser().resolve()
    storage_root.mkdir(parents=True, exist_ok=True)
    jobs: dict[str, _Job] = {}
    evaluation_request_locks: dict[str, asyncio.Lock] = {}
    session_manager = dependency_sessions or HarborDependencySessionManager(
        max_concurrent_sessions=settings.max_concurrent_dependency_sessions,
        capacity_wait_timeout_sec=settings.dependency_capacity_wait_timeout_sec,
        allowed_hosts=settings.allowed_hosts,
        agent_env=agent_env,
        force_build=settings.standard_force_build,
    )
    dependencies_by_session_id: dict[str, _DependencySessionRecord] = {}
    dependencies_by_request_id: dict[str, _DependencySessionRecord] = {}
    dependency_request_locks: dict[str, asyncio.Lock] = {}
    semaphore = asyncio.Semaphore(settings.max_concurrent_evaluations)

    async def require_auth(authorization: Annotated[str | None, Header()] = None) -> None:
        """Require a valid bridge bearer token."""
        expected = f"Bearer {settings.token}"
        if authorization is None or not _constant_time_equal(authorization, expected):
            raise HTTPException(status_code=401, detail="Unauthorized")

    async def execute(job: _Job, submission: EvaluationSubmission) -> None:
        """Run the accepted job while holding bridge capacity."""
        started_at: float | None = None
        try:
            async with semaphore:
                if job.state == EvaluationState.CANCELLED:
                    return
                job.state = EvaluationState.RUNNING
                queue_wait_sec = time.monotonic() - job.accepted_at
                active_evaluations = sum(existing.state == EvaluationState.RUNNING for existing in jobs.values())
                profile = RUN_PROFILES[submission.run_profile].model_copy(
                    update={"allowed_hosts": settings.allowed_hosts, "force_build": settings.standard_force_build}
                )
                if submission.run_profile == "standard":
                    profile = profile.model_copy(
                        update={
                            "attempts": settings.standard_attempts,
                            "concurrency": settings.standard_concurrency,
                            "retry": settings.standard_retry,
                            "quiet": settings.standard_quiet,
                            "agent_timeout_multiplier": settings.standard_agent_timeout_multiplier,
                            "setup_timeout_multiplier": settings.standard_setup_timeout_multiplier,
                            "build_timeout_multiplier": settings.standard_build_timeout_multiplier,
                            "trace_format": settings.standard_trace_format,
                            "artifacts": settings.standard_artifacts,
                            "verifier_timeout_multiplier": settings.standard_verifier_timeout_multiplier,
                        }
                    )
                started_at = time.monotonic()
                logger.info(
                    "Harbor bridge job %s started: request=%s profile=%s tasks=%d attempts=%d concurrency=%d",
                    job.job_id,
                    submission.request_id,
                    submission.run_profile,
                    len(submission.envelope.tasks),
                    profile.attempts,
                    profile.concurrency,
                )
                # Request names and sandbox metadata cannot choose disclosure policy.
                manifest, _ = trusted_catalog.load(submission.envelope.id, submission.envelope.digest)
                result = await service_runner.run(
                    submission=submission,
                    profile=profile,
                    candidate_dir=job.work_dir / "candidate",
                    dataset_dir=job.work_dir / "dataset",
                    work_dir=job.work_dir,
                )
                result.metadata = {
                    **result.metadata,
                    "bridge_diagnostics": {
                        "queue_wait_sec": round(queue_wait_sec, 3),
                        "evaluation_duration_sec": round(time.monotonic() - started_at, 3),
                        "active_evaluations_at_start": active_evaluations,
                        "evaluation_capacity": settings.max_concurrent_evaluations,
                        "dependency_session_capacity": settings.max_concurrent_dependency_sessions,
                        "trial_concurrency": profile.concurrency,
                    },
                }
                # Off the event loop: the export copies and tars a multi-gigabyte
                # result tree, and blocking here stalls every in-flight status
                # poll until it finishes, which clients read as a dead bridge.
                job.result, job.artifact_archive, job.artifact_digest = await asyncio.to_thread(
                    _export_result,
                    result,
                    job_id=job.job_id,
                    work_dir=job.work_dir,
                    sensitive=settings.sensitive_values,
                    max_bytes=settings.max_archive_bytes,
                    max_files=settings.max_archive_files,
                    restricted=manifest.restricted,
                )
                duration = time.monotonic() - started_at
                job.state = EvaluationState.COMPLETED
                logger.info(
                    "Harbor bridge job %s completed: trials=%d duration_sec=%.1f",
                    job.job_id,
                    len(result.trials),
                    duration,
                )
        except asyncio.CancelledError:
            job.state = EvaluationState.CANCELLED
            if started_at is None:
                logger.info("Harbor bridge job %s cancelled before starting", job.job_id)
            else:
                logger.info(
                    "Harbor bridge job %s cancelled: duration_sec=%.1f",
                    job.job_id,
                    time.monotonic() - started_at,
                )
            raise
        except BaseException as exc:
            job.error = f"{type(exc).__name__}: evaluation failed"
            job.state = EvaluationState.FAILED
            logger.exception("Harbor bridge job %s failed", job.job_id)
            if job.task is not None and job.task.cancelling():
                raise

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        """Release bridge jobs and dependency sessions during shutdown."""
        try:
            logger.info(
                "Harbor bridge ready: evaluation_capacity=%d dependency_capacity=%d",
                settings.max_concurrent_evaluations,
                settings.max_concurrent_dependency_sessions,
            )
            yield
        finally:
            running = [job.task for job in jobs.values() if job.task is not None and not job.task.done()]
            logger.info("Harbor bridge shutting down: active_jobs=%d total_jobs=%d", len(running), len(jobs))
            for task in running:
                _request_cancellation(task)
            try:
                results = await asyncio.shield(asyncio.gather(*running, return_exceptions=True))
                # Close dependency sessions even when an evaluation's cleanup failed.
                await session_manager.close()
                errors = [result for result in results if isinstance(result, Exception)]
                if errors:
                    raise ExceptionGroup("Failed to clean up Harbor evaluations", errors)
                for dependency in dependencies_by_session_id.values():
                    shutil.rmtree(dependency.work_dir, ignore_errors=True)
            except BaseException:
                _app.state.shutdown_failed = True
                raise

    app = FastAPI(
        title="Experimenter Harbor Bridge",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @app.get("/health/ready")
    async def health_ready() -> dict[str, str]:
        """Report whether the bridge can accept requests."""
        return {"status": "ready"}

    @app.post(
        "/v1/evaluations",
        response_model=EvaluationAccepted,
        status_code=202,
        dependencies=[Depends(require_auth)],
    )
    async def submit_evaluation(request: Request) -> EvaluationAccepted:
        """Validate and queue an evaluation without blocking on execution."""
        form = await _require_form_parts(
            request,
            required={"metadata", "candidate"},
            optional=set(),
        )
        raw_metadata = form["metadata"]
        candidate_upload = form["candidate"]
        if not isinstance(raw_metadata, str) or not isinstance(candidate_upload, UploadFile):
            raise HTTPException(status_code=422, detail="Invalid multipart evaluation request")
        try:
            submission = EvaluationSubmission.model_validate_json(raw_metadata)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_validation_detail(exc)) from None

        job_id = submission.request_id
        work_dir = storage_root / submission.request_id
        async with evaluation_request_locks.setdefault(submission.request_id, asyncio.Lock()):
            existing = work_dir.exists() or work_dir.is_symlink()
            if existing:
                if work_dir.is_symlink() or not work_dir.is_dir():
                    raise HTTPException(status_code=409, detail="Evaluation job directory is invalid")
                if not (work_dir / "submission.json").exists() and not (work_dir / "results").exists():
                    # A prior process died before accepting this job. No Harbor
                    # run could have started because the marker is written first.
                    shutil.rmtree(work_dir)
                    existing = False
            if existing:
                try:
                    previous = EvaluationSubmission.model_validate_json(
                        (work_dir / "submission.json").read_text(encoding="utf-8")
                    )
                except (OSError, ValueError):
                    raise HTTPException(
                        status_code=409, detail="Evaluation job metadata is missing or invalid"
                    ) from None
                if previous != submission:
                    raise HTTPException(
                        status_code=409, detail="Evaluation request_id was already used with different metadata"
                    )
                active_job = jobs.get(job_id)
                if active_job is not None and (
                    active_job.state in (EvaluationState.PENDING, EvaluationState.RUNNING)
                    or (
                        active_job.state == EvaluationState.COMPLETED
                        and active_job.result is not None
                        and all(trial.status == "completed" for trial in active_job.result.trials)
                    )
                ):
                    return EvaluationAccepted(job_id=job_id)
            else:
                work_dir.mkdir(exist_ok=False)
                try:
                    candidate_archive = work_dir / "candidate.tar.gz"
                    await _save_upload(candidate_upload, candidate_archive, max_bytes=settings.max_archive_bytes)
                    candidate_dir = work_dir / "candidate"
                    extract_directory_archive(
                        candidate_archive,
                        candidate_dir,
                        max_bytes=settings.max_archive_bytes,
                        max_files=settings.max_archive_files,
                    )
                    if transport_tree_digest(candidate_dir) != submission.candidate.digest:
                        raise ValueError("Candidate archive digest mismatch")

                    trusted_catalog.materialize(
                        envelope_id=submission.envelope.id,
                        envelope_digest=submission.envelope.digest,
                        selections=submission.envelope.tasks,
                        destination=work_dir / "dataset",
                    )
                    metadata_path = work_dir / "submission.json"
                    temporary = work_dir / f".submission.{uuid4().hex}.tmp"
                    try:
                        temporary.write_text(submission.model_dump_json(indent=2) + "\n", encoding="utf-8")
                        temporary.replace(metadata_path)
                    finally:
                        temporary.unlink(missing_ok=True)
                except (OSError, KeyError, ValueError, tarfile.TarError):
                    logger.exception("Rejected Harbor bridge submission %s", job_id)
                    shutil.rmtree(work_dir, ignore_errors=True)
                    raise HTTPException(
                        status_code=422, detail="Evaluation request failed trusted validation"
                    ) from None

            job = _Job(
                job_id=job_id,
                work_dir=work_dir,
                request_id=submission.request_id,
            )
            jobs[job_id] = job
            logger.info(
                "Harbor bridge job %s accepted: request=%s profile=%s tasks=%d state=%s",
                job_id,
                submission.request_id,
                submission.run_profile,
                len(submission.envelope.tasks),
                job.state,
            )
            job.task = asyncio.create_task(execute(job, submission), name=f"harbor-bridge-{job_id}")
            return EvaluationAccepted(job_id=job_id)

    @app.get(
        "/v1/evaluations/{job_id}",
        response_model=EvaluationStatus,
        dependencies=[Depends(require_auth)],
    )
    async def get_evaluation(job_id: str) -> EvaluationStatus:
        """Return the current status of an accepted evaluation."""
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Evaluation not found")
        return job.status()

    @app.get(
        "/v1/evaluations/{job_id}/artifacts",
        dependencies=[Depends(require_auth)],
    )
    async def get_evaluation_artifacts(job_id: str) -> FileResponse:
        """Serve the completed job's approved artifact archive and tree digest.

        This never serves raw Harbor work directories or logs. Only the
        redacted export assembled by :func:`_export_result` is available after
        successful completion, and clients must verify the digest header after
        safe extraction.

        Args:
            job_id: Completed bridge evaluation identifier.

        Returns:
            Gzip-tar response with an ``X-Experimenter-Artifact-Digest`` header.

        Raises:
            HTTPException: If the evaluation does not exist or artifacts are not ready.
        """
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Evaluation not found")
        if job.state != EvaluationState.COMPLETED or job.artifact_archive is None or job.artifact_digest is None:
            raise HTTPException(status_code=409, detail="Evaluation artifacts are not ready")
        return FileResponse(
            job.artifact_archive,
            media_type="application/gzip",
            headers={"X-Experimenter-Artifact-Digest": job.artifact_digest},
        )

    @app.delete(
        "/v1/evaluations/{job_id}",
        status_code=204,
        dependencies=[Depends(require_auth)],
    )
    async def cancel_evaluation(job_id: str) -> Response:
        """Cancel an evaluation that has not reached a terminal state."""
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Evaluation not found")
        if job.task is not None and not job.task.done():
            _request_cancellation(job.task)
            results = await asyncio.shield(asyncio.gather(job.task, return_exceptions=True))
            if any(
                isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError)
                for result in results
            ):
                raise HTTPException(status_code=500, detail="Evaluation cancellation cleanup failed")
        if job.state in (EvaluationState.PENDING, EvaluationState.RUNNING):
            job.state = EvaluationState.CANCELLED
            logger.info("Harbor bridge job %s cancelled by client", job.job_id)
        return Response(status_code=204)

    @app.post(
        "/v1/dependencies",
        response_model=DependencySession,
        status_code=201,
        dependencies=[Depends(require_auth)],
    )
    async def start_dependency(request: Request) -> DependencySession:
        """Start a capacity-limited dependency session."""
        form = await _require_form_parts(request, required={"metadata"}, optional={"candidate"})
        raw_metadata = form["metadata"]
        candidate_upload = form.get("candidate")
        if not isinstance(raw_metadata, str):
            raise HTTPException(status_code=422, detail="Invalid dependency request")
        if candidate_upload is not None and not isinstance(candidate_upload, UploadFile):
            raise HTTPException(status_code=422, detail="Invalid dependency request")
        try:
            metadata = DependencyStartRequest.model_validate_json(raw_metadata)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_validation_detail(exc)) from None
        if (metadata.candidate is None) != (candidate_upload is None):
            raise HTTPException(status_code=422, detail="Candidate metadata and archive must be provided together")

        request_digest = hashlib.sha256(metadata.model_dump_json().encode("utf-8")).hexdigest()
        request_lock = dependency_request_locks.setdefault(metadata.request_id, asyncio.Lock())
        async with request_lock:
            if existing := dependencies_by_request_id.get(metadata.request_id):
                if existing.request_digest != request_digest:
                    raise HTTPException(
                        status_code=409,
                        detail="Dependency request_id was already used with different metadata",
                    )
                logger.info(
                    "Reusing dependency session %s for retried request %s",
                    existing.session.session_id,
                    metadata.request_id,
                )
                return existing.session

            work_dir = storage_root / f"dependency-{uuid4().hex}"
            try:
                work_dir.mkdir()
                candidate_dir = None
                if candidate_upload is not None and metadata.candidate is not None:
                    archive = work_dir / "candidate.tar.gz"
                    await _save_upload(candidate_upload, archive, max_bytes=settings.max_archive_bytes)
                    candidate_dir = work_dir / "candidate"
                    extract_directory_archive(
                        archive,
                        candidate_dir,
                        max_bytes=settings.max_archive_bytes,
                        max_files=settings.max_archive_files,
                    )
                    if transport_tree_digest(candidate_dir) != metadata.candidate.digest:
                        raise ValueError("Candidate digest mismatch")
                dataset_dir = trusted_catalog.materialize(
                    envelope_id=metadata.envelope_id,
                    envelope_digest=metadata.envelope_digest,
                    selections=[EnvelopeTask(task_id=metadata.task_id)],
                    destination=work_dir / "dataset",
                    require_dependency_access=True,
                )
                session_id = await session_manager.start(
                    metadata,
                    task_dir=dataset_dir / metadata.task_id,
                    work_dir=work_dir,
                    candidate_dir=candidate_dir,
                )
            except DependencyCapacityError:
                logger.warning("Rejected dependency session request because runtime capacity is exhausted")
                shutil.rmtree(work_dir, ignore_errors=True)
                raise HTTPException(status_code=429, detail="Dependency runtime capacity is exhausted") from None
            except (OSError, KeyError, ValueError, RuntimeError, tarfile.TarError):
                logger.exception("Rejected dependency session request")
                shutil.rmtree(work_dir, ignore_errors=True)
                raise HTTPException(status_code=422, detail="Dependency request failed trusted validation") from None

            session = DependencySession(
                session_id=session_id,
                capability_token=uuid4().hex + uuid4().hex,
            )
            record = _DependencySessionRecord(
                request_id=metadata.request_id,
                request_digest=request_digest,
                session=session,
                work_dir=work_dir,
            )
            dependencies_by_session_id[session_id] = record
            dependencies_by_request_id[metadata.request_id] = record
            return session

    def require_capability(session_id: str, capability: str | None) -> None:
        """Require the capability token issued for this dependency session."""
        dependency = dependencies_by_session_id.get(session_id)
        if dependency is None:
            raise HTTPException(status_code=404, detail="Dependency session not found")
        if capability is None or not _constant_time_equal(capability, dependency.session.capability_token):
            raise HTTPException(status_code=403, detail="Invalid dependency capability")

    @app.post(
        "/v1/dependencies/{session_id}/exec",
        response_model=DependencyExecResponse,
        dependencies=[Depends(require_auth)],
    )
    async def execute_dependency(
        session_id: str,
        command: DependencyExecRequest,
        capability: Annotated[str | None, Header(alias="X-Experimenter-Dependency-Capability")] = None,
    ) -> DependencyExecResponse:
        """Execute one command in an authorized dependency session."""
        require_capability(session_id, capability)
        try:
            return await session_manager.execute(session_id, command)
        except KeyError:
            raise HTTPException(status_code=404, detail="Dependency session not found") from None

    @app.delete(
        "/v1/dependencies/{session_id}",
        status_code=204,
        dependencies=[Depends(require_auth)],
    )
    async def stop_dependency(
        session_id: str,
        capability: Annotated[str | None, Header(alias="X-Experimenter-Dependency-Capability")] = None,
    ) -> Response:
        """Stop an authorized dependency session and remove its work data."""
        require_capability(session_id, capability)
        try:
            await session_manager.stop(session_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Dependency session not found") from None
        finally:
            dependency = dependencies_by_session_id.pop(session_id, None)
            if dependency is not None:
                dependencies_by_request_id.pop(dependency.request_id, None)
                dependency_request_locks.pop(dependency.request_id, None)
                shutil.rmtree(dependency.work_dir, ignore_errors=True)
        return Response(status_code=204)

    return app


def main() -> None:
    """Run a bridge from host-provided environment settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-config", type=Path)
    parser.add_argument("--socket-fd", type=int, help="Reserved listening socket inherited from the managed launcher")
    args = parser.parse_args()
    if args.runtime_config is None:
        runtime_config = BridgeRuntimeConfig()
        runtime_config.catalog_root.mkdir(parents=True, exist_ok=True)
    else:
        try:
            runtime_config = BridgeRuntimeConfig.model_validate_json(args.runtime_config.read_text(encoding="utf-8"))
        except OSError as exc:
            raise SystemExit(f"Could not read bridge runtime configuration: {args.runtime_config}") from exc
        except ValidationError as exc:
            raise SystemExit(f"Invalid bridge runtime configuration: {args.runtime_config}: {exc}") from exc
    token = os.environ.get("EXPERIMENTER_HARBOR_BRIDGE_TOKEN")
    if token is None:
        raise SystemExit("EXPERIMENTER_HARBOR_BRIDGE_TOKEN is required")
    agent_env = _bridge_agent_env()
    from experimenter.harbor_bridge.runner import HarborBridgeRunner  # noqa: PLC0415

    sensitive_values = tuple(
        value
        for name, value in os.environ.items()
        if any(marker in name.upper() for marker in ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"))
    ) + tuple(agent_env.values())
    app = create_app(
        settings=HarborBridgeSettings(
            storage_root=runtime_config.storage_root,
            catalog_root=runtime_config.catalog_root,
            token=token,
            standard_attempts=runtime_config.standard_attempts,
            standard_concurrency=runtime_config.standard_concurrency,
            standard_retry=runtime_config.standard_retry,
            standard_quiet=runtime_config.standard_quiet,
            standard_force_build=runtime_config.standard_force_build,
            standard_agent_timeout_multiplier=runtime_config.standard_agent_timeout_multiplier,
            standard_setup_timeout_multiplier=runtime_config.standard_setup_timeout_multiplier,
            standard_build_timeout_multiplier=runtime_config.standard_build_timeout_multiplier,
            standard_trace_format=runtime_config.standard_trace_format,
            standard_artifacts=tuple(runtime_config.standard_artifacts),
            standard_verifier_timeout_multiplier=runtime_config.standard_verifier_timeout_multiplier,
            max_concurrent_evaluations=runtime_config.max_concurrent_evaluations,
            setup_cache=runtime_config.setup_cache,
            max_concurrent_agent_setups=runtime_config.max_concurrent_agent_setups,
            allowed_hosts=tuple(runtime_config.allowed_hosts),
            max_concurrent_dependency_sessions=runtime_config.max_concurrent_dependency_sessions,
            dependency_capacity_wait_timeout_sec=runtime_config.dependency_capacity_wait_timeout_sec,
            sensitive_values=sensitive_values,
        ),
        runner=HarborBridgeRunner(
            agent_env=agent_env,
            setup_cache=runtime_config.setup_cache,
            baseline_reuse_root=runtime_config.baseline_reuse_root,
            max_concurrent_agent_setups=runtime_config.max_concurrent_agent_setups,
        ),
        agent_env=agent_env,
    )
    # Uvicorn re-raises shutdown signals after cleanup. Let it return so cleanup
    # failures can determine the exit status instead of the default SIGTERM exit.
    previous = {sig: signal.signal(sig, lambda *_: None) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        uvicorn.run(
            app,
            host=runtime_config.host,
            port=runtime_config.port,
            log_level=runtime_config.log_level,
            access_log=runtime_config.access_log,
            # Cancel in-flight /exec requests before lifespan shutdown closes their
            # dependency sessions; waiting for those requests can take 30 minutes.
            timeout_graceful_shutdown=0,
            **({"fd": args.socket_fd} if args.socket_fd is not None else {}),
        )
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    # Uvicorn logs lifespan failures but otherwise returns normally. The parent
    # must be able to distinguish failed cleanup from a completed cancellation.
    if getattr(app.state, "shutdown_failed", False):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
