# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShell-side Harbor evaluator and dependency client."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
from collections.abc import Iterator
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, cast
from urllib.parse import unquote, urlparse
from uuid import uuid4

import httpx
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, PrivateAttr, model_validator
from tenacity import AsyncRetrying, before_sleep_log, retry_if_exception_type, stop_after_attempt, wait_exponential

from experimenter.entities import (
    Dataset,
    DatasetRef,
    DependencyCommandResult,
    DependencyRuntime,
    DependencyRuntimeError,
    EvaluationResult,
    ResourceRef,
    Task,
    local_path_from_uri,
)
from experimenter.experimenter import roles
from experimenter.experimenter.components.evaluator.base import (
    EvaluatorConfig,
    EvaluatorType,
)
from experimenter.experimenter.components.evaluator.harbor import (
    HarborDataset,
)
from experimenter.experimenter.components.evaluator.harbor_native import HarborEvaluatorConfig
from experimenter.harbor_bridge.archives import (
    create_directory_archive,
    extract_directory_archive,
)
from experimenter.harbor_bridge.contracts import (
    IDENTIFIER_MAX_LENGTH,
    ArchiveReference,
    DependencyExecRequest,
    DependencyExecResponse,
    DependencySession,
    DependencyStartRequest,
    EnvelopeTask,
    EvaluationAccepted,
    EvaluationEnvelope,
    EvaluationState,
    EvaluationStatus,
    EvaluationSubmission,
)
from experimenter.harbor_bridge.envelopes import (
    ResolvedEnvelopeTask,
    resolve_envelope_task,
    transport_tree_digest,
)

BRIDGE_TOKEN_ENV = "EXPERIMENTER_HARBOR_BRIDGE_TOKEN"
logger = logging.getLogger(__name__)


def _evaluation_request_id(agent_name: str, dataset_id: str) -> str:
    """Give each evaluation its own Harbor job, even when a candidate is reevaluated."""
    suffix = uuid4().hex
    prefix = f"{agent_name}-{dataset_id}"[: IDENTIFIER_MAX_LENGTH - len(suffix) - 1].rstrip("_.-")
    return f"{prefix}-{suffix}"


class RemoteHarborTaskBinding(BaseModel):
    """One validation task identity the host bridge may materialize."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str


class RemoteHarborDatasetBinding(BaseModel):
    """Content-free sandbox representation of a trusted held-out dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    dataset_id: str
    envelope_id: str
    envelope_digest: str
    tasks: list[RemoteHarborTaskBinding] = Field(min_length=1)


class RemoteHarborDataset(Dataset):
    """Build local train datasets or metadata-only held-out bridge datasets.

    The binding deliberately carries task identities, never
    task files, instructions, verifier code, or environment definitions.
    """

    @classmethod
    def from_ref(cls, ref: DatasetRef, **options: Any) -> Dataset:
        if ref.metadata.get("remote_harbor_binding") is not True:
            return HarborDataset.from_ref(ref, **options)
        path = local_path_from_uri(ref.uri, context="Remote Harbor dataset binding")
        binding = RemoteHarborDatasetBinding.model_validate_json(path.read_text(encoding="utf-8"))
        requested_id = ref.metadata.get("id")
        if requested_id is not None and requested_id != binding.dataset_id:
            raise ValueError("Remote Harbor dataset binding id does not match its reference")
        return cls(
            id=binding.dataset_id,
            source=ResourceRef(uri=path.resolve().as_uri(), description="Content-free Remote Harbor dataset binding."),
            tasks=[
                Task(
                    id=item.task_id,
                    metadata={
                        "remote_harbor_binding": {
                            "envelope_id": binding.envelope_id,
                            "envelope_digest": binding.envelope_digest,
                        }
                    },
                )
                for item in binding.tasks
            ],
        )


def _task_binding(dataset: Dataset, task: Task) -> ResolvedEnvelopeTask:
    """Resolve a local task or a content-free held-out bridge task."""
    value = task.metadata.get("remote_harbor_binding")
    if isinstance(value, dict):
        try:
            return ResolvedEnvelopeTask(
                envelope_id=str(value["envelope_id"]),
                envelope_digest=str(value["envelope_digest"]),
                task_id=task.id,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid Remote Harbor task binding for {task.id!r}") from exc
    if not isinstance(dataset, HarborDataset) or dataset.source is None:
        raise ValueError("Remote Harbor evaluator requires a Harbor dataset or a bridge binding")
    task_path = local_path_from_uri(task.uri, context="Harbor task reference").resolve()
    root = local_path_from_uri(dataset.source.uri, context="Harbor dataset reference").resolve()
    return resolve_envelope_task(root, task_path, task_id=task.id)


def _bridge_retrying(*, retries: int, retry_delay_sec: float) -> AsyncRetrying:
    """Retry transient transport failures with bounded exponential backoff."""
    return AsyncRetrying(
        retry=retry_if_exception_type(httpx.TransportError),
        stop=stop_after_attempt(retries + 1),
        wait=wait_exponential(multiplier=retry_delay_sec, max=5),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )


async def _get_bridge_response(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    retries: int,
    retry_delay_sec: float,
) -> httpx.Response:
    """Get one bridge resource, retrying a connection that closed before a response.

    A status poll is idempotent. OpenShell networking can briefly disconnect while
    the host bridge and the evaluator are otherwise healthy, so one failed poll
    must not discard a completed multi-hour evaluation.
    """
    async for attempt in _bridge_retrying(retries=retries, retry_delay_sec=retry_delay_sec):
        with attempt:
            return await client.get(url, headers=headers)
    raise AssertionError("bridge request retry loop exhausted without a response")


class _EvaluationDeadline:
    """Budget time queued on the bridge separately from time actually running.

    The bridge admits a bounded number of concurrent evaluations, so a full round
    of candidates queues behind the ones already running. A single budget started
    at submission lets that wait consume the whole allowance, which abandons an
    evaluation that ran normally — sometimes seconds before its results land.
    """

    def __init__(self, *, queue_timeout_sec: float, run_timeout_sec: float, now: float) -> None:
        self._run_timeout_sec = run_timeout_sec
        self._queue_deadline = now + queue_timeout_sec
        self._run_deadline: float | None = None

    def started(self, now: float) -> None:
        """Switch from the queue budget to the run budget, on the first non-pending state."""
        if self._run_deadline is None:
            self._run_deadline = now + self._run_timeout_sec

    def expired(self, now: float) -> str | None:
        """Return the timeout message once the active budget is spent, else ``None``."""
        if self._run_deadline is None:
            if now >= self._queue_deadline:
                return "Harbor bridge evaluation timed out while queued"
            return None
        if now >= self._run_deadline:
            return "Harbor bridge evaluation timed out"
        return None


def _result_resource_refs(result: EvaluationResult) -> Iterator[ResourceRef]:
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


def _bridge_headers(token_env: str, *, dependency_capability: str | None = None) -> dict[str, str]:
    """Send a host token locally or an OpenShell-managed opaque placeholder."""
    token = os.environ.get(token_env)
    if not token:
        raise DependencyRuntimeError(f"Missing bridge token environment variable {token_env}")
    headers = {"Authorization": f"Bearer {token}"}
    if dependency_capability is not None:
        headers["X-Experimenter-Dependency-Capability"] = dependency_capability
    return headers


class RemoteHarborEvaluatorConfig(HarborEvaluatorConfig):
    """Sandbox-side transport settings; resource authority stays server-side."""

    model_config = ConfigDict(extra="forbid")

    bridge_url: AnyHttpUrl = Field(description="Authenticated Harbor bridge endpoint available from the sandbox.")
    bridge_token_env: str = Field(
        default=BRIDGE_TOKEN_ENV,
        description="Environment variable containing the bridge bearer token.",
    )
    run_profile: Literal["smoke", "standard"] = Field(
        default="standard",
        description="Host-defined Harbor resource profile for this evaluator.",
    )
    poll_interval_sec: float = Field(
        default=1.0,
        ge=0.01,
        le=30,
        description="Seconds to wait between evaluation-status requests.",
    )
    request_timeout_sec: float = Field(
        default=60.0,
        ge=1,
        le=600,
        description="Maximum duration of an individual bridge request in seconds.",
    )
    dependency_setup_read_timeout_sec: float = Field(
        default=180.0,
        ge=1,
        le=600,
        description=(
            "Read timeout for dependency-session setup requests. Harbor may need additional time to build and "
            "start task containers."
        ),
    )
    dependency_close_read_timeout_sec: float = Field(
        default=180.0,
        ge=1,
        le=600,
        description=(
            "Read timeout for dependency-session close requests. Harbor may need additional time to stop "
            "task containers and remove their resources."
        ),
    )
    evaluation_timeout_sec: float = Field(
        default=7200.0,
        ge=1,
        le=86_400,
        description=(
            "Maximum time an evaluation may spend running on the bridge, in seconds. "
            "Measured from the first observed running state, so time spent queued "
            "behind other evaluations is bounded by queue_timeout_sec instead."
        ),
    )
    queue_timeout_sec: float = Field(
        default=21_600.0,
        ge=1,
        le=86_400,
        description=(
            "Maximum time an accepted evaluation may stay queued before it starts "
            "running, in seconds. The bridge admits a bounded number of concurrent "
            "evaluations, so a full round waits here rather than failing."
        ),
    )
    bridge_request_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Retries for transient bridge polling and artifact-download transport failures.",
    )
    max_archive_bytes: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional archive size limit; omit it to retain complete Harbor results. "
            "Result archives are uncompressed, so this bounds roughly the tree's own "
            "size rather than a compressed fraction of it."
        ),
    )


class RemoteHarborDependencyRuntime(DependencyRuntime):
    """Opaque bridge-backed task environment."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    envelope_id: str
    envelope_digest: str
    candidate_path: Path | None = None
    candidate_label: str | None = None
    bridge_url: AnyHttpUrl
    bridge_token_env: str = BRIDGE_TOKEN_ENV
    request_timeout_sec: float = 60.0
    dependency_setup_read_timeout_sec: float = 180.0
    dependency_close_read_timeout_sec: float = 180.0
    bridge_request_retries: int = Field(default=3, ge=0, le=10)
    bridge_retry_delay_sec: float = Field(default=1.0, ge=0.01, le=30)
    max_archive_bytes: int | None = Field(default=None, ge=1)

    _session_id: str | None = PrivateAttr(default=None)
    _capability: str | None = PrivateAttr(default=None)
    _transport: httpx.AsyncBaseTransport | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def reject_local_lifecycle(self) -> RemoteHarborDependencyRuntime:
        """Keep dependency lifecycle commands behind the bridge."""
        if self.start is not None or self.readiness is not None or self.stop is not None:
            raise ValueError("Remote Harbor dependencies do not accept local lifecycle commands")
        if (self.candidate_path is None) != (self.candidate_label is None):
            raise ValueError("candidate_path and candidate_label must be provided together")
        return self

    def context(self) -> RemoteHarborDependencyContext:
        """Create an isolated context for one dependency session."""
        runtime = self.model_copy(deep=False)
        runtime._session_id = None
        runtime._capability = None
        runtime._transport = self._transport
        return RemoteHarborDependencyContext(runtime)

    async def execute(
        self,
        command: str,
        *,
        stdin: str | None = None,
        timeout: float = 30.0,
    ) -> DependencyCommandResult:
        """Execute the requested operation through the configured runtime."""
        if self._session_id is None or self._capability is None:
            raise DependencyRuntimeError("Remote Harbor dependency session is not running")
        command_timeout_sec = max(1, int(timeout))
        response = await self._request(
            "POST",
            f"/v1/dependencies/{self._session_id}/exec",
            capability=self._capability,
            json=DependencyExecRequest(
                command=command,
                stdin=stdin,
                timeout_sec=command_timeout_sec,
            ).model_dump(),
            timeout=max(self.request_timeout_sec, command_timeout_sec + 10),
        )
        if response.status_code != 200:
            raise DependencyRuntimeError(f"Harbor dependency command failed with HTTP {response.status_code}")
        result = DependencyExecResponse.model_validate_json(response.content)
        return DependencyCommandResult(
            stdout=result.stdout,
            stderr=result.stderr,
            returncode=result.returncode,
        )

    async def _request(
        self,
        method: str,
        path: str,
        *,
        capability: str | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        headers = _bridge_headers(self.bridge_token_env, dependency_capability=capability)
        async with httpx.AsyncClient(timeout=self.request_timeout_sec, transport=self._transport) as client:
            return await client.request(
                method,
                f"{str(self.bridge_url).rstrip('/')}{path}",
                headers=headers,
                **kwargs,
            )


class RemoteHarborDependencyContext:
    def __init__(self, runtime: RemoteHarborDependencyRuntime) -> None:
        self.runtime = runtime

    async def __aenter__(self) -> DependencyRuntime:
        root = Path.cwd() / "tmp" / "harbor-bridge" / f"dependency-{uuid4().hex}"
        candidate_archive = root / "candidate.tar.gz"
        root.mkdir(parents=True)
        try:
            metadata = DependencyStartRequest(
                request_id=f"dependency-{uuid4().hex[:16]}",
                envelope_id=self.runtime.envelope_id,
                envelope_digest=self.runtime.envelope_digest,
                task_id=self.runtime.task_id,
                candidate_label=self.runtime.candidate_label,
                candidate=(
                    ArchiveReference(digest=transport_tree_digest(self.runtime.candidate_path))
                    if self.runtime.candidate_path is not None
                    else None
                ),
            )
            files: dict[str, tuple[str, Any, str]] = {}
            handles: list[Any] = []
            if self.runtime.candidate_path is not None:
                create_directory_archive(
                    self.runtime.candidate_path,
                    candidate_archive,
                    max_bytes=self.runtime.max_archive_bytes,
                )
                handle = candidate_archive.open("rb")
                handles.append(handle)
                files["candidate"] = ("candidate.tar.gz", handle, "application/gzip")
            try:
                timeout = httpx.Timeout(
                    self.runtime.dependency_setup_read_timeout_sec,
                    connect=self.runtime.request_timeout_sec,
                    write=self.runtime.request_timeout_sec,
                    pool=self.runtime.request_timeout_sec,
                )
                response = None
                async for attempt in _bridge_retrying(
                    retries=self.runtime.bridge_request_retries,
                    retry_delay_sec=self.runtime.bridge_retry_delay_sec,
                ):
                    with attempt:
                        for handle in handles:
                            handle.seek(0)
                        response = await self.runtime._request(
                            "POST",
                            "/v1/dependencies",
                            data={"metadata": metadata.model_dump_json()},
                            files=files or None,
                            timeout=timeout,
                        )
                        break
            finally:
                for handle in handles:
                    handle.close()
            assert response is not None
            if response.status_code != 201:
                raise DependencyRuntimeError(f"Harbor dependency startup failed with HTTP {response.status_code}")
            session = DependencySession.model_validate_json(response.content)
            self.runtime._session_id = session.session_id
            self.runtime._capability = session.capability_token
            return self.runtime
        finally:
            shutil.rmtree(root, ignore_errors=True)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        del exc, traceback
        shutdown_error: Exception | None = None
        try:
            if self.runtime._session_id is not None and self.runtime._capability is not None:
                timeout = httpx.Timeout(
                    self.runtime.dependency_close_read_timeout_sec,
                    connect=self.runtime.request_timeout_sec,
                    write=self.runtime.request_timeout_sec,
                    pool=self.runtime.request_timeout_sec,
                )
                response = await self.runtime._request(
                    "DELETE",
                    f"/v1/dependencies/{self.runtime._session_id}",
                    capability=self.runtime._capability,
                    timeout=timeout,
                )
                if response.status_code != 204:
                    shutdown_error = DependencyRuntimeError(
                        f"Harbor dependency shutdown failed with HTTP {response.status_code}"
                    )
        except Exception as error:
            shutdown_error = error
        finally:
            self.runtime._session_id = None
            self.runtime._capability = None
        if shutdown_error is not None and exc_type is not None:
            logger.warning(
                "Harbor dependency shutdown failed while preserving the task-shell body error",
                exc_info=(type(shutdown_error), shutdown_error, shutdown_error.__traceback__),
            )
        elif shutdown_error is not None:
            raise shutdown_error
        return False


class RemoteHarborOutcomeEvaluator(roles.OutcomeEvaluator):
    """Evaluate through the host bridge without giving the sandbox Docker access.

    The sandbox uploads only a candidate source archive. Tasks come from the
    immutable host catalog. After Harbor completes on the host, this evaluator downloads
    a separate bridge-approved artifact archive, verifies its directory-tree
    digest, safely extracts it below ``remote-harbor-artifacts/<job-id>``, and
    rewrites result resource URIs to those local extracted files.
    """

    name = "remote-harbor"
    dataset_type = RemoteHarborDataset
    config_type = RemoteHarborEvaluatorConfig
    evaluator_type: EvaluatorType = "remote-harbor"

    def __init__(
        self,
        options: RemoteHarborEvaluatorConfig,
        experiment_dir: Path | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(options, experiment_dir)
        self._transport = transport

    def dependency_context(
        self,
        dataset: Dataset,
        task: Task,
        *,
        candidate: Path | None = None,
    ) -> AbstractAsyncContextManager[DependencyRuntime | None]:
        """Start a bridge-backed dependency session for one static Harbor task."""
        return self._dependency_runtime(dataset, task, candidate=candidate).context()

    def _dependency_runtime(
        self,
        dataset: Dataset,
        task: Task,
        *,
        candidate: Path | None = None,
    ) -> RemoteHarborDependencyRuntime:
        """Adapt one static Harbor task to the bridge execution protocol."""
        try:
            binding = _task_binding(dataset, task)
        except ValueError as exc:
            raise DependencyRuntimeError(str(exc)) from exc
        options = cast(RemoteHarborEvaluatorConfig, self.options)
        runtime = RemoteHarborDependencyRuntime.model_validate(
            {
                "task_id": task.id,
                "envelope_id": binding.envelope_id,
                "envelope_digest": binding.envelope_digest,
                "candidate_path": candidate,
                "candidate_label": candidate.name if candidate is not None else None,
                "bridge_url": options.bridge_url,
                "bridge_token_env": options.bridge_token_env,
                "request_timeout_sec": options.request_timeout_sec,
                "dependency_setup_read_timeout_sec": options.dependency_setup_read_timeout_sec,
                "dependency_close_read_timeout_sec": options.dependency_close_read_timeout_sec,
                "bridge_request_retries": options.bridge_request_retries,
                "bridge_retry_delay_sec": options.poll_interval_sec,
                "max_archive_bytes": options.max_archive_bytes,
            }
        )
        runtime._transport = self._transport
        return runtime

    def _result_dir(
        self,
        agent: Path,
        dataset: Dataset,
        options: RemoteHarborEvaluatorConfig,
    ) -> Path:
        """Return the standard, sandbox-owned directory for one evaluation.

        Remote Harbor cannot expose the host's Harbor job directory to the
        sandbox. It must nevertheless honour ``jobs_dir`` so reporters,
        resumptions, and users find remote and native evaluator output in the
        same ``eval-and-optimize/results/<candidate>-<dataset>`` layout.
        """
        jobs_dir = ((self.experiment_dir or Path.cwd()) / options.jobs_dir).resolve()
        result_dir = (jobs_dir / f"{agent.name}-{dataset.id}").resolve()
        if result_dir == jobs_dir or not result_dir.is_relative_to(jobs_dir):
            raise ValueError(f"Remote Harbor result directory escapes jobs_dir: {result_dir}")
        return result_dir

    @staticmethod
    def _write_submission_metadata(result_dir: Path, submission: EvaluationSubmission) -> None:
        """Persist non-secret bridge submission provenance before a remote run.

        The request contract intentionally excludes credentials and host paths,
        so retaining it in the sandbox output is safe. Writing it before the
        POST also makes an interrupted submission inspectable and resumable.
        """
        result_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = result_dir / "metadata.json"
        temporary = result_dir / f".{metadata_path.name}.{uuid4().hex}.tmp"
        try:
            temporary.write_text(submission.model_dump_json(indent=2) + "\n", encoding="utf-8")
            temporary.replace(metadata_path)
        finally:
            temporary.unlink(missing_ok=True)

    async def _materialize_result_artifacts(
        self,
        client: httpx.AsyncClient,
        *,
        job_id: str,
        result: EvaluationResult,
        headers: dict[str, str],
        staging: Path,
        result_dir: Path,
        options: RemoteHarborEvaluatorConfig,
    ) -> None:
        """Download, verify, extract, and relink approved result artifacts.

        The bridge response includes ``X-Experimenter-Artifact-Digest`` for the
        exported directory tree. The archive is size-capped while streaming;
        extraction rejects unsafe tar members; and a post-extraction digest
        mismatch removes the extracted output before reporting failure.

        Args:
            client: Authenticated client connected to the bridge.
            job_id: Completed bridge evaluation identifier.
            result: Sanitized result whose resource URIs are relinked in place.
            headers: Bridge authentication headers.
            staging: Temporary directory for the downloaded archive.
            options: Remote evaluator limits and bridge configuration.

        Raises:
            RuntimeError: If the download, archive validation, digest check, or
                resource URI validation fails.
        """
        archive = staging / "result-artifacts.tar.gz"
        artifact_url = f"{str(options.bridge_url).rstrip('/')}/v1/evaluations/{job_id}/artifacts"
        expected_digest: str | None = None
        async for attempt in _bridge_retrying(
            retries=options.bridge_request_retries,
            retry_delay_sec=options.poll_interval_sec,
        ):
            with attempt:
                archive.unlink(missing_ok=True)
                total = 0
                async with client.stream("GET", artifact_url, headers=headers) as response:
                    if response.status_code != 200:
                        raise RuntimeError(f"Harbor bridge artifact download failed with HTTP {response.status_code}")
                    expected_digest = response.headers.get("X-Experimenter-Artifact-Digest")
                    if expected_digest is None:
                        raise RuntimeError("Harbor bridge artifact response omitted its digest")
                    with archive.open("xb") as output:
                        async for chunk in response.aiter_bytes():
                            total += len(chunk)
                            if options.max_archive_bytes is not None and total > options.max_archive_bytes:
                                raise RuntimeError("Harbor bridge artifact archive exceeds the configured limit")
                            output.write(chunk)
                break

        assert expected_digest is not None

        artifact_root = result_dir / "artifacts"
        shutil.rmtree(artifact_root, ignore_errors=True)
        extract_directory_archive(
            archive,
            artifact_root,
            max_bytes=options.max_archive_bytes,
        )
        if transport_tree_digest(artifact_root) != expected_digest:
            shutil.rmtree(artifact_root, ignore_errors=True)
            raise RuntimeError("Harbor bridge artifact digest mismatch")

        for resource in _result_resource_refs(result):
            parsed = urlparse(resource.uri)
            if parsed.scheme != "experimenter-harbor-bridge" or not parsed.path.startswith("/artifacts/"):
                continue
            relative = unquote(parsed.path.removeprefix("/artifacts/"))
            local = (artifact_root / relative).resolve()
            if not local.is_relative_to(artifact_root) or not local.exists():
                raise RuntimeError("Harbor bridge result references a missing or unsafe artifact")
            resource.uri = local.as_uri()

    async def _cancel_evaluation(
        self, job_id: str, *, options: RemoteHarborEvaluatorConfig, headers: dict[str, str]
    ) -> None:
        """Drain bounded DELETE cleanup despite repeated cancellation of its caller."""

        async def delete() -> None:
            # HTTPX limits individual operations; the owned task also needs one
            # absolute deadline that repeated caller cancellation cannot restart.
            async with asyncio.timeout(options.request_timeout_sec):
                async with httpx.AsyncClient(timeout=options.request_timeout_sec, transport=self._transport) as client:
                    response = await client.delete(
                        f"{str(options.bridge_url).rstrip('/')}/v1/evaluations/{job_id}", headers=headers
                    )
                    response.raise_for_status()

        cleanup = asyncio.create_task(delete(), name=f"harbor-cancel-{job_id}")
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                # The original evaluator exception is re-raised after this
                # owned cleanup task has finished; never leave it in background.
                continue
            except Exception:
                break
        try:
            cleanup.result()
        except (asyncio.CancelledError, Exception) as error:
            detail = (
                f"HTTP {error.response.status_code}"
                if isinstance(error, httpx.HTTPStatusError)
                else type(error).__name__
            )
            logger.warning("Could not confirm cancellation of Harbor bridge evaluation %s: %s", job_id, detail)

    async def _run(
        self,
        agent: Path,
        dataset: Dataset,
        options: EvaluatorConfig,
    ) -> EvaluationResult:
        """Upload bounded candidate inputs, poll Harbor, and materialize results.

        ``candidate.tar.gz`` contains only the candidate agent source.
        Tasks are selected from the immutable host catalog. The archive grants
        no sandbox control over task contents, Docker, host paths, or run profiles.

        Args:
            agent: Candidate agent source directory to archive.
            dataset: Harbor dataset constrained by its trusted task envelope.
            options: Remote Harbor evaluator configuration.

        Returns:
            Completed Harbor trial results with local artifact URIs.

        Raises:
            RuntimeError: If bridge submission, polling, or artifact materialization fails.
            TimeoutError: If the bridge evaluation exceeds its configured timeout.
            ValueError: If the dataset violates the trusted envelope contract.
        """
        if not isinstance(options, RemoteHarborEvaluatorConfig):
            raise TypeError("Remote Harbor evaluator requires RemoteHarborEvaluatorConfig")
        bindings = [_task_binding(dataset, task) for task in dataset.tasks]
        identities = {(item.envelope_id, item.envelope_digest) for item in bindings}
        if len(identities) != 1:
            raise ValueError("One evaluation may reference exactly one trusted task envelope")
        envelope_id, envelope_digest = identities.pop()
        headers = _bridge_headers(options.bridge_token_env)
        result_dir = self._result_dir(agent, dataset, options)

        staging = (self.experiment_dir or Path.cwd()) / "tmp" / "harbor-bridge" / uuid4().hex
        staging.mkdir(parents=True)
        candidate_archive = staging / "candidate.tar.gz"
        job_id = None
        try:
            create_directory_archive(agent, candidate_archive, max_bytes=options.max_archive_bytes)
            submission = EvaluationSubmission(
                request_id=options.job_name or _evaluation_request_id(agent.name, dataset.id),
                candidate_label=agent.name,
                envelope=EvaluationEnvelope(
                    id=envelope_id,
                    digest=envelope_digest,
                    tasks=[EnvelopeTask(task_id=item.task_id) for item in bindings],
                ),
                candidate=ArchiveReference(digest=transport_tree_digest(agent)),
                run_profile=options.run_profile,
            )
            self._write_submission_metadata(result_dir, submission)
            async with httpx.AsyncClient(
                timeout=options.request_timeout_sec,
                transport=self._transport,
            ) as client:
                candidate_handle = candidate_archive.open("rb")
                files = {"candidate": ("candidate.tar.gz", candidate_handle, "application/gzip")}
                try:
                    async for attempt in _bridge_retrying(
                        retries=options.bridge_request_retries,
                        retry_delay_sec=options.poll_interval_sec,
                    ):
                        with attempt:
                            candidate_handle.seek(0)
                            response = await client.post(
                                f"{str(options.bridge_url).rstrip('/')}/v1/evaluations",
                                headers=headers,
                                data={"metadata": submission.model_dump_json()},
                                files=files,
                            )
                            break
                finally:
                    candidate_handle.close()
                if response.status_code != 202:
                    raise RuntimeError(f"Harbor bridge submission failed with HTTP {response.status_code}")
                accepted = EvaluationAccepted.model_validate_json(response.content)
                job_id = accepted.job_id
                deadline = _EvaluationDeadline(
                    queue_timeout_sec=options.queue_timeout_sec,
                    run_timeout_sec=options.evaluation_timeout_sec,
                    now=asyncio.get_running_loop().time(),
                )
                while True:
                    timeout_message = deadline.expired(asyncio.get_running_loop().time())
                    if timeout_message is not None:
                        raise TimeoutError(timeout_message)
                    response = await _get_bridge_response(
                        client,
                        f"{str(options.bridge_url).rstrip('/')}/v1/evaluations/{job_id}",
                        headers=headers,
                        retries=options.bridge_request_retries,
                        retry_delay_sec=options.poll_interval_sec,
                    )
                    if response.status_code != 200:
                        raise RuntimeError(f"Harbor bridge polling failed with HTTP {response.status_code}")
                    status = EvaluationStatus.model_validate_json(response.content)
                    if status.state != EvaluationState.PENDING:
                        deadline.started(asyncio.get_running_loop().time())
                    if status.state == EvaluationState.COMPLETED:
                        assert status.result is not None
                        await self._materialize_result_artifacts(
                            client,
                            job_id=job_id,
                            result=status.result,
                            headers=headers,
                            staging=staging,
                            result_dir=result_dir,
                            options=options,
                        )
                        return status.result
                    if status.state in (EvaluationState.FAILED, EvaluationState.CANCELLED):
                        raise RuntimeError(status.error or f"Harbor bridge evaluation {status.state}")
                    await asyncio.sleep(options.poll_interval_sec)
        except (asyncio.CancelledError, Exception):
            if job_id is not None:
                await self._cancel_evaluation(job_id, options=options, headers=headers)
            raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)
