# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict wire contracts for the bounded Experimenter Harbor bridge."""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, cast

from harbor.models.job.config import RetryConfig
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from experimenter.entities import EvaluationResult
from experimenter.harbor_retry import default_harbor_retry as default_standard_retry
from experimenter.harbor_retry import harbor_retry_from_config as standard_retry_from_config
from experimenter.runtime_layout import CANDIDATE_LABEL_PATTERN

IDENTIFIER_MAX_LENGTH = 256
Identifier = Annotated[
    str,
    Field(min_length=1, max_length=IDENTIFIER_MAX_LENGTH, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"),
]
CandidateLabel = Annotated[str, Field(pattern=CANDIDATE_LABEL_PATTERN)]
Sha256Digest = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
BRIDGE_AGENT_ENV_JSON_ENV = "EXPERIMENTER_HARBOR_BRIDGE_AGENT_ENV_JSON"


class StrictModel(BaseModel):
    """Base model that rejects authority hidden in unknown request fields."""

    model_config = ConfigDict(extra="forbid")


class RunProfile(StrictModel):
    """Host-owned Harbor resource and timeout policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attempts: int
    concurrency: int
    retry: RetryConfig
    quiet: bool
    force_build: bool = Field(default=True, strict=True)
    agent_timeout_multiplier: float
    verifier_timeout_multiplier: float
    setup_timeout_multiplier: float
    build_timeout_multiplier: float
    trace_format: Literal["otlp"] = "otlp"
    artifacts: tuple[str, ...] = ()
    allowed_hosts: tuple[str, ...] = ()


class BridgeRuntimeConfig(StrictModel):
    """Non-secret, host-owned configuration for one Harbor bridge process.

    The launcher writes this configuration beside the bridge's job storage and
    passes only its path to the bridge process. Credentials remain in the host
    process environment and are deliberately excluded from this file.
    """

    host: str = Field(
        default="0.0.0.0",
        min_length=1,
        max_length=255,
        description="Interface on which the bridge listens.",
    )
    port: int = Field(default=8000, ge=1, le=65535, description="TCP port on which the bridge listens.")
    storage_root: Path = Field(
        default=Path("/tmp/harbor-bridge"), description="Host directory that owns bridge job data."
    )
    catalog_root: Path = Field(
        default=Path("/tmp/harbor-bridge/catalog"),
        description="Host directory containing trusted task envelopes.",
    )
    standard_attempts: int = Field(
        default=3, ge=1, strict=True, description="Host-selected attempts for a standard Harbor evaluation."
    )
    standard_concurrency: int = Field(
        default=os.cpu_count() or 4,
        ge=1,
        description="Parallel trials for a standard Harbor evaluation.",
    )
    standard_retry: RetryConfig = Field(
        default_factory=default_standard_retry,
        description="Harbor retry policy for a standard evaluation.",
    )
    standard_quiet: bool = Field(default=False, strict=True, description="Suppress Harbor trial progress output.")
    standard_force_build: bool = Field(default=True, strict=True, description="Rebuild task images from source.")
    standard_agent_timeout_multiplier: float = Field(
        default=1.0, gt=0.0, description="Agent timeout multiplier for a standard evaluation."
    )
    standard_setup_timeout_multiplier: float = Field(
        default=1.0, gt=0.0, description="Agent setup timeout multiplier for a standard evaluation."
    )
    standard_build_timeout_multiplier: float = Field(
        default=1.0, gt=0.0, description="Environment build timeout multiplier for a standard evaluation."
    )
    standard_trace_format: Literal["otlp"] = Field(
        default="otlp", description="Trace format used to parse a standard evaluation."
    )
    standard_artifacts: list[str] = Field(
        default_factory=list, description="Additional agent artifacts collected for a standard evaluation."
    )
    max_concurrent_evaluations: int = Field(
        default=3,
        ge=1,
        le=8,
        description=(
            "Maximum Harbor evaluations running at once; additional accepted jobs wait in the bridge "
            "queue. Set it to 1 to serialize a candidate cohort when the AUT endpoint cannot serve "
            "several evaluations' worth of concurrent trials without queueing."
        ),
    )
    setup_cache: Path | None = Field(
        default=None,
        description="Optional host directory whose uv cache and managed Python install are shared by trials.",
    )
    baseline_reuse_root: Path | None = Field(default=None, description="Host-owned agent-0 evaluation snapshots.")
    max_concurrent_agent_setups: int | None = Field(
        default=None,
        ge=1,
        description="Maximum concurrent candidate-agent installs; omit to leave setup concurrency unbounded.",
    )
    standard_verifier_timeout_multiplier: float = Field(
        default=1.0,
        gt=0.0,
        le=20.0,
        description=(
            "Verifier-phase timeout multiplier for a standard Harbor evaluation. Scales each task's own "
            "verifier.timeout_sec. Raise it for benchmarks whose verifier cost grows with trajectory size, "
            "such as GAIA2's pairwise LLM judge, where the task default truncates verification and the trial "
            "is lost with no reward."
        ),
    )
    log_level: Literal["critical", "error", "warning", "info", "debug", "trace"] = Field(
        default="info",
        description="Minimum level emitted by Uvicorn and bridge lifecycle logging.",
    )
    access_log: bool = Field(default=True, strict=True, description="Whether Uvicorn logs every HTTP request.")
    allowed_hosts: list[str] = Field(
        default_factory=list,
        description="Host-approved additions to the Harbor task-agent allowlist for this bridge run.",
    )
    max_concurrent_dependency_sessions: int = Field(
        default_factory=lambda: os.cpu_count() or 4,
        ge=1,
        description="Running dependency-session limit.",
    )
    dependency_capacity_wait_timeout_sec: float = Field(
        default=30.0,
        gt=0,
        description="Maximum wait for dependency-session capacity before rejecting the request.",
    )

    @field_validator("standard_retry", mode="before")
    @classmethod
    def merge_standard_retry_defaults(cls, value: object) -> object:
        if isinstance(value, dict):
            return standard_retry_from_config(cast(dict[str, object], value))
        return value


class EnvelopeTask(StrictModel):
    """One immutable task selected from the trusted host catalog."""

    task_id: Identifier


class EvaluationEnvelope(StrictModel):
    """Content-addressed task envelope selected by a request."""

    id: Identifier
    digest: Sha256Digest
    tasks: list[EnvelopeTask] = Field(min_length=1, max_length=1024)

    @field_validator("tasks")
    @classmethod
    def unique_task_ids(cls, value: list[EnvelopeTask]) -> list[EnvelopeTask]:
        """Reject ambiguous output directories."""
        task_ids = [task.task_id for task in value]
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("envelope tasks must have unique task_id values")
        return value


class ArchiveReference(StrictModel):
    """Content digest for one multipart gzip-tar archive.

    The sender computes this digest over the source directory tree, not over
    gzip bytes. The receiving side safely extracts the archive and recomputes
    the same tree digest before accepting the candidate or result
    artifact tree.
    """

    digest: Sha256Digest


class EvaluationSubmission(StrictModel):
    """Only caller-controlled data accepted for a Harbor evaluation."""

    schema_version: Literal[1] = 1
    request_id: Identifier
    candidate_label: CandidateLabel
    envelope: EvaluationEnvelope
    candidate: ArchiveReference
    run_profile: Literal["smoke", "standard"] = "standard"


class EvaluationState(StrEnum):
    """Lifecycle exposed to the sandbox."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EvaluationAccepted(StrictModel):
    """Submission acknowledgement."""

    job_id: Identifier
    state: Literal[EvaluationState.PENDING] = EvaluationState.PENDING


class EvaluationStatus(StrictModel):
    """Small polling response with sanitized failures."""

    job_id: Identifier
    state: EvaluationState
    result: EvaluationResult | None = None
    error: str | None = Field(default=None, max_length=2048)

    @model_validator(mode="after")
    def validate_terminal_payload(self) -> EvaluationStatus:
        """Keep result and error fields consistent with state."""
        if self.state == EvaluationState.COMPLETED and self.result is None:
            raise ValueError("completed evaluation status requires result")
        if self.state != EvaluationState.COMPLETED and self.result is not None:
            raise ValueError("only completed evaluation status may include result")
        if self.state == EvaluationState.FAILED and not self.error:
            raise ValueError("failed evaluation status requires error")
        if self.state != EvaluationState.FAILED and self.error is not None:
            raise ValueError("only failed evaluation status may include error")
        return self


class DependencyStartRequest(StrictModel):
    """Start one trusted task environment for dependency analysis."""

    schema_version: Literal[1] = 1
    request_id: Identifier
    envelope_id: Identifier
    envelope_digest: Sha256Digest
    task_id: Identifier
    candidate_label: CandidateLabel | None = None
    candidate: ArchiveReference | None = None

    @model_validator(mode="after")
    def validate_candidate_snapshot(self) -> DependencyStartRequest:
        """Require candidate identity and archive metadata together."""
        if (self.candidate_label is None) != (self.candidate is None):
            raise ValueError("candidate_label and candidate must be provided together")
        return self


class DependencySession(StrictModel):
    """Opaque capability for one bridge-owned task environment."""

    session_id: Identifier
    capability_token: str = Field(min_length=32, max_length=256)


class DependencyExecRequest(StrictModel):
    """A bounded command inside an existing bridge-owned environment."""

    command: str = Field(min_length=1, max_length=65_536)
    stdin: str | None = Field(default=None, max_length=1_048_576)
    timeout_sec: int = Field(default=30, ge=1, le=3600)


class DependencyExecResponse(StrictModel):
    """Capped command output."""

    stdout: str = Field(default="", max_length=30_064)
    stderr: str = Field(default="", max_length=30_064)
    returncode: int
