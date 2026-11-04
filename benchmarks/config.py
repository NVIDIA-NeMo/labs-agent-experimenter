# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable, result-affecting inputs for one benchmark invocation."""

import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Self
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from benchmarks.settings import cache_root
from experimenter.codex.config import CodexRunConfig
from experimenter.codex.loop import LoopSettingsError, loop_settings
from experimenter.coding_agent.config import CodingAgentConfig
from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.env_references import resolve_env_references
from experimenter.harbor_bridge.contracts import BridgeRuntimeConfig
from experimenter.model_clients import ConfiguredModelRefs, ModelConnection, ModelRole
from experimenter.openshell.launcher import BRIDGE_MAX_EVALUATIONS_ENV

_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")


class TaskSelection(BaseModel):
    """Explicit task selections for the three benchmark splits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    train: list[str]
    validation: list[str]
    test: list[str]
    allow_task_overlap: bool = Field(
        default=False,
        description="Explicitly allow train and validation to share task IDs; test must remain held out.",
    )

    @model_validator(mode="after")
    def validate_task_ids(self) -> Self:
        for role in ("train", "validation", "test"):
            value = getattr(self, role)
            if not value or len(value) != len(set(value)) or any(not task_id for task_id in value):
                raise ValueError(f"{role} task IDs must be unique non-empty strings")
        train_validation_overlap = set(self.train) & set(self.validation)
        if train_validation_overlap and not self.allow_task_overlap:
            raise ValueError("task IDs must not occur in more than one split")
        if (set(self.train) | set(self.validation)) & set(self.test):
            raise ValueError("test task IDs must not occur in train or validation")
        return self


class RunProfile(BaseModel):
    """All evaluator and optimizer settings owned by one run contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1]
    tasks: TaskSelection
    evaluation_attempts: int = Field(gt=0, description="Attempts per task for baseline and held-out test evaluation.")
    evaluation_concurrency: int = Field(gt=0)
    agent_timeout_multiplier: float = Field(default=1.0, gt=0)
    force_build: bool = Field(
        default=True, strict=True, description="Rebuild task images; set false to use declared prebuilt images."
    )
    optimizer: EvolutionaryOptimizerConfig | None = None


class ExperimentConfig(BaseModel):
    """Strict benchmark contract; credentials and output location are excluded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1]
    benchmark_path: Path | None = Field(
        default=None, description="Benchmark folder containing datasets/, agent/, and ETHOS.md."
    )
    experimenter_repository: str = Field(
        description="Git repository containing the pinned Experimenter source revision.",
    )
    experimenter_project_path: str = Field(
        default=".", description="Relative path to the standalone Experimenter project in that repository."
    )
    experimenter_sha: str = Field(description="Immutable 40-character Experimenter source revision.")
    registry_url: str = Field(description="Optimization-datasets Git repository URL or local checkout.")
    registry_sha: str = Field(description="Immutable 40-character registry commit.")
    benchmark_name: str = Field(description="Pinned benchmark ID and version, such as dabstep@2.1.")
    required_benchmark_images: list[str] = Field(
        default_factory=list,
        description="Images that the pinned benchmark registry must declare and build before evaluation.",
    )
    baselines: list[str] = Field(min_length=1, description="Compatible pinned baseline IDs and versions.")
    profile_name: str = Field(
        pattern=r"^[a-z0-9][a-z0-9-]*$", description="Stable output label for this embedded profile."
    )
    profile: RunProfile = Field(
        description="Complete benchmark profile; no profile is loaded from the dataset registry."
    )
    allowed_hosts: list[str] = Field(
        description="Only hosts Harbor may allow for this run; an endpoint URL, such as "
        "${INFERENCE_BASE_URL}, allows its hostname."
    )
    iteration: int = Field(ge=1, description="Iteration to create or resume.")
    cache_dir: Path = Field(
        default_factory=cache_root,
        description="Per-user cache directory, injected outside the portable benchmark contract.",
    )
    improver: Literal["experimenter", "coding-agent", "experimenter-codex"] = "experimenter"
    coding_agent: CodingAgentConfig | None = None
    model_connections: dict[ModelRole, ModelConnection] = Field(default_factory=dict)
    codex: CodexRunConfig | None = Field(
        default=None,
        description="What a Codex run adds to profile.optimizer (`improver: experimenter-codex`), as a profile's codex:.",
    )
    baseline_only: bool
    validate_only: bool
    require_shared_baseline: bool = Field(
        default=False,
        strict=True,
        description="Require --reuse-baseline-from for optimization; baseline-only and validation-only runs are exempt.",
    )
    bridge_max_concurrent_evaluations: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        le=8,
        description="Host bridge evaluation-job limit; never forwarded to task agents. Overrides the host environment.",
    )
    environment: dict[str, str] = Field(description="Explicit non-secret task-agent environment variables.")
    envs_from_host: list[str] = Field(min_length=1, description="Only host environment variables allowed into the run.")

    @field_validator("model_connections", mode="before")
    @classmethod
    def require_explicit_model_clients(cls, value: Any) -> Any:
        if isinstance(value, dict):
            for connection in value.values():
                if isinstance(connection, dict) and "client" not in connection:
                    raise ValueError("client must be explicitly configured for every benchmark model connection")
        return value

    @field_validator("allowed_hosts", mode="before")
    @classmethod
    def allow_endpoint_hosts(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        hosts = []
        for entry in value:
            if isinstance(entry, str) and "://" in entry:
                host = urlsplit(entry).hostname
                if not host:
                    raise ValueError(f"endpoint URL {entry!r} has no hostname")
                entry = host
            hosts.append(entry)
        return hosts

    @field_validator("experimenter_project_path")
    @classmethod
    def require_project_path(cls, value: str) -> str:
        if not value or "\\" in value or value.startswith("/"):
            raise ValueError("must be a relative POSIX project path")
        path = PurePosixPath(value)
        if path.as_posix() != value or any(part in {"..", ".git"} for part in path.parts):
            raise ValueError("must be a normalized project path without traversal or .git components")
        return value

    @field_validator("environment")
    @classmethod
    def require_explicit_environment(cls, values: dict[str, str]) -> dict[str, str]:
        if BRIDGE_MAX_EVALUATIONS_ENV in values:
            raise ValueError("Set bridge_max_concurrent_evaluations at the top level, outside environment")
        for name in values:
            if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", name):
                raise ValueError("keys must be uppercase environment-variable names")
        return values

    @field_validator("envs_from_host")
    @classmethod
    def require_unique_environment_names(cls, values: list[str]) -> list[str]:
        if any(not re.fullmatch(r"[A-Z_][A-Z0-9_]*", value) for value in values):
            raise ValueError("must contain uppercase environment-variable names")
        if len(set(values)) != len(values):
            raise ValueError("must not contain duplicate environment-variable names")
        return values

    @field_validator("required_benchmark_images")
    @classmethod
    def require_unique_image_names(cls, values: list[str]) -> list[str]:
        if any(
            not value or value.strip() != value or any(character.isspace() for character in value) for value in values
        ):
            raise ValueError("must contain non-empty image references without whitespace")
        if len(set(values)) != len(values):
            raise ValueError("must not contain duplicate image references")
        return values

    @field_validator("registry_sha", "experimenter_sha")
    @classmethod
    def require_full_commit(cls, value: str) -> str:
        if not _GIT_SHA.fullmatch(value):
            raise ValueError("must be a 40-character lowercase Git commit SHA")
        return value

    @model_validator(mode="after")
    def validate_mode_contract(self) -> Self:
        credential_refs = {connection.api_key_env for connection in self.model_connections.values()} - {None}
        credential_refs.update(
            value
            for name, value in self.environment.items()
            if name.startswith("EXPERIMENTER_") and name.endswith("_API_KEY_ENV")
        )
        if credential_refs & self.environment.keys():
            raise ValueError("model credentials must come from host environment references")
        if set(self.environment) & set(self.envs_from_host):
            raise ValueError("environment and envs_from_host cannot set the same variable")
        if self.baseline_only or self.validate_only:
            if self.improver != "experimenter":
                raise ValueError("baseline_only and validate_only configs must use improver: experimenter")
            if self.profile.optimizer is not None or self.coding_agent is not None or self.codex is not None:
                raise ValueError(
                    "baseline_only and validate_only configs must omit optimizer; they must also omit coding_agent "
                    "and codex"
                )
        elif self.improver == "experimenter-codex":
            if self.codex is None or self.profile.optimizer is None or self.coding_agent is not None:
                raise ValueError("experimenter-codex runs require optimizer and codex, and must omit coding_agent")
            try:
                loop_settings(self.profile.optimizer)
            except LoopSettingsError as error:
                raise ValueError(f"profile.optimizer: {error}") from None
            if self.codex.codex.provider is None:
                raise ValueError("experimenter-codex benchmark runs are unattended: set codex.codex.provider")
            if self.codex.codex.approval_policy != "never":
                raise ValueError("experimenter-codex benchmark runs need codex.codex.approval_policy: never")
            if self.codex.codex.provider.api_key_env not in self.envs_from_host:
                # Runs see only the contract's host variables; the endpoint key must be one of them.
                raise ValueError(
                    f"envs_from_host must include {self.codex.codex.provider.api_key_env}, "
                    "the key of codex.codex.provider"
                )
            self._validate_optimizer_evaluation(self.profile.optimizer)
        elif self.codex is not None:
            raise ValueError("codex settings require improver: experimenter-codex")
        elif self.improver == "experimenter":
            if self.profile.optimizer is None or self.coding_agent is not None:
                raise ValueError("experimenter runs require optimizer and must omit coding_agent")
            self._validate_optimizer_evaluation(self.profile.optimizer)
        elif self.coding_agent is None or self.profile.optimizer is not None:
            raise ValueError("coding-agent runs require coding_agent, must omit optimizer, and require OpenShell")
        return self

    def _validate_optimizer_evaluation(self, optimizer: EvolutionaryOptimizerConfig) -> None:
        """Both loops evaluate candidates with the optimizer's evaluator settings, within the host bridge's limits."""
        evaluator = optimizer.outcome_evaluator_config
        candidate_attempts = evaluator.get("n_attempts", 1)
        # Apply the host bridge's limits before preflight or submission can
        # report a configuration as runnable and trigger a runtime build.
        bridge_settings = {
            "standard_attempts": candidate_attempts,
            "standard_force_build": evaluator.get("force_build", self.profile.force_build),
        }
        if "n_concurrent_trials" in evaluator:
            bridge_settings["standard_concurrency"] = evaluator["n_concurrent_trials"]
        BridgeRuntimeConfig.model_validate(bridge_settings)

    @model_validator(mode="before")
    @classmethod
    def reject_flat_model_settings(cls, data: Any) -> Any:
        if isinstance(data, dict) and any(
            isinstance(name, str) and name.startswith(("experimenter_default_", "experimenter_fast_")) for name in data
        ):
            raise ValueError(
                "Flat experimenter_default_* and experimenter_fast_* settings are no longer supported. "
                "Use model_connections.default and optional agent-class overrides. "
                "Resume older submissions using their original Experimenter revision."
            )
        return data

    def model_refs(self) -> ConfiguredModelRefs | None:
        if self.baseline_only or self.validate_only or self.improver in {"coding-agent", "experimenter-codex"}:
            if self.model_connections:
                raise ValueError("this run mode must not select Experimenter models or connections")
            return None
        if "default" not in self.model_connections:
            raise ValueError("full runs require model_connections.default")
        return ConfiguredModelRefs(
            default=self.model_connections["default"],
            overrides={role: connection for role, connection in self.model_connections.items() if role != "default"},
        )


def load_experiment_config(path: Path) -> ExperimentConfig:
    """Load a strict YAML mapping and resolve local paths relative to the config."""
    path = path.expanduser().resolve()
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"Cannot read config file {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    # Endpoints are site-specific: the contract references them as ${NAME}, and saved
    # snapshots keep the reference, so each load reads the current environment.
    payload = resolve_env_references(payload, source=str(path))
    payload.setdefault("cache_dir", str(cache_root()))
    if payload.get("benchmark_path") is not None:
        benchmark = (path.parent / Path(payload["benchmark_path"]).expanduser()).resolve()
        payload["benchmark_path"] = str(benchmark)
        repository = subprocess.check_output(
            ["git", "-C", str(benchmark), "rev-parse", "--show-toplevel"], text=True
        ).strip()
        commit = subprocess.check_output(["git", "-C", repository, "rev-parse", "HEAD"], text=True).strip()
        # Local contracts use the released checkout; snapshots retain its exact revision.
        payload.setdefault("experimenter_repository", repository)
        payload.setdefault("experimenter_sha", commit)
        payload.setdefault("registry_url", repository)
        payload.setdefault("registry_sha", commit)
    cache_dir = Path(payload["cache_dir"])
    if not cache_dir.is_absolute():
        payload["cache_dir"] = str(path.parent / cache_dir)
    try:
        config = ExperimentConfig.model_validate(payload)
        config.model_refs()
    except ValidationError as error:
        raise ValueError(f"Invalid benchmark config {path}: {error}") from error
    except ValueError as error:
        raise ValueError(f"Invalid benchmark config {path}: {error}") from error
    if config.validate_only and config.baseline_only:
        raise ValueError("validate_only cannot be combined with baseline_only")
    return config
