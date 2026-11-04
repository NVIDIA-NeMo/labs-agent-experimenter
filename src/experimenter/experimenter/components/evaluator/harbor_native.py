# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct Harbor evaluator orchestration."""

import asyncio
import hashlib
import importlib.machinery
import os
import re
import shutil
import sys
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from types import ModuleType
from typing import Literal, cast
from uuid import UUID

from harbor.job import DatasetConfig, Job, JobConfig
from harbor.models.job.config import AgentConfig, ArtifactConfig, RetryConfig, VerifierConfig
from harbor.models.trial.config import EnvironmentConfig, ServiceVolumeConfig
from harbor.trial.hooks import TrialHookEvent
from pydantic import Field, field_validator

from experimenter.entities import Dataset, DependencyRuntime, DependencyRuntimeError, Task, TrialResult
from experimenter.experimenter import roles
from experimenter.experimenter.components.evaluator.base import (
    EvaluatorConfig,
    EvaluatorType,
)
from experimenter.experimenter.components.evaluator.entrypoint import (
    DEFAULT_AGENT_IMPORT_PATH,
    split_import_path,
)
from experimenter.experimenter.components.evaluator.harbor import (
    DEFAULT_TRACE_ARTIFACT_SOURCE,
    HarborDataset,
    resolve_harbor_run_inputs,
    trials_from_job_dir,
)
from experimenter.harbor_retry import default_harbor_retry, harbor_retry_from_config

_TRACE_ARTIFACT_DESTINATION = "traces"
_AGENT_IMPORT_ROOT = "_experimenter_eval_agents"
_IDENTIFIER_RE = re.compile(r"\W+")
_SETUP_CACHE_SEED_ENV = "EXPERIMENTER_SETUP_CACHE_SEED"
_SETUP_CACHE_ROOT = "/installed-agent/setup-cache"
_AGENT_SETUP_SEMAPHORES: dict[tuple[asyncio.AbstractEventLoop, int], asyncio.Semaphore] = {}
_AGENT_SETUP_PERMITS: dict[UUID, asyncio.Semaphore] = {}


def _setup_cache_mounts(cache_root: Path, *, read_only: bool) -> list[ServiceVolumeConfig]:
    uv_cache = cache_root / "uv-cache"
    python_install = cache_root / "python"
    uv_cache.mkdir(parents=True, exist_ok=True)
    python_install.mkdir(parents=True, exist_ok=True)
    target_root = _SETUP_CACHE_ROOT if read_only else "/installed-agent"
    mounts: list[ServiceVolumeConfig] = [
        {"type": "bind", "source": str(uv_cache), "target": f"{target_root}/uv-cache"},
        {"type": "bind", "source": str(python_install), "target": f"{target_root}/python"},
    ]
    if read_only:
        for mount in mounts:
            mount["read_only"] = True
    return mounts


def _agent_setup_semaphore(limit: int) -> asyncio.Semaphore:
    key = (asyncio.get_running_loop(), limit)
    return _AGENT_SETUP_SEMAPHORES.setdefault(key, asyncio.Semaphore(limit))


def _limit_agent_setups(job: Job, limit: int | None) -> None:
    """Acquire setup capacity before Harbor starts its timed setup phase."""
    if limit is None:
        return

    async def acquire(event: TrialHookEvent) -> None:
        semaphore = _agent_setup_semaphore(limit)
        await semaphore.acquire()
        _AGENT_SETUP_PERMITS[event.trial_id] = semaphore

    async def release(event: TrialHookEvent) -> None:
        semaphore = _AGENT_SETUP_PERMITS.pop(event.trial_id, None)
        if semaphore is not None:
            semaphore.release()

    job.on_environment_started(acquire)
    job.on_agent_started(release)
    job.on_trial_cancelled(release)
    job.on_trial_ended(release)


def _safe_identifier(value: str) -> str:
    identifier = _IDENTIFIER_RE.sub("_", value).strip("_")
    if not identifier:
        identifier = "path"
    if not identifier[0].isalpha() and identifier[0] != "_":
        identifier = f"_{identifier}"
    return identifier


def _agent_import_package(agent_path: Path) -> str:
    path_parts = [_safe_identifier(part) for part in agent_path.parts if part not in {"", agent_path.anchor}]
    tail = path_parts[-6:] or ["agent"]
    digest = hashlib.sha256(str(agent_path).encode("utf-8")).hexdigest()[:12]
    tail[-1] = f"{tail[-1]}_{digest}"
    return ".".join([_AGENT_IMPORT_ROOT, *tail])


def _ensure_package(name: str, search_path: Path | None = None) -> None:
    parts = name.split(".")
    for idx in range(1, len(parts) + 1):
        package_name = ".".join(parts[:idx])
        package = sys.modules.get(package_name)
        if package is None:
            package = ModuleType(package_name)
            package.__package__ = package_name
            package.__spec__ = importlib.machinery.ModuleSpec(package_name, loader=None, is_package=True)
            package.__path__ = []  # type: ignore[attr-defined]
            sys.modules[package_name] = package
            if idx > 1:
                parent_name = ".".join(parts[: idx - 1])
                setattr(sys.modules[parent_name], parts[idx - 1], package)
        if search_path is not None and idx == len(parts):
            package.__path__ = [str(search_path)]  # type: ignore[attr-defined]


def _scoped_import_path(agent_path: Path, import_path: str) -> tuple[str, str]:
    module_name, attribute = split_import_path(import_path)

    package_name = _agent_import_package(agent_path)
    _ensure_package(package_name, search_path=agent_path)
    scoped = f"{package_name}.{module_name}"
    return f"{scoped}:{attribute}", package_name


def _cleanup_scoped_imports(package_name: str) -> None:
    package = sys.modules.get(package_name)
    for module_name in list(sys.modules):
        if module_name == package_name or module_name.startswith(f"{package_name}."):
            sys.modules.pop(module_name, None)
    parent_name, _, child_name = package_name.rpartition(".")
    parent = sys.modules.get(parent_name)
    if parent is not None and getattr(parent, child_name, None) is package:
        delattr(parent, child_name)
    parts = package_name.split(".")
    for idx in range(len(parts) - 1, 0, -1):
        module_name = ".".join(parts[:idx])
        if any(name.startswith(f"{module_name}.") for name in tuple(sys.modules)):
            break
        package = sys.modules.pop(module_name, None)
        parent_name, _, child_name = module_name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None and getattr(parent, child_name, None) is package:
            delattr(parent, child_name)


def _validated_job_dir(jobs_dir: Path, job_name: str) -> Path:
    """Resolve ``jobs_dir / job_name`` and require it stay under ``jobs_dir``."""
    resolved_jobs_dir = jobs_dir.resolve()
    candidate = (jobs_dir / job_name).resolve()
    if candidate == resolved_jobs_dir or not candidate.is_relative_to(resolved_jobs_dir):
        raise ValueError(
            f"Resolved job directory {candidate} is not a strict descendant of "
            f"{resolved_jobs_dir} (job_name={job_name!r})"
        )
    return candidate


def _with_trace_artifact(artifacts: Sequence[str | ArtifactConfig], trace_source: str) -> list[str | ArtifactConfig]:
    for artifact in artifacts:
        if isinstance(artifact, ArtifactConfig):
            if artifact.source == trace_source or artifact.destination == _TRACE_ARTIFACT_DESTINATION:
                return list(artifacts)
        elif isinstance(artifact, str) and artifact in {trace_source, _TRACE_ARTIFACT_DESTINATION}:
            return list(artifacts)

    trace_artifact = ArtifactConfig(source=trace_source, destination=_TRACE_ARTIFACT_DESTINATION)
    return [trace_artifact, *artifacts]


class HarborEvaluatorConfig(EvaluatorConfig):
    """Configuration for direct Harbor evaluation."""

    job_name: str | None = Field(
        default=None, description="Name of the job to run. If not provided, a default name will be generated."
    )
    jobs_dir: Path = Field(
        default=Path("eval-and-optimize") / "results",
        description="Directory to store job results, resolved relative to the experiment directory.",
    )
    n_attempts: int = Field(default=1)
    n_concurrent_trials: int = Field(default=os.cpu_count() or 4)
    quiet: bool = Field(default=False)
    force_build: bool = Field(
        default=True, strict=True, description="Rebuild task images; set false to use declared prebuilt images."
    )
    verifier_timeout_multiplier: float | None = Field(default=1.0)
    agent_timeout_multiplier: float | None = Field(default=1.0)
    agent_setup_timeout_multiplier: float | None = Field(default=1.0)
    environment_build_timeout_multiplier: float | None = Field(default=1.0)
    artifacts: list[str] = Field(default=[])
    retry: RetryConfig = Field(default_factory=default_harbor_retry)

    import_path: str = Field(default=DEFAULT_AGENT_IMPORT_PATH)
    scope_import_path: bool = Field(
        default=True,
        description="Scope a candidate-owned import path under the candidate directory.",
    )
    agent_model_name: str | None = Field(default=None)
    trace_dir: str = Field(
        default=DEFAULT_TRACE_ARTIFACT_SOURCE,
        description=(
            "Task-container path of agent traces, collected into the trial's 'traces' artifact directory "
            "and published to both the agent under test and each verifier as the TRACE_DIR environment "
            "variable. Setting TRACE_DIR in 'agent_env' does not override it: the collected path and the "
            "written path must agree."
        ),
    )
    trace_format: Literal["otlp"] = Field(
        default="otlp",
        description=("Agent trace format. OTLP JSONL and NOOA journal JSONL are supported."),
    )
    allowed_hosts: list[str] = Field(
        default_factory=list,
        description=(
            "Run-specific hosts Harbor adds to the task agent allowlist. "
            "The task must already use a non-public agent network mode."
        ),
    )
    agent_env: dict[str, str] = Field(
        default_factory=dict,
        description="Explicit non-secret environment variables supplied to the agent process.",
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

    @field_validator("retry", mode="before")
    @classmethod
    def merge_retry_defaults(cls, value: object) -> object:
        if isinstance(value, dict):
            return harbor_retry_from_config(cast(dict[str, object], value))
        return value


class HarborNativeOutcomeEvaluator(roles.OutcomeEvaluator):
    """Run Harbor evaluations directly and return parsed reward payloads."""

    name = "harbor-native"
    dataset_type = HarborDataset
    config_type = HarborEvaluatorConfig

    evaluator_type: EvaluatorType = "harbor-native"

    def __init__(self, options: HarborEvaluatorConfig | None = None, experiment_dir: Path | None = None) -> None:
        super().__init__(options or HarborEvaluatorConfig(), experiment_dir=experiment_dir)

    def dependency_context(
        self,
        dataset: Dataset,
        task: Task,
        *,
        candidate: Path | None = None,
    ) -> AbstractAsyncContextManager[DependencyRuntime | None]:
        """Start the Harbor environment required to inspect one task."""
        if not isinstance(dataset, HarborDataset):
            raise DependencyRuntimeError("Harbor native evaluator requires a Harbor dataset")
        runtime = HarborDataset.dependency_runtime(task)
        runtime = runtime.model_copy(
            update={
                "candidate_path": candidate,
                "candidate_label": candidate.name if candidate is not None else None,
                "allowed_hosts": tuple(self.options.allowed_hosts),
                "agent_env": dict(self.options.agent_env),
                "force_build": self.options.force_build if candidate is not None else runtime.force_build,
            },
        )
        return runtime.context()

    async def _run(self, agent: Path, dataset: Dataset, options: EvaluatorConfig) -> Sequence[TrialResult]:
        # Widened from HarborEvaluatorConfig to match the base class contract:
        # Evaluator.run() passes an EvaluatorConfig instance through unchanged, so
        # narrowing here would be an unsound override. The guard is defensive only —
        # both the factory and the loop build this config via type(self.options).
        if not isinstance(options, HarborEvaluatorConfig):
            raise TypeError("Options must be a HarborEvaluatorConfig")

        inputs = await resolve_harbor_run_inputs(agent, dataset, options, self.experiment_dir)
        harbor_dataset = inputs.dataset
        dataset_path = inputs.dataset_path
        agent_path = inputs.agent_path
        options_dict = options.model_dump()
        force_build: bool = options_dict.pop("force_build")
        options_dict["jobs_dir"] = inputs.jobs_dir
        options_dict["job_name"] = inputs.job_name
        import_path: str = options_dict.pop("import_path")
        scope_import_path: bool = options_dict.pop("scope_import_path")
        agent_model_name: str | None = options_dict.pop("agent_model_name")
        trace_dir: str = options_dict.pop("trace_dir", DEFAULT_TRACE_ARTIFACT_SOURCE)
        options_dict.pop("trace_format", "otlp")
        allowed_hosts: list[str] = options_dict.pop("allowed_hosts")
        agent_env: dict[str, str] = options_dict.pop("agent_env")
        # The agent under test learns its trace directory the same way the verifier
        # does. Without this every wrapper has to hardcode a literal that the
        # evaluator is free to override, which is exactly how a run ends up
        # collecting an empty trace artifact and scoring without trace evidence.
        agent_env = {**agent_env, "TRACE_DIR": trace_dir}
        setup_cache: Path | None = options_dict.pop("setup_cache")
        max_concurrent_agent_setups: int | None = options_dict.pop("max_concurrent_agent_setups")
        options_dict["artifacts"] = _with_trace_artifact(options_dict.get("artifacts") or [], trace_dir)
        # Nothing else tells a verifier where the traces are.
        options_dict["verifier"] = VerifierConfig(env={"TRACE_DIR": trace_dir})
        force_rerun: bool = options_dict.pop("force_rerun", False)

        if scope_import_path:
            resolved_import_path, scoped_package = _scoped_import_path(agent_path, import_path)
        else:
            resolved_import_path, scoped_package = import_path, None
        datasets_config = [DatasetConfig(path=dataset_path, task_names=[task.id for task in harbor_dataset.tasks])]
        # Harbor's default is currently delete=True. Keep it explicit at this
        # bridge boundary: each task may start a Docker Compose project, and
        # its containers, orphan services, local images, and volumes must be
        # removed even when a trial fails or the parent job is cancelled.
        setup_cache_root: Path | None = None
        if setup_cache is not None:
            setup_cache_root = setup_cache.expanduser().resolve()
        evaluated_agent_env = dict(agent_env)
        if setup_cache_root is not None:
            evaluated_agent_env[_SETUP_CACHE_SEED_ENV] = "1"
        agents_config = [
            AgentConfig(
                import_path=resolved_import_path,
                model_name=agent_model_name,
                extra_allowed_hosts=allowed_hosts,
                env=evaluated_agent_env,
            )
        ]
        job_config = JobConfig(
            **options_dict,
            agents=agents_config,
            datasets=datasets_config,
            environment=EnvironmentConfig(
                delete=True,
                force_build=force_build,
                mounts=(
                    _setup_cache_mounts(setup_cache_root, read_only=True) if setup_cache_root is not None else None
                ),
            ),
        )
        if force_rerun:
            job_dir = _validated_job_dir(job_config.jobs_dir, job_config.job_name)
            if job_dir.exists():
                shutil.rmtree(job_dir)

        try:
            if setup_cache_root is not None:
                warmup_config = job_config.model_copy(
                    update={
                        "job_name": f"{job_config.job_name}-setup-cache",
                        "n_attempts": 1,
                        "n_concurrent_trials": 1,
                        "install_only": True,
                        "artifacts": [],
                        "agents": [
                            AgentConfig(
                                import_path=resolved_import_path,
                                model_name=agent_model_name,
                                extra_allowed_hosts=allowed_hosts,
                                env=agent_env,
                            )
                        ],
                        "datasets": [DatasetConfig(path=dataset_path, task_names=[harbor_dataset.tasks[0].id])],
                        "environment": EnvironmentConfig(
                            delete=True,
                            force_build=force_build,
                            mounts=_setup_cache_mounts(setup_cache_root, read_only=False),
                        ),
                    }
                )
                if force_rerun:
                    warmup_dir = _validated_job_dir(warmup_config.jobs_dir, warmup_config.job_name)
                    if warmup_dir.exists():
                        shutil.rmtree(warmup_dir)
                warmup = await Job.create(warmup_config)
                _limit_agent_setups(warmup, max_concurrent_agent_setups)
                warmup_result = await warmup.run()
                if warmup_result.stats.n_errored_trials:
                    raise RuntimeError("Harbor setup-cache warm-up failed")
            job = await Job.create(job_config)
            _limit_agent_setups(job, max_concurrent_agent_setups)
            await job.run()
        finally:
            if scoped_package is not None:
                _cleanup_scoped_imports(scoped_package)

        trials = await self._trials_from_dir(job.job_dir, harbor_dataset.tasks)
        return trials

    async def _trials_from_dir(
        self,
        job_dir: Path,
        tasks: Sequence[Task],
    ) -> Sequence[TrialResult]:
        return trials_from_job_dir(job_dir, tasks)
