# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Join profile values with CLI overrides and materialize Harbor datasets.

Effective plans validate configuration before downloads. Local paths retain
their profile or CLI anchor; registry datasets use the versioned download cache.
"""

from __future__ import annotations

import asyncio
import hashlib
import shutil
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ValidationError

from experimenter.config import (
    EvolutionaryOptimizerConfig,
)
from experimenter.entities import DatasetRef
from experimenter.experimenter.components.repository import looks_like_git
from experimenter.profile import AgentProfile, ProfileError, resolve_ethos_path, resolve_profile_path


class ResolveError(ValueError):
    """Experiment inputs could not be resolved from profile + overrides."""


DEFAULT_DATASET_CACHE = Path.home() / ".cache" / "experimenter" / "datasets"
CACHE_LAYOUT_VERSION = "v2"

DownloadFn = Callable[[str, Path, str | None], Awaitable[None]]


async def _harbor_download(name: str, output_dir: Path, registry_url: str | None) -> None:
    """Download a registry dataset via harbor into *output_dir*."""
    if "/" in name.partition("@")[0]:
        from harbor.registry.client.package import PackageDatasetClient  # noqa: PLC0415 - heavy import, CLI hot path

        client = PackageDatasetClient()
    else:
        from harbor.registry.client.factory import RegistryClientFactory  # noqa: PLC0415 - heavy import, CLI hot path

        client = RegistryClientFactory.create(registry_url=registry_url)
    await client.download_dataset(name, output_dir=output_dir, export=True)


DatasetKind = Literal["path", "ref"]


def classify_dataset_value(value: str, base_dir: Path, *, registry_url: str | None = None) -> DatasetKind:
    """Classify a dataset value as a local path or a harbor registry ref.

    Explicit paths (prefixed ``./ ../ / ~``) are always local. When a registry
    URL is configured, every other value is a registry ref, including
    namespaced refs containing ``/``. Without a registry URL, preserve the
    historical heuristic: values containing a path separator or naming an
    existing entry under *base_dir* are local paths.
    """
    if value.startswith(("./", "../", "/", "~")):
        return "path"
    if registry_url is not None:
        return "ref"
    if "/" in value:
        return "path"
    try:
        if (base_dir / value).exists():
            return "path"
    except OSError:  # not representable as a local path (e.g. name too long)
        pass
    return "ref"


def _cache_digest(value: str) -> str:
    """Return a bounded lowercase digest of the exact UTF-8 input bytes."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _dataset_cache_target(value: str, registry_url: str | None, cache: Path) -> Path:
    """Cache layout ``v2/<registry>/name-<digest>/<bare|version-<digest>>``."""
    name, separator, version = value.partition("@")
    registry_slug = hashlib.sha256(registry_url.encode()).hexdigest()[:12] if registry_url else "default"
    name_key = f"name-{_cache_digest(name)}"
    version_key = f"version-{_cache_digest(version)}" if separator else "bare"
    return cache / CACHE_LAYOUT_VERSION / registry_slug / name_key / version_key


async def resolve_dataset(
    value: str,
    profile_dir: Path,
    *,
    registry_url: str | None = None,
    cache_dir: Path | None = None,
    download: DownloadFn | None = None,
) -> str:
    """Resolve a dataset value to a local directory path (str).

    Local paths resolve against *profile_dir* and must exist. Registry refs
    (``name[@version]``) download to the cache directory on first use.
    """
    if classify_dataset_value(value, profile_dir, registry_url=registry_url) == "path":
        try:
            path = resolve_profile_path(value, profile_dir)
        except (ProfileError, RuntimeError) as exc:  # expanduser: ~user or unset HOME
            raise ResolveError(f"Dataset path {value!r} could not be resolved: {exc}") from None
        if not path.exists():
            raise ResolveError(f"Dataset path {value!r} does not exist (resolved to {path})")
        if not path.is_dir():
            raise ResolveError(f"Dataset path {value!r} is not a directory (resolved to {path})")
        return str(path)
    cache = cache_dir or DEFAULT_DATASET_CACHE
    target = _dataset_cache_target(value, registry_url, cache)
    if target.exists() and not target.is_dir():
        raise ResolveError(f"Dataset cache target for {value!r} is not a directory: {target}")
    if not target.exists():
        downloader = download or _harbor_download
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.{uuid.uuid4().hex}.partial")
        try:
            try:
                await downloader(value, partial, registry_url)
            except ResolveError:
                raise
            except Exception as exc:
                raise ResolveError(f"Failed to download dataset {value!r}: {exc}") from exc
            if not partial.is_dir():
                raise ResolveError(f"Downloaded dataset {value!r} is not a directory: {partial}")
            try:
                partial.rename(target)  # atomic: cache path appears only on complete download
            except OSError as exc:
                if not target.is_dir():
                    raise ResolveError(f"Failed to publish downloaded dataset {value!r}: {exc}") from exc
        finally:
            if partial.is_symlink() or (partial.exists() and not partial.is_dir()):
                partial.unlink(missing_ok=True)
            elif partial.is_dir():
                shutil.rmtree(partial, ignore_errors=True)
    if not target.is_dir():
        raise ResolveError(f"Dataset cache target for {value!r} is not a directory: {target}")
    return str(target)


_PROFILE_SKELETON = """\
agent: <agent-name>
datasets:
  train: ./path/to/train       # local path or harbor registry ref
  validation: ./path/to/val
  allowed_hosts: []            # strict AUT allowlist; the task agent must be allowlisted
"""


class EffectiveExperimentPlan(BaseModel):
    """Pure effective values shared by Experiment and Doctor before downloads."""

    agent: str | None
    ethos: str | None
    train_dataset: str
    validation_dataset: str
    train_anchor: Path
    validation_anchor: Path
    registry_url: str | None
    config: EvolutionaryOptimizerConfig
    framework_skills_dirs: list[Path]


class ResolvedExperimentInputs(BaseModel):
    """Everything ``run_experimenter`` needs after materialization."""

    agent: str | None
    ethos: str | None
    train_dataset: DatasetRef
    validation_dataset: DatasetRef
    config: EvolutionaryOptimizerConfig
    framework_skills_dirs: list[Path]


def _read_ethos_path(ethos: Path) -> str:
    try:
        ethos.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ResolveError(f"Could not read ethos {ethos}: {exc}") from None
    return str(ethos)


def build_effective_experiment_plan(
    *,
    profile: AgentProfile | None,
    agent: str | None = None,
    ethos: str | None = None,
    train_dataset: str | None = None,
    validation_dataset: str | None = None,
    config_payload: Any | None = None,
    framework_skills: list[Path] | None = None,
) -> EffectiveExperimentPlan:
    """Build and validate the import-safe effective Experiment plan."""
    missing: list[str] = []
    profile_dir = profile.profile_dir if profile else Path.cwd()
    cwd = Path.cwd()
    train = train_dataset or (profile.datasets.train if profile else None)
    validation = validation_dataset or (profile.datasets.validation if profile else None)
    train_anchor = cwd if train_dataset else profile_dir
    validation_anchor = cwd if validation_dataset else profile_dir

    resolved_agent = agent
    if resolved_agent is not None and not looks_like_git(resolved_agent):
        resolved_agent = str(resolve_profile_path(resolved_agent, cwd))
    if resolved_agent is None and profile is not None:
        source = profile.agent_source
        resolved_agent = source if looks_like_git(source) else str(resolve_profile_path(source, profile_dir))

    if train is None:
        missing.append("--train-dataset")
    if validation is None:
        missing.append("--validation-dataset")
    if resolved_agent is None:
        missing.append("--agent")
    if missing:
        raise ResolveError(
            "Missing required inputs: " + ", ".join(missing) + ". Provide flags or add an "
            f"optimizer.yaml to the agent directory:\n{_PROFILE_SKELETON}"
        )
    assert train is not None and validation is not None

    if ethos is not None:
        ethos_path = resolve_profile_path(ethos, cwd)
        if not ethos_path.is_file():
            raise ResolveError(f"Explicit ethos {ethos!r} does not exist (resolved to {ethos_path})")
        resolved_ethos = _read_ethos_path(ethos_path)
    elif profile is not None:
        resolved_ethos = pick_ethos(profile)
    else:
        resolved_ethos = None
    skills = (
        list(framework_skills)
        if framework_skills
        else [resolve_profile_path(skill, profile_dir) for skill in (profile.framework_skills if profile else [])]
    )
    config = _resolve_config(config_payload, profile)
    if profile is not None:
        config = config.model_copy(deep=True)
        config.outcome_evaluator_config["allowed_hosts"] = list(profile.datasets.allowed_hosts)
    return EffectiveExperimentPlan(
        agent=resolved_agent,
        ethos=resolved_ethos,
        train_dataset=train,
        validation_dataset=validation,
        train_anchor=train_anchor,
        validation_anchor=validation_anchor,
        registry_url=profile.datasets.registry_url if profile else None,
        config=config,
        framework_skills_dirs=skills,
    )


async def resolve_experiment_inputs(
    *,
    profile: AgentProfile | None,
    scratch_dir: Path,
    agent: str | None = None,
    ethos: str | None = None,
    train_dataset: str | None = None,
    validation_dataset: str | None = None,
    config_payload: Any | None = None,
    framework_skills: list[Path] | None = None,
    download: DownloadFn | None = None,
    cache_dir: Path | None = None,
    plan: EffectiveExperimentPlan | None = None,
) -> ResolvedExperimentInputs:
    """Join CLI overrides with profile values (flag > profile > default)."""
    if plan is None:
        plan = build_effective_experiment_plan(
            profile=profile,
            agent=agent,
            ethos=ethos,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            config_payload=config_payload,
            framework_skills=framework_skills,
        )
    if plan.train_dataset == plan.validation_dataset and plan.train_anchor == plan.validation_anchor:
        # Same ref for both: resolve once — two concurrent downloads would race
        # on the same cache .partial directory.
        train_uri = validation_uri = await resolve_dataset(
            plan.train_dataset,
            plan.train_anchor,
            registry_url=plan.registry_url,
            cache_dir=cache_dir,
            download=download,
        )
    else:
        train_uri, validation_uri = await asyncio.gather(
            resolve_dataset(
                plan.train_dataset,
                plan.train_anchor,
                registry_url=plan.registry_url,
                cache_dir=cache_dir,
                download=download,
            ),
            resolve_dataset(
                plan.validation_dataset,
                plan.validation_anchor,
                registry_url=plan.registry_url,
                cache_dir=cache_dir,
                download=download,
            ),
        )
    return ResolvedExperimentInputs(
        agent=plan.agent,
        ethos=plan.ethos,
        train_dataset=DatasetRef(uri=train_uri, metadata={"id": "train"}),
        validation_dataset=DatasetRef(uri=validation_uri, metadata={"id": "validation"}),
        config=plan.config,
        framework_skills_dirs=plan.framework_skills_dirs,
    )


def pick_ethos(profile: AgentProfile) -> str | None:
    """Resolve and read-check the configured or conventional Ethos."""
    try:
        ethos = resolve_ethos_path(profile.profile_dir, profile.ethos)
    except ProfileError as exc:
        raise ResolveError(str(exc)) from None
    return _read_ethos_path(ethos) if ethos is not None else None


def _resolve_config(config_payload: Any | None, profile: AgentProfile | None) -> EvolutionaryOptimizerConfig:
    """Validate flag > profile-inline > profile-path > default config."""

    def validate(payload: Any, source: str) -> EvolutionaryOptimizerConfig:
        if not isinstance(payload, dict):
            raise ResolveError(f"Experiment config from {source} must be a YAML mapping, got {type(payload).__name__}")
        try:
            return EvolutionaryOptimizerConfig.model_validate(payload)
        except ValidationError as exc:
            raise ResolveError(f"Invalid experiment config from {source}: {exc}") from None

    if config_payload is not None:
        return validate(config_payload, "--config")
    if profile is None or profile.experiment_config is None:
        return EvolutionaryOptimizerConfig()
    if isinstance(profile.experiment_config, dict):
        return validate(profile.experiment_config, "profile experiment_config")
    config_path = resolve_profile_path(profile.experiment_config, profile.profile_dir)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ResolveError(f"Could not read experiment_config {config_path}: {exc}") from None
    return validate(payload, str(config_path))
