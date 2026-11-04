# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned benchmark and baseline registry contracts."""

from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Registry model that rejects misspelled or obsolete keys."""

    model_config = ConfigDict(extra="forbid")


class RequiredImage(StrictModel):
    """A local image built from the pinned benchmark-registry checkout.

    Entries are built in declaration order so one image may depend on an earlier one.
    """

    image: str
    dockerfile: str
    context: str

    @model_validator(mode="after")
    def validate_paths(self) -> Self:
        for field in ("dockerfile", "context"):
            value = getattr(self, field)
            path = Path(value)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"{field} must be registry-relative and may not contain '..'")
        return self


class BenchmarkSpec(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    version: str
    description: str
    dataset: str
    baselines: list[str] = Field(min_length=1)
    # Optional: registries written before this field simply omit it, and a
    # benchmark whose tasks need no prebuilt local image never sets it.
    required_images: list[RequiredImage] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_baselines(self) -> Self:
        if len(self.baselines) != len(set(self.baselines)):
            raise ValueError("baseline references must be unique")
        return self

    @property
    def reference(self) -> str:
        return f"{self.id}@{self.version}"


class BenchmarkRegistry(StrictModel):
    schema_version: Literal[1]
    default_benchmark: str
    benchmarks: list[BenchmarkSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_registry(self) -> Self:
        references = [benchmark.reference for benchmark in self.benchmarks]
        if len(references) != len(set(references)):
            raise ValueError("benchmark references must be unique")
        ids = [benchmark.id for benchmark in self.benchmarks]
        if len(ids) != len(set(ids)):
            raise ValueError("benchmark IDs must identify exactly one version")
        if self.default_benchmark not in references and self.default_benchmark not in ids:
            raise ValueError(f"default benchmark {self.default_benchmark!r} is not registered")
        return self

    def by_reference(self, value: str) -> BenchmarkSpec:
        matches = [item for item in self.benchmarks if value in {item.id, item.reference}]
        if len(matches) != 1:
            raise ValueError(f"Unknown benchmark {value!r}")
        return matches[0]


class BaselineSource(StrictModel):
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    path: str

    @model_validator(mode="after")
    def validate_path(self) -> Self:
        path = Path(self.path)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("baseline path must be repository-relative and may not contain '..'")
        return self


class LocalBaselineVariant(StrictModel):
    """An alternative agent and specification beside a benchmark's shared tasks."""

    source_path: str = Field(min_length=1)
    agent_spec_path: str = Field(min_length=1)
    framework_skills: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_paths(self) -> Self:
        for value in (self.source_path, self.agent_spec_path):
            path = Path(value)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("local baseline paths must be benchmark-relative without '..'")
        return self


class LocalBaselineMetadata(StrictModel):
    """Optional baseline.yaml metadata shared by every local experiment recipe."""

    framework_skills: list[str] = Field(default_factory=list)
    variants: dict[str, LocalBaselineVariant] = Field(default_factory=dict)


class BaselineSpec(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    version: str
    description: str
    source: BaselineSource
    framework_skills: list[str] = Field(default_factory=list)
    agent_spec: str | None = None
    agent_spec_path: str | None = None

    @model_validator(mode="after")
    def validate_agent_spec(self) -> Self:
        if (self.agent_spec is None) == (self.agent_spec_path is None):
            raise ValueError("exactly one of agent_spec and agent_spec_path must be provided")
        if self.agent_spec_path is not None:
            path = Path(self.agent_spec_path)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("agent_spec_path must be repository-relative and may not contain '..'")
        for value in self.framework_skills:
            path = Path(value)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("framework skill paths must be repository-relative and may not contain '..'")
        return self

    @property
    def reference(self) -> str:
        return f"{self.id}@{self.version}"


class BaselineRegistry(StrictModel):
    schema_version: Literal[1]
    baselines: list[BaselineSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_registry(self) -> Self:
        references = [baseline.reference for baseline in self.baselines]
        if len(references) != len(set(references)):
            raise ValueError("baseline references must be unique")
        return self

    def by_reference(self, value: str) -> BaselineSpec:
        matches = [item for item in self.baselines if value in {item.id, item.reference}]
        if len(matches) != 1:
            raise ValueError(f"Unknown baseline {value!r}")
        return matches[0]


class LoadedRegistries(StrictModel):
    local_dataset: Path | None = None
    root: Path
    harbor_registry_path: Path
    repository: str
    requested_ref: str
    resolved_commit: str
    benchmark_registry: BenchmarkRegistry
    baseline_registry: BaselineRegistry
    registry_digests: dict[str, str]


def load_yaml_model[T: BaseModel](path: Path, model: type[T]) -> T:
    """Load a strict registry model from YAML."""
    payload: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return model.model_validate(payload)
