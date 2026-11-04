# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministically resolve and copy one run before OpenShell starts."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from experimenter.coding_agent.config import CodingAgentConfig
from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import ExperimentRun
from experimenter.experimenter.agent import resolve_strategy_metadata
from experimenter.experimenter.components.evaluator.remote_harbor import (
    RemoteHarborDatasetBinding,
    RemoteHarborTaskBinding,
)
from experimenter.experimenter.experimenter_backend import load_winner
from experimenter.experimenter.runner import load_run_checkpoint, validate_existing_run
from experimenter.harbor_bridge.envelopes import register_dataset_envelope
from experimenter.materialize import copy_file, materialize_agent, materialize_dataset_selection, safe_copy_directory
from experimenter.model_clients import ConfiguredModelRefs, ModelConnection, configured_model_refs
from experimenter.resolve import (
    ResolvedExperimentInputs,
)

MANIFEST_FILENAME = "run.json"
SANDBOX_MANIFEST_SCHEMA_VERSION = 5


class OpenShellLaunchMetadata(BaseModel):
    """Actual runtime provenance persisted before launching the optimizer."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["openshell"] = "openshell"
    image: str = Field(min_length=1)
    image_id: str | None
    policy_mode: Literal["strict", "docker-desktop"]


def read_openshell_launch_metadata(experiment_dir: Path) -> dict[str, str | None]:
    path = experiment_dir / "openshell-runtime" / "host" / "launch.json"
    metadata = OpenShellLaunchMetadata.model_validate_json(path.read_text(encoding="utf-8"))
    return cast(dict[str, str | None], metadata.model_dump())


def recover_completed_openshell_output(experiment_dir: Path, *, strategy_name: str) -> ExperimentRun | None:
    """Publish a validated completed live snapshot without rerunning the optimizer."""
    root = experiment_dir.expanduser().resolve()
    live = root / "openshell-live"
    try:
        header = json.loads((live / "eval-and-optimize" / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(header, dict) or header.get("status") != "completed":
        return None
    run = load_run_checkpoint(live)
    if run is None or run.status != "completed":
        return None
    if run.strategy != strategy_name:
        raise ValueError(f"Run {run.id!r} uses strategy {run.strategy!r}, not {strategy_name!r}.")
    target = root / "eval-and-optimize"
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Published OpenShell output already exists: {target}")
    if not run.summary:
        raise ValueError("Completed OpenShell checkpoint has no summary")
    read_openshell_launch_metadata(root)
    if run.winner_agent is not None:
        winner = load_winner(live / "eval-and-optimize")
        agents = (live / "eval-and-optimize" / "agents").resolve()
        artifact = (agents / winner.label).resolve()
        if not artifact.is_relative_to(agents) or not artifact.is_dir():
            raise ValueError(f"Completed OpenShell winner artifact is missing or invalid: {winner.label}")
    (live / "eval-and-optimize").rename(target)
    return run


def validate_openshell_checkpoint(
    experiment_dir: Path, *, config: EvolutionaryOptimizerConfig, coding_agent: CodingAgentConfig | None = None
) -> None:
    """Reject invalid published or live checkpoints before host artifact writes."""
    if coding_agent is None:
        strategy_name, supports_resume = resolve_strategy_metadata(config.strategy)
    else:
        strategy_name = "coding-agent-control"
        supports_resume = False
    root = experiment_dir.expanduser().resolve()
    for checkpoint_root in (root, root / "openshell-live"):
        existing = validate_existing_run(
            root=checkpoint_root, strategy_name=strategy_name, supports_resume=supports_resume
        )
        if checkpoint_root == root and existing is not None:
            raise ValueError("Interrupted OpenShell checkpoints must be under openshell-live; use a fresh directory.")


class SandboxRunManifest(BaseModel):
    """Credential-free inputs consumed by the internal sandbox entrypoint."""

    model_config = ConfigDict(extra="forbid")

    # Version 5 carries explicit direct model connections. Validation tasks
    # stay in the host catalog; the sandbox receives only their bridge binding.
    schema_version: Literal[5] = SANDBOX_MANIFEST_SCHEMA_VERSION
    improver: Literal["experimenter", "coding-agent"] = "experimenter"
    coding_agent: CodingAgentConfig | None = None
    agent: str
    ethos: str | None = None
    train_dataset: str
    validation_dataset: str
    config: EvolutionaryOptimizerConfig
    framework_skills_dirs: list[str]
    model_refs: ConfiguredModelRefs | None = None


@dataclass(frozen=True, slots=True)
class PreparedOpenShellRun:
    """Host catalog plus the only directory uploaded into OpenShell."""

    root: Path
    catalog_root: Path
    sandbox_input: Path
    manifest_path: Path
    agent_env: dict[str, str] = field(default_factory=dict)


def validate_model_connection(connection: ModelConnection) -> None:
    """Reject model protocols the OpenShell provider boundary cannot serve."""
    connection.validate()
    if connection.backend_format != "OPENAI_CHAT":
        raise ValueError("OpenShell model providers require an OpenAI-compatible endpoint")
    if urlsplit(connection.endpoint).path.rstrip("/") != "/v1":
        raise ValueError("OpenShell model endpoints must end in /v1")


def _agent_env(config: EvolutionaryOptimizerConfig) -> dict[str, str]:
    """Return the host-only task environment after strict validation."""
    value = config.outcome_evaluator_config.get("agent_env", {})
    if not isinstance(value, dict) or not all(
        isinstance(name, str) and isinstance(item, str) for name, item in value.items()
    ):
        raise ValueError("OpenShell Harbor agent_env must be a mapping of strings")
    return dict(value)


def _sandbox_config(config: EvolutionaryOptimizerConfig) -> EvolutionaryOptimizerConfig:
    """Copy an optimizer config without host-only task credentials."""
    sanitized = config.model_copy(deep=True)
    sanitized.outcome_evaluator_config["agent_env"] = {}
    return sanitized


async def prepare_openshell_run(
    inputs: ResolvedExperimentInputs,
    *,
    experiment_dir: Path,
    coding_agent: CodingAgentConfig | None = None,
    model_refs: ConfiguredModelRefs | None = None,
) -> PreparedOpenShellRun:
    """Create a host-only catalog and credential-free sandbox input snapshot."""
    validate_openshell_checkpoint(experiment_dir, config=inputs.config, coding_agent=coding_agent)
    if coding_agent is None:
        model_refs = model_refs or configured_model_refs()
        for connection in model_refs.connections().values():
            validate_model_connection(connection)
    if inputs.agent is None:
        raise ValueError("Host preparation requires an explicit agent source")
    agent_env = _agent_env(inputs.config)
    root = experiment_dir.expanduser().resolve() / "openshell-runtime"
    if root.exists():
        catalog_root = root / "host" / "catalog"
        sandbox_input = root / "input"
        manifest_path = sandbox_input / MANIFEST_FILENAME
        if root.is_dir() and catalog_root.is_dir() and sandbox_input.is_dir() and manifest_path.is_file():
            try:
                manifest = SandboxRunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"OpenShell runtime manifest is invalid: {manifest_path}") from exc
            expected_improver = "coding-agent" if coding_agent is not None else "experimenter"
            if manifest.improver != expected_improver or manifest.coding_agent != coding_agent:
                raise ValueError(f"OpenShell runtime directory belongs to a different improver: {root}")
            if manifest.config.outcome_evaluator_config.get("agent_env"):
                manifest.config = _sandbox_config(manifest.config)
                manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
            return PreparedOpenShellRun(
                root=root,
                catalog_root=catalog_root,
                sandbox_input=sandbox_input,
                manifest_path=manifest_path,
                agent_env=agent_env,
            )
        raise FileExistsError(f"OpenShell runtime directory is incomplete: {root}")
    catalog_root = root / "host" / "catalog"
    host_work = root / "host" / "work"
    scratch_root = root / "host" / "scratch"
    sandbox_input = root / "input"
    scratch_root.mkdir(parents=True)
    sandbox_input.mkdir(parents=True)

    try:
        host_work.mkdir(parents=True)
        agent_source = inputs.agent
        if agent_source is None:
            raise ValueError("Host preparation requires an explicit agent source")
        host_agent = host_work / "agent"
        await materialize_agent(
            agent_source,
            destination=host_agent,
            host_work=host_work,
            scratch_root=scratch_root,
            clone_depth=inputs.config.source.clone_depth,
        )

        host_datasets: dict[str, Path] = {}
        for name, reference in (("train", inputs.train_dataset), ("validation", inputs.validation_dataset)):
            host_datasets[name] = materialize_dataset_selection(
                reference,
                destination=host_work / "datasets" / name,
                scratch_root=scratch_root,
            )
        config = inputs.config

        dataset_paths: dict[str, str] = {}
        for name, reference in (("train", inputs.train_dataset), ("validation", inputs.validation_dataset)):
            registered = register_dataset_envelope(
                host_datasets[name],
                catalog_root=catalog_root,
                name=name,
                provenance=reference.uri,
                dependency_access=name == "train",
                restricted=name != "train",
            )
            if name == "train":
                # Train tasks are optimizer inputs. Validation is intentionally not
                # copied below: its bridge binding is sufficient for Remote Harbor.
                target = sandbox_input / "datasets" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                safe_copy_directory(registered.dataset_path, target, scratch_root=scratch_root)
                dataset_paths[name] = target.relative_to(sandbox_input).as_posix()
            else:
                binding = RemoteHarborDatasetBinding(
                    dataset_id=name,
                    envelope_id=registered.manifest.envelope_id,
                    envelope_digest=registered.manifest.envelope_digest,
                    tasks=[
                        RemoteHarborTaskBinding(
                            task_id=task.task_id,
                        )
                        for task in registered.manifest.tasks
                    ],
                )
                target = sandbox_input / "datasets" / "validation.binding.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(binding.model_dump_json(indent=2) + "\n", encoding="utf-8")
                dataset_paths[name] = target.relative_to(sandbox_input).as_posix()

        agent_target = sandbox_input / "agent"
        safe_copy_directory(host_agent, agent_target, scratch_root=scratch_root)

        ethos_relative = None
        if inputs.ethos is not None:
            target = sandbox_input / "ETHOS.md"
            copy_file(Path(inputs.ethos).expanduser(), target)
            ethos_relative = target.relative_to(sandbox_input).as_posix()

        skills_relatives: list[str] = []
        for source in inputs.framework_skills_dirs:
            # Preserve skill names: NOOA derives Python attributes from them.
            target = sandbox_input / "framework-skills" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            safe_copy_directory(source.expanduser().resolve(), target, scratch_root=scratch_root)
            skills_relatives.append(target.relative_to(sandbox_input).as_posix())

        manifest = SandboxRunManifest(
            improver="coding-agent" if coding_agent is not None else "experimenter",
            coding_agent=coding_agent,
            agent=agent_target.relative_to(sandbox_input).as_posix(),
            ethos=ethos_relative,
            train_dataset=dataset_paths["train"],
            validation_dataset=dataset_paths["validation"],
            config=_sandbox_config(config),
            framework_skills_dirs=skills_relatives,
            model_refs=model_refs,
        )
        manifest_path = sandbox_input / MANIFEST_FILENAME
        manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise

    return PreparedOpenShellRun(
        root=root,
        catalog_root=catalog_root,
        sandbox_input=sandbox_input,
        manifest_path=manifest_path,
        agent_env=agent_env,
    )
