# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run an Experimenter Codex optimization for the benchmark runner.

The runner resolves the benchmark's agent, ETHOS and task splits as it does for every
improver; this prepares a Codex run from them (or resumes the one an interrupted
iteration left), drives it unattended, and publishes it where the runner reads every
optimizer's result: ``<experiment_dir>/eval-and-optimize`` with the candidates under
``agents/``.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from experimenter.codex import headless
from experimenter.codex.config import CodexRunConfig
from experimenter.codex.finalize import finalize
from experimenter.codex.layout import RunLayout
from experimenter.codex.prepare import codex_version, prepare_run
from experimenter.resolve import ResolvedExperimentInputs

RUN_DIRECTORY = "codex-run"


class CodexLaunchMetadata(BaseModel):
    """Runtime provenance of a Codex optimization, beside OpenShell's for the other improvers."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["codex"] = "codex"
    codex: str
    model: str | None
    endpoint: str | None
    approval_policy: Literal["never"] = "never"


def launch_metadata_path(experiment_dir: Path) -> Path:
    return experiment_dir / RUN_DIRECTORY / "launch.json"


def read_launch_metadata(experiment_dir: Path) -> CodexLaunchMetadata | None:
    path = launch_metadata_path(experiment_dir)
    if not path.is_file():
        return None
    return CodexLaunchMetadata.model_validate_json(path.read_text(encoding="utf-8"))


def _loop_completed(layout: RunLayout) -> bool:
    try:
        return json.loads((layout.run_dir / "run.json").read_text(encoding="utf-8")).get("status") == "completed"
    except (OSError, ValueError, AttributeError):
        return False


def publish(layout: RunLayout, experiment_dir: Path) -> Path:
    """Place the run where the benchmark runner reads it: ``eval-and-optimize/`` with ``agents/`` inside."""
    published = experiment_dir / "eval-and-optimize"
    staging = experiment_dir / f".eval-and-optimize.{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(layout.run_dir, staging, symlinks=True)
    shutil.copytree(
        layout.agents_root, staging / "agents", symlinks=True, ignore=shutil.ignore_patterns(".venv", "__pycache__")
    )
    if published.exists():
        shutil.rmtree(published)
    staging.replace(published)
    return published


async def launch(
    inputs: ResolvedExperimentInputs,
    config: CodexRunConfig,
    *,
    experiment_dir: Path,
    environment: Mapping[str, str],
    timeout: float | None = None,
    progress: Callable[[str], None] = print,
) -> CodexLaunchMetadata:
    """Prepare (or resume), run unattended, finalize and publish one Codex optimization."""
    if config.codex.provider is None:
        raise ValueError("benchmark runs are unattended: codex.provider must name an inference endpoint")
    layout = RunLayout.at(experiment_dir / RUN_DIRECTORY / "run")
    if layout.prepared.is_file():
        progress(f"resuming the prepared Codex run at {layout.root}")
    else:
        layout, warnings = await prepare_run(inputs, config, layout.root, environment=environment)
        for warning in warnings:
            progress(f"warning: {warning}")
    metadata = CodexLaunchMetadata(
        codex=codex_version(), model=config.codex.model, endpoint=config.codex.provider.base_url
    )
    launch_metadata_path(experiment_dir).write_text(metadata.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if _loop_completed(layout):
        progress("the loop had already completed; finalizing")
        report = finalize(layout, allow_pending=True)
    else:
        report = headless.run(layout, timeout=timeout, progress=progress)
    (experiment_dir / RUN_DIRECTORY / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    publish(layout, experiment_dir)
    return metadata
