# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hermetic OpenShell launch doubles for CLI input and error contract tests."""

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from experimenter import cli
from experimenter.openshell.launcher import OpenShellLaunchResult
from experimenter.resolve import ResolvedExperimentInputs


def mock_openshell_launch(monkeypatch: pytest.MonkeyPatch, recorder: Callable[..., Awaitable[str]]) -> None:
    async def prepare(inputs: ResolvedExperimentInputs, *, experiment_dir: Path) -> ResolvedExperimentInputs:
        return inputs

    def launch(inputs: ResolvedExperimentInputs, *, experiment_dir: Path, **_options: Any) -> OpenShellLaunchResult:
        output = asyncio.run(
            recorder(
                agent=inputs.agent,
                ethos=inputs.ethos,
                train_dataset=inputs.train_dataset,
                validation_dataset=inputs.validation_dataset,
                experiment_dir=experiment_dir,
                config=inputs.config,
                framework_skills_dirs=inputs.framework_skills_dirs,
            )
        )
        return OpenShellLaunchResult(output=output, image="runtime:test", image_id="sha256:test")

    monkeypatch.setattr(cli, "_OPEN_SHELL_PREPARER", prepare)
    monkeypatch.setattr(cli, "_OPEN_SHELL_LAUNCHER", launch)
