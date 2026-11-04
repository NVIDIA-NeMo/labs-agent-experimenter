# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the configured optimization strategy."""

from pathlib import Path
from typing import cast

from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.experimenter.registry import get_component, resolve
from experimenter.experimenter.roles import Strategy


def build_experimenter_agent(
    working_dir: Path,
    candidate_root: Path | None = None,
    config: EvolutionaryOptimizerConfig | None = None,
    framework_skills_dirs: list[Path] | None = None,
) -> Strategy:
    """Resolve ``config.strategy`` by name and construct it.

    Nothing here names a strategy class. Ours is registered and looked up exactly the way
    one from another package is, so pointing ``strategy:`` at a ``pip install``ed
    implementation needs no change in this repository.

    Args:
        working_dir: Working directory for the run. The runner copies the agent under
            test into it before the strategy starts, and the strategy reads and writes
            its intermediate artifacts there.
        config: Run configuration. When None the defaults select the evolutionary loop.
        framework_skills_dirs: Directories of framework skills to load into the
            strategy's agents.

    Raises:
        LookupError: if no strategy is registered under ``config.strategy`` — naming one
            that is not installed fails here, before the run spends anything.
    """
    resolved = config or EvolutionaryOptimizerConfig()
    return get_component(
        "strategy",
        resolved.strategy,
        working_dir=working_dir,
        candidate_root=candidate_root or working_dir / "eval-and-optimize" / "agents",
        config=resolved,
        framework_skills_dirs=framework_skills_dirs or [],
    )


def resolve_strategy_metadata(name: str) -> tuple[str, bool]:
    """Return the strategy name and whether it supports resuming, without creating an instance."""
    strategy = cast(type[Strategy], resolve("strategy", name))
    return strategy.name, strategy.supports_resume
