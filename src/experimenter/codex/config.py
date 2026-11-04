# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``codex:`` section of ``optimizer.yaml``: what one Experimenter Codex run adds.

The profile names the agent, its ETHOS and its datasets, and its run config
(``experiment_config`` or ``--config``) sets the loop, as they do for the NOOA path.
The ``codex:`` section holds only what a Codex run adds: the harness's limits, the
agent's credentials from the host, and how Codex itself runs. ``--codex-config`` reads
the same settings from a file of their own instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

# Where these settings once lived, beside the profile; prepare refuses such a file.
CONFIG_FILENAME = "codex.yaml"


class CodexProvider(BaseModel):
    """An OpenAI-compatible endpoint Codex uses instead of the user's own login.

    For unattended runs (benchmarks), where nobody can log in. The key is read from the
    host environment at prepare time and kept where the sandbox cannot read it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str = Field(min_length=1, description="OpenAI-compatible endpoint; there is no default.")
    api_key_env: str = Field(default="INFERENCE_API_KEY", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    wire_api: Literal["responses", "chat"] = "responses"
    supports_parallel_tool_calls: bool = Field(
        default=False, description="Model-catalog capability for the routed model, as the Codex control sets it."
    )


class CodexSettings(BaseModel):
    """How Codex runs the loop: the user's own login by default. Unset model settings keep Codex's own defaults."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str | None = Field(
        default=None,
        description="Model for the loop and every subagent; unset uses the default of the user's Codex login.",
    )
    reasoning_effort: Literal["minimal", "low", "medium", "high", "xhigh"] | None = None
    approval_policy: Literal["never", "on-request", "untrusted"] = Field(
        default="never",
        description=(
            "`never` lets no command leave the sandbox: a refused command stays refused. With the others, a "
            "command the user (or Codex's auto-reviewer) approves runs unsandboxed and can read held-out data."
        ),
    )
    approvals_reviewer: Literal["user", "auto_review"] | None = Field(
        default=None,
        description="Who answers escalation requests under `on-request`; Codex's default is the user.",
    )
    max_concurrent_subagents: int = Field(
        default=12,
        ge=1,
        le=64,
        description="Codex runs at most 3 subagents at once unless its per-session thread limit is raised.",
    )
    provider: CodexProvider | None = Field(
        default=None,
        description="An inference endpoint instead of the user's Codex login; needs `model`. Unset: the user's login.",
    )

    @model_validator(mode="after")
    def provider_needs_a_model(self) -> CodexSettings:
        if self.provider is not None and self.model is None:
            raise ValueError("codex.provider needs codex.model: the endpoint has no default model")
        return self


# Settings this file once held, and where the run config keeps them.
LOOP_SETTINGS = {
    "max_rounds": "max_rounds",
    "max_survivors": "max_survivors",
    "max_candidates": "max_proposals (per round)",
    "min_rounds_before_stopping": "min_rounds_before_stopping",
    "max_fix_attempts": "builder_config.max_fix_attempts",
    "trajectory_scorer": "trajectory_scorer",
    "max_trajectory_tasks": "max_trajectory_tasks",
}


class CodexRunConfig(BaseModel):
    """Harness and Codex settings for ``experimenter codex prepare``; the loop's are in the run config."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1

    max_concurrent_evaluations: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Evaluations the harness runs at once; NOOA evaluates a round's candidates concurrently.",
    )
    max_evaluations: int | None = Field(
        default=None,
        ge=2,
        description="Hard ceiling on evaluation calls; unset counts them without a cap.",
    )
    agent_env_from_host: list[str] = Field(
        default_factory=list,
        description=(
            "Variables read from the host environment at prepare time and given to the agent under test. "
            "They are stored where the sandbox cannot read them."
        ),
    )
    codex: CodexSettings = Field(default_factory=CodexSettings)

    @model_validator(mode="before")
    @classmethod
    def reject_loop_settings(cls, data: Any) -> Any:
        """The loop's settings moved to the run config; name their new home instead of a bare "extra" error."""
        if isinstance(data, dict):
            moved = [key for key in LOOP_SETTINGS if key in data]
            if moved:
                raise ValueError(
                    f"{', '.join(moved)} belong in the run config (experiment_config in optimizer.yaml, or --config), "
                    "with the NOOA loop's names: " + ", ".join(f"{key} -> {LOOP_SETTINGS[key]}" for key in moved)
                )
        return data

    @field_validator("agent_env_from_host")
    @classmethod
    def unique_names(cls, names: list[str]) -> list[str]:
        if len(set(names)) != len(names):
            raise ValueError("agent_env_from_host names must be unique")
        return names


def load_run_config(path: Path | None) -> CodexRunConfig:
    """Read a ``--codex-config`` file; without one, every setting takes its default."""
    if path is None:
        return CodexRunConfig()
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not read {path}: {exc}") from None
    if payload is None:
        return CodexRunConfig()
    try:
        return CodexRunConfig.model_validate(payload)
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(str(item) for item in error['loc'])}: {error['msg']}" for error in exc.errors())
        raise ValueError(f"Invalid {path}: {details}") from None
