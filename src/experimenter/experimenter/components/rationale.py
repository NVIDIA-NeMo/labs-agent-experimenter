# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task-level rationale models shared by Rationalizer and TraceAnalyzer."""

from pydantic import BaseModel, Field


class RationaleStep(BaseModel):
    """One reasoning step in a task rationale."""

    thought: str = Field(
        ...,
        description="Reasoning from the task instruction and prior observations that motivates this action.",
    )
    action: str = Field(
        ...,
        description="Plain-language description of the concrete action taken by the agent under test.",
    )
    command: str | None = Field(
        default=None,
        description=(
            "Exact shell command or tool invocation used for this action; null only when no command or tool was used."
        ),
    )
    observation: str = Field(
        default="",
        description=(
            "Concise, faithful evidence obtained by the action, preserving salient values without raw result wrappers "
            "or irrelevant output."
        ),
    )


class Rationale(BaseModel):
    """Task-level context produced by the Rationalizer before trace analysis."""

    task_name: str = Field(..., description="Stable identifier of the task being rationalized.")
    steps: list[RationaleStep] = Field(
        default_factory=list,
        description="Minimal ordered public trajectory that proves how the task is solved.",
    )
