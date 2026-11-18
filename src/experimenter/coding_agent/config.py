# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the standard coding-agent benchmark control."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CodingAgentConfig(BaseModel):
    """Pinned coding agent and its experiment budget."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    adapter: Literal["codex"] = "codex"
    model: str = Field(min_length=1, description="Exact model identifier passed to the coding agent.")
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] = "high"
    inference_base_url: str = Field(
        min_length=1,
        description="OpenAI-compatible endpoint used by the coding agent; there is no default.",
    )
    max_runtime_seconds: int | None = Field(
        default=28_800, gt=0, description="Overall runtime limit; set null to use candidate_count instead."
    )
    candidate_count: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Exact number of built candidates required for successful completion, excluding the baseline and failed builds. "
            "Requires max_runtime_seconds: null. Replaces the runtime, "
            "evaluation-count, minimum-cycle and target-gain stopping conditions."
        ),
    )
    evaluation_timeout_sec: int = Field(
        gt=0,
        description="Maximum wall-clock time for each Harbor evaluation started by the coding-agent control.",
    )
    evaluation_attempts: int | None = Field(
        default=None,
        strict=True,
        gt=0,
        description=(
            "Attempts per task during coding-agent search; omit to inherit profile.evaluation_attempts. "
            "Baseline and held-out test evaluation continue to use profile.evaluation_attempts."
        ),
    )
    evaluation_concurrency: int | None = Field(
        default=None,
        strict=True,
        gt=0,
        description=(
            "Parallel trials per evaluation during coding-agent search; omit to inherit profile.evaluation_concurrency. "
            "Baseline and held-out test evaluation continue to use profile.evaluation_concurrency."
        ),
    )
    evaluation_retries: int | None = Field(
        default=None,
        ge=0,
        description="Override interactive Harbor retries; zero disables retries for a mechanics smoke.",
    )
    max_evaluations: int = Field(
        default=100,
        ge=2,
        le=1000,
        description="Interactive evaluation ceiling, used only when candidate_count is unset.",
    )
    min_optimization_cycles: int = Field(
        default=10,
        ge=1,
        description="Minimum change-and-validation cycles before voluntary completion, when candidate_count is unset.",
    )
    target_validation_gain: float = Field(
        default=0.10,
        gt=0,
        le=1,
        multiple_of=0.01,
        description="Required absolute validation-reward gain over the baseline, when candidate_count is unset.",
    )
    supports_parallel_tool_calls: bool = Field(
        default=False,
        description="Effective Codex model-catalog capability used for this reproducible control.",
    )
    prompt: str = Field(
        default=(
            "Improve the agent under test using evidence from the available training tasks and measured evaluations. "
            "Keep the implementation general and leave the repository in a working state."
        ),
        min_length=1,
    )

    @model_validator(mode="after")
    def validate_iteration_budget(self) -> Self:
        """Reserve one validation call for the baseline plus one for every required cycle."""
        if self.candidate_count is not None:
            if self.max_runtime_seconds is not None:
                raise ValueError(
                    "candidate_count and max_runtime_seconds cannot both be set; set max_runtime_seconds: null"
                )
            return self
        if self.max_runtime_seconds is None:
            raise ValueError("Set candidate_count or max_runtime_seconds to bound the coding-agent run")
        required_evaluations = self.min_optimization_cycles + 1
        if self.max_evaluations < required_evaluations:
            raise ValueError(
                "max_evaluations must be at least min_optimization_cycles + 1 "
                "to measure the initial validation baseline and every required candidate"
            )
        return self


__all__ = ["CodingAgentConfig"]
