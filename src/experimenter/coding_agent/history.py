# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Display context saved alongside each canonical coding-agent evaluation."""

from pydantic import BaseModel, ConfigDict, Field


class CodingAgentEvaluationScope(BaseModel):
    """Expected coverage comes from configuration, never from observed trials."""

    model_config = ConfigDict(extra="forbid", strict=True)

    candidate: str
    revision: str | None
    task_ids: list[str] = Field(min_length=1)
    attempts: int = Field(ge=1)
