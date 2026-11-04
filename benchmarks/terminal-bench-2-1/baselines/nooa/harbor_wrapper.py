# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the NOOA baseline through the same adapter as optimized candidates."""

from pathlib import Path
from typing import ClassVar, override

from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from experimenter.harbor_bridge.trusted_agent import TrustedCandidateAgent


class WrappedAgent(TrustedCandidateAgent):
    """Share installation and execution while retaining the baseline contract."""

    candidate_dir: ClassVar[Path] = Path(__file__).parent
    candidate_label: ClassVar[str] = "agent-0"
    candidate_files: ClassVar[tuple[str, ...]] = ("agent.py", "main.py", "pyproject.toml", "uv.lock")
    candidate_writable: ClassVar[bool] = True
    # Harbor's configured task budget owns the baseline deadline.
    execution_timeout_sec: ClassVar[int | None] = None

    @staticmethod
    @override
    def name() -> str:
        return "agent-0"

    @override
    def version(self) -> str | None:
        return "1.0.0"

    @override
    async def stage_instruction(self, instruction: str, environment: BaseEnvironment) -> str:
        return await super().stage_instruction(instruction.strip(), environment)

    @override
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        if not self._get_env("INFERENCE_API_KEY"):
            raise RuntimeError("INFERENCE_API_KEY is required for the Terminal-Bench NOOA baseline")
        await super().run(instruction, environment, context)
