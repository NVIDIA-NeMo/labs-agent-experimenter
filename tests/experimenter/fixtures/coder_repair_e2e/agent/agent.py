# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NOOA candidate derived from the DABstep agent-1 experiment artifact."""

import os
from pathlib import Path

from nooa import Agent, TextSkill
from nooa.tools import ShellTools
from nooa.tracing import enable_tracing, exporters
from nooa.unifiedllm import CompletionClient

TRACE_PATH = Path(os.environ.get("TRACE_PATH", "/workspace/traces/trace.jsonl"))
TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
enable_tracing(exporters=[exporters.jsonl(trace_dir=str(TRACE_PATH.parent))])

llm = CompletionClient(
    model=os.environ.get("AUT_MODEL_NAME", "openai/nvidia/nvidia/nemotron-3-ultra"),
    api_key=os.environ.get("OPENAI_API_KEY") or os.environ.get("INFERENCE_API_KEY"),
    api_base=os.environ.get("OPENAI_BASE_URL") or os.environ["INFERENCE_BASE_URL"],
)


class DABstepAgent(Agent, llm=llm):
    """Investigate the local corpus and save a single answer to the required path."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shell = ShellTools(cwd="/workdir")
        self.payment_fee_applicability = TextSkill(path=Path(__file__).parent / "skills/payment-fee-applicability")

    def constraint_matches(self, constraint: object, candidate_value: object) -> bool:
        """Return whether one rule constraint permits the candidate value."""
        if constraint == []:
            return True
        if constraint is None:
            return False  # EXPERIMENTER_E2E_PARTIAL_BUG
        if isinstance(constraint, list):
            return candidate_value in constraint
        return constraint == candidate_value

    async def solve(self, instruction: str) -> str:  # ty: ignore[invalid-return-type]
        """Solve the supplied DABstep task.

        Work directly in the task container. Inspect `/workdir/data/` and its
        documentation with the available shell and file tools, perform any
        necessary analysis, and write only the requested final answer to
        `/workdir/answer.txt`. Never inspect or run `/tests`.

        When the task requires deciding whether a payment fee rule applies,
        consult `doc(self.payment_fee_applicability)` and call
        `self.constraint_matches` for each rule constraint before evaluating the
        fee. Apply unrestricted semantics to empty and null constraints.
        """
        self.context["instruction"] = instruction
        ...
