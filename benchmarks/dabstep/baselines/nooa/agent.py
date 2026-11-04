# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NOOA baseline for local DABstep data-analysis tasks."""

import os
from pathlib import Path
from typing import Annotated

from nooa import Agent, spec
from nooa.tools import ShellTools
from nooa.tracing import enable_tracing, exporters
from nooa.unifiedllm import CompletionClient

TRACE_PATH = Path(os.environ.get("TRACE_PATH", "/workspace/traces/trace.jsonl"))
TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
enable_tracing(exporters=[exporters.jsonl(trace_dir=str(TRACE_PATH.parent))])

llm = CompletionClient(
    model=os.environ["AUT_MODEL_NAME"],
    api_key=os.environ.get("OPENAI_API_KEY") or os.environ.get("INFERENCE_API_KEY"),
    api_base=os.environ.get("OPENAI_BASE_URL") or os.environ["INFERENCE_BASE_URL"],
)


class DABstepAgent(Agent, llm=llm):
    """Investigate the local corpus and save a single answer to the required path."""

    def __init__(self) -> None:
        super().__init__()
        self.shell = ShellTools(cwd="/workdir")

    async def solve(self, instruction: Annotated[str, spec(max_string=None)]) -> str:
        """Solve the supplied DABstep task.

        Work directly in the task container. Inspect `/workdir/data/` and its
        documentation with the available shell and file tools, perform any
        necessary analysis, and write only the requested final answer to
        `/workdir/answer.txt`. Never inspect or run `/tests`.
        """
        ...

    async def write_answer(self, answer: str) -> None:
        """Write the answer to the required path."""
        Path("/workdir/answer.txt").write_text(answer, encoding="utf-8")
