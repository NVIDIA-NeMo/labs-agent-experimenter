# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generic NOOA CodeAct baseline for a task-owned GAIA2 ARE server."""

import os
from datetime import timedelta
from typing import Annotated

from nooa import Agent, CodeActStrategy, spec, strategy
from nooa.config import CodeActConfig
from nooa.mcp import MCPManager
from nooa.tools import ShellTools
from nooa.tracing import enable_tracing, exporters
from nooa.unifiedllm import CompletionClient

enable_tracing(exporters=[exporters.jsonl(trace_dir=os.environ.get("TRACE_DIR", "/workspace/traces/"))])

reasoning_effort = os.environ.get("AUT_REASONING_EFFORT")
reasoning_options = (
    {"reasoning_effort": reasoning_effort, "allowed_openai_params": ["reasoning_effort"]} if reasoning_effort else {}
)
llm = CompletionClient(
    model=os.environ["AUT_MODEL_NAME"],
    api_key=os.environ.get("INFERENCE_API_KEY"),
    api_base=os.environ["INFERENCE_BASE_URL"],
    drop_params=True,
    **reasoning_options,
)


class Gaia2Agent(Agent, llm=llm):
    """Use the simulated applications exposed by the task's MCP server."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.shell = ShellTools(cwd="/app")
        self.are = MCPManager.create_from_server(
            "are",
            url=os.environ.get("GAIA2_RUNTIME_URL", "http://localhost:8000/mcp/"),
            transport="streamable-http",
            tool_call_timeout=timedelta(seconds=300),
        )

    @strategy(CodeActStrategy(config=CodeActConfig(cell_timeout=240.0, max_iterations=300)))
    async def solve(self, instruction: Annotated[str, spec(max_string=None)]) -> None:
        """Complete one scenario without reading private task artifacts.

        Begin with ``await self.are.AgentUserInterface__get_last_message_from_user()``.
        Use the available ``self.are`` tools to inspect and update the simulated
        applications. Check notifications returned by every call. Use
        ``are_wait_for_notification`` when time must advance. Send a user-facing
        message only when the requested task requires an answer or clarification.
        Never inspect scenario JSON, tests, logs, verifier files, or oracle data.
        """
        ...
