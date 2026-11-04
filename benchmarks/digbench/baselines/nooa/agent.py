# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simple NOOA CodeAct baseline for DiG-bench."""

import os
from datetime import timedelta
from typing import Annotated, cast

from digbench_runtime import DigbenchRuntime, RawDigbenchTool
from nooa import Agent, CodeActStrategy, spec, strategy
from nooa.config import CodeActConfig
from nooa.mcp import MCPManager
from nooa.tools import ShellTools
from nooa.tracing import enable_tracing, exporters
from nooa.unifiedllm import CompletionClient

enable_tracing(exporters=[exporters.jsonl(trace_dir=os.environ.get("TRACE_DIR", "/workspace/traces/"))])

model = os.environ["AUT_MODEL_NAME"]
reasoning_effort = os.environ.get("AUT_REASONING_EFFORT")
reasoning_options = (
    {"reasoning_effort": reasoning_effort, "allowed_openai_params": ["reasoning_effort"]} if reasoning_effort else {}
)
llm = CompletionClient(
    model=model,
    api_key=os.environ.get("INFERENCE_API_KEY"),
    api_base=os.environ["INFERENCE_BASE_URL"],
    **reasoning_options,
)


class DigbenchAgent(Agent, llm=llm):
    """Play one DiG-bench session through its controlled MCP runtime."""

    shell: ShellTools
    digbench: DigbenchRuntime

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.shell = ShellTools(cwd="/app")
        self.digbench = DigbenchRuntime(
            cast(
                RawDigbenchTool,
                MCPManager.create_from_server(
                    "digbench-runtime",
                    url=os.environ.get("DIGBENCH_RUNTIME_URL", "http://digbench-runtime:8000/mcp"),
                    transport="streamable-http",
                    tool_call_timeout=timedelta(seconds=180),
                ),
            )
        )

    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=300)))
    async def solve(self, instruction: Annotated[str, spec(max_string=None)]) -> None:
        """Discover the game rules and complete as many levels as possible.

        The game is started before the first generated turn and its initial result
        is available as ``state``. Inspect it, then call
        ``await self.digbench.make_move(action=...)`` with exactly one current
        legal action. Continue until ``state["state"]["done"]`` is true.
        """
        state = await self.digbench.start_game()
        pprint(state)  # noqa: F821 - provided by the NOOA CodeAct execution context
        ...
