# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from datetime import timedelta
from pathlib import Path
from typing import Annotated

from nooa import Agent, CodeActStrategy, spec, strategy
from nooa.agents import TokenBudgetSummarizer
from nooa.config import CodeActConfig
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.mcp import MCPManager
from nooa.tools import ShellTools
from nooa.tracing import enable_tracing, exporters
from nooa.unifiedllm import CompletionClient

TRACE_PATH = Path(os.environ.get("TRACE_PATH", "/workspace/traces/trace.jsonl"))
TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
enable_tracing(exporters=[exporters.jsonl(trace_dir=str(TRACE_PATH.parent))])

MCP_TOOL_TIMEOUT_SECONDS = float(os.environ.get("TAU3_MCP_TOOL_TIMEOUT_SECONDS", "300"))
CONTEXT_WINDOW_TOKENS = 131_072
MAX_OUTPUT_TOKENS = 32_768
SUMMARIZE_AT_TOKENS = 75_000

reasoning_effort = os.environ.get("AUT_REASONING_EFFORT")
reasoning_options = (
    {"reasoning_effort": reasoning_effort, "allowed_openai_params": ["reasoning_effort"]} if reasoning_effort else {}
)
llm = CompletionClient(
    model=os.environ["AUT_MODEL_NAME"],
    api_key=os.environ.get("OPENAI_API_KEY") or os.environ.get("INFERENCE_API_KEY"),
    api_base=os.environ.get("OPENAI_BASE_URL") or os.environ["INFERENCE_BASE_URL"],
    context_window=CONTEXT_WINDOW_TOKENS,
    max_tokens=MAX_OUTPUT_TOKENS,
    **reasoning_options,
)


class Tau2Agent(Agent, llm=llm):
    def __init__(self) -> None:
        super().__init__()
        self.context["mcp_usage"] = (
            "Use await self.tau3_runtime.<tool_name>(...) to call the tau3-runtime MCP tools. "
            "The conversation is started automatically before the first model turn; do not call "
            "start_conversation again. Its returned first user message is available as "
            "initial_observation."
        )
        self.shell = ShellTools()
        self.tau3_runtime = MCPManager.create_from_server(
            "tau3-runtime",
            url=os.environ.get("TAU3_RUNTIME_URL", "http://localhost:8000/mcp"),
            transport="streamable-http",
            tool_call_timeout=timedelta(seconds=MCP_TOOL_TIMEOUT_SECONDS),
        )
        TokenBudgetSummarizer.install(
            self,
            config=TokenBudgetConfig(
                max_tokens=SUMMARIZE_AT_TOKENS,
                preserve_recent=12,
                target_chars=4000,
            ),
        )

    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=250)))
    async def solve(self, instruction: Annotated[str, spec(max_string=None)]) -> None:
        """Resolve one customer-service conversation correctly and completely.

        Follow the policy in the task instruction exactly. Never invent policy,
        customer information, tool results, or completed actions.

        ``initial_observation`` contains the first user message. The conversation
        has already been started; do not call ``start_conversation`` again.

        Use only ``self.tau3_runtime`` to communicate with the user and perform
        domain actions. Gather required information before acting, satisfy every
        policy prerequisite, and inspect every tool result. Never claim an action
        succeeded unless its tool call succeeded.

        Terminal behavior:

        - If a response contains ``###STOP###``, the user has ended the
          conversation. Immediately call ``return_result(None)``. Do not call
          another tool or send another message.
        - If a response contains ``###TRANSFER###``, the conversation has been
          transferred and is finished for this agent. Immediately call
          ``return_result(None)``.
        - If a runtime response has a non-null ``termination_reason``, the
          conversation is already finished. Immediately call
          ``return_result(None)``.
        - After successfully calling ``end_conversation``, immediately call
          ``return_result(None)``.

        If the request cannot be completed under policy, call
        ``record_termination`` with an appropriate reason and then finish. Never
        continue working after a terminal condition.
        """
        initial_observation = await self.tau3_runtime.start_conversation()
        print(initial_observation)
        ...
