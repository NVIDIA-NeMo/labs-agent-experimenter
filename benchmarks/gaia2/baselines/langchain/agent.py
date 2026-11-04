# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LangChain baseline for a GAIA2 MCP scenario."""

import os
from pathlib import Path

from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain_openai import ChatOpenAI
from nooa.tracing import enable_tracing
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace
from trace_exporter import NooaExporter

TRACE_PATH = Path(os.environ.get("TRACE_PATH", "/workspace/traces/trace.jsonl"))
TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
TRACE_EXPORTER = NooaExporter(TRACE_PATH.parent, agent_name="Gaia2Agent")
enable_tracing(exporters=[TRACE_EXPORTER])
LangChainInstrumentor().instrument()

SYSTEM_PROMPT = """You solve one GAIA2 simulated-assistant scenario through the `are` MCP tools.

Start by calling AgentUserInterface__get_last_message_from_user. Use only the
discovered ARE tools to inspect or change the simulated environment. Complete
all unambiguous work before asking a necessary clarification. When the task is
complete, impossible, or blocked on clarification, call
AgentUserInterface__send_message_to_user exactly once with the final response;
do not send progress updates.

The environment can change while you work. For timed or asynchronous tasks,
use are_get_time and are_wait_for_notification, inspect returned notifications,
and respect the user's deadlines. Treat tool errors as observations: correct
the call or adapt the plan instead of assuming that it succeeded.

Do not inspect task build-context files, /tests, /logs, verifier files, oracle
artifacts, or scenario JSON. The simulated apps exposed through `are` are the
only source of task state.
"""


def _model() -> ChatOpenAI:
    """Build an OpenAI-compatible chat model from the benchmark environment."""
    model = os.environ.get("GAIA2_MODEL_NAME") or os.environ.get("AUT_MODEL_NAME")
    if not model:
        raise RuntimeError("GAIA2_MODEL_NAME or AUT_MODEL_NAME must select the agent model")
    # Experimentalist model IDs include LiteLLM's provider prefix. ChatOpenAI
    # talks to the OpenAI-compatible endpoint directly, so it needs the model
    # portion only (for example, nvidia/nvidia/nemotron-3-ultra).
    model = model.removeprefix("openai/")
    reasoning = os.environ.get("AUT_REASONING_EFFORT")
    return ChatOpenAI(
        model=model,
        api_key=os.environ.get("OPENAI_API_KEY") or os.environ.get("INFERENCE_API_KEY"),
        base_url=os.environ.get("OPENAI_BASE_URL") or os.environ["INFERENCE_BASE_URL"],
        **({"reasoning_effort": reasoning} if reasoning else {}),
    )


class Gaia2Agent:
    """Use LangChain to operate the task-owned ARE MCP environment."""

    async def solve(self, instruction: str) -> str:
        mcp_url = os.environ.get("ARE_MCP_URL", "http://localhost:8000/mcp")
        try:
            async with MCPAdapter(mcp_url) as adapter:
                tools = await adapter.list_tools()
                if not tools:
                    raise RuntimeError(f"ARE MCP server exposed no tools: {mcp_url}")
                agent = create_agent(_model(), tools=tools, system_prompt=SYSTEM_PROMPT)
                result = await agent.ainvoke(
                    {"messages": [{"role": "user", "content": instruction}]},
                    config={"recursion_limit": 150},
                )
        finally:
            trace.get_tracer_provider().force_flush()
            TRACE_EXPORTER.flush()

        messages = result.get("messages", [])
        return str(messages[-1].content) if messages else ""
