# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LangChain baseline for local DABstep data-analysis tasks."""

import contextlib
import io
import os
import subprocess
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from nooa.tracing import enable_tracing
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace
from trace_exporter import NooaExporter

WORKDIR = Path("/workdir")
ANSWER_PATH = WORKDIR / "answer.txt"
TRACE_PATH = Path(os.environ.get("TRACE_PATH", "/app/traces/trace.jsonl"))
TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
TRACE_EXPORTER = NooaExporter(TRACE_PATH.parent)
enable_tracing(exporters=[TRACE_EXPORTER])
LangChainInstrumentor().instrument()

SYSTEM_PROMPT = """You solve DABstep data-analysis tasks in a local container.

Use execute_python or shell to inspect /workdir/data and its documentation and
perform the analysis. `pd` (pandas) and the `shell` LangChain tool are available
inside execute_python; call the latter with `shell.invoke({"command": "..."})`.
Do not inspect, modify, or run anything under /tests. When the answer is ready,
use execute_python to write only the requested final answer to
/workdir/answer.txt. Do not add explanation, Markdown, or a newline unless the
instruction requests one. Verify answer.txt before you finish.
"""


def _execute_python_tool(namespace: dict[str, Any]) -> Callable[..., str]:
    """Create a persistent Python REPL tool for one agent run."""

    @tool("execute_python")
    def execute_python(code: str) -> str:
        """Execute Python in /workdir and return its stdout or traceback."""
        if "/tests" in code or "tests/" in code:
            return "Refusing to access /tests. Work only with /workdir/data and its documentation."
        output = io.StringIO()
        previous_cwd = Path.cwd()
        try:
            os.chdir(WORKDIR)
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                exec(compile(code, "<execute_python>", "exec"), namespace, namespace)
        except Exception:
            traceback.print_exc(file=output)
        finally:
            os.chdir(previous_cwd)
        return output.getvalue() or "Python completed successfully."

    return execute_python


@tool("shell")
def shell(command: str) -> str:
    """Run a shell command in /workdir and return combined output."""
    if "/tests" in command or "tests/" in command:
        return "Refusing to access /tests. Work only with /workdir/data and its documentation."
    try:
        completed = subprocess.run(
            command,
            cwd=WORKDIR,
            shell=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "Shell command timed out after 120 seconds."
    output = f"{completed.stdout}{completed.stderr}"
    return (
        output[:12_000] + "\n[output truncated]"
        if len(output) > 12_000
        else output or f"Command completed with exit code {completed.returncode}."
    )


def _model() -> ChatOpenAI:
    """Build an OpenAI-compatible chat model from the benchmark environment."""
    reasoning = os.environ.get("AUT_REASONING_EFFORT")
    return ChatOpenAI(
        model=(
            os.environ.get("DABSTEP_MODEL_NAME")
            or os.environ.get("AUT_MODEL_NAME", "nvidia/deepseek-ai/deepseek-v4-flash")
        ).removeprefix("openai/"),
        api_key=os.environ.get("OPENAI_API_KEY") or os.environ.get("INFERENCE_API_KEY"),
        base_url=os.environ.get("OPENAI_BASE_URL") or os.environ["INFERENCE_BASE_URL"],
        **({"reasoning_effort": reasoning} if reasoning else {}),
    )


class DABstepAgent:
    """Investigate the local corpus and save one answer to the required path."""

    async def solve(self, instruction: str) -> str:
        # Add tools here to make them available inside execute_python.
        namespace: dict[str, Any] = {"__name__": "__execute_python__", "pd": pd, "shell": shell}
        agent = create_agent(_model(), tools=[_execute_python_tool(namespace), shell], system_prompt=SYSTEM_PROMPT)
        try:
            result = await agent.ainvoke(
                {"messages": [{"role": "user", "content": instruction}]}, config={"recursion_limit": 500}
            )
        finally:
            trace.get_tracer_provider().force_flush()
            TRACE_EXPORTER.flush()
        if not ANSWER_PATH.is_file():
            raise RuntimeError("Agent finished without creating /workdir/answer.txt")
        messages = result.get("messages", [])
        return str(messages[-1].content) if messages else ANSWER_PATH.read_text()
