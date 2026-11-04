# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DABstep's tools retain evidence and its graph uses the agreed step budget."""

import subprocess
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest


def test_binary_shell_output_retains_both_streams(agent_module: ModuleType) -> None:
    assert agent_module.shell("printf '\\377out'; printf '\\376err' >&2; exit 7") == "\ufffdout\ufffderr"


@pytest.mark.parametrize(
    "command", ["cat /tests/answer", "cat tests/answer"], ids=["absolute-verifier", "relative-verifier"]
)
def test_shell_refuses_verifier_access(agent_module: ModuleType, command: str) -> None:
    assert "Refusing" in agent_module.shell(command)


@pytest.mark.parametrize("case", ["empty", "failure", "truncated", "timeout"], ids=lambda case: case)
def test_shell_preserves_command_outcomes(agent_module: ModuleType, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    def execute(*args, **kwargs):
        if case == "timeout":
            raise subprocess.TimeoutExpired("command", 120)
        return SimpleNamespace(
            stdout="x" * 12_001 if case == "truncated" else "", stderr="", returncode=7 if case == "failure" else 0
        )

    monkeypatch.setattr(agent_module.subprocess, "run", execute)
    result = agent_module.shell("command")
    assert result == (
        "Shell command timed out after 120 seconds."
        if case == "timeout"
        else "x" * 12_000 + "\n[output truncated]"
        if case == "truncated"
        else f"Command completed with exit code {7 if case == 'failure' else 0}."
    )


def test_python_tool_keeps_namespace_and_restores_workdir(agent_module: ModuleType) -> None:
    namespace = {}
    tool = agent_module._execute_python_tool(namespace)
    original = Path.cwd()
    assert tool("value = 21") == "Python completed successfully."
    assert tool("print(value * 2)") == "42\n"
    assert "ZeroDivisionError" in tool("1 / 0")
    assert "Refusing" in tool("open('/tests/answer')")
    assert Path.cwd() == original


@pytest.mark.parametrize("override", [False, True], ids=["aut-model", "dabstep-model-override"])
@pytest.mark.parametrize("reasoning", [False, True], ids=["default-reasoning", "high-reasoning"])
def test_model_configuration(
    agent_module: ModuleType, monkeypatch: pytest.MonkeyPatch, override: bool, reasoning: bool
) -> None:
    for name in ("DABSTEP_MODEL_NAME", "AUT_REASONING_EFFORT", "OPENAI_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AUT_MODEL_NAME", "openai/test-model")
    monkeypatch.setenv("INFERENCE_API_KEY", "test-key")
    monkeypatch.setenv("INFERENCE_BASE_URL", "https://example.test/v1")
    if override:
        monkeypatch.setenv("DABSTEP_MODEL_NAME", "openai/override")
    if reasoning:
        monkeypatch.setenv("AUT_REASONING_EFFORT", "high")
    agent_module._model()
    settings = agent_module.ChatOpenAI.call_args.kwargs
    assert settings["model"] == ("override" if override else "test-model")
    assert settings["api_key"] == "test-key"
    assert settings["base_url"] == "https://example.test/v1"
    assert settings.get("reasoning_effort") == ("high" if reasoning else None)


@pytest.mark.parametrize(
    "outcome", ["message", "answer-file", "missing-answer", "graph-failure"], ids=lambda outcome: outcome
)
async def test_graph_budget_output_and_trace_flush(agent_module: ModuleType, outcome: str) -> None:
    async def invoke(payload, config):
        assert payload == {"messages": [{"role": "user", "content": "question"}]}
        assert config["recursion_limit"] == 500
        if outcome == "graph-failure":
            raise RuntimeError("graph failed")
        if outcome != "missing-answer":
            agent_module.ANSWER_PATH.write_text("42")
        return {"messages": [SimpleNamespace(content="finished")] if outcome == "message" else []}

    graph = SimpleNamespace(ainvoke=AsyncMock(side_effect=invoke))
    agent_module.create_agent.return_value = graph
    agent = agent_module.DABstepAgent()
    if outcome in {"missing-answer", "graph-failure"}:
        with pytest.raises(RuntimeError, match="graph failed" if outcome == "graph-failure" else "without creating"):
            await agent.solve("question")
    else:
        assert await agent.solve("question") == ("finished" if outcome == "message" else "42")
    agent_module.TRACE_EXPORTER.flush.assert_called_once_with()
    agent_module.trace.get_tracer_provider().force_flush.assert_called_once_with()
    assert agent_module.create_agent.call_args.kwargs["system_prompt"] == agent_module.SYSTEM_PROMPT
