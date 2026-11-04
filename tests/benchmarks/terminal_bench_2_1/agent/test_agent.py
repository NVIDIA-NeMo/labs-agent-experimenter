# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure the canonical workspace, NOOA model, tracing, and optional MCP."""

import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from nooa import spec


@pytest.mark.parametrize("sidecar", [False, True], ids=["shell-only", "optional-mcp"])
@pytest.mark.parametrize("alternate", [False, True], ids=["inference-endpoint", "openai-endpoint"])
@pytest.mark.parametrize(
    "reasoning", [None, "high", "low"], ids=["default-reasoning", "high-reasoning", "low-reasoning"]
)
async def test_baseline_settings_and_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sidecar: bool, alternate: bool, reasoning: str | None
) -> None:
    settings: list[dict[str, str | list[str]]] = []
    tracing: list[object] = []
    mcp: list[tuple[str, dict[str, Path]]] = []

    class Agent:
        def __init_subclass__(cls, llm: object) -> None:
            pass

        def __init__(self) -> None:
            self.context: dict[str, str] = {}

    def client(**kwargs: str | list[str]) -> object:
        settings.append(kwargs)
        return object()

    def manager(name: str, **kwargs: Path) -> str:
        mcp.append((name, kwargs))
        return "sidecar"

    for name, attributes in {
        "nooa": {"Agent": Agent, "spec": spec},
        "nooa.tools": {"ShellTools": lambda **kwargs: kwargs},
        "nooa.mcp": {"MCPManager": SimpleNamespace(create_from_server=manager)},
        "nooa.tracing": {
            "enable_tracing": lambda **kwargs: tracing.append(kwargs),
            "exporters": SimpleNamespace(jsonl=lambda **kwargs: kwargs),
        },
        "nooa.unifiedllm": {"CompletionClient": client},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("OPENAI_BASE_URL", "INFERENCE_BASE_URL", "AUT_MODEL_NAME", "AUT_REASONING_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    if reasoning:
        monkeypatch.setenv("AUT_REASONING_EFFORT", reasoning)
    monkeypatch.setenv("INFERENCE_API_KEY", "synthetic-key")
    monkeypatch.setenv("INFERENCE_BASE_URL", "https://inference.example.test/v1")
    monkeypatch.setenv("AUT_MODEL_NAME", "openai/test-model")
    monkeypatch.setenv("TRACE_PATH", str(tmp_path / "traces/trace.jsonl"))
    if alternate:
        monkeypatch.setenv("OPENAI_BASE_URL", "https://test.example/v1")
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: sidecar if path == Path("/app/.mcp.json") else exists(path))
    source = Path(__file__).resolve().parents[4] / "benchmarks/terminal-bench-2-1/baselines/nooa/agent.py"
    namespace = runpy.run_path(str(source))
    agent = namespace["TerminalAgent"]()
    await agent.solve("Task instruction")
    assert agent.context == {}
    assert agent.shell == {}
    assert tracing == [{"exporters": [{"trace_dir": str(tmp_path / "traces")}]}]
    assert settings == [
        {
            "model": "openai/test-model",
            "api_key": "synthetic-key",
            "api_base": "https://test.example/v1" if alternate else "https://inference.example.test/v1",
            **({"reasoning_effort": reasoning, "allowed_openai_params": ["reasoning_effort"]} if reasoning else {}),
        }
    ]
    assert mcp == ([("sidecar", {"mcp_file": Path("/app/.mcp.json")})] if sidecar else [])
    assert hasattr(agent, "sidecar") == sidecar
