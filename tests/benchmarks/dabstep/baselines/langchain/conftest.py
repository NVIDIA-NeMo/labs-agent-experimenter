# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the standalone baseline with deterministic external model/tool seams."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest


@pytest.fixture
def agent_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    def tool(name: str):
        def decorate(function):
            function.invoke = lambda payload: function(**payload)
            return function

        return decorate

    monkeypatch.setenv("TRACE_PATH", str(tmp_path / "traces/trace.jsonl"))
    monkeypatch.setenv("INFERENCE_BASE_URL", "https://inference.example.test/v1")
    monkeypatch.setattr("nooa.tracing.enable_tracing", Mock())
    monkeypatch.setattr("opentelemetry.trace.get_tracer_provider", Mock(return_value=Mock()))
    for name, attributes in {
        "pandas": {},
        "langchain": {},
        "langchain.agents": {"create_agent": Mock()},
        "langchain_core": {},
        "langchain_core.tools": {"tool": tool},
        "langchain_openai": {"ChatOpenAI": Mock()},
        "openinference.instrumentation.langchain": {"LangChainInstrumentor": Mock()},
        "trace_exporter": {"NooaExporter": Mock()},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[5] / "benchmarks/dabstep/baselines/langchain/agent.py"
    spec = importlib.util.spec_from_file_location("dabstep_langchain_agent", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "WORKDIR", tmp_path)
    monkeypatch.setattr(module, "ANSWER_PATH", tmp_path / "answer.txt")
    return module
