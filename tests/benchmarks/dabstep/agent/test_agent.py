# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The NOOA baseline connects to the corpus and writes its required answer."""

import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from nooa import spec


@pytest.mark.parametrize("alternate_endpoint", [False, True], ids=["inference-settings", "openai-settings"])
async def test_baseline_model_settings_tools_and_deliverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alternate_endpoint: bool
) -> None:
    settings: list[dict[str, str]] = []
    tracing: list[object] = []

    class Agent:
        def __init_subclass__(cls, llm: object) -> None:
            pass

        def __init__(self) -> None:
            self.context: dict[str, str] = {}

    def client(**kwargs: str) -> object:
        settings.append(kwargs)
        return object()

    for name, attributes in {
        "nooa": {"Agent": Agent, "spec": spec},
        "nooa.tools": {"ShellTools": lambda **kwargs: kwargs},
        "nooa.tracing": {
            "enable_tracing": lambda **kwargs: tracing.append(kwargs),
            "exporters": SimpleNamespace(jsonl=lambda **kwargs: kwargs),
        },
        "nooa.unifiedllm": {"CompletionClient": client},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "AUT_MODEL_NAME", "INFERENCE_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("INFERENCE_API_KEY", "test-key")
    monkeypatch.setenv("INFERENCE_BASE_URL", "https://inference.example.test/v1")
    monkeypatch.setenv("AUT_MODEL_NAME", "openai/test-model")
    monkeypatch.setenv("TRACE_PATH", str(tmp_path / "traces/trace.jsonl"))
    if alternate_endpoint:
        monkeypatch.setenv("OPENAI_API_KEY", "alternate-key")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://test.example/v1")
    source = Path(__file__).resolve().parents[4] / "benchmarks/dabstep/baselines/nooa/agent.py"
    namespace = runpy.run_path(str(source))
    agent = namespace["DABstepAgent"]()
    await agent.solve("A question")
    assert agent.context == {}
    assert agent.shell == {"cwd": "/workdir"}
    assert (tmp_path / "traces").is_dir()
    assert tracing == [{"exporters": [{"trace_dir": str(tmp_path / "traces")}]}]
    assert settings == [
        {
            "model": "openai/test-model",
            "api_key": "alternate-key" if alternate_endpoint else "test-key",
            "api_base": "https://test.example/v1" if alternate_endpoint else "https://inference.example.test/v1",
        }
    ]
    answer = tmp_path / "answer.txt"
    write_text = Path.write_text
    monkeypatch.setattr(
        namespace["Path"], "write_text", lambda self, value, encoding: write_text(answer, value, encoding=encoding)
    )
    await agent.write_answer("42")
    assert answer.read_text() == "42"
