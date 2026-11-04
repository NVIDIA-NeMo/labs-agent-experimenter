# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The baseline entry point forwards instructions and reports failures."""

import importlib
import os
import runpy
import sys
from pathlib import Path
from types import ModuleType

import pytest

main = importlib.import_module("benchmarks.terminal-bench-2-1.baselines.nooa.main")


@pytest.mark.parametrize("file_prompt", [True, False], ids=["prompt-file", "inline-prompt"])
def test_entrypoint_passes_instruction_and_trace_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_prompt: bool
) -> None:
    prompts: list[str] = []

    class Agent:
        async def solve(self, instruction: str) -> str:
            prompts.append(instruction)
            return "answer"

    module = ModuleType("agent")
    module.TerminalAgent = Agent
    monkeypatch.setitem(sys.modules, "agent", module)
    prompt = tmp_path / "prompt.md"
    prompt.write_text("Task instruction")
    trace = tmp_path / "trace.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--prompt-file" if file_prompt else "--prompt",
            str(prompt) if file_prompt else "Task instruction",
            "--trace-path",
            str(trace),
        ],
    )
    monkeypatch.setenv("TRACE_PATH", "unused")
    if file_prompt:
        main.main()
    else:
        runpy.run_path(main.__file__, run_name="__main__")
    assert prompts == ["Task instruction"]
    assert os.environ["TRACE_PATH"] == str(trace)


def test_entrypoint_propagates_agent_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class Agent:
        async def solve(self, instruction: str) -> str:
            raise RuntimeError("model unavailable")

    module = ModuleType("agent")
    module.TerminalAgent = Agent
    monkeypatch.setitem(sys.modules, "agent", module)
    monkeypatch.setattr(sys, "argv", ["main.py", "--prompt", "question"])
    monkeypatch.setenv("TRACE_PATH", "unused")
    with pytest.raises(RuntimeError, match="model unavailable"):
        main.main()
