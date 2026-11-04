# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise baseline instructions through NOOA's real runtime and model input."""

import runpy
from pathlib import Path

import pytest
from nooa import Agent
from nooa.mcp import MCPManager
from nooa.strategies.prefill import PrefillTruncationWarning
from nooa.unifiedllm import FakeLLMClient

ROOT = Path(__file__).resolve().parents[2]


class RuntimeTools:
    async def start_conversation(self) -> str:
        return "First customer message"

    async def start_game(self) -> dict[str, object]:
        return {"task_description": "Test game", "state": {"done": False, "legal_actions": ["wait"]}}


@pytest.mark.parametrize(
    ("benchmark", "class_name", "result"),
    [
        ("dabstep", "DABstepAgent", "done"),
        ("terminal-bench-2-1", "TerminalAgent", "done"),
        ("tau-banking", "Tau2Agent", None),
        ("digbench", "DigbenchAgent", None),
        ("dataspace", "Codeact", None),
    ],
)
@pytest.mark.parametrize("keyword", [False, True], ids=["positional", "keyword"])
async def test_full_instruction_reaches_baseline_model(
    benchmark: str,
    class_name: str,
    result: str | None,
    keyword: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeLLMClient.with_tool_call("execute_python", {"code": f"return_result({result!r})"}, strict_exhaustion=True)
    monkeypatch.setenv("AUT_MODEL_NAME", "test-model")
    monkeypatch.setenv("INFERENCE_API_KEY", "synthetic-key")
    monkeypatch.setenv("INFERENCE_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("TRACE_PATH", str(tmp_path / "trace.jsonl"))
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    monkeypatch.setattr("nooa.unifiedllm.CompletionClient", lambda **kwargs: llm)
    monkeypatch.setattr("nooa.tracing.enable_tracing", lambda **kwargs: None)
    monkeypatch.setattr(MCPManager, "create_from_server", lambda *args, **kwargs: RuntimeTools())
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks/digbench/baselines/nooa"))
    namespace = runpy.run_path(str(ROOT / "benchmarks" / benchmark / "baselines/nooa/agent.py"))
    agent = namespace[class_name]()
    # The middle lies outside both head and tail windows of the default 2,000-char limit.
    instruction = "BEGIN " + "a" * 4_000 + " MIDDLE-SENTINEL " + "b" * 4_000 + " END"
    try:
        actual = await agent.solve(instruction=instruction) if keyword else await agent.solve(instruction)
        assert actual == result
        messages = str(llm.calls[0].messages)
        assert instruction in messages
        assert f"str(len={len(instruction)}" not in messages
        assert "instruction" not in agent.context
    finally:
        await agent.shell.close()
        await agent.aclose()


async def test_unannotated_instruction_is_still_truncated() -> None:
    """Ensure the baseline tests would detect losing the annotation."""
    llm = FakeLLMClient.with_tool_call("execute_python", {"code": "return_result('done')"}, strict_exhaustion=True)

    class PlainAgent(Agent, llm=llm):
        async def solve(self, instruction: str) -> str: ...

    agent = PlainAgent()
    instruction = "a" * 4_000 + " MIDDLE-SENTINEL " + "b" * 4_000
    try:
        with pytest.warns(PrefillTruncationWarning, match="max_string"):
            assert await agent.solve(instruction=instruction) == "done"
        assert "MIDDLE-SENTINEL" not in str(llm.calls[0].messages)
    finally:
        await agent.aclose()
