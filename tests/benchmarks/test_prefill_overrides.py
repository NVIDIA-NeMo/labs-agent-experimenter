# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify NOOA's resolved prefill settings in prompt previews and LLM requests."""

import warnings
from typing import Annotated

import pytest
from nooa import Agent, CodeActStrategy, spec, strategy
from nooa.config.truncation_config import CaptureConfig, FormatConfig, TruncationConfig
from nooa.prompts import build_prompt_data
from nooa.strategies.prefill import PrefillTruncationWarning
from nooa.strategies.pure_python import PurePythonStrategy
from nooa.unifiedllm import FakeLLMClient


@pytest.mark.parametrize("strategy_type", [CodeActStrategy, PurePythonStrategy])
@pytest.mark.parametrize("parameter_override", [False, True], ids=["method-limit", "parameter-precedence"])
async def test_resolved_prefill_override_reaches_model(
    strategy_type: type[CodeActStrategy] | type[PurePythonStrategy], parameter_override: bool
) -> None:
    llm = (
        FakeLLMClient.with_tool_call(
            "execute_python", {"code": "return_result(len(instruction))"}, strict_exhaustion=True
        )
        if strategy_type is CodeActStrategy
        else FakeLLMClient.with_code_responses(["return len(instruction)"], strict_exhaustion=True)
    )
    config = TruncationConfig(prefill_format=FormatConfig(max_string=40 if parameter_override else 90_000))

    class OverrideAgent(Agent, llm=llm):
        @strategy(strategy_type(), truncation=config)
        async def method_limit(self, instruction: str) -> int:
            """Return the instruction length."""
            ...

        @strategy(strategy_type(), truncation=config)
        async def parameter_limit(self, instruction: Annotated[str, spec(max_string=None)]) -> int:
            """Return the instruction length."""
            ...

    agent = OverrideAgent()
    method = agent.parameter_limit if parameter_override else agent.method_limit
    instruction = "BEGIN " + "a" * 4_000 + " MIDDLE-SENTINEL " + "b" * 4_000 + " END"
    try:
        preview = await build_prompt_data(method, instruction=instruction)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert await method(instruction=instruction) == len(instruction)
        expected = "None" if parameter_override else "90000"
        assert (
            instruction in str(llm.calls[0].messages),
            f"max_string={expected}" in (preview.inspect_prefill or ""),
        ) == (True, True)
        assert not [item for item in caught if item.category.__name__ == "PrefillTruncationWarning"]
    finally:
        await agent.aclose()


@pytest.mark.parametrize("strategy_type", [CodeActStrategy, PurePythonStrategy])
@pytest.mark.parametrize("capture_limit", [False, True], ids=["format-warning", "capture-warning"])
async def test_prefill_omissions_warn_developer_only(
    strategy_type: type[CodeActStrategy] | type[PurePythonStrategy], capture_limit: bool
) -> None:
    llm = (
        FakeLLMClient.with_tool_call(
            "execute_python", {"code": "return_result(len(instruction))"}, strict_exhaustion=True
        )
        if strategy_type is CodeActStrategy
        else FakeLLMClient.with_code_responses(["return len(instruction)"], strict_exhaustion=True)
    )
    config = TruncationConfig(
        prefill_format=FormatConfig(max_string=None if capture_limit else 40),
        capture=CaptureConfig(max_stdout=500 if capture_limit else 50_000),
    )

    class LimitedAgent(Agent, llm=llm):
        @strategy(strategy_type(), truncation=config)
        async def solve(self, instruction: str) -> int:
            """Return the instruction length."""
            ...

    agent = LimitedAgent()
    instruction = "a" * 4_000 + " MIDDLE-SENTINEL " + "b" * 4_000
    try:
        reason = "capture.max_stdout" if capture_limit else "max_string"
        with pytest.warns(PrefillTruncationWarning, match=reason) as caught:
            # The complete argument remains available even when its printed preview is clipped.
            assert await agent.solve(instruction=instruction) == len(instruction)
        assert len(caught) == 1
        messages = str(llm.calls[0].messages)
        assert "MIDDLE-SENTINEL" not in messages
        assert "Input inspection prefill for" not in messages
        assert str(caught[0].message) not in messages
    finally:
        await agent.aclose()
