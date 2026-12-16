# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from nooa.errors import GenerationError
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

from experimenter.entities import Task
from experimenter.experimenter.components import cache
from experimenter.experimenter.components.rationalizer import (
    Rationale,
    RationaleStep,
    Rationalizer,
    RationalizerConfig,
    TaskShellTools,
    _rationale_cache_key,
)


def _solution() -> Rationale:
    return Rationale(
        task_name="task-1",
        steps=[RationaleStep(thought="The task asks for an answer.", action="Answer.", observation="Solved.")],
    )


@pytest.mark.parametrize("stage", ["solve", "verify"], ids=["unsolved", "unverified"])
@pytest.mark.parametrize("empty", [False, True], ids=["no-solution", "empty-trajectory"])
async def test_unsuccessful_rationalization_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, empty: bool
) -> None:
    agent = Rationalizer(workspace=tmp_path, llm=FakeLLMClient())
    shell = AsyncMock()
    monkeypatch.setattr(TaskShellTools, "create", AsyncMock(return_value=shell))
    solve = AsyncMock(return_value=_solution())
    verify = AsyncMock(return_value=_solution())
    failed = solve if stage == "solve" else verify
    failed.return_value = Rationale(task_name="task-1") if empty else None
    monkeypatch.setitem(agent.__dict__, "solve", solve)
    monkeypatch.setitem(agent.__dict__, "verify", verify)

    with pytest.raises(ValueError, match=f"could not {stage} task 'task-1'; no rationale created"):
        await agent.run(Task(id="task-1"))

    assert not (tmp_path / "eval-and-optimize" / "cache").exists()
    shell.close.assert_awaited_once()
    if stage == "solve":
        verify.assert_not_awaited()


@pytest.mark.parametrize("with_ethos", [False, True], ids=["without-ethos", "with-ethos"])
async def test_verified_solution_is_cached_and_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_ethos: bool
) -> None:
    agent = Rationalizer(workspace=tmp_path, llm=FakeLLMClient())
    shell = AsyncMock()
    create = AsyncMock(return_value=shell)
    monkeypatch.setattr(TaskShellTools, "create", create)
    draft = _solution()
    verified = _solution()
    verified.steps[0].observation = "Verified solution."
    solve = AsyncMock(return_value=draft)
    verify = AsyncMock(return_value=verified)
    monkeypatch.setitem(agent.__dict__, "solve", solve)
    monkeypatch.setitem(agent.__dict__, "verify", verify)
    task = Task(id="task-1")
    ethos = tmp_path / "ETHOS.md" if with_ethos else None
    if ethos is not None:
        ethos.write_text("Task tools and contract.")

    assert await agent.run(task, ethos=ethos) == verified
    if ethos is None:
        assert cache.load(tmp_path, _rationale_cache_key(task.id, ""), Rationale) == verified
    assert await agent.run(task, ethos=ethos) == verified
    solve.assert_awaited_once_with(task, ethos=ethos)
    verify.assert_awaited_once_with(task, draft, ethos=ethos)
    create.assert_awaited_once()
    shell.close.assert_awaited_once()


@pytest.mark.parametrize("stage", ["solve", "verify"], ids=["solver-error", "verifier-error"])
@pytest.mark.parametrize("close_fails", [False, True], ids=["cleanup-succeeds", "cleanup-fails"])
async def test_rationalization_error_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, close_fails: bool
) -> None:
    agent = Rationalizer(workspace=tmp_path, llm=FakeLLMClient())
    shell = AsyncMock()
    if close_fails:
        shell.close.side_effect = RuntimeError("Cleanup failed")
    monkeypatch.setattr(TaskShellTools, "create", AsyncMock(return_value=shell))
    monkeypatch.setitem(agent.__dict__, "solve", AsyncMock(return_value=_solution()))
    monkeypatch.setitem(agent.__dict__, "verify", AsyncMock(return_value=_solution()))
    failure = RuntimeError("Could not complete the live task")
    monkeypatch.setitem(agent.__dict__, stage, AsyncMock(side_effect=failure))

    with pytest.raises(RuntimeError, match="Could not complete the live task") as caught:
        await agent.run(Task(id="task-1"))

    assert caught.value is failure
    assert not (tmp_path / "eval-and-optimize" / "cache").exists()
    shell.close.assert_awaited_once()


@pytest.mark.parametrize("stage", ["solve", "verify"], ids=["solver-abstains", "verifier-abstains"])
async def test_agentic_method_can_report_no_solution(tmp_path: Path, stage: str) -> None:
    model = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                raw_response=None,
                parts=(
                    ToolCall(id="abstain", name="execute_python", arguments='{"code": "return_result(result=None)"}'),
                ),
                finish_reason="tool_calls",
            )
        ]
    )
    agent = Rationalizer(workspace=tmp_path, llm=model)
    task = Task(id="task-1")

    if stage == "solve":
        result = await agent.solve(task)
    else:
        result = await agent.verify(task, _solution())

    assert result is None
    assert model.call_count == 1


@pytest.mark.parametrize("max_iterations", [50, 300], ids=["historical-default", "larger-budget"])
async def test_solve_uses_instance_budget_beyond_historical_limit(tmp_path: Path, max_iterations: int) -> None:
    responses = [
        LLMResponse(
            raw_response=None,
            parts=(ToolCall(id=f"step-{index}", name="execute_python", arguments='{"code": "print(1)"}'),),
            finish_reason="tool_calls",
        )
        for index in range(51)
    ]
    responses.append(
        LLMResponse(
            raw_response=None,
            parts=(ToolCall(id="finish", name="execute_python", arguments='{"code": "return_result(result=None)"}'),),
            finish_reason="tool_calls",
        )
    )
    model = FakeLLMClient(scripted_responses=responses)
    config = None if max_iterations == 50 else RationalizerConfig(max_solve_iterations=max_iterations)
    agent = Rationalizer(workspace=tmp_path, config=config, llm=model)

    if max_iterations == 50:
        with pytest.raises(GenerationError, match="Generation failed after 50 iterations"):
            await agent.solve(Task(id="task-1"))
        assert model.call_count == 50
    else:
        assert await agent.solve(Task(id="task-1")) is None
        assert model.call_count == 52
