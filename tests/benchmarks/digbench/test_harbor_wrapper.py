# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen Terra wrapper failures retain their error; offline verification restores scores."""

import functools
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor import AgentContext
from harbor.models.task.config import TaskConfig
from harbor.trial.single_step import SingleStepTrial

wrapper = importlib.import_module("benchmarks.digbench.baselines.nooa.harbor_wrapper")
verifier = importlib.import_module("benchmarks.digbench.task-template.tests.evaluate")


class Environment:
    def __init__(self, return_code: int) -> None:
        self.return_code = return_code
        self.task_env_config = SimpleNamespace(
            mcp_servers=[SimpleNamespace(name="digbench-runtime", url="http://runtime.example.test/mcp")]
        )

    async def exec(self, command: str, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(return_code=self.return_code, stdout="agent output", stderr="")

    async def upload_file(self, source: Path, destination: str) -> None:
        assert source.read_text() == "Play the game."

    async def download_dir(self, source: str, destination: str) -> None:
        (Path(destination) / "trace.jsonl").write_text('{"resourceSpans":[]}\n')


@pytest.mark.parametrize("return_code", [0, 1, 137], ids=["success", "agent-error", "agent-killed"])
async def test_frozen_agent_exit_allows_original_verifier_recovery(tmp_path: Path, return_code: int) -> None:
    agent = wrapper.WrappedAgent(logs_dir=tmp_path / "logs", model_name="openai/test-model", extra_env={})
    environment = Environment(return_code)
    context = AgentContext()
    exceptions: list[Exception] = []
    state = tmp_path / "digbench_state.json"
    state.write_text(json.dumps({"game": "P-1", "state": {"level": 3, "max_level": 4, "status": "playing"}}))
    reward_path = tmp_path / "verifier/reward.json"
    result_path = tmp_path / "verifier/result.json"

    async def run_agent_phase(**kwargs: object) -> None:
        await agent.run("Play the game.", environment, context)

    async def run_verifier() -> None:
        verifier.write_outputs(state_path=state, expected_game="P-1", reward_path=reward_path, result_path=result_path)

    trial = SimpleNamespace(
        task=SimpleNamespace(config=TaskConfig(), instruction="Play the game."),
        result=SimpleNamespace(agent_result=context),
        _agent_timeout_sec=7200.0,
        _run_agent_phase=run_agent_phase,
        _record_exception=exceptions.append,
        _sync_agent_output=AsyncMock(),
        _upload_agent_logs=AsyncMock(),
        _collect_artifacts=AsyncMock(),
        _stop_agent_environment=AsyncMock(),
        _run_verifier=run_verifier,
    )
    trial._run_agent = functools.partial(SingleStepTrial._run_agent, trial)
    if return_code:
        with pytest.raises(RuntimeError, match=f"Agent process failed with exit code {return_code}:") as failure:
            await SingleStepTrial._run(trial)
        assert not reward_path.exists()
        # The outer Harbor trial records this failure. Replay only the frozen
        # verifier against its existing final state, without rerunning the AUT.
        exceptions.append(failure.value)
        await SingleStepTrial._recover_outputs(trial)
        await run_verifier()
    else:
        await SingleStepTrial._run(trial)

    assert json.loads(reward_path.read_text()) == {"reward": 0.0, "levels_beaten": 2.0, "progress": 0.5}
    assert json.loads(result_path.read_text())["status"] == "scored"
    assert context.metadata["returncode"] == return_code
    assert len(exceptions) == int(return_code != 0)
    if exceptions:
        assert type(exceptions[0]) is RuntimeError
    assert trial._sync_agent_output.await_count == (2 if return_code else 1)
    trial._collect_artifacts.assert_awaited_once()


async def test_missing_runtime_remains_an_infrastructure_error(tmp_path: Path) -> None:
    agent = wrapper.WrappedAgent(logs_dir=tmp_path / "logs", model_name="openai/test-model", extra_env={})
    environment = Environment(0)
    environment.task_env_config.mcp_servers = []
    with pytest.raises(RuntimeError, match="does not expose"):
        await agent.run("Play the game.", environment, AgentContext())
