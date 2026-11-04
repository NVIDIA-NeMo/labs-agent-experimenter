# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The imported agents must honor the local evaluation boundary without running models."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
from harbor import AgentContext
from test_benchmark_baselines import ExecResult, TaskEnvironment

ROOT = Path(__file__).resolve().parents[1]


def _wrapper(benchmark: str) -> ModuleType:
    path = ROOT / "benchmarks" / benchmark / "baselines/langchain/harbor_wrapper.py"
    spec = importlib.util.spec_from_file_location(f"{benchmark}_langchain_wrapper", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("benchmark", ["dabstep", "gaia2"])
async def test_locked_setup_and_explicit_model_environment(
    benchmark: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _wrapper(benchmark)
    folder = tmp_path / "agent"
    folder.mkdir()
    for name in ("main.py", "pyproject.toml", "uv.lock", ".env", ".env.local"):
        (folder / name).write_text("fixture")
    monkeypatch.setattr(module, "AGENT_DIR", folder)
    agent = module.WrappedAgent(
        logs_dir=tmp_path / "logs", model_name="openai/test-model", extra_env={"AUT_REASONING_EFFORT": "high"}
    )
    environment = TaskEnvironment("are")
    if benchmark == "dabstep":

        async def download_traces(source: str, destination: str) -> None:
            payload = {"resourceSpans": [{"scopeSpans": [{"spans": [{"attributes": []}]}]}]}
            (Path(destination) / "trace.jsonl").write_text(json.dumps(payload) + "\n")

        monkeypatch.setattr(environment, "download_dir", download_traces)
    await agent.setup(environment)
    assert not any(".env" in path for path in environment.uploaded)
    assert any("uv sync" in command and "--frozen" in command for command, _ in environment.commands)
    assert all("pip install" not in command for command, _ in environment.commands)
    await agent.run("Solve the task.", environment, AgentContext())
    commands = [(command, env) for command, env in environment.commands if "--trace-path" in command]
    assert len(commands) == 1
    command, env = commands[0]
    assert "--frozen" in command
    assert "/workspace/traces/trace.jsonl" in command
    assert env["AUT_MODEL_NAME"] == "openai/test-model"
    assert env["AUT_REASONING_EFFORT"] == "high"
    if benchmark == "gaia2":
        assert env["ARE_MCP_URL"] == "http://localhost:8000/mcp"


@pytest.mark.parametrize("benchmark", ["dabstep", "gaia2"])
async def test_agent_process_failures_are_not_reported_as_success(benchmark: str, tmp_path: Path) -> None:
    module = _wrapper(benchmark)

    class FailedProcessEnvironment(TaskEnvironment):
        async def exec(self, command: str, env: dict[str, str] | None = None, user: str | None = None) -> ExecResult:
            return ExecResult(return_code=1, stderr="agent failed")

    agent = module.WrappedAgent(logs_dir=tmp_path / "logs", model_name="test")
    with pytest.raises(RuntimeError, match="agent failed"):
        await agent.run("Solve the task.", FailedProcessEnvironment("are"), AgentContext())
