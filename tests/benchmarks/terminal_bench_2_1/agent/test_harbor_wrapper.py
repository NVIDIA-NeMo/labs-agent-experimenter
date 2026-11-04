# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install the baseline without task Python and forward model settings safely."""

import importlib
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from harbor.models.agent.context import AgentContext

from experimenter.harbor_bridge import trusted_agent
from experimenter.harbor_bridge.trusted_agent import TrustedCandidateAgent

wrapper = importlib.import_module("benchmarks.terminal-bench-2-1.baselines.nooa.harbor_wrapper")


class Environment:
    default_user = "root"

    def __init__(self, platform: str = "Linux\nx86_64\n", failed_platform: bool = False) -> None:
        self.platform = platform
        self.failed_platform = failed_platform
        self.commands: list[dict[str, object]] = []
        self.uploads: dict[str, bytes] = {}

    async def exec(self, command: str, **kwargs: object) -> SimpleNamespace:
        self.commands.append({"command": command, **kwargs})
        platform = command == "uname -s && uname -m"
        return SimpleNamespace(
            return_code=int(platform and self.failed_platform),
            stdout=self.platform if platform else "",
            stderr="platform failed" if platform and self.failed_platform else "",
        )

    async def upload_file(self, source: Path, destination: str) -> None:
        self.uploads[destination] = source.read_bytes()


@pytest.fixture
def agent(tmp_path: Path) -> object:
    (tmp_path / "logs").mkdir()
    return wrapper.WrappedAgent(
        logs_dir=tmp_path / "logs",
        model_name="openai/test-model",
        extra_env={"AUT_REASONING_EFFORT": "high", "INFERENCE_BASE_URL": "https://test.example/v1"},
    )


async def test_locked_runtime_installation_is_independent_of_task_python(
    agent: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = tmp_path / "uv"
    binary.write_bytes(b"synthetic uv")
    monkeypatch.setattr(trusted_agent, "_cached_uv_binary", lambda architecture: binary)
    source = tmp_path / "agent"
    shutil.copytree(agent.candidate_dir, source)
    (source / ".env.local").write_text("INFERENCE_API_KEY=synthetic-key\n")
    monkeypatch.setattr(wrapper.WrappedAgent, "candidate_dir", source)
    environment = Environment()
    assert agent.name() == "agent-0"
    assert agent.version() == "1.0.0"
    await agent.install(environment)
    assert set(environment.uploads) == {trusted_agent.REMOTE_UV} | {
        f"/workspace/agents/agent-0/{name}" for name in agent.candidate_files
    }
    [install] = [call for call in environment.commands if "sync --project" in call["command"]]
    assert "--python 3.13 --frozen --no-dev" in install["command"]
    assert install["env"] == agent._runtime_env()
    assert "pip install" not in install["command"]
    assert "/app" not in install["command"]
    assert any("chmod -R a+rwX /workspace/agents/agent-0" in call["command"] for call in environment.commands)
    assert agent.install.__func__ is TrustedCandidateAgent.install


@pytest.mark.parametrize(
    "platform,failed,match",
    [
        ("Linux\nx86_64", True, "platform failed"),
        ("Darwin\narm64", False, "Linux task"),
        ("Linux", False, "Linux task"),
        ("Linux\nriscv64", False, "Unsupported"),
    ],
    ids=["failed-detection", "non-linux", "incomplete-platform", "unsupported-architecture"],
)
async def test_install_reports_unsupported_platform(agent: object, platform: str, failed: bool, match: str) -> None:
    with pytest.raises(RuntimeError, match=match):
        await agent.install(Environment(platform, failed))


@pytest.mark.parametrize(
    "model,host_model",
    [("openai/override", "openai/host-model"), (None, "openai/host-model"), (None, None)],
    ids=["model-override", "host-model", "missing-model"],
)
async def test_run_preserves_task_workdir_and_uses_canonical_paths(
    agent: object, monkeypatch: pytest.MonkeyPatch, model: str | None, host_model: str | None
) -> None:
    monkeypatch.setenv("INFERENCE_API_KEY", "synthetic-key")
    monkeypatch.delenv("AUT_MODEL_NAME", raising=False)
    if host_model is not None:
        monkeypatch.setenv("AUT_MODEL_NAME", host_model)
    agent.model_name = model
    environment = Environment()
    context = AgentContext()
    await agent.run("\nTask instruction\n", environment, context)
    [execution] = [call for call in environment.commands if "-m main" in call["command"]]
    assert execution["cwd"] is None
    assert execution["env"]["INFERENCE_API_KEY"] == "synthetic-key"
    assert execution["env"]["AUT_REASONING_EFFORT"] == "high"
    assert execution["env"]["PYTHONPATH"] == "/workspace/agents/agent-0"
    assert execution["env"]["EXPERIMENTER_AGENT_ROOT"] == "/workspace/agents/agent-0"
    assert execution["env"]["EXPERIMENTER_AGENT_PYTHON"] == "/installed-agent/venv/bin/python"
    assert execution["env"]["EXPERIMENTER_INPUT_DIR"] == "/workspace/input"
    assert execution["env"]["ARTIFACTS_DIR"] == "/workspace/artifacts"
    assert execution["env"]["TRACE_DIR"] == "/workspace/traces"
    assert execution["env"].get("AUT_MODEL_NAME") == (model or host_model)
    assert execution["timeout_sec"] is None
    assert "synthetic-key" not in execution["command"]
    assert "synthetic-key" not in (agent.logs_dir / "instruction.md").read_text()
    assert environment.uploads["/workspace/input/instruction.md"] == b"Task instruction"
    assert "--trace-path /workspace/traces/trace.jsonl" in execution["command"]
    assert context.metadata == {"stdout": "", "stderr": "", "returncode": 0}


async def test_baseline_and_candidate_share_installation_and_execution(
    agent: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = tmp_path / "uv"
    binary.write_bytes(b"synthetic uv")
    monkeypatch.setattr(trusted_agent, "_cached_uv_binary", lambda architecture: binary)
    monkeypatch.setenv("INFERENCE_API_KEY", "synthetic-key")
    candidate_type = type(
        "ComparisonCandidate",
        (TrustedCandidateAgent,),
        {"candidate_dir": agent.candidate_dir, "candidate_label": "agent-0"},
    )
    candidate = candidate_type(logs_dir=tmp_path / "logs", model_name=agent.model_name, extra_env=agent.extra_env)
    baseline_environment, candidate_environment = Environment(), Environment()
    await agent.install(baseline_environment)
    await candidate.install(candidate_environment)
    baseline_install = [call for call in baseline_environment.commands if "sync --project" in call["command"]]
    candidate_install = [call for call in candidate_environment.commands if "sync --project" in call["command"]]
    assert baseline_install == candidate_install
    assert agent._execution_env() == candidate._execution_env()

    baseline_context, candidate_context = AgentContext(), AgentContext()
    await agent.run("Task instruction", baseline_environment, baseline_context)
    await candidate.run("Task instruction", candidate_environment, candidate_context)
    [baseline_run] = [call for call in baseline_environment.commands if "-m main" in call["command"]]
    [candidate_run] = [call for call in candidate_environment.commands if "-m main" in call["command"]]
    assert baseline_run["command"] == candidate_run["command"]
    assert baseline_run["timeout_sec"] is None
    assert candidate_run["timeout_sec"] == trusted_agent.CANDIDATE_RUN_TIMEOUT_SEC
    assert baseline_context.metadata == candidate_context.metadata
    assert "cp -r /workspace/artifacts/. /logs/artifacts/output/" in baseline_run["command"]
    assert "/logs/artifacts/traces" not in baseline_run["command"]


async def test_missing_model_credential_fails_before_execution(agent: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INFERENCE_API_KEY", raising=False)
    environment = Environment()
    with pytest.raises(RuntimeError, match="INFERENCE_API_KEY is required"):
        await agent.run("question", environment, AgentContext())
    assert not environment.commands


async def test_prompt_template_is_rendered_once_before_baseline_trimming(
    agent: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INFERENCE_API_KEY", "synthetic-key")
    instructions: list[str] = []

    def render(instruction: str) -> str:
        instructions.append(instruction)
        return f"\nPREFIX:{instruction}:SUFFIX\n"

    monkeypatch.setattr(agent, "render_instruction", render)
    environment = Environment()
    await agent.run("\nTask instruction\n", environment, AgentContext())
    assert instructions == ["\nTask instruction\n"]
    assert environment.uploads["/workspace/input/instruction.md"] == b"PREFIX:\nTask instruction\n:SUFFIX"
