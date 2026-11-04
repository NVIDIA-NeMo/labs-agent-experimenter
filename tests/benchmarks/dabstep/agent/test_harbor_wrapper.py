# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the standalone agent's Harbor boundary without external services."""

import json
from pathlib import Path

import pytest
from harbor import AgentContext
from test_benchmark_baselines import ExecResult, TaskEnvironment

from benchmarks.dabstep.baselines.nooa import harbor_wrapper as wrapper


@pytest.fixture
def agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> wrapper.WrappedAgent:
    folder = tmp_path / "agent"
    folder.mkdir()
    for name in ("main.py", "uv.lock", "pyproject.toml", ".env.local", "output.log", ".env"):
        (folder / name).write_text("fixture\n")
    (folder / "tools").mkdir()
    (folder / "__pycache__").mkdir()
    (folder / "missing-target").symlink_to(folder / "absent")
    monkeypatch.setattr(wrapper, "AGENT_DIR", folder)
    return wrapper.WrappedAgent(
        logs_dir=tmp_path / "logs", model_name="openai/test", extra_env={"AUT_REASONING_EFFORT": "high"}
    )


async def test_installs_locked_dependencies_and_forwards_only_explicit_settings(agent: wrapper.WrappedAgent) -> None:
    environment = TaskEnvironment("unrelated-runtime")
    context = AgentContext()
    assert agent.name() == "dabstep-nooa"
    assert agent.version() == "2.0.0"
    await agent.setup(environment)
    await agent.run("A question with 'quotes'.", environment, context)
    assert set(environment.uploaded) == {"main.py", "uv.lock", "pyproject.toml", "tools"}
    assert any("uv sync --frozen" in command for command, _ in environment.commands)
    [settings] = [env for command, env in environment.commands if "main.py" in command]
    assert settings == {"AUT_REASONING_EFFORT": "high", "AUT_MODEL_NAME": "openai/test"}
    assert context.metadata == {"stdout": "", "stderr": "", "returncode": 0, "metrics_error": None}
    assert context.n_input_tokens == context.n_output_tokens == context.n_cache_tokens == 0
    assert environment.downloaded == ["/workspace/traces"]


async def test_setup_reports_trace_directory_failure(
    agent: wrapper.WrappedAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = TaskEnvironment("unused")

    async def fail(*args: object, **kwargs: object) -> ExecResult:
        return ExecResult(return_code=1, stderr="permission denied")

    monkeypatch.setattr(environment, "exec", fail)
    with pytest.raises(RuntimeError, match="permission denied"):
        await agent.setup(environment)


async def test_setup_retries_and_reports_final_install_failure(
    agent: wrapper.WrappedAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = TaskEnvironment("unused")
    commands: list[str] = []
    sleeps: list[int] = []

    async def execute(command: str, **kwargs: object) -> ExecResult:
        commands.append(command)
        return ExecResult(return_code=1, stdout="dependency failure") if "uv sync" in command else ExecResult()

    async def sleep(seconds: int) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(environment, "exec", execute)
    monkeypatch.setattr(wrapper.asyncio, "sleep", sleep)
    with pytest.raises(RuntimeError, match="Installation failed after 3 attempts.*dependency failure"):
        await agent.setup(environment)
    assert sum("uv sync" in command for command in commands) == 3
    assert sleeps == [10, 10]


@pytest.mark.parametrize("failure", [False, True], ids=["missing-traces", "failed-agent"])
async def test_run_retains_process_and_trace_failure_evidence(
    agent: wrapper.WrappedAgent, monkeypatch: pytest.MonkeyPatch, failure: bool
) -> None:
    agent.model_name = None
    environment = TaskEnvironment("unused")
    commands: list[tuple[str, dict[str, str]]] = []

    async def execute(command: str, env: dict[str, str] | None = None) -> ExecResult:
        commands.append((command, env or {}))
        return ExecResult(return_code=1 if failure else 0, stderr="agent failed")

    async def download(*args: object) -> None:
        raise FileNotFoundError("missing")

    monkeypatch.setattr(environment, "exec", execute)
    monkeypatch.setattr(environment, "download_dir", download)
    context = AgentContext()
    if failure:
        with pytest.raises(RuntimeError, match="Agent process failed.*agent failed"):
            await agent.run("question", environment, context)
    else:
        await agent.run("question", environment, context)
    assert context.metadata["metrics_error"] == "Trace metrics unavailable: FileNotFoundError: missing"
    assert commands[0][1] == {"AUT_REASONING_EFFORT": "high"}
    assert context.metadata["returncode"] == int(failure)


def test_trace_metrics_count_only_llm_spans(tmp_path: Path) -> None:
    def span(kind: str, attributes: dict[str, dict[str, object]]) -> dict[str, object]:
        return {
            "attributes": [{"key": "openinference.span.kind", "value": {"stringValue": kind}}]
            + [{"key": key, "value": value} for key, value in attributes.items()]
        }

    spans = [
        span(
            "LLM",
            {
                "llm.token_count.prompt": {"intValue": "10"},
                "llm.token_count.completion": {"doubleValue": 2.0},
                "llm.token_count.prompt_details.cache_read": {"intValue": 3},
            },
        ),
        span("LLM", {}),
        span("TOOL", {"llm.token_count.prompt": {"intValue": 999}}),
    ]
    (tmp_path / "trace.jsonl").write_text(
        "\n" + json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}) + "\n"
    )
    assert wrapper.WrappedAgent._parse_trace_metrics(str(tmp_path)) == {
        "n_input_tokens": 10,
        "n_output_tokens": 2,
        "n_cache_tokens": 3,
    }


@pytest.mark.parametrize(
    "payload",
    [
        "invalid",
        json.dumps(
            {
                "resourceSpans": [
                    {
                        "scopeSpans": [
                            {
                                "spans": [
                                    {
                                        "attributes": [
                                            {"key": "openinference.span.kind", "value": {"stringValue": "LLM"}},
                                            {"key": "llm.token_count.prompt", "value": {"intValue": []}},
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                ]
            }
        ),
    ],
    ids=["invalid-json", "invalid-token-count"],
)
def test_invalid_trace_metrics_are_reported(tmp_path: Path, payload: str) -> None:
    (tmp_path / "trace.jsonl").write_text(payload)
    with pytest.raises(ValueError, match="Invalid trace data"):
        wrapper.WrappedAgent._parse_trace_metrics(str(tmp_path))


def test_missing_trace_metrics_are_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No JSONL traces"):
        wrapper.WrappedAgent._parse_trace_metrics(str(tmp_path))
