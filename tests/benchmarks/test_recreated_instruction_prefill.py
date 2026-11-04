# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise recreated baseline instructions through NOOA's model input."""

import runpy
import tomllib
from pathlib import Path

import pytest
from nooa.mcp import MCPManager
from nooa.unifiedllm import FakeLLMClient

ROOT = Path(__file__).resolve().parents[2]
NOOA_REVISION = "54fe49c1d2360643439c287e9a25d9bf3178df2e"

_PROJECTS = [
    ROOT / "pyproject.toml",
    *sorted((ROOT / "benchmarks").glob("*/baselines/*/pyproject.toml")),
    *sorted((ROOT / "benchmarks").glob("*/agent/pyproject.toml")),
    ROOT / "tests/experimenter/fixtures/coder_repair_e2e/agent/pyproject.toml",
]


@pytest.mark.parametrize("path", _PROJECTS, ids=lambda path: path.relative_to(ROOT).parent.as_posix())
def test_maintained_projects_share_verified_nooa_source(path: Path) -> None:
    project = tomllib.loads(path.read_text())
    dependencies = project["project"]["dependencies"]
    dependency = next(value for value in dependencies if value.startswith("nooa"))
    source = project.get("tool", {}).get("uv", {}).get("sources", {}).get("nooa", {})
    assert NOOA_REVISION in source.get("url", dependency)
    lock_path = path.with_name("uv.lock")
    if path.is_relative_to(ROOT / "benchmarks") or path.parent == ROOT:
        lock = tomllib.loads(lock_path.read_text())
        nooa = next(package for package in lock["package"] if package["name"] == "nooa")
        assert NOOA_REVISION in nooa["source"]["url"]


@pytest.mark.parametrize("benchmark", ["gaia2", "dataspace"])
def test_recreated_agent_and_lock_use_verified_nooa_revision(benchmark: str) -> None:
    project = ROOT / "benchmarks" / benchmark / "agent"
    pyproject = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))
    assert NOOA_REVISION in pyproject["tool"]["uv"]["sources"]["nooa"]["url"]
    nooa = next(package for package in lock["package"] if package["name"] == "nooa")
    assert NOOA_REVISION in nooa["source"]["url"]


@pytest.mark.parametrize(
    ("benchmark", "class_name", "duplicate_context_key"),
    [
        ("gaia2", "Gaia2Agent", "harbor_instruction"),
        ("dataspace", "DataspaceAgent", "instruction"),
    ],
)
@pytest.mark.parametrize("keyword", [False, True], ids=["positional", "keyword"])
async def test_full_instruction_reaches_recreated_baseline_model(
    benchmark: str,
    class_name: str,
    duplicate_context_key: str,
    keyword: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeLLMClient.with_tool_call("execute_python", {"code": "return_result(None)"})
    runtime_urls: list[str] = []
    monkeypatch.setenv("AUT_MODEL_NAME", "test-model")
    monkeypatch.setenv("INFERENCE_API_KEY", "synthetic-key")
    monkeypatch.setenv("INFERENCE_BASE_URL", "https://inference.example.test/v1")
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    monkeypatch.setattr("nooa.unifiedllm.CompletionClient", lambda **kwargs: llm)
    monkeypatch.setattr("nooa.tracing.enable_tracing", lambda **kwargs: None)
    monkeypatch.setattr(
        MCPManager,
        "create_from_server",
        lambda *args, **kwargs: runtime_urls.append(kwargs["url"]) or object(),
    )

    namespace = runpy.run_path(str(ROOT / "benchmarks" / benchmark / "agent/agent.py"))
    agent = namespace[class_name]()
    if benchmark == "gaia2":
        assert runtime_urls == ["http://localhost:8000/mcp/"]
    instruction = "BEGIN " + "a" * 4_000 + " MIDDLE-SENTINEL " + "b" * 4_000 + " END"
    try:
        actual = await agent.solve(instruction=instruction) if keyword else await agent.solve(instruction)
        assert actual is None
        messages = str(llm.last_messages)
        assert instruction in messages
        assert f"str(len={len(instruction)}" not in messages
        assert duplicate_context_key not in agent.context
    finally:
        await agent.shell.close()
        await agent.aclose()
