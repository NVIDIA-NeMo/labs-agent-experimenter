# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The supplied baselines must connect to tasks without private registry inputs."""

import importlib.util
import json
import runpy
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest
from harbor import AgentContext
from harbor.models.task.config import EnvironmentConfig, MCPServerConfig

from benchmarks.config import load_experiment_config
from benchmarks.registry import LocalBaselineMetadata, load_yaml_model
from experimenter.runtime_layout import TRACES_ROOT

ROOT = Path(__file__).resolve().parents[1]


def baseline_paths(benchmark: str) -> tuple[Path, Path]:
    """Resolve the source and specification selected by a maintained contract."""
    contract = load_experiment_config(ROOT / "experiments" / f"{benchmark}-experimenter.yaml")
    folder = contract.benchmark_path
    assert folder is not None
    metadata = load_yaml_model(folder / "baseline.yaml", LocalBaselineMetadata)
    variant = metadata.variants.get(contract.baselines[0])
    return (
        folder / (variant.source_path if variant else "agent"),
        folder / (variant.agent_spec_path if variant else "ETHOS.md"),
    )


@pytest.mark.parametrize(
    "benchmark", ["dabstep", "dataspace", "digbench", "gaia2", "tau-banking", "terminal-bench-2-1"]
)
def test_benchmark_agent_requires_model_before_creating_client(
    benchmark: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing run configuration must never silently select a different model."""
    monkeypatch.delenv("AUT_MODEL_NAME", raising=False)
    monkeypatch.setenv("TRACE_PATH", str(tmp_path / "traces/trace.jsonl"))
    monkeypatch.setattr("nooa.tracing.enable_tracing", lambda **kwargs: None)
    monkeypatch.setattr("nooa.tracing.exporters.jsonl", lambda **kwargs: None)

    def unexpected_client(**kwargs: object) -> None:
        raise AssertionError("Client must not be created without a configured model")

    monkeypatch.setattr("nooa.unifiedllm.CompletionClient", unexpected_client)
    agent_dir, _ = baseline_paths(benchmark)
    monkeypatch.syspath_prepend(str(agent_dir))
    expected_error = RuntimeError if benchmark == "dataspace" else KeyError
    with pytest.raises(expected_error, match="AUT_MODEL_NAME"):
        runpy.run_path(str(agent_dir / "agent.py"))


def load_wrapper(benchmark: str) -> ModuleType:
    agent_dir, _ = baseline_paths(benchmark)
    source = agent_dir / "harbor_wrapper.py"
    spec = importlib.util.spec_from_file_location(f"benchmark_wrapper_{benchmark}", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class ExecResult:
    return_code: int = 0
    stdout: str = ""
    stderr: str = ""


class TaskEnvironment:
    def __init__(self, runtime: str) -> None:
        self.task_env_config = EnvironmentConfig(
            mcp_servers=[MCPServerConfig(name=runtime, transport="streamable-http", url="http://localhost:8000/mcp")]
        )
        self.uploaded: list[str] = []
        self.commands: list[tuple[str, dict[str, str]]] = []
        self.downloaded: list[str] = []

    async def exec(
        self,
        command: str,
        env: dict[str, str] | None = None,
        user: str | None = None,
        cwd: str | None = None,
        timeout_sec: int | None = None,
    ) -> ExecResult:
        self.commands.append((command, env or {}))
        if "echo baked || echo cold" in command:
            return ExecResult(stdout="baked\n")
        return ExecResult()

    async def upload_file(self, source: Path, destination: str) -> None:
        self.uploaded.append(source.name)

    async def upload_dir(self, source: Path, destination: str) -> None:
        self.uploaded.append(source.name)

    async def download_dir(self, source: str, destination: str) -> None:
        self.downloaded.append(source)
        (Path(destination) / "trace.jsonl").write_text(json.dumps({"resourceSpans": []}) + "\n")


@pytest.mark.parametrize("benchmark", ["dataspace", "digbench", "gaia2", "tau-banking"])
def test_supplied_contract_selects_ids_from_one_local_dataset(benchmark: str) -> None:
    contract = load_experiment_config(ROOT / "experiments" / f"{benchmark}-experimenter.yaml")
    assert contract.benchmark_path == ROOT / "benchmarks" / benchmark
    agent_dir, specification = baseline_paths(benchmark)
    assert (agent_dir / "harbor_wrapper.py").is_file()
    assert specification.is_file()
    assert contract.profile.optimizer is not None
    assert contract.profile.optimizer.outcome_evaluator_config["import_path"] == "harbor_wrapper:WrappedAgent"
    counts = [len(getattr(contract.profile.tasks, role)) for role in ("train", "validation", "test")]
    expected_counts = {
        "dataspace": [27, 17, 16],
        "digbench": [9, 6, 6],
        "gaia2": [75, 65, 300],
        "tau-banking": [41, 28, 28],
    }
    assert counts == expected_counts[benchmark]


@pytest.mark.parametrize(
    ("benchmark", "runtime", "runtime_variable"),
    [
        ("digbench", "digbench-runtime", "DIGBENCH_RUNTIME_URL"),
        ("tau-banking", "tau3-runtime", "TAU3_RUNTIME_URL"),
    ],
)
@pytest.mark.asyncio
async def test_wrapper_installs_locked_agent_and_forwards_run_settings(
    benchmark: str, runtime: str, runtime_variable: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_wrapper(benchmark)
    agent_dir = tmp_path / "agent"
    shutil.copytree(module.AGENT_DIR, agent_dir)
    (agent_dir / ".env.local").write_text("INFERENCE_API_KEY=not-a-real-key\n")
    monkeypatch.setattr(module, "AGENT_DIR", agent_dir)
    monkeypatch.setenv("INFERENCE_API_KEY", "test-inference-key")
    monkeypatch.setenv("TAU_VERIFIER_TOKEN", "test-verifier-token")
    agent = module.WrappedAgent(
        logs_dir=tmp_path / "logs",
        model_name="openai/test-model",
        extra_env={"AUT_REASONING_EFFORT": "high", "TRACE_DIR": str(TRACES_ROOT)},
    )
    environment = TaskEnvironment(runtime)
    context = AgentContext()

    await agent.setup(environment)
    await agent.run("Follow the task policy.", environment, context)

    assert "pyproject.toml" in environment.uploaded
    assert "uv.lock" in environment.uploaded
    assert ".env.local" not in environment.uploaded
    assert any("uv sync --frozen" in command for command, _ in environment.commands)
    [run_env] = [env for _, env in environment.commands if runtime_variable in env]
    assert run_env[runtime_variable] == "http://localhost:8000/mcp"
    assert run_env["AUT_MODEL_NAME"] == "openai/test-model"
    assert run_env["AUT_REASONING_EFFORT"] == "high"
    assert "INFERENCE_API_KEY" not in run_env
    assert "TAU_VERIFIER_TOKEN" not in run_env
    assert environment.downloaded == [str(TRACES_ROOT)]
    assert context.metadata["returncode"] == 0
    assert context.metadata["metrics_error"] is None


@pytest.mark.asyncio
async def test_dataspace_wrapper_uploads_candidate_subdirectories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_wrapper("dataspace")
    agent_dir = tmp_path / "agent"
    shutil.copytree(module.AGENT_DIR, agent_dir, ignore=shutil.ignore_patterns(*module.SOURCE_EXCLUDES))
    helpers = agent_dir / "helpers"
    helpers.mkdir()
    (helpers / "analysis.py").write_text("VALUE = 1\n", encoding="utf-8")
    (helpers / ".env.local").write_text("SYNTHETIC_SECRET=excluded\n")
    (agent_dir / ".env.local").write_text("SYNTHETIC_SECRET=excluded\n")
    monkeypatch.setattr(module, "AGENT_DIR", agent_dir)
    agent = module.WrappedAgent(logs_dir=tmp_path / "logs", model_name="openai/test-model")
    environment = TaskEnvironment("unused")
    uploaded_source: dict[str, str] = {}

    async def upload_directory(source: Path, destination: str) -> None:
        environment.uploaded.append(source.name)
        uploaded_source.update(
            {path.relative_to(source).as_posix(): path.read_text() for path in source.rglob("*") if path.is_file()}
        )

    environment.upload_dir = upload_directory

    await agent.setup(environment)

    assert "helpers" in environment.uploaded
    assert uploaded_source == {"analysis.py": "VALUE = 1\n"}
    assert ".env.local" not in environment.uploaded
