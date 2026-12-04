# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline contracts for public-source GAIA2 preparation."""

import gzip
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from harbor.models.task.config import TaskConfig

from benchmarks.config import load_experiment_config

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks/gaia2"


@pytest.fixture(scope="module")
def prepare() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gaia2_prepare", BENCHMARK / "prepare.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def source_record() -> dict[str, str]:
    return {
        "id": "Example-1",
        "scenario_id": "scenario-1",
        "data": json.dumps(
            {
                "metadata": {"definition": {"tags": ["multi step"]}},
                "apps": [{"name": "Email"}],
                "events": [
                    {
                        "event_id": "user-1",
                        "event_type": "USER",
                        "action": {"args": [{"name": "content", "value": "Please help"}]},
                    },
                    {
                        "event_id": "agent-1",
                        "event_type": "AGENT",
                        "action": {
                            "app": "AgentUserInterface",
                            "function": "send_message_to_user",
                            "args": [{"name": "content", "value": "Done"}],
                        },
                    },
                ],
            }
        ),
    }


def templates() -> dict[str, str]:
    return {
        "instruction.md": "Task __SOURCE_ID__ (__CONFIG__)",
        "task.toml": """schema_version = "1.1"
[task]
name = "gaia2-cli/__SOURCE_ID__"
[metadata]
difficulty = "__DIFFICULTY__"
category = "__CATEGORY__"
tags = __TAGS_JSON__
[verifier]
network_mode = "public"
timeout_sec = 300.0
[verifier.env]
OPENAI_API_KEY = "${OPENAI_API_KEY}"
OPENAI_BASE_URL = "${OPENAI_BASE_URL:-https://openrouter.ai/api/v1}"
JUDGE_MODEL = "${JUDGE_MODEL:-openai/gpt-4o-mini}"
[agent]
network_mode = "public"
timeout_sec = 2400.0
[environment]
build_timeout_sec = 1800.0
cpus = 2
memory_mb = 4096
storage_mb = 20480
gpus = 0
[[environment.mcp_servers]]
name = "are"
transport = "streamable-http"
url = "http://are-sidecar:8000/mcp"
""",
        "environment/docker-compose.yaml": """services:
  are-sidecar:
    expose:
      - "8000"
    ports:
      - "8000:8000"
    volumes:
      - ./scenario.json:/scenario.json
""",
        "environment/are-sidecar/Dockerfile": (
            "RUN pip install --no-cache-dir fastmcp\n"
            'snapshot_download(\n    repo_id="example",\n    repo_type="dataset",\n)\n'
            "COPY are_mcp_server.py .\n"
        ),
        "environment/are-sidecar/are_mcp_server.py": (
            "from __future__ import annotations\n"
            "from dataclasses import asdict, is_dataclass\n"
            "from fastmcp import FastMCP\n"
            "from are.simulation.environment import Environment, EnvironmentConfig, EnvironmentType\n"
            'mcp = FastMCP("are-gaia2")\n'
            "scenario_json = SCENARIO_PATH.read_text()\n"
            "scenario.initialize()\n"
            'mcp.run(transport="streamable-http", host="0.0.0.0", port=port)\n'
        ),
        "tests/test.sh": "#!/bin/bash\n",
        "tests/llm_judge.py": "# judge\n",
    }


def test_source_revisions_and_template_inputs_are_immutable(prepare: ModuleType) -> None:
    revisions = (prepare.DATASET_REVISION, prepare.FILESYSTEM_REVISION, prepare.HARBOR_REVISION)
    assert all(len(value) == 40 and int(value, 16) >= 0 for value in revisions)
    assert len(prepare.HARBOR_FILES) == 7
    assert all(len(digest) == 64 and int(digest, 16) >= 0 for _, digest in prepare.HARBOR_FILES.values())


def test_invalid_cached_template_is_replaced_atomically(
    prepare: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"pinned template\n"
    digest = prepare.sha256(payload)
    monkeypatch.setattr(prepare, "HARBOR_FILES", {"instruction.md": ("instruction-cli.md", digest)})
    monkeypatch.setattr(prepare.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(payload))
    cached = tmp_path / "instruction-cli.md"
    cached.write_bytes(b"truncated")

    assert prepare.fetch_harbor_files(tmp_path) == {"instruction.md": payload.decode()}
    assert cached.read_bytes() == payload
    assert not cached.with_suffix(".md.partial").exists()


def test_metadata_ids_and_oracles_are_derived_from_source(prepare: ModuleType) -> None:
    item = prepare.metadata(source_record(), "execution")
    assert prepare.task_id("execution", item["source_id"]) == "gaia2-execution-example-1"
    assert item["tags"] == ["gaia2", "validation", "execution", "easy", "official", "multi-step"]
    answer, task, actions = prepare.oracle_artifacts(item["scenario_json"])
    assert answer == "Done"
    assert task == "User message 1:\nPlease help"
    assert actions[0]["function"] == "send_message_to_user"


def test_gzip_is_canonical_and_round_trips(prepare: ModuleType) -> None:
    compressed = prepare.deterministic_gzip(b"gaia2\n")
    assert compressed[4:8] == b"\0\0\0\0"
    assert compressed[9] == 3
    assert prepare.sha256(compressed) == "b1456531c1d0008e15485ac8c63e9d24d860a6259fdf3940b533e6e941ec9400"
    assert gzip.decompress(compressed) == b"gaia2\n"


def test_generated_task_is_valid_and_keeps_oracles_private(prepare: ModuleType, tmp_path: Path) -> None:
    destination = tmp_path / "gaia2-execution-example-1"
    prepare.write_task(destination, prepare.metadata(source_record(), "execution"), templates())
    config = TaskConfig.model_validate_toml((destination / "task.toml").read_text(encoding="utf-8"))
    assert config.task.name == "gaia2/Example-1"
    assert config.agent.network_mode.value == "allowlist"
    assert config.verifier.network_mode.value == "public"
    assert config.environment.env["INFERENCE_API_KEY"] == "${INFERENCE_API_KEY}"
    [runtime] = config.environment.mcp_servers
    assert str(runtime.url) == "http://localhost:8000/mcp/"
    compose = (destination / "environment/docker-compose.yaml").read_text(encoding="utf-8")
    assert "scenario.json.gz:/scenario.json.gz" in compose
    assert "expose:" not in compose
    assert "ports:" not in compose
    sidecar = (destination / "environment/are-sidecar/Dockerfile").read_text(encoding="utf-8")
    server = (destination / "environment/are-sidecar/are_mcp_server.py").read_text(encoding="utf-8")
    assert f"RUN pip install --no-cache-dir fastmcp=={prepare.FASTMCP_VERSION}\n" in sidecar
    assert "from fastmcp import FastMCP" in server
    assert "mcp.server.fastmcp" not in server
    assert 'mcp.run(transport="streamable-http", host="0.0.0.0", port=port)' in server
    assert 'gzip.open(SCENARIO_PATH, mode="rt", encoding="utf-8")' in server
    assert "initialize_scenario(scenario)" in server
    assert "from gaia2_runtime import ManualClockEnvironment as Environment" in server
    assert "COPY are_mcp_server.py gaia2_runtime.py ./" in sidecar
    assert (destination / "environment/are-sidecar/gaia2_runtime.py").read_bytes() == (
        BENCHMARK / "sidecar_runtime.py"
    ).read_bytes()
    assert gzip.open(destination / "environment/scenario.json.gz", "rt", encoding="utf-8").read().endswith("\n")
    assert (destination / "tests/oracle_answer.txt").read_text(encoding="utf-8") == "Done\n"
    assert not any("oracle" in path.name for path in (destination / "environment").rglob("*"))
    with pytest.raises(prepare.PreparationError, match="Refusing to overwrite"):
        prepare.write_task(destination, prepare.metadata(source_record(), "execution"), templates())


@pytest.mark.parametrize(
    ("relative", "missing", "message"),
    [
        pytest.param(
            "environment/are-sidecar/Dockerfile",
            "COPY are_mcp_server.py .",
            "server COPY",
            id="reject-changed-sidecar-copy",
        ),
        pytest.param(
            "environment/are-sidecar/are_mcp_server.py",
            "from are.simulation.environment import Environment, EnvironmentConfig, EnvironmentType",
            "environment import",
            id="reject-changed-environment-import",
        ),
        pytest.param(
            "environment/are-sidecar/are_mcp_server.py",
            "scenario.initialize()",
            "scenario initialization",
            id="reject-changed-scenario-initialization",
        ),
    ],
)
def test_sidecar_patch_requires_expected_template(
    prepare: ModuleType, relative: str, missing: str, message: str
) -> None:
    template = templates()[relative].replace(missing, "")
    with pytest.raises(prepare.PreparationError, match=message):
        prepare.adapt_harbor_file(relative, template)


@pytest.mark.parametrize(
    "runtime_state", ["missing", "outdated", "current"], ids=["legacy-task", "stale-runtime", "current-runtime"]
)
def test_resume_requires_current_sidecar(
    prepare: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime_state: str
) -> None:
    monkeypatch.setattr(prepare, "CONFIGURATIONS", ("adaptability",))
    monkeypatch.setattr(prepare, "EXPECTED_PER_CONFIGURATION", 1)
    monkeypatch.setattr(prepare, "records", lambda _: [source_record()])
    monkeypatch.setattr(prepare, "fetch_harbor_files", lambda _: templates())
    destination = tmp_path / "tasks" / "gaia2-adaptability-example-1"
    runtime = destination / "environment/are-sidecar/gaia2_runtime.py"
    runtime.parent.mkdir(parents=True)
    if runtime_state != "missing":
        runtime.write_bytes((BENCHMARK / "sidecar_runtime.py").read_bytes() if runtime_state == "current" else b"old")
    if runtime_state == "current":
        assert prepare.prepare(tmp_path / "tasks", tmp_path / "cache", None, True) == (0, 1)
    else:
        with pytest.raises(prepare.PreparationError, match="prepare into a new output directory"):
            prepare.prepare(tmp_path / "tasks", tmp_path / "cache", None, True)


@pytest.mark.integration
def test_sidecar_turns(prepare: ModuleType, tmp_path: Path) -> None:
    image = os.environ["GAIA2_SIDECAR_IMAGE"]
    cache = Path(os.environ["GAIA2_HARBOR_TEMPLATES"])
    events = []
    previous = None
    for index in range(3):
        identifier = f"user-{index}"
        events.append(
            {
                "class_name": "Event",
                "event_type": "USER",
                "event_time": 1000 + index * 2,
                "event_id": identifier,
                "dependencies": [previous] if previous else [],
                "event_relative_time": 1 if previous else 0,
                "action": {
                    "action_id": "",
                    "app": "AgentUserInterface",
                    "function": "send_message_to_agent",
                    "args": [
                        {
                            "name": "content",
                            "value": ["First", "Second", "Third"][index] + " request",
                            "value_type": "str",
                        }
                    ],
                },
            }
        )
        previous = f"oracle-{index}"
        events.append(
            {
                "class_name": "OracleEvent",
                "event_type": "AGENT",
                "event_time": 1001 + index * 2,
                "event_id": previous,
                "dependencies": [identifier],
                "event_relative_time": 1,
                "action": {
                    "action_id": "",
                    "app": "AgentUserInterface",
                    "function": "send_message_to_user",
                    "args": [{"name": "content", "value": "Complete", "value_type": "str"}],
                },
            }
        )
    scenario = {
        "version": "are_simulation_v1",
        "metadata": {"definition": {"scenario_id": "turn-regression", "start_time": 1000, "duration": None}},
        "apps": [{"name": "AgentUserInterface", "class_name": "AgentUserInterface", "app_state": {"messages": []}}],
        "events": events,
    }
    item = prepare.metadata(
        {"id": "turns", "scenario_id": "turn-regression", "data": json.dumps(scenario)}, "adaptability"
    )
    task = tmp_path / "task"
    prepare.write_task(task, item, prepare.fetch_harbor_files(cache))
    task.chmod(0o755)
    uv = shutil.which("uv")
    assert uv is not None
    uv_copy = tmp_path / "uv"
    shutil.copy(uv, uv_copy)
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--tmpfs=/tmp:rw,size=256m",
            "--mount",
            f"type=bind,src={uv_copy},dst=/usr/local/bin/uv,readonly",
            "--mount",
            f"type=bind,src={task},dst=/task,readonly",
            "--mount",
            f"type=bind,src={ROOT / 'tests/gaia2_sidecar_checks.py'},dst=/checks.py,readonly",
            "--env=SCENARIO_PATH=/task/environment/scenario.json.gz",
            "--env=EVENT_LOG_PATH=/tmp/events.json",
            "--env=UV_CACHE_DIR=/tmp/uv-cache",
            "--entrypoint=/usr/local/bin/uv",
            image,
            "run",
            "--no-project",
            "--offline",
            "--python=/usr/local/bin/python",
            "/checks.py",
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "GAIA2 runtime coverage: 100%" in result.stdout


def test_failed_task_write_leaves_no_resumable_directory(
    prepare: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "gaia2-execution-example-1"
    original = Path.write_text

    def fail_on_oracle(self: Path, *args: object, **kwargs: object) -> int:
        if self.name == "oracle_answer.txt":
            raise OSError("interrupted")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_on_oracle)
    with pytest.raises(OSError, match="interrupted"):
        prepare.write_task(destination, prepare.metadata(source_record(), "execution"), templates())

    assert not destination.exists()
    assert not list(tmp_path.glob(f".{destination.name}-*"))


def test_local_contract_preserves_autosaddler_roles() -> None:
    config = load_experiment_config(ROOT / "experiments/gaia2-experimenter.yaml")
    assert config.benchmark_path == BENCHMARK
    assert config.benchmark_name == "gaia2"
    assert config.baselines == ["gaia2-nooa"]
    assert config.profile.tasks is not None
    roles = [config.profile.tasks.train, config.profile.tasks.validation, config.profile.tasks.test]
    assert [len(role) for role in roles] == [75, 65, 300]
    assert not set(roles[0]) & set(roles[1])
    assert not set(roles[0]) & set(roles[2])
    assert not set(roles[1]) & set(roles[2])
    assert len(set().union(*map(set, roles))) == 440


def test_downloaded_and_generated_content_stays_ignored() -> None:
    for relative in ("benchmarks/gaia2/datasets/example", "benchmarks/gaia2/.cache/example"):
        completed = subprocess.run(
            ["git", "check-ignore", "--quiet", relative],
            cwd=ROOT,
            check=False,
        )
        assert completed.returncode == 0, f"not ignored: {relative}"
    assert not (BENCHMARK / "datasets").exists()
    assert not (BENCHMARK / ".cache").exists()
    assert not list(BENCHMARK.rglob("scenario.json*"))
    assert not list(BENCHMARK.rglob("oracle_*.json"))
