# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShell preparation, launcher, entrypoint, and policy tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest
import yaml
from doubles import make_candidate
from nooa import Agent
from nooa.skill_registry import SkillRegistry

from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import DatasetRef, ExperimentRun
from experimenter.experimenter.components.util import active_skills_prompt, load_framework_skills
from experimenter.experimenter.run import run_experimenter
from experimenter.harbor_bridge.contracts import BridgeRuntimeConfig
from experimenter.openshell import inner, launcher
from experimenter.openshell.preparation import (
    PreparedOpenShellRun,
    SandboxRunManifest,
    prepare_openshell_run,
    read_openshell_launch_metadata,
    recover_completed_openshell_output,
)
from experimenter.resolve import ResolvedExperimentInputs
from experimenter.runtime_layout import (
    AGENTS_ROOT,
    EXPERIMENTER_INPUT_ROOT,
    EXPERIMENTER_ROOT,
    EXPERIMENTER_RUN_ROOT,
    TRAIN_TASKS_ROOT,
    WORKSPACE_ROOT,
)

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PLUGIN_ROOT
OPEN_SHELL_ROOT = PLUGIN_ROOT / "src" / "experimenter" / "openshell"


def _write_manifest_fixture(prepared: PreparedOpenShellRun) -> None:
    """Give launcher doubles a valid credential-free prepared manifest."""
    if prepared.manifest_path.exists():
        return
    prepared.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.manifest_path.write_text(
        SandboxRunManifest(
            agent="agent",
            train_dataset="datasets/train",
            validation_dataset="datasets/validation.binding.json",
            config=EvolutionaryOptimizerConfig(),
            framework_skills_dirs=[],
        ).model_dump_json(),
        encoding="utf-8",
    )


def _with_fake_ssh_config(script: str) -> str:
    """Teach an OpenShell test double to emit the generated SSH proxy config."""
    marker = "set -euo pipefail\n"
    assert marker in script
    branch = r"""if [[ "${1:-} ${2:-}" == "sandbox ssh-config" ]]; then
  printf 'Host openshell-%s.default\n' "${3:-fixture}"
  printf '    User sandbox\n'
  printf '    ProxyCommand /bin/true\n'
  exit 0
fi
"""
    return script.replace(marker, marker + branch, 1)


def _install_fake_incremental_sync_tools(fake_bin: Path) -> None:
    """Install deterministic transport doubles for the run.sh supervision tests."""
    ssh = fake_bin / "ssh"
    ssh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    ssh.chmod(0o755)

    rsync = fake_bin / "rsync"
    rsync.write_text(
        r"""#!/usr/bin/env bash
set -euo pipefail
destination="${!#}"
source_index=$(( $# - 1 ))
source_spec="${!source_index}"
mkdir -p "$destination"
if [[ -n "${OPENSHELL_TEST_RSYNC_ARGS_LOG:-}" ]]; then
  printf '%s\n' "$*" >> "$OPENSHELL_TEST_RSYNC_ARGS_LOG"
fi

if [[ "$source_spec" == *:/workspace/agents/ ]]; then
  source_dir="$OPENSHELL_TEST_REMOTE_WORKSPACE/agents"
  mkdir -p "$source_dir"
  if [[ -n "${OPENSHELL_TEST_MUTABLE_CANDIDATE:-}" ]]; then
    count_path="$OPENSHELL_TEST_MUTABLE_CANDIDATE"
    count=0
    [[ -f "$count_path" ]] && read -r count < "$count_path"
    count=$((count + 1))
    printf '%s\n' "$count" > "$count_path"
    if (( count == 1 )); then
      mkdir -p "$source_dir/agent-retired" "$source_dir/agent-mutable"
      printf 'retired\n' > "$source_dir/agent-retired/main.py"
      printf 'first\n' > "$source_dir/agent-mutable/main.py"
      printf 'remove me\n' > "$source_dir/agent-mutable/obsolete.py"
    else
      rm -rf "$source_dir/agent-retired"
      mkdir -p "$source_dir/agent-mutable"
      printf 'second\n' > "$source_dir/agent-mutable/main.py"
      rm -f "$source_dir/agent-mutable/obsolete.py"
    fi
    for candidate in "$source_dir"/*; do
      [[ -d "$candidate" ]] || continue
      name="$(basename "$candidate")"
      rm -rf "$destination/$name"
      /bin/cp -a "$candidate" "$destination/$name"
    done
  else
    /bin/cp -a "$source_dir/." "$destination/"
  fi
  printf 'Number of regular files transferred: 0\nTotal transferred file size: 0 bytes\n'
  exit 0
fi

source_dir="$OPENSHELL_TEST_REMOTE_RUN"
mkdir -p "$source_dir"
count_path="${OPENSHELL_TEST_RSYNC_COUNT:-}"
if [[ -n "$count_path" ]]; then
  count=0
  [[ -f "$count_path" ]] && read -r count < "$count_path"
  count=$((count + 1))
  printf '%s\n' "$count" > "$count_path"
else
  count=1
fi

if [[ -n "${OPENSHELL_TEST_FINAL_FAILURE:-}" ]]; then
  mkdir -p "$source_dir/eval-and-optimize"
  checkpoint_status=running
  if (( count > 1 )); then
    checkpoint_status=completed
  fi
  printf '{"id":"saved-run","agent":"source","strategy":"evolutionary","status":"%s","summary":"saved summary"}\n' \
    "$checkpoint_status" > "$source_dir/eval-and-optimize/run.json"
  if [[ "$OPENSHELL_TEST_FINAL_FAILURE" == "sync" ]] && (( count > 1 )); then
    exit 75
  fi
  if [[ "$OPENSHELL_TEST_FINAL_FAILURE" == "sync-once" ]] && (( count == 2 )); then
    exit 75
  fi
fi
if [[ -n "${OPENSHELL_TEST_RETRY_CHECKPOINT:-}" ]]; then
  mkdir -p "$source_dir/eval-and-optimize"
  case "$count" in
    1) printf 'initial checkpoint\n' > "$source_dir/eval-and-optimize/run.json" ;;
    2)
      test "$(cat "$OPENSHELL_TEST_OUTPUT/openshell-live/eval-and-optimize/run.json")" = "initial checkpoint"
      printf 'partial checkpoint\n' > "$source_dir/eval-and-optimize/run.json"
      exit 75
      ;;
    3)
      test "$(cat "$OPENSHELL_TEST_OUTPUT/openshell-live/eval-and-optimize/run.json")" = "initial checkpoint"
      if [[ -n "${OPENSHELL_TEST_MUTABLE_CANDIDATE:-}" ]]; then
        test "$(cat "$OPENSHELL_TEST_OUTPUT/openshell-live/eval-and-optimize/agents/agent-mutable/main.py")" = first
        test -f "$OPENSHELL_TEST_OUTPUT/openshell-live/eval-and-optimize/agents/agent-mutable/obsolete.py"
      fi
      printf 'retried checkpoint\n' > "$source_dir/eval-and-optimize/run.json"
      ;;
    *) printf 'retried checkpoint\n' > "$source_dir/eval-and-optimize/run.json" ;;
  esac
fi
if [[ -n "${OPENSHELL_TEST_BLOCKED:-}" ]]; then
  mkdir -p "$source_dir/eval-and-optimize"
  if (( count == 1 )); then
    printf 'initial checkpoint\n' > "$source_dir/eval-and-optimize/run.json"
  elif (( count == 2 )); then
    trap 'printf "terminated\n" > "$OPENSHELL_TEST_TERMINATED"; exit 143' TERM INT
    touch "$OPENSHELL_TEST_BLOCKED"
    /bin/sleep 10
    printf 'survived\n' > "$OPENSHELL_TEST_SURVIVED"
  else
    printf 'final checkpoint\n' > "$source_dir/eval-and-optimize/run.json"
  fi
fi
if [[ -n "${OPENSHELL_TEST_SLEEP_STARTED:-}" ]]; then
  mkdir -p "$source_dir/eval-and-optimize"
  printf 'final checkpoint\n' > "$source_dir/eval-and-optimize/run.json"
fi
if [[ -n "${OPENSHELL_TEST_FAIL_AFTER_FIRST_SYNC:-}" ]] && (( count > 1 )); then
  exit 75
fi

/bin/cp -a "$source_dir/." "$destination/"
[[ -n "${OPENSHELL_TEST_FIRST_ARCHIVE:-}" ]] && touch "$OPENSHELL_TEST_FIRST_ARCHIVE"
printf 'Number of regular files transferred: 1\nTotal transferred file size: 1 byte\n'
""",
        encoding="utf-8",
    )
    rsync.chmod(0o755)


def test_openshell_runtime_roots_share_the_exportable_workspace() -> None:
    """Keep every downloaded OpenShell tree below its OCI working directory."""
    assert WORKSPACE_ROOT.as_posix() == "/workspace"
    assert AGENTS_ROOT == WORKSPACE_ROOT / "agents"
    assert EXPERIMENTER_ROOT == WORKSPACE_ROOT / "experimenter"
    assert EXPERIMENTER_INPUT_ROOT == EXPERIMENTER_ROOT / "input"
    assert EXPERIMENTER_RUN_ROOT == EXPERIMENTER_ROOT / "run"
    assert TRAIN_TASKS_ROOT == WORKSPACE_ROOT / "tasks" / "train"


def _task_dataset(path: Path, name: str) -> Path:
    task = path / name
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text(
        f'[task]\nname = "fixture/{name}"\n[environment]\ntype = "docker"\n[verifier]\n',
        encoding="utf-8",
    )
    (task / "instruction.md").write_text("trusted\n", encoding="utf-8")
    (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
    (task / "tests" / "test.sh").write_text("#!/bin/sh\n", encoding="utf-8")

    return path


def _resolved_inputs(tmp_path: Path) -> ResolvedExperimentInputs:
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "main.py").write_text("print('agent')\n", encoding="utf-8")
    train = _task_dataset(tmp_path / "train", "train-task")
    validation = _task_dataset(tmp_path / "validation", "validation-task")
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "SKILL.md").write_text("# Fixture\n", encoding="utf-8")
    return ResolvedExperimentInputs(
        agent=str(agent),
        ethos=None,
        train_dataset=DatasetRef(uri=str(train), metadata={"id": "train"}),
        validation_dataset=DatasetRef(uri=str(validation), metadata={"id": "validation"}),
        config=EvolutionaryOptimizerConfig(max_rounds=1),
        framework_skills_dirs=[skills],
    )


async def test_staged_framework_skill_is_accessible_from_python(tmp_path: Path) -> None:
    """Expose the staged skill through a valid Python name and working method."""
    inputs = _resolved_inputs(tmp_path)
    content = "---\nname: fixture\ndescription: Fixture skill.\n---\n# Fixture\n"
    (inputs.framework_skills_dirs[0] / "SKILL.md").write_text(content, encoding="utf-8")
    prepared = await prepare_openshell_run(inputs, experiment_dir=tmp_path / "experiment")
    manifest = SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text(encoding="utf-8"))
    assert manifest.framework_skills_dirs == ["framework-skills/skills"]
    agent = Agent(llm=Mock())
    registry = SkillRegistry(agent)
    load_framework_skills(registry, [prepared.sandbox_input / relative for relative in manifest.framework_skills_dirs])

    assert registry.activated() == ["ext.skills"]
    name = registry.activated()[0].rsplit(".", maxsplit=1)[-1].replace("-", "_")
    assert name.isidentifier()
    compile(f'self.{name}.read_file("SKILL.md")', "<framework-skill-call>", "eval")
    prompt = active_skills_prompt(registry)
    assert prompt is not None
    assert f"self.{name}" in prompt
    assert getattr(agent, name).read_file("SKILL.md") == content


async def test_preparation_copies_only_credential_free_inputs_and_separates_catalog(tmp_path: Path) -> None:
    """Verify preparation copies only credential free inputs and separates catalog."""
    inputs = _resolved_inputs(tmp_path)
    inputs.config.outcome_evaluator_config["agent_env"] = {"OPENAI_API_KEY": "do-not-copy"}
    secret = tmp_path / "host-secret.txt"
    secret.write_text("do-not-copy", encoding="utf-8")

    prepared = await prepare_openshell_run(
        inputs,
        experiment_dir=tmp_path / "experiment",
    )

    manifest = SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text(encoding="utf-8"))
    assert "workspace" not in manifest.model_dump()
    with pytest.raises(ValueError, match="workspace"):
        SandboxRunManifest.model_validate({**manifest.model_dump(), "workspace": "default"})
    assert manifest.agent == "agent"
    assert manifest.train_dataset == "datasets/train"
    assert manifest.validation_dataset == "datasets/validation.binding.json"
    assert not (prepared.sandbox_input / ".git").exists()
    assert not (prepared.sandbox_input / secret.name).exists()
    assert "do-not-copy" not in prepared.manifest_path.read_text(encoding="utf-8")
    assert prepared.agent_env == {"OPENAI_API_KEY": "do-not-copy"}
    assert not (prepared.sandbox_input / "datasets" / "validation").exists()
    validation_binding = (prepared.sandbox_input / manifest.validation_dataset).read_text(encoding="utf-8")
    assert "trusted" not in validation_binding
    assert "Dockerfile" not in validation_binding
    assert "validation-task" in validation_binding

    sandbox_instruction = prepared.sandbox_input / "datasets" / "train" / "train-task" / "instruction.md"
    sandbox_instruction.write_text("sandbox overlay\n", encoding="utf-8")
    catalog_instruction = next(prepared.catalog_root.glob("envelopes/*/dataset/train-task/instruction.md"))
    assert catalog_instruction.read_text(encoding="utf-8") == "trusted\n"


async def test_preparation_reuses_complete_runtime_directory(tmp_path: Path) -> None:
    """A retry reuses its complete credential-free input snapshot."""
    inputs = _resolved_inputs(tmp_path)

    prepared = await prepare_openshell_run(inputs, experiment_dir=tmp_path / "experiment")
    resumed = await prepare_openshell_run(inputs, experiment_dir=tmp_path / "experiment")

    assert resumed == prepared


async def test_preparation_materializes_only_selected_tasks_from_shared_dataset(tmp_path: Path) -> None:
    """A task-id subset is a filesystem boundary, not only an evaluator hint."""
    inputs = _resolved_inputs(tmp_path)
    shared = _task_dataset(tmp_path / "shared", "train-task")
    _task_dataset(shared, "test-task")
    (shared / "test-task" / "instruction.md").write_text("holdout sentinel\n", encoding="utf-8")
    inputs.train_dataset = DatasetRef(
        uri=str(shared),
        metadata={"id": "train", "task_ids": ["train-task"]},
    )

    prepared = await prepare_openshell_run(inputs, experiment_dir=tmp_path / "experiment")

    sandbox_train = prepared.sandbox_input / "datasets" / "train"
    assert (sandbox_train / "train-task").is_dir()
    assert not (sandbox_train / "test-task").exists()
    assert "holdout sentinel" not in "".join(
        path.read_text(encoding="utf-8", errors="ignore") for path in sandbox_train.rglob("*") if path.is_file()
    )


async def test_preparation_accepts_default_storage_settings(tmp_path: Path) -> None:
    inputs = _resolved_inputs(tmp_path)
    inputs.config = EvolutionaryOptimizerConfig(max_rounds=1)
    prepared = await prepare_openshell_run(inputs, experiment_dir=tmp_path / "experiment")
    assert (
        "storage" not in SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text()).config.model_dump()
    )


async def test_preparation_rejects_linked_ethos(tmp_path: Path) -> None:
    """Verify preparation rejects linked ethos."""
    inputs = _resolved_inputs(tmp_path)
    source = tmp_path / "ETHOS-source.md"
    source.write_text("# Agent\n", encoding="utf-8")
    linked = tmp_path / "ETHOS.md"
    linked.symlink_to(source)
    inputs.ethos = str(linked)

    with pytest.raises(ValueError, match="must not be linked"):
        await prepare_openshell_run(inputs, experiment_dir=tmp_path / "experiment")

    assert not (tmp_path / "experiment" / "openshell-runtime").exists()


@pytest.mark.parametrize("path", [pytest.param("/usr/bin:/bin", id="system-path"), pytest.param(None, id="unset-path")])
async def test_inner_entrypoint_runs_only_with_marker_and_prepared_paths(
    tmp_path: Path,
    path: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify prepared paths and the subprocess Python environment."""
    prepared = await prepare_openshell_run(
        _resolved_inputs(tmp_path),
        experiment_dir=tmp_path / "experiment",
    )
    captured: dict[str, Any] = {}

    async def record_run(**kwargs: Any) -> str:
        captured.update(kwargs)
        captured["subprocess_prefix"] = subprocess.check_output(
            ["python", "-c", "import sys; print(sys.prefix)"], text=True
        ).strip()
        return "inner-summary"

    class _Client:
        async def close(self) -> None:
            captured["closed"] = True

    monkeypatch.setattr(
        "experimenter.experimenter.run.run_experimenter",
        record_run,
    )
    monkeypatch.setenv("EXPERIMENTER_OPEN_SHELL_RUNTIME", "1")
    monkeypatch.setenv("EXPERIMENTER_HARBOR_BRIDGE_URL", "http://bridge.example.test:8765")
    monkeypatch.setenv(
        "EXPERIMENTER_HARBOR_BRIDGE_TOKEN",
        "provider-OPENSHELL-RESOLVE-ENV-EXPERIMENTER_HARBOR_BRIDGE_TOKEN",
    )

    if path is None:
        monkeypatch.delenv("PATH", raising=False)
    else:
        monkeypatch.setenv("PATH", path)
    monkeypatch.setattr(inner, "TRAIN_TASKS_ROOT", prepared.sandbox_input / "datasets" / "train")
    result = await inner.run_prepared_manifest(
        prepared.manifest_path,
        output_dir=tmp_path / "sandbox-output",
    )

    assert result == "inner-summary"
    assert captured["subprocess_prefix"] == sys.prefix
    assert Path(captured["agent"]).is_relative_to(prepared.sandbox_input)
    assert captured["candidate_root"] == Path("/workspace/agents")
    assert cast(DatasetRef, captured["train_dataset"]).uri.startswith("file:")
    validation_ref = cast(DatasetRef, captured["validation_dataset"])
    assert validation_ref.metadata["remote_harbor_binding"] is True
    assert "validation-task" not in str(captured["validation_dataset"])
    assert (
        captured["model_refs"] == SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text()).model_refs
    )


async def test_inner_reports_manifest_schema_skew(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An external stale image reports both manifest protocol versions clearly."""
    manifest_path = tmp_path / "run.json"
    payload = SandboxRunManifest(
        agent="agent",
        train_dataset="datasets/train",
        validation_dataset="datasets/validation.binding.json",
        config=EvolutionaryOptimizerConfig(),
        framework_skills_dirs=[],
    ).model_dump()
    payload["schema_version"] = 1
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("EXPERIMENTER_OPEN_SHELL_RUNTIME", "1")
    monkeypatch.setenv("EXPERIMENTER_HARBOR_BRIDGE_URL", "http://host.openshell.internal:8765")

    with pytest.raises(RuntimeError, match=r"host produced v1, image supports v5"):
        await inner.run_prepared_manifest(manifest_path, output_dir=tmp_path / "output")


def test_launcher_fails_closed_when_openshell_is_missing(tmp_path: Path) -> None:
    """Verify launcher fails closed when openshell is missing."""
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input" / "run.json",
    )
    _write_manifest_fixture(prepared)
    prepared.manifest_path.write_text(
        SandboxRunManifest(
            agent="agent",
            train_dataset="datasets/train",
            validation_dataset="datasets/validation",
            config=EvolutionaryOptimizerConfig(),
            framework_skills_dirs=[],
        ).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(launcher.OpenShellLaunchError, match="required"):
        launcher.launch_openshell_run(
            prepared,
            experiment_dir=tmp_path / "output",
            env={"PATH": ""},
        )


def test_launcher_fails_closed_when_rsync_is_missing(tmp_path: Path) -> None:
    """Reject a launch before creating resources when incremental sync is unavailable."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    openshell = fake_bin / "openshell"
    openshell.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    openshell.chmod(0o755)
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input" / "run.json",
    )
    _write_manifest_fixture(prepared)

    with pytest.raises(launcher.OpenShellLaunchError, match="rsync is required"):
        launcher.launch_openshell_run(
            prepared,
            experiment_dir=tmp_path / "output",
            env={"PATH": str(fake_bin)},
        )


def test_launcher_fails_closed_when_ssh_is_missing(tmp_path: Path) -> None:
    """Reject a launch before creating resources when the SSH transport is unavailable."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for name in ("openshell", "rsync"):
        executable = fake_bin / name
        executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        executable.chmod(0o755)
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input" / "run.json",
    )
    _write_manifest_fixture(prepared)

    with pytest.raises(launcher.OpenShellLaunchError, match="ssh is required"):
        launcher.launch_openshell_run(
            prepared,
            experiment_dir=tmp_path / "output",
            env={"PATH": str(fake_bin)},
        )


def test_runtime_requires_only_selected_coding_provider_settings() -> None:
    """Deterministic evaluated agents do not require unrelated inference settings."""
    launcher._validate_runtime_settings({})
    with pytest.raises(launcher.OpenShellLaunchError, match="INFERENCE_API_KEY"):
        launcher._validate_runtime_settings({"EXPERIMENTER_CODING_AGENT_MODEL": "coding-model"})

    runtime_env = {
        "EXPERIMENTER_CODING_AGENT_MODEL": "coding-model",
        "INFERENCE_API_KEY": "candidate-key",
        "EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL": "https://inference.example.test/v1",
    }
    launcher._validate_runtime_settings(runtime_env)
    runtime_env.pop("EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL")
    with pytest.raises(launcher.OpenShellLaunchError, match="EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL"):
        launcher._validate_runtime_settings(runtime_env)


def test_runtime_normalizes_legacy_inference_base() -> None:
    """Accept the endpoint key used by existing benchmark contracts."""
    runtime_env = {"INFERENCE_BASE_URL": "https://inference.example.test/v1"}

    launcher._normalize_runtime_settings(runtime_env)

    assert runtime_env["INFERENCE_API_BASE"] == "https://inference.example.test/v1"


def test_configure_providers_passes_only_bridge_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify configure providers passes only bridge authority."""
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input" / "run.json",
    )
    _write_manifest_fixture(prepared)
    captured: dict[str, Any] = {}

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["argv"] = argv
        captured["env"] = kwargs["env"]
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    runtime_env = {
        launcher.BRIDGE_TOKEN_ENV: "bridge-token-long-enough",
        launcher.BRIDGE_URL_ENV: "http://host.openshell.internal:18765",
        launcher.BRIDGE_PROVIDER_ENV: "bridge-provider",
        launcher.BRIDGE_PROVIDER_TYPE_ENV: "bridge-provider-type",
        "OPENSHELL_GATEWAY_ENDPOINT": "http://127.0.0.1:17670",
        "INFERENCE_API_KEY": "inference-key",
        "NEMO_DEFAULT_MODEL": "openai/openai/gpt-5-mini",
    }

    launcher._configure_providers(prepared, runtime_env)

    provider_env = cast(dict[str, str], captured["env"])
    assert provider_env[launcher.BRIDGE_TOKEN_ENV] == "bridge-token-long-enough"
    assert provider_env[launcher.BRIDGE_PROVIDER_ENV] == "bridge-provider"
    assert provider_env[launcher.BRIDGE_PROVIDER_TYPE_ENV] == "bridge-provider-type"
    assert provider_env["OPENSHELL_GATEWAY_ENDPOINT"] == "http://127.0.0.1:17670"
    assert "INFERENCE_API_KEY" not in provider_env
    assert "NEMO_DEFAULT_MODEL" not in provider_env
    profile_dir = Path(runtime_env["EXPERIMENTER_PROVIDER_PROFILE_DIR"])
    assert profile_dir.parent == tmp_path / "host" / "provider-profiles"
    profile = yaml.safe_load((profile_dir / "experimenter-harbor-bridge.yaml").read_text())
    assert profile["id"] == "bridge-provider-type"
    assert profile["endpoints"][0]["host"] == "host.openshell.internal"
    assert profile["endpoints"][0]["port"] == 18765


def test_configure_providers_adds_isolated_coding_model_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input" / "run.json",
    )
    _write_manifest_fixture(prepared)
    captured: dict[str, Any] = {}

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["env"] = kwargs["env"]
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    runtime_env = {
        launcher.BRIDGE_TOKEN_ENV: "bridge-token-long-enough",
        launcher.BRIDGE_URL_ENV: "http://host.openshell.internal:18765",
        launcher.BRIDGE_PROVIDER_ENV: "bridge-provider",
        launcher.BRIDGE_PROVIDER_TYPE_ENV: "bridge-provider-type",
        launcher.CODING_PROVIDER_ENV: "coding-provider",
        launcher.CODING_PROVIDER_TYPE_ENV: "coding-provider-type",
        "EXPERIMENTER_CODING_AGENT_MODEL": "openai/openai/gpt-5.6-terra",
        "EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL": "https://inference.example.test/v1",
        "INFERENCE_API_KEY": "inference-key",
    }

    launcher._configure_providers(prepared, runtime_env)

    provider_env = cast(dict[str, str], captured["env"])
    assert provider_env["INFERENCE_API_KEY"] == "inference-key"
    assert provider_env[launcher.CODING_PROVIDER_ENV] == "coding-provider"
    profile = yaml.safe_load(Path(provider_env["EXPERIMENTER_CODING_AGENT_PROVIDER_PROFILE"]).read_text())
    assert profile["id"] == "coding-provider-type"
    assert profile["endpoints"][0]["host"] == "inference.example.test"


@pytest.mark.parametrize(
    "base_url",
    ["https://user:secret@inference.example.test/v1", "https://inference.example.test"],
)
def test_coding_provider_rejects_credentialed_or_root_endpoint(tmp_path: Path, base_url: str) -> None:
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input/run.json",
    )
    _write_manifest_fixture(prepared)

    with pytest.raises(launcher.OpenShellLaunchError, match="Invalid|/v1"):
        launcher._render_coding_provider_profile(prepared, base_url, "coding-provider")


@pytest.mark.parametrize(
    ("base_url", "port", "tls"), [("https://models.test/v1", 443, True), ("http://models.test:8080/v1", 8080, False)]
)
def test_coding_provider_profile_sets_the_endpoint_of_the_parsed_template(
    tmp_path: Path, base_url: str, port: int, tls: bool
) -> None:
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input/run.json",
    )
    template = yaml.safe_load(
        (OPEN_SHELL_ROOT / "provider-profiles" / "experimenter-coding-agent-inference.yaml").read_text(encoding="utf-8")
    )

    path = launcher._render_coding_provider_profile(prepared, base_url, "coding-provider")

    profile = yaml.safe_load(path.read_text(encoding="utf-8"))
    [endpoint] = profile["endpoints"]
    assert profile["id"] == "coding-provider"
    assert (endpoint["host"], endpoint["port"], "tls" in endpoint) == ("models.test", port, tls)
    assert endpoint["rules"] == template["endpoints"][0]["rules"]
    assert profile["credentials"] == template["credentials"]


@pytest.mark.parametrize(
    ("platform_url", "sandbox_url", "policy_host", "policy_port", "terminate_tls"),
    [
        ("http://platform.example:8080", "http://platform.example:8080", "platform.example", 8080, False),
        ("http://localhost:9090", "http://host.openshell.internal:9090", "host.openshell.internal", 9090, False),
        ("https://platform.example", "https://platform.example:443", "platform.example", 443, True),
    ],
)
def test_launcher_derives_policy_from_root_platform_url(
    platform_url: str,
    sandbox_url: str,
    policy_host: str,
    policy_port: int,
    terminate_tls: bool,
) -> None:
    """Verify launcher derives policy from root platform url."""
    endpoint = launcher._sandbox_service_endpoint(platform_url, service_name="model")

    assert endpoint.url == sandbox_url
    assert endpoint.policy_host == policy_host
    assert endpoint.policy_port == policy_port
    assert endpoint.terminate_tls is terminate_tls


@pytest.mark.parametrize("platform_url", ["http://user@localhost:8080", "http://localhost:8080/api"])
def test_launcher_rejects_non_root_or_credentialed_platform_url(platform_url: str) -> None:
    """Verify launcher rejects non root or credentialed platform url."""
    with pytest.raises(launcher.OpenShellLaunchError, match="user information|root HTTP"):
        launcher._sandbox_service_endpoint(platform_url, service_name="model")


@pytest.mark.parametrize(
    ("endpoint", "sandbox_url", "policy_host", "policy_port", "terminate_tls"),
    [
        (
            "http://localhost:5002/v1/traces",
            "http://host.openshell.internal:5002/v1/traces",
            "host.openshell.internal",
            5002,
            False,
        ),
        (
            "http://collector.example:4318/v1/traces",
            "http://collector.example:4318/v1/traces",
            "collector.example",
            4318,
            False,
        ),
        (
            "https://collector.example/v1/traces",
            "https://collector.example:443/v1/traces",
            "collector.example",
            443,
            True,
        ),
        (
            "http://localhost:5001",
            "http://host.openshell.internal:5001",
            "host.openshell.internal",
            5001,
            False,
        ),
        (
            "http://collector.example/custom/otlp",
            "http://collector.example:80/custom/otlp",
            "collector.example",
            80,
            False,
        ),
    ],
)
def test_launcher_derives_otlp_policy_from_trace_endpoint(
    endpoint: str,
    sandbox_url: str,
    policy_host: str,
    policy_port: int,
    terminate_tls: bool,
) -> None:
    """Verify OpenShell derives OTLP egress from the configured trace endpoint."""
    translated = launcher._sandbox_otlp_endpoint(endpoint)

    assert translated.url == sandbox_url
    assert translated.policy_host == policy_host
    assert translated.policy_port == policy_port
    assert translated.terminate_tls is terminate_tls


@pytest.mark.parametrize(
    "endpoint",
    ["http://user@localhost:5001/v1/traces", "http://localhost:5001/v1/traces?tenant=one"],
)
def test_launcher_rejects_invalid_otlp_endpoint(endpoint: str) -> None:
    """Verify OpenShell keeps OTLP URLs credential-free and unambiguous."""
    with pytest.raises(launcher.OpenShellLaunchError, match="user information|query"):
        launcher._sandbox_otlp_endpoint(endpoint)


def test_launcher_renders_configured_otlp_endpoint_into_policy(tmp_path: Path) -> None:
    """Verify a configured OTLP endpoint is rendered as the only viewer destination."""
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input" / "run.json",
    )
    _write_manifest_fixture(prepared)

    policy_path = launcher._render_runtime_policy(
        prepared,
        {},
        otlp_endpoint=launcher._sandbox_otlp_endpoint("http://localhost:5002/v1/traces"),
    )

    otlp = yaml.safe_load(policy_path.read_text(encoding="utf-8"))["network_policies"]["otlp"]["endpoints"][0]
    assert otlp["host"] == "host.openshell.internal"
    assert otlp["port"] == 5002


@pytest.mark.parametrize("quiet", [False, True])
def test_launcher_uses_custom_image_and_never_calls_local_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    quiet: bool,
) -> None:
    """Verify launcher uses custom image and never calls local runner."""
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input" / "run.json",
    )
    _write_manifest_fixture(prepared)
    prepared.sandbox_input.mkdir(exist_ok=True)
    calls: list[list[str]] = []
    stopped: list[bool] = []

    monkeypatch.setattr(launcher.shutil, "which", lambda name, *, path=None: f"/bin/{name}")
    monkeypatch.setattr(launcher, "_configure_providers", lambda *args: None)
    monkeypatch.setattr(launcher, "_delete_bridge_provider", lambda *args: True)
    from experimenter.presentation import Output, OutputOptions

    monkeypatch.setattr(launcher, "presentation", lambda: Output(OutputOptions(quiet=quiet)))

    class Bridge:
        def stop(self) -> None:
            stopped.append(True)

    def start_bridge(**_kwargs: Any) -> Bridge:
        return Bridge()

    def run_sandbox(
        script: Path,
        sandbox_input: Path,
        output: Path,
        policy: Path,
        env: dict[str, str],
        redacted_values: tuple[str, ...],
    ) -> str:
        assert env["EXPERIMENTER_CLI_FORMAT"] == "plain"
        assert env["EXPERIMENTER_CLI_QUIET"] == ("1" if quiet else "0")
        del script, sandbox_input, output, redacted_values
        calls.append([str(policy)])
        return "sandbox-summary"

    monkeypatch.setattr(launcher.HarborBridge, "start", start_bridge)
    monkeypatch.setattr(launcher, "_run_sandbox_script", run_sandbox)

    result = launcher.launch_openshell_run(
        prepared,
        experiment_dir=tmp_path / "output",
        env={
            "PATH": "/bin",
            launcher.IMAGE_ENV: "registry.example/experimenter:v1",
            "NEMO_DEFAULT_MODEL": "openai/openai/gpt-5-mini",
            "NEMO_FAST_MODEL": "openai/openai/gpt-5-mini",
            "INFERENCE_API_KEY": "inference-key",
            "INFERENCE_API_BASE": "https://inference.example.test/v1",
            "AUT_MODEL_NAME": "openai/openai/gpt-5-mini",
        },
    )

    assert result.output == "sandbox-summary"
    assert result.image == "registry.example/experimenter:v1"
    assert result.image_id is None
    assert len(calls) == 1
    assert Path(calls[0][0]).is_file()
    assert stopped == [True]


def test_sandbox_failure_streams_and_writes_a_redacted_output_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Keep actionable sandbox output without retaining a task credential."""
    sandbox_input = tmp_path / "input"
    sandbox_input.mkdir()

    class Process:
        returncode = 1
        stdout = iter(("useful failure detail: first-secret-line\n", "more detail: second-secret-line"))

        def wait(self) -> int:
            return self.returncode

        def poll(self) -> int:
            return self.returncode

    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *args, **kwargs: Process())

    with pytest.raises(launcher.OpenShellLaunchError, match="sandbox.log"):
        launcher._run_sandbox_script(
            tmp_path / "run.sh",
            sandbox_input,
            tmp_path / "output",
            tmp_path / "policy.yaml",
            {},
            ("first-secret-line\nsecond-secret-line",),
        )

    assert (tmp_path / "host" / "openshell" / "sandbox.log").read_text(encoding="utf-8") == (
        "useful failure detail: [REDACTED]\nmore detail: [REDACTED]"
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "useful failure detail: [REDACTED]\nmore detail: [REDACTED]"


def test_sandbox_output_is_streamed_before_the_script_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Forward each output line as it is emitted instead of after completion."""
    script_path = tmp_path / "run.sh"
    script_path.write_text(
        "#!/bin/sh\nprintf 'first line\\n'\nsleep 0.2\nprintf 'second line\\n'\n",
        encoding="utf-8",
    )
    script_path.chmod(0o755)

    class OutputRecorder:
        writes: list[tuple[float, str]] = []

        def write(self, value: str) -> None:
            self.writes.append((time.monotonic(), value))

        def flush(self) -> None:
            pass

    recorder = OutputRecorder()
    monkeypatch.setattr(launcher.sys, "stderr", recorder)

    assert (
        launcher._run_sandbox_script(
            script_path,
            tmp_path / "input",
            tmp_path / "output",
            tmp_path / "policy.yaml",
            {},
            (),
        )
        == ""
    )
    assert [value for _, value in recorder.writes] == ["first line\n", "second line\n"]
    assert recorder.writes[1][0] - recorder.writes[0][0] >= 0.15


def test_sandbox_terminal_controls_are_removed_from_display_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Process:
        returncode = 1
        stdout = iter(("[red]literal\x1b[2J\x1b]0;title\x07\r secret\n",))

        def wait(self) -> int:
            return self.returncode

        def poll(self) -> int:
            return self.returncode

    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *args, **kwargs: Process())
    with pytest.raises(launcher.OpenShellLaunchError):
        launcher._run_sandbox_script(
            tmp_path / "run.sh", tmp_path / "input", tmp_path / "output", tmp_path / "policy.yaml", {}, ("secret",)
        )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "[red]literal [REDACTED]\n"
    saved = (tmp_path / "host/openshell/sandbox.log").read_text()
    assert "[REDACTED]" in saved and "secret" not in saved
    assert "\x1b[2J" in saved


def test_default_image_build_uses_stable_source_and_platform_tag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rebuild the committed source tag while retaining normal layer caching."""
    revision = "a" * 40
    source = launcher.RuntimeImageSource(root=REPO_ROOT, revision=revision)
    committed_checkout = tmp_path / "committed-checkout"

    @contextmanager
    def checkout(actual_source: launcher.RuntimeImageSource, runtime_env: dict[str, str]):
        assert actual_source == source
        assert runtime_env["DOCKER_HOST"] == "unix:///run/docker.sock"
        yield committed_checkout

    monkeypatch.setattr(launcher, "_committed_runtime_checkout", checkout)
    inspect = Mock(return_value="sha256:" + "b" * 64)
    monkeypatch.setattr(launcher, "_inspect_runtime_image", inspect)
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((argv, kwargs))
        if argv[1:3] == ["buildx", "bake"]:
            assert kwargs["cwd"] == committed_checkout
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(launcher.subprocess, "run", run)

    environment = {
        launcher.PLATFORM_ENV: "linux/arm64",
        "PATH": "/bin",
        "DOCKER_HOST": "unix:///run/docker.sock",
        "NMP_PYTHON_IMAGE": "untrusted-override",
    }
    for _ in range(2):
        assert launcher._acquire_default_image(
            docker="/bin/docker",
            runtime_env=environment,
            source=source,
        ) == (
            f"local/experimenter:{revision}-linux-arm64",
            "sha256:" + "b" * 64,
        )

    assert [argv for argv, _ in calls] == [
        [
            "/bin/docker",
            "buildx",
            "bake",
            "-f",
            "docker-bake.hcl",
            "experimenter-docker",
            "--load",
        ]
    ] * 2
    for _, kwargs in calls:
        assert kwargs["env"]["BAKE_TAG"] == f"{revision}-linux-arm64"
        assert kwargs["env"]["BUILD_ARCH"] == "linux/arm64"
        assert kwargs["env"]["DOCKER_HOST"] == "unix:///run/docker.sock"
        assert "NMP_PYTHON_IMAGE" not in kwargs["env"]
    assert inspect.call_count == 2
    assert inspect.call_args.args[:3] == (
        "/bin/docker",
        f"local/experimenter:{revision}-linux-arm64",
        "linux/arm64",
    )
    assert inspect.call_args.args[3]["DOCKER_HOST"] == "unix:///run/docker.sock"


def test_runtime_image_source_rejects_dirty_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    results = iter(
        (
            subprocess.CompletedProcess(["git"], 0, stdout="a" * 40 + "\n"),
            subprocess.CompletedProcess(["git"], 0, stdout=" M Dockerfile\n"),
        )
    )
    monkeypatch.setattr(launcher, "_find_repo_root", lambda _path: REPO_ROOT)
    monkeypatch.setattr(launcher.shutil, "which", lambda name, *, path=None: f"/tools/{name}")
    monkeypatch.setattr(launcher, "_run_git", lambda *args, **kwargs: next(results))

    with pytest.raises(launcher.OpenShellLaunchError, match="commit the source first"):
        launcher.resolve_runtime_image_source({"PATH": "/tools", "HOME": "/home/test"})


def test_runtime_image_source_skips_git_for_custom_image(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launcher, "_find_repo_root", Mock(side_effect=AssertionError("must not inspect source")))

    assert launcher.resolve_runtime_image_source({launcher.IMAGE_ENV: "registry.example/runtime:v1"}) is None


def test_git_and_inspect_use_the_supplied_tool_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((argv, kwargs))
        stdout = '[{"Os":"linux","Architecture":"amd64","Id":"sha256:image"}]'
        return subprocess.CompletedProcess(argv, 0, stdout=stdout)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    runtime_env = {
        "PATH": "/tools",
        "HOME": "/home/test",
        "XDG_CONFIG_HOME": "/config",
        "DOCKER_HOST": "unix:///custom/docker.sock",
        "SECRET": "do-not-forward",
    }

    launcher._run_git("/tools/git", REPO_ROOT, "rev-parse", "HEAD", runtime_env=runtime_env)
    launcher._inspect_runtime_image("/tools/docker", "runtime:test", "linux/amd64", runtime_env)

    assert calls[0][1]["env"] == {
        "HOME": "/home/test",
        "PATH": "/tools",
        "XDG_CONFIG_HOME": "/config",
    }
    assert calls[1][1]["env"] is runtime_env


def test_committed_runtime_checkout_uses_exact_detached_revision(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    subprocess.run(["git", "-C", str(repository), "config", "user.email", "test@example.test"], check=True)
    subprocess.run(["git", "-C", str(repository), "config", "user.name", "Test"], check=True)
    marker = repository / "marker.txt"
    marker.write_text("committed\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repository), "add", "marker.txt"], check=True)
    subprocess.run(["git", "-C", str(repository), "commit", "-qm", "source"], check=True)
    revision = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    marker.write_text("dirty live checkout\n", encoding="utf-8")
    source = launcher.RuntimeImageSource(root=repository, revision=revision)

    with launcher._committed_runtime_checkout(source, os.environ) as checkout:
        materialized = checkout
        assert (checkout / "marker.txt").read_text(encoding="utf-8") == "committed\n"

    assert not materialized.exists()


def test_default_image_build_failure_aborts_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = launcher.RuntimeImageSource(root=REPO_ROOT, revision="a" * 40)

    @contextmanager
    def checkout(*_args: object, **_kwargs: object):
        yield tmp_path

    monkeypatch.setattr(launcher, "_committed_runtime_checkout", checkout)
    monkeypatch.setattr(launcher.subprocess, "run", lambda argv, **kwargs: subprocess.CompletedProcess(argv, 1))
    with pytest.raises(launcher.OpenShellLaunchError, match="Could not build"):
        launcher._acquire_default_image(
            docker="/bin/docker",
            runtime_env={launcher.PLATFORM_ENV: "linux/arm64"},
            source=source,
        )


def test_launcher_deletes_provider_when_configuration_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify launcher deletes provider when configuration fails."""
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input" / "run.json",
    )
    _write_manifest_fixture(prepared)
    prepared.sandbox_input.mkdir(exist_ok=True)
    deleted: list[str] = []
    stopped: list[bool] = []

    monkeypatch.setattr(launcher.shutil, "which", lambda name, *, path=None: f"/bin/{name}")

    class Bridge:
        def stop(self) -> None:
            stopped.append(True)

    monkeypatch.setattr(launcher.HarborBridge, "start", lambda **_kwargs: Bridge())

    def fail_configuration(*_args: object) -> None:
        raise launcher.OpenShellLaunchError("configuration failed")

    def delete_provider(_openshell: str, env: dict[str, str]) -> bool:
        deleted.append(env[launcher.BRIDGE_PROVIDER_ENV])
        return True

    monkeypatch.setattr(launcher, "_configure_providers", fail_configuration)
    monkeypatch.setattr(launcher, "_delete_bridge_provider", delete_provider)

    with pytest.raises(launcher.OpenShellLaunchError, match="configuration failed"):
        launcher.launch_openshell_run(
            prepared,
            experiment_dir=tmp_path / "output",
            env={
                "PATH": "/bin",
                launcher.IMAGE_ENV: "registry.example/experimenter:v1",
                "NEMO_DEFAULT_MODEL": "openai/openai/gpt-5-mini",
                "NEMO_FAST_MODEL": "openai/openai/gpt-5-mini",
                "INFERENCE_API_KEY": "inference-key",
                "INFERENCE_API_BASE": "https://inference.example.test/v1",
                "AUT_MODEL_NAME": "openai/openai/gpt-5-mini",
            },
        )

    assert len(deleted) == 1
    assert stopped == [True]


def test_launcher_deletes_provider_when_sandbox_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A sandbox runtime failure must still release its ephemeral provider."""
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input" / "run.json",
    )
    _write_manifest_fixture(prepared)
    prepared.sandbox_input.mkdir(exist_ok=True)
    deleted: list[str] = []
    monkeypatch.setattr(launcher.shutil, "which", lambda name, *, path=None: f"/bin/{name}")
    monkeypatch.setattr(
        launcher.HarborBridge, "start", lambda **_kwargs: type("Bridge", (), {"stop": lambda self: None})()
    )
    monkeypatch.setattr(launcher, "_configure_providers", lambda *args: None)
    monkeypatch.setattr(
        launcher,
        "_delete_bridge_provider",
        lambda _openshell, env: deleted.append(env[launcher.BRIDGE_PROVIDER_ENV]) or True,
    )
    monkeypatch.setattr(
        launcher,
        "_run_sandbox_script",
        lambda *args: (_ for _ in ()).throw(launcher.OpenShellLaunchError("sandbox failed")),
    )

    with pytest.raises(launcher.OpenShellLaunchError, match="sandbox failed"):
        launcher.launch_openshell_run(
            prepared,
            experiment_dir=tmp_path / "output",
            env={
                "PATH": "/bin",
                launcher.IMAGE_ENV: "registry.example/experimenter:v1",
                "EXPERIMENTER_DEFAULT_PROVIDER": "optimizer-default",
                "EXPERIMENTER_CODE_CHANGE_PROPOSER_PROVIDER": "optimizer-proposer",
                "INFERENCE_API_KEY": "key",
                "INFERENCE_API_BASE": "https://inference.example.com/v1",
                "AUT_MODEL_NAME": "aut-model",
            },
        )

    assert len(deleted) == 1


@pytest.mark.parametrize("attempts", [1, 5])
def test_bridge_listener_uses_configured_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attempts: int,
) -> None:
    """Verify bridge listener uses configured host."""
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input" / "run.json",
        agent_env={"OPENAI_API_KEY": "bridge-test-key"},
    )
    _write_manifest_fixture(prepared)
    prepared.manifest_path.write_text(
        SandboxRunManifest(
            agent="agent",
            train_dataset="datasets/train",
            validation_dataset="datasets/validation",
            config=EvolutionaryOptimizerConfig(
                outcome_evaluator_config={
                    "n_attempts": attempts,
                    "n_concurrent_trials": 256,
                    "verifier_timeout_multiplier": 4.0,
                    "agent_timeout_multiplier": 25.0,
                    "agent_setup_timeout_multiplier": 3.0,
                    "environment_build_timeout_multiplier": 5.0,
                    "quiet": True,
                    "force_build": False,
                    "trace_format": "otlp",
                    "artifacts": ["output"],
                    "retry": {"max_retries": 2, "exclude_exceptions": []},
                    "log_level": "debug",
                    "allowed_hosts": ["inference.example.com"],
                }
            ),
            framework_skills_dirs=[],
        ).model_dump_json(),
        encoding="utf-8",
    )
    ready = iter((False, True))
    probed: list[str] = []
    captured: dict[str, Any] = {}

    class Process:
        def __init__(self) -> None:
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.returncode = 0

        def wait(self, timeout: int) -> int:
            del timeout
            return 0

        def kill(self) -> None:
            self.returncode = -9

    def popen(argv: list[str], **kwargs: Any) -> Process:
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return Process()

    def bridge_ready(url: str) -> bool:
        probed.append(url)
        return next(ready)

    monkeypatch.setattr(launcher, "_bridge_ready", bridge_ready)
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    reserved = launcher._reserve_bridge_socket("127.0.0.1", 0)
    port = reserved.getsockname()[1]
    monkeypatch.setattr(launcher, "_reserve_bridge_socket", lambda *_args: reserved)

    runtime_env = {
        launcher.BRIDGE_BIND_ENV: "172.18.0.1",
        launcher.BRIDGE_PORT_ENV: "18765",
        launcher.BRIDGE_MAX_EVALUATIONS_ENV: "1",
        launcher.BRIDGE_SETUP_CACHE_ENV: str(tmp_path / "setup-cache"),
        launcher.BRIDGE_MAX_AGENT_SETUPS_ENV: "8",
    }
    managed = launcher.HarborBridge.start(
        prepared=prepared,
        runtime_env=runtime_env,
    )

    assert managed is not None
    argv = cast(list[str], captured["argv"])
    assert argv[-2:] == ["--runtime-config", str(tmp_path / "host" / "bridge" / "runtime-config.json")]
    runtime_config = BridgeRuntimeConfig.model_validate_json(
        (tmp_path / "host" / "bridge" / "runtime-config.json").read_text()
    )
    assert runtime_config.host == "172.18.0.1"
    assert runtime_config.port == port
    assert runtime_config.standard_attempts == attempts
    assert runtime_config.standard_concurrency == 256
    assert runtime_config.standard_verifier_timeout_multiplier == 4.0
    assert runtime_config.standard_agent_timeout_multiplier == 25.0
    assert runtime_config.standard_setup_timeout_multiplier == 3.0
    assert runtime_config.standard_build_timeout_multiplier == 5.0
    assert runtime_config.standard_quiet is True
    assert runtime_config.standard_force_build is False
    assert runtime_config.standard_trace_format == "otlp"
    assert runtime_config.standard_artifacts == ["output"]
    assert runtime_config.standard_retry.max_retries == 2
    assert runtime_config.standard_retry.include_exceptions is None
    assert runtime_config.standard_retry.exclude_exceptions == set()
    assert runtime_config.standard_retry.min_wait_sec == 1.0
    assert runtime_config.standard_retry.wait_multiplier == 1.0
    assert runtime_config.max_concurrent_evaluations == 1
    assert runtime_config.setup_cache == (tmp_path / "setup-cache").resolve()
    assert runtime_config.max_concurrent_agent_setups == 8
    assert runtime_config.log_level == "debug"
    assert runtime_config.access_log is True
    assert runtime_config.allowed_hosts == ["inference.example.com"]
    assert runtime_env[launcher.BRIDGE_URL_ENV] == f"http://host.openshell.internal:{port}"
    bridge_env = cast(dict[str, str], captured["kwargs"]["env"])
    assert json.loads(bridge_env[launcher.BRIDGE_AGENT_ENV_JSON_ENV]) == {"OPENAI_API_KEY": "bridge-test-key"}
    assert probed == [f"http://172.18.0.1:{port}", f"http://172.18.0.1:{port}"]
    assert "--socket-fd" in argv
    assert captured["kwargs"]["pass_fds"]
    managed.stop()


def test_configured_bridge_rejects_per_run_task_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured bridge must not silently drop task credentials."""
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input" / "run.json",
        agent_env={"API_KEY": "secret"},
    )
    _write_manifest_fixture(prepared)
    prepared.manifest_path.write_text(
        SandboxRunManifest(
            agent="agent",
            train_dataset="datasets/train",
            validation_dataset="datasets/validation",
            config=EvolutionaryOptimizerConfig(),
            framework_skills_dirs=[],
        ).model_dump_json(),
        encoding="utf-8",
    )
    monkeypatch.setattr(launcher, "_bridge_ready", lambda _: True)

    with pytest.raises(launcher.OpenShellLaunchError, match="cannot receive per-run agent_env"):
        launcher.HarborBridge.start(
            prepared=prepared,
            runtime_env={
                launcher.BRIDGE_URL_ENV: "http://host.openshell.internal:18765",
                launcher.BRIDGE_TOKEN_ENV: "bridge-token-long-enough",
            },
        )


def test_managed_bridge_reuses_its_private_token_on_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restarted bridge must accept credentials injected into an earlier sandbox."""
    prepared = PreparedOpenShellRun(
        root=tmp_path,
        catalog_root=tmp_path / "catalog",
        sandbox_input=tmp_path / "input",
        manifest_path=tmp_path / "input" / "run.json",
    )
    _write_manifest_fixture(prepared)
    prepared.manifest_path.write_text(
        SandboxRunManifest(
            agent="agent",
            train_dataset="datasets/train",
            validation_dataset="datasets/validation",
            config=EvolutionaryOptimizerConfig(),
            framework_skills_dirs=[],
        ).model_dump_json(),
        encoding="utf-8",
    )

    class Process:
        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            return None

        def wait(self, timeout: int) -> int:
            del timeout
            return 0

    ready = iter((False, True, False, True))
    monkeypatch.setattr(launcher, "_bridge_ready", lambda _: next(ready))
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *args, **kwargs: Process())

    first_env: dict[str, str] = {}
    first = launcher.HarborBridge.start(prepared=prepared, runtime_env=first_env)
    first_token = first_env[launcher.BRIDGE_TOKEN_ENV]
    first.stop()

    resumed_env: dict[str, str] = {}
    resumed = launcher.HarborBridge.start(prepared=prepared, runtime_env=resumed_env)
    resumed.stop()

    token_path = tmp_path / "host" / "bridge" / "token"
    assert resumed_env[launcher.BRIDGE_TOKEN_ENV] == first_token
    assert token_path.read_text(encoding="utf-8").strip() == first_token
    assert token_path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("configured", ["0", "65536", "not-a-port"])
def test_bridge_port_validates_configured_override(configured: str) -> None:
    """Verify the private bridge port is configurable but remains a valid TCP port."""
    assert launcher._bridge_port({}) == 0
    assert launcher._bridge_port({launcher.BRIDGE_PORT_ENV: "18765"}) == 18765
    with pytest.raises(launcher.OpenShellLaunchError, match=launcher.BRIDGE_PORT_ENV):
        launcher._bridge_port({launcher.BRIDGE_PORT_ENV: configured})


@pytest.mark.parametrize("configured", ["-1", "not-a-count"])
def test_bridge_agent_setup_limit_validates_configured_override(configured: str) -> None:
    assert launcher._bridge_max_concurrent_agent_setups({}) is None
    assert launcher._bridge_max_concurrent_agent_setups({launcher.BRIDGE_MAX_AGENT_SETUPS_ENV: "0"}) is None
    assert launcher._bridge_max_concurrent_agent_setups({launcher.BRIDGE_MAX_AGENT_SETUPS_ENV: "8"}) == 8
    with pytest.raises(launcher.OpenShellLaunchError, match=launcher.BRIDGE_MAX_AGENT_SETUPS_ENV):
        launcher._bridge_max_concurrent_agent_setups({launcher.BRIDGE_MAX_AGENT_SETUPS_ENV: configured})


def test_bridge_socket_reservation_is_atomic() -> None:
    with launcher._reserve_bridge_socket("127.0.0.1", 0) as first:
        port = first.getsockname()[1]
        with launcher._reserve_bridge_socket("127.0.0.1", 0) as second:
            assert second.getsockname()[1] != port
        with pytest.raises(launcher.OpenShellLaunchError, match="port|Port"):
            launcher._reserve_bridge_socket("127.0.0.1", port)
    with launcher._reserve_bridge_socket("127.0.0.1", port):
        pass


def test_openshell_assets_expose_only_bounded_authority() -> None:
    """Verify openshell assets expose only bounded authority."""
    strict = yaml.safe_load((OPEN_SHELL_ROOT / "policy.yaml").read_text(encoding="utf-8"))
    development = yaml.safe_load((OPEN_SHELL_ROOT / "policy.docker-desktop.yaml").read_text(encoding="utf-8"))
    provider = yaml.safe_load(
        (OPEN_SHELL_ROOT / "provider-profiles" / "experimenter-harbor-bridge.yaml").read_text(encoding="utf-8")
    )
    configure_script = (OPEN_SHELL_ROOT / "configure-providers.sh").read_text(encoding="utf-8")
    run_script = (OPEN_SHELL_ROOT / "run.sh").read_text(encoding="utf-8")
    dockerfile = (PLUGIN_ROOT / "Dockerfile").read_text(encoding="utf-8")
    docker_bake = (PLUGIN_ROOT / "docker-bake.hcl").read_text(encoding="utf-8")

    assert strict["landlock"]["compatibility"] == "hard_requirement"
    assert development["landlock"]["compatibility"] == "best_effort"
    assert strict["filesystem_policy"] == development["filesystem_policy"]
    assert "nemo_platform" not in strict["network_policies"]
    packages = strict["network_policies"]["python_packages"]
    assert packages == development["network_policies"]["python_packages"]
    assert packages["binaries"] == [{"path": "/usr/local/bin/uv"}]
    assert {(endpoint["host"], endpoint["port"]) for endpoint in packages["endpoints"]} == {
        ("pypi.org", 443),
        ("files.pythonhosted.org", 443),
        ("github.com", 443),
        ("codeload.github.com", 443),
    }
    otlp = strict["network_policies"]["otlp"]["endpoints"][0]
    assert otlp["host"] == "host.openshell.internal"
    assert otlp["port"] == 5001
    assert [rule["allow"] for rule in otlp["rules"]] == [
        {"method": "GET", "path": "/api/eval/health"},
        {"method": "POST", "path": "/v1/traces"},
        {"method": "POST", "path": "/v1/journal/blocks"},
        {"method": "POST", "path": "/v1/journal/calls"},
    ]
    assert 'create_args+=(--env "OTLP_ENDPOINT=$OTLP_ENDPOINT")' in run_script
    assert f'LABEL {launcher.RUNTIME_IMAGE_LABEL}="{launcher.RUNTIME_IMAGE_API}"' in dockerfile
    assert "docker.sock" not in json.dumps(strict).lower()
    assert [rule["allow"] for rule in provider["endpoints"][0]["rules"]] == [
        {"method": "GET", "path": "/health/ready"},
        {"method": "POST", "path": "/v1/evaluations"},
        {"method": "GET", "path": "/v1/evaluations/*"},
        {"method": "GET", "path": "/v1/evaluations/*/artifacts"},
        {"method": "DELETE", "path": "/v1/evaluations/*"},
        {"method": "POST", "path": "/v1/dependencies"},
        {"method": "POST", "path": "/v1/dependencies/*/exec"},
        {"method": "DELETE", "path": "/v1/dependencies/*"},
    ]
    assert '--upload "$input_dir:/workspace/experimenter/input"' in run_script
    assert "/app/.venv/bin/experimenter-coding-agent-control --help >/dev/null" in run_script
    assert 'create_args+=(--upload "$live_output_dir:/workspace/experimenter")' in run_script
    assert 'create_args+=(--upload "$live_output_dir/eval-and-optimize/agents:/workspace")' in run_script
    assert "--output json" in run_script
    assert 'openshell "${create_args[@]}"' in run_script
    assert 'openshell "${create_args[@]}" --detach' not in run_script
    assert "mv /workspace/experimenter/openshell-live /workspace/experimenter/run" in run_script
    assert 'mv "$remote_input/datasets/train" /workspace/tasks/train' in run_script
    assert 'optimizer_status_path="/workspace/experimenter/run/.optimizer-status"' in run_script
    assert '/usr/bin/tee --output-error=warn -a "$log_path"' in run_script
    assert 'mv "$status_path.tmp" "$status_path"' in run_script
    assert "OUTPUT_SYNC_INTERVAL:-1800" in run_script
    assert 'rsync "${common_args[@]}"' in run_script
    assert '"$ssh_host:/workspace/experimenter/run/"' in run_script
    assert '"$ssh_host:/workspace/agents/"' in run_script
    assert 'openshell sandbox ssh-config "$sandbox_name"' in run_script
    assert 'remote_shell="ssh -F \\"$ssh_config_path\\" -o ConnectTimeout=30"' in run_script
    assert "--timeout=300" in run_script
    assert "--delay-updates" in run_script
    assert "--delete-delay" in run_script
    assert "--filter='protect /*/'" in run_script
    assert 'cp -al "$live_output_dir/." "$staging_dir/"' in run_script
    assert run_script.rindex("optimizer_started=1") < run_script.rindex(
        'openshell sandbox exec --name "$sandbox_name" --workdir "$remote_input"'
    )
    assert "sandbox download" not in run_script
    assert 'sandbox download "$sandbox_name" /workspace/experimenter/run' not in run_script
    assert 'sandbox download "$sandbox_name" /workspace/agents' not in run_script
    assert "cp -a /workspace/agents" not in run_script
    assert "    rsync \\\n" in dockerfile
    assert "EXPERIMENTER_HARBOR_BRIDGE_TOKEN=" not in run_script
    assert "/app/.venv/bin/python -c" in run_script
    assert 'os.environ.get("EXPERIMENTER_HARBOR_BRIDGE_TOKEN")' in run_script
    assert "for _ in {1..10}" in run_script
    assert configure_script.index("trap cleanup_failed_setup EXIT") < configure_script.index(
        'openshell provider create \\\n  --name "$bridge_provider"'
    )
    assert 'openshell provider get "$bridge_provider"' in configure_script
    assert "command -v docker" in run_script
    assert "docker.sock" not in dockerfile
    assert "USER sandbox" in dockerfile
    assert "WORKDIR /workspace\n" in dockerfile
    assert "XDG_CACHE_HOME=/workspace/experimenter/cache" in dockerfile
    assert "/experimenter" not in strict["filesystem_policy"]["read_write"]
    assert "ENTRYPOINT" not in dockerfile
    assert "uv sync --frozen --no-dev --no-editable" in dockerfile
    assert "COPY --from=builder /app/.venv /app/.venv" in dockerfile
    assert "nmp-workspace" not in dockerfile
    assert 'dockerfile = "Dockerfile"' in docker_bake
    assert 'target "experimenter-docker"' in docker_bake


@pytest.mark.parametrize(
    ("coding_provider", "optimizer_providers"),
    [
        pytest.param(True, False, id="coding-control"),
        pytest.param(False, True, id="evolutionary"),
        pytest.param(True, True, id="autosaddler-codex"),
    ],
)
def test_run_script_attaches_selected_model_providers(
    tmp_path: Path, coding_provider: bool, optimizer_providers: bool
) -> None:
    """Attach all selected providers, including AutoSaddler's two model routes."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    command_log = tmp_path / "openshell.log"
    openshell = fake_bin / "openshell"
    openshell.write_text(
        '#!/bin/sh\nprintf \'%s\\n\' "$*" > "$OPENSHELL_TEST_LOG"\nexit 97\n',
        encoding="utf-8",
    )
    openshell.chmod(0o755)
    for command in ("rsync", "ssh"):
        stub = fake_bin / command
        stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        stub.chmod(0o755)

    prepared_input = tmp_path / "prepared-input"
    prepared_input.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    policy = tmp_path / "policy.yaml"
    policy.write_text("{}\n", encoding="utf-8")
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "EXPERIMENTER_MODEL_ROLES": "DEFAULT CODE_CHANGE_PROPOSER",
        "EXPERIMENTER_DEFAULT_PROVIDER": "optimizer-default",
        "EXPERIMENTER_CODE_CHANGE_PROPOSER_PROVIDER": "optimizer-proposer",
        "NEMO_DEFAULT_MODEL_CLIENT": "responses",
        "NEMO_FAST_MODEL_CLIENT": "responses",
        "NEMO_DEFAULT_MODEL_REASONING_EFFORT": "high",
        "NEMO_FAST_MODEL_REASONING_EFFORT": "none",
        "EXPERIMENTER_CODING_AGENT_PROVIDER": "coding-provider",
        "EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL": "https://inference.example.test/v1",
        "EXPERIMENTER_HARBOR_BRIDGE_URL": "http://host.openshell.internal:8765",
        "OPENSHELL_TEST_LOG": str(command_log),
    }

    if not coding_provider:
        env.pop("EXPERIMENTER_CODING_AGENT_PROVIDER")
    if not optimizer_providers:
        env.pop("EXPERIMENTER_DEFAULT_PROVIDER")
        env.pop("EXPERIMENTER_CODE_CHANGE_PROPOSER_PROVIDER")

    result = subprocess.run(
        [str(OPEN_SHELL_ROOT / "run.sh"), str(prepared_input), str(output), str(policy)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 97
    create_command = command_log.read_text(encoding="utf-8")
    sandbox_name = create_command.split("--name ", 1)[1].split()[0]
    assert sandbox_name.startswith("exp-")
    assert len(sandbox_name) <= 19
    assert ("--provider coding-provider" in create_command) is coding_provider
    assert (
        "--env EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL=https://inference.example.test/v1" in create_command
    ) is coding_provider
    assert ("--provider optimizer-default" in create_command) is optimizer_providers
    assert ("--provider optimizer-proposer" in create_command) is optimizer_providers
    assert "NEMO_DEFAULT_MODEL" not in create_command
    assert "NEMO_FAST_MODEL" not in create_command


def test_openshell_shell_assets_parse() -> None:
    """Verify openshell shell assets parse."""
    for name in ("run.sh", "configure-providers.sh"):
        result = subprocess.run(
            ["bash", "-n", str(OPEN_SHELL_ROOT / name)],
            check=False,
            capture_output=True,
            text=True,
            env=os.environ,
        )
        assert result.returncode == 0, result.stderr


@pytest.fixture
def gnu_rsync() -> str:
    """Use the GNU rsync implementation shipped in the OpenShell runtime."""
    rsync = shutil.which("rsync")
    if rsync is None:
        pytest.skip("GNU rsync 3 is required")
    version = subprocess.run([rsync, "--version"], capture_output=True, text=True, check=True)
    if "rsync  version 3." not in version.stdout:
        pytest.skip("GNU rsync 3 is required; openrsync has different filter semantics")
    return rsync


def test_rsync_uses_openshell_ssh_proxy_as_an_incremental_remote_shell(tmp_path: Path, gnu_rsync: str) -> None:
    """OpenShell's SSH proxy carries rsync's bidirectional protocol."""
    rsync = gnu_rsync
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    ssh = fake_bin / "ssh"
    ssh.write_text(
        r"""#!/usr/bin/env bash
set -euo pipefail
while (( $# > 0 )) && [[ "$1" != "rsync" ]]; do
  shift
done
test "$1" = rsync
shift
exec rsync "$@"
""",
        encoding="utf-8",
    )
    ssh.chmod(0o755)
    ssh_config = tmp_path / "ssh-config"
    ssh_config.write_text(
        "Host openshell-fixture.default\n"
        "    User sandbox\n"
        "    ProxyCommand openshell ssh-proxy --gateway-name fixture --name fixture --workspace default\n",
        encoding="utf-8",
    )
    source = tmp_path / "remote"
    destination = tmp_path / "local"
    source.mkdir()
    (source / "kept.txt").write_text("first\n", encoding="utf-8")
    (source / "deleted.txt").write_text("delete me\n", encoding="utf-8")
    remote_shell = f'{ssh} -F "{ssh_config}" -o ConnectTimeout=30'
    command = [
        rsync,
        "--archive",
        "--delay-updates",
        "--delete-delay",
        "-e",
        remote_shell,
        f"openshell-fixture.default:{source}/",
        f"{destination}/",
    ]

    first = subprocess.run(command, check=False, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert (destination / "kept.txt").read_text(encoding="utf-8") == "first\n"

    (source / "kept.txt").write_text("second\n", encoding="utf-8")
    (source / "deleted.txt").unlink()
    second = subprocess.run(command, check=False, capture_output=True, text=True)

    assert second.returncode == 0, second.stderr
    assert (destination / "kept.txt").read_text(encoding="utf-8") == "second\n"
    assert not (destination / "deleted.txt").exists()


def test_rsync_mirrors_mutable_candidates_but_retains_retired_candidates(tmp_path: Path, gnu_rsync: str) -> None:
    """Candidate sync deletes stale files without deleting retired top-level candidates."""
    rsync = gnu_rsync
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    ssh = fake_bin / "ssh"
    ssh.write_text(
        r"""#!/usr/bin/env bash
set -euo pipefail
while (( $# > 0 )) && [[ "$1" != "rsync" ]]; do
  shift
done
test "$1" = rsync
shift
exec rsync "$@"
""",
        encoding="utf-8",
    )
    ssh.chmod(0o755)
    source = tmp_path / "remote"
    destination = tmp_path / "local"
    (source / "agent-current").mkdir(parents=True)
    (destination / "agent-current").mkdir(parents=True)
    (destination / "agent-retired").mkdir()
    (source / "agent-current" / "main.py").write_text("second\n", encoding="utf-8")
    (destination / "agent-current" / "main.py").write_text("first\n", encoding="utf-8")
    (destination / "agent-current" / "obsolete.py").write_text("delete me\n", encoding="utf-8")
    (destination / "agent-retired" / "main.py").write_text("retained\n", encoding="utf-8")

    result = subprocess.run(
        [
            rsync,
            "--archive",
            "--delay-updates",
            "--delete-delay",
            "--filter=protect /*/",
            "-e",
            str(ssh),
            f"fixture:{source}/",
            f"{destination}/",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert (destination / "agent-current" / "main.py").read_text(encoding="utf-8") == "second\n"
    assert not (destination / "agent-current" / "obsolete.py").exists()
    assert (destination / "agent-retired" / "main.py").read_text(encoding="utf-8") == "retained\n"


def test_run_script_transfers_incremental_snapshots_and_publishes_final_output(tmp_path: Path) -> None:
    """The final foreground sync publishes output written after the live snapshot."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _install_fake_incremental_sync_tools(fake_bin)
    openshell = fake_bin / "openshell"
    openshell.write_text(
        _with_fake_ssh_config(r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$OPENSHELL_TEST_LOG"
if [[ "$1 $2" == "sandbox download" ]]; then
  destination="${!#}"
  test "$4" = "/workspace/.experimenter-output.tar.gz"
  mkdir -p "$destination"
  cp "$OPENSHELL_TEST_ARCHIVE" "$destination/$(basename "$4")"
elif [[ "$*" == *"/bin/tar -czf"* ]]; then
  /bin/tar -czf "$OPENSHELL_TEST_ARCHIVE" \
    -C "$OPENSHELL_TEST_REMOTE_RUN" . \
    -C "$OPENSHELL_TEST_REMOTE_WORKSPACE" agents
  touch "$OPENSHELL_TEST_FIRST_ARCHIVE"
elif [[ "$*" == *"experimenter.openshell.inner"* ]]; then
  for _ in {1..80}; do
    if [[ -f "$OPENSHELL_TEST_FIRST_ARCHIVE" ]]; then
      printf 'final checkpoint\n' > "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize/run.json"
      exit 0
    fi
    /bin/sleep 0.05
  done
  exit 42
fi
"""),
        encoding="utf-8",
    )
    openshell.chmod(0o755)
    prepared_input = tmp_path / "prepared-input"
    prepared_input.mkdir()
    policy = tmp_path / "policy.yaml"
    policy.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "experiment"
    remote_workspace = tmp_path / "remote-workspace"
    remote_run = remote_workspace / "experimenter" / "run"
    remote_checkpoint = remote_run / "eval-and-optimize"
    remote_candidate = remote_workspace / "agents" / "agent-0"
    remote_checkpoint.mkdir(parents=True)
    remote_candidate.mkdir(parents=True)
    (remote_checkpoint / "run.json").write_text("live checkpoint\n", encoding="utf-8")
    (remote_candidate / "main.py").write_text("candidate\n", encoding="utf-8")
    command_log = tmp_path / "openshell.log"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "EXPERIMENTER_DEFAULT_PROVIDER": "optimizer-default",
        "EXPERIMENTER_CODE_CHANGE_PROPOSER_PROVIDER": "optimizer-proposer",
        "EXPERIMENTER_HARBOR_BRIDGE_URL": "http://host.openshell.internal:8765",
        "EXPERIMENTER_OUTPUT_SYNC_INTERVAL": "1",
        "OPENSHELL_TEST_ARCHIVE": str(tmp_path / "output.tar.gz"),
        "OPENSHELL_TEST_FIRST_ARCHIVE": str(tmp_path / "first-archive"),
        "OPENSHELL_TEST_RSYNC_COUNT": str(tmp_path / "rsync-count"),
        "OPENSHELL_TEST_RSYNC_ARGS_LOG": str(tmp_path / "rsync-args"),
        "OPENSHELL_TEST_LOG": str(command_log),
        "OPENSHELL_TEST_REMOTE_RUN": str(remote_run),
        "OPENSHELL_TEST_REMOTE_WORKSPACE": str(remote_workspace),
    }

    result = subprocess.run(
        [str(OPEN_SHELL_ROOT / "run.sh"), str(prepared_input), str(output), str(policy)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert not (output / "openshell-live" / "eval-and-optimize").exists()
    candidate = output / "eval-and-optimize" / "agents" / "agent-0" / "main.py"
    assert candidate.read_text(encoding="utf-8") == "candidate\n"
    completed_checkpoint = output / "eval-and-optimize" / "run.json"
    assert completed_checkpoint.read_text(encoding="utf-8") == "final checkpoint\n"
    assert (tmp_path / "rsync-count").read_text(encoding="utf-8") == "2\n"
    rsync_calls = (tmp_path / "rsync-args").read_text(encoding="utf-8").splitlines()
    agent_calls = [call for call in rsync_calls if ":/workspace/agents/" in call]
    run_calls = [call for call in rsync_calls if ":/workspace/experimenter/run/" in call]
    assert agent_calls and all("--delete-delay" in call for call in agent_calls)
    assert all("--filter=protect /*/" in call for call in agent_calls)
    assert run_calls and all("--delete-delay" in call for call in run_calls)


@pytest.mark.parametrize(
    ("final_failure", "force_remove"), [("sync", False), ("sync", True), ("sync-once", False), ("publish", False)]
)
def test_run_script_reports_failure_and_preserves_live_checkpoint_when_publication_fails(
    tmp_path: Path, final_failure: str, force_remove: bool
) -> None:
    """A failed final transfer leaves the live checkpoint available for recovery."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _install_fake_incremental_sync_tools(fake_bin)
    move = fake_bin / "mv"
    move.write_text(
        r"""#!/usr/bin/env bash
set -euo pipefail
if [[ "$OPENSHELL_TEST_FINAL_FAILURE" == "publish" ]] &&
  [[ "$*" == *"/openshell-live/eval-and-optimize"* ]]; then
  exit 74
fi
exec /bin/mv "$@"
""",
        encoding="utf-8",
    )
    move.chmod(0o755)
    openshell = fake_bin / "openshell"
    openshell.write_text(
        _with_fake_ssh_config(r"""#!/usr/bin/env bash
set -euo pipefail
if [[ "$1 $2" == "sandbox download" ]]; then
  count=0
  if [[ -f "$OPENSHELL_TEST_DOWNLOAD_COUNT" ]]; then
    read -r count < "$OPENSHELL_TEST_DOWNLOAD_COUNT"
  fi
  count=$((count + 1))
  printf '%s\n' "$count" > "$OPENSHELL_TEST_DOWNLOAD_COUNT"
  if [[ "$OPENSHELL_TEST_FINAL_FAILURE" == "sync" ]] && [[ "$count" != "1" ]]; then
    exit 75
  fi
  destination="${!#}"
  mkdir -p "$destination"
  cp "$OPENSHELL_TEST_ARCHIVE" "$destination/$(basename "$4")"
elif [[ "$*" == *"/bin/tar -czf"* ]]; then
  mkdir -p "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize" "$OPENSHELL_TEST_REMOTE_WORKSPACE/agents"
  printf 'last live checkpoint\n' > "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize/run.json"
  /bin/tar -czf "$OPENSHELL_TEST_ARCHIVE" \
    -C "$OPENSHELL_TEST_REMOTE_RUN" . \
    -C "$OPENSHELL_TEST_REMOTE_WORKSPACE" agents
elif [[ "$*" == *"experimenter.openshell.inner"* ]]; then
  cp -a "$OPENSHELL_TEST_OUTPUT/openshell-live" "$OPENSHELL_TEST_BEFORE_SNAPSHOT"
  printf '{"id":"saved-run","agent":"source","strategy":"evolutionary","status":"completed","summary":"saved summary"}\n' \
    > "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize/run.json"
  exit 0
elif [[ "$1 $2" == "sandbox delete" ]]; then
  printf '%s\n' "$*" >> "$OPENSHELL_TEST_DELETE_LOG"
fi
"""),
        encoding="utf-8",
    )
    openshell.chmod(0o755)
    prepared_input = tmp_path / "prepared-input"
    prepared_input.mkdir()
    policy = tmp_path / "policy.yaml"
    policy.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "experiment"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "EXPERIMENTER_DEFAULT_PROVIDER": "optimizer-default",
        "EXPERIMENTER_CODE_CHANGE_PROPOSER_PROVIDER": "optimizer-proposer",
        "EXPERIMENTER_HARBOR_BRIDGE_URL": "http://host.openshell.internal:8765",
        "EXPERIMENTER_OUTPUT_SYNC_INTERVAL": "30",
        "OPENSHELL_TEST_ARCHIVE": str(tmp_path / "output.tar.gz"),
        "OPENSHELL_TEST_DOWNLOAD_COUNT": str(tmp_path / "download-count"),
        "OPENSHELL_TEST_FINAL_FAILURE": final_failure,
        "EXPERIMENTER_SANDBOX_NAME": "sync-fixture",
        "OPENSHELL_TEST_DELETE_LOG": str(tmp_path / "deleted-sandboxes"),
        "OPENSHELL_TEST_OUTPUT": str(output),
        "OPENSHELL_TEST_BEFORE_SNAPSHOT": str(tmp_path / "before-snapshot"),
        "OPENSHELL_TEST_RSYNC_COUNT": str(tmp_path / "rsync-count"),
        "OPENSHELL_TEST_REMOTE_RUN": str(tmp_path / "remote-workspace" / "experimenter" / "run"),
        "OPENSHELL_TEST_REMOTE_WORKSPACE": str(tmp_path / "remote-workspace"),
    }
    if force_remove:
        marker = tmp_path / "remove-sandbox"
        marker.touch()
        env["EXPERIMENTER_REMOVE_SANDBOX_MARKER"] = str(marker)

    result = subprocess.run(
        [str(OPEN_SHELL_ROOT / "run.sh"), str(prepared_input), str(output), str(policy)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    completed_checkpoint = output / "eval-and-optimize" / "run.json"
    deleted = tmp_path / "deleted-sandboxes"
    if final_failure == "sync-once":
        assert result.returncode == 0, result.stderr
        assert ExperimentRun.model_validate_json(completed_checkpoint.read_text()).status == "completed"
        assert deleted.read_text().strip() == "sandbox delete sync-fixture"
        assert (tmp_path / "rsync-count").read_text().strip() == "3"
        return
    assert result.returncode != 0
    assert not completed_checkpoint.exists()
    live_checkpoint = output / "openshell-live" / "eval-and-optimize" / "run.json"
    checkpoint = ExperimentRun.model_validate_json(live_checkpoint.read_text(encoding="utf-8"))
    if final_failure == "sync":
        assert checkpoint.status == "running"
        assert (tmp_path / "rsync-count").read_text().strip() == "3"
        before = tmp_path / "before-snapshot"
        live = output / "openshell-live"
        assert {
            str(path.relative_to(before)): path.read_bytes() if path.is_file() else None for path in before.rglob("*")
        } == {str(path.relative_to(live)): path.read_bytes() if path.is_file() else None for path in live.rglob("*")}
        assert (
            ExperimentRun.model_validate_json(
                (tmp_path / "remote-workspace" / "experimenter" / "run" / "eval-and-optimize" / "run.json").read_text()
            ).status
            == "completed"
        )
        if force_remove:
            assert deleted.read_text().strip() == "sandbox delete sync-fixture"
        else:
            assert not deleted.exists()
            assert "sync-fixture" in result.stderr
            assert "recover" in result.stderr.lower()
    else:
        assert checkpoint.status == "completed"
        assert deleted.read_text().strip() == "sandbox delete sync-fixture"
        assert (
            "OpenShell completed-output publication failed; preserving completed live output for recovery."
            in result.stderr
        )


def test_run_script_publishes_an_empty_live_output_before_a_checkpoint(tmp_path: Path) -> None:
    """Early OpenShell snapshots remain inspectable before optimizer state exists."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _install_fake_incremental_sync_tools(fake_bin)
    openshell = fake_bin / "openshell"
    openshell.write_text(
        _with_fake_ssh_config(r"""#!/usr/bin/env bash
set -euo pipefail
if [[ "$1 $2" == "sandbox download" ]]; then
  destination="${!#}"
  mkdir -p "$destination"
  cp "$OPENSHELL_TEST_ARCHIVE" "$destination/$(basename "$4")"
elif [[ "$*" == *"/bin/tar -czf"* ]]; then
  mkdir -p "$OPENSHELL_TEST_REMOTE_RUN" "$OPENSHELL_TEST_REMOTE_WORKSPACE/agents"
  /bin/tar -czf "$OPENSHELL_TEST_ARCHIVE" \
    -C "$OPENSHELL_TEST_REMOTE_RUN" . \
    -C "$OPENSHELL_TEST_REMOTE_WORKSPACE" agents
fi
"""),
        encoding="utf-8",
    )
    openshell.chmod(0o755)
    prepared_input = tmp_path / "prepared-input"
    prepared_input.mkdir()
    policy = tmp_path / "policy.yaml"
    policy.write_text("{}\\n", encoding="utf-8")
    output = tmp_path / "experiment"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "EXPERIMENTER_DEFAULT_PROVIDER": "optimizer-default",
        "EXPERIMENTER_CODE_CHANGE_PROPOSER_PROVIDER": "optimizer-proposer",
        "EXPERIMENTER_HARBOR_BRIDGE_URL": "http://host.openshell.internal:8765",
        "EXPERIMENTER_OUTPUT_SYNC_INTERVAL": "1",
        "OPENSHELL_TEST_ARCHIVE": str(tmp_path / "output.tar.gz"),
        "OPENSHELL_TEST_REMOTE_RUN": str(tmp_path / "remote-workspace" / "experimenter" / "run"),
        "OPENSHELL_TEST_REMOTE_WORKSPACE": str(tmp_path / "remote-workspace"),
    }

    result = subprocess.run(
        [str(OPEN_SHELL_ROOT / "run.sh"), str(prepared_input), str(output), str(policy)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert (output / "openshell-live").is_dir()


def _supervision_test_env(tmp_path: Path, openshell_script: str) -> tuple[dict[str, str], list[str]]:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _install_fake_incremental_sync_tools(fake_bin)
    openshell = fake_bin / "openshell"
    openshell.write_text(_with_fake_ssh_config(openshell_script), encoding="utf-8")
    openshell.chmod(0o755)
    prepared_input = tmp_path / "prepared-input"
    prepared_input.mkdir()
    policy = tmp_path / "policy.yaml"
    policy.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "experiment"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "EXPERIMENTER_DEFAULT_PROVIDER": "optimizer-default",
        "EXPERIMENTER_CODE_CHANGE_PROPOSER_PROVIDER": "optimizer-proposer",
        "EXPERIMENTER_HARBOR_BRIDGE_URL": "http://host.openshell.internal:8765",
        "EXPERIMENTER_OUTPUT_SYNC_INTERVAL": "1",
        "OPENSHELL_TEST_ARCHIVE": str(tmp_path / "output.tar.gz"),
        "OPENSHELL_TEST_COMMAND_LOG": str(tmp_path / "commands.log"),
        "OPENSHELL_TEST_REMOTE_RUN": str(tmp_path / "remote-workspace" / "experimenter" / "run"),
        "OPENSHELL_TEST_REMOTE_WORKSPACE": str(tmp_path / "remote-workspace"),
        "OPENSHELL_TEST_STATUS": str(tmp_path / "inner-status"),
    }
    command = [str(OPEN_SHELL_ROOT / "run.sh"), str(prepared_input), str(output), str(policy)]
    return env, command


def test_run_script_keeps_supervising_after_stream_failure_while_optimizer_is_alive(tmp_path: Path) -> None:
    """A dead exec stream neither ends nor deletes a still-running optimizer."""
    env, command = _supervision_test_env(
        tmp_path,
        r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$OPENSHELL_TEST_COMMAND_LOG"
if [[ "$1 $2" == "sandbox download" ]]; then
  destination="${!#}"
  mkdir -p "$destination"
  cp "$OPENSHELL_TEST_ARCHIVE" "$destination/$(basename "$4")"
elif [[ "$1 $2" == "sandbox delete" ]]; then
  exit 0
elif [[ "$*" == *"/bin/tar -czf"* ]]; then
  mkdir -p "$OPENSHELL_TEST_REMOTE_RUN" "$OPENSHELL_TEST_REMOTE_WORKSPACE/agents"
  /bin/tar -czf "$OPENSHELL_TEST_ARCHIVE" \
    -C "$OPENSHELL_TEST_REMOTE_RUN" . \
    -C "$OPENSHELL_TEST_REMOTE_WORKSPACE" agents
elif [[ "$*" == *"experimenter-state"* ]]; then
  status="running"
  [[ -f "$OPENSHELL_TEST_STATUS" ]] && read -r status < "$OPENSHELL_TEST_STATUS"
  printf 'experimenter-state:%s\n' "$status"
elif [[ "$*" == *"/usr/bin/tail"* ]]; then
  printf 'optimizer log survived\n'
elif [[ "$*" == *"experimenter.openshell.inner"* ]]; then
  exit 1
fi
""",
    )
    Path(env["OPENSHELL_TEST_STATUS"]).write_text("running\n", encoding="utf-8")
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    command_log = Path(env["OPENSHELL_TEST_COMMAND_LOG"])
    for _ in range(100):
        if command_log.exists() and "experimenter-state" in command_log.read_text(encoding="utf-8"):
            break
        time.sleep(0.05)
    else:
        process.kill()
        pytest.fail("host wrapper did not probe the optimizer after stream failure")

    assert process.poll() is None
    assert "sandbox delete" not in command_log.read_text(encoding="utf-8")

    Path(env["OPENSHELL_TEST_STATUS"]).write_text("completed:0\n", encoding="utf-8")
    stdout, stderr = process.communicate(timeout=5)

    assert process.returncode == 0, stderr
    assert "exec stream exited with status 1" in stderr
    assert "optimizer log survived" in stderr
    commands = command_log.read_text(encoding="utf-8").splitlines()
    assert next(index for index, value in enumerate(commands) if "sandbox delete" in value) > next(
        index for index, value in enumerate(commands) if "experimenter-state" in value
    )
    assert "OpenShell incremental output sync completed" in stdout


def test_run_script_removes_active_sandbox_on_explicit_cancel(tmp_path: Path) -> None:
    """Explicit cancellation deletes the sandbox even while its optimizer is active."""
    env, command = _supervision_test_env(
        tmp_path,
        r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$OPENSHELL_TEST_COMMAND_LOG"
if [[ "$*" == *"experimenter-state"* ]]; then
  printf 'experimenter-state:running\n'
elif [[ "$*" == *"experimenter.openshell.inner"* ]]; then
  exit 1
fi
""",
    )
    remove_marker = tmp_path / "remove-sandbox.requested"
    env["EXPERIMENTER_REMOVE_SANDBOX_MARKER"] = str(remove_marker)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    command_log = Path(env["OPENSHELL_TEST_COMMAND_LOG"])
    for _ in range(100):
        if command_log.exists() and "experimenter-state" in command_log.read_text(encoding="utf-8"):
            break
        time.sleep(0.05)
    else:
        process.kill()
        pytest.fail("host wrapper did not start the optimizer")

    remove_marker.touch()
    process.terminate()
    _, stderr = process.communicate(timeout=5)
    assert "sandbox delete" in command_log.read_text(encoding="utf-8"), stderr


def test_run_script_uses_sentinel_exit_code_after_stream_failure(tmp_path: Path) -> None:
    """A completed sentinel, rather than the failed stream, supplies the exit code."""
    env, command = _supervision_test_env(
        tmp_path,
        r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$OPENSHELL_TEST_COMMAND_LOG"
if [[ "$1 $2" == "sandbox download" ]]; then
  destination="${!#}"
  mkdir -p "$destination"
  cp "$OPENSHELL_TEST_ARCHIVE" "$destination/$(basename "$4")"
elif [[ "$*" == *"/bin/tar -czf"* ]]; then
  mkdir -p "$OPENSHELL_TEST_REMOTE_RUN" "$OPENSHELL_TEST_REMOTE_WORKSPACE/agents"
  /bin/tar -czf "$OPENSHELL_TEST_ARCHIVE" \
    -C "$OPENSHELL_TEST_REMOTE_RUN" . \
    -C "$OPENSHELL_TEST_REMOTE_WORKSPACE" agents
elif [[ "$*" == *"experimenter-state"* ]]; then
  count=0
  [[ -f "$OPENSHELL_TEST_STATUS" ]] && read -r count < "$OPENSHELL_TEST_STATUS"
  count=$((count + 1))
  printf '%s\n' "$count" > "$OPENSHELL_TEST_STATUS"
  if [[ "$count" == "1" ]]; then
    printf 'experimenter-state:running\n'
  else
    printf 'experimenter-state:completed:23\n'
  fi
elif [[ "$*" == *"/usr/bin/tail"* ]]; then
  printf 'sentinel failure detail\n'
elif [[ "$*" == *"experimenter.openshell.inner"* ]]; then
  exit 1
fi
""",
    )

    result = subprocess.run(command, check=False, capture_output=True, text=True, env=env, timeout=5)

    assert result.returncode == 23
    assert "sentinel failure detail" in result.stderr
    assert "sandbox delete" in Path(env["OPENSHELL_TEST_COMMAND_LOG"]).read_text(encoding="utf-8")


def test_run_script_cleanup_deletes_sandbox_before_optimizer_starts(tmp_path: Path) -> None:
    """A failed transport preflight cleans up a sandbox that never ran the optimizer."""
    env, command = _supervision_test_env(
        tmp_path,
        r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$OPENSHELL_TEST_COMMAND_LOG"
if [[ "$*" == *"printf \"running"* ]]; then
  exit 9
elif [[ "$*" == *"experimenter-state"* ]]; then
  printf 'experimenter-state:running\n'
fi
""",
    )

    result = subprocess.run(command, check=False, capture_output=True, text=True, env=env, timeout=5)

    assert result.returncode == 9
    assert "Refusing to delete OpenShell sandbox" not in result.stderr
    assert "sandbox delete" in Path(env["OPENSHELL_TEST_COMMAND_LOG"]).read_text(encoding="utf-8")


def test_run_script_keep_sandbox_still_prevents_cleanup_deletion(tmp_path: Path) -> None:
    """The explicit keep-sandbox setting continues to take precedence in cleanup."""
    env, command = _supervision_test_env(
        tmp_path,
        r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$OPENSHELL_TEST_COMMAND_LOG"
if [[ "$1 $2" == "sandbox download" ]]; then
  destination="${!#}"
  mkdir -p "$destination"
  cp "$OPENSHELL_TEST_ARCHIVE" "$destination/$(basename "$4")"
elif [[ "$*" == *"/bin/tar -czf"* ]]; then
  mkdir -p "$OPENSHELL_TEST_REMOTE_RUN" "$OPENSHELL_TEST_REMOTE_WORKSPACE/agents"
  /bin/tar -czf "$OPENSHELL_TEST_ARCHIVE" \
    -C "$OPENSHELL_TEST_REMOTE_RUN" . \
    -C "$OPENSHELL_TEST_REMOTE_WORKSPACE" agents
fi
""",
    )
    env["EXPERIMENTER_KEEP_SANDBOX"] = "1"

    result = subprocess.run(command, check=False, capture_output=True, text=True, env=env, timeout=5)

    assert result.returncode == 0, result.stderr
    commands = Path(env["OPENSHELL_TEST_COMMAND_LOG"]).read_text(encoding="utf-8")
    assert "sandbox delete" not in commands
    assert "Refusing to delete" not in result.stderr


def test_run_script_retries_live_output_after_a_transient_sync_failure(tmp_path: Path) -> None:
    """A failed periodic checkpoint leaves its worker alive for a later publish."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _install_fake_incremental_sync_tools(fake_bin)
    openshell = fake_bin / "openshell"
    openshell.write_text(
        _with_fake_ssh_config(r"""#!/usr/bin/env bash
set -euo pipefail
if [[ "$1 $2" == "sandbox download" ]]; then
  destination="${!#}"
  count=0
  if [[ -f "$OPENSHELL_TEST_DOWNLOAD_COUNT" ]]; then
    read -r count < "$OPENSHELL_TEST_DOWNLOAD_COUNT"
  fi
  count=$((count + 1))
  printf '%s\n' "$count" > "$OPENSHELL_TEST_DOWNLOAD_COUNT"
  mkdir -p "$destination"
  cp "$OPENSHELL_TEST_ARCHIVE" "$destination/$(basename "$4")"
  if [[ "$count" == "2" ]]; then
    test "$(cat "$OPENSHELL_TEST_OUTPUT/openshell-live/eval-and-optimize/run.json")" = "initial checkpoint"
    printf '%s\n' "$destination" > "$OPENSHELL_TEST_FAILED_PATHS"
    exit 75
  elif [[ "$count" == "3" ]]; then
    test "$(cat "$OPENSHELL_TEST_OUTPUT/openshell-live/eval-and-optimize/run.json")" = "initial checkpoint"
    while IFS= read -r failed_path; do
      test ! -e "$failed_path"
    done < "$OPENSHELL_TEST_FAILED_PATHS"
  fi
elif [[ "$*" == *"/bin/tar -czf"* ]]; then
  count=0
  if [[ -f "$OPENSHELL_TEST_ARCHIVE_COUNT" ]]; then
    read -r count < "$OPENSHELL_TEST_ARCHIVE_COUNT"
  fi
  count=$((count + 1))
  printf '%s\n' "$count" > "$OPENSHELL_TEST_ARCHIVE_COUNT"
  mkdir -p "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize" "$OPENSHELL_TEST_REMOTE_WORKSPACE/agents/agent-0"
  if [[ "$count" == "1" ]]; then
    printf 'initial checkpoint\n' > "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize/run.json"
  elif [[ "$count" == "2" ]]; then
    printf 'partial checkpoint\n' > "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize/run.json"
  else
    printf 'retried checkpoint\n' > "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize/run.json"
  fi
  printf 'candidate\n' > "$OPENSHELL_TEST_REMOTE_WORKSPACE/agents/agent-0/main.py"
  /bin/tar -czf "$OPENSHELL_TEST_ARCHIVE" \
    -C "$OPENSHELL_TEST_REMOTE_RUN" . \
    -C "$OPENSHELL_TEST_REMOTE_WORKSPACE" agents
elif [[ "$*" == *"experimenter.openshell.inner"* ]]; then
  for _ in {1..40}; do
    if [[ -f "$OPENSHELL_TEST_OUTPUT/openshell-live/eval-and-optimize/run.json" ]] &&
      [[ "$(cat "$OPENSHELL_TEST_OUTPUT/openshell-live/eval-and-optimize/run.json")" == "retried checkpoint" ]]; then
      exit 0
    fi
    sleep 0.1
  done
  exit 42
fi
"""),
        encoding="utf-8",
    )
    openshell.chmod(0o755)
    prepared_input = tmp_path / "prepared-input"
    prepared_input.mkdir()
    policy = tmp_path / "policy.yaml"
    policy.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "experiment"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "EXPERIMENTER_DEFAULT_PROVIDER": "optimizer-default",
        "EXPERIMENTER_CODE_CHANGE_PROPOSER_PROVIDER": "optimizer-proposer",
        "EXPERIMENTER_HARBOR_BRIDGE_URL": "http://host.openshell.internal:8765",
        "EXPERIMENTER_OUTPUT_SYNC_INTERVAL": "1",
        "OPENSHELL_TEST_ARCHIVE": str(tmp_path / "output.tar.gz"),
        "OPENSHELL_TEST_ARCHIVE_COUNT": str(tmp_path / "archive-count"),
        "OPENSHELL_TEST_DOWNLOAD_COUNT": str(tmp_path / "download-count"),
        "OPENSHELL_TEST_FAILED_PATHS": str(tmp_path / "failed-paths"),
        "OPENSHELL_TEST_MUTABLE_CANDIDATE": str(tmp_path / "mutable-candidate-count"),
        "OPENSHELL_TEST_RETRY_CHECKPOINT": "1",
        "OPENSHELL_TEST_RSYNC_COUNT": str(tmp_path / "rsync-count"),
        "OPENSHELL_TEST_OUTPUT": str(output),
        "OPENSHELL_TEST_REMOTE_RUN": str(tmp_path / "remote-workspace" / "experimenter" / "run"),
        "OPENSHELL_TEST_REMOTE_WORKSPACE": str(tmp_path / "remote-workspace"),
    }

    result = subprocess.run(
        [str(OPEN_SHELL_ROOT / "run.sh"), str(prepared_input), str(output), str(policy)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )

    assert result.returncode == 0, result.stderr
    assert "WARNING: OpenShell live-output sync failed; retrying in 1 seconds." in result.stderr
    completed_checkpoint = output / "eval-and-optimize" / "run.json"
    assert completed_checkpoint.read_text(encoding="utf-8") == "retried checkpoint\n"
    candidates = output / "eval-and-optimize" / "agents"
    assert (candidates / "agent-retired" / "main.py").read_text(encoding="utf-8") == "retired\n"
    assert (candidates / "agent-mutable" / "main.py").read_text(encoding="utf-8") == "second\n"
    assert not (candidates / "agent-mutable" / "obsolete.py").exists()
    assert not (output / "openshell-live" / "eval-and-optimize").exists()
    assert not list(output.glob(".openshell-live.sync.*"))


def test_run_script_terminates_an_in_flight_periodic_sync_before_final_publish(tmp_path: Path) -> None:
    """Shutdown reaps a blocked periodic download before publishing final output."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _install_fake_incremental_sync_tools(fake_bin)
    openshell = fake_bin / "openshell"
    openshell.write_text(
        _with_fake_ssh_config(r"""#!/usr/bin/env bash
set -euo pipefail
if [[ "$1 $2" == "sandbox download" ]]; then
  destination="${!#}"
  mkdir -p "$destination"
  cp "$OPENSHELL_TEST_ARCHIVE" "$destination/$(basename "$4")"
elif [[ "$*" == *"/bin/tar -czf"* ]]; then
  count=0
  if [[ -f "$OPENSHELL_TEST_ARCHIVE_COUNT" ]]; then
    read -r count < "$OPENSHELL_TEST_ARCHIVE_COUNT"
  fi
  count=$((count + 1))
  printf '%s\n' "$count" > "$OPENSHELL_TEST_ARCHIVE_COUNT"
  if [[ "$count" == "2" ]]; then
    trap 'printf "terminated\n" > "$OPENSHELL_TEST_TERMINATED"; exit 143' TERM INT
    touch "$OPENSHELL_TEST_BLOCKED"
    sleep 10
    printf 'survived\n' > "$OPENSHELL_TEST_SURVIVED"
  fi
  mkdir -p "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize" "$OPENSHELL_TEST_REMOTE_WORKSPACE/agents/agent-0"
  if [[ "$count" == "1" ]]; then
    printf 'initial checkpoint\n' > "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize/run.json"
  else
    printf 'final checkpoint\n' > "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize/run.json"
  fi
  printf 'candidate\n' > "$OPENSHELL_TEST_REMOTE_WORKSPACE/agents/agent-0/main.py"
  /bin/tar -czf "$OPENSHELL_TEST_ARCHIVE" \
    -C "$OPENSHELL_TEST_REMOTE_RUN" . \
    -C "$OPENSHELL_TEST_REMOTE_WORKSPACE" agents
elif [[ "$*" == *"experimenter.openshell.inner"* ]]; then
  for _ in {1..40}; do
    [[ -f "$OPENSHELL_TEST_BLOCKED" ]] && exit 0
    sleep 0.1
  done
  exit 42
fi
"""),
        encoding="utf-8",
    )
    openshell.chmod(0o755)
    prepared_input = tmp_path / "prepared-input"
    prepared_input.mkdir()
    policy = tmp_path / "policy.yaml"
    policy.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "experiment"
    terminated = tmp_path / "terminated"
    survived = tmp_path / "survived"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "EXPERIMENTER_DEFAULT_PROVIDER": "optimizer-default",
        "EXPERIMENTER_CODE_CHANGE_PROPOSER_PROVIDER": "optimizer-proposer",
        "EXPERIMENTER_HARBOR_BRIDGE_URL": "http://host.openshell.internal:8765",
        "EXPERIMENTER_OUTPUT_SYNC_INTERVAL": "1",
        "OPENSHELL_TEST_ARCHIVE": str(tmp_path / "output.tar.gz"),
        "OPENSHELL_TEST_ARCHIVE_COUNT": str(tmp_path / "archive-count"),
        "OPENSHELL_TEST_BLOCKED": str(tmp_path / "blocked"),
        "OPENSHELL_TEST_RSYNC_COUNT": str(tmp_path / "rsync-count"),
        "OPENSHELL_TEST_OUTPUT": str(output),
        "OPENSHELL_TEST_REMOTE_RUN": str(tmp_path / "remote-workspace" / "experimenter" / "run"),
        "OPENSHELL_TEST_REMOTE_WORKSPACE": str(tmp_path / "remote-workspace"),
        "OPENSHELL_TEST_SURVIVED": str(survived),
        "OPENSHELL_TEST_TERMINATED": str(terminated),
    }

    result = subprocess.run(
        [str(OPEN_SHELL_ROOT / "run.sh"), str(prepared_input), str(output), str(policy)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert Path(env["OPENSHELL_TEST_BLOCKED"]).is_file()
    assert not survived.exists()
    assert not list(output.glob(".openshell-live.*"))
    assert not list(output.glob(".openshell-download.*"))
    completed_checkpoint = output / "eval-and-optimize" / "run.json"
    assert completed_checkpoint.read_text(encoding="utf-8") == "final checkpoint\n"


def test_run_script_interrupts_the_periodic_delay_when_the_optimizer_finishes(tmp_path: Path) -> None:
    """Shutdown does not wait for the next long periodic synchronization interval."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _install_fake_incremental_sync_tools(fake_bin)
    sleep_started = tmp_path / "sleep-started"
    sleep_terminated = tmp_path / "sleep-terminated"
    sleeper = fake_bin / "sleep"
    sleeper.write_text(
        r"""#!/usr/bin/env bash
set -euo pipefail
trap 'printf "terminated\n" > "$OPENSHELL_TEST_SLEEP_TERMINATED"; exit 143' TERM INT
touch "$OPENSHELL_TEST_SLEEP_STARTED"
/bin/sleep "$1"
""",
        encoding="utf-8",
    )
    sleeper.chmod(0o755)
    openshell = fake_bin / "openshell"
    openshell.write_text(
        _with_fake_ssh_config(r"""#!/usr/bin/env bash
set -euo pipefail
if [[ "$1 $2" == "sandbox download" ]]; then
  destination="${!#}"
  mkdir -p "$destination"
  cp "$OPENSHELL_TEST_ARCHIVE" "$destination/$(basename "$4")"
elif [[ "$*" == *"/bin/tar -czf"* ]]; then
  mkdir -p "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize" "$OPENSHELL_TEST_REMOTE_WORKSPACE/agents/agent-0"
  printf 'final checkpoint\n' > "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize/run.json"
  printf 'candidate\n' > "$OPENSHELL_TEST_REMOTE_WORKSPACE/agents/agent-0/main.py"
  /bin/tar -czf "$OPENSHELL_TEST_ARCHIVE" \
    -C "$OPENSHELL_TEST_REMOTE_RUN" . \
    -C "$OPENSHELL_TEST_REMOTE_WORKSPACE" agents
elif [[ "$*" == *"experimenter.openshell.inner"* ]]; then
  for _ in {1..80}; do
    [[ -f "$OPENSHELL_TEST_SLEEP_STARTED" ]] && exit 0
    /bin/sleep 0.05
  done
  exit 42
fi
"""),
        encoding="utf-8",
    )
    openshell.chmod(0o755)
    prepared_input = tmp_path / "prepared-input"
    prepared_input.mkdir()
    policy = tmp_path / "policy.yaml"
    policy.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "experiment"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "EXPERIMENTER_DEFAULT_PROVIDER": "optimizer-default",
        "EXPERIMENTER_CODE_CHANGE_PROPOSER_PROVIDER": "optimizer-proposer",
        "EXPERIMENTER_HARBOR_BRIDGE_URL": "http://host.openshell.internal:8765",
        "EXPERIMENTER_OUTPUT_SYNC_INTERVAL": "30",
        "OPENSHELL_TEST_ARCHIVE": str(tmp_path / "output.tar.gz"),
        "OPENSHELL_TEST_REMOTE_RUN": str(tmp_path / "remote-workspace" / "experimenter" / "run"),
        "OPENSHELL_TEST_REMOTE_WORKSPACE": str(tmp_path / "remote-workspace"),
        "OPENSHELL_TEST_SLEEP_STARTED": str(sleep_started),
        "OPENSHELL_TEST_SLEEP_TERMINATED": str(sleep_terminated),
    }

    result = subprocess.run(
        [str(OPEN_SHELL_ROOT / "run.sh"), str(prepared_input), str(output), str(policy)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=5,
    )

    assert result.returncode == 0, result.stderr
    assert sleep_terminated.read_text(encoding="utf-8") == "terminated\n"
    completed_checkpoint = output / "eval-and-optimize" / "run.json"
    assert completed_checkpoint.read_text(encoding="utf-8") == "final checkpoint\n"


def test_run_script_syncs_failure_output_without_masking_runner_status(tmp_path: Path) -> None:
    """A failed optimizer still syncs its output and returns its original status."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _install_fake_incremental_sync_tools(fake_bin)
    openshell = fake_bin / "openshell"
    openshell.write_text(
        _with_fake_ssh_config(r"""#!/usr/bin/env bash
set -euo pipefail
if [[ "$1 $2" == "sandbox download" ]]; then
  destination="${!#}"
  mkdir -p "$destination"
  cp "$OPENSHELL_TEST_ARCHIVE" "$destination/$(basename "$4")"
elif [[ "$*" == *"/bin/tar -czf"* ]]; then
  mkdir -p "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize" "$OPENSHELL_TEST_REMOTE_WORKSPACE/agents"
  /bin/tar -czf "$OPENSHELL_TEST_ARCHIVE" \
    -C "$OPENSHELL_TEST_REMOTE_RUN" . \
    -C "$OPENSHELL_TEST_REMOTE_WORKSPACE" agents
elif [[ "$*" == *"experimenter-state"* ]]; then
  printf 'experimenter-state:completed:37\n'
elif [[ "$*" == *"experimenter.openshell.inner"* ]]; then
  mkdir -p "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize"
  printf 'failed checkpoint\n' > "$OPENSHELL_TEST_REMOTE_RUN/eval-and-optimize/run.json"
  exit 37
fi
"""),
        encoding="utf-8",
    )
    openshell.chmod(0o755)
    prepared_input = tmp_path / "prepared-input"
    prepared_input.mkdir()
    policy = tmp_path / "policy.yaml"
    policy.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "experiment"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "EXPERIMENTER_DEFAULT_PROVIDER": "optimizer-default",
        "EXPERIMENTER_CODE_CHANGE_PROPOSER_PROVIDER": "optimizer-proposer",
        "EXPERIMENTER_HARBOR_BRIDGE_URL": "http://host.openshell.internal:8765",
        "EXPERIMENTER_OUTPUT_SYNC_INTERVAL": "1",
        "OPENSHELL_TEST_ARCHIVE": str(tmp_path / "output.tar.gz"),
        "OPENSHELL_TEST_REMOTE_RUN": str(tmp_path / "remote-workspace" / "experimenter" / "run"),
        "OPENSHELL_TEST_REMOTE_WORKSPACE": str(tmp_path / "remote-workspace"),
    }

    result = subprocess.run(
        [str(OPEN_SHELL_ROOT / "run.sh"), str(prepared_input), str(output), str(policy)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 37, result.stderr
    checkpoint = output / "openshell-live" / "eval-and-optimize" / "run.json"
    assert checkpoint.read_text(encoding="utf-8") == "failed checkpoint\n"
    assert not (output / "eval-and-optimize").exists()


def test_run_script_does_not_mask_runner_status_when_failure_sync_fails(tmp_path: Path) -> None:
    """A best-effort failure snapshot cannot replace the optimizer's status."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _install_fake_incremental_sync_tools(fake_bin)
    openshell = fake_bin / "openshell"
    openshell.write_text(
        _with_fake_ssh_config(r"""#!/usr/bin/env bash
set -euo pipefail
if [[ "$*" == *"/bin/tar -czf"* ]]; then
  count=0
  if [[ -f "$OPENSHELL_TEST_ARCHIVE_COUNT" ]]; then
    read -r count < "$OPENSHELL_TEST_ARCHIVE_COUNT"
  fi
  count=$((count + 1))
  printf '%s\n' "$count" > "$OPENSHELL_TEST_ARCHIVE_COUNT"
  [[ "$count" == "1" ]] || exit 75
  mkdir -p "$OPENSHELL_TEST_REMOTE_RUN" "$OPENSHELL_TEST_REMOTE_WORKSPACE/agents"
  /bin/tar -czf "$OPENSHELL_TEST_ARCHIVE" \
    -C "$OPENSHELL_TEST_REMOTE_RUN" . \
    -C "$OPENSHELL_TEST_REMOTE_WORKSPACE" agents
elif [[ "$1 $2" == "sandbox download" ]]; then
  destination="${!#}"
  mkdir -p "$destination"
  cp "$OPENSHELL_TEST_ARCHIVE" "$destination/$(basename "$4")"
elif [[ "$*" == *"experimenter-state"* ]]; then
  printf 'experimenter-state:completed:37\n'
elif [[ "$*" == *"experimenter.openshell.inner"* ]]; then
  exit 37
fi
"""),
        encoding="utf-8",
    )
    openshell.chmod(0o755)
    prepared_input = tmp_path / "prepared-input"
    prepared_input.mkdir()
    policy = tmp_path / "policy.yaml"
    policy.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "experiment"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "EXPERIMENTER_DEFAULT_PROVIDER": "optimizer-default",
        "EXPERIMENTER_CODE_CHANGE_PROPOSER_PROVIDER": "optimizer-proposer",
        "EXPERIMENTER_HARBOR_BRIDGE_URL": "http://host.openshell.internal:8765",
        "EXPERIMENTER_OUTPUT_SYNC_INTERVAL": "1",
        "OPENSHELL_TEST_ARCHIVE": str(tmp_path / "output.tar.gz"),
        "OPENSHELL_TEST_ARCHIVE_COUNT": str(tmp_path / "archive-count"),
        "OPENSHELL_TEST_FAIL_AFTER_FIRST_SYNC": "1",
        "OPENSHELL_TEST_RSYNC_COUNT": str(tmp_path / "rsync-count"),
        "OPENSHELL_TEST_REMOTE_RUN": str(tmp_path / "remote-workspace" / "experimenter" / "run"),
        "OPENSHELL_TEST_REMOTE_WORKSPACE": str(tmp_path / "remote-workspace"),
    }

    result = subprocess.run(
        [str(OPEN_SHELL_ROOT / "run.sh"), str(prepared_input), str(output), str(policy)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 37, result.stderr
    assert (output / "openshell-live").is_dir()
    assert "OpenShell final output sync failed" not in result.stderr


def test_provider_setup_configures_only_the_harbor_bridge(tmp_path: Path) -> None:
    """Verify provider setup configures only the harbor bridge."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    openshell = fake_bin / "openshell"
    openshell.write_text(
        r"""#!/usr/bin/env bash
printf '%s\n' "$*" >> "$OPENSHELL_TEST_LOG"
if [[ "$*" == provider\ profile\ export* && "${OPENSHELL_TEST_PROFILE_EXISTS:-1}" == "0" ]]; then
  exit 1
fi
""",
        encoding="utf-8",
    )
    openshell.chmod(0o755)
    command_log = tmp_path / "openshell.log"
    profile_dir = tmp_path / "profiles"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "OPENSHELL_TEST_LOG": str(command_log),
        "EXPERIMENTER_HARBOR_BRIDGE_TOKEN": "bridge-token",
        "EXPERIMENTER_PROVIDER_PROFILE_DIR": str(profile_dir),
    }

    result = subprocess.run(
        [str(OPEN_SHELL_ROOT / "configure-providers.sh")],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    commands = command_log.read_text(encoding="utf-8").splitlines()
    bridge_provider_delete = commands.index("provider delete experimenter-harbor-bridge")
    profile_delete = commands.index("provider profile delete experimenter-harbor-bridge")
    profile_lint = commands.index(f"provider profile lint --from {profile_dir}")
    profile_import = commands.index(f"provider profile import --from {profile_dir}")
    assert bridge_provider_delete < profile_delete < profile_lint < profile_import
    assert not any("experimenter-inference" in command for command in commands)

    missing_profile_log = tmp_path / "missing-profile.log"
    missing_profile_env = {
        **env,
        "OPENSHELL_TEST_LOG": str(missing_profile_log),
        "OPENSHELL_TEST_PROFILE_EXISTS": "0",
    }
    missing_profile_result = subprocess.run(
        [str(OPEN_SHELL_ROOT / "configure-providers.sh")],
        check=False,
        capture_output=True,
        text=True,
        env=missing_profile_env,
    )

    assert missing_profile_result.returncode == 0, missing_profile_result.stderr
    missing_profile_commands = missing_profile_log.read_text(encoding="utf-8").splitlines()
    profile_commands = [command for command in missing_profile_commands if command.startswith("provider profile")]
    assert profile_commands == [
        "provider profile export experimenter-harbor-bridge -o yaml",
        f"provider profile lint --from {profile_dir}",
        f"provider profile import --from {profile_dir}",
    ]


def test_test_module_import_does_not_replace_real_runner() -> None:
    """Verify test module import does not replace real runner."""
    assert callable(run_experimenter)


@pytest.mark.parametrize(
    ("location", "state"),
    [(location, state) for location in ("published", "live") for state in ("orphan", "corrupt", "completed")]
    + [("published", "interrupted")],
)
@pytest.mark.parametrize("boundary", ["preparation", "launcher"])
async def test_host_checkpoint_rejection_preserves_all_artifacts(
    tmp_path: Path, location: str, state: str, boundary: str
) -> None:
    inputs = _resolved_inputs(tmp_path)
    output = tmp_path / "experiment"
    prepared = await prepare_openshell_run(inputs, experiment_dir=output)
    checkpoint_root = output if location == "published" else output / "openshell-live"
    checkpoint = checkpoint_root / "eval-and-optimize"
    checkpoint.mkdir(parents=True)
    if state == "orphan":
        (checkpoint / "candidates").mkdir()
        (checkpoint / "candidates" / "agent-0.json").write_text("{}", encoding="utf-8")
    elif state == "corrupt":
        (checkpoint / "run.json").write_text("{", encoding="utf-8")
    else:
        (checkpoint / "run.json").write_text(
            json.dumps(
                {
                    "id": "saved-run",
                    "agent": "source",
                    "strategy": inputs.config.strategy,
                    "status": "completed" if state == "completed" else "running",
                }
            ),
            encoding="utf-8",
        )
    (checkpoint / "OPTIMIZATION.md").write_text("preserve report", encoding="utf-8")
    (checkpoint_root / "source.py").write_text("preserve source", encoding="utf-8")

    def snapshot() -> dict[str, bytes | None]:
        return {
            str(path.relative_to(tmp_path)): path.read_bytes() if path.is_file() else None
            for path in tmp_path.rglob("*")
        }

    before = snapshot()
    with pytest.raises(ValueError):
        if boundary == "preparation":
            await prepare_openshell_run(inputs, experiment_dir=output)
        else:
            launcher.launch_openshell_run(prepared, experiment_dir=output, env={})
    assert snapshot() == before


async def test_host_preparation_reuses_valid_interrupted_checkpoint(tmp_path: Path) -> None:
    inputs = _resolved_inputs(tmp_path)
    output = tmp_path / "experiment"
    prepared = await prepare_openshell_run(inputs, experiment_dir=output)
    checkpoint_root = output / "openshell-live"
    checkpoint = checkpoint_root / "eval-and-optimize"
    checkpoint.mkdir(parents=True)
    run_path = checkpoint / "run.json"
    run_path.write_text(
        json.dumps({"id": "saved-run", "agent": "source", "strategy": inputs.config.strategy, "status": "running"}),
        encoding="utf-8",
    )
    before = run_path.read_bytes()
    resumed = await prepare_openshell_run(inputs, experiment_dir=output)
    assert resumed.root == prepared.root
    assert run_path.read_bytes() == before


def _completed_live_output(output: Path) -> bytes:
    checkpoint = output / "openshell-live" / "eval-and-optimize"
    checkpoint.mkdir(parents=True)
    winner = checkpoint / "agents" / "agent-1"
    winner.mkdir(parents=True)
    (winner / "main.py").write_text("saved winner", encoding="utf-8")
    (checkpoint / "candidates").mkdir()
    candidate = make_candidate(label="agent-1", run_id="saved-run", artifact=winner.as_uri())
    (checkpoint / "candidates" / "agent-1.json").write_text(candidate.model_dump_json(), encoding="utf-8")
    run = ExperimentRun(
        id="saved-run",
        agent="source",
        strategy="evolutionary",
        status="completed",
        winner_agent="agent-1",
        summary="saved terminal summary",
    )
    (checkpoint / "run.json").write_text(run.model_dump_json(), encoding="utf-8")
    (checkpoint / "OPTIMIZATION.md").write_text("saved full report", encoding="utf-8")
    metadata = output / "openshell-runtime" / "host" / "launch.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(
        json.dumps(
            {
                "mode": "openshell",
                "image": "fixture@sha256:actual",
                "image_id": "sha256:actual",
                "policy_mode": "strict",
            }
        ),
        encoding="utf-8",
    )
    return (checkpoint / "run.json").read_bytes()


def test_completed_live_output_recovery_preserves_checkpoint_and_provenance(tmp_path: Path) -> None:
    output = tmp_path / "experiment"
    original = _completed_live_output(output)
    metadata = read_openshell_launch_metadata(output)
    recovered = recover_completed_openshell_output(output, strategy_name="evolutionary")
    assert recovered is not None and recovered.summary == "saved terminal summary"
    published = output / "eval-and-optimize"
    assert (published / "run.json").read_bytes() == original
    assert (published / "OPTIMIZATION.md").read_text() == "saved full report"
    assert (published / "agents" / "agent-1" / "main.py").read_text() == "saved winner"
    assert not (output / "openshell-live" / "eval-and-optimize").exists()
    assert read_openshell_launch_metadata(output) == metadata


@pytest.mark.parametrize("failure", ["metadata", "winner", "existing-output", "publication", "strategy"])
def test_invalid_completed_recovery_preserves_live_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    output = tmp_path / "experiment"
    _completed_live_output(output)
    if failure == "metadata":
        (output / "openshell-runtime" / "host" / "launch.json").unlink()
    elif failure == "winner":
        shutil.rmtree(output / "openshell-live" / "eval-and-optimize" / "agents" / "agent-1")
    elif failure == "existing-output":
        (output / "eval-and-optimize").mkdir()
        (output / "eval-and-optimize" / "run.json").write_text("preserve published output", encoding="utf-8")
    elif failure == "publication":

        def failed_rename(self, target):
            raise OSError("publication unavailable")

        monkeypatch.setattr(Path, "rename", failed_rename)
    before = {
        str(path.relative_to(output)): path.read_bytes() if path.is_file() else None for path in output.rglob("*")
    }
    with pytest.raises((ValueError, OSError)):
        recover_completed_openshell_output(output, strategy_name="other" if failure == "strategy" else "evolutionary")
    after = {str(path.relative_to(output)): path.read_bytes() if path.is_file() else None for path in output.rglob("*")}
    assert after == before


def test_launcher_recovers_completed_output_without_starting_optimizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "experiment"
    _completed_live_output(output)
    prepared = PreparedOpenShellRun(
        output / "openshell-runtime", tmp_path / "catalog", tmp_path / "input", tmp_path / "manifest"
    )
    _write_manifest_fixture(prepared)
    launch = Mock(side_effect=AssertionError("optimizer must not run"))
    monkeypatch.setattr(launcher, "_launch_openshell_run", launch)
    result = launcher.launch_openshell_run(prepared, experiment_dir=output, env={})
    assert result.output == "saved terminal summary"
    assert result.image == "fixture@sha256:actual"
    assert result.image_id == "sha256:actual"
    launch.assert_not_called()


def test_running_recovery_probe_does_not_parse_candidate_population(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from experimenter.openshell import preparation

    checkpoint = tmp_path / "openshell-live" / "eval-and-optimize"
    checkpoint.mkdir(parents=True)
    (checkpoint / "run.json").write_text('{"status": "running"}', encoding="utf-8")
    loader = Mock(side_effect=AssertionError("full validation belongs to the lifecycle guard"))
    monkeypatch.setattr(preparation, "load_run_checkpoint", loader)
    assert recover_completed_openshell_output(tmp_path, strategy_name="evolutionary") is None
    loader.assert_not_called()


def test_launcher_recovery_rejects_strategy_mismatch_without_mutation(tmp_path: Path) -> None:
    output = tmp_path / "experiment"
    _completed_live_output(output)
    checkpoint = output / "openshell-live" / "eval-and-optimize" / "run.json"
    payload = json.loads(checkpoint.read_text())
    payload["strategy"] = "other"
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")
    prepared = PreparedOpenShellRun(
        output / "openshell-runtime", tmp_path / "catalog", tmp_path / "input", tmp_path / "manifest"
    )
    _write_manifest_fixture(prepared)
    before = {
        str(path.relative_to(tmp_path)): path.read_bytes() if path.is_file() else None for path in tmp_path.rglob("*")
    }
    with pytest.raises(ValueError, match="uses strategy"):
        launcher.launch_openshell_run(prepared, experiment_dir=output, env={})
    after = {
        str(path.relative_to(tmp_path)): path.read_bytes() if path.is_file() else None for path in tmp_path.rglob("*")
    }
    assert after == before


@pytest.mark.parametrize("failure", ["timeout", "during_shutdown", "already_exited"])
def test_bridge_stop_reports_cleanup_failure_and_closes_log(tmp_path: Path, failure: str) -> None:
    process = Mock()
    process.poll.return_value = 1 if failure == "already_exited" else None
    process.wait.side_effect = [subprocess.TimeoutExpired("bridge", 120), -9] if failure == "timeout" else [1]
    log_path = tmp_path / "bridge.log"
    log = log_path.open("wb")
    bridge = launcher.HarborBridge(endpoint="http://unused", process=process, log_path=log_path, log_handle=log)
    with pytest.raises(
        launcher.OpenShellLaunchError, match="cleanup timed out" if failure == "timeout" else "cleanup failed"
    ):
        bridge.stop()
    assert log.closed
    if failure == "timeout":
        process.kill.assert_called_once()
    bridge.stop()
    assert process.terminate.call_count == (0 if failure == "already_exited" else 1)


def test_bridge_stop_allows_cleanup_longer_than_ten_seconds(tmp_path: Path) -> None:
    ready = tmp_path / "ready"
    cleaned = tmp_path / "cleaned"
    script = (
        "import signal, time\n"
        "from pathlib import Path\n"
        "def stop(*args):\n"
        "    time.sleep(10.1)\n"
        f"    Path({str(cleaned)!r}).touch()\n"
        "    raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        f"Path({str(ready)!r}).touch()\n"
        "while True: time.sleep(1)\n"
    )
    process = subprocess.Popen([sys.executable, "-c", script])
    bridge = launcher.HarborBridge(endpoint="http://unused", process=process)
    try:
        deadline = time.monotonic() + 5
        while not ready.exists():
            assert process.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.01)
        bridge.stop()
        assert cleaned.exists()
        assert process.returncode == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
