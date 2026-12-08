# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import yaml
from doubles import make_candidate
from harbor.models.task.id import GitTaskId

from benchmarks import manage, registry, runner, source
from benchmarks import run as benchmark_run
from benchmarks.config import ExperimentConfig, RunProfile, load_experiment_config
from benchmarks.registry import (
    BaselineRegistry,
    BenchmarkRegistry,
    LoadedRegistries,
)
from benchmarks.source import export_git_tree
from experimenter.coding_agent.config import CodingAgentConfig
from experimenter.entities import EvaluationResult, ExperimentRun, MetricResult, TrialResult
from experimenter.model_clients import ConfiguredModelRefs, ModelConnection
from experimenter.openshell.launcher import RuntimeImageSource


def _benchmark_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "default_benchmark": "example@1",
        "benchmarks": [
            {
                "id": "example",
                "version": "1",
                "description": "Example",
                "dataset": "example@1",
                "baselines": ["example-agent@1"],
            }
        ],
    }


def _baseline_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "baselines": [
            {
                "id": "example-agent",
                "version": "1",
                "description": "Example agent",
                "source": {"commit": "b" * 40, "path": "examples/example"},
                "framework_skills": ["framework-skills/nooa"],
                "agent_spec": "# Example\n",
            }
        ],
    }


def _profile_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "tasks": {"train": ["train-task"], "validation": ["validation-task"], "test": ["test-task"]},
        "evaluation_attempts": 1,
        "evaluation_concurrency": 1,
        "optimizer": {
            "max_rounds": 1,
            "min_rounds_before_stopping": 1,
            "max_survivors": 1,
            "max_proposals": 1,
            "max_trajectory_tasks": 0,
            "trajectory_scorer": None,
            "terminator": None,
            "objective_function": [{"name": "reward", "direction": "maximize"}],
        },
    }


def _baseline_profile() -> RunProfile:
    payload = _profile_payload()
    payload.pop("optimizer")
    return RunProfile.model_validate(payload)


def _shared_baseline(
    family: Path,
    *,
    loaded: LoadedRegistries,
    profile: RunProfile,
    agent_dir: Path,
    environment: dict[str, str] | None = None,
    allowed_hosts: list[str] | None = None,
) -> Path:
    retry = runner.HarborEvaluatorConfig().retry.model_dump(mode="json")
    for key in ("include_exceptions", "exclude_exceptions"):
        if retry[key] is not None:
            retry[key] = sorted(retry[key])
    config = {
        "baseline": {
            **loaded.baseline_registry.baselines[0].model_dump(mode="json"),
            "sha256": runner._agent_digest(agent_dir),
        },
        "benchmark": loaded.benchmark_registry.benchmarks[0].model_dump(mode="json"),
        "registry": {
            "repository": loaded.repository,
            "resolved_commit": loaded.resolved_commit,
            "digests": loaded.registry_digests,
        },
        "profile": profile.model_dump(mode="json", exclude={"optimizer"}),
        "task_ids": {role: getattr(profile.tasks, role) for role in ("train", "validation", "test")},
        "baseline_retry": retry,
        "environment": environment or {},
        "allowed_hosts": allowed_hosts or [],
    }
    summary = {
        "schema_version": 1,
        "splits": {
            role: {
                "expected_trials": len(ids) * profile.evaluation_attempts,
                "observed_trials": len(ids) * profile.evaluation_attempts,
                "missing_trials": 0,
                "aggregate_metrics": {"reward": 1.0},
                "job_name": "baseline-full",
            }
            for role, ids in config["task_ids"].items()
        },
    }
    (family / "baseline").mkdir(parents=True)
    (family / "resolved-config.yaml").write_text(yaml.safe_dump(config))
    (family / "baseline/summary.json").write_text(json.dumps(summary))
    return family


@pytest.mark.parametrize("concurrency", [0, -1, "invalid"])
def test_contract_rejects_invalid_bridge_limits_before_submission(concurrency: object) -> None:
    path = (
        Path(__file__).resolve().parents[1] / "experiments/terminal-bench-2-1-nemotron-3-5-super-vl-experimenter.yaml"
    )
    payload = load_experiment_config(path).model_dump()
    payload["profile"]["optimizer"]["outcome_evaluator_config"]["n_concurrent_trials"] = concurrency
    with pytest.raises(ValueError, match="standard_concurrency"):
        ExperimentConfig.model_validate(payload)


def test_optimizer_config_preserves_experimenter_yaml_and_builds_codex_config() -> None:
    profile_payload = _profile_payload()
    profile_payload["evaluation_attempts"] = 3
    profile_payload["evaluation_concurrency"] = 30
    profile_payload["agent_timeout_multiplier"] = 4.0
    profile_payload["force_build"] = False
    profile_payload["optimizer"]["outcome_evaluator_config"] = {
        "n_attempts": 3,
        "n_concurrent_trials": 10,
        "agent_timeout_multiplier": 2.0,
        "evaluation_timeout_sec": 57_600,
    }
    experimenter_profile = RunProfile.model_validate(profile_payload)

    experimenter = runner._resolved_optimizer_config(
        profile=experimenter_profile,
        coding_agent=None,
        allowed_hosts=["inference.example.test"],
        agent_env={"TOKEN": "secret"},
    )

    assert experimenter.outcome_evaluator_config == {
        "n_attempts": 3,
        "n_concurrent_trials": 10,
        "agent_timeout_multiplier": 2.0,
        "evaluation_timeout_sec": 57_600,
        "force_build": False,
        "allowed_hosts": ["inference.example.test"],
        "agent_env": {"TOKEN": "secret"},
    }

    control_profile = _baseline_profile().model_copy(
        update={"evaluation_attempts": 2, "evaluation_concurrency": 7, "agent_timeout_multiplier": 3.0}
    )
    coding_agent = CodingAgentConfig(
        model="model", evaluation_timeout_sec=7200, inference_base_url="https://inference.example.test/v1"
    )
    control = runner._resolved_optimizer_config(
        profile=control_profile,
        coding_agent=coding_agent,
        allowed_hosts=[],
        agent_env={},
    )

    assert control.outcome_evaluator_config == {
        "n_attempts": 2,
        "n_concurrent_trials": 7,
        "agent_timeout_multiplier": 3.0,
        "evaluation_timeout_sec": 7200,
        "force_build": True,
        "allowed_hosts": [],
        "agent_env": {},
    }
    smoke_control = runner._resolved_optimizer_config(
        profile=control_profile,
        coding_agent=coding_agent.model_copy(update={"evaluation_retries": 0}),
        allowed_hosts=[],
        agent_env={},
    )
    assert smoke_control.outcome_evaluator_config == {
        **control.outcome_evaluator_config,
        "retry": {"max_retries": 0},
    }


@pytest.mark.parametrize("name", ["MONKEY_SERVICE_URL", "TOKENIZER_NAME", "SECRETARY_ROLE", "MODEL_API_KEY_ENV"])
def test_explicit_environment_accepts_non_secret_values_with_any_valid_name(name: str) -> None:
    path = Path(__file__).resolve().parents[1] / "experiments/digbench-experimenter.yaml"
    payload = load_experiment_config(path).model_dump()
    payload["environment"][name] = "non-secret-setting"

    assert ExperimentConfig.model_validate(payload).environment[name] == "non-secret-setting"


def test_bridge_job_limit_is_host_only_and_overrides_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    from experimenter.openshell import launcher

    path = (
        Path(__file__).resolve().parents[1] / "experiments/terminal-bench-2-1-nemotron-3-5-super-vl-experimenter.yaml"
    )
    config = load_experiment_config(path)
    monkeypatch.setenv("INFERENCE_API_KEY", "synthetic-inference-key")
    monkeypatch.setenv(launcher.BRIDGE_MAX_EVALUATIONS_ENV, "3")

    with benchmark_run._clean_environment(config):
        assert launcher._bridge_max_concurrent_evaluations(os.environ) == 1
        assert launcher.BRIDGE_MAX_EVALUATIONS_ENV not in config.environment
        optimizer = runner._resolved_optimizer_config(
            profile=config.profile, coding_agent=None, allowed_hosts=config.allowed_hosts, agent_env=config.environment
        )
        assert launcher.BRIDGE_MAX_EVALUATIONS_ENV not in optimizer.outcome_evaluator_config["agent_env"]
        assert optimizer.outcome_evaluator_config["agent_env"]["AUT_MODEL_NAME"] == config.environment["AUT_MODEL_NAME"]
    assert os.environ[launcher.BRIDGE_MAX_EVALUATIONS_ENV] == "3"


@pytest.mark.parametrize("limit", [0, 9, True, "1", 1.5])
def test_bridge_job_limit_rejects_invalid_values(limit: object) -> None:
    path = Path(__file__).resolve().parents[1] / "experiments/digbench-experimenter.yaml"
    payload = load_experiment_config(path).model_dump()
    with pytest.raises(ValueError, match="bridge_max_concurrent_evaluations"):
        ExperimentConfig.model_validate({**payload, "bridge_max_concurrent_evaluations": limit})


@pytest.mark.parametrize("limit", [None, 2])
def test_bridge_job_limit_rejects_task_agent_environment(limit: int | None) -> None:
    from experimenter.openshell import launcher

    path = Path(__file__).resolve().parents[1] / "experiments/digbench-experimenter.yaml"
    payload = load_experiment_config(path).model_dump()
    payload["environment"][launcher.BRIDGE_MAX_EVALUATIONS_ENV] = "1"
    with pytest.raises(ValueError, match="Set bridge_max_concurrent_evaluations at the top level, outside environment"):
        ExperimentConfig.model_validate({**payload, "bridge_max_concurrent_evaluations": limit})


def test_experiment_config_rejects_workspace_namespace() -> None:
    path = Path(__file__).resolve().parents[1] / "experiments/digbench-experimenter.yaml"
    payload = load_experiment_config(path).model_dump()
    ExperimentConfig.model_validate(payload)
    with pytest.raises(ValueError, match="workspace"):
        ExperimentConfig.model_validate({**payload, "workspace": "default"})


@pytest.mark.parametrize(
    ("baseline_attempts", "candidate_attempts"),
    [(3, 1), (1, 3)],
    ids=["repeat-baseline-and-test", "repeat-optimization"],
)
def test_experiment_config_preserves_independent_baseline_and_candidate_attempts(
    baseline_attempts: int, candidate_attempts: int
) -> None:
    config_path = Path(__file__).resolve().parents[1] / "experiments/tau-banking-experimenter.yaml"
    payload = load_experiment_config(config_path).model_dump()
    payload["profile"]["evaluation_attempts"] = baseline_attempts
    payload["profile"]["optimizer"]["outcome_evaluator_config"]["n_attempts"] = candidate_attempts

    config = ExperimentConfig.model_validate(payload)
    resolved = runner._resolved_optimizer_config(
        profile=config.profile, coding_agent=None, allowed_hosts=[], agent_env={}
    )
    assert config.profile.evaluation_attempts == baseline_attempts
    assert resolved.outcome_evaluator_config["n_attempts"] == candidate_attempts


def _loaded(tmp_path: Path) -> LoadedRegistries:
    skill = tmp_path / "framework-skills" / "nooa" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: nooa\n---\n", encoding="utf-8")
    return LoadedRegistries(
        root=tmp_path,
        harbor_registry_path=tmp_path / "registry.json",
        repository=str(tmp_path),
        requested_ref="main",
        resolved_commit="c" * 40,
        benchmark_registry=BenchmarkRegistry.model_validate(_benchmark_payload()),
        baseline_registry=BaselineRegistry.model_validate(_baseline_payload()),
        registry_digests={"benchmark-registry.yaml": "1", "baseline-registry.yaml": "2", "registry.json": "3"},
    )


def _write_flat_task(corpus: Path, task_id: str, instruction: str = "fixture") -> None:
    task = corpus / task_id
    task.mkdir(parents=True)
    (task / "task.toml").write_text(f'[task]\nname = "fixture/{task_id}"\n', encoding="utf-8")
    (task / "instruction.md").write_text(instruction, encoding="utf-8")


def test_registry_rejects_duplicate_benchmark_ids() -> None:
    payload = _benchmark_payload()
    payload["benchmarks"].append({**payload["benchmarks"][0], "version": "2"})

    with pytest.raises(ValueError, match="benchmark IDs"):
        BenchmarkRegistry.model_validate(payload)


def test_baseline_source_must_be_pinned_and_repository_relative() -> None:
    payload = _baseline_payload()
    payload["baselines"][0]["source"] = {"commit": "main", "path": "../agent"}

    with pytest.raises(ValueError):
        BaselineRegistry.model_validate(payload)


def test_baseline_without_framework_skills_defaults_to_empty() -> None:
    payload = _baseline_payload()
    payload["baselines"][0].pop("framework_skills")

    baseline = BaselineRegistry.model_validate(payload).baselines[0]

    assert baseline.framework_skills == []


def test_framework_skill_paths_must_be_repository_relative() -> None:
    payload = _baseline_payload()
    payload["baselines"][0]["framework_skills"] = ["../framework-skills/nooa"]

    with pytest.raises(ValueError, match="framework skill paths"):
        BaselineRegistry.model_validate(payload)


def test_baseline_without_framework_skills_uses_an_empty_list() -> None:
    payload = _baseline_payload()
    del payload["baselines"][0]["framework_skills"]

    baseline = BaselineRegistry.model_validate(payload).baselines[0]

    assert baseline.framework_skills == []


def test_registry_links_require_baseline_framework_skill_files(tmp_path: Path) -> None:
    loaded = _loaded(tmp_path)
    (tmp_path / "framework-skills" / "nooa" / "SKILL.md").unlink()

    with pytest.raises(FileNotFoundError, match="framework skill is missing SKILL.md"):
        runner.validate_registry_links(loaded)


def test_profile_requires_explicit_nonempty_objectives() -> None:
    payload = _profile_payload()
    payload["optimizer"]["objective_function"] = []

    with pytest.raises(ValueError):
        RunProfile.model_validate(payload)


def test_experiment_config_requires_an_experimenter_sha() -> None:
    with pytest.raises(ValueError, match="experimenter_sha"):
        ExperimentConfig.model_validate({"schema_version": 1})


def test_resolve_commit_fetches_pinned_sha_after_branch_rewrite(tmp_path: Path) -> None:
    remote = tmp_path / "remote.git"
    work = tmp_path / "work"
    mirror = tmp_path / "mirror.git"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    subprocess.run(["git", "-C", str(work), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(work), "config", "user.name", "Test"], check=True)
    (work / "marker").write_text("old", encoding="utf-8")
    subprocess.run(["git", "-C", str(work), "add", "marker"], check=True)
    subprocess.run(["git", "-C", str(work), "commit", "-qm", "old"], check=True)
    old = subprocess.check_output(["git", "-C", str(work), "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "-C", str(work), "remote", "add", "origin", str(remote)], check=True)
    subprocess.run(["git", "-C", str(work), "push", "-q", "origin", "HEAD:refs/heads/main"], check=True)
    subprocess.run(["git", "-C", str(work), "checkout", "-q", "--orphan", "replacement"], check=True)
    (work / "marker").write_text("new", encoding="utf-8")
    subprocess.run(["git", "-C", str(work), "commit", "-qam", "new"], check=True)
    subprocess.run(["git", "-C", str(work), "push", "-q", "--force", "origin", "HEAD:refs/heads/main"], check=True)
    subprocess.run(["git", "clone", "--mirror", "--no-local", "-q", str(remote), str(mirror)], check=True)
    assert subprocess.run(["git", "-C", str(mirror), "cat-file", "-e", old], check=False).returncode != 0

    assert source._resolve_commit(mirror, old) == old


def test_materialize_experimenter_checkout_reuses_a_clean_detached_worktree(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    subprocess.run(["git", "-C", str(repository), "config", "user.email", "test.test"], check=True)
    subprocess.run(["git", "-C", str(repository), "config", "user.name", "Test"], check=True)
    marker = repository / "marker.txt"
    marker.write_text("old\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repository), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repository), "commit", "-qm", "old"], check=True)
    commit = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    marker.write_text("new\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repository), "commit", "-am", "new"], check=True)

    checkout = source.materialize_experimenter_checkout(str(repository), commit, tmp_path / "cache")

    assert (checkout / "marker.txt").read_text(encoding="utf-8") == "old\n"
    assert source.materialize_experimenter_checkout(str(repository), commit, tmp_path / "cache") == checkout


@pytest.mark.parametrize("project_path", [".", "plugins/experimenter"])
@pytest.mark.parametrize(
    ("reuse_baseline", "baseline_only", "validate_only"),
    [
        pytest.param(False, True, False, id="baseline-scoring-exempt"),
        pytest.param(False, False, True, id="static-validation-exempt"),
        pytest.param(True, False, False, id="required-baseline-supplied"),
    ],
)
@pytest.mark.asyncio
async def test_cli_reexecutes_from_the_pinned_experimenter_checkout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    project_path: str,
    reuse_baseline: bool,
    baseline_only: bool,
    validate_only: bool,
) -> None:
    contract = tmp_path / "contract.yaml"
    contract.write_text(
        "profile_name: fixture\nenvs_from_host: [PATH]\nenvironment: {}\nrequire_shared_baseline: true\n",
        encoding="utf-8",
    )
    args = benchmark_run.parse_args(["--config", str(contract), "--output", "output"])
    if reuse_baseline:
        args.reuse_baseline_from = tmp_path / "baseline"
    config = SimpleNamespace(
        experimenter_repository="git.test:experimenter.git",
        experimenter_project_path=project_path,
        experimenter_sha="a" * 40,
        cache_dir=tmp_path / "cache",
        validate_only=validate_only,
        baseline_only=baseline_only,
        require_shared_baseline=True,
        envs_from_host=["PATH"],
        environment={},
    )
    checkout = tmp_path / "checkout"
    project = checkout / project_path
    project.mkdir(parents=True)
    result = SimpleNamespace(returncode=7)
    monkeypatch.setattr(benchmark_run, "load_experiment_config", lambda _: config)
    monkeypatch.setattr(benchmark_run, "materialize_experimenter_checkout", lambda *_: checkout)
    monkeypatch.setattr(
        benchmark_run,
        "pinned_environment",
        lambda _: (
            project / ".venv/bin/python",
            {
                "PYTHONPATH": str(project),
                "EXPERIMENTER_SANDBOX_NAME": os.environ["EXPERIMENTER_SANDBOX_NAME"],
            },
        ),
    )
    monkeypatch.setenv("EXPERIMENTER_REMOVE_SANDBOX_MARKER", str(tmp_path / "remove.requested"))
    monkeypatch.setenv("EXPERIMENTER_SANDBOX_NAME", "exp-test")
    snapshots: list[dict[str, Any]] = []

    def pinned_run(command: list[str], **_: object) -> SimpleNamespace:
        snapshot = Path(command[command.index("--config") + 1])
        payload = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
        snapshots.append(payload)
        assert payload["cache_dir"] == str(tmp_path / "cache")
        assert payload["require_shared_baseline"] is True
        assert payload["envs_from_host"] == ["PATH", "EXPERIMENTER_SANDBOX_NAME"]
        assert payload["environment"] == {}
        assert "cache_dir" not in contract.read_text(encoding="utf-8")
        return result

    command = Mock(side_effect=pinned_run)
    monkeypatch.setattr(benchmark_run.subprocess, "run", command)
    monkeypatch.setattr(
        benchmark_run, "run_process", lambda command_args, **kwargs: (command(command_args, **kwargs).returncode, False)
    )

    assert await benchmark_run.run(args) == 7
    monkeypatch.setenv("EXPERIMENTER_SANDBOX_NAME", "exp-next")
    assert await benchmark_run.run(args) == 7
    assert snapshots[0] == snapshots[1]
    assert [call.kwargs["env"]["EXPERIMENTER_SANDBOX_NAME"] for call in command.call_args_list] == [
        "exp-test",
        "exp-next",
    ]

    (invoked,) = command.call_args.args
    assert invoked[0] == str(project / ".venv/bin/python")
    assert invoked[-2:] == (
        ["--reuse-baseline-from", str(tmp_path / "baseline")]
        if reuse_baseline
        else ["--resolved-experimenter-checkout", str(project)]
    )
    assert command.call_args.kwargs["cwd"] == project
    assert command.call_args.kwargs["env"]["EXPERIMENTER_ENVIRONMENT_PREPARED"] == "1"
    assert command.call_args.kwargs["env"]["PYTHONPATH"].split(os.pathsep)[:2] == [
        str(project),
    ]
    assert not Path(invoked[invoked.index("--config") + 1]).exists()


@pytest.mark.parametrize(
    ("benchmark_status", "analysis_status", "expected_status"),
    ((0, 9, 0), (7, 0, 7), (7, 9, 7)),
)
@pytest.mark.asyncio
async def test_cli_analyzes_outer_checkout_results_and_preserves_benchmark_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    benchmark_status: int,
    analysis_status: int,
    expected_status: int,
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    (output / "index.json").write_text("{}", encoding="utf-8")
    contract = tmp_path / "contract.yaml"
    contract.write_text("profile_name: fixture\n", encoding="utf-8")
    args = benchmark_run.parse_args(["--config", str(contract), "--output", str(output)])
    config = SimpleNamespace(
        experimenter_repository="git.test:experimenter.git",
        experimenter_project_path=".",
        experimenter_sha="a" * 40,
        cache_dir=tmp_path / "cache",
        validate_only=False,
        envs_from_host=[],
        require_shared_baseline=False,
    )
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    analysis_script = tmp_path / "trace_analysis.py"
    monkeypatch.setattr(benchmark_run, "load_experiment_config", lambda _: config)
    monkeypatch.setattr(benchmark_run, "materialize_experimenter_checkout", lambda *_: checkout)
    monkeypatch.setattr(
        benchmark_run,
        "pinned_environment",
        lambda _: (checkout / ".venv/bin/python", {"PYTHONPATH": str(checkout)}),
    )
    monkeypatch.setattr(benchmark_run, "_TRACE_ANALYSIS_SCRIPT", analysis_script)
    command = Mock(
        side_effect=(SimpleNamespace(returncode=benchmark_status), SimpleNamespace(returncode=analysis_status))
    )
    monkeypatch.setattr(benchmark_run.subprocess, "run", command)
    monkeypatch.setattr(
        benchmark_run, "run_process", lambda command_args, **kwargs: (command(command_args, **kwargs).returncode, False)
    )

    assert await benchmark_run.run(args) == expected_status

    assert command.call_count == 2
    assert command.call_args.args[0] == [sys.executable, str(analysis_script), str(output.resolve())]
    assert command.call_args.kwargs == {"check": False}
    assert ("Trace analysis failed with exit code 9" in capsys.readouterr().err) is bool(analysis_status)


@pytest.mark.parametrize(
    "distribution_name",
    [source.EXPERIMENTER_DISTRIBUTION_NAME, source.LEGACY_EXPERIMENTER_DISTRIBUTION_NAME],
)
def test_pinned_environment_syncs_an_isolated_frozen_venv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, distribution_name: str
) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "pyproject.toml").write_text(f'[project]\nname = "{distribution_name}"\n', encoding="utf-8")
    monkeypatch.setattr(
        source.os,
        "environ",
        {
            "PATH": "/caller/bin",
            "SAFE_HOST_SETTING": "preserved",
            "UV_CACHE_DIR": "/caller/uv-cache",
            "UV_MANAGED_PYTHON": "1",
            "UV_PYTHON_INSTALL_DIR": "/caller/python-installs",
            "UV_PYTHON": "/caller/python",
            "UV_PROJECT": "/caller/project",
            "PYTHONHASHSEED": "0",
            "PYTHONPATH": "/caller/pythonpath",
            "VIRTUAL_ENV": "/caller/venv",
        },
    )
    sync_environment: dict[str, str] = {}

    def capture_sync_environment(*_args: Any, **kwargs: Any) -> None:
        sync_environment.update(kwargs["env"])

    sync = Mock(side_effect=capture_sync_environment)
    monkeypatch.setattr(source.subprocess, "run", sync)

    python, environment = source.pinned_environment(checkout)

    expected_sync_environment = {
        "PATH": "/caller/bin",
        "SAFE_HOST_SETTING": "preserved",
        "UV_CACHE_DIR": "/caller/uv-cache",
        "UV_MANAGED_PYTHON": "1",
        "UV_PYTHON_INSTALL_DIR": "/caller/python-installs",
        "UV_PROJECT_ENVIRONMENT": str(checkout / ".venv"),
        "PYTHONNOUSERSITE": "1",
    }
    assert python == checkout / ".venv/bin/python"
    assert sync_environment == expected_sync_environment
    assert environment == expected_sync_environment | {
        "PATH": str(checkout / ".venv/bin") + os.pathsep + "/caller/bin",
        "PYTHONPATH": str(checkout),
    }
    sync.assert_called_once()
    assert sync.call_args.args == (
        [
            "uv",
            "sync",
            "--frozen",
            "--python",
            "3.13",
        ],
    )
    assert sync.call_args.kwargs["cwd"] == checkout
    assert sync.call_args.kwargs["check"] is True


@pytest.mark.parametrize("package_name", ["unrelated", "experimenter-plugin"])
def test_pinned_environment_rejects_unrelated_packages(tmp_path: Path, package_name: str) -> None:
    (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "{package_name}"\n')
    with pytest.raises(RuntimeError, match="not a standalone Experimenter project"):
        source.pinned_environment(tmp_path)


def test_benchmark_help_uses_installed_command_name(capsys: pytest.CaptureFixture[str]) -> None:
    assert manage.main(["--help"]) == 0
    # Typer forces Rich styling on GitHub Actions at import time, so compare the plain text.
    assert "Usage: experimenter-benchmark" in re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)


def test_checkout_verification_requires_a_clean_plugin_tree(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    commit = "a" * 40
    calls: list[tuple[str, ...]] = []

    def fake_git(_repository: Path, *arguments: str) -> str:
        calls.append(arguments)
        if arguments == ("rev-parse", "--show-toplevel"):
            return str(tmp_path)
        if arguments == ("rev-parse", "HEAD"):
            return commit
        if arguments == (
            "status",
            "--porcelain",
            "--",
            ".",
            ":(exclude)experiments/results",
        ):
            return ""
        raise AssertionError(f"Unexpected git arguments: {arguments}")

    monkeypatch.setattr(source, "_git", fake_git)
    monkeypatch.setattr(source, "__file__", str(tmp_path / "benchmarks" / "source.py"))

    assert source.verify_experimenter_checkout(commit) == {"root": str(tmp_path), "commit": commit}
    assert (
        "status",
        "--porcelain",
        "--",
        ".",
        ":(exclude)experiments/results",
    ) in calls


def test_cli_requires_a_config_and_output_directory() -> None:
    with pytest.raises(SystemExit):
        benchmark_run.parse_args([])
    args = benchmark_run.parse_args(["--config", "dabstep.yaml", "--output", "/runs/dabstep"])
    assert args.allow_dirty is False
    assert args.reuse_baseline_from is None
    assert benchmark_run.parse_args(
        ["--config", "dabstep.yaml", "--output", "/runs/dabstep", "--reuse-baseline-from", "/runs/baseline"]
    ).reuse_baseline_from == Path("/runs/baseline")
    assert (
        benchmark_run.parse_args(["--config", "dabstep.yaml", "--output", "/runs/dabstep", "--allow-dirty"]).allow_dirty
        is True
    )
    assert args.config == Path("dabstep.yaml")
    assert args.output == Path("/runs/dabstep")


def test_configuration_changes_reports_changed_lock_sections() -> None:
    assert (
        runner._configuration_changes(
            {"registry": "old", "fingerprint": "old"},
            {"registry": "new", "experimenter_checkout": "new", "fingerprint": "new"},
        )
        == "registry, experimenter_checkout"
    )


def test_openshell_gateway_check_explains_missing_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.shutil, "which", lambda _: None)

    with pytest.raises(RuntimeError, match="uv tool install openshell==0.0.99"):
        runner._validate_openshell_gateway()


def test_export_git_tree_reads_the_pinned_commit(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    subprocess.run(["git", "-C", str(repository), "config", "user.email", "test@example.test"], check=True)
    subprocess.run(["git", "-C", str(repository), "config", "user.name", "Test"], check=True)
    agent = repository / "examples" / "agent"
    agent.mkdir(parents=True)
    (agent / "main.py").write_text("old\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repository), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repository), "commit", "-qm", "old"], check=True)
    old_commit = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    (agent / "main.py").write_text("new\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repository), "commit", "-qam", "new"], check=True)

    exported = export_git_tree(repository, old_commit, tmp_path / "exported", source_path="examples/agent")

    assert (exported / "main.py").read_text(encoding="utf-8") == "old\n"


def test_load_registries_exports_only_registry_contract_paths(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    subprocess.run(["git", "-C", str(repository), "config", "user.email", "test@example.test"], check=True)
    subprocess.run(["git", "-C", str(repository), "config", "user.name", "Test"], check=True)
    benchmark_payload = _benchmark_payload()
    benchmark_payload["benchmarks"][0]["required_images"] = [
        {"image": "example:1.0", "dockerfile": "images/Dockerfile", "context": "images"}
    ]
    (repository / "benchmark-registry.yaml").write_text(yaml.safe_dump(benchmark_payload), encoding="utf-8")
    (repository / "baseline-registry.yaml").write_text(yaml.safe_dump(_baseline_payload()), encoding="utf-8")
    (repository / "registry.json").write_text("{}\n", encoding="utf-8")
    skill = repository / "framework-skills" / "nooa" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: nooa\n---\n", encoding="utf-8")
    image = repository / "images" / "Dockerfile"
    image.parent.mkdir()
    image.write_text("FROM scratch\n", encoding="utf-8")
    unrelated = repository / "tasks" / "unrelated" / "large-payload.bin"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_bytes(b"unrelated")
    subprocess.run(["git", "-C", str(repository), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repository), "commit", "-qm", "registry"], check=True)
    commit = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()

    loaded, _ = source.load_registries(str(repository), commit, tmp_path / "cache")

    assert loaded.resolved_commit == commit
    assert (loaded.root / "framework-skills" / "nooa" / "SKILL.md").is_file()
    assert (loaded.root / "images" / "Dockerfile").read_text(encoding="utf-8") == "FROM scratch\n"
    assert not (loaded.root / "tasks").exists()

    baseline = tmp_path / "baseline"
    baseline.mkdir()
    config_path = baseline / "resolved-config.yaml"
    config = {
        "benchmark": {"dataset": "example@1"},
        "registry": {"repository": str(repository), "resolved_commit": commit, "digests": loaded.registry_digests},
    }
    config_path.write_text(yaml.safe_dump(config))
    expected = {"dataset": "example@1", "resolved_commit": commit, "digests": loaded.registry_digests}
    assert source.baseline_registry_provenance(baseline, tmp_path / "cache") == expected
    config["benchmark"]["dataset"] = "unknown@1"
    config_path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="differs from the pinned registry"):
        source.baseline_registry_provenance(baseline, tmp_path / "cache")
    config["benchmark"]["dataset"] = "example@1"
    config["registry"]["digests"] = {"registry.json": "a" * 64}
    config_path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="differs from the pinned registry"):
        source.baseline_registry_provenance(baseline, tmp_path / "cache")
    config["registry"]["resolved_commit"] = "main"
    config_path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="lacks pinned registry provenance"):
        source.baseline_registry_provenance(baseline, tmp_path / "cache")
    config["registry"] = {"digests": {"local_dataset": "abc"}}
    config_path.write_text(yaml.safe_dump(config))
    assert source.baseline_registry_provenance(baseline, tmp_path / "cache") is None
    config_path.write_text("registry: null\n")
    with pytest.raises(ValueError, match="lacks pinned registry provenance"):
        source.baseline_registry_provenance(baseline, tmp_path / "cache")
    config_path.write_text("registry:\n  digests: null\n")
    with pytest.raises(ValueError, match="lacks pinned registry provenance"):
        source.baseline_registry_provenance(baseline, tmp_path / "cache")


def test_profile_rejects_cross_split_task_overlap() -> None:
    payload = _profile_payload()
    payload["tasks"]["validation"] = ["train-task"]

    with pytest.raises(ValueError, match="more than one split"):
        RunProfile.model_validate(payload)


def test_profile_allows_train_validation_overlap_only_when_explicitly_enabled() -> None:
    payload = _profile_payload()
    payload["tasks"]["validation"] = ["train-task"]
    payload["tasks"]["allow_task_overlap"] = True

    profile = RunProfile.model_validate(payload)

    assert profile.tasks.train == profile.tasks.validation


def test_profile_rejects_test_overlap_even_when_train_validation_overlap_is_enabled() -> None:
    payload = _profile_payload()
    payload["tasks"]["test"] = ["train-task"]
    payload["tasks"]["allow_task_overlap"] = True

    with pytest.raises(ValueError, match="test task IDs"):
        RunProfile.model_validate(payload)


def test_combined_task_ids_deduplicates_explicit_train_validation_overlap() -> None:
    assert runner._combined_task_ids(
        {
            "train": ["shared-task", "train-task"],
            "validation": ["shared-task", "validation-task"],
            "test": ["test-task"],
        }
    ) == ["shared-task", "train-task", "validation-task", "test-task"]


def test_role_dataset_materialization_excludes_held_out_task_artifacts(tmp_path: Path) -> None:
    corpus = tmp_path / "flat-corpus"
    for task_id, instruction in (
        ("train-task", "train evidence"),
        ("validation-task", "validation sentinel"),
        ("test-task", "test sentinel"),
    ):
        _write_flat_task(corpus, task_id, instruction)

    roles = runner._materialize_role_datasets(
        corpus,
        {"train": ["train-task"], "validation": ["validation-task"], "test": ["test-task"]},
        tmp_path / "cache",
    )

    assert {entry.name for entry in roles["train"].iterdir()} == {"train-task"}
    assert {entry.name for entry in roles["validation"].iterdir()} == {"validation-task"}
    assert {entry.name for entry in roles["test"].iterdir()} == {"test-task"}
    train_contents = "".join(path.read_text(encoding="utf-8") for path in roles["train"].rglob("*") if path.is_file())
    assert "validation sentinel" not in train_contents
    assert "test sentinel" not in train_contents


@pytest.mark.asyncio
async def test_baseline_evaluates_selected_tasks_once_then_splits_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = EvaluationResult(
        id="baseline-full",
        trials=[
            TrialResult(
                id=f"{task_id}-1",
                task_id=task_id,
                status="completed",
                metrics={"reward": MetricResult(name="reward", value=reward)},
            )
            for task_id, reward in (("train-a", 1.0), ("train-b", 0.0), ("validation-a", 0.5), ("test-a", 0.25))
        ],
        aggregate_metrics={"reward": 0.4375},
    )
    evaluate = AsyncMock(return_value=result)
    monkeypatch.setattr(runner.HarborNativeOutcomeEvaluator, "run", evaluate)

    summaries, elapsed_seconds = await runner._evaluate_baseline(
        agent_dir=tmp_path / "agent",
        dataset=runner.HarborDataset(id="baseline-full"),
        task_ids={"train": ["train-a", "train-b"], "validation": ["validation-a"], "test": ["test-a"]},
        root=tmp_path,
        attempts=1,
        concurrency=4,
        agent_timeout_multiplier=1.0,
        force_build=False,
        allowed_hosts=[],
        agent_env={},
        trace_dir="/app/traces",
    )

    evaluate.assert_awaited_once()
    assert evaluate.await_args is not None
    options = evaluate.await_args.kwargs["options"]
    assert options.job_name == "baseline-full"
    assert options.jobs_dir == Path("baseline/results")
    assert options.n_concurrent_trials == 4
    assert options.force_build is False
    assert options.trace_dir == "/app/traces"
    assert summaries["train"]["aggregate_metrics"] == {"reward": 0.5}
    assert summaries["train"]["reward_sum"] == 1.0
    assert summaries["train"]["mean_reward_over_expected"] == 0.5
    assert summaries["train"]["mean_reward_excluding_errors"] == 0.5
    assert summaries["validation"]["aggregate_metrics"] == {"reward": 0.5}
    assert summaries["test"]["aggregate_metrics"] == {"reward": 0.25}
    assert {summary["job_name"] for summary in summaries.values()} == {"baseline-full"}
    assert elapsed_seconds >= 0
    assert all("elapsed_seconds" not in summary for summary in summaries.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["heldout-winner"], ids=["winner-scoring-interrupted"])
@pytest.mark.parametrize("saved_output", ["stage", "published", "live"])
@pytest.mark.parametrize("coding_control", [False, True])
async def test_completed_optimizer_is_reused_after_heldout_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, saved_output: str, coding_control: bool
) -> None:
    loaded = _loaded(tmp_path / "registry")
    baseline_dir = tmp_path / "agent"
    baseline_dir.mkdir()
    spec = tmp_path / "agent-spec.md"
    spec.write_text("# Agent")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for role in ("train", "validation", "test"):
        _write_flat_task(dataset, f"{role}-task")
    metadata = SimpleNamespace(
        task_ids=[
            GitTaskId(git_url="https://example.test/tasks.git", git_commit_id="d" * 40, path=Path(f"{role}-task"))
            for role in ("train", "validation", "test")
        ]
    )
    monkeypatch.setattr(runner, "_dataset_metadata", AsyncMock(return_value=metadata))
    monkeypatch.setattr(runner, "_materialize_dataset", AsyncMock(return_value=dataset))
    monkeypatch.setattr(
        runner,
        "_materialize_baseline",
        lambda *args: runner.MaterializedBaseline(agent_dir=baseline_dir, agent_spec_path=spec),
    )
    monkeypatch.setattr(runner, "verify_experimenter_checkout", lambda *args, **kwargs: {"commit": "a" * 40})
    monkeypatch.setattr(runner, "resolve_runtime_image_source", lambda: None)
    monkeypatch.setattr(runner, "_validate_openshell_gateway", lambda: None)
    monkeypatch.setattr(
        runner.HarborDataset, "from_ref", lambda *args: SimpleNamespace(tasks=[object()], validate=AsyncMock())
    )
    execution = {"mode": "openshell", "image": "runtime:actual", "image_id": "sha256:actual", "policy_mode": "strict"}
    launches = 0

    async def optimizer(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        nonlocal launches
        launches += 1
        experiment = kwargs["experiment_dir"]
        checkpoint = experiment / "eval-and-optimize"
        if (checkpoint / "run.json").exists():
            raise ValueError("already completed")
        winner_dir = checkpoint / "agents" / "agent-1"
        winner_dir.mkdir(parents=True)
        (winner_dir / "main.py").write_text("print('winner')")
        run = ExperimentRun(
            id="saved-run",
            agent="source",
            strategy="coding-agent-control" if coding_control else "evolutionary",
            status="completed",
            winner_agent="agent-1",
            summary="actual optimizer summary",
        )
        runner._write_json(checkpoint / "run.json", run.model_dump(mode="json"))
        candidate = make_candidate(run_id=run.id, label="agent-1", artifact=winner_dir.as_uri())
        runner._write_json(checkpoint / "candidates" / "agent-1.json", candidate.model_dump(mode="json"))
        runner._write_json(experiment / "openshell-runtime" / "host" / "launch.json", execution)
        return "console output differs from the recorded compact summary", execution

    failed = False

    async def evaluate(**kwargs: Any) -> dict[str, Any]:
        nonlocal failed
        if kwargs["job_name"] == failure and not failed:
            failed = True
            raise RuntimeError("held-out scoring interrupted")
        return {
            "expected_trials": 1,
            "observed_trials": 1,
            "missing_trials": 0,
            "aggregate_metrics": {"reward": 1.0},
            "harness_error_count": 0,
            "harness_errors": [],
        }

    monkeypatch.setattr(runner, "_run_optimizer", optimizer)
    monkeypatch.setattr(runner, "_evaluate_split", evaluate)
    arguments = dict(
        loaded=loaded,
        git_repository=tmp_path,
        benchmark=loaded.benchmark_registry.benchmarks[0],
        baseline=loaded.baseline_registry.baselines[0],
        profile_name="smoke",
        profile=RunProfile.model_validate(_profile_payload()),
        allowed_hosts=[],
        experimenter_sha="a" * 40,
        output_root=tmp_path / "output",
        cache_dir=tmp_path / "cache",
        iteration=1,
        reuse_baseline_from=_shared_baseline(
            tmp_path / "common-baseline",
            loaded=loaded,
            profile=RunProfile.model_validate(_profile_payload()),
            agent_dir=baseline_dir,
        ),
        model_refs=ConfiguredModelRefs(
            default=ModelConnection(
                model="default", endpoint="https://models.example/v1", client="completions", reasoning_effort=None
            ),
        ),
    )
    if coding_control:
        arguments["coding_agent"] = CodingAgentConfig(
            model="model", evaluation_timeout_sec=120, inference_base_url="https://inference.example.test/v1"
        )
        arguments["model_refs"] = None
    with pytest.raises(RuntimeError, match="scoring interrupted"):
        await runner.run_pairing(**arguments)
    iteration_dir = tmp_path / "output" / "example" / "smoke" / "example-agent" / "iterations" / "iteration-0001"
    before = yaml.safe_load((iteration_dir / "resolved-run.yaml").read_text())
    if saved_output != "stage":
        (iteration_dir / "optimizer.json").unlink()
    if saved_output == "live":
        live = iteration_dir / "experiment" / "openshell-live"
        live.mkdir()
        (iteration_dir / "experiment" / "eval-and-optimize").rename(live / "eval-and-optimize")
    gateway = Mock(side_effect=AssertionError("completed optimizer must not require a gateway"))
    image = Mock(side_effect=AssertionError("completed optimizer must not resolve an image"))
    monkeypatch.setattr(runner, "_validate_openshell_gateway", gateway)
    monkeypatch.setattr(runner, "resolve_runtime_image_source", image)
    result = await runner.run_pairing(**arguments)
    assert launches == 1
    gateway.assert_not_called()
    image.assert_not_called()
    assert json.loads(result.read_text())["optimizer"] == {
        "summary": "actual optimizer summary",
        "execution": execution,
        "winner_label": "agent-1",
    }
    assert yaml.safe_load((iteration_dir / "resolved-run.yaml").read_text())["started_at"] == before["started_at"]


@pytest.mark.parametrize(
    "invalid", ["fingerprint", "run_id", "winner_label", "summary", "execution", "image", "policy", "missing-launch"]
)
@pytest.mark.parametrize("location", ["published", "live"])
def test_completed_optimizer_rejects_invalid_saved_result_without_mutation(
    tmp_path: Path, invalid: str, location: str
) -> None:
    experiment = tmp_path / "experiment"
    checkpoint = (experiment if location == "published" else experiment / "openshell-live") / "eval-and-optimize"
    winner_dir = checkpoint / "agents" / "agent-1"
    winner_dir.mkdir(parents=True)
    run = ExperimentRun(
        id="saved-run",
        agent="source",
        strategy="evolutionary",
        status="completed",
        summary="done",
        winner_agent="agent-1",
    )
    runner._write_json(checkpoint / "run.json", run.model_dump(mode="json"))
    winner = make_candidate(run_id=run.id, label="agent-1", artifact=winner_dir.as_uri())
    runner._write_json(checkpoint / "candidates" / "agent-1.json", winner.model_dump(mode="json"))
    result = tmp_path / "optimizer.json"
    execution = {"mode": "openshell", "image": "runtime:actual", "image_id": None, "policy_mode": "strict"}
    if invalid != "missing-launch":
        runner._write_json(experiment / "openshell-runtime" / "host" / "launch.json", execution)
        saved = {
            "fingerprint": "contract",
            "run_id": run.id,
            "summary": "done",
            "winner_label": "agent-1",
            "execution": dict(execution),
        }
        if invalid == "image":
            saved["execution"]["image"] = "runtime:wrong"
        elif invalid == "policy":
            saved["execution"]["policy_mode"] = "docker-desktop"
        else:
            saved[invalid] = {} if invalid == "execution" else "wrong"
        runner._write_json(result, saved)
    before = {str(path.relative_to(tmp_path)): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    with pytest.raises((ValueError, FileNotFoundError)):
        runner._completed_optimizer_result(experiment, result, "contract", "evolutionary")
    assert {
        str(path.relative_to(tmp_path)): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    } == before


@pytest.mark.asyncio
@pytest.mark.parametrize("separate_rationalizer", [False, True])
async def test_heldout_baseline_is_resumable_and_full_baseline_is_reusable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, separate_rationalizer: bool, caplog: pytest.LogCaptureFixture
) -> None:
    loaded = _loaded(tmp_path / "registry")
    benchmark = loaded.benchmark_registry.benchmarks[0]
    baseline = loaded.baseline_registry.baselines[0]
    baseline_dir = tmp_path / "agent"
    baseline_dir.mkdir()
    for name in ("main.py", "pyproject.toml"):
        (baseline_dir / name).write_text(name, encoding="utf-8")
    agent_spec_path = tmp_path / "agent-spec.md"
    agent_spec_path.write_text("# Agent\n", encoding="utf-8")
    winner_dir = tmp_path / "winner"
    winner_dir.mkdir()
    calls: list[str] = []
    optimizer_skills: list[list[Path]] = []
    evaluation_agent_envs: list[dict[str, str]] = []
    evaluations: list[dict[str, Any]] = []
    optimizer_agent_envs: list[dict[str, str]] = []
    optimizer_dataset_metadata: list[tuple[dict[str, Any], dict[str, Any]]] = []
    optimizer_baseline_families: list[Path | None] = []
    optimizer_registry_provenance: list[dict[str, object] | None] = []

    metadata = SimpleNamespace(
        task_ids=[
            GitTaskId(git_url="https://example.test/tasks.git", git_commit_id="d" * 40, path=Path(f"{role}-task"))
            for role in ("train", "validation", "test")
        ]
    )
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for role in ("train", "validation", "test"):
        _write_flat_task(dataset, f"{role}-task")

    async def fake_evaluate(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs["job_name"])
        evaluations.append(kwargs)
        evaluation_agent_envs.append(kwargs["agent_env"])
        return {
            "expected_trials": 1,
            "observed_trials": 1,
            "missing_trials": 0,
            "aggregate_metrics": {"reward": 1.0},
            "harness_error_count": 0,
            "harness_errors": [],
            "tokens": {"input_tokens": 2, "cache_tokens": 3, "output_tokens": 4},
            "cost_usd": 0.5,
        }

    async def fake_baseline(**kwargs: Any) -> tuple[dict[str, dict[str, Any]], float]:
        assert kwargs["trace_dir"] == "/app/traces"
        calls.append("baseline-full")
        evaluation_agent_envs.append(kwargs["agent_env"])
        return (
            {
                role: {
                    "expected_trials": 1,
                    "observed_trials": 1,
                    "missing_trials": 0,
                    "aggregate_metrics": {"reward": 1.0},
                    "harness_error_count": 0,
                    "harness_errors": [],
                }
                for role in ("train", "validation", "test")
            },
            1.0,
        )

    async def fake_optimizer(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        calls.append("optimizer")
        optimizer_skills.append(kwargs["framework_skills"])
        optimizer_agent_envs.append(kwargs["agent_env"])
        optimizer_dataset_metadata.append((kwargs["train"].metadata, kwargs["validation"].metadata))
        optimizer_baseline_families.append(kwargs["baseline_family"])
        optimizer_registry_provenance.append(kwargs["registry_provenance"])
        run = ExperimentRun(
            id="run-1",
            agent="source",
            strategy="evolutionary",
            status="completed",
            summary="done",
            winner_agent="agent-1",
        )
        runner._write_json(kwargs["experiment_dir"] / "eval-and-optimize" / "run.json", run.model_dump(mode="json"))
        execution = {"mode": "openshell", "image": "runtime:test", "image_id": None, "policy_mode": "strict"}
        runner._write_json(kwargs["experiment_dir"] / "openshell-runtime" / "host" / "launch.json", execution)
        return "done", execution

    monkeypatch.setattr(runner, "_dataset_metadata", lambda *args: __import__("asyncio").sleep(0, result=metadata))
    monkeypatch.setattr(
        runner,
        "_materialize_baseline",
        lambda *args: runner.MaterializedBaseline(agent_dir=baseline_dir, agent_spec_path=agent_spec_path),
    )
    monkeypatch.setattr(runner, "_materialize_dataset", lambda *args: __import__("asyncio").sleep(0, result=dataset))
    monkeypatch.setattr(runner, "_evaluate_split", fake_evaluate)
    monkeypatch.setattr(runner, "_evaluate_baseline", fake_baseline)
    monkeypatch.setattr(runner, "_run_optimizer", fake_optimizer)
    monkeypatch.setattr(runner, "_validate_openshell_gateway", lambda: None)
    monkeypatch.setattr(runner, "resolve_runtime_image_source", lambda: None)

    def freeze_winner(*args: Any) -> tuple[str, Path]:
        calls.append("freeze-winner")
        return "agent-1", winner_dir

    monkeypatch.setattr(runner, "_winner_dir", freeze_winner)
    monkeypatch.setattr(
        runner,
        "verify_experimenter_checkout",
        lambda expected_commit, **_: {"commit": "a" * 40},
    )
    monkeypatch.setattr(
        runner.HarborDataset, "from_ref", lambda *args: SimpleNamespace(tasks=[object()], validate=AsyncMock())
    )
    monkeypatch.setattr(
        "experimenter.model_clients.configured_model_refs",
        lambda: SimpleNamespace(default="default", fast="fast"),
    )

    profile_payload = _profile_payload()
    profile_payload["optimizer"]["outcome_evaluator_config"] = {"trace_dir": "/app/traces"}
    arguments: dict[str, Any] = {
        "loaded": loaded,
        "git_repository": tmp_path,
        "benchmark": benchmark,
        "baseline": baseline,
        "profile_name": "smoke",
        "profile": RunProfile.model_validate(profile_payload),
        "allowed_hosts": ["inference.example.test"],
        "experimenter_sha": "a" * 40,
        "output_root": tmp_path / "output",
        "cache_dir": tmp_path / "cache",
        "model_refs": ConfiguredModelRefs(
            default=ModelConnection(
                model="default", endpoint="https://models.example/v1", client="completions", reasoning_effort=None
            ),
            overrides={
                "rationalizer": ModelConnection(
                    model="astra", endpoint="https://astra.example/v1", client="responses", reasoning_effort="high"
                )
            }
            if separate_rationalizer
            else {},
        ),
        "validate_only": False,
        "explicit_environment": {"RUNTIME_URL": "http://localhost:8000/mcp"},
        "reuse_baseline_from": _shared_baseline(
            tmp_path / "common-baseline",
            loaded=loaded,
            profile=RunProfile.model_validate(profile_payload),
            agent_dir=baseline_dir,
            allowed_hosts=["inference.example.test"],
            environment={"RUNTIME_URL": "http://localhost:8000/mcp"},
        ),
    }
    first_summary = await runner.run_pairing(iteration=1, **arguments)
    await runner.run_pairing(iteration=2, **arguments)
    await runner.run_pairing(iteration=2, **arguments)

    assert calls == [
        "optimizer",
        "freeze-winner",
        "heldout-winner",
        "optimizer",
        "freeze-winner",
        "heldout-winner",
    ]
    assert evaluation_agent_envs == [{"RUNTIME_URL": "http://localhost:8000/mcp"}] * 2
    assert optimizer_agent_envs == [{"RUNTIME_URL": "http://localhost:8000/mcp"}] * 2
    assert optimizer_dataset_metadata == [({"id": "train"}, {"id": "validation"})] * 2
    assert (
        optimizer_registry_provenance
        == [
            {
                "dataset": benchmark.dataset,
                "resolved_commit": loaded.resolved_commit,
                "digests": loaded.registry_digests,
            }
        ]
        * 2
    )
    locked = yaml.safe_load(
        (tmp_path / "output" / "example" / "smoke" / "example-agent" / "resolved-config.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert locked["experimenter_checkout"]["commit"] == "a" * 40
    assert locked["experimenter_checkout"] == {"commit": "a" * 40}
    assert locked["allow_dirty"] is False
    assert "workspace" not in locked
    assert locked["optimizer_models"]["default"]["client"] == "completions"
    assert "fast" not in locked["optimizer_models"]
    if separate_rationalizer:
        assert locked["optimizer_models"]["rationalizer"]["model"] == "astra"
        assert locked["optimizer_models"]["rationalizer"]["client"] == "responses"
        assert locked["optimizer_models"]["rationalizer"]["reasoning_effort"] == "high"
    else:
        assert "rationalizer" not in locked["optimizer_models"]
    assert "experimenter" not in locked["benchmark"]
    family = tmp_path / "output" / "example" / "smoke" / "example-agent"
    assert optimizer_skills == [[loaded.root / "framework-skills" / "nooa"]] * 2
    assert (family / "baseline").resolve() == arguments["reuse_baseline_from"] / "baseline"
    for winner_eval in evaluations:
        assert winner_eval["agent_dir"] == winner_dir
        assert winner_eval["trace_dir"] == "/app/traces"
    summary = json.loads(first_summary.read_text())
    assert summary["shared_baseline"]["splits"]["test"]["aggregate_metrics"]["reward"] == 1.0
    assert summary["winner"]["aggregate_metrics"]["reward"] == 1.0
    first_resolved_run = yaml.safe_load((first_summary.parent / "resolved-run.yaml").read_text())
    first_baseline_path = family / "baseline" / "summary.json"
    assert first_resolved_run["shared_baseline"] == str(first_baseline_path)
    assert first_resolved_run["shared_baseline_sha256"] == hashlib.sha256(first_baseline_path.read_bytes()).hexdigest()
    # Rebuild an incomplete iteration summary from its completed optimizer stage.
    summary["shared_baseline"] = None
    first_summary.write_text(json.dumps(summary))
    assert not runner._complete_iteration(
        first_summary, fingerprint=summary["fingerprint"], iteration=1, expected_trials=1
    )
    await runner.run_pairing(iteration=1, **arguments)
    assert calls[-1] == "freeze-winner"
    assert len(evaluations) == 2
    resumed_summary = json.loads(first_summary.read_text())
    assert resumed_summary["shared_baseline"]["splits"]["test"]["aggregate_metrics"]["reward"] == 1.0
    resumed_run = yaml.safe_load((first_summary.parent / "resolved-run.yaml").read_text())
    assert resumed_run["shared_baseline"] == str(first_baseline_path)
    assert resumed_run["shared_baseline_sha256"] == hashlib.sha256(first_baseline_path.read_bytes()).hexdigest()

    baseline_output = tmp_path / "baseline-output"
    baseline_arguments: dict[str, Any] = {
        **arguments,
        "model_refs": None,
        "reuse_baseline_from": None,
        "output_root": baseline_output,
    }
    baseline_only = await runner.run_pairing(
        iteration=3,
        baseline_only=True,
        **baseline_arguments,
    )
    baseline_family = baseline_output / "example/smoke/example-agent"
    assert baseline_only == baseline_family / "baseline" / "summary.json"

    reused_output = tmp_path / "reused-output"
    reused_arguments: dict[str, Any] = {
        **arguments,
        "output_root": reused_output,
        "reuse_baseline_from": baseline_family,
    }
    await runner.run_pairing(iteration=1, **reused_arguments)
    assert optimizer_baseline_families[-1] == baseline_family

    assert calls == [
        "optimizer",
        "freeze-winner",
        "heldout-winner",
        "optimizer",
        "freeze-winner",
        "heldout-winner",
        "freeze-winner",
        "baseline-full",
        "optimizer",
        "freeze-winner",
        "heldout-winner",
    ]

    shared_summary = arguments["reuse_baseline_from"] / "baseline/summary.json"
    original_summary = shared_summary.read_bytes()
    shared_summary.write_text("not JSON")
    with pytest.raises(ValueError, match="incomplete or invalid"):
        await runner.run_pairing(iteration=4, **arguments)
    shared_summary.write_bytes(original_summary)
    with pytest.raises(ValueError, match="incompatible"):
        await runner.run_pairing(
            iteration=1, **{**arguments, "explicit_environment": {"AUT_MODEL_NAME": "different-model"}}
        )
    with pytest.raises(RuntimeError, match="configuration mismatch"):
        await runner.run_pairing(iteration=1, **{**arguments, "reuse_baseline_from": baseline_family})
    heldout_only = _shared_baseline(
        tmp_path / "heldout-only",
        loaded=loaded,
        profile=arguments["profile"],
        agent_dir=baseline_dir,
        allowed_hosts=arguments["allowed_hosts"],
        environment=arguments["explicit_environment"],
    )
    heldout_summary = json.loads((heldout_only / "baseline/summary.json").read_text())
    heldout_summary["splits"] = {"test": heldout_summary["splits"]["test"]}
    legacy_iteration = heldout_only / "iterations/iteration-0001"
    (legacy_iteration / "baseline").mkdir(parents=True)
    (legacy_iteration / "optimizer.json").write_text("{}")
    (legacy_iteration / "baseline/summary.json").write_text(json.dumps(heldout_summary))
    (heldout_only / "baseline/summary.json").unlink()
    (heldout_only / "baseline").rmdir()
    with pytest.raises(ValueError, match="must contain validation results"):
        await runner.run_pairing(iteration=1, **{**arguments, "reuse_baseline_from": heldout_only})
    # A running optimizer can publish its completed validation independently.
    (legacy_iteration / "optimizer.json").unlink()
    validation_record = legacy_iteration / "experiment/openshell-live/eval-and-optimize/candidates/agent-0.json"
    validation_record.parent.mkdir(parents=True)
    validation_record.write_text(
        json.dumps(
            {
                "label": "agent-0",
                "rewards": {
                    "validation": {
                        "metrics": {"reward": 1.0},
                        "trials": [
                            {
                                "id": "validation__attempt",
                                "task_id": arguments["profile"].tasks.validation[0],
                                "status": "completed",
                                "trace": {"uri": "file:///retained/trace.jsonl"},
                            }
                        ],
                    }
                },
            }
        )
    )
    active_result = await runner.run_pairing(
        iteration=1,
        **{**arguments, "reuse_baseline_from": heldout_only, "output_root": tmp_path / "active-baseline-consumer"},
    )
    assert optimizer_baseline_families[-1] == legacy_iteration / "experiment"
    assert json.loads(active_result.read_text())["shared_baseline"]["splits"]["test"]["observed_trials"] == 1
    assert not (legacy_iteration / "optimizer.json").exists()
    with pytest.raises(ValueError, match="Baseline-only reuse requires completed train"):
        await runner.run_pairing(
            iteration=1,
            baseline_only=True,
            **{**arguments, "reuse_baseline_from": heldout_only, "output_root": tmp_path / "baseline-only-consumer"},
        )
    assert "strongly recommended" not in caplog.text
    independent_arguments = {**arguments, "output_root": tmp_path / "independent", "reuse_baseline_from": None}
    result = await runner.run_pairing(iteration=1, **independent_arguments)
    assert "strongly recommended" in caplog.text
    assert "--reuse-baseline-from" in caplog.text
    assert calls[-4:] == ["optimizer", "freeze-winner", "heldout-baseline", "heldout-winner"]
    assert optimizer_baseline_families[-1] is None
    independent_summary = json.loads(result.read_text())
    assert independent_summary["shared_baseline"]["splits"]["test"]["observed_trials"] == 1
    before = list(calls)
    assert await runner.run_pairing(iteration=1, **independent_arguments) == result
    assert calls == before


def test_materialize_baseline_keeps_external_agent_spec_outside_aut(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    subprocess.run(["git", "-C", str(repository), "config", "user.email", "test@example.test"], check=True)
    subprocess.run(["git", "-C", str(repository), "config", "user.name", "Test"], check=True)
    agent = repository / "examples" / "tau" / "agent"
    agent.mkdir(parents=True)
    (agent / "main.py").write_text("main\n", encoding="utf-8")
    (agent / "pyproject.toml").write_text("[project]\nname = 'tau'\n", encoding="utf-8")
    spec_path = repository / "examples" / "tau" / "AGENT-SPEC.md"
    spec_path.write_text("# Tau agent\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repository), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repository), "commit", "-qm", "baseline"], check=True)
    commit = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    payload = _baseline_payload()
    baseline_payload = payload["baselines"][0]
    baseline_payload["source"] = {"commit": commit, "path": "examples/tau/agent"}
    baseline_payload.pop("agent_spec")
    baseline_payload["agent_spec_path"] = "examples/tau/AGENT-SPEC.md"
    baseline = BaselineRegistry.model_validate(payload).baselines[0]

    materialized = runner._materialize_baseline(baseline, repository, tmp_path / "cache")

    assert materialized.agent_dir == tmp_path / "cache" / "baselines" / commit / materialized.agent_dir.name
    assert not (materialized.agent_dir / "AGENT-SPEC.md").exists()
    assert materialized.agent_spec_path.read_text(encoding="utf-8") == "# Tau agent\n"


@pytest.mark.asyncio
async def test_openshell_rejects_allow_dirty_before_creating_output(tmp_path: Path) -> None:
    loaded = _loaded(tmp_path / "registry")

    with pytest.raises(ValueError, match="incompatible with OpenShell"):
        await runner.run_pairing(
            loaded=loaded,
            git_repository=tmp_path,
            benchmark=loaded.benchmark_registry.benchmarks[0],
            baseline=loaded.baseline_registry.baselines[0],
            profile_name="smoke",
            profile=RunProfile.model_validate(_profile_payload()),
            output_root=tmp_path / "output",
            cache_dir=tmp_path / "cache",
            iteration=1,
            allowed_hosts=[],
            model_refs=ConfiguredModelRefs(
                default=ModelConnection(
                    model="default", endpoint="https://models.example/v1", client="completions", reasoning_effort=None
                ),
            ),
            experimenter_sha="a" * 40,
            allow_dirty=True,
        )

    assert not (tmp_path / "output").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("reuse", [True, False], ids=["shared-baseline", "independent-baseline"])
async def test_openshell_optimizer_forwards_model_clients_to_host_and_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reuse: bool
) -> None:
    prepared = SimpleNamespace(
        root=tmp_path / "prepared", sandbox_input=tmp_path / "input", catalog_root=tmp_path / "catalog", agent_env={}
    )
    prepare = AsyncMock(return_value=prepared)
    launch_calls: list[dict[str, Any]] = []

    def launch(prepared_arg: object, **kwargs: Any) -> SimpleNamespace:
        assert prepared_arg is prepared
        launch_calls.append(kwargs)
        return SimpleNamespace(output="done", image="runtime:latest", image_id="sha256:image")

    monkeypatch.setattr(runner, "prepare_openshell_run", prepare)
    monkeypatch.setattr(runner, "launch_openshell_run", launch)
    staged: list[tuple[Path, Path]] = []
    monkeypatch.setattr(
        runner,
        "stage_prepared_baseline",
        lambda source, destination, **kwargs: staged.append((source, destination)),
    )
    refs = ConfiguredModelRefs(
        default=ModelConnection(
            model="default/quality", endpoint="https://models.example/v1", client="responses", reasoning_effort=None
        ),
        overrides={
            "code_edit_builder": ModelConnection(
                model="builder", endpoint="https://models.example/v1", client="completions"
            )
        },
    )

    await runner._run_optimizer(
        baseline_dir=tmp_path / "agent",
        agent_spec_path=tmp_path / "AGENT-SPEC.md",
        train=runner.DatasetRef(uri="train"),
        validation=runner.DatasetRef(uri="validation"),
        experiment_dir=tmp_path / "experiment",
        allowed_hosts=[],
        agent_env={},
        profile=RunProfile.model_validate(_profile_payload()),
        framework_skills=[],
        model_refs=refs,
        runtime_image_source=None,
        baseline_family=tmp_path / "baseline" if reuse else None,
    )

    assert len(launch_calls) == 1
    assert staged == ([(tmp_path / "baseline", prepared.root / "host/bridge/baseline-reuse")] if reuse else [])
    assert launch_calls[0]["experiment_dir"] == tmp_path / "experiment"
    prepare_call = prepare.await_args
    assert prepare_call is not None
    assert prepare_call.kwargs["model_refs"] == refs
    assert refs.default.client == "responses"
    assert refs.overrides["code_edit_builder"].client == "completions"


@pytest.mark.asyncio
async def test_autosaddler_codex_enables_inference_provider_without_losing_experimenter_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare = AsyncMock(
        return_value=SimpleNamespace(
            root=tmp_path / "prepared",
            sandbox_input=tmp_path / "input",
            catalog_root=tmp_path / "catalog",
            agent_env={},
        )
    )
    monkeypatch.setattr(runner, "prepare_openshell_run", prepare)
    captured: dict[str, Any] = {}

    def launch(_prepared: object, **kwargs: Any) -> SimpleNamespace:
        captured.update(kwargs["env"])
        return SimpleNamespace(output="done", image="runtime:latest", image_id="sha256:image")

    monkeypatch.setattr(runner, "launch_openshell_run", launch)
    monkeypatch.setattr(runner, "stage_prepared_baseline", lambda *args, **kwargs: None)
    payload = _profile_payload()
    payload["optimizer"]["strategy"] = "autosaddler"
    payload["optimizer"]["strategy_config"] = {"sdk_backend": "codex", "sdk_model": "gpt-5.6-terra"}
    refs = ConfiguredModelRefs(
        default=ModelConnection(model="quality", endpoint="https://models.example/v1"),
    )

    await runner._run_optimizer(
        baseline_dir=tmp_path / "agent",
        agent_spec_path=tmp_path / "AGENT-SPEC.md",
        train=runner.DatasetRef(uri="train"),
        validation=runner.DatasetRef(uri="validation"),
        experiment_dir=tmp_path / "experiment",
        allowed_hosts=[],
        agent_env={"INFERENCE_BASE_URL": "https://inference.example.test/v1"},
        profile=RunProfile.model_validate(payload),
        framework_skills=[],
        model_refs=refs,
        runtime_image_source=None,
        baseline_family=tmp_path / "baseline",
    )

    assert captured["EXPERIMENTER_CODING_AGENT_MODEL"] == "gpt-5.6-terra"
    assert captured["EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL"] == "https://inference.example.test/v1"
    assert prepare.await_args is not None
    assert prepare.await_args.kwargs["model_refs"] == refs


@pytest.mark.asyncio
async def test_baseline_only_skips_optimizer_model_and_openshell_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERIFIER_ONLY_SECRET", "host-only-value")
    loaded = _loaded(tmp_path / "registry")
    benchmark = loaded.benchmark_registry.benchmarks[0]
    baseline = loaded.baseline_registry.baselines[0]
    baseline_dir = tmp_path / "agent"
    baseline_dir.mkdir()
    for name in ("main.py", "pyproject.toml"):
        (baseline_dir / name).write_text(name, encoding="utf-8")
    agent_spec_path = tmp_path / "agent-spec.md"
    agent_spec_path.write_text("# Agent\n", encoding="utf-8")
    metadata = SimpleNamespace(
        task_ids=[
            GitTaskId(git_url="https://example.test/tasks.git", git_commit_id="d" * 40, path=Path(f"{role}-task"))
            for role in ("train", "validation", "test")
        ]
    )
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for role in ("train", "validation", "test"):
        _write_flat_task(dataset, f"{role}-task")
    evaluate = AsyncMock(
        return_value={
            "expected_trials": 1,
            "observed_trials": 1,
            "missing_trials": 0,
            "aggregate_metrics": {"reward": 1.0},
            "harness_error_count": 0,
            "harness_errors": [],
            "tokens": {"input_tokens": 0, "cache_tokens": 0, "output_tokens": 0},
            "cost_usd": None,
        }
    )
    winner_dir = tmp_path / "winner"
    winner_dir.mkdir()
    monkeypatch.setattr(runner, "_dataset_metadata", lambda *args: __import__("asyncio").sleep(0, result=metadata))
    monkeypatch.setattr(
        runner,
        "_materialize_baseline",
        lambda *args: runner.MaterializedBaseline(agent_dir=baseline_dir, agent_spec_path=agent_spec_path),
    )
    monkeypatch.setattr(runner, "_materialize_dataset", lambda *args: __import__("asyncio").sleep(0, result=dataset))
    monkeypatch.setattr(runner, "_evaluate_split", evaluate)
    baseline_evaluate = AsyncMock(
        return_value=({role: evaluate.return_value for role in ("train", "validation", "test")}, 1.0)
    )
    monkeypatch.setattr(runner, "_evaluate_baseline", baseline_evaluate)

    async def finish_optimizer(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        run = ExperimentRun(
            id="run-1",
            agent="source",
            strategy="evolutionary",
            status="completed",
            summary="done",
            winner_agent="agent-1",
        )
        runner._write_json(kwargs["experiment_dir"] / "eval-and-optimize" / "run.json", run.model_dump(mode="json"))
        execution = {"mode": "openshell", "image": "runtime:test", "image_id": None, "policy_mode": "strict"}
        runner._write_json(kwargs["experiment_dir"] / "openshell-runtime" / "host" / "launch.json", execution)
        return "done", execution

    optimizer = AsyncMock(side_effect=finish_optimizer)
    monkeypatch.setattr(runner, "_run_optimizer", optimizer)
    monkeypatch.setattr(runner, "_winner_dir", lambda *args: ("agent-1", winner_dir))
    gateway_validate = Mock()
    monkeypatch.setattr(runner, "_validate_openshell_gateway", gateway_validate)
    monkeypatch.setattr(runner, "verify_experimenter_checkout", lambda _, **__: {"commit": "a" * 40})
    runtime_source = Mock(return_value=RuntimeImageSource(root=tmp_path, revision="a" * 40))
    monkeypatch.setattr(runner, "resolve_runtime_image_source", runtime_source)
    monkeypatch.setattr(
        runner.HarborDataset, "from_ref", lambda *args: SimpleNamespace(tasks=[object()], validate=AsyncMock())
    )

    validation = await runner.run_pairing(
        loaded=loaded,
        git_repository=tmp_path,
        benchmark=benchmark,
        baseline=baseline,
        profile_name="smoke",
        profile=_baseline_profile(),
        allowed_hosts=["inference.example.test"],
        experimenter_sha="a" * 40,
        output_root=tmp_path / "validation-output",
        cache_dir=tmp_path / "cache",
        iteration=1,
        model_refs=None,
        validate_only=True,
    )
    assert validation.is_dir()
    baseline_evaluate.assert_not_awaited()
    evaluate.assert_not_awaited()
    optimizer.assert_not_awaited()
    gateway_validate.assert_not_called()
    runtime_source.assert_not_called()

    result = await runner.run_pairing(
        loaded=loaded,
        git_repository=tmp_path,
        benchmark=benchmark,
        baseline=baseline,
        profile_name="smoke",
        profile=_baseline_profile(),
        host_environment=["VERIFIER_ONLY_SECRET"],
        allowed_hosts=["inference.example.test"],
        experimenter_sha="a" * 40,
        output_root=tmp_path / "output",
        cache_dir=tmp_path / "cache",
        iteration=1,
        model_refs=None,
        validate_only=False,
        baseline_only=True,
    )

    assert result == tmp_path / "output" / "example" / "smoke" / "example-agent" / "baseline" / "summary.json"
    baseline_evaluate.assert_awaited_once()
    assert baseline_evaluate.await_args is not None
    assert baseline_evaluate.await_args.kwargs["agent_env"] == {}
    assert evaluate.await_count == 0
    gateway_validate.assert_not_called()
    runtime_source.assert_not_called()
    optimizer.assert_not_awaited()
    assert not (result.parents[2] / "iterations").exists()

    iteration = await runner.run_pairing(
        loaded=loaded,
        git_repository=tmp_path,
        benchmark=benchmark,
        baseline=baseline,
        profile_name="smoke",
        profile=RunProfile.model_validate(_profile_payload()),
        allowed_hosts=["inference.example.test"],
        experimenter_sha="a" * 40,
        output_root=tmp_path / "output",
        cache_dir=tmp_path / "cache",
        iteration=1,
        model_refs=ConfiguredModelRefs(
            default=ModelConnection(
                model="default", endpoint="https://models.example/v1", client="completions", reasoning_effort=None
            ),
        ),
        validate_only=False,
        reuse_baseline_from=_shared_baseline(
            tmp_path / "common-baseline",
            loaded=loaded,
            profile=RunProfile.model_validate(_profile_payload()),
            agent_dir=baseline_dir,
            allowed_hosts=["inference.example.test"],
        ),
    )

    assert iteration.is_file()
    assert evaluate.await_count == 1
    gateway_validate.assert_called_once()


def test_complete_summary_rejects_partial_results(tmp_path: Path) -> None:
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"expected_trials": 4, "observed_trials": 2, "missing_trials": 0}), encoding="utf-8")

    assert runner._complete_summary(path, 4) is None


def test_reusable_baseline_requires_matching_heldout_contract(tmp_path: Path) -> None:
    source = tmp_path / "source-family"
    config = {
        "baseline": {
            "id": "example-agent",
            "sha256": "a" * 64,
            "source": {"commit": "b" * 40, "path": "examples/example"},
            "framework_skills": ["framework-skills/old"],
        },
        "benchmark": {"dataset": "example@1"},
        "allowed_hosts": ["inference.example.test"],
        "profile": {"evaluation_attempts": 1, "evaluation_concurrency": 1},
        "task_ids": {"train": ["train-task"], "validation": ["validation-task"], "test": ["test-task"]},
        "registry": {"resolved_commit": "a" * 40, "digests": {"benchmark-registry.yaml": "1"}},
    }
    (source / "baseline").mkdir(parents=True)
    (source / "resolved-config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (source / "baseline" / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "splits": {
                    role: {"expected_trials": 1, "observed_trials": 1, "missing_trials": 0}
                    for role in ("train", "validation", "test")
                },
            }
        ),
        encoding="utf-8",
    )

    contract = runner._baseline_contract(config)
    summary, metadata = runner._load_reusable_baseline(
        source,
        expected_contract=contract,
        expected_trials={"train": 1, "validation": 1, "test": 1},
    )

    assert summary["splits"]["test"]["observed_trials"] == 1
    assert metadata["source_family"] == str(source.resolve())
    assert (
        runner._baseline_contract(
            {
                **config,
                "baseline": {
                    **config["baseline"],
                    "framework_skills": ["framework-skills/new"],
                    "sha256": "c" * 64,
                },
            }
        )
        == contract
    )
    with pytest.raises(ValueError, match="baseline_retry"):
        runner._load_reusable_baseline(
            source,
            expected_contract={**contract, "baseline_retry": {"max_retries": 3}},
            expected_trials={"train": 1, "validation": 1, "test": 1},
        )
    with pytest.raises(ValueError, match="registry_commit"):
        runner._load_reusable_baseline(
            source,
            expected_contract={**contract, "registry_commit": "b" * 40},
            expected_trials={"train": 1, "validation": 1, "test": 1},
        )
    with pytest.raises(ValueError, match="baseline_source"):
        runner._load_reusable_baseline(
            source,
            expected_contract={
                **contract,
                "baseline_source": {"commit": "c" * 40, "path": "examples/example"},
            },
            expected_trials={"train": 1, "validation": 1, "test": 1},
        )


def test_bridge_runtime_settings_survive_the_clean_environment() -> None:
    """Every bridge setting the launcher reads must reach it through run.py.

    `_clean_environment` rebuilds os.environ from the allowlist, the contract's
    `envs_from_host`, and its `environment` block, and the launcher then reads
    its settings from that environment. A setting the launcher honors but the
    allowlist omits is silently dropped, so exporting it has no effect.
    """
    from experimenter.openshell import launcher

    for env_name in (
        launcher.BRIDGE_MAX_EVALUATIONS_ENV,
        launcher.BRIDGE_PORT_ENV,
    ):
        assert env_name in benchmark_run._HOST_RUNTIME_ENVIRONMENT_NAMES, env_name


def test_checked_in_experiments_leave_bridge_port_optional() -> None:
    """Public contracts allow runtime allocation of the bridge port."""
    from experimenter.openshell import launcher

    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "experiments").glob("*.yaml"))
    assert paths, "expected public benchmark contracts"
    for path in paths:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert launcher.BRIDGE_PORT_ENV not in config.get("envs_from_host", []), path.name
        assert launcher.BRIDGE_PORT_ENV not in config.get("environment", {}), path.name


def test_public_contracts_do_not_use_pre_rename_bridge_names() -> None:
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "experiments").glob("*.yaml"))
    assert paths, "expected public benchmark contracts"
    stale = "EXPERIMENTER_HARBOR_BRIDGE_MAX_CONCURRENT_EVALUATIONS"
    assert not [path.name for path in paths if stale in path.read_text(encoding="utf-8")]


def _benchmark_with_images(images: list[dict[str, str]]) -> registry.BenchmarkSpec:
    return registry.BenchmarkSpec.model_validate(
        {
            "id": "gaia2",
            "version": "1.0",
            "description": "fixture",
            "dataset": "gaia2@1.0",
            "baselines": ["gaia2-nooa@1.0"],
            "required_images": images,
        }
    )


def test_required_images_build_in_declaration_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    benchmark = _benchmark_with_images(
        [
            {"image": "base:1.0", "dockerfile": "base/Dockerfile", "context": "base"},
            {"image": "agent:1.0", "dockerfile": "agent/Dockerfile.runtime", "context": "agent"},
        ]
    )
    for directory, dockerfile in (("base", "Dockerfile"), ("agent", "Dockerfile.runtime")):
        root = tmp_path / directory
        root.mkdir()
        (root / dockerfile).write_text("FROM scratch\n", encoding="utf-8")
    calls: list[list[str]] = []

    def build(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(runner.subprocess, "run", build)
    runner._build_required_images(benchmark, tmp_path)

    assert calls == [
        ["docker", "build", "-t", "base:1.0", "-f", str(tmp_path / "base/Dockerfile"), str(tmp_path / "base")],
        [
            "docker",
            "build",
            "-t",
            "agent:1.0",
            "-f",
            str(tmp_path / "agent/Dockerfile.runtime"),
            str(tmp_path / "agent"),
        ],
    ]


def test_required_image_build_failure_aborts_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    benchmark = _benchmark_with_images(
        [
            {"image": "broken:1.0", "dockerfile": "broken/Dockerfile", "context": "broken"},
            {"image": "never:1.0", "dockerfile": "never/Dockerfile", "context": "never"},
        ]
    )
    for directory in ("broken", "never"):
        root = tmp_path / directory
        root.mkdir()
        (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
    calls: list[list[str]] = []

    def fail(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(runner.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="Failed to build required image broken:1.0"):
        runner._build_required_images(benchmark, tmp_path)
    assert len(calls) == 1


def test_benchmark_declaring_no_images_skips_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(runner.subprocess, "run", lambda command, **kwargs: calls.append(command))
    runner._build_required_images(_benchmark_with_images([]), tmp_path)
    assert calls == [], "a benchmark declaring no image must not call docker"


def test_required_image_paths_must_be_registry_relative() -> None:
    for field, value in (("dockerfile", "/Dockerfile"), ("context", "../context")):
        image = {"image": "x:1.0", "dockerfile": "Dockerfile", "context": ".", field: value}
        with pytest.raises(ValueError, match=f"{field} must be registry-relative"):
            _benchmark_with_images([image])


def test_required_images_are_optional_for_older_registries() -> None:
    """A registry written before this field must still parse."""
    spec = registry.BenchmarkSpec(
        id="tau2-bench",
        version="2.0",
        description="fixture",
        dataset="tau2-bench@2.0",
        baselines=["tau2-nooa@1.0"],
    )
    assert spec.required_images == []


def test_run_contract_rejects_a_missing_required_benchmark_image() -> None:
    with pytest.raises(
        RuntimeError,
        match=r"Registry benchmark gaia2@1\.0 is missing contract-required images: gaia2-agent-runtime:1\.0",
    ):
        runner.validate_required_images(_benchmark_with_images([]), ["gaia2-agent-runtime:1.0"])


def test_run_contract_accepts_a_declared_required_benchmark_image() -> None:
    benchmark = _benchmark_with_images(
        [
            {
                "image": "gaia2-agent-runtime:1.0",
                "dockerfile": "gaia2/baselines/gaia2-nooa/Dockerfile.runtime",
                "context": "gaia2/baselines/gaia2-nooa",
            }
        ]
    )

    runner.validate_required_images(benchmark, ["gaia2-agent-runtime:1.0"])


def test_baseline_contract_rejects_optimizer_runtime_settings(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1] / "experiments" / "digbench-baseline.yaml"
    payload = load_experiment_config(source).model_dump(mode="json")
    payload["execution_mode"] = "local"
    config = tmp_path / "invalid-baseline.yaml"
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        load_experiment_config(config)


def test_clean_environment_keeps_only_the_yaml_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BENCHMARK_KEEP", "allowed")
    monkeypatch.setenv("BENCHMARK_DROP", "ambient")
    monkeypatch.setenv("HOME", "/tmp/benchmark-home")
    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin")
    monkeypatch.setenv("XDG_CONFIG_HOME", "/tmp/benchmark-config")
    monkeypatch.setenv("DOCKER_HOST", "unix:///run/user/1000/docker.sock")
    monkeypatch.setenv("EXPERIMENTER_HARBOR_BRIDGE_PORT", "18765")
    monkeypatch.setenv("NMP_BASE_URL", "http://localhost:9091")
    monkeypatch.setenv("OPENSHELL_GATEWAY_ENDPOINT", "http://localhost:17670")
    expected = {
        name: __import__("os").environ[name]
        for name in benchmark_run._HOST_RUNTIME_ENVIRONMENT_NAMES
        if name in __import__("os").environ
    }
    expected["BENCHMARK_KEEP"] = "allowed"
    with benchmark_run._clean_environment(SimpleNamespace(envs_from_host=["BENCHMARK_KEEP"], environment={})):
        assert dict(__import__("os").environ) == expected

    assert __import__("os").environ["BENCHMARK_DROP"] == "ambient"


def test_clean_environment_allows_harbor_bridge_setup_cache() -> None:
    assert "EXPERIMENTER_HARBOR_BRIDGE_SETUP_CACHE" in benchmark_run._HOST_RUNTIME_ENVIRONMENT_NAMES


@pytest.mark.asyncio
@pytest.mark.parametrize("baseline_only", [True, False])
async def test_retired_family_namespace_is_rejected_without_mutation(tmp_path: Path, baseline_only: bool) -> None:
    loaded = _loaded(tmp_path / "registry")
    benchmark = loaded.benchmark_registry.benchmarks[0]
    baseline = loaded.baseline_registry.baselines[0]
    family = tmp_path / "output" / benchmark.id / "smoke" / baseline.id
    family.mkdir(parents=True)
    locked = family / "resolved-config.yaml"
    locked.write_text(yaml.safe_dump({"workspace": "old", "optimizer_models": None}), encoding="utf-8")
    sentinel = family / "baseline-summary.json"
    sentinel.write_text("recorded provenance", encoding="utf-8")
    before = {str(path.relative_to(family)): path.read_bytes() for path in family.rglob("*") if path.is_file()}

    with pytest.raises(ValueError, match="unsupported field: workspace") as error:
        await runner.run_pairing(
            loaded=loaded,
            git_repository=tmp_path,
            benchmark=benchmark,
            baseline=baseline,
            profile_name="smoke",
            profile=_baseline_profile() if baseline_only else RunProfile.model_validate(_profile_payload()),
            output_root=tmp_path / "output",
            cache_dir=tmp_path / "cache",
            iteration=1,
            allowed_hosts=[],
            experimenter_sha="a" * 40,
            model_refs=None,
            baseline_only=baseline_only,
            reuse_baseline_from=tmp_path / "common-baseline",
        )

    assert "version that created it" in str(error.value)
    assert "--output" in str(error.value)
    assert "--reuse-baseline-from" in str(error.value)
    assert "--output-root" not in str(error.value)
    after = {str(path.relative_to(family)): path.read_bytes() for path in family.rglob("*") if path.is_file()}
    assert after == before


@pytest.mark.parametrize("role", ["default", "convergence_terminator"])
def test_declared_model_credentials_cannot_be_embedded_in_environment(role: str) -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_experiment_config(root / "experiments/tau-banking-autosaddler.yaml")
    payload = config.model_dump()
    payload["model_connections"][role]["api_key_env"] = "MODEL_CREDENTIAL"
    payload["environment"]["MODEL_CREDENTIAL"] = "literal-secret"
    with pytest.raises(ValueError, match="model credentials must come from host"):
        ExperimentConfig.model_validate(payload)


def test_reuse_optimization_baseline_requires_completed_heldout_and_preserves_policy(tmp_path: Path) -> None:
    source = tmp_path / "source"
    iteration = source / "iterations/iteration-0001"
    iteration.mkdir(parents=True)
    config = {
        "baseline": {"source": {"commit": "a" * 40, "path": "agent"}},
        "benchmark": {"dataset": "example@1"},
        "profile": {"evaluation_attempts": 1, "evaluation_concurrency": 1},
        "task_ids": {"train": ["train"], "validation": ["validation"], "test": ["test"]},
        "registry": {"digests": {}},
    }
    (source / "resolved-config.yaml").write_text(yaml.safe_dump(config))
    (iteration / "optimizer.json").write_text("{}")
    expected = runner._baseline_contract({**config, "profile": {**config["profile"], "force_build": False}})
    with pytest.raises(ValueError, match="completed held-out baseline"):
        runner._load_reusable_baseline(
            source, expected_contract=expected, expected_trials={"train": 1, "validation": 1, "test": 1}
        )
    baseline = iteration / "baseline"
    trial = baseline / "heldout-results/heldout-baseline/test__attempt"
    trial.mkdir(parents=True)
    (trial / "result.json").write_text('{"config":{"environment":{"force_build":false}}}')
    summary = {
        "schema_version": 1,
        "splits": {"test": {"expected_trials": 1, "observed_trials": 1, "missing_trials": 0}},
    }
    (baseline / "summary.json").write_text(json.dumps(summary))
    reused, metadata = runner._load_reusable_baseline(
        source, expected_contract=expected, expected_trials={"train": 1, "validation": 1, "test": 1}
    )
    assert reused == summary
    assert metadata["optimizer_source"] == str(iteration / "experiment")
    assert metadata["baseline_dir"] == str(baseline)
    with pytest.raises(ValueError, match="baseline_force_build"):
        runner._load_reusable_baseline(
            source, expected_contract={**expected, "baseline_force_build": True}, expected_trials={"test": 1}
        )


@pytest.fixture
def reusable_test_subset_source(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    family = tmp_path / "previous"
    baseline = family / "iterations/iteration-0001/baseline"
    baseline.mkdir(parents=True)
    (baseline.parent / "optimizer.json").write_text("{}")
    config = {
        "baseline": {"source": {"commit": "a" * 40, "path": "agent"}},
        "benchmark": {"dataset": "example@1"},
        "environment": {"AUT_MODEL_NAME": "baseline-model"},
        "profile": {"evaluation_attempts": 3, "evaluation_concurrency": 20, "force_build": False},
        "task_ids": {"train": ["train"], "validation": ["validation"], "test": ["keep", "drop"]},
        "registry": {"digests": {}},
    }
    (family / "resolved-config.yaml").write_text(yaml.safe_dump(config))
    (baseline / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "splits": {
                    "test": {
                        "job_name": "heldout-baseline",
                        "expected_trials": 6,
                        "observed_trials": 6,
                        "missing_trials": 0,
                    }
                },
            }
        )
    )
    for task in ("keep", "drop"):
        for attempt in range(3):
            trial = baseline / "heldout-results/heldout-baseline" / f"{task}__{attempt}"
            trial.mkdir(parents=True)
            (trial / "result.json").write_text(
                json.dumps(
                    {
                        "task_name": task,
                        "trial_name": trial.name,
                        "exception_info": {"exception_type": "AgentTimeoutError"} if attempt == 2 else None,
                        "verifier_result": {"rewards": {"reward": float(attempt == 0)}},
                    }
                )
            )
    expected = runner._baseline_contract(config)
    expected["task_ids"] = {**config["task_ids"], "test": ["keep"]}
    return family, expected


@pytest.mark.parametrize("change", ["train", "validation", "new_test", "model", "attempts", "timeout"])
def test_test_subset_reuse_rejects_other_contract_changes(
    reusable_test_subset_source: tuple[Path, dict[str, Any]], change: str
) -> None:
    source, expected = reusable_test_subset_source
    if change in {"train", "validation"}:
        expected["task_ids"][change] = ["different"]
    elif change == "new_test":
        expected["task_ids"]["test"] = ["not-previously-evaluated"]
    elif change == "model":
        expected["environment"] = {"AUT_MODEL_NAME": "different-model"}
    elif change == "attempts":
        expected["baseline_attempts"] = 2
    else:
        expected["baseline_timeout_multiplier"] = 2.0
    with pytest.raises(ValueError, match="incompatible"):
        runner._load_reusable_baseline(source, expected_contract=expected, expected_trials={"test": 3})


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_attempt", [False, True])
async def test_test_subset_reuse_preserves_every_attempt_and_resumes(
    reusable_test_subset_source: tuple[Path, dict[str, Any]],
    tmp_path: Path,
    missing_attempt: bool,
) -> None:
    source, expected = reusable_test_subset_source
    reused, metadata = runner._load_reusable_baseline(source, expected_contract=expected, expected_trials={"test": 3})
    assert reused["splits"]["test"]["observed_trials"] == 6
    if missing_attempt:
        (Path(metadata["baseline_dir"]) / "heldout-results/heldout-baseline/keep__1/result.json").unlink()
    from experimenter.entities import Task

    dataset = runner.HarborDataset(id="test", tasks=[Task(id="keep", uri=(tmp_path / "keep").as_uri())])
    kwargs = dict(
        family=tmp_path / "new",
        baseline_dir=tmp_path / "agent",
        datasets={"test": dataset},
        task_ids={"test": ["keep"]},
        profile=_baseline_profile().model_copy(update={"evaluation_attempts": 3}),
        allowed_hosts=[],
        agent_env={},
        expected_trials={"test": 3},
        reused_baseline=reused,
        reuse_metadata=metadata,
    )
    if missing_attempt:
        with pytest.raises(ValueError, match="missing configured attempts"):
            await runner._ensure_baseline(**kwargs)
        return
    path, summary = await runner._ensure_baseline(**kwargs)
    assert summary["splits"]["test"]["observed_trials"] == 3
    assert summary["splits"]["test"]["mean_reward_over_expected"] == pytest.approx(1 / 3)
    assert summary["splits"]["test"]["harness_error_count"] == 1
    assert sorted(p.parent.name for p in path.parent.rglob("*/result.json")) == ["keep__0", "keep__1", "keep__2"]
    assert await runner._ensure_baseline(**kwargs) == (path, summary)


def _rationalizer_contract_payload() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "experiments/digbench-experimenter.yaml"
    payload = load_experiment_config(path).model_dump()
    payload["model_connections"]["rationalizer"] = {
        "model": "astra",
        "endpoint": "https://astra.example/v1",
        "client": "responses",
        "reasoning_effort": "high",
        "api_key_env": "ASTRA_TEST_KEY",
    }
    return payload


def test_rationalizer_contract_round_trip_and_ambient_independence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXPERIMENTER_RATIONALIZER_MODEL", "ambient-model")
    config = ExperimentConfig.model_validate(_rationalizer_contract_payload())
    config = ExperimentConfig.model_validate_json(config.model_dump_json())
    refs = config.model_refs()
    assert refs is not None
    assert refs.overrides["rationalizer"] == ModelConnection(
        model="astra",
        endpoint="https://astra.example/v1",
        client="responses",
        reasoning_effort="high",
        api_key_env="ASTRA_TEST_KEY",
    )
    assert refs.default.model != "astra"


@pytest.mark.parametrize("missing", ["model", "endpoint"])
def test_rationalizer_contract_rejects_partial_override(missing: str) -> None:
    payload = _rationalizer_contract_payload()
    payload["model_connections"]["rationalizer"].pop(missing)
    with pytest.raises(ValueError, match="Field required"):
        ExperimentConfig.model_validate(payload).model_refs()


def test_rationalizer_contract_rejects_inline_credentials() -> None:
    payload = _rationalizer_contract_payload()
    payload["environment"]["ASTRA_TEST_KEY"] = "must-stay-on-host"
    with pytest.raises(ValueError, match="model credentials must come from host"):
        ExperimentConfig.model_validate(payload)


@pytest.mark.parametrize("mode", ["baseline_only", "validate_only", "coding-agent"])
def test_rationalizer_contract_is_rejected_outside_optimizer_mode(mode: str) -> None:
    config = ExperimentConfig.model_validate(_rationalizer_contract_payload())
    # Exercise connection validation without unrelated mode/profile constraints.
    updates = {}
    if mode == "coding-agent":
        updates["improver"] = mode
    else:
        updates[mode] = True
    with pytest.raises(ValueError, match="must not select Experimenter models"):
        config.model_copy(update=updates).model_refs()


def test_nested_connections_round_trip_preserves_model_identity() -> None:
    config = ExperimentConfig.model_validate(_rationalizer_contract_payload())
    refs = config.model_refs()
    assert refs is not None
    payload = config.model_dump()
    payload["model_connections"] = refs.snapshot()
    restored = ExperimentConfig.model_validate_json(ExperimentConfig.model_validate(payload).model_dump_json())
    assert restored.model_refs() == refs


@pytest.mark.parametrize(
    "role", ["code_change_proposer", "code_edit_builder", "trace_root_cause_analyzer", "goal_tree_trajectory_scorer"]
)
def test_nested_component_connections_preserve_the_whole_contract(role: str) -> None:
    payload = _rationalizer_contract_payload()
    connection = payload["model_connections"].pop("rationalizer")
    payload["model_connections"][role] = connection
    config = ExperimentConfig.model_validate(payload)
    refs = config.model_refs()
    assert refs is not None
    assert refs.snapshot()[role] == {**connection, "backend_format": "OPENAI_CHAT"}


@pytest.mark.parametrize("invalid", ["unknown-role", "unknown-field"])
def test_nested_connections_reject_ambiguous_or_misspelled_settings(invalid: str) -> None:
    payload = _rationalizer_contract_payload()
    connection = payload["model_connections"]["rationalizer"]
    if invalid == "unknown-role":
        payload["model_connections"]["rationaliser"] = connection
    else:
        connection["reasoning_efort"] = "high"
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(payload).model_refs()


@pytest.mark.parametrize("role", ["default", "fast"])
def test_flat_connection_settings_are_rejected_with_migration_guidance(role: str) -> None:
    payload = _rationalizer_contract_payload()
    payload[f"experimenter_{role}_model_name"] = "old-model"
    with pytest.raises(ValueError, match=r"Use model_connections.default and optional agent-class overrides"):
        ExperimentConfig.model_validate(payload)


def test_optimizer_requires_a_nested_default() -> None:
    payload = _rationalizer_contract_payload()
    payload["model_connections"].pop("default")
    with pytest.raises(ValueError, match=r"full runs require model_connections.default"):
        ExperimentConfig.model_validate(payload).model_refs()


@pytest.mark.parametrize("removed", ["fast", "analyzer_fast", "proposer", "builder", "terminator"])
def test_model_connections_reject_tiers_and_non_class_keys(removed: str) -> None:
    payload = _rationalizer_contract_payload()
    payload["model_connections"][removed] = payload["model_connections"]["default"]
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(payload)


@pytest.mark.parametrize("role", ["default", "rationalizer"])
def test_benchmark_connection_requires_explicit_client(role: str) -> None:
    payload = _rationalizer_contract_payload()
    payload["model_connections"][role].pop("client")
    with pytest.raises(ValueError, match="client must be explicitly configured"):
        ExperimentConfig.model_validate(payload)


@pytest.mark.parametrize("role", ["default", "rationalizer"])
def test_benchmark_connection_rejects_unknown_reasoning_effort(role: str) -> None:
    payload = _rationalizer_contract_payload()
    payload["model_connections"][role]["reasoning_effort"] = "typo-effort"
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(payload)


@pytest.mark.parametrize("setting", ["EXPERIMENTER_DEFAULT_API_KEY_ENV", "EXPERIMENTER_RATIONALIZR_API_KEY_ENV"])
def test_environment_credential_reference_cannot_hide_inline_secret(setting: str) -> None:
    payload = _rationalizer_contract_payload()
    payload["environment"].update({setting: "OPAQUE_VAR", "OPAQUE_VAR": "test-only-placeholder"})
    with pytest.raises(ValueError, match="model credentials must come from host"):
        ExperimentConfig.model_validate(payload)
