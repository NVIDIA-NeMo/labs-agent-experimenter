# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark CLI workflow without models, containers, or remote publication."""

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import yaml
from test_local_benchmark_contracts import prepare_benchmark_path

from benchmarks import submissions
from experimenter.model_clients import ConfiguredModelRefs, ModelConnection


def test_submit_rejects_empty_credentials_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "experiment.yaml"
    config.write_text("envs_from_host: [WORKFLOW_SECRET]\n", encoding="utf-8")
    monkeypatch.setenv("WORKFLOW_SECRET", "")
    monkeypatch.setattr(
        submissions,
        "load_experiment_config",
        lambda _: SimpleNamespace(envs_from_host=["WORKFLOW_SECRET"], profile_name="fixture"),
    )
    monkeypatch.setattr(submissions, "output_root", lambda: tmp_path / "output")
    monkeypatch.setattr(submissions, "cache_root", lambda: tmp_path / "cache")
    launch = Mock()
    monkeypatch.setattr(submissions, "_launch", launch)
    with pytest.raises(ValueError, match="WORKFLOW_SECRET"):
        submissions.submit(config)
    assert not (tmp_path / "output").exists()
    launch.assert_not_called()


@pytest.mark.parametrize("value", [None, "", "  \t"])
def test_required_credentials_redact_values(value: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.environment import require_host_environment

    monkeypatch.setenv("WORKFLOW_OTHER", "private-value")
    if value is None:
        monkeypatch.delenv("WORKFLOW_SECRET", raising=False)
    else:
        monkeypatch.setenv("WORKFLOW_SECRET", value)
    with pytest.raises(ValueError) as error:
        require_host_environment(["WORKFLOW_SECRET", "WORKFLOW_OTHER"])
    assert "WORKFLOW_SECRET" in str(error.value)
    assert "private-value" not in str(error.value)


def test_explicit_dotenv_is_literal_and_file_overrides_process_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from benchmarks.environment import load_environment_file

    monkeypatch.setenv("WORKFLOW_SECRET", "existing")
    monkeypatch.delenv("WORKFLOW_NEW", raising=False)
    env_file = tmp_path / "credentials.env"
    marker = tmp_path / "shell-executed"
    env_file.write_text(f"WORKFLOW_SECRET=file-value\nWORKFLOW_NEW=$(touch {marker})\n")
    load_environment_file(env_file)
    assert os.environ["WORKFLOW_SECRET"] == "file-value"
    assert os.environ["WORKFLOW_NEW"] == f"$(touch {marker})"
    assert not marker.exists()


@pytest.mark.parametrize("worktree", [False, True])
def test_repository_dotenv_overrides_shell_without_dependency_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, worktree: bool
) -> None:
    import os

    from benchmarks.environment import load_environment_file
    from benchmarks.run import _clean_environment

    def unexpected_dependency_loading(*args: object, **kwargs: object) -> None:
        pytest.fail("Environment loading must not depend on LiteLLM's dotenv loader")

    monkeypatch.setattr("dotenv.load_dotenv", unexpected_dependency_loading)
    if worktree:
        (tmp_path / ".git").write_text("gitdir: /unused/shared/git/worktrees/example\n")
    else:
        (tmp_path / ".git").mkdir()
    nested = tmp_path / "experiments" / "nested"
    nested.mkdir(parents=True)
    (nested / ".env").write_text("WORKFLOW_SECRET=wrong-nested-file\n")
    (tmp_path / ".env").write_text(
        "WORKFLOW_SECRET=repository-value\nEXPERIMENTER_DEFAULT_MODEL=dotenv-model\n"
        "EXPERIMENTER_DEFAULT_ENDPOINT=https://dotenv.example/v1\n"
    )
    monkeypatch.chdir(nested)
    monkeypatch.setenv("WORKFLOW_SECRET", "shell-value")
    monkeypatch.setenv("WORKFLOW_FALLBACK", "shell-only")
    monkeypatch.setenv("EXPERIMENTER_DEFAULT_MODEL", "shell-model")
    monkeypatch.setenv("EXPERIMENTER_DEFAULT_ENDPOINT", "https://shell.example/v1")
    # Imports already happened: only Experimenter's loader can load this new file.
    load_environment_file(None)
    assert os.environ["WORKFLOW_SECRET"] == "repository-value"
    assert os.environ["WORKFLOW_FALLBACK"] == "shell-only"
    assert os.environ["EXPERIMENTER_DEFAULT_MODEL"] == "dotenv-model"
    assert os.environ["EXPERIMENTER_DEFAULT_ENDPOINT"] == "https://dotenv.example/v1"
    config = SimpleNamespace(
        envs_from_host=["WORKFLOW_SECRET"],
        environment={"EXPERIMENTER_DEFAULT_MODEL": "contract-model"},
    )
    with _clean_environment(config):
        assert os.environ["WORKFLOW_SECRET"] == "repository-value"
        assert os.environ["EXPERIMENTER_DEFAULT_MODEL"] == "contract-model"
        assert "EXPERIMENTER_DEFAULT_ENDPOINT" not in os.environ


def test_explicit_env_file_replaces_default_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from benchmarks.environment import load_environment_file

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WORKFLOW_SECRET", "shell")
    monkeypatch.setenv("WORKFLOW_FALLBACK", "shell-only")
    (tmp_path / ".env").write_text("WORKFLOW_SECRET=default\nWORKFLOW_FALLBACK=default\n")
    selected = tmp_path / "selected.env"
    selected.write_text("WORKFLOW_SECRET=selected\n")
    load_environment_file(selected)
    assert os.environ["WORKFLOW_SECRET"] == "selected"
    assert os.environ["WORKFLOW_FALLBACK"] == "shell-only"


def test_repository_boundary_and_missing_default_are_respected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from benchmarks.environment import load_environment_file

    (tmp_path / ".env").write_text("WORKFLOW_SECRET=outside-checkout\n")
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    monkeypatch.chdir(checkout)
    monkeypatch.setenv("WORKFLOW_SECRET", "shell")
    load_environment_file(None)
    assert os.environ["WORKFLOW_SECRET"] == "shell"
    (checkout / ".env").write_bytes(b"\xff")
    with pytest.raises(ValueError, match="UTF-8"):
        load_environment_file(None)


def test_worker_keeps_selected_environment_in_another_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from benchmarks.environment import ENVIRONMENT_PREPARED, load_environment_file

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("WORKFLOW_SECRET=wrong-worker-checkout\n")
    monkeypatch.setenv("WORKFLOW_SECRET", "selected-at-submission")
    monkeypatch.setenv(ENVIRONMENT_PREPARED, "1")
    load_environment_file(None)
    assert os.environ["WORKFLOW_SECRET"] == "selected-at-submission"


def test_submit_loads_repository_credentials_before_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    (tmp_path / ".git").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WORKFLOW_SECRET", "inherited")
    (tmp_path / ".env").write_text("WORKFLOW_SECRET=repository-credential\n")
    launch = Mock()
    monkeypatch.setattr(submissions, "_launch", launch)
    _, directory = _submission(tmp_path, monkeypatch)
    launch.assert_called_once()
    assert os.environ["WORKFLOW_SECRET"] == "repository-credential"
    assert "repository-credential" not in (directory / "record.json").read_text()
    assert "repository-credential" not in (directory / "benchmark.yaml").read_text()


def test_explicit_missing_or_unreadable_dotenv_fails(tmp_path: Path) -> None:
    from benchmarks.environment import load_environment_file

    with pytest.raises(FileNotFoundError):
        load_environment_file(tmp_path / "absent.env")
    invalid = tmp_path / "invalid.env"
    invalid.write_bytes(b"\xff")
    with pytest.raises(ValueError, match="UTF-8"):
        load_environment_file(invalid)


@pytest.mark.asyncio
async def test_foreground_missing_credential_precedes_source_or_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks import run

    monkeypatch.delenv("WORKFLOW_SECRET", raising=False)
    monkeypatch.setattr(run, "load_experiment_config", lambda _: SimpleNamespace(envs_from_host=["WORKFLOW_SECRET"]))
    materialize = Mock()
    monkeypatch.setattr(run, "materialize_experimenter_checkout", materialize)
    output = tmp_path / "output"
    args = run.parse_args(["--config", str(tmp_path / "config.yaml"), "--output", str(output)])
    with pytest.raises(ValueError, match="WORKFLOW_SECRET"):
        await run.run(args)
    materialize.assert_not_called()
    assert not output.exists()


def _submission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    reuse: Path | None = None,
    env_file: Path | None = None,
    optimization: bool = False,
    require_shared_baseline: bool = False,
    validate_only: bool = False,
) -> tuple[str, Path]:
    source = tmp_path / "config.yaml"
    source.write_text(
        "profile_name: fixture\nenvs_from_host: [WORKFLOW_SECRET]\n"
        f"require_shared_baseline: {str(require_shared_baseline).lower()}\n"
    )
    monkeypatch.setattr(submissions, "output_root", lambda: tmp_path / "output")
    monkeypatch.setattr(submissions, "cache_root", lambda: tmp_path / "cache")
    monkeypatch.setattr(
        submissions,
        "load_experiment_config",
        lambda _: SimpleNamespace(
            envs_from_host=["WORKFLOW_SECRET"],
            profile_name="fixture",
            environment={},
            baseline_only=not optimization and not validate_only,
            validate_only=validate_only,
            require_shared_baseline=require_shared_baseline,
        ),
    )
    monkeypatch.setattr(submissions.subprocess, "Popen", lambda *_, **__: SimpleNamespace(pid=123456))
    run_id = submissions.submit(source, env_file=env_file, reuse_baseline_from=reuse)
    return run_id, submissions._directory(run_id)


def test_submit_dotenv_and_baseline_reference_survive_worker_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.delenv("WORKFLOW_SECRET", raising=False)
    env_file = tmp_path / "credentials.env"
    env_file.write_text("WORKFLOW_SECRET=private-value\n")
    family = tmp_path / "family"
    (family / "baseline").mkdir(parents=True)
    (family / "baseline" / "summary.json").write_text("{}")
    bridge = family / "openshell-runtime/host/bridge"
    bridge.mkdir(parents=True)
    (bridge / "runtime-config.json").write_text("{}")
    run_id, directory = _submission(
        tmp_path,
        monkeypatch,
        reuse=family,
        env_file=env_file,
    )
    option = "reuse_baseline_from"
    assert submissions._record(directory)[option] == str(family)
    assert "private-value" not in (directory / "benchmark.yaml").read_text()
    assert "private-value" not in (directory / "record.json").read_text()
    observed = []

    def run_worker(command: list[str], **kwargs: object) -> SimpleNamespace:
        from benchmarks.environment import ENVIRONMENT_PREPARED

        environment = kwargs["env"]
        assert isinstance(environment, dict)
        assert environment[ENVIRONMENT_PREPARED] == "1"
        assert environment["WORKFLOW_SECRET"] == "private-value"
        observed.append(command)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(
        submissions, "run_process", lambda command, **kwargs: (run_worker(command, **kwargs).returncode, False)
    )
    for attempt in (1, 2):
        record = submissions._record(directory)
        record["pid"] = os.getpid()
        submissions._write_record(directory, record)
        assert submissions._worker(directory, submissions._lock(directory), attempt) == 1
        assert observed[-1][-2:] == ["--" + option.replace("_", "-"), str(family)]
        if attempt == 1:
            submissions.resume(run_id, env_file=env_file)
    assert len(submissions._record(directory)["attempts"]) == 2


def test_missing_baseline_reuse_fails_without_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WORKFLOW_SECRET", "present")
    with pytest.raises(submissions.SubmissionError, match="reusable baseline"):
        _submission(tmp_path, monkeypatch, reuse=tmp_path / "absent")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("optimization", [True, False], ids=["optimization-warns", "baseline-scoring-is-quiet"])
def test_submission_without_shared_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, optimization: bool
) -> None:
    monkeypatch.setenv("WORKFLOW_SECRET", "present")
    run_id, directory = _submission(tmp_path, monkeypatch, optimization=optimization)
    assert submissions._record(directory)["id"] == run_id
    assert ("strongly recommended" in caplog.text) is optimization
    assert ("--reuse-baseline-from" in caplog.text) is optimization


@pytest.mark.parametrize(
    "mode",
    ["optimization", "baseline", "validation"],
    ids=[
        "optimization-requires-reuse",
        "baseline-scoring-is-exempt",
        "static-validation-is-exempt",
    ],
)
@pytest.mark.parametrize("supplied", [True, False], ids=["baseline-supplied", "baseline-omitted"])
def test_contract_can_require_shared_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    supplied: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("WORKFLOW_SECRET", "present")
    donor = tmp_path / "shared"
    (donor / "baseline").mkdir(parents=True)
    (donor / "baseline/summary.json").write_text("{}")
    arguments = dict(
        reuse=donor if supplied else None,
        optimization=mode == "optimization",
        require_shared_baseline=True,
        validate_only=mode == "validation",
    )
    if mode == "optimization" and not supplied:
        with pytest.raises(submissions.SubmissionError, match="require_shared_baseline.*--reuse-baseline-from"):
            _submission(tmp_path, monkeypatch, **arguments)
        assert not (tmp_path / "output").exists()
        return
    _, directory = _submission(tmp_path, monkeypatch, **arguments)
    assert yaml.safe_load((directory / "benchmark.yaml").read_text())["require_shared_baseline"] is True
    assert "strongly recommended" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("resolved", [True, False], ids=["pinned-worker", "foreground-launcher"])
async def test_foreground_requires_baseline_before_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resolved: bool
) -> None:
    from benchmarks import run
    from benchmarks.config import load_experiment_config

    original = Path(__file__).resolve().parents[1] / "experiments/digbench-experimenter.yaml"
    payload = load_experiment_config(original).model_dump(mode="json")
    payload.update(require_shared_baseline=True, envs_from_host=["WORKFLOW_SECRET"], cache_dir=str(tmp_path / "cache"))
    contract = tmp_path / "required.yaml"
    contract.write_text(yaml.safe_dump(payload))
    monkeypatch.setenv("WORKFLOW_SECRET", "present")
    argv = ["--config", str(contract), "--output", str(tmp_path / "output")]
    if resolved:
        argv.extend(["--resolved-experimenter-checkout", str(tmp_path / "checkout")])
    with pytest.raises(ValueError, match="require_shared_baseline.*--reuse-baseline-from"):
        await run.run(run.parse_args(argv))
    assert not (tmp_path / "output").exists()
    assert not (tmp_path / "cache").exists()


def test_resume_empty_credentials_does_not_change_submission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WORKFLOW_SECRET", "present")
    run_id, directory = _submission(tmp_path, monkeypatch)
    before = {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    monkeypatch.setenv("WORKFLOW_SECRET", "")
    with pytest.raises(submissions.SubmissionError, match="WORKFLOW_SECRET"):
        submissions.resume(run_id)
    assert before == {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def test_record_submission_uses_snapshot_and_actual_attempt_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks import manage

    monkeypatch.setenv("WORKFLOW_SECRET", "present")
    run_id, directory = _submission(tmp_path, monkeypatch)
    saved = submissions._record(directory)
    saved["attempts"][-1].update(started_at="start", finished_at="finish", exit_code=7)
    submissions._write_record(directory, saved)
    exporter = Mock(return_value=[tmp_path / "record.json"])
    monkeypatch.setattr(manage.results, "record_artifact_root", exporter)
    monkeypatch.delenv("WORKFLOW_SECRET")
    assert manage.record(
        run_id,
        include_incomplete=True,
        include_trace_analysis=False,
        launcher="override",
        started_at="override",
        finished_at="override",
        exit_code=99,
    ) == [tmp_path / "record.json"]
    args, options = exporter.call_args
    assert args == (directory / "output",)
    assert options["config_path"] == directory / "benchmark.yaml"
    assert options["launcher"] == "experimenter benchmark"
    assert (options["started_at"], options["finished_at"], options["exit_code"]) == ("start", "finish", 7)
    assert options["include_incomplete"] is True
    assert options["include_trace_analysis"] is False
    (directory / "benchmark.yaml").write_text("tampered")
    exporter.reset_mock()
    with pytest.raises(submissions.SubmissionError, match="changed"):
        manage.record(run_id)
    exporter.assert_not_called()


@pytest.fixture
def prepared_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, SimpleNamespace, Mock, Mock]:
    from benchmarks import check

    root = tmp_path / "benchmark"
    agent = root / "agent"
    agent.mkdir(parents=True)
    for name in ("main.py", "pyproject.toml"):
        (agent / name).write_text("# supplied source\n")
    (root / "ETHOS.md").write_text("Improve the supplied agent.\n")
    tasks = root / "tasks"
    for name in ("task-z", "task-a", "task-test"):
        task = tasks / name
        (task / "environment").mkdir(parents=True)
        (task / "instruction.md").write_text("Do the task.\n")
        (task / "task.toml").write_text(
            '[environment.env]\nWORKFLOW_GAME = "fixture"\nWORKFLOW_SECRET = "${WORKFLOW_SECRET}"\n'
        )
        (task / "environment" / "Dockerfile").write_text("FROM alpine\n")
        (task / "environment" / "docker-compose.yaml").write_text(
            "services:\n  main:\n    environment:\n      - WORKFLOW_GAME=${WORKFLOW_GAME:?}\n      - WORKFLOW_SECRET=${WORKFLOW_SECRET:?}\n"
        )
    config_path = tmp_path / "contract.yaml"
    config_path.write_text("profile_name: fixture\n")
    profile = SimpleNamespace(
        tasks=SimpleNamespace(train=["task-z", "task-a"], validation=[], test=["task-test"], allow_task_overlap=False)
    )
    config = SimpleNamespace(
        benchmark_path=root,
        envs_from_host=["WORKFLOW_SECRET"],
        environment={},
        experimenter_sha="a" * 40,
        experimenter_repository=str(root),
        benchmark_name="fixture",
        profile_name="fixture",
        required_benchmark_images=[],
        baselines=[],
        profile=profile,
        baseline_only=True,
        validate_only=False,
        codex=None,
        model_refs=lambda: None,
    )
    monkeypatch.setenv("WORKFLOW_SECRET", "private-value")
    monkeypatch.setattr(check, "load_experiment_config", lambda _: config)
    monkeypatch.setattr(check.source, "verify_experimenter_checkout", Mock())
    monkeypatch.setattr(check.source, "load_contract_sources", lambda _: (SimpleNamespace(local_dataset=tasks), root))
    monkeypatch.setattr(check.runner, "validate_registry_links", lambda _: None)
    monkeypatch.setattr(check.runner, "select_benchmarks", lambda *_: [SimpleNamespace(id="fixture")])
    monkeypatch.setattr(check.runner, "validate_required_images", lambda *_: None)
    monkeypatch.setattr(
        check.runner,
        "select_baselines",
        lambda *_: [SimpleNamespace(source=SimpleNamespace(path="agent"), agent_spec_path="ETHOS.md")],
    )
    monkeypatch.setattr(check.shutil, "which", lambda name: f"/bin/{name}")
    docker = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(check.subprocess, "run", docker)
    gateway = Mock()
    monkeypatch.setattr(check.runner, "_validate_openshell_gateway", gateway)
    return config_path, config, docker, gateway


def _tree(root: Path) -> dict[str, bytes | None]:
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None) for p in root.rglob("*")}


@pytest.mark.asyncio
async def test_check_is_read_only_preserves_task_order_and_skips_baseline_gateway(
    prepared_contract: tuple[Path, SimpleNamespace, Mock, Mock], tmp_path: Path
) -> None:
    from benchmarks.check import check_contract

    path, config, docker, gateway = prepared_contract
    before = _tree(tmp_path)
    result = await check_contract(path)
    assert result["tasks"] == {"train": ["task-z", "task-a"], "validation": [], "test": ["task-test"]}
    assert result["status"] == "ready"
    assert _tree(tmp_path) == before
    docker.assert_called_once()
    gateway.assert_not_called()
    config.baseline_only = False
    await check_contract(path)
    gateway.assert_called_once()


@pytest.mark.asyncio
async def test_check_uses_selected_variants_specification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks import check

    path = prepare_benchmark_path(tmp_path / "repo")
    folder = path.parent
    alternate = folder / "baselines/langchain"
    alternate.parent.mkdir()
    (folder / "agent").rename(alternate)
    specification = (folder / "ETHOS.md").rename(alternate / "ETHOS.md")
    (folder / "baseline.yaml").write_text(
        yaml.safe_dump(
            {
                "variants": {
                    "example-langchain": {
                        "source_path": "baselines/langchain",
                        "agent_spec_path": "baselines/langchain/ETHOS.md",
                    }
                }
            }
        )
    )
    payload = yaml.safe_load(path.read_text())
    payload.update(baselines=["example-langchain"], baseline_only=True, environment={}, envs_from_host=["TEST_TOKEN"])
    payload["profile"].pop("optimizer")
    payload.pop("model_connections")
    path.write_text(yaml.safe_dump(payload))
    monkeypatch.setenv("TEST_TOKEN", "synthetic")
    monkeypatch.setenv("EXPERIMENTER_ENVIRONMENT_PREPARED", "1")
    monkeypatch.setattr(check.source, "verify_experimenter_checkout", Mock())
    monkeypatch.setattr(check.shutil, "which", lambda name: f"/bin/{name}")
    run = check.subprocess.run

    def external_command(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if command == ["/bin/docker", "info"]:
            return subprocess.CompletedProcess(command, 0)
        return run(command, **kwargs)

    monkeypatch.setattr(check.subprocess, "run", external_command)
    assert (await check.check_contract(path))["status"] == "ready"
    # A default specification must not conceal the selected variant's missing file.
    (folder / "ETHOS.md").write_text("An unrelated default specification.\n")
    specification.unlink()
    with pytest.raises(FileNotFoundError, match="baselines/langchain/ETHOS.md"):
        await check.check_contract(path)


@pytest.mark.asyncio
async def test_check_requires_credentials_declared_by_task_not_unrelated_host(
    prepared_contract: tuple[Path, SimpleNamespace, Mock, Mock], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks.check import check_contract

    path, config, docker, gateway = prepared_contract
    config.envs_from_host = []
    # Even a populated unrelated host variable is removed by contract isolation.
    monkeypatch.setenv("WORKFLOW_SECRET", "private-value")
    before = _tree(tmp_path)
    with pytest.raises(ValueError, match="WORKFLOW_SECRET") as error:
        await check_contract(path)
    assert "private-value" not in str(error.value)
    assert _tree(tmp_path) == before
    docker.assert_not_called()
    gateway.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["unknown-task", "missing-source", "docker"])
async def test_check_failures_are_read_only(
    prepared_contract: tuple[Path, SimpleNamespace, Mock, Mock], tmp_path: Path, failure: str
) -> None:
    from benchmarks.check import check_contract

    path, config, docker, _ = prepared_contract
    if failure == "unknown-task":
        config.profile.tasks.train.append("unknown")
        error = ValueError
    elif failure == "missing-source":
        (config.benchmark_path / "agent" / "main.py").unlink()
        error = FileNotFoundError
    else:
        docker.return_value.returncode = 1
        error = ValueError
    before = _tree(tmp_path)
    with pytest.raises(error):
        await check_contract(path)
    assert _tree(tmp_path) == before


@pytest.mark.asyncio
async def test_check_remote_contract_never_materializes(
    prepared_contract: tuple[Path, SimpleNamespace, Mock, Mock], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks import check

    path, config, _, _ = prepared_contract
    config.benchmark_path = None
    source = Mock()
    monkeypatch.setattr(check.source, "load_contract_sources", source)
    before = _tree(tmp_path)
    with pytest.raises(ValueError, match="prepared local"):
        await check.check_contract(path)
    source.assert_not_called()
    assert _tree(tmp_path) == before


def test_cli_forwards_environment_reuse_check_and_record_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import typer
    from typer.testing import CliRunner

    from benchmarks import commands

    app = typer.Typer()
    commands.register_commands(app)
    config = tmp_path / "contract.yaml"
    env_file = tmp_path / "credentials.env"
    reuse = tmp_path / "family"
    submit = Mock(return_value="exp_fixture")
    resume = Mock()
    record = Mock(return_value=[tmp_path / "record.json"])
    monkeypatch.setattr(commands.submission_store, "submit", submit)
    monkeypatch.setattr(commands.submission_store, "resume", resume)
    monkeypatch.setattr(commands.manage, "record", record)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "benchmark",
            "submit",
            "--config",
            str(config),
            "--env-file",
            str(env_file),
            "--reuse-baseline-from",
            str(reuse),
        ],
    )
    assert result.exit_code == 0, result.output
    submit.assert_called_once_with(
        config,
        env_file=env_file,
        reuse_baseline_from=reuse,
    )
    assert runner.invoke(app, ["benchmark", "resume", "exp_fixture", "--env-file", str(env_file)]).exit_code == 0
    resume.assert_called_once_with("exp_fixture", env_file=env_file)
    result = runner.invoke(
        app,
        [
            "benchmark",
            "record",
            "exp_fixture",
            "--results-dir",
            str(tmp_path),
            "--include-incomplete",
            "--skip-trace-analysis",
        ],
    )
    assert result.exit_code == 0, result.output
    record.assert_called_once_with(
        "exp_fixture",
        config_path=None,
        results_dir=tmp_path,
        include_incomplete=True,
        include_trace_analysis=False,
        launcher=None,
        started_at=None,
        finished_at=None,
        exit_code=None,
    )
    assert str(tmp_path / "record.json") in result.output


@pytest.mark.asyncio
async def test_check_docker_timeout_is_actionable_read_only_error(
    prepared_contract: tuple[Path, SimpleNamespace, Mock, Mock], tmp_path: Path
) -> None:
    import subprocess

    from benchmarks.check import check_contract

    path, _, docker, _ = prepared_contract
    docker.side_effect = subprocess.TimeoutExpired(["docker", "info"], 15, output="private-value")
    before = _tree(tmp_path)
    with pytest.raises(ValueError, match="Docker did not respond within 15 seconds") as error:
        await check_contract(path)
    assert "private-value" not in str(error.value)
    assert _tree(tmp_path) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["default", "rationalizer"])
async def test_check_model_configuration_error_precedes_runtime_probes(
    prepared_contract: tuple[Path, SimpleNamespace, Mock, Mock], tmp_path: Path, role: str
) -> None:
    from benchmarks.check import check_contract

    path, config, docker, gateway = prepared_contract
    default = Mock()
    default.validate.side_effect = ValueError("MODEL_KEY is required")
    valid = ModelConnection(model="default", endpoint="https://models.example/v1")
    config.model_refs = lambda: ConfiguredModelRefs(
        default=default if role == "default" else valid,
        overrides={"rationalizer": default} if role == "rationalizer" else {},
    )
    before = _tree(tmp_path)
    with pytest.raises(ValueError, match="MODEL_KEY"):
        await check_contract(path)
    assert _tree(tmp_path) == before
    docker.assert_not_called()
    gateway.assert_not_called()


@pytest.mark.asyncio
async def test_split_evaluation_empty_credential_precedes_source_and_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks import manage

    config_path = tmp_path / "contract.yaml"
    config_path.write_text("profile_name: fixture\n")
    (tmp_path / "index.json").write_text("{}")
    monkeypatch.setenv("WORKFLOW_SECRET", "")
    monkeypatch.setattr(
        manage.config, "load_experiment_config", lambda _: SimpleNamespace(envs_from_host=["WORKFLOW_SECRET"])
    )
    source = Mock()
    monkeypatch.setattr(manage.source, "load_contract_sources", source)
    before = _tree(tmp_path)
    with pytest.raises(ValueError, match="WORKFLOW_SECRET"):
        await manage.evaluate("baseline", split="test", experiment=str(tmp_path), config_path=config_path)
    source.assert_not_called()
    assert _tree(tmp_path) == before


def test_check_cli_forwards_dotenv_and_reports_failure_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import typer
    from typer.testing import CliRunner

    from benchmarks import commands

    app = typer.Typer()
    commands.register_commands(app)
    config = tmp_path / "contract.yaml"
    env_file = tmp_path / "credentials.env"
    observed: list[tuple[Path, Path | None]] = []

    async def check(path: Path, *, env_file: Path | None) -> dict[str, object]:
        observed.append((path, env_file))
        raise ValueError("Docker did not respond")

    monkeypatch.setattr(commands, "check_contract", check)
    result = CliRunner().invoke(app, ["benchmark", "check", "--config", str(config), "--env-file", str(env_file)])
    assert result.exit_code == 1
    assert observed == [(config, env_file)]
    assert "Docker did not respond" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("json_output", [False, True], ids=["human", "json"])
def test_check_cli_ready_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, json_output: bool) -> None:
    import json

    import typer
    from typer.testing import CliRunner

    from benchmarks import commands

    app = typer.Typer()
    commands.register_commands(app)
    config = tmp_path / "contract.yaml"
    env_file = tmp_path / "credentials.env"
    payload = {
        "benchmark": "terminal-bench-2-1",
        "profile": "nooa-subset",
        "status": "ready",
        "tasks": {"train": ["fix-git"], "validation": ["fix-git"], "test": ["polyglot-rust-c"]},
    }

    async def check(path: Path, *, env_file: Path | None) -> dict[str, object]:
        assert path == config
        assert env_file == tmp_path / "credentials.env"
        return payload

    monkeypatch.setattr(commands, "check_contract", check)
    args = ["benchmark", "check", "--config", str(config), "--env-file", str(env_file)]
    result = CliRunner().invoke(app, args + (["--json"] if json_output else ["--verbose"]))
    assert result.exit_code == 0, result.output
    if json_output:
        assert json.loads(result.stdout) == payload
        assert result.stderr == ""
    else:
        assert "Benchmark ready" in result.stdout
        assert "Selected tasks" in result.stdout
        for text in ("Train", "Validation", "Test", "fix-git", "polyglot-rust-c", "nooa-subset"):
            assert text in result.stdout
        assert "Train and validation share tasks" in result.stderr
        assert "Next:" not in result.output
        assert "" not in result.output


def test_check_cli_json_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    import typer
    from typer.testing import CliRunner

    from benchmarks import commands

    app = typer.Typer()
    commands.register_commands(app)

    async def check(path: Path, *, env_file: Path | None) -> dict[str, object]:
        raise ValueError("Docker did not respond")

    monkeypatch.setattr(commands, "check_contract", check)
    result = CliRunner().invoke(app, ["benchmark", "check", "--config", "contract.yaml", "--json"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert json.loads(result.stderr) == {"status": "error", "error": "Docker did not respond"}
