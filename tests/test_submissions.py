# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lifecycle tests for background benchmark submissions."""

import hashlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import yaml

from benchmarks import submissions


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("cleanup_status", [130, 1])
def test_cancel_waits_for_runner_cleanup(configured: Path, tmp_path: Path, nested: bool, cleanup_status: int) -> None:
    """The real worker must not SIGKILL its runner during graceful cancellation."""
    run_id = "exp_" + "a" * 32
    directory = submissions._directory(run_id)
    directory.mkdir(parents=True)
    runner = tmp_path / "runner"
    runner.write_text(
        f"#!{sys.executable}\n"
        "import os, signal, sys, time\n"
        "from pathlib import Path\n"
        f"root = Path({str(directory)!r})\n"
        "def stop(*args):\n"
        "    (root / 'cleaning').touch()\n"
        "    time.sleep(0.3)\n"
        "    (root / 'cleaned').touch()\n"
        f"    sys.exit({cleanup_status})\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "(root / 'ready').write_text(str(os.getpid()))\n"
        "while True: time.sleep(1)\n"
    )
    runner.chmod(0o755)
    executable = runner
    if nested:
        executable = tmp_path / "proxy"
        executable.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "from experimenter.processes import run_process\n"
            f"status, _ = run_process([{str(runner)!r}, *sys.argv[1:]])\n"
            "raise SystemExit(status)\n"
        )
        executable.chmod(0o755)
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "from benchmarks import submissions\n"
        f"root = Path({str(directory)!r})\n"
        "submissions._write_record(root, {'pid': os.getpid(), 'state': 'running', "
        "'attempts': [{'number': 1, 'pid': os.getpid(), 'log': 'attempt-1.log'}]})\n"
        "submissions.load_experiment_config = lambda _: SimpleNamespace("
        "environment={}, envs_from_host=[], baseline_only=True, validate_only=False)\n"
        f"submissions.sys.executable = {str(executable)!r}\n"
        "raise SystemExit(submissions._worker(root, submissions._lock(root), 1))\n"
    )
    with (tmp_path / "worker.log").open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, str(worker)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + 15
            while not (directory / "ready").exists():
                assert process.poll() is None, (tmp_path / "worker.log").read_text()
                assert time.monotonic() < deadline, "runner did not start"
                time.sleep(0.01)
            submissions.cancel(run_id)
            deadline = time.monotonic() + 5
            while not (directory / "cleaning").exists():
                assert process.poll() is None
                assert time.monotonic() < deadline
                time.sleep(0.01)
            submissions.cancel(run_id)
            assert process.wait(timeout=10) == cleanup_status
            assert (directory / "cleaned").exists(), "worker killed the runner before cleanup finished"
            record = submissions._record(directory)
            assert record["state"] == ("cancelled" if cleanup_status == 130 else "failed")
            if cleanup_status == 1:
                assert "during cancellation" in record["error"]
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            runner_pid = int((directory / "ready").read_text()) if (directory / "ready").exists() else None
            if runner_pid is not None:
                try:
                    os.kill(runner_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.fixture
def configured(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("EXPERIMENTER_EXPERIMENTS_DIR", raising=False)
    monkeypatch.delenv("EXPERIMENTER_BENCHMARK_CACHE_DIR", raising=False)
    root = tmp_path / "experiments"
    cache = tmp_path / "cache"
    assert submissions.configure(root, cache) == (root, cache)
    return root


def test_output_root_uses_per_user_config_and_environment_override(
    configured: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert submissions.output_root() == configured
    override = tmp_path / "other"
    monkeypatch.setenv("EXPERIMENTER_EXPERIMENTS_DIR", str(override))
    assert submissions.output_root() == override


def test_cache_root_uses_per_user_config_and_environment_override(
    configured: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    del configured
    assert submissions.cache_root() == tmp_path / "cache"
    override = tmp_path / "other-cache"
    monkeypatch.setenv("EXPERIMENTER_BENCHMARK_CACHE_DIR", str(override))
    assert submissions.cache_root() == override


def test_settings_use_experimenter_xdg_paths_without_legacy_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from benchmarks import settings

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("EXPERIMENTER_EXPERIMENTS_DIR", raising=False)
    monkeypatch.delenv("EXPERIMENTER_BENCHMARK_CACHE_DIR", raising=False)
    monkeypatch.setenv("NEMO_EXPERIMENTS_DIR", str(tmp_path / "old-output"))
    legacy_config = tmp_path / "config/nmp/experimenter.yaml"
    legacy_config.parent.mkdir(parents=True)
    legacy_config.write_text("output_root: /old/output\ncache_root: /old/cache\n", encoding="utf-8")

    assert settings.config_path() == tmp_path / "config/experimenter/settings.yaml"
    assert settings.output_root() == tmp_path / "data/experimenter/experiments"
    assert settings.cache_root() == tmp_path / "cache/experimenter/benchmarks"
    assert legacy_config.is_file()


def test_configure_rejects_cache_nested_in_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    with pytest.raises(submissions.SubmissionError, match="must not overlap"):
        submissions.configure(tmp_path / "runs", tmp_path / "runs" / "cache")
    with pytest.raises(submissions.SubmissionError, match="must not overlap"):
        submissions.configure(tmp_path / "cache" / "runs", tmp_path / "cache")


def _submit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[str, Path, list[list[str]]]:
    source = tmp_path / "benchmark.yaml"
    source.write_text("profile_name: fixture\n", encoding="utf-8")
    monkeypatch.setattr(
        submissions,
        "load_experiment_config",
        lambda _: SimpleNamespace(
            profile_name="fixture",
            cache_dir=tmp_path / "cache",
            envs_from_host=["PATH"],
            environment={},
            baseline_only=True,
            validate_only=False,
        ),
    )
    commands: list[list[str]] = []

    def launch(command: list[str], **_: object) -> SimpleNamespace:
        commands.append(command)
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(submissions.subprocess, "Popen", launch)
    run_id = submissions.submit(source)
    return run_id, submissions._directory(run_id), commands


def test_full_submission_preserves_credential_references_without_copying_secrets(
    configured: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MODEL_TOKEN", "private-test-value")
    source = tmp_path / "direct.yaml"
    environment = {"EXPERIMENTER_DEFAULT_API_KEY_ENV": "MODEL_TOKEN"}
    source.write_text(yaml.safe_dump({"profile_name": "direct", "environment": environment}))
    monkeypatch.setattr(
        submissions,
        "load_experiment_config",
        lambda _: SimpleNamespace(
            profile_name="direct",
            cache_dir=tmp_path / "cache",
            envs_from_host=["MODEL_TOKEN"],
            environment=environment,
            baseline_only=False,
            require_shared_baseline=False,
            validate_only=False,
        ),
    )
    monkeypatch.setattr(submissions.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(pid=12345))
    run_id = submissions.submit(source)
    directory = submissions._directory(run_id)
    snapshot = (directory / "benchmark.yaml").read_text()
    assert yaml.safe_load(snapshot)["environment"] == environment
    assert "private-test-value" not in snapshot
    assert submissions._record(directory)["state"] == "running"


def test_submit_snapshots_config_and_resume_reuses_directory(
    configured: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_id, directory, commands = _submit(monkeypatch, tmp_path)
    snapshot = directory / "benchmark.yaml"
    assert yaml.safe_load(snapshot.read_text())["cache_dir"] == str(tmp_path / "cache")
    first = submissions._record(directory)
    assert first["config_sha256"] == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert first["state"] == "running"
    assert len(commands) == 1

    (directory / "remove-sandbox.requested").touch()
    submissions.resume(run_id)
    assert not (directory / "remove-sandbox.requested").exists()
    second = submissions._record(directory)
    assert len(second["attempts"]) == 2
    assert commands[0][4] == commands[1][4] == str(directory)
    assert (directory / "output").parent == directory


def test_submit_requires_complete_shared_evidence_before_creating_run(configured: Path, tmp_path: Path) -> None:
    repository = Path(__file__).resolve().parents[1]
    payload = yaml.safe_load((repository / "experiments/blog/gaia2-langchain-codex.yaml").read_text())
    payload.update(
        benchmark_path=str(repository / "benchmarks/gaia2"), environment={}, envs_from_host=["PATH"], allowed_hosts=[]
    )
    payload["coding_agent"]["inference_base_url"] = "https://inference.example.test/v1"
    source = tmp_path / "benchmark.yaml"
    source.write_text(yaml.safe_dump(payload))
    assert payload["require_shared_baseline"] is True
    with pytest.raises(submissions.SubmissionError, match="Completed reusable baseline is missing"):
        submissions.submit(source, reuse_baseline_from=tmp_path / "incomplete-baseline")
    assert not list((configured / "experimenter/submissions").glob("exp_*"))


def test_resume_refuses_active_or_changed_or_completed(
    configured: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_id, directory, _ = _submit(monkeypatch, tmp_path)
    lock_fd = submissions._lock(directory)
    try:
        with pytest.raises(submissions.SubmissionError, match="active worker"):
            submissions.resume(run_id)
    finally:
        os.close(lock_fd)
    snapshot = directory / "benchmark.yaml"
    snapshot.write_text("changed: true\n", encoding="utf-8")
    with pytest.raises(submissions.SubmissionError, match="changed"):
        submissions.resume(run_id)
    record = submissions._record(directory)
    record["state"] = "completed"
    submissions._write_record(directory, record)
    with pytest.raises(submissions.SubmissionError, match="completed"):
        submissions.resume(run_id)


def test_worker_records_success_failure_and_cancel(
    configured: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_id, directory, _ = _submit(monkeypatch, tmp_path)
    record = submissions._record(directory)
    record["pid"] = os.getpid()
    submissions._write_record(directory, record)
    observed: list[list[str]] = []
    environments: list[dict[str, str]] = []

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        observed.append(command)
        environments.append(cast(dict[str, str], kwargs["env"]))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(
        submissions, "run_process", lambda command, **kwargs: (run(command, **kwargs).returncode, False)
    )
    lock_fd = submissions._lock(directory)
    assert submissions._worker(directory, lock_fd, 1) == 1
    assert submissions._record(directory)["state"] == "failed"
    assert environments[0]["EXPERIMENTER_OUTPUT_SYNC_INTERVAL"] == "60"
    assert observed[0][-4:] == ["--config", str(directory / "benchmark.yaml"), "--output", str(directory / "output")]

    record = submissions._record(directory)
    record["state"] = "running"
    record["pid"] = os.getpid()
    record["attempts"].append({"number": 2, "log": "attempt-2.log", "pid": os.getpid()})
    submissions._write_record(directory, record)
    (directory / "cancel.requested").touch()
    lock_fd = submissions._lock(directory)
    assert submissions._worker(directory, lock_fd, 2) == 130
    assert submissions._record(directory)["state"] == "cancelled"


def test_worker_removes_requested_openshell_sandbox_outside_pinned_runner(
    configured: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("EXPERIMENTER_SANDBOX_NAME", raising=False)
    run_id, directory, _ = _submit(monkeypatch, tmp_path)
    record = submissions._record(directory)
    record["pid"] = os.getpid()
    submissions._write_record(directory, record)
    monkeypatch.setattr(
        submissions,
        "load_experiment_config",
        lambda _: SimpleNamespace(environment={}, envs_from_host=[], baseline_only=False, validate_only=False),
    )
    calls: list[tuple[list[str], dict[str, object]]] = []

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append((command, kwargs))
        if len(calls) == 1:
            (directory / "remove-sandbox.requested").touch()
            (directory / "cancel.requested").touch()
            return SimpleNamespace(returncode=130)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(submissions.subprocess, "run", run)
    monkeypatch.setattr(submissions, "run_process", lambda command, **kwargs: (run(command, **kwargs).returncode, True))
    lock_fd = submissions._lock(directory)
    assert submissions._worker(directory, lock_fd, 1) == 130
    assert submissions._record(directory)["state"] == "cancelled"
    environment = calls[0][1]["env"]
    assert isinstance(environment, dict)
    sandbox_name = cast(dict[str, str], environment)["EXPERIMENTER_SANDBOX_NAME"]
    assert sandbox_name == "exp-" + hashlib.sha256(f"{directory.name}:1".encode()).hexdigest()[:14]
    assert calls[1][0] == ["openshell", "sandbox", "delete", sandbox_name]


def test_worker_reuses_host_sandbox_name_across_openshell_attempts(
    configured: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, directory, _ = _submit(monkeypatch, tmp_path)
    monkeypatch.setattr(
        submissions,
        "load_experiment_config",
        lambda _: SimpleNamespace(environment={}, envs_from_host=[], baseline_only=False, validate_only=False),
    )
    monkeypatch.setenv("EXPERIMENTER_SANDBOX_NAME", "exp-original")
    sandbox_names: list[str] = []

    def run(_command: list[str], **kwargs: object) -> SimpleNamespace:
        environment = cast(dict[str, str], kwargs["env"])
        sandbox_names.append(environment["EXPERIMENTER_SANDBOX_NAME"])
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(
        submissions, "run_process", lambda command, **kwargs: (run(command, **kwargs).returncode, False)
    )
    for attempt in (1, 2):
        record = submissions._record(directory)
        record["pid"] = os.getpid()
        if attempt == 2:
            record["attempts"].append({"number": 2, "log": "attempt-2.log", "pid": os.getpid()})
        submissions._write_record(directory, record)
        lock_fd = submissions._lock(directory)
        assert submissions._worker(directory, lock_fd, attempt) == 1

    assert sandbox_names == ["exp-original", "exp-original"]


def test_cancel_signals_only_active_run(configured: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    run_id, directory, _ = _submit(monkeypatch, tmp_path)
    with pytest.raises(submissions.SubmissionError, match="no active worker"):
        submissions.cancel(run_id)
    called: list[tuple[int, int]] = []
    monkeypatch.setattr(submissions.os, "killpg", lambda pid, sig: called.append((pid, sig)))
    lock_fd = submissions._lock(directory)
    try:
        submissions.cancel(run_id)
        assert called == [(12345, submissions.signal.SIGTERM)]
        assert (directory / "cancel.requested").exists()
        assert not (directory / "remove-sandbox.requested").exists()
        submissions.cancel(run_id, remove_sandbox=True)
        assert (directory / "remove-sandbox.requested").exists()
    finally:
        os.close(lock_fd)


def test_invalid_run_id_cannot_escape_root(configured: Path) -> None:
    with pytest.raises(submissions.SubmissionError, match="Invalid run ID"):
        submissions.resume("../other")


def test_cli_exposes_benchmark_namespace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from experimenter.cli import ExperimenterCLI

    source = tmp_path / "benchmark.yaml"
    source.write_text("profile_name: fixture\n", encoding="utf-8")
    monkeypatch.setattr(submissions, "submit", lambda path, **_: "exp_fixture" if path == source else "wrong")
    cli = ExperimenterCLI().get_cli()
    runner = CliRunner()
    configured: list[tuple[Path, Path]] = []
    monkeypatch.setattr(
        submissions,
        "configure",
        lambda output, cache: configured.append((output, cache)) or (output, cache),
    )
    output_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    result = runner.invoke(
        cli,
        [
            "benchmark",
            "configure",
            "--output-root",
            str(output_root),
            "--cache-root",
            str(cache_root),
        ],
    )
    assert result.exit_code == 0, result.output
    assert configured == [(output_root, cache_root)]
    assert "Output root" in result.output
    assert "Cache root" in result.output
    compact = "".join(result.output.split())
    assert str(output_root) in compact
    assert str(cache_root) in compact

    result = runner.invoke(cli, ["benchmark", "submit", "--config", str(source)])
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0] == "exp_fixture"
    assert result.output == "exp_fixture\n"
    assert "Next:" not in result.output
    cancelled: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        submissions, "cancel", lambda run_id, *, remove_sandbox=False: cancelled.append((run_id, remove_sandbox))
    )
    result = runner.invoke(cli, ["benchmark", "cancel", "exp_fixture", "--remove-sandbox"])
    assert result.exit_code == 0, result.output
    assert cancelled == [("exp_fixture", True)]


def test_benchmark_entrypoint_routes_legacy_run_and_submission(monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks import manage

    called: list[str] = []
    monkeypatch.setattr(
        submissions,
        "configure",
        lambda output, cache: called.append("configure") or (output, cache),
    )
    assert manage.main(["configure", "--output-root", "runs", "--cache-root", "cache"]) == 0
    assert called == ["configure"]

    monkeypatch.setattr(submissions, "submit", lambda _, **__: called.append("submit") or "exp_fixture")
    assert manage.main(["submit", "--config", "benchmark.yaml"]) == 0
    assert called == ["configure", "submit"]

    monkeypatch.setattr(manage.benchmark_run, "parse_args", lambda _: "parsed")

    async def run(parsed: str) -> int:
        assert parsed == "parsed"
        called.append("run")
        return 0

    monkeypatch.setattr(manage.benchmark_run, "run", run)
    assert manage.main(["--config", "benchmark.yaml", "--output", "output"]) == 0
    assert called == ["configure", "submit", "run"]


def test_benchmark_entrypoint_preserves_command_failure(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from benchmarks import manage

    def fail(_: str, **__: object) -> None:
        raise submissions.SubmissionError("Invalid run ID")

    monkeypatch.setattr(submissions, "resume", fail)
    assert manage.main(["resume", "invalid"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_checked_in_benchmark_contracts_do_not_own_cache_locations() -> None:
    plugin = Path(__file__).resolve().parents[1]
    paths = sorted((plugin / "experiments").glob("*.yaml"))
    assert paths, "expected public benchmark contracts"
    for config in paths:
        assert "cache_dir" not in yaml.safe_load(config.read_text(encoding="utf-8")), config.name


@pytest.mark.parametrize("baseline_only,validate_only", [(True, False), (False, True)])
def test_scoring_worker_does_not_create_or_remove_sandbox(
    configured: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    baseline_only: bool,
    validate_only: bool,
) -> None:
    _, directory, _ = _submit(monkeypatch, tmp_path)
    record = submissions._record(directory)
    record["pid"] = os.getpid()
    submissions._write_record(directory, record)
    monkeypatch.delenv("EXPERIMENTER_SANDBOX_NAME", raising=False)
    monkeypatch.setattr(
        submissions,
        "load_experiment_config",
        lambda _: SimpleNamespace(
            environment={}, envs_from_host=[], baseline_only=baseline_only, validate_only=validate_only
        ),
    )
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append(command)
        assert "EXPERIMENTER_SANDBOX_NAME" not in kwargs["env"]
        (directory / "remove-sandbox.requested").touch()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        submissions, "run_process", lambda command, **kwargs: (run(command, **kwargs).returncode, False)
    )
    lock_fd = submissions._lock(directory)
    assert submissions._worker(directory, lock_fd, 1) == 0
    assert len(calls) == 1
