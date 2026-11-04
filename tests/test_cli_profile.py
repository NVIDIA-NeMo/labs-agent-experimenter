# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI profile-driven behavior for experiment."""

import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from cli_openshell import mock_openshell_launch
from typer.testing import CliRunner

from experimenter import cli, preflight
from experimenter.preflight import CheckResult, Probes

runner = CliRunner()


def quiet_probes() -> Probes:
    return Probes(
        run_cmd=lambda argv: (0, "ok"),
        http_ok=lambda url: True,
    )


def write_task_toml(profile_tree: Path) -> None:
    (profile_tree / "evals" / "task_template" / "task.toml").write_text('[task]\nname = "org/x__t"\n', encoding="utf-8")


@pytest.fixture(autouse=True)
def _quiet_preflight(monkeypatch):
    """Deterministic probes for every test; tests override with their own
    monkeypatch.setattr when they exercise specific probe behavior."""
    monkeypatch.setattr(cli, "_PREFLIGHT_PROBES", quiet_probes())
    monkeypatch.setattr(cli, "resolve_runtime_image_source", lambda: None)


@pytest.fixture()
def app():
    return cli.ExperimenterCLI().get_cli()


def write_harbor_wrapper(agent_dir: Path) -> None:
    (agent_dir / "harbor_wrapper.py").write_text("class WrappedAgent:\n    pass\n", encoding="utf-8")


@pytest.fixture()
def profile_tree(tmp_path: Path) -> Path:
    (tmp_path / "evals" / "task_template").mkdir(parents=True)
    for split in ("train", "val"):
        (tmp_path / "evals" / split / "task-1").mkdir(parents=True)
        (tmp_path / "evals" / split / "task-1" / "task.toml").write_text("", encoding="utf-8")
    write_harbor_wrapper(tmp_path)
    (tmp_path / "optimizer.yaml").write_text(
        "agent: flight-planner\ndatasets:\n  train: ./evals/train\n  validation: ./evals/val\n",
        encoding="utf-8",
    )
    return tmp_path


class RunRecorder:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] | None = None

    @property
    def call_kwargs(self) -> dict[str, Any]:
        assert self.kwargs is not None
        return self.kwargs

    async def __call__(self, **kwargs) -> str:
        self.kwargs = kwargs
        return "ok"


def test_experiment_dataset_profile(app, profile_tree: Path, monkeypatch) -> None:
    write_task_toml(profile_tree)
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    monkeypatch.setattr(cli, "_PREFLIGHT_PROBES", quiet_probes())
    monkeypatch.chdir(profile_tree)
    result = runner.invoke(app, ["run", "-o", str(profile_tree / "out")])
    assert result.exit_code == 0, result.output
    assert recorder.call_kwargs["train_dataset"].uri == str((profile_tree / "evals" / "train").resolve())
    assert recorder.call_kwargs["agent"] == str(profile_tree.resolve())


def test_experiment_explicit_profile_flag(app, profile_tree: Path, monkeypatch, tmp_path: Path) -> None:
    write_task_toml(profile_tree)
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    monkeypatch.setattr(cli, "_PREFLIGHT_PROBES", quiet_probes())
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    result = runner.invoke(
        app,
        [
            "run",
            "--profile",
            str(profile_tree / "optimizer.yaml"),
            "-o",
            str(elsewhere / "o"),
        ],
    )
    assert result.exit_code == 0, result.output


def test_experiment_no_profile_missing_flags_errors_with_skeleton(app, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["run", "-o", str(tmp_path / "o")])
    assert result.exit_code == 1
    assert "optimizer.yaml" in result.output
    assert "--train-dataset" in result.output


def test_experiment_all_flags_no_profile_still_works(app, tmp_path: Path, monkeypatch) -> None:
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    monkeypatch.setattr(cli, "_PREFLIGHT_PROBES", quiet_probes())
    for sub in ("agent", "t", "v"):
        (tmp_path / sub).mkdir()
    write_harbor_wrapper(tmp_path / "agent")
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        app,
        [
            "run",
            "--agent",
            str(tmp_path / "agent"),
            "--train-dataset",
            str(tmp_path / "t"),
            "--validation-dataset",
            str(tmp_path / "v"),
            "-o",
            str(tmp_path / "o"),
        ],
    )
    assert result.exit_code == 0, result.output


def test_profileless_experiment_blocks_missing_effective_agent_path(app, tmp_path: Path, monkeypatch) -> None:
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    for sub in ("train", "validation"):
        (tmp_path / sub).mkdir()
    missing_agent = tmp_path / "missing-agent"
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        app,
        [
            "run",
            "--agent",
            str(missing_agent),
            "--train-dataset",
            str(tmp_path / "train"),
            "--validation-dataset",
            str(tmp_path / "validation"),
            "-o",
            str(tmp_path / "out"),
        ],
    )

    assert result.exit_code == 1
    assert recorder.kwargs is None
    assert f"agent source dir missing: {missing_agent}" in result.output


def test_profileless_implicit_experiment_dirs_retry_collisions_and_stay_unique(
    app, tmp_path: Path, monkeypatch
) -> None:
    fixed_now = cli.datetime(2026, 7, 14, 12, 34, 56, tzinfo=cli.UTC)

    class FrozenDateTime:
        @staticmethod
        def now(*, tz):
            assert tz is cli.UTC
            return fixed_now

    collision_hex = "a" * 32
    first_hex = "b" * 32
    second_hex = "c" * 32
    generated_uuids = iter(
        [
            cli.uuid.UUID(hex=collision_hex),
            cli.uuid.UUID(hex=collision_hex),
            cli.uuid.UUID(hex=first_hex),
            cli.uuid.UUID(hex=first_hex),
            cli.uuid.UUID(hex=second_hex),
        ]
    )
    output_root = tmp_path / "tmp"
    colliding_dir = output_root / f"20260714-123456-{collision_hex}"
    colliding_dir.mkdir(parents=True)

    recorder = RunRecorder()
    monkeypatch.setattr(cli, "datetime", FrozenDateTime)
    monkeypatch.setattr(cli.uuid, "uuid4", lambda: next(generated_uuids))
    mock_openshell_launch(monkeypatch, recorder)
    for sub in ("agent", "t", "v"):
        (tmp_path / sub).mkdir()
    write_harbor_wrapper(tmp_path / "agent")
    monkeypatch.chdir(tmp_path)
    args = [
        "run",
        "--agent",
        str(tmp_path / "agent"),
        "--train-dataset",
        str(tmp_path / "t"),
        "--validation-dataset",
        str(tmp_path / "v"),
    ]

    first_result = runner.invoke(app, args)
    first_dir = Path(recorder.call_kwargs["experiment_dir"])
    second_result = runner.invoke(app, args)
    second_dir = Path(recorder.call_kwargs["experiment_dir"])

    expected_first = Path("tmp") / f"20260714-123456-{first_hex}"
    expected_second = Path("tmp") / f"20260714-123456-{second_hex}"
    assert first_result.exit_code == 0, first_result.output
    assert second_result.exit_code == 0, second_result.output
    assert first_dir == expected_first
    assert second_dir == expected_second
    assert first_dir != second_dir
    assert (tmp_path / first_dir).is_dir()
    assert (tmp_path / second_dir).is_dir()
    assert f"Experiment dir: {expected_first}" in first_result.output
    assert f"Experiment dir: {expected_second}" in second_result.output


def test_doctor_healthy_exits_zero(app, profile_tree: Path, monkeypatch) -> None:
    write_task_toml(profile_tree)
    monkeypatch.setattr(cli, "_PREFLIGHT_PROBES", quiet_probes())
    monkeypatch.chdir(profile_tree)
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert "PASS" in result.output


@pytest.mark.parametrize("status,exit_code", [("pass", 0), ("fail", 1)])
def test_doctor_opt_in_connectivity_affects_exit_status(
    app, profile_tree: Path, monkeypatch, status, exit_code
) -> None:
    write_task_toml(profile_tree)
    monkeypatch.chdir(profile_tree)
    probe = AsyncMock(
        return_value=[
            CheckResult(
                name="model-connectivity-default",
                group="models",
                status=status,
                severity="required",
                message="test request",
            )
        ]
    )
    monkeypatch.setattr(cli, "check_model_connectivity", probe)
    assert runner.invoke(app, ["doctor"]).exit_code == 0
    probe.assert_not_awaited()
    result = runner.invoke(app, ["doctor", "--check-model-connectivity"])
    assert result.exit_code == exit_code, result.output
    probe.assert_awaited_once()


def test_doctor_no_profile_exits_one_with_skeleton(app, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(cli, "_PREFLIGHT_PROBES", quiet_probes())
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "optimizer.yaml" in result.output


def test_doctor_invalid_utf8_profile_is_structured_without_traceback(
    app,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "optimizer.yaml").write_bytes(b"agent: \xff\n")
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "Profile\n  FAIL  Could not parse profile" in result.output
    assert "readable UTF-8 YAML" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    "fragment",
    ["pkg//agent", ":(top,glob)**", "../outside"],
    ids=["malformed", "pathspec", "traversal"],
)
def test_doctor_invalid_git_agent_path_is_structured_without_traceback(
    app,
    profile_tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    fragment: str,
) -> None:
    profile = profile_tree / "optimizer.yaml"
    profile.write_text(
        profile.read_text(encoding="utf-8") + f'agent_source: "https://host/g/repo.git#{fragment}"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(profile_tree)

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "FAIL  agent path must be a normalized relative POSIX path" in result.output
    assert fragment not in result.output
    assert "Traceback" not in result.output


def test_experiment_hard_fails_on_required_check(app, profile_tree: Path, monkeypatch) -> None:
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    monkeypatch.setattr(
        cli,
        "_PREFLIGHT_PROBES",
        Probes(
            run_cmd=lambda argv: (1, "docker down"),
            http_ok=lambda url: True,
        ),
    )
    monkeypatch.chdir(profile_tree)
    result = runner.invoke(app, ["run", "-o", str(profile_tree / "o")])
    assert result.exit_code == 1
    assert recorder.kwargs is None  # run never started
    assert "FAIL" in result.output


def test_experiment_advisory_warns_but_runs(app, profile_tree: Path, monkeypatch) -> None:
    write_task_toml(profile_tree)
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    monkeypatch.setattr(
        cli,
        "_PREFLIGHT_PROBES",
        Probes(
            run_cmd=lambda argv: (0, "ok"),
            http_ok=lambda url: False,  # platform unreachable → advisory
        ),
    )
    monkeypatch.chdir(profile_tree)
    result = runner.invoke(app, ["run", "-o", str(profile_tree / "o")])
    assert result.exit_code == 0, result.output
    assert recorder.kwargs is not None  # run proceeded


def test_discovered_profile_is_announced(app, profile_tree: Path, monkeypatch) -> None:
    write_task_toml(profile_tree)
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    monkeypatch.chdir(profile_tree)
    result = runner.invoke(app, ["run", "-o", str(profile_tree / "out")])
    assert result.exit_code == 0, result.output
    assert "Using profile:" in result.output
    assert "flight-planner" in result.output


@pytest.mark.parametrize("profile_body", ["agent: [\n", "agent: example\ndatasets: {}\n"])
def test_invalid_discovered_profile_blocks_explicit_run_inputs(app, profile_tree, monkeypatch, profile_body):
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    (profile_tree / "optimizer.yaml").write_text(profile_body, encoding="utf-8")
    monkeypatch.chdir(profile_tree)
    output = profile_tree / "out"
    result = runner.invoke(
        app,
        [
            "run",
            "--agent",
            str(profile_tree),
            "--train-dataset",
            "./evals/train",
            "--validation-dataset",
            "./evals/val",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 1
    assert "optimizer.yaml" in result.output
    assert recorder.kwargs is None
    assert not output.exists()


def test_explicit_profile_is_not_announced(app, profile_tree: Path, monkeypatch, tmp_path: Path) -> None:
    write_task_toml(profile_tree)
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    elsewhere = tmp_path / "elsewhere2"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    result = runner.invoke(
        app,
        [
            "run",
            "--profile",
            str(profile_tree / "optimizer.yaml"),
            "-o",
            str(elsewhere / "o"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Using profile:" not in result.output


def test_missing_models_reported_before_any_resolution(app, profile_tree: Path, monkeypatch) -> None:
    # Phase-1 ordering: the grouped model report must surface before resolution.
    write_task_toml(profile_tree)
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    monkeypatch.setattr(
        cli,
        "_PREFLIGHT_PROBES",
        Probes(run_cmd=lambda argv: (0, "ok"), http_ok=lambda url: True),
    )
    monkeypatch.setattr(
        preflight,
        "configured_model_refs",
        lambda: (_ for _ in ()).throw(ValueError("No default model is configured")),
    )
    monkeypatch.chdir(profile_tree)
    result = runner.invoke(app, ["run", "-o", str(profile_tree / "o")])
    assert result.exit_code == 1
    assert recorder.kwargs is None
    assert "No default model is configured" in result.output
    assert "EXPERIMENTER_DEFAULT_MODEL" in result.output


def test_empty_config_flag_is_an_error_not_silent_fallback(app, profile_tree: Path, monkeypatch) -> None:
    write_task_toml(profile_tree)
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    empty = profile_tree / "empty.yaml"
    empty.write_text("# comments only\n", encoding="utf-8")
    monkeypatch.chdir(profile_tree)
    result = runner.invoke(app, ["run", "--config", str(empty), "-o", str(profile_tree / "o")])
    assert result.exit_code == 1
    assert "is empty" in result.output
    assert recorder.kwargs is None


def test_profile_dir_env_file_is_loaded_for_experiment(app, profile_tree: Path, monkeypatch) -> None:
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    monkeypatch.delenv("EXPERIMENTER_TEST_DOTENV", raising=False)
    (profile_tree / ".env").write_text("EXPERIMENTER_TEST_DOTENV=from-env-file\n", encoding="utf-8")
    monkeypatch.chdir(profile_tree)

    try:
        result = runner.invoke(app, ["run", "-o", str(profile_tree / "out")])
        assert result.exit_code == 0, result.output
        assert "Loaded .env" in result.output
        assert os.environ["EXPERIMENTER_TEST_DOTENV"] == "from-env-file"
    finally:
        os.environ.pop("EXPERIMENTER_TEST_DOTENV", None)


def test_run_loads_repository_dotenv_before_profile_resolution(app, profile_tree: Path, monkeypatch) -> None:
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    (profile_tree / ".git").write_text("gitdir: /unused/worktree\n")
    (profile_tree / ".env").write_text("EXPERIMENTER_TEST_DOTENV=repository-value\n")
    nested = profile_tree / "nested"
    nested.mkdir()
    monkeypatch.chdir(nested)
    monkeypatch.setenv("EXPERIMENTER_TEST_DOTENV", "inherited-value")

    result = runner.invoke(app, ["run", "-o", str(profile_tree / "out")])

    assert result.exit_code == 0, result.output
    assert os.environ["EXPERIMENTER_TEST_DOTENV"] == "repository-value"


def test_default_experiment_dir_is_profile_scoped_and_announced(app, profile_tree: Path, monkeypatch) -> None:
    write_task_toml(profile_tree)
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    monkeypatch.chdir(profile_tree)
    result = runner.invoke(app, ["run"])
    assert result.exit_code == 0, result.output
    assert "Experiment dir:" in result.output
    experiment_dir = Path(recorder.call_kwargs["experiment_dir"])
    assert experiment_dir.is_relative_to(profile_tree / ".experimenter" / "experiments")


def test_openshell_resolves_runtime_source_before_creating_default_experiment_dir(
    app, profile_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_task_toml(profile_tree)
    events: list[str] = []
    source = object()
    experiment_dir = profile_tree / ".experimenter" / "experiments" / "run"

    def resolve_source() -> object:
        events.append("source")
        assert not experiment_dir.exists()
        return source

    def default_dir(_profile: object) -> Path:
        events.append("experiment-dir")
        experiment_dir.mkdir(parents=True)
        return experiment_dir

    async def prepare(*_args: object, **_kwargs: object) -> object:
        events.append("prepare")
        return object()

    def launch(*_args: object, **kwargs: object) -> cli.OpenShellLaunchResult:
        events.append("launch")
        assert kwargs["runtime_image_source"] is source
        return cli.OpenShellLaunchResult(output="ok", image="runtime:test", image_id="sha256:image")

    monkeypatch.setattr(cli, "resolve_runtime_image_source", resolve_source)
    monkeypatch.setattr(cli, "_default_experiment_dir", default_dir)
    monkeypatch.setattr(cli, "_OPEN_SHELL_PREPARER", prepare)
    monkeypatch.setattr(cli, "_OPEN_SHELL_LAUNCHER", launch)
    monkeypatch.chdir(profile_tree)

    result = runner.invoke(app, ["run"])

    assert result.exit_code == 0, result.output
    assert events == ["source", "experiment-dir", "prepare", "launch"]


def test_default_experiment_dir_retries_collision_and_reserves(app, profile_tree: Path, monkeypatch) -> None:
    fixed_now = cli.datetime(2026, 7, 14, 12, 34, 56, tzinfo=cli.UTC)

    class FrozenDateTime:
        @staticmethod
        def now(*, tz):
            assert tz is cli.UTC
            return fixed_now

    collision_hex = "a" * 32
    unique_hex = "b" * 32
    generated_uuids = iter(
        [
            cli.uuid.UUID(hex=collision_hex),
            cli.uuid.UUID(hex=collision_hex),
            cli.uuid.UUID(hex=unique_hex),
        ]
    )
    experiments_root = profile_tree / ".experimenter" / "experiments"
    colliding_dir = experiments_root / f"20260714-123456-{collision_hex}"
    colliding_dir.mkdir(parents=True)

    write_task_toml(profile_tree)
    recorder = RunRecorder()
    monkeypatch.setattr(cli, "datetime", FrozenDateTime)
    monkeypatch.setattr(cli.uuid, "uuid4", lambda: next(generated_uuids))
    mock_openshell_launch(monkeypatch, recorder)
    monkeypatch.chdir(profile_tree)

    result = runner.invoke(app, ["run"])

    expected = experiments_root / f"20260714-123456-{unique_hex}"
    assert result.exit_code == 0, result.output
    assert Path(recorder.call_kwargs["experiment_dir"]) == expected
    assert expected.is_dir()
    assert colliding_dir.is_dir()


def test_default_experiment_dir_is_not_reserved_before_required_preflight(app, profile_tree: Path, monkeypatch) -> None:
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    monkeypatch.setattr(
        cli,
        "_PREFLIGHT_PROBES",
        Probes(
            run_cmd=lambda argv: (1, "docker down"),
            http_ok=lambda url: True,
        ),
    )
    monkeypatch.chdir(profile_tree)

    result = runner.invoke(app, ["run"])

    assert result.exit_code == 1
    assert recorder.kwargs is None
    assert not (profile_tree / ".experimenter" / "experiments").exists()


def test_explicit_experiment_dir_still_wins(app, profile_tree: Path, monkeypatch) -> None:
    write_task_toml(profile_tree)
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    monkeypatch.chdir(profile_tree)
    result = runner.invoke(app, ["run", "-o", str(profile_tree / "custom")])
    assert result.exit_code == 0, result.output
    assert "Experiment dir:" not in result.output
    assert Path(recorder.call_kwargs["experiment_dir"]) == profile_tree / "custom"


def test_profileless_mode2_without_agent_stops_before_runner(app, tmp_path: Path, monkeypatch) -> None:
    recorder = RunRecorder()
    mock_openshell_launch(monkeypatch, recorder)
    for sub in ("train", "validation"):
        (tmp_path / sub).mkdir()
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        app,
        [
            "run",
            "--train-dataset",
            str(tmp_path / "train"),
            "--validation-dataset",
            str(tmp_path / "validation"),
            "-o",
            str(tmp_path / "out"),
        ],
    )

    assert result.exit_code == 1
    assert "--agent" in result.output
    assert recorder.kwargs is None


def test_doctor_validates_effective_ethos_readability(
    app,
    profile_tree: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_task_toml(profile_tree)
    ethos = profile_tree / "ETHOS.md"
    ethos.write_bytes(b"\xff")
    with (profile_tree / "optimizer.yaml").open("a", encoding="utf-8") as profile_file:
        profile_file.write("ethos: ./ETHOS.md\n")
    monkeypatch.chdir(profile_tree)

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "Could not read ethos" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    ("config_body", "expected"),
    [
        (None, "Could not read experiment_config"),
        ("storage: [\n", "Could not read experiment_config"),
        ("max_rounds: banana\n", "Invalid experiment config"),
    ],
    ids=["missing", "malformed-yaml", "invalid-value"],
)
def test_doctor_validates_full_effective_experiment_config(
    app,
    profile_tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_body: str | None,
    expected: str,
) -> None:
    write_task_toml(profile_tree)
    with (profile_tree / "optimizer.yaml").open("a", encoding="utf-8") as profile_file:
        profile_file.write("experiment_config: ./experiment.yaml\n")
    if config_body is not None:
        (profile_tree / "experiment.yaml").write_text(config_body, encoding="utf-8")
    monkeypatch.chdir(profile_tree)

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert expected in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("command", ["run", "doctor"])
def test_missing_evaluator_entrypoint_blocks_both_commands(
    app,
    profile_tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    """Doctor reports the same missing wrapper that stops a run, not a clean bill."""
    write_task_toml(profile_tree)
    (profile_tree / "harbor_wrapper.py").unlink()
    mock_openshell_launch(monkeypatch, RunRecorder())
    monkeypatch.chdir(profile_tree)
    args = [command]
    if command == "run":
        args += ["-o", str(profile_tree / "out")]

    result = runner.invoke(app, args)

    assert result.exit_code == 1
    assert "evaluator cannot import 'harbor_wrapper'" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("command", ["run", "doctor"])
def test_env_file_encoding_failure_is_clean_and_actionable(
    app,
    profile_tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    write_task_toml(profile_tree)
    (profile_tree / ".env").write_bytes(b"NMP_BASE_URL=\xff")
    monkeypatch.chdir(profile_tree)
    args = [command]
    if command == "run":
        args += ["-o", str(profile_tree / "out")]

    result = runner.invoke(app, args)

    assert result.exit_code == 1
    assert "Could not read environment file" in result.output
    assert "UTF-8" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("repository_file", [False, True])
def test_doctor_env_file_permission_failure_is_required_and_actionable(
    app,
    profile_tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    repository_file: bool,
) -> None:
    write_task_toml(profile_tree)
    env_file = profile_tree / ".env"
    env_file.write_text("EXPERIMENTER_DEFAULT_ENDPOINT=https://profile.example/v1\n", encoding="utf-8")
    selected_repository_file = env_file if repository_file else profile_tree / "missing-repository.env"
    monkeypatch.setattr(cli, "repository_env_path", lambda: selected_repository_file)
    original_read_text = Path.read_text

    def deny_env_file(path: Path, encoding: str | None = None, errors: str | None = None) -> str:
        if path == env_file:
            raise PermissionError("permission denied by test")
        return original_read_text(path, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", deny_env_file)
    monkeypatch.chdir(profile_tree)

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "Could not read environment file" in result.output
    assert "permission denied" in result.output
    assert "check that .env is readable utf-8 text" in result.output.casefold()
    assert "Traceback" not in result.output


@pytest.mark.parametrize("mode", ["local", "openshell"])
def test_cli_rejects_removed_execution_selector(app, mode: str) -> None:
    result = runner.invoke(app, ["run", "--execution-mode", mode])
    assert result.exit_code == 2
    assert "No such option" in result.output


def test_openshell_launch_failure_has_no_host_fallback(app, profile_tree: Path, monkeypatch) -> None:
    events: list[str] = []

    async def prepare(*_args, **_kwargs):
        events.append("prepare")
        return object()

    def launch(*_args, **_kwargs):
        events.append("launch")
        raise cli.OpenShellLaunchError("gateway unavailable")

    monkeypatch.setattr(cli, "_OPEN_SHELL_PREPARER", prepare)
    monkeypatch.setattr(cli, "_OPEN_SHELL_LAUNCHER", launch)
    monkeypatch.chdir(profile_tree)
    result = runner.invoke(app, ["run", "-o", str(profile_tree / "out")])
    assert result.exit_code == 1
    assert "gateway unavailable" in result.output
    assert events == ["prepare", "launch"]
