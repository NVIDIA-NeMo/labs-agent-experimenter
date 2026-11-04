# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import shutil
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

import experimenter.preflight as preflight
from experimenter.model_clients import ConfiguredModelClients
from experimenter.preflight import (
    CheckResult,
    Probes,
    _default_http_ok,
    _default_run_cmd,
    check_artifacts,
    check_datasets,
    check_environment,
    check_profile,
    required_failures,
)
from experimenter.profile import load_profile


@pytest.mark.asyncio
@pytest.mark.parametrize("shared", [False, True])
async def test_connectivity_checks_distinct_connections_and_closes_clients(monkeypatch, shared: bool) -> None:
    default = AsyncMock()
    fast = default if shared else AsyncMock()
    monkeypatch.setattr(
        preflight,
        "resolve_model_clients",
        AsyncMock(return_value=ConfiguredModelClients(default, overrides={"rationalizer": fast})),
    )
    results = await preflight.check_model_connectivity()
    assert [result.status for result in results] == ["pass", "pass"]
    default.acall.assert_awaited_once()
    default.aclose.assert_awaited_once()
    if not shared:
        fast.acall.assert_awaited_once()
        fast.aclose.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["denied", "timeout"])
async def test_connectivity_failure_is_required_redacted_and_closes_clients(monkeypatch, failure: str) -> None:
    default, fast = AsyncMock(), AsyncMock()
    if failure == "denied":
        error = httpx.HTTPStatusError(
            "secret-credential", request=httpx.Request("GET", "https://test"), response=httpx.Response(403)
        )
        default.acall.side_effect = error
    else:

        async def stalled(*args, **kwargs):
            await asyncio.sleep(10)

        default.acall.side_effect = stalled
    monkeypatch.setattr(
        preflight,
        "resolve_model_clients",
        AsyncMock(return_value=ConfiguredModelClients(default, overrides={"rationalizer": fast})),
    )
    results = await preflight.check_model_connectivity(timeout_seconds=0.01)
    assert [result.status for result in results] == ["fail", "pass"]
    assert len(required_failures(results)) == 1
    assert "secret-credential" not in str(results)
    assert "TimeoutError" in results[0].message if failure == "timeout" else "HTTPStatusError" in results[0].message
    default.aclose.assert_awaited_once()
    fast.aclose.assert_awaited_once()


def make_probes(*, cmd_ok: bool = True, http: bool = True) -> Probes:
    return Probes(
        run_cmd=lambda argv: (0, "ok") if cmd_ok else (1, "boom"),
        http_ok=lambda url: http,
    )


def write_task_dir(dataset_dir: Path, name: str = "task-1") -> Path:
    """Write the shape a dataset holds: a task directory with a task.toml."""
    task_dir = dataset_dir / name
    task_dir.mkdir(parents=True)
    (task_dir / "task.toml").write_text("", encoding="utf-8")
    return task_dir


def full_profile(tmp_path: Path, *, agent_source: str | None = None):
    (tmp_path / "harbor_wrapper.py").write_text("class WrappedAgent:\n    pass\n", encoding="utf-8")
    for sub in ("evals/train", "evals/val"):
        write_task_dir(tmp_path / sub)
    body = "agent: a\ndatasets:\n  train: ./evals/train\n  validation: ./evals/val\n"
    if agent_source is not None:
        body += f'agent_source: "{agent_source}"\n'
    (tmp_path / "optimizer.yaml").write_text(body, encoding="utf-8")
    return load_profile(tmp_path / "optimizer.yaml")


def test_preflight_results_use_shared_check_result() -> None:
    result = check_profile(None, None)[0]

    assert type(result) is CheckResult


def test_healthy_experiment_setup_all_pass(tmp_path: Path) -> None:
    probes = make_probes()
    profile = full_profile(tmp_path)
    results = (
        check_profile(profile, None)
        + check_environment(profile=profile, probes=probes)
        + check_artifacts(profile, probes=probes)
        + check_datasets(profile)
    )
    assert results and all(r.status == "pass" for r in results)
    assert required_failures(results) == []


def test_missing_profile_is_required_failure() -> None:
    results = check_profile(None, None)
    fails = required_failures(results)
    assert any(r.group == "profile" for r in fails)
    assert any("optimizer.yaml" in (r.hint or "") for r in fails)


def test_doctor_classifies_namespaced_refs_using_the_profile_registry(tmp_path: Path) -> None:
    profile = full_profile(tmp_path)
    profile.datasets.train = "org/train@1"
    profile.datasets.validation = "org/validation@2"
    profile.datasets.registry_url = "https://registry.example.com"

    results = check_datasets(profile)

    assert len(results) == 2
    assert all(result.status == "pass" and "registry ref" in result.message for result in results)


def test_docker_down_is_required_failure(tmp_path: Path) -> None:
    results = check_environment(
        profile=full_profile(tmp_path),
        probes=make_probes(cmd_ok=False),
    )
    assert any(r.severity == "required" and r.status == "fail" and "docker" in r.name for r in results)


def test_missing_agent_models_are_required(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        preflight,
        "configured_model_refs",
        lambda: (_ for _ in ()).throw(ValueError("No default model is configured")),
    )
    results = check_environment(
        profile=full_profile(tmp_path),
        probes=make_probes(),
    )
    models = next(r for r in results if r.name == "agent-models")
    assert models.status == "fail"
    assert models.severity == "required"
    assert "EXPERIMENTER_DEFAULT_MODEL" in (models.hint or "")


def test_git_source_probe_failure_is_advisory(tmp_path: Path) -> None:
    def remote_unreachable(argv: list[str]) -> tuple[int, str]:
        return (0, "git version 2") if argv == ["git", "--version"] else (1, "remote unavailable")

    results = check_artifacts(
        full_profile(tmp_path, agent_source="https://host/g/repo.git@main"),
        probes=Probes(run_cmd=remote_unreachable, http_ok=lambda url: True),
    )
    git = next(r for r in results if r.name == "agent-source-git")
    assert git.severity == "advisory"
    assert git.status == "warn"
    assert "clone" in (git.hint or "")
    assert required_failures(results) == []


def test_missing_git_is_required_for_git_source(tmp_path: Path) -> None:
    def missing_git(argv: list[str]) -> tuple[int, str]:
        if argv == ["git", "--version"]:
            return 127, "git not found"
        return 0, "ok"

    results = check_artifacts(
        full_profile(tmp_path, agent_source="https://host/g/repo.git@main"),
        probes=Probes(run_cmd=missing_git, http_ok=lambda url: True),
    )

    git = next(result for result in results if result.name == "git-installed")
    assert git.status == "fail"
    assert git.severity == "required"
    assert "install git" in (git.hint or "")


def test_local_agent_source_dir_stays_required(tmp_path: Path) -> None:
    results = check_artifacts(full_profile(tmp_path, agent_source="./no/such/dir"), probes=make_probes())
    src = next(r for r in results if r.name == "agent-source-dir")
    assert src.severity == "required"
    assert src.status == "fail"


def test_missing_evaluator_entrypoint_is_required_failure(tmp_path: Path) -> None:
    (tmp_path / "agent").mkdir()

    results = check_artifacts(full_profile(tmp_path, agent_source="./agent"), probes=make_probes())

    entrypoint = next(r for r in results if r.name == "agent-entrypoint")
    assert entrypoint.status == "fail"
    assert entrypoint.severity == "required"
    assert "harbor_wrapper.py" in (entrypoint.hint or "")
    assert "WrappedAgent" in (entrypoint.hint or "")


@pytest.mark.parametrize(
    ("import_path", "expected_status"),
    [
        ("pkg.wrapper:Agent", "pass"),
        ("pkg.missing:Agent", "fail"),
        ("pkg.wrapper", "fail"),
    ],
    ids=["configured", "configured-missing", "no-attribute"],
)
def test_configured_entrypoint_replaces_the_default(tmp_path: Path, import_path: str, expected_status: str) -> None:
    (tmp_path / "agent" / "pkg").mkdir(parents=True)
    (tmp_path / "agent" / "pkg" / "wrapper.py").write_text("class Agent:\n    pass\n", encoding="utf-8")

    results = check_artifacts(
        full_profile(tmp_path, agent_source="./agent"),
        probes=make_probes(),
        evaluator={"import_path": import_path},
    )

    entrypoint = next(r for r in results if r.name == "agent-entrypoint")
    assert entrypoint.status == expected_status


def test_git_agent_source_has_no_entrypoint_check(tmp_path: Path) -> None:
    results = check_artifacts(
        full_profile(tmp_path, agent_source="https://host/g/repo.git@main"),
        probes=make_probes(),
    )

    assert not any(r.name == "agent-entrypoint" for r in results)


@pytest.mark.parametrize(
    ("source", "expected_repo"),
    [
        ("https://host/g/repo.git@main#agents/x", "https://host/g/repo.git"),
        ("ssh://git@host/g/repo.git@v1", "ssh://git@host/g/repo.git"),
        ("https://token@host/g/repo.git", "https://token@host/g/repo.git"),
        ("git@host:g/repo.git", "git@host:g/repo.git"),
    ],
)
def test_git_repo_url_extraction(tmp_path: Path, source: str, expected_repo: str) -> None:
    calls: list[list[str]] = []

    def record(argv: list[str]) -> tuple[int, str]:
        calls.append(list(argv))
        return 0, "ok"

    results = check_artifacts(
        full_profile(tmp_path, agent_source=source),
        probes=Probes(run_cmd=record, http_ok=lambda url: True),
    )
    assert calls == [["git", "--version"], ["git", "ls-remote", expected_repo]]
    assert all(r.status == "pass" for r in results)


@pytest.mark.parametrize(
    "fragment",
    ["pkg//agent", ":(top,glob)**", "../outside", "pkg/.GiT/hooks"],
    ids=["malformed", "pathspec", "traversal", "git-component"],
)
def test_invalid_git_agent_path_is_required_failure_without_probes_or_echo(
    tmp_path: Path,
    fragment: str,
) -> None:
    calls: list[list[str]] = []

    def record(argv: list[str]) -> tuple[int, str]:
        calls.append(argv)
        return 0, "ok"

    results = check_artifacts(
        full_profile(tmp_path, agent_source=f"https://host/g/repo.git#{fragment}"),
        probes=Probes(run_cmd=record, http_ok=lambda _url: True),
    )

    failure = next(result for result in results if result.name == "agent-source-path")
    assert failure.status == "fail"
    assert failure.severity == "required"
    assert failure.message == "agent path must be a normalized relative POSIX path"
    assert fragment not in failure.message
    assert calls == []


def test_default_http_ok_never_raises_on_malformed_url() -> None:
    # "\x00" makes httpx raise InvalidURL (not an HTTPError) before any network I/O.
    assert _default_http_ok("http://\x00/models") is False


def test_default_run_cmd_timeout_suppresses_command_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    command = [
        "git",
        "ls-remote",
        "https://token-user:command-secret@github.com/org/repo.git?query-secret#fragment-secret",  # trufflehog:ignore
    ]

    def timeout(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202
        raise preflight.subprocess.TimeoutExpired(
            command + ["timeout-command-secret"],
            15,
            output="stdout-secret",
            stderr="stderr-secret",
        )

    monkeypatch.setattr(preflight.subprocess, "run", timeout)

    code, output = _default_run_cmd(command)

    assert (code, output) == (124, "")


def test_default_run_cmd_preserves_missing_executable_status(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202
        raise FileNotFoundError("git missing")

    monkeypatch.setattr(preflight.subprocess, "run", missing)

    assert _default_run_cmd(["git", "--version"]) == (127, "git missing")


def test_git_source_probe_timeout_uses_controlled_message(tmp_path: Path) -> None:
    source = "https://token-user:remote-secret@github.com/org/repo.git"  # trufflehog:ignore

    def run_cmd(argv: list[str]) -> tuple[int, str]:
        if argv == ["git", "--version"]:
            return 0, "git version"
        return 124, "child-output-secret"

    results = check_artifacts(
        full_profile(tmp_path, agent_source=source),
        probes=Probes(run_cmd=run_cmd, http_ok=lambda url: True),
    )

    failure = next(result for result in results if result.name == "agent-source-git")
    assert failure.message == "git ls-remote timed out for https://***@github.com/org/repo.git"


def test_preflight_git_failure_suppresses_child_output_and_sanitizes_remote(tmp_path: Path) -> None:
    secret_output = (
        "fatal: https://output-token:output-secret@github.com/org/repo.git"  # trufflehog:ignore
        "?output-query-secret#output-fragment-secret"
    )
    source = "ssh://deploy-token@github.com/org/repo.git"

    def run_cmd(argv: list[str]) -> tuple[int, str]:
        if argv == ["git", "--version"]:
            return 0, "git version"
        return 23, secret_output

    results = check_artifacts(
        full_profile(tmp_path, agent_source=source),
        probes=Probes(
            run_cmd=run_cmd,
            http_ok=lambda url: True,
        ),
    )

    failure = next(result for result in results if result.name == "agent-source-git")
    assert failure.message == "git ls-remote failed for ssh://***@github.com/org/repo.git (exit status 23)"


def test_bare_dataset_name_matching_local_directory_is_local_path(tmp_path: Path) -> None:
    profile = full_profile(tmp_path)
    write_task_dir(tmp_path / "mydata")
    (tmp_path / "optimizer.yaml").write_text(
        "agent: a\ndatasets:\n  train: mydata\n  validation: ./evals/val\n",
        encoding="utf-8",
    )
    profile = load_profile(tmp_path / "optimizer.yaml")
    results = check_datasets(profile)
    train = next(r for r in results if r.name == "dataset-train")
    assert train.status == "pass" and str(tmp_path / "mydata") in train.message


def test_doctor_rejects_local_dataset_file(tmp_path: Path) -> None:
    full_profile(tmp_path)
    dataset_file = tmp_path / "train.jsonl"
    dataset_file.write_text("{}\n", encoding="utf-8")
    (tmp_path / "optimizer.yaml").write_text(
        "agent: a\ndatasets:\n  train: ./train.jsonl\n  validation: ./evals/val\n",
        encoding="utf-8",
    )

    results = check_datasets(load_profile(tmp_path / "optimizer.yaml"))

    train = next(result for result in results if result.name == "dataset-train")
    assert train.status == "fail"
    assert "not a directory" in train.message


@pytest.mark.parametrize("dataset_is_a_task", [False, True], ids=["holds-nothing", "is-a-task-dir"])
def test_dataset_without_task_directories_is_required_failure(tmp_path: Path, dataset_is_a_task: bool) -> None:
    profile = full_profile(tmp_path)
    train = tmp_path / "evals" / "train"
    shutil.rmtree(train)
    train.mkdir()
    if dataset_is_a_task:
        (train / "task.toml").write_text("", encoding="utf-8")

    failure = next(r for r in required_failures(check_datasets(profile)) if r.name == "dataset-train")

    assert "holds no task directories" in failure.message
    assert str(train) in failure.message
    expected_hint = "itself a task directory" if dataset_is_a_task else "task.toml"
    assert expected_hint in (failure.hint or "")


def test_check_artifacts_has_no_dataset_results(tmp_path: Path) -> None:
    # Pins the review deletion: the experiment flow's resolved dataset URIs are
    # proven-existing by construction, so check_artifacts never validates
    # datasets — that lives only in check_datasets (doctor).
    results = check_artifacts(full_profile(tmp_path), probes=make_probes())
    assert not any(r.name.startswith("dataset-") for r in results)


def test_missing_model_hint_names_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        preflight,
        "configured_model_refs",
        lambda: (_ for _ in ()).throw(ValueError("No default model is configured")),
    )
    results = check_environment(
        profile=full_profile(tmp_path),
        probes=make_probes(),
    )
    models = next(r for r in results if r.name == "agent-models")
    assert models.hint == "configure EXPERIMENTER_DEFAULT_MODEL and EXPERIMENTER_DEFAULT_ENDPOINT"


@pytest.mark.asyncio
async def test_rationalizer_connectivity_failure_is_reported_and_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    default, rationalizer = AsyncMock(), AsyncMock()
    rationalizer.acall.side_effect = RuntimeError("private-provider-details")
    monkeypatch.setattr(
        preflight,
        "resolve_model_clients",
        AsyncMock(return_value=ConfiguredModelClients(default, overrides={"rationalizer": rationalizer})),
    )
    results = await preflight.check_model_connectivity()
    assert [(result.name, result.status) for result in results] == [
        ("model-connectivity-default", "pass"),
        ("model-connectivity-rationalizer", "fail"),
    ]
    assert "private-provider-details" not in str(results)
    default.acall.assert_awaited_once()
    default.aclose.assert_awaited_once()
    rationalizer.acall.assert_awaited_once()
    rationalizer.aclose.assert_awaited_once()
