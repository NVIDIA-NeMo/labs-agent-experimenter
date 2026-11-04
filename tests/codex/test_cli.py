# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`experimenter codex` prepares, reports on and finalizes a run from the user's profile."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from experimenter.cli import ExperimenterCLI
from experimenter.codex import harness
from experimenter.codex import prepare as prepare_module


def _task(path: Path, name: str) -> None:
    task = path / name
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text(f'[task]\nname = "fixture/{name}"\n[environment]\ntype = "docker"\n[verifier]\n')
    (task / "instruction.md").write_text("trusted\n")
    (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    (task / "tests" / "test.sh").write_text("#!/bin/sh\n")


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "main.py").write_text("print('agent')\n")
    (agent / "ETHOS.md").write_text("# Ethos\n")
    _task(agent / "datasets" / "train", "t1")
    _task(agent / "datasets" / "validation", "v1")
    (agent / "optimizer.yaml").write_text(
        "agent: fixture\n"
        "datasets:\n  train: ./datasets/train\n  validation: ./datasets/validation\n"
        "experiment_config:\n  max_rounds: 2\n  outcome_evaluator_config:\n    n_attempts: 1\n"
        "codex:\n  agent_env_from_host: [FIXTURE_KEY]\n"
    )
    (agent / ".env").write_text("FIXTURE_KEY=from-dotenv\n")
    monkeypatch.chdir(agent)
    monkeypatch.delenv("FIXTURE_KEY", raising=False)
    monkeypatch.setattr(prepare_module, "install_tools", lambda layout: None)
    monkeypatch.setattr(prepare_module, "warm_uv_cache", lambda layout, project: None)
    return agent / "optimizer.yaml"


def test_prepare_status_and_finalize_a_run(profile: Path, tmp_path: Path) -> None:
    app = ExperimenterCLI().get_cli()
    runner = CliRunner()
    run = tmp_path / "run"

    prepared = runner.invoke(app, ["codex", "prepare", "--profile", str(profile), "--run-dir", str(run)])

    assert prepared.exit_code == 0, prepared.output
    assert "experimenter codex serve --run-dir" in prepared.output and "$experimenter-codex" in prepared.output
    assert json.loads((run / "evaluator" / "agent-secrets.json").read_text()) == {"FIXTURE_KEY": "from-dotenv"}
    assert "`max_rounds`: 2." in (run / "input" / "loop-inputs.md").read_text()

    status = runner.invoke(app, ["codex", "status", "--run-dir", str(run), "--json"])
    assert status.exit_code == 0, status.output
    report = json.loads(status.output)["data"]
    assert (report["loop_status"], report["evaluations_used"], report["pending"]) == ("not started", 0, [])
    assert "nothing answers" in report["harness"]

    printed = runner.invoke(app, ["codex", "start", "--run-dir", str(run), "--print"])
    assert printed.exit_code == 0 and "env -i" in printed.output and "FIXTURE_KEY" not in printed.output

    finalized = runner.invoke(app, ["codex", "finalize", "--run-dir", str(run)])
    assert finalized.exit_code == 0, finalized.output
    assert "agent-0" in finalized.output


def test_prepare_reads_the_run_config_flag_as_experimenter_run_does(profile: Path, tmp_path: Path) -> None:
    app = ExperimenterCLI().get_cli()
    runner = CliRunner()
    override = tmp_path / "short.yaml"
    override.write_text("max_rounds: 1\nmax_proposals: 1\n")

    prepared = runner.invoke(
        app,
        ["codex", "prepare", "--profile", str(profile), "--config", str(override), "--run-dir", str(tmp_path / "a")],
    )
    assert prepared.exit_code == 0, prepared.output
    assert "`max_rounds`: 1. " in (tmp_path / "a" / "input" / "loop-inputs.md").read_text()

    override.write_text("max_rounds: 2\nterminator: other\n")
    refused = runner.invoke(
        app,
        ["codex", "prepare", "--profile", str(profile), "--config", str(override), "--run-dir", str(tmp_path / "b")],
    )
    assert refused.exit_code == 1 and "terminator 'other'" in refused.output


def test_a_codex_config_file_replaces_the_profiles_codex_section(profile: Path, tmp_path: Path) -> None:
    app = ExperimenterCLI().get_cli()
    settings = tmp_path / "settings.yaml"
    settings.write_text("max_evaluations: 7\n")
    run = tmp_path / "run"

    prepared = CliRunner().invoke(
        app, ["codex", "prepare", "--profile", str(profile), "--codex-config", str(settings), "--run-dir", str(run)]
    )

    assert prepared.exit_code == 0, prepared.output
    config = json.loads((run / "prepared.json").read_text())["config"]
    assert (config["max_evaluations"], config["agent_env_from_host"]) == (7, [])


def test_prepare_refuses_a_codex_yaml_left_beside_the_profile(profile: Path, tmp_path: Path) -> None:
    (profile.parent / "codex.yaml").write_text("max_evaluations: 7\n")

    refused = CliRunner().invoke(
        ExperimenterCLI().get_cli(),
        ["codex", "prepare", "--profile", str(profile), "--run-dir", str(tmp_path / "run")],
    )

    assert refused.exit_code == 1 and "no longer read" in refused.output and "codex:" in refused.output
    assert not (tmp_path / "run").exists()


def test_serve_loads_the_profiles_env_for_the_agents_trials(
    profile: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = ExperimenterCLI().get_cli()
    run = tmp_path / "run"
    assert (
        CliRunner().invoke(app, ["codex", "prepare", "--profile", str(profile), "--run-dir", str(run)]).exit_code == 0
    )
    monkeypatch.delenv("FIXTURE_KEY", raising=False)
    seen: list[str | None] = []

    async def serve(config: object, listener: object) -> None:
        seen.append(os.environ.get("FIXTURE_KEY"))

    monkeypatch.setattr(harness, "serve", serve)
    monkeypatch.setattr(harness, "sweep_leftover_shells", lambda roots: [])
    monkeypatch.setattr(harness, "LOG_FILE", None)

    served = CliRunner().invoke(app, ["codex", "serve", "--run-dir", str(run)])

    assert served.exit_code == 0, served.output
    assert seen == ["from-dotenv"]

    # A run prepared without a profile (a benchmark's) keeps the environment its driver gave it.
    prepared = json.loads((run / "prepared.json").read_text())
    (run / "prepared.json").write_text(json.dumps({**prepared, "profile": None}))
    monkeypatch.delenv("FIXTURE_KEY", raising=False)
    assert CliRunner().invoke(app, ["codex", "serve", "--run-dir", str(run)]).exit_code == 0
    assert seen == ["from-dotenv", None]


def test_commands_refuse_a_directory_prepare_did_not_make(tmp_path: Path) -> None:
    result = CliRunner().invoke(ExperimenterCLI().get_cli(), ["codex", "status", "--run-dir", str(tmp_path)])

    assert result.exit_code == 1 and "not a prepared run" in result.output
