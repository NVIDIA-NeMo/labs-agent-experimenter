# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the smoke-test command runner."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from experimenter_smoke_test_types import SandboxRunner


def test_local_runner_inherits_environment_and_applies_overrides(
    monkeypatch: pytest.MonkeyPatch, sandbox_runner: SandboxRunner, tmp_path: Path
) -> None:
    """Local nested commands retain PATH while accepting E2E overrides."""
    captured: dict[str, str] = {}

    def fake_run(*_args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        environment = kwargs["env"]
        assert isinstance(environment, dict)
        captured.update({str(key): str(value) for key, value in environment.items()})
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="")

    monkeypatch.setenv("PATH", "/test/bin")
    monkeypatch.setattr(subprocess, "run", fake_run)

    sandbox_runner.run(
        ["uv", "--version"],
        log=tmp_path / "runner.log",
        environment={"NO_PROXY": "localhost"},
    )

    assert captured["PATH"] == "/test/bin"
    assert captured["NO_PROXY"] == "localhost"


def test_sandbox_runner_forwards_model_credentials_without_logging_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sandbox_runner: SandboxRunner
) -> None:
    runtime = sandbox_runner
    monkeypatch.setattr(runtime, "sandbox", "smoke-test")
    monkeypatch.setenv("EXPERIMENTER_DEFAULT_MODEL", "served-model")
    monkeypatch.setenv("EXPERIMENTER_DEFAULT_API_KEY_ENV", "SMOKE_MODEL_TOKEN")
    monkeypatch.setenv("SMOKE_MODEL_TOKEN", "private-model-token")
    captured: list[Path] = []

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        env_file = Path(argv[argv.index("--env-file") + 1])
        captured.append(env_file)
        settings = env_file.read_text(encoding="utf-8")
        assert "EXPERIMENTER_DEFAULT_MODEL=served-model" in settings
        assert "SMOKE_MODEL_TOKEN=private-model-token" in settings
        assert env_file.stat().st_mode & 0o777 == 0o600
        assert argv[argv.index("--workdir") + 1] == runtime.source_path(Path(__file__).resolve().parents[2])
        assert "private-model-token" not in " ".join(argv)
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    log = tmp_path / "sandbox.log"
    runtime.run(["uv", "run", "experimenter", "run"], log=log)

    assert captured and not captured[0].exists()
    assert "private-model-token" not in log.read_text(encoding="utf-8")
