# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimenter test-wide state isolation."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import litellm
import pytest
from nooa.unifiedllm import CompletionClient, FakeLLMClient

from experimenter.model_clients import (
    COMPONENT_MODEL_ROLES,
    ConfiguredModelClients,
    ConfiguredModelRefs,
    ModelConnection,
    activate_model_clients,
)

# Some NVIDIA inference endpoint models reject the tool_choice parameter.
# Drop unsupported params silently so the CodeAct strategy can call tools.
litellm.drop_params = True

_PLUGIN_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _PLUGIN_ROOT
_CI_ENV = "CI"
_SANDBOX_NAME_ENV = "SANDBOX_VM_ID"
_ALLOW_UNSANDBOXED_ENV = "SMOKE_AGENT_E2E_ALLOW_UNSANDBOXED"
TEST_INFERENCE_BASE_URL = "https://inference.example.test/v1"


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Check that marked E2E tests are isolated."""
    if "e2e" not in item.keywords:
        return
    if os.environ.get(_CI_ENV):
        pytest.skip("smoke-agent E2E tests are developer-invoked and do not run in CI")
    if item.get_closest_marker("openshell_e2e") is not None:
        # These tests invoke the host launcher; generated shell runs in OpenShell.
        return
    if os.environ.get(_SANDBOX_NAME_ENV) or os.environ.get(_ALLOW_UNSANDBOXED_ENV) == "1":
        return
    pytest.skip(
        "e2e executes model-written shell; set SANDBOX_VM_ID to an existing sbx sandbox "
        "or set SMOKE_AGENT_E2E_ALLOW_UNSANDBOXED=1"
    )


class SandboxRunner:
    """Run and fetch smoke-agent work."""

    def __init__(self, sandbox: str | None) -> None:
        self.sandbox = sandbox
        self.repo_root = _REPO_ROOT
        self.plugin_root = _PLUGIN_ROOT
        self.run_root = "/tmp/experimenter-smoke-e2e/source"
        self.remote_plugin_root = f"{self.run_root}/{self.plugin_root.name}"

    def _sandbox_command(self, command: list[str], environment: dict[str, str] | None) -> list[str]:
        """Wrap one command for sbx."""
        if not self.sandbox:
            return command
        wrapped = ["sbx", "exec"]
        settings = {
            "UV_PROJECT_ENVIRONMENT": "/home/agent/.venvs/experimenter",
            "UV_PROJECT": self.remote_plugin_root,
            "PYTHONPATH": f"{self.remote_plugin_root}/src",
            "OTLP_ENDPOINT": "http://host.docker.internal:5001/v1/traces",
            **(environment or {}),
        }
        for name, value in settings.items():
            wrapped.extend(["--env", f"{name}={value}"])
        # Synchronization creates this directory before the source copy exists.
        workdir = "/tmp" if command[:2] == ["mkdir", "-p"] else self.remote_plugin_root
        return [*wrapped, "--workdir", workdir, self.sandbox, *command]

    @contextmanager
    def _model_settings_file(self) -> Iterator[Path | None]:
        """Forward direct model settings without recording credential values in argv."""
        if not self.sandbox:
            yield None
            return
        roles = ("DEFAULT", *(component.upper() for component in COMPONENT_MODEL_ROLES))
        names = {
            f"EXPERIMENTER_{role}_{setting}"
            for role in roles
            for setting in ("MODEL", "ENDPOINT", "CLIENT", "REASONING_EFFORT", "BACKEND_FORMAT", "API_KEY_ENV")
        }
        names.update({"INFERENCE_API_KEY", "INFERENCE_API_BASE", "INFERENCE_BASE_URL", "AUT_MODEL_NAME"})
        for role in roles:
            credential = os.environ.get(f"EXPERIMENTER_{role}_API_KEY_ENV")
            if credential:
                names.add(credential)
        values = {name: os.environ[name] for name in sorted(names) if name in os.environ}
        if any("\n" in value or "\r" in value for value in values.values()):
            raise ValueError("Smoke sandbox model settings must be single-line environment values")
        with tempfile.TemporaryDirectory(prefix="experimenter-smoke-models-") as temporary:
            path = Path(temporary) / "models.env"
            path.touch(mode=0o600)
            path.write_text("".join(f"{name}={value}\n" for name, value in values.items()), encoding="utf-8")
            yield path

    def run(
        self,
        command: list[str],
        *,
        log: Path,
        environment: dict[str, str] | None = None,
        capture_output: bool = False,
    ) -> str:
        """Run a command and write its output to the host log."""
        actual = self._sandbox_command(command, environment)
        # E2E callers provide only their overrides (for example NO_PROXY).
        # subprocess.run treats an explicit env as a complete replacement, so
        # inherit PATH and the rest of the host environment for local runs.
        process_environment = None if self.sandbox else {**os.environ, **(environment or {})}
        with self._model_settings_file() as model_env, log.open("a", encoding="utf-8") as output:
            if model_env is not None:
                actual[2:2] = ["--env-file", str(model_env)]
            output.write("$ " + " ".join(shlex.quote(part) for part in actual) + "\n")
            output.flush()
            result = subprocess.run(
                actual,
                cwd=self.repo_root,
                env=process_environment,
                stdout=subprocess.PIPE if capture_output else output,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            if capture_output:
                output.write(result.stdout or "")
        if result.returncode:
            pytest.fail(f"E2E command failed; log: {log}\n{log.read_text(encoding='utf-8')}")
        return result.stdout or ""

    def sync(self, *, log: Path) -> None:
        """Copy the current plugin tree into the sandbox."""
        if not self.sandbox:
            return
        self.run(["mkdir", "-p", self.run_root], log=log)
        staging_root = Path(tempfile.mkdtemp(prefix="smoke-agent-e2e-sync-"))
        staged_plugin = staging_root / self.plugin_root.name
        try:
            shutil.copytree(
                self.plugin_root,
                staged_plugin,
                ignore=shutil.ignore_patterns("tmp", ".venv", ".git", "__pycache__", ".pytest_cache", "dist"),
            )
            result = subprocess.run(
                ["sbx", "cp", str(staged_plugin), f"{self.sandbox}:{self.run_root}"],
                cwd=self.repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            with log.open("a", encoding="utf-8") as output:
                output.write(f"$ sbx cp {staged_plugin} {self.sandbox}:{self.run_root}\n")
                output.write(result.stdout or "")
                output.write(result.stderr or "")
            if result.returncode:
                pytest.fail(f"could not sync the Experimenter worktree; log: {log}\n{log.read_text(encoding='utf-8')}")
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)
        ownership = subprocess.run(
            ["sbx", "exec", "--user", "root", self.sandbox, "chown", "-R", "agent:agent", self.remote_plugin_root],
            cwd=self.repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        with log.open("a", encoding="utf-8") as output:
            output.write(f"$ sbx exec --user root {self.sandbox} chown -R agent:agent {self.remote_plugin_root}\n")
            output.write(ownership.stdout or "")
            output.write(ownership.stderr or "")
        if ownership.returncode:
            pytest.fail(f"could not prepare the synced plugin tree; log: {log}\n{log.read_text(encoding='utf-8')}")

    def prepare_fixture(self, artifact_parent: Path, *, log: Path) -> tuple[str, str]:
        """Create one isolated fixture copy."""
        if not self.sandbox:
            fixture = artifact_parent / "workspace" / "smoke-agent"
            fixture.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(self.plugin_root / "benchmarks" / "smoke", fixture)
            return str(fixture), str(artifact_parent / "experiment")
        remote_parent = f"{self.run_root}/{artifact_parent.name}-{uuid.uuid4().hex}"
        remote_fixture = f"{remote_parent}/workspace/smoke-agent"
        self.run(
            [
                "sh",
                "-lc",
                f"mkdir -p {shlex.quote(remote_parent + '/workspace')} && cp -a "
                f"{shlex.quote(self.remote_plugin_root + '/benchmarks/smoke')} {shlex.quote(remote_fixture)}",
            ],
            log=log,
        )
        return remote_fixture, f"{remote_parent}/experiment"

    def source_path(self, path: Path) -> str:
        """Return a source path visible to the loop."""
        if not self.sandbox:
            return str(path)
        return str(Path(self.remote_plugin_root) / path.relative_to(self.plugin_root))

    def replace_text(self, path: str, old: str, new: str, *, log: Path) -> None:
        """Edit a fixture file owned by this test."""
        if not self.sandbox:
            local = Path(path)
            local.write_text(local.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
            return
        script = "import pathlib, sys; path=pathlib.Path(sys.argv[1]); path.write_text(path.read_text().replace(sys.argv[2], sys.argv[3]))"
        self.run(["python3", "-c", script, path, old, new], log=log)

    def make_directories(self, *paths: str, log: Path) -> None:
        """Create fixture directories."""
        if self.sandbox:
            self.run(["mkdir", "-p", *paths], log=log)
        else:
            for path in paths:
                Path(path).mkdir(parents=True, exist_ok=True)

    def copy_in(self, source: Path, destination: str, *, log: Path) -> None:
        """Copy a host file into the sandbox."""
        if not self.sandbox:
            return
        result = subprocess.run(
            ["sbx", "cp", str(source), f"{self.sandbox}:{destination}"],
            cwd=self.repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        with log.open("a", encoding="utf-8") as output:
            output.write(f"$ sbx cp {source} {self.sandbox}:{destination}\n")
            output.write(result.stdout or "")
            output.write(result.stderr or "")
        if result.returncode:
            pytest.fail(f"could not copy E2E input into sandbox; log: {log}\n{log.read_text(encoding='utf-8')}")

    def fetch(self, remote_path: str, local_parent: Path, *, log: Path) -> None:
        """Download a sandbox artifact into pytest's directory."""
        if not self.sandbox:
            return
        local_parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            ["sbx", "cp", f"{self.sandbox}:{remote_path}", str(local_parent)],
            cwd=self.repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        with log.open("a", encoding="utf-8") as output:
            output.write(f"$ sbx cp {self.sandbox}:{remote_path} {local_parent}\n")
            output.write(result.stdout or "")
            output.write(result.stderr or "")
        if result.returncode:
            pytest.fail(f"could not fetch sandbox E2E artifacts; log: {log}\n{log.read_text(encoding='utf-8')}")


def pytest_sessionstart(session: pytest.Session) -> None:
    """Copy the plugin tree once before E2E workers start."""
    if hasattr(session.config, "workerinput") or "e2e" not in session.config.option.markexpr:
        return
    sandbox = os.environ.get(_SANDBOX_NAME_ENV)
    if sandbox is None or os.environ.get(_CI_ENV):
        return
    sandboxes = subprocess.run(
        ["sbx", "ls", "--quiet"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if sandboxes.returncode or sandbox not in sandboxes.stdout.splitlines():
        raise pytest.UsageError(
            f"sandbox {sandbox!r} does not exist. Create it before running E2E tests:\n"
            "  sbx create --clone "
            f'--name {sandbox} shell "$(git rev-parse --show-toplevel)"\n\n'
            "Then run:\n"
            f"  SANDBOX_VM_ID={sandbox} uv run --frozen pytest "
            "tests/experimenter/test_smoke_agent_mode_2_loop_e2e.py "
            "-m e2e -n 4 --dist loadgroup"
        )
    runtime = SandboxRunner(sandbox)
    runtime.sync(log=Path("/tmp") / f"smoke-agent-e2e-sync-{uuid.uuid4().hex}.log")


@pytest.fixture(scope="session")
def sandbox_runner() -> SandboxRunner:
    """Provide the configured sandbox runner."""
    return SandboxRunner(os.environ.get(_SANDBOX_NAME_ENV))


@pytest.fixture(autouse=True)
def _restore_environ(request: pytest.FixtureRequest):
    """Undo environment changes and activate hermetic agent models.

    The CLI loads a profile's .env straight into os.environ. When the variable was
    previously unset, monkeypatch has nothing recorded to restore, so the value
    survives the test and leaks into whatever else the xdist worker runs next.

    """
    snapshot = os.environ.copy()
    if any(
        request.node.get_closest_marker(marker) is not None
        for marker in ("integration", "e2e", "coder_e2e", "proposer_e2e", "rationalizer_e2e")
    ):
        try:
            yield
        finally:
            os.environ.clear()
            os.environ.update(snapshot)
        return
    os.environ["EXPERIMENTER_DEFAULT_MODEL"] = "fake"
    os.environ["EXPERIMENTER_DEFAULT_ENDPOINT"] = "https://models.example/v1"
    # Bundled contracts reference ${INFERENCE_BASE_URL}; a fixed value keeps loading them hermetic.
    os.environ["INFERENCE_BASE_URL"] = TEST_INFERENCE_BASE_URL
    fake = FakeLLMClient()
    clients = ConfiguredModelClients(
        default=cast(CompletionClient, fake),
        refs=ConfiguredModelRefs(
            default=ModelConnection(model="fake", endpoint="https://models.example/v1"),
        ),
    )
    try:
        with activate_model_clients(clients):
            yield
    finally:
        os.environ.clear()
        os.environ.update(snapshot)
