# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trusted Harbor adapter that treats an Experimenter candidate as data."""

from __future__ import annotations

import contextlib
import hashlib
import os
import shlex
import shutil
import stat
import sys
import tarfile
import urllib.request
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import ClassVar, override

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from experimenter.harbor_bridge.execution import execute_agent
from experimenter.runtime_layout import (
    ARTIFACTS_ROOT,
    INPUT_ROOT,
    REQUIRED_CANDIDATE_FILES,
    TRACES_ROOT,
    candidate_source_path,
)

REMOTE_ROOT = "/installed-agent"
REMOTE_UV = f"{REMOTE_ROOT}/bin/uv"
REMOTE_VENV = f"{REMOTE_ROOT}/venv"
REMOTE_PYTHON_INSTALLS = f"{REMOTE_ROOT}/python"
REMOTE_UV_CACHE = f"{REMOTE_ROOT}/uv-cache"
REMOTE_SETUP_CACHE = f"{REMOTE_ROOT}/setup-cache"
REMOTE_SETUP_PYTHON_INSTALLS = f"{REMOTE_SETUP_CACHE}/python"
REMOTE_SETUP_UV_CACHE = f"{REMOTE_SETUP_CACHE}/uv-cache"
REMOTE_PYTHON_CACHE = f"{REMOTE_ROOT}/pycache"
SETUP_CACHE_SEED_ENV = "EXPERIMENTER_SETUP_CACHE_SEED"
UV_VERSION = "0.9.5"
AGENT_PYTHON_VERSION = "3.13"
CANDIDATE_RUN_TIMEOUT_SEC = 3600
BRIDGE_OWNED_ENV_NAMES = frozenset(
    {
        "ARTIFACTS_DIR",
        "EXPERIMENTER_AGENT_ROOT",
        "EXPERIMENTER_AGENT_PYTHON",
        "EXPERIMENTER_INPUT_DIR",
        SETUP_CACHE_SEED_ENV,
        "PYTHONPATH",
        "PYTHONPYCACHEPREFIX",
        "TRACE_DIR",
    }
)
UV_ASSETS: dict[str, tuple[str, str]] = {
    "aarch64": (
        "uv-aarch64-unknown-linux-musl.tar.gz",
        "42b9b83933a289fe9c0e48f4973dee49ce0dfb95e19ea0b525ca0dbca3bce71f",
    ),
    "x86_64": (
        "uv-x86_64-unknown-linux-musl.tar.gz",
        "3665ffb6c429c31ad6c778ac0489b7746e691acf025cf530b3510b2f9b1660ff",
    ),
}
_IGNORED_PARTS = frozenset({".git", ".venv", "__pycache__", "tmp"})


def _normalize_architecture(raw: str) -> str:
    aliases = {
        "amd64": "x86_64",
        "arm64": "aarch64",
        "aarch64": "aarch64",
        "x86_64": "x86_64",
    }
    normalized = aliases.get(raw.strip().lower())
    if normalized is None:
        supported = ", ".join(sorted(UV_ASSETS))
        raise RuntimeError(f"Unsupported task-container architecture {raw!r}; supported: {supported}")
    return normalized


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as binary_file:
        for chunk in iter(lambda: binary_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_archive(url: str, destination: Path, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f"{destination.name}.{uuid.uuid4().hex}.partial")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "experimenter-harbor-bridge"})
        with urllib.request.urlopen(request, timeout=300) as response, partial.open("wb") as output:  # noqa: S310
            shutil.copyfileobj(response, output)
        actual_sha256 = _sha256(partial)
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"Downloaded uv archive checksum mismatch: expected {expected_sha256}, got {actual_sha256}"
            )
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)


def _cached_uv_binary(architecture: str) -> Path:
    asset_name, expected_sha256 = UV_ASSETS[architecture]
    default_cache = Path.cwd() / "tmp" / "runtime-cache"
    cache_root = Path(os.environ.get("EXPERIMENTER_RUNTIME_CACHE", default_cache))
    release_dir = cache_root / f"uv-{UV_VERSION}"
    archive = release_dir / asset_name
    if not archive.is_file() or _sha256(archive) != expected_sha256:
        archive.unlink(missing_ok=True)
        url = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/{asset_name}"
        _download_archive(url, archive, expected_sha256)

    binary = release_dir / architecture / "uv"
    binary.parent.mkdir(parents=True, exist_ok=True)
    temporary_binary = binary.with_name(f"uv.{uuid.uuid4().hex}.partial")
    member_name = f"{asset_name.removesuffix('.tar.gz')}/uv"
    try:
        with tarfile.open(archive, mode="r:gz") as bundle:
            member = bundle.getmember(member_name)
            source = bundle.extractfile(member)
            if source is None:
                raise RuntimeError(f"Pinned uv archive does not contain {member_name}")
            with source, temporary_binary.open("wb") as output:
                shutil.copyfileobj(source, output)
        temporary_binary.chmod(0o755)
        os.replace(temporary_binary, binary)
    finally:
        temporary_binary.unlink(missing_ok=True)
    return binary


def _candidate_files(root: Path) -> list[Path]:
    missing = [name for name in REQUIRED_CANDIDATE_FILES if not (root / name).is_file()]
    if missing:
        raise RuntimeError(f"Candidate bundle is incomplete; missing: {', '.join(missing)}")

    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in _IGNORED_PARTS for part in relative.parts):
            continue
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise RuntimeError(f"Candidate bundle contains a symbolic link: {relative}")
        if stat.S_ISREG(info.st_mode):
            files.append(path)
        elif not stat.S_ISDIR(info.st_mode):
            raise RuntimeError(f"Candidate bundle contains a special file: {relative}")
    return files


class TrustedCandidateAgent(BaseInstalledAgent):
    """Fixed adapter for uv-managed ``python -m main`` candidates."""

    candidate_dir: ClassVar[Path | None] = None
    candidate_label: ClassVar[str | None] = None
    candidate_writable: ClassVar[bool] = False
    candidate_files: ClassVar[tuple[str, ...] | None] = None
    execution_timeout_sec: ClassVar[int | None] = CANDIDATE_RUN_TIMEOUT_SEC

    @staticmethod
    @override
    def name() -> str:
        """Name for this Trusted Candidate Agent."""
        return "experimenter-candidate"

    @override
    def version(self) -> str | None:
        """Version for this Trusted Candidate Agent."""
        return "0.1.0"

    @classmethod
    def _candidate_root(cls) -> Path:
        if cls.candidate_dir is None:
            raise RuntimeError("Trusted candidate adapter has no candidate bundle")
        return cls.candidate_dir

    @classmethod
    def _remote_project(cls) -> str:
        if cls.candidate_label is None:
            raise RuntimeError("Trusted candidate adapter has no candidate label")
        return candidate_source_path(cls.candidate_label).as_posix()

    @staticmethod
    async def _target_architecture(environment: BaseEnvironment) -> str:
        result = await environment.exec("uname -s && uname -m")
        if result.return_code != 0:
            raise RuntimeError(f"Could not detect task-container platform: {result.stderr or result.stdout}")
        lines = (result.stdout or "").splitlines()
        if len(lines) != 2 or lines[0].strip() != "Linux":
            raise RuntimeError(f"Experimenter candidate requires a Linux task container, got {lines!r}")
        return _normalize_architecture(lines[1])

    @staticmethod
    def _runtime_env() -> dict[str, str]:
        return {
            "UV_CACHE_DIR": REMOTE_UV_CACHE,
            "UV_HTTP_TIMEOUT": "300",
            "UV_NO_PROGRESS": "1",
            "UV_PROJECT_ENVIRONMENT": REMOTE_VENV,
            "UV_PYTHON_INSTALL_DIR": REMOTE_PYTHON_INSTALLS,
            "UV_PYTHON_PREFERENCE": "only-managed",
            "PYTHONPYCACHEPREFIX": REMOTE_PYTHON_CACHE,
        }

    @property
    @override
    def extra_env(self) -> dict[str, str]:
        """Return application settings without bridge-owned execution paths."""
        return {name: value for name, value in super().extra_env.items() if name not in BRIDGE_OWNED_ENV_NAMES}

    def _execution_env(self) -> dict[str, str]:
        # ``extra_env`` is the per-run environment supplied to Harbor. Preserve
        # its application variables without maintaining a second allowlist.
        env = dict(self.extra_env)
        # Resolve the inference credential only when executing the candidate.
        # Putting it in AgentConfig.env would persist it in Harbor job artifacts.
        # Candidate-backed task shells use the same execution-time environment.
        if "INFERENCE_API_KEY" not in env and (api_key := self._get_env("INFERENCE_API_KEY")):
            env["INFERENCE_API_KEY"] = api_key
        # Bridge-owned paths define the fixed candidate entrypoint and must
        # not be replaced by benchmark configuration.
        env.update(
            {
                "PYTHONPATH": self._remote_project(),
                "EXPERIMENTER_AGENT_ROOT": self._remote_project(),
                "EXPERIMENTER_AGENT_PYTHON": f"{REMOTE_VENV}/bin/python",
                "EXPERIMENTER_INPUT_DIR": INPUT_ROOT.as_posix(),
                "ARTIFACTS_DIR": ARTIFACTS_ROOT.as_posix(),
                "TRACE_DIR": TRACES_ROOT.as_posix(),
                "PYTHONPYCACHEPREFIX": REMOTE_PYTHON_CACHE,
            }
        )
        if model_name := self.model_name or self._get_env("AUT_MODEL_NAME"):
            env["AUT_MODEL_NAME"] = model_name
            env["EXPERIMENTER_MODEL"] = model_name
        return env

    def task_shell_env(self) -> dict[str, str]:
        """Match candidate execution; task-only inspection needs no agent credential."""
        if self.candidate_dir is not None:
            return self._execution_env()
        return {
            "EXPERIMENTER_INPUT_DIR": INPUT_ROOT.as_posix(),
            "ARTIFACTS_DIR": ARTIFACTS_ROOT.as_posix(),
            "TRACE_DIR": TRACES_ROOT.as_posix(),
        }

    async def stage_instruction(self, instruction: str, environment: BaseEnvironment) -> str:
        """Write the Harbor-provided instruction to the candidate's canonical input path."""
        prompt_path = self.logs_dir / "instruction.md"
        prompt_path.write_text(instruction, encoding="utf-8")
        remote_prompt = (INPUT_ROOT / "instruction.md").as_posix()
        await environment.upload_file(prompt_path, remote_prompt)
        return remote_prompt

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        """Upload inert candidate files and install them inside the task container."""
        architecture = await self._target_architecture(environment)
        uv_binary = _cached_uv_binary(architecture)
        candidate_root = self._candidate_root()
        remote_project = self._remote_project()
        candidate_files = _candidate_files(candidate_root)

        await self.exec_as_root(
            environment,
            command=(
                f"mkdir -p {REMOTE_ROOT}/bin {remote_project} {REMOTE_VENV} "
                f"{REMOTE_PYTHON_INSTALLS} {REMOTE_UV_CACHE} {REMOTE_PYTHON_CACHE} "
                f"{INPUT_ROOT} {ARTIFACTS_ROOT} {TRACES_ROOT} && "
                f"chmod -R a+rwx {REMOTE_ROOT}/bin {remote_project} {REMOTE_VENV} "
                f"{REMOTE_PYTHON_INSTALLS} {REMOTE_UV_CACHE} {REMOTE_PYTHON_CACHE} "
                f"{ARTIFACTS_ROOT} {TRACES_ROOT} && "
                f"chmod -R a+rX {INPUT_ROOT} {remote_project}"
            ),
        )
        if self._get_env(SETUP_CACHE_SEED_ENV) == "1":
            await self.exec_as_root(
                environment,
                command=(
                    f"cp -a {REMOTE_SETUP_UV_CACHE}/. {REMOTE_UV_CACHE}/ && "
                    f"cp -a {REMOTE_SETUP_PYTHON_INSTALLS}/. {REMOTE_PYTHON_INSTALLS}/ && "
                    f"chmod -R a+rwX {REMOTE_UV_CACHE} {REMOTE_PYTHON_INSTALLS}"
                ),
            )
        await environment.upload_file(uv_binary, REMOTE_UV)
        for source in candidate_files:
            relative = source.relative_to(candidate_root).as_posix()
            if self.candidate_files is not None and relative not in self.candidate_files:
                continue
            target = f"{remote_project}/{relative}"
            await self.exec_as_root(environment, command=f"mkdir -p {shlex.quote(str(Path(target).parent))}")
            await environment.upload_file(source, target)
        await self.exec_as_root(
            environment,
            command=(
                f"chmod 0755 {REMOTE_UV} && "
                f"chmod -R {'a+rwX' if self.candidate_writable else 'a-w,a+rX'} {remote_project}"
            ),
        )

        await self.exec_as_agent(
            environment,
            command=(
                f"{REMOTE_UV} python install {AGENT_PYTHON_VERSION} && "
                f"{REMOTE_UV} sync --project {remote_project} --python {AGENT_PYTHON_VERSION} --frozen --no-dev && "
                f"{REMOTE_VENV}/bin/python -m py_compile {remote_project}/main.py"
            ),
            env=self._runtime_env(),
            timeout_sec=600,
        )

    @with_prompt_template
    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        """Execute the fixed entrypoint inside the Harbor task environment.

        Harbor supplies task-owned variables from ``task.toml``'s
        ``[environment].env`` configuration. This adapter adds the fixed
        candidate paths and resolves the host inference credential at execution
        time, outside the saved Harbor job configuration.
        """

        remote_prompt = await self.stage_instruction(instruction, environment)

        command = (
            f"{REMOTE_VENV}/bin/python -m main "
            f"--prompt-file {shlex.quote(remote_prompt)} "
            f"--trace-path {TRACES_ROOT / 'trace.jsonl'} "
            "> /logs/agent/experimenter-candidate.txt 2>&1; "
            "status=$?; "
            "cat /logs/agent/experimenter-candidate.txt; "
            # Only the candidate's own outputs need mirroring into Harbor's
            # convention directory. The traces already reach the host through the
            # evaluator's trace artifact, and copying them here again doubled every
            # result tree -- while silently skipping any agent Harbor had to kill,
            # because this runs after the agent in the same shell.
            "mkdir -p /logs/artifacts/output; "
            f"cp -r {ARTIFACTS_ROOT}/. /logs/artifacts/output/ 2>/dev/null || true; "
            "exit $status"
        )
        result = await execute_agent(
            self,
            environment,
            command=command,
            env=self._execution_env(),
            python=f"{REMOTE_VENV}/bin/python",
            timeout_sec=self.execution_timeout_sec,
        )
        context.metadata = {
            **(context.metadata or {}),
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.return_code,
        }


@contextlib.contextmanager
def candidate_agent_import(
    candidate_dir: Path,
    *,
    candidate_label: str,
    cache_key: str | None = None,
) -> Iterator[str]:
    """Register a request-scoped bridge-owned class without importing candidate Python."""
    candidate_root = candidate_dir.expanduser().resolve()
    _candidate_files(candidate_root)
    candidate_source_path(candidate_label)
    module_suffix = hashlib.sha256(cache_key.encode("utf-8")).hexdigest() if cache_key is not None else uuid.uuid4().hex
    module_name = f"{__package__}._candidate_{module_suffix}"
    module = ModuleType(module_name)
    adapter = type(
        f"RequestCandidateAgent_{uuid.uuid4().hex}",
        (TrustedCandidateAgent,),
        {
            "candidate_dir": candidate_root,
            "candidate_label": candidate_label,
        },
    )
    setattr(module, "RequestCandidateAgent", adapter)
    sys.modules[module_name] = module
    try:
        yield f"{module_name}:RequestCandidateAgent"
    finally:
        sys.modules.pop(module_name, None)
