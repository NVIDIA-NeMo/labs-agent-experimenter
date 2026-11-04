# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harbor installed-agent wrapper for the DataSpace NOOA agent.

Unlike the prepared Tau tasks, DataSpace task images are a thin layer on the upstream
``dataspace-workbench`` image, which ships Python 3.11 and no NOOA. So this wrapper
installs its own runtime rather than assuming one: it uploads a pinned ``uv``, has uv
fetch a managed Python 3.12, and syncs the agent's committed lockfile. That happens
during Harbor's *public* environment/setup phase; the agent phase runs under the task's
empty allowlist plus whatever hosts the caller supplies.

Token accounting is read from NOOA's own JSONL traces after the run, the same way the
Tau wrapper does it.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shlex
import shutil
import tarfile
import tempfile
import urllib.request
import uuid
from pathlib import Path
from typing import override

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

AGENT_DIR = Path(__file__).parent
PROJECT_FILES = ("agent.py", "main.py", "pyproject.toml", "uv.lock")
SOURCE_EXCLUDES = (".git", ".venv", ".uv", "__pycache__", ".env", ".env.*", "traces", "artifacts", "output.*")

REMOTE_ROOT = "/installed-agent"
REMOTE_PROJECT = f"{REMOTE_ROOT}/project"
REMOTE_UV = f"{REMOTE_ROOT}/bin/uv"
REMOTE_VENV = f"{REMOTE_ROOT}/venv"
REMOTE_PYTHON_INSTALLS = f"{REMOTE_ROOT}/python"
REMOTE_UV_CACHE = f"{REMOTE_ROOT}/uv-cache"
REMOTE_PROMPT_PATH = "/logs/agent/instruction.md"

TRACES_DIR = "/workspace/traces"
TRACE_PATH = f"{TRACES_DIR}/trace.jsonl"
ARTIFACTS_DIR = "/app/artifacts"
COLLECTED_ARTIFACTS_DIR = "/logs/artifacts"

UV_VERSION = "0.9.5"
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


def _normalize_architecture(raw: str) -> str:
    aliases = {"amd64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64", "x86_64": "x86_64"}
    normalized = aliases.get(raw.strip().lower())
    if normalized is None:
        raise RuntimeError(
            f"Unsupported task-container architecture {raw!r}; supported: {', '.join(sorted(UV_ASSETS))}"
        )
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
        request = urllib.request.Request(url, headers={"User-Agent": "nemo-experimentalist/dataspace-agent"})
        with urllib.request.urlopen(request, timeout=300) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        actual = _sha256(partial)
        if actual != expected_sha256:
            raise RuntimeError(f"Downloaded uv archive checksum mismatch: expected {expected_sha256}, got {actual}")
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)


def _cached_uv_binary(architecture: str) -> Path:
    asset_name, expected_sha256 = UV_ASSETS[architecture]
    default_cache = Path.cwd() / "tmp" / "runtime-cache"
    cache_root = Path(os.environ.get("NEMO_EXPERIMENTALIST_RUNTIME_CACHE", default_cache))
    release_dir = cache_root / f"uv-{UV_VERSION}"
    archive = release_dir / asset_name
    if not archive.is_file() or _sha256(archive) != expected_sha256:
        archive.unlink(missing_ok=True)
        _download_archive(
            f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/{asset_name}", archive, expected_sha256
        )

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


class WrappedAgent(BaseInstalledAgent):
    @staticmethod
    @override
    def name() -> str:
        return "nemo-experimentalist-dataspace-nooa"

    @override
    def version(self) -> str | None:
        return "0.1.0"

    @staticmethod
    async def _target_architecture(environment: BaseEnvironment) -> str:
        result = await environment.exec("uname -s && uname -m")
        if result.return_code != 0:
            raise RuntimeError(f"Could not detect task-container platform: {result.stderr or result.stdout}")
        lines = (result.stdout or "").splitlines()
        if len(lines) != 2 or lines[0].strip() != "Linux":
            raise RuntimeError(f"The DataSpace agent requires a Linux task container, got {lines!r}")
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
        }

    @override
    async def _has_baked_runtime(self, environment: BaseEnvironment) -> bool:
        """True when the image already carries a usable uv, interpreter, and venv.

        Set by `Dockerfile.runtime`, which bakes this agent's runtime into an
        intermediate image so 60 task containers do not each download the same
        interpreter and ~67 packages.
        """
        probe = await environment.exec(
            f"test -x {REMOTE_UV} && test -x {REMOTE_VENV}/bin/python && echo baked || echo cold"
        )
        return (probe.stdout or "").strip().endswith("baked")

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        """Put the candidate's own locked environment in place.

        Two paths, both ending in the same state:

        * **Baked image** (`dataspace-workbench-agent`): uv, a managed Python 3.12, and
          the baseline dependencies are already present, so this only syncs the
          candidate's uploaded lockfile. Unchanged dependencies make that a no-op
          against an already-satisfied environment; a candidate that added a package
          fetches only the delta. This is what keeps the optimizer free to change
          dependencies while still getting the speed of a prepared image.
        * **Plain workbench**: full cold install, so the agent stays runnable on any
          base image.
        """
        missing = [name for name in PROJECT_FILES if not (AGENT_DIR / name).is_file()]
        if missing:
            raise RuntimeError(f"DataSpace agent project is incomplete; missing: {', '.join(missing)}")

        baked = await self._has_baked_runtime(environment)

        await self.exec_as_root(
            environment,
            command=(
                f"mkdir -p {REMOTE_ROOT}/bin {REMOTE_PROJECT} {REMOTE_VENV} "
                f"{REMOTE_PYTHON_INSTALLS} {REMOTE_UV_CACHE} {TRACES_DIR} {ARTIFACTS_DIR} && "
                f"chmod -R a+rwx {REMOTE_ROOT} {TRACES_DIR} {ARTIFACTS_DIR}"
            ),
        )
        if not baked:
            architecture = await self._target_architecture(environment)
            await environment.upload_file(_cached_uv_binary(architecture), REMOTE_UV)

        # Always upload the candidate's own project: the source and lockfile that this
        # trial must run, which may differ from whatever the image was baked with.
        with tempfile.TemporaryDirectory(prefix="dataspace-source-") as temporary:
            source = Path(temporary) / "project"
            shutil.copytree(AGENT_DIR, source, ignore=shutil.ignore_patterns(*SOURCE_EXCLUDES))
            for entry in source.iterdir():
                if entry.is_dir():
                    await environment.upload_dir(entry, f"{REMOTE_PROJECT}/{entry.name}")
                else:
                    await environment.upload_file(entry, f"{REMOTE_PROJECT}/{entry.name}")
        await self.exec_as_root(environment, command=f"chmod 0755 {REMOTE_UV} && chmod -R a+rX {REMOTE_PROJECT}")

        # `--frozen` keeps the environment reproducible from the committed lockfile. A
        # candidate that edits pyproject.toml without relocking fails here, loudly,
        # rather than silently resolving something different from what it declared.
        sync = (
            f"{REMOTE_UV} sync --project {REMOTE_PROJECT} --frozen --no-dev && "
            f"{REMOTE_VENV}/bin/python -c " + shlex.quote("import nooa; print('nooa runtime OK', nooa.__file__)")
        )
        await self.exec_as_agent(
            environment,
            command=sync if baked else f"{REMOTE_UV} python install 3.12 && {sync}",
            env=self._runtime_env(),
            timeout_sec=300 if baked else 900,
        )

    @staticmethod
    def _parse_trace_metrics(traces_dir: str) -> dict[str, int]:
        """Sum LLM token counts out of NOOA's OTLP-shaped JSONL traces."""

        def token_count(attributes: dict[str, dict[str, object]], key: str) -> int:
            value = attributes.get(key, {})
            raw_count = value.get("intValue", value.get("doubleValue", 0))
            if not isinstance(raw_count, int | float | str):
                raise TypeError(f"Invalid token count for {key}: {raw_count!r}")
            return int(raw_count)

        n_input = n_output = n_cache = 0
        paths = glob.glob(f"{traces_dir}/**/*.jsonl", recursive=True)
        if not paths:
            raise FileNotFoundError(f"No JSONL traces found under {traces_dir}")

        for path in paths:
            with open(path, encoding="utf-8") as trace_file:
                for line_number, line in enumerate(trace_file, start=1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        data = json.loads(stripped)
                        for resource_spans in data.get("resourceSpans", []):
                            for scope_spans in resource_spans.get("scopeSpans", []):
                                for span in scope_spans.get("spans", []):
                                    attributes = {
                                        attribute["key"]: attribute["value"] for attribute in span.get("attributes", [])
                                    }
                                    if attributes.get("openinference.span.kind", {}).get("stringValue") != "LLM":
                                        continue
                                    n_input += token_count(attributes, "llm.token_count.prompt")
                                    n_output += token_count(attributes, "llm.token_count.completion")
                                    n_cache += token_count(attributes, "llm.token_count.prompt_details.cache_read")
                    except (AttributeError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                        raise ValueError(f"Invalid trace data in {path}:{line_number}: {exc}") from exc
        return {"n_input_tokens": n_input, "n_output_tokens": n_output, "n_cache_tokens": n_cache}

    @with_prompt_template
    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        api_key = self._get_env("INFERENCE_API_KEY")
        if not api_key:
            raise RuntimeError("INFERENCE_API_KEY is required for the DataSpace NOOA agent")
        api_base = self._get_env("INFERENCE_BASE_URL")
        if not api_base:
            raise RuntimeError("INFERENCE_BASE_URL is required for the DataSpace NOOA agent")
        model_name = self.model_name or self._get_env("AUT_MODEL_NAME")
        if not model_name:
            raise RuntimeError("AUT_MODEL_NAME is required for the DataSpace NOOA agent")

        env = {
            "INFERENCE_API_KEY": api_key,
            "INFERENCE_BASE_URL": api_base,
            "PYTHONPATH": REMOTE_PROJECT,
            # LiteLLM otherwise fetches its model-cost map from raw.githubusercontent.com
            # on first use. The agent phase allowlist denies that host, so the call fails
            # with an SSL error and adds latency for nothing. Use the bundled map instead.
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        }
        env["AUT_MODEL_NAME"] = model_name

        prompt_root = Path(tempfile.mkdtemp(prefix="dataspace-agent-prompt-"))
        try:
            prompt_path = prompt_root / "instruction.md"
            prompt_path.write_text(instruction, encoding="utf-8")
            await environment.upload_file(prompt_path, REMOTE_PROMPT_PATH)
            result = await environment.exec(
                f"{REMOTE_VENV}/bin/python -m main "
                f"--prompt-file {shlex.quote(REMOTE_PROMPT_PATH)} "
                f"--trace-path {shlex.quote(TRACE_PATH)}",
                env=env,
                cwd=REMOTE_PROJECT,
            )
        finally:
            shutil.rmtree(prompt_root, ignore_errors=True)

        staging = tempfile.mkdtemp(prefix="dataspace_agent_traces_")
        try:
            await environment.download_dir(TRACES_DIR, staging)
            metrics = self._parse_trace_metrics(staging)
            context.n_input_tokens = metrics["n_input_tokens"]
            context.n_output_tokens = metrics["n_output_tokens"]
            context.n_cache_tokens = metrics["n_cache_tokens"]
        # RuntimeError covers the environment refusing to copy /workspace/traces at all, which
        # is what happens when the agent died before writing any. Letting it escape would
        # mask the agent's own failure with a Docker copy error.
        except (FileNotFoundError, OSError, RuntimeError, ValueError):
            pass
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        await environment.exec(f"sh -c 'cp -r {ARTIFACTS_DIR}/* {COLLECTED_ARTIFACTS_DIR}/ 2>/dev/null || true'")

        context.metadata = {
            **(context.metadata or {}),
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.return_code,
        }
