# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side fail-closed launcher for one prepared Experimenter run."""

from __future__ import annotations

import ipaddress
import json
import os
import platform
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import BinaryIO, cast
from urllib.parse import urlsplit, urlunsplit

import httpx
import yaml
from pydantic import ValidationError

from experimenter.experimenter.agent import resolve_strategy_metadata
from experimenter.harbor_bridge.contracts import (
    BRIDGE_AGENT_ENV_JSON_ENV,
    BridgeRuntimeConfig,
    standard_retry_from_config,
)
from experimenter.model_clients import ConfiguredModelRefs, ModelConnection
from experimenter.openshell.preparation import (
    SANDBOX_MANIFEST_SCHEMA_VERSION,
    OpenShellLaunchMetadata,
    PreparedOpenShellRun,
    SandboxRunManifest,
    read_openshell_launch_metadata,
    recover_completed_openshell_output,
    validate_model_connection,
    validate_openshell_checkpoint,
)
from experimenter.presentation import literal
from experimenter.presentation import output as presentation

DEFAULT_IMAGE = "local/experimenter:local"
IMAGE_ENV = "EXPERIMENTER_IMAGE"
PLATFORM_ENV = "EXPERIMENTER_PLATFORM"
POLICY_MODE_ENV = "EXPERIMENTER_POLICY_MODE"
RUNTIME_IMAGE_LABEL = "com.nvidia.experimenter.openshell-runtime"
RUNTIME_IMAGE_API = f"manifest-v{SANDBOX_MANIFEST_SCHEMA_VERSION}"
BRIDGE_TOKEN_ENV = "EXPERIMENTER_HARBOR_BRIDGE_TOKEN"
BRIDGE_URL_ENV = "EXPERIMENTER_HARBOR_BRIDGE_URL"
BRIDGE_PROVIDER_ENV = "EXPERIMENTER_HARBOR_BRIDGE_PROVIDER"
BRIDGE_PROVIDER_TYPE_ENV = "EXPERIMENTER_HARBOR_BRIDGE_PROVIDER_TYPE"
CODING_PROVIDER_ENV = "EXPERIMENTER_CODING_AGENT_PROVIDER"
CODING_PROVIDER_TYPE_ENV = "EXPERIMENTER_CODING_AGENT_PROVIDER_TYPE"
BRIDGE_BIND_ENV = "EXPERIMENTER_HARBOR_BRIDGE_BIND"
BRIDGE_PORT_ENV = "EXPERIMENTER_HARBOR_BRIDGE_PORT"
BRIDGE_MAX_EVALUATIONS_ENV = "EXPERIMENTER_BRIDGE_MAX_CONCURRENT_EVALUATIONS"
BRIDGE_SETUP_CACHE_ENV = "EXPERIMENTER_HARBOR_BRIDGE_SETUP_CACHE"
BRIDGE_MAX_AGENT_SETUPS_ENV = "EXPERIMENTER_BRIDGE_MAX_CONCURRENT_AGENT_SETUPS"
DEFAULT_BRIDGE_PORT = 8765
DEFAULT_BRIDGE_MAX_EVALUATIONS = 3
LOCAL_SERVICE_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
SANDBOX_HOST_ALIAS = "host.openshell.internal"
_DOCKER_ENV_NAMES = frozenset(
    {
        "BUILDKIT_HOST",
        "BUILDX_BUILDER",
        "DOCKER_CERT_PATH",
        "DOCKER_CONFIG",
        "DOCKER_CONTEXT",
        "DOCKER_HOST",
        "DOCKER_TLS_VERIFY",
        "HOME",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "PATH",
        "SSH_AUTH_SOCK",
        "XDG_CONFIG_HOME",
        "XDG_RUNTIME_DIR",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    }
)
_GIT_ENV_NAMES = frozenset(
    {
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_NOSYSTEM",
        "GIT_CONFIG_SYSTEM",
        "HOME",
        "LANG",
        "LC_ALL",
        "PATH",
        "SSH_AUTH_SOCK",
        "TMPDIR",
        "XDG_CONFIG_HOME",
    }
)


class OpenShellLaunchError(RuntimeError):
    """A required runtime component was unavailable before optimization."""


@dataclass(frozen=True, slots=True)
class SandboxServiceEndpoint:
    """Validated service endpoint exposed to the OpenShell sandbox."""

    url: str
    policy_host: str
    policy_port: int
    terminate_tls: bool


@dataclass(frozen=True, slots=True)
class OpenShellLaunchResult:
    """Output and immutable runtime image identity used by one launch."""

    output: str
    image: str
    image_id: str | None

    def __str__(self) -> str:
        return self.output


@dataclass(frozen=True, slots=True)
class RuntimeImageSource:
    """Committed source revision used to build the default runtime image."""

    root: Path
    revision: str


@dataclass
class HarborBridge:
    """Lifecycle owner for a Harbor bridge used by one OpenShell run.

    :meth:`start` either attaches to an explicitly configured, already-running
    bridge or starts a private bridge for the run. In both cases callers can
    unconditionally invoke :meth:`stop`; attached bridges are never stopped.
    """

    endpoint: str
    process: subprocess.Popen[bytes] | None = None
    log_path: Path | None = None
    log_handle: BinaryIO | None = None
    _stopped: bool = False

    @classmethod
    def start(cls, *, prepared: PreparedOpenShellRun, runtime_env: dict[str, str]) -> HarborBridge:
        """Start a private bridge or validate an explicitly configured one."""
        configured_url = runtime_env.get(BRIDGE_URL_ENV, "").strip()
        token = runtime_env.get(BRIDGE_TOKEN_ENV, "").strip()
        bind_host = runtime_env.get(BRIDGE_BIND_ENV, "").strip() or "0.0.0.0"
        agent_env = prepared.agent_env
        if configured_url:
            if agent_env:
                raise OpenShellLaunchError(
                    "A configured Harbor bridge cannot receive per-run agent_env; use a private bridge or configure "
                    "the credentials on the trusted bridge."
                )
            bridge_endpoint = _sandbox_service_endpoint(configured_url, service_name="Harbor bridge")
            runtime_env[BRIDGE_URL_ENV] = bridge_endpoint.url
            host_url = _host_bridge_url(configured_url)
            if not token:
                raise OpenShellLaunchError(f"{BRIDGE_TOKEN_ENV} is required with an explicit {BRIDGE_URL_ENV}")
            if not _bridge_ready(host_url):
                raise OpenShellLaunchError(f"Configured Harbor bridge is not ready: {host_url}")
            return cls(endpoint=host_url)

        with _reserve_bridge_socket(bind_host, _bridge_port(runtime_env)) as listener:
            return cls._start_private(
                prepared=prepared,
                runtime_env=runtime_env,
                listener=listener,
                token=token,
                bind_host=bind_host,
            )

    @classmethod
    def _start_private(
        cls,
        *,
        prepared: PreparedOpenShellRun,
        runtime_env: dict[str, str],
        listener: socket.socket,
        token: str,
        bind_host: str,
    ) -> HarborBridge:
        port = listener.getsockname()[1]
        host_url = _bridge_probe_url(bind_host, port)
        agent_env = prepared.agent_env
        bridge_root = prepared.root / "host" / "bridge"
        token_path = bridge_root / "token"
        if not token and token_path.is_file():
            try:
                token = token_path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise OpenShellLaunchError(f"Could not read Harbor bridge token: {token_path}") from exc
        if not token:
            token = secrets.token_urlsafe(32)
        storage_root = bridge_root / "jobs"
        bridge_root.mkdir(parents=True, exist_ok=True)
        try:
            token_path.write_text(f"{token}\n", encoding="utf-8")
            token_path.chmod(0o600)
        except OSError as exc:
            raise OpenShellLaunchError(f"Could not persist Harbor bridge token: {token_path}") from exc
        runtime_env[BRIDGE_TOKEN_ENV] = token
        runtime_env[BRIDGE_URL_ENV] = f"http://{SANDBOX_HOST_ALIAS}:{port}"
        manifest = SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text(encoding="utf-8"))
        evaluator_config = manifest.config.outcome_evaluator_config
        standard_attempts = evaluator_config.get("n_attempts", 3)
        standard_concurrency = evaluator_config.get("n_concurrent_trials", os.cpu_count() or 4)
        retry_override = evaluator_config.get("retry", {})
        if not isinstance(retry_override, dict):
            raise OpenShellLaunchError("OpenShell Harbor retry must be a mapping")
        verifier_timeout_multiplier = evaluator_config.get("verifier_timeout_multiplier", 1.0)
        if verifier_timeout_multiplier is None:
            verifier_timeout_multiplier = 1.0
        agent_timeout_multiplier = evaluator_config.get("agent_timeout_multiplier", 1.0)
        if agent_timeout_multiplier is None:
            agent_timeout_multiplier = 1.0
        setup_timeout_multiplier = evaluator_config.get("agent_setup_timeout_multiplier", 1.0)
        if setup_timeout_multiplier is None:
            setup_timeout_multiplier = 1.0
        build_timeout_multiplier = evaluator_config.get("environment_build_timeout_multiplier", 1.0)
        if build_timeout_multiplier is None:
            build_timeout_multiplier = 1.0
        log_level = evaluator_config.get("log_level", "info")
        access_log = evaluator_config.get("access_log", True)
        allowed_hosts = evaluator_config.get("allowed_hosts", [])
        if type(standard_attempts) is not int or standard_attempts < 1:
            raise OpenShellLaunchError("OpenShell Harbor n_attempts must be a positive integer")
        if not isinstance(standard_concurrency, int) or standard_concurrency < 1:
            raise OpenShellLaunchError("OpenShell Harbor n_concurrent_trials must be a positive integer")
        if isinstance(verifier_timeout_multiplier, bool) or not isinstance(verifier_timeout_multiplier, (int, float)):
            raise OpenShellLaunchError("OpenShell Harbor verifier_timeout_multiplier must be a number")
        max_evaluations = _bridge_max_concurrent_evaluations(runtime_env)
        setup_cache = _bridge_setup_cache(runtime_env)
        max_agent_setups = _bridge_max_concurrent_agent_setups(runtime_env)
        if not isinstance(allowed_hosts, list) or not all(isinstance(host, str) for host in allowed_hosts):
            raise OpenShellLaunchError("OpenShell Harbor allowed_hosts must be a list of hostnames")
        runtime_config_path = bridge_root / "runtime-config.json"
        try:
            runtime_config = BridgeRuntimeConfig(
                host=bind_host,
                port=port,
                storage_root=storage_root,
                catalog_root=prepared.catalog_root,
                standard_attempts=standard_attempts,
                standard_concurrency=standard_concurrency,
                standard_retry=standard_retry_from_config(retry_override),
                standard_quiet=evaluator_config.get("quiet", False),
                standard_force_build=evaluator_config.get("force_build", True),
                standard_agent_timeout_multiplier=agent_timeout_multiplier,
                standard_setup_timeout_multiplier=setup_timeout_multiplier,
                standard_build_timeout_multiplier=build_timeout_multiplier,
                standard_trace_format=evaluator_config.get("trace_format", "otlp"),
                standard_artifacts=evaluator_config.get("artifacts", []),
                standard_verifier_timeout_multiplier=float(verifier_timeout_multiplier),
                max_concurrent_evaluations=max_evaluations,
                setup_cache=setup_cache,
                baseline_reuse_root=(
                    bridge_root / "baseline-reuse" if (bridge_root / "baseline-reuse").is_dir() else None
                ),
                max_concurrent_agent_setups=max_agent_setups,
                log_level=log_level,
                access_log=access_log,
                allowed_hosts=allowed_hosts,
                max_concurrent_dependency_sessions=standard_concurrency,
            )
        except (ValidationError, ValueError) as exc:
            raise OpenShellLaunchError(f"Invalid OpenShell Harbor bridge configuration: {exc}") from exc
        try:
            runtime_config_path.write_text(runtime_config.model_dump_json(indent=2) + "\n", encoding="utf-8")
            runtime_config_path.chmod(0o600)
        except OSError as exc:
            raise OpenShellLaunchError(
                f"Could not write Harbor bridge runtime configuration: {runtime_config_path}"
            ) from exc
        log_path = bridge_root / "bridge.log"
        log_handle = log_path.open("ab")
        bridge_env = {**runtime_env, BRIDGE_AGENT_ENV_JSON_ENV: json.dumps(agent_env, sort_keys=True)}
        process = subprocess.Popen(  # noqa: S603
            [
                sys.executable,
                "-m",
                "experimenter.harbor_bridge.service",
                "--socket-fd",
                str(listener.fileno()),
                "--runtime-config",
                str(runtime_config_path),
            ],
            cwd=prepared.root,
            pass_fds=(listener.fileno(),),
            env=bridge_env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        bridge = cls(endpoint=host_url, process=process, log_path=log_path, log_handle=log_handle)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if process.poll() is not None:
                bridge.stop()
                detail = log_path.read_text(encoding="utf-8", errors="replace").strip()
                raise OpenShellLaunchError(
                    "The Experimenter Harbor bridge exited before becoming ready" + (f": {detail}" if detail else "")
                )
            if _bridge_ready(host_url):
                return bridge
            time.sleep(0.2)
        bridge.stop()
        raise OpenShellLaunchError(f"The Experimenter Harbor bridge did not become ready; see {log_path}")

    def stop(self) -> None:
        """Stop the bridge process and close its log; safe to call repeatedly."""
        if self._stopped:
            return
        self._stopped = True
        try:
            if self.process is not None:
                returncode = self.process.poll()
                if returncode is None:
                    self.process.terminate()
                    try:
                        returncode = self.process.wait(timeout=120)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=5)
                        raise OpenShellLaunchError(
                            f"Harbor bridge cleanup timed out; task containers may remain. Inspect {self.log_path}"
                        ) from None
                if returncode not in (0, -signal.SIGTERM):
                    raise OpenShellLaunchError(
                        f"Harbor bridge cleanup failed (exit {returncode}); inspect {self.log_path}"
                    )
        finally:
            if self.log_handle is not None:
                self.log_handle.close()


@contextmanager
def _graceful_sigterm() -> Iterator[None]:
    """Turn a launcher SIGTERM into normal cancellation and cleanup.

    SIGKILL remains uncatchable, but the usual ``kill <pid>`` must run the
    launcher's ``finally`` block and give run.sh time to delete its sandbox.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(_signum: int, _frame: object) -> None:
        """Request graceful interruption of the OpenShell process."""
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _run_sandbox_script(
    script_path: Path,
    sandbox_input: Path,
    experiment_dir: Path,
    policy_path: Path,
    runtime_env: Mapping[str, str],
    redacted_values: tuple[str, ...],
) -> str:
    """Run the packaged OpenShell CLI wrapper and retain redacted failure output.

    Tee redacted, merged stdout/stderr to the launcher's stderr as lines arrive,
    while retaining it for a failure log.
    """
    process = subprocess.Popen(  # noqa: S603
        [str(script_path), str(sandbox_input), str(experiment_dir), str(policy_path)],
        env=runtime_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    output: list[str] = []
    redactions = sorted(
        {line for value in redacted_values for line in value.splitlines() if line},
        key=len,
        reverse=True,
    )
    try:
        assert process.stdout is not None
        for line in process.stdout:
            for value in redactions:
                line = line.replace(value, "[REDACTED]")
            displayed = literal(line)
            encoding = getattr(sys.stderr, "encoding", None) or "utf-8"
            sys.stderr.write(displayed.encode(encoding, errors="backslashreplace").decode(encoding))
            sys.stderr.flush()
            output.append(line)
        process.wait()
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
        raise
    stdout = "".join(output)
    if process.returncode != 0:
        log_path = sandbox_input.parent / "host" / "openshell" / "sandbox.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(stdout[-16_384:], encoding="utf-8")
        raise OpenShellLaunchError(
            f"OpenShell Experimenter exited with status {process.returncode}; see redacted sandbox output: {log_path}"
        )
    # Successful output was already emitted above; returning it would make the CLI
    # replay the complete log after the sandbox exits.
    return ""


def _find_repo_root(*starts: Path) -> Path | None:
    for start in starts:
        for candidate in (start, *start.parents):
            if (candidate / "docker-bake.hcl").is_file() and (candidate / "Dockerfile").is_file():
                return candidate
    return None


def _host_platform(machine: str | None = None) -> str:
    normalized = (machine or platform.machine()).strip().lower()
    if normalized in {"aarch64", "arm64"}:
        return "linux/arm64"
    if normalized in {"amd64", "x86_64"}:
        return "linux/amd64"
    raise OpenShellLaunchError(
        f"Unsupported host architecture {normalized!r}; set {PLATFORM_ENV} to linux/arm64 or linux/amd64"
    )


def _normalized_policy_host(hostname: str) -> str:
    """Normalize a URL hostname for an exact OpenShell policy match."""
    try:
        return ipaddress.ip_address(hostname).compressed
    except ValueError:
        try:
            normalized = hostname.encode("idna").decode("ascii").lower()
        except UnicodeError as exc:
            raise OpenShellLaunchError(f"Invalid service hostname: {hostname!r}") from exc
        if not normalized or any(
            not label or len(label) > 63 or label.startswith("-") or label.endswith("-")
            for label in normalized.rstrip(".").split(".")
        ):
            raise OpenShellLaunchError(f"Invalid service hostname: {hostname!r}")
        if any(character not in "abcdefghijklmnopqrstuvwxyz0123456789-." for character in normalized):
            raise OpenShellLaunchError(f"Invalid service hostname: {hostname!r}")
        return normalized.rstrip(".")


def _sandbox_service_endpoint(
    value: str,
    *,
    service_name: str,
    local_http_port: int | None = None,
) -> SandboxServiceEndpoint:
    """Validate and translate one host service URL for sandbox access."""
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise OpenShellLaunchError(f"Invalid {service_name} URL: {value}") from exc
    if parsed.scheme not in {"http", "https"} or parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise OpenShellLaunchError(f"The OpenShell policy requires a root HTTP or HTTPS {service_name} URL")
    if parsed.username is not None or parsed.password is not None:
        raise OpenShellLaunchError(f"{service_name} URL must not contain user information")
    if parsed.hostname is None:
        raise OpenShellLaunchError(f"{service_name} URL must include a hostname")

    source_host = _normalized_policy_host(parsed.hostname)
    is_local = source_host in LOCAL_SERVICE_HOSTS
    policy_host = SANDBOX_HOST_ALIAS if is_local else source_host
    if port is not None:
        service_port = port
    elif is_local and local_http_port is not None:
        service_port = local_http_port
    else:
        service_port = 443 if parsed.scheme == "https" else 80
    if not 1 <= service_port <= 65_535:
        raise OpenShellLaunchError(f"{service_name} URL port must be between 1 and 65535")

    authority_host = f"[{policy_host}]" if ":" in policy_host else policy_host
    sandbox_url = urlunsplit(
        (parsed.scheme, f"{authority_host}:{service_port}", parsed.path, parsed.query, parsed.fragment)
    )
    return SandboxServiceEndpoint(
        url=sandbox_url,
        policy_host=policy_host,
        policy_port=service_port,
        terminate_tls=parsed.scheme == "https",
    )


def _sandbox_otlp_endpoint(value: str) -> SandboxServiceEndpoint:
    """Validate an OTLP collector URL and translate it for sandbox access."""
    try:
        parsed = urlsplit(value)
    except ValueError as exc:
        raise OpenShellLaunchError(f"Invalid OTLP endpoint: {value!r}") from exc
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise OpenShellLaunchError("OTLP_ENDPOINT must not contain user information, a query, or a fragment")

    source_url = urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
    endpoint = _sandbox_service_endpoint(source_url, service_name="OTLP collector")
    translated = urlsplit(endpoint.url)
    return SandboxServiceEndpoint(
        url=urlunsplit((translated.scheme, translated.netloc, parsed.path, "", "")),
        policy_host=endpoint.policy_host,
        policy_port=endpoint.policy_port,
        terminate_tls=endpoint.terminate_tls,
    )


def _render_runtime_policy(
    prepared: PreparedOpenShellRun,
    runtime_env: Mapping[str, str],
    *,
    otlp_endpoint: SandboxServiceEndpoint | None,
) -> Path:
    """Keep filesystem isolation and allow only configured service endpoints."""
    mode = runtime_env.get(POLICY_MODE_ENV, "strict").strip() or "strict"
    names = {"strict": "policy.yaml", "docker-desktop": "policy.docker-desktop.yaml"}
    if mode not in names:
        raise OpenShellLaunchError(f"{POLICY_MODE_ENV} must be strict or docker-desktop")
    template_path = Path(__file__).with_name(names[mode])
    policy = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    networks = policy["network_policies"]
    if otlp_endpoint is None:
        networks.pop("otlp", None)
    else:
        endpoint = networks["otlp"]["endpoints"][0]
        endpoint.update(host=otlp_endpoint.policy_host, port=otlp_endpoint.policy_port)
        if otlp_endpoint.terminate_tls:
            endpoint["tls"] = "terminate"
    manifest = SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text())
    if manifest.model_refs is not None:
        for role, connection in manifest.model_refs.connections().items():
            if connection.api_key_env is None:
                policy_role = role.replace("_", "-")
                profile = _model_provider_profile(connection, f"experimenter-{policy_role}")
                networks[f"model_{role}"] = {
                    "name": f"model-{policy_role}",
                    "endpoints": profile["endpoints"],
                    "binaries": [{"path": binary} for binary in profile["binaries"]],
                }
    policy_dir = prepared.root / "host" / "openshell"
    policy_dir.mkdir(parents=True, exist_ok=True)
    policy_path = policy_dir / "policy.yaml"
    policy_path.write_text(yaml.safe_dump(policy, sort_keys=False), encoding="utf-8")
    return policy_path


def _sandbox_model_connection(connection: ModelConnection) -> ModelConnection:
    try:
        validate_model_connection(connection)
    except ValueError as exc:
        raise OpenShellLaunchError(str(exc)) from exc
    parsed = urlsplit(connection.endpoint)
    endpoint = _sandbox_service_endpoint(urlunsplit((parsed.scheme, parsed.netloc, "", "", "")), service_name="model")
    return replace(connection, endpoint=endpoint.url.rstrip("/") + "/v1")


def _model_provider_profile(connection: ModelConnection, provider_type: str) -> dict:
    parsed = urlsplit(connection.endpoint)
    if parsed.hostname is None:
        raise OpenShellLaunchError("Model endpoint must include a hostname")
    endpoint = {
        "host": _normalized_policy_host(parsed.hostname),
        "port": parsed.port or (443 if parsed.scheme == "https" else 80),
        "protocol": "rest",
        "enforcement": "enforce",
        "rules": [
            {"allow": {"method": "GET", "path": "/v1/models"}},
            {
                "allow": {
                    "method": "POST",
                    "path": "/v1/responses" if connection.client == "responses" else "/v1/chat/completions",
                }
            },
        ],
    }
    if parsed.scheme == "https":
        endpoint["tls"] = "terminate"
    profile = {
        "id": provider_type,
        "display_name": "Experimenter model",
        "description": "Direct optimizer model connection",
        "category": "inference",
        "endpoints": [endpoint],
        "binaries": ["/app/.venv/bin/python", "/app/.venv/bin/python3.13", "/usr/local/bin/python3.13"],
    }
    if connection.api_key_env is not None:
        profile["credentials"] = [
            {
                "name": "api_key",
                "description": "Model bearer token",
                "env_vars": [connection.api_key_env],
                "required": True,
                "auth_style": "bearer",
                "header_name": "authorization",
            }
        ]
        profile["discovery"] = {"credentials": ["api_key"]}
    return profile


def _tool_env(runtime_env: Mapping[str, str], names: frozenset[str]) -> dict[str, str]:
    return {name: runtime_env[name] for name in names if name in runtime_env}


def _run_git(
    git: str,
    root: Path,
    *args: str,
    runtime_env: Mapping[str, str],
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            [git, "-C", str(root), *args],
            capture_output=True,
            text=True,
            env=_tool_env(runtime_env, _GIT_ENV_NAMES),
            check=False,
        )
    except OSError as exc:
        raise OpenShellLaunchError(f"Could not run Git in the runtime source checkout: {root}") from exc


def resolve_runtime_image_source(
    env: Mapping[str, str] | None = None,
) -> RuntimeImageSource | None:
    """Resolve clean committed source before a default-image run creates artifacts."""
    runtime_env = os.environ if env is None else env
    image = runtime_env.get(IMAGE_ENV, "").strip() or DEFAULT_IMAGE
    if image != DEFAULT_IMAGE:
        return None
    root = _find_repo_root(Path(__file__).resolve())
    if root is None:
        raise OpenShellLaunchError("The default runtime image requires an Experimenter source checkout")
    git = shutil.which("git", path=runtime_env.get("PATH"))
    if git is None:
        raise OpenShellLaunchError("The default runtime image requires Git, but its CLI is not on PATH")
    revision = _run_git(git, root, "rev-parse", "HEAD", runtime_env=runtime_env)
    if revision.returncode:
        raise OpenShellLaunchError(f"Could not resolve the runtime source revision from {root}")
    dirty = _run_git(
        git,
        root,
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        ".",
        ":(exclude)experiments/results",
        runtime_env=runtime_env,
    )
    if dirty.returncode:
        raise OpenShellLaunchError(f"Could not inspect the runtime source checkout: {root}")
    if dirty.stdout.strip():
        raise OpenShellLaunchError("Runtime image builds require a clean source checkout; commit the source first")
    return RuntimeImageSource(root=root, revision=revision.stdout.strip())


@contextmanager
def _committed_runtime_checkout(
    source: RuntimeImageSource,
    runtime_env: Mapping[str, str],
) -> Iterator[Path]:
    """Expose exactly one committed tree to Bake, independent of the live checkout."""
    git = shutil.which("git", path=runtime_env.get("PATH"))
    if git is None:
        raise OpenShellLaunchError("The default runtime image requires Git, but its CLI is not on PATH")
    with tempfile.TemporaryDirectory(prefix="experimenter-runtime-") as temporary:
        checkout = Path(temporary) / "source"
        added = _run_git(
            git,
            source.root,
            "worktree",
            "add",
            "--detach",
            str(checkout),
            source.revision,
            runtime_env=runtime_env,
        )
        if added.returncode:
            detail = added.stderr.strip() or added.stdout.strip()
            raise OpenShellLaunchError(f"Could not materialize committed runtime source: {detail}")
        try:
            prefix = _run_git(git, source.root, "rev-parse", "--show-prefix", runtime_env=runtime_env)
            if prefix.returncode:
                raise OpenShellLaunchError("Could not resolve the runtime project's repository path")
            yield checkout / prefix.stdout.strip()
        finally:
            removed = _run_git(
                git,
                source.root,
                "worktree",
                "remove",
                "--force",
                str(checkout),
                runtime_env=runtime_env,
            )
            if removed.returncode:
                _run_git(git, source.root, "worktree", "prune", runtime_env=runtime_env)


def _inspect_runtime_image(
    docker: str,
    image: str,
    selected_platform: str,
    build_env: Mapping[str, str],
) -> str:
    """Return the built image ID after verifying its target platform."""
    inspected = subprocess.run(
        [docker, "image", "inspect", image],
        capture_output=True,
        text=True,
        env=build_env,
        check=False,
    )
    if inspected.returncode:
        raise OpenShellLaunchError(f"Runtime image is unavailable after build: {image}")
    try:
        metadata = json.loads(inspected.stdout)[0]
        if f"{metadata['Os']}/{metadata['Architecture']}" != selected_platform:
            raise OpenShellLaunchError(f"Runtime image platform mismatch: {image}")
        return metadata["Id"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise OpenShellLaunchError(f"Invalid runtime image metadata: {image}") from exc


def _acquire_default_image(
    *,
    docker: str,
    runtime_env: dict[str, str],
    source: RuntimeImageSource,
) -> tuple[str, str]:
    """Build and return the source-scoped default image reference and ID."""
    selected_platform = runtime_env.get(PLATFORM_ENV, "").strip() or _host_platform()
    if selected_platform not in {"linux/arm64", "linux/amd64"}:
        raise OpenShellLaunchError(f"{PLATFORM_ENV} must be linux/arm64 or linux/amd64")
    tag = f"{source.revision}-{selected_platform.replace('/', '-')}"
    reference = f"local/experimenter:{tag}"
    build_env = {
        **_tool_env(runtime_env, _DOCKER_ENV_NAMES),
        "IMAGE_REGISTRY": "local",
        "BAKE_TAG": tag,
        "BUILD_ARCH": selected_platform,
    }
    with _committed_runtime_checkout(source, runtime_env) as checkout:
        built = subprocess.run(  # noqa: S603
            [
                docker,
                "buildx",
                "bake",
                "-f",
                "docker-bake.hcl",
                "experimenter-docker",
                "--load",
            ],
            cwd=checkout,
            env=build_env,
            check=False,
        )
    if built.returncode != 0:
        raise OpenShellLaunchError(f"Could not build {reference!r} for {selected_platform}")
    return reference, _inspect_runtime_image(docker, reference, selected_platform, build_env)


def _bridge_ready(url: str) -> bool:
    try:
        return httpx.get(f"{url.rstrip('/')}/health/ready", timeout=1.0).status_code == 200
    except httpx.HTTPError:
        return False


def _host_bridge_url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.hostname != "host.openshell.internal":
        return value
    port_suffix = f":{parsed.port}" if parsed.port is not None else ""
    return urlunsplit((parsed.scheme, f"127.0.0.1{port_suffix}", parsed.path, parsed.query, parsed.fragment))


def _reserve_bridge_socket(bind_host: str, port: int) -> socket.socket:
    """Reserve the listening socket until the child inherits it."""
    listener = socket.socket(socket.AF_INET6 if ":" in bind_host else socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((bind_host, port))
        listener.listen(128)
    except OSError as exc:
        listener.close()
        raise OpenShellLaunchError(
            f"Cannot bind Harbor bridge at {bind_host} port {port}: {exc}. "
            f"Unset {BRIDGE_PORT_ENV} for an automatic port, or select an available explicit port."
        ) from exc
    return listener


def _bridge_port(runtime_env: Mapping[str, str]) -> int:
    """Return the configured private bridge port, validating its TCP range."""
    configured = runtime_env.get(BRIDGE_PORT_ENV, "").strip()
    if not configured:
        return 0
    try:
        port = int(configured)
    except ValueError as exc:
        raise OpenShellLaunchError(f"{BRIDGE_PORT_ENV} must be an integer from 1 to 65535") from exc
    if not 1 <= port <= 65_535:
        raise OpenShellLaunchError(f"{BRIDGE_PORT_ENV} must be an integer from 1 to 65535")
    return port


def _bridge_max_concurrent_evaluations(runtime_env: Mapping[str, str]) -> int:
    """Return how many Harbor evaluations may run at once, validating its range.

    A candidate cohort is evaluated with one Harbor job per candidate, and those
    jobs run concurrently by default. When the AUT is a single inference server,
    each additional concurrent job multiplies the trials contending for its
    execution batch, which only queues and inflates per-call latency. Setting
    this to 1 serializes the cohort so one job at a time owns that budget.
    """
    configured = runtime_env.get(BRIDGE_MAX_EVALUATIONS_ENV, "").strip()
    if not configured:
        return DEFAULT_BRIDGE_MAX_EVALUATIONS
    try:
        value = int(configured)
    except ValueError as exc:
        raise OpenShellLaunchError(f"{BRIDGE_MAX_EVALUATIONS_ENV} must be an integer from 1 to 8") from exc
    if not 1 <= value <= 8:
        raise OpenShellLaunchError(f"{BRIDGE_MAX_EVALUATIONS_ENV} must be an integer from 1 to 8")
    return value


def _bridge_setup_cache(runtime_env: Mapping[str, str]) -> Path | None:
    """Return the resolved host directory used to share setup artifacts."""
    configured = runtime_env.get(BRIDGE_SETUP_CACHE_ENV, "").strip()
    if not configured:
        return None
    cache = Path(configured).expanduser().resolve()
    if cache.exists() and not cache.is_dir():
        raise OpenShellLaunchError(f"{BRIDGE_SETUP_CACHE_ENV} must name a directory")
    return cache


def _bridge_max_concurrent_agent_setups(runtime_env: Mapping[str, str]) -> int | None:
    """Return the optional candidate-agent install limit."""
    configured = runtime_env.get(BRIDGE_MAX_AGENT_SETUPS_ENV, "").strip()
    if not configured:
        return None
    try:
        value = int(configured)
    except ValueError as exc:
        raise OpenShellLaunchError(f"{BRIDGE_MAX_AGENT_SETUPS_ENV} must be a non-negative integer") from exc
    if value < 0:
        raise OpenShellLaunchError(f"{BRIDGE_MAX_AGENT_SETUPS_ENV} must be a non-negative integer")
    return value or None


def _bridge_probe_url(bind_host: str, port: int) -> str:
    if bind_host == "0.0.0.0":
        return f"http://127.0.0.1:{port}"
    if bind_host == "::":
        return f"http://[::1]:{port}"
    authority = f"[{bind_host}]" if ":" in bind_host and not bind_host.startswith("[") else bind_host
    return f"http://{authority}:{port}"


def _render_bridge_provider_profile(
    prepared: PreparedOpenShellRun,
    bridge_url: str,
    provider_type: str,
    profile_dir: Path | None = None,
) -> Path:
    """Render the bridge provider profile for its sandbox-visible endpoint."""
    endpoint = _sandbox_service_endpoint(bridge_url, service_name="Harbor bridge")
    template_path = Path(__file__).with_name("provider-profiles") / "experimenter-harbor-bridge.yaml"
    try:
        template = template_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise OpenShellLaunchError(f"Could not read Harbor bridge provider profile: {template_path}") from exc
    host_marker = f"  - host: {SANDBOX_HOST_ALIAS}\n"
    port_marker = f"    port: {DEFAULT_BRIDGE_PORT}\n"
    type_marker = "id: experimenter-harbor-bridge\n"
    if template.count(type_marker) != 1 or template.count(host_marker) != 1 or template.count(port_marker) != 1:
        raise OpenShellLaunchError(f"Packaged Harbor bridge provider has an unexpected endpoint: {template_path}")
    rendered = template.replace(type_marker, f"id: {provider_type}\n", 1)
    rendered = rendered.replace(host_marker, f'  - host: "{endpoint.policy_host}"\n', 1)
    rendered = rendered.replace(port_marker, f"    port: {endpoint.policy_port}\n", 1)
    if endpoint.terminate_tls:
        protocol_marker = "    protocol: rest\n"
        rendered = rendered.replace(protocol_marker, f"{protocol_marker}    tls: terminate\n", 1)
    profile_dir = profile_dir or prepared.root / "host" / "provider-profiles"
    profile_dir.mkdir(parents=True, exist_ok=True)
    profile_path = profile_dir / template_path.name
    profile_path.write_text(rendered, encoding="utf-8")
    return profile_path


def _render_coding_provider_profile(
    prepared: PreparedOpenShellRun, base_url: str, provider_type: str, profile_dir: Path | None = None
) -> Path:
    """Render the fixed coding agent's OpenAI-compatible provider profile."""
    parsed = urlsplit(base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise OpenShellLaunchError(f"Invalid coding-agent inference URL: {base_url}")
    if parsed.path.rstrip("/") != "/v1":
        raise OpenShellLaunchError("Coding-agent inference URL must end in /v1")
    host = _normalized_policy_host(parsed.hostname)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    template_path = Path(__file__).with_name("provider-profiles") / "experimenter-coding-agent-inference.yaml"
    profile = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    endpoints = profile.get("endpoints") if isinstance(profile, dict) else None
    if not isinstance(endpoints, list) or len(endpoints) != 1 or not isinstance(endpoints[0], dict):
        raise OpenShellLaunchError(f"Packaged coding-agent provider must declare exactly one endpoint: {template_path}")
    # The template's host is a placeholder; only id, host, port and TLS depend on the run.
    endpoint = endpoints[0]
    profile["id"] = provider_type
    endpoint["host"] = host
    endpoint["port"] = port
    if parsed.scheme == "http":
        endpoint.pop("tls", None)
    rendered = yaml.safe_dump(profile, sort_keys=False)
    profile_dir = profile_dir or prepared.root / "host" / "provider-profiles"
    profile_dir.mkdir(parents=True, exist_ok=True)
    profile_path = profile_dir / template_path.name
    profile_path.write_text(rendered, encoding="utf-8")
    return profile_path


def _validate_runtime_settings(runtime_env: Mapping[str, str]) -> None:
    """Require credentials and transport only for the optional coding provider.

    Optimizer connections are validated from the manifest. Evaluated-agent
    settings belong to its declared environment, including agents without LLMs.
    """
    if not runtime_env.get("EXPERIMENTER_CODING_AGENT_MODEL"):
        return
    required = ("INFERENCE_API_KEY", "EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL")
    missing = [name for name in required if not runtime_env.get(name)]
    if missing:
        raise OpenShellLaunchError("Missing required OpenShell runtime settings: " + ", ".join(missing))


def _normalize_runtime_settings(runtime_env: dict[str, str]) -> None:
    """Translate the benchmark contract's legacy inference endpoint key."""
    if not runtime_env.get("INFERENCE_API_BASE") and (legacy_base := runtime_env.get("INFERENCE_BASE_URL", "").strip()):
        runtime_env["INFERENCE_API_BASE"] = legacy_base


def _configure_providers(prepared: PreparedOpenShellRun, runtime_env: dict[str, str]) -> None:
    script_path = Path(__file__).with_name("configure-providers.sh")
    if not script_path.is_file():
        raise OpenShellLaunchError(f"Packaged provider setup is missing: {script_path}")
    profile_root = prepared.root / "host" / "provider-profiles"
    profile_root.mkdir(parents=True, exist_ok=True)
    profile_dir = Path(tempfile.mkdtemp(prefix="run-", dir=profile_root))
    profile_path = _render_bridge_provider_profile(
        prepared,
        runtime_env[BRIDGE_URL_ENV],
        runtime_env[BRIDGE_PROVIDER_TYPE_ENV],
        profile_dir,
    )
    runtime_env["EXPERIMENTER_PROVIDER_PROFILE_DIR"] = str(profile_path.parent)
    runtime_env["EXPERIMENTER_HARBOR_BRIDGE_PROVIDER_PROFILE"] = str(profile_path)
    if runtime_env.get("EXPERIMENTER_CODING_AGENT_MODEL"):
        coding_profile = _render_coding_provider_profile(
            prepared,
            runtime_env["EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL"],
            runtime_env[CODING_PROVIDER_TYPE_ENV],
            profile_dir,
        )
        runtime_env["EXPERIMENTER_CODING_AGENT_PROVIDER_PROFILE"] = str(coding_profile)
    provider_env = {
        name: value
        for name, value in runtime_env.items()
        if name
        in {
            "PATH",
            "HOME",
            "XDG_CONFIG_HOME",
            "XDG_RUNTIME_DIR",
            "DBUS_SESSION_BUS_ADDRESS",
            "OPENSHELL_GATEWAY_ENDPOINT",
        }
    }
    provider_env.update(
        {
            BRIDGE_TOKEN_ENV: runtime_env[BRIDGE_TOKEN_ENV],
            BRIDGE_PROVIDER_ENV: runtime_env[BRIDGE_PROVIDER_ENV],
            BRIDGE_PROVIDER_TYPE_ENV: runtime_env[BRIDGE_PROVIDER_TYPE_ENV],
            "EXPERIMENTER_PROVIDER_PROFILE_DIR": runtime_env["EXPERIMENTER_PROVIDER_PROFILE_DIR"],
            "EXPERIMENTER_HARBOR_BRIDGE_PROVIDER_PROFILE": runtime_env["EXPERIMENTER_HARBOR_BRIDGE_PROVIDER_PROFILE"],
        }
    )
    manifest = SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text())
    unique_models: dict[ModelConnection, str] = {}
    if manifest.model_refs is not None:
        for role, connection in manifest.model_refs.connections().items():
            unique_models.setdefault(connection, role)
    model_roles = list(unique_models.values())
    runtime_env["EXPERIMENTER_MODEL_ROLES"] = " ".join(role.upper() for role in model_roles)
    provider_env["EXPERIMENTER_MODEL_ROLES"] = runtime_env["EXPERIMENTER_MODEL_ROLES"]
    for connection, role in unique_models.items():
        if connection.api_key_env is None:
            continue
        prefix = f"EXPERIMENTER_{role.upper()}"
        provider_role = role.replace("_", "-")
        provider = runtime_env.setdefault(f"{prefix}_PROVIDER", f"exp-{provider_role}-{secrets.token_hex(4)}")
        profile = _model_provider_profile(connection, provider)
        path = profile_path.parent / f"{provider}.yaml"
        path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
        provider_env[f"{prefix}_PROVIDER"] = provider
        provider_env[f"{prefix}_CREDENTIAL_ENV"] = connection.api_key_env
        provider_env[connection.api_key_env] = runtime_env[connection.api_key_env]
    for name in (CODING_PROVIDER_ENV, CODING_PROVIDER_TYPE_ENV, "EXPERIMENTER_CODING_AGENT_PROVIDER_PROFILE"):
        if name in runtime_env:
            provider_env[name] = runtime_env[name]
    if runtime_env.get(CODING_PROVIDER_ENV):
        provider_env["INFERENCE_API_KEY"] = runtime_env["INFERENCE_API_KEY"]
    completed = subprocess.run([str(script_path)], env=provider_env, check=False)  # noqa: S603
    if completed.returncode != 0:
        raise OpenShellLaunchError("Could not configure the Experimenter OpenShell providers")


def _delete_bridge_provider(openshell: str, runtime_env: Mapping[str, str]) -> bool:
    provider = runtime_env.get(BRIDGE_PROVIDER_ENV)
    provider_type = runtime_env.get(BRIDGE_PROVIDER_TYPE_ENV)
    if not provider or not provider_type:
        return False
    provider_delete = subprocess.run(  # noqa: S603
        [openshell, "provider", "delete", provider],
        env=runtime_env,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    profile_delete = subprocess.run(  # noqa: S603
        [openshell, "provider", "profile", "delete", provider_type],
        env=runtime_env,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deleted = provider_delete.returncode == 0 and profile_delete.returncode == 0
    for role in runtime_env.get("EXPERIMENTER_MODEL_ROLES", "DEFAULT").split():
        provider = runtime_env.get(f"EXPERIMENTER_{role}_PROVIDER")
        if provider:
            for args in (("provider", "delete", provider), ("provider", "profile", "delete", provider)):
                result = subprocess.run(
                    [openshell, *args],
                    env=runtime_env,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                deleted = result.returncode == 0 and deleted
    if (coding_provider := runtime_env.get(CODING_PROVIDER_ENV)) and (
        coding_provider_type := runtime_env.get(CODING_PROVIDER_TYPE_ENV)
    ):
        coding_delete = subprocess.run(
            [openshell, "provider", "delete", coding_provider],
            env=runtime_env,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        coding_profile_delete = subprocess.run(
            [openshell, "provider", "profile", "delete", coding_provider_type],
            env=runtime_env,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deleted = deleted and coding_delete.returncode == 0 and coding_profile_delete.returncode == 0
    return deleted


def launch_openshell_run(
    prepared: PreparedOpenShellRun,
    *,
    experiment_dir: Path,
    env: Mapping[str, str] | None = None,
    runtime_image_source: RuntimeImageSource | None = None,
) -> OpenShellLaunchResult:
    """Launch with sandbox-only settings, preserving the host manifest for resume."""
    manifest = SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text(encoding="utf-8"))
    strategy_name = (
        "coding-agent-control"
        if manifest.coding_agent is not None
        else resolve_strategy_metadata(manifest.config.strategy)[0]
    )
    recovered = recover_completed_openshell_output(experiment_dir, strategy_name=strategy_name)
    if recovered is not None:
        metadata = read_openshell_launch_metadata(experiment_dir)
        return OpenShellLaunchResult(
            output=cast(str, recovered.summary), image=cast(str, metadata["image"]), image_id=metadata["image_id"]
        )
    validate_openshell_checkpoint(experiment_dir, config=manifest.config, coding_agent=manifest.coding_agent)
    staging_root = prepared.root / "host"
    staging_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sandbox-input-", dir=staging_root) as directory:
        sandbox_input = Path(directory) / "input"
        shutil.copytree(prepared.sandbox_input, sandbox_input)
        staged = replace(
            prepared,
            sandbox_input=sandbox_input,
            manifest_path=sandbox_input / prepared.manifest_path.relative_to(prepared.sandbox_input),
        )
        return _launch_openshell_run(
            staged, experiment_dir=experiment_dir, env=env, runtime_image_source=runtime_image_source
        )


def _launch_openshell_run(
    prepared: PreparedOpenShellRun,
    *,
    experiment_dir: Path,
    env: Mapping[str, str] | None = None,
    runtime_image_source: RuntimeImageSource | None = None,
) -> OpenShellLaunchResult:
    """Run the prepared manifest in OpenShell; never call Experimenter locally."""
    runtime_env = dict(os.environ if env is None else env)
    _normalize_runtime_settings(runtime_env)
    runtime_env["EXPERIMENTER_CLI_FORMAT"] = "plain"
    runtime_env["EXPERIMENTER_CLI_QUIET"] = "1" if presentation().options.quiet else "0"
    manifest = SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text())
    if manifest.model_refs is not None:
        refs = manifest.model_refs
        connections: dict[str, ModelConnection] = {}
        translated_connections: dict[ModelConnection, ModelConnection] = {}
        for role, connection in refs.connections().items():
            if connection not in translated_connections:
                translated_connection = _sandbox_model_connection(connection)
                if connection.api_key_env is not None:
                    credential = runtime_env.get(connection.api_key_env)
                    if not credential:
                        raise OpenShellLaunchError(
                            "Configured model credential environment variable is missing or empty"
                        )
                    # Share an alias only for identical complete connections. Different
                    # connections using one host key still need separate provider envs.
                    credential_env = f"EXPERIMENTER_{role.upper()}_MODEL_TOKEN"
                    runtime_env[credential_env] = credential
                    translated_connection = replace(translated_connection, api_key_env=credential_env)
                translated_connections[connection] = translated_connection
            connections[role] = translated_connections[connection]
        translated = ConfiguredModelRefs(
            default=connections["default"],
            overrides={role: connections[role] for role in refs.overrides},
        )
        manifest = manifest.model_copy(update={"model_refs": translated})
    openshell = shutil.which("openshell", path=runtime_env.get("PATH"))
    if openshell is None:
        raise OpenShellLaunchError("OpenShell is required for `experimenter run`, but its CLI is not on PATH")
    if shutil.which("rsync", path=runtime_env.get("PATH")) is None:
        raise OpenShellLaunchError(
            "rsync is required for incremental OpenShell output synchronization, but its CLI is not on PATH"
        )
    if shutil.which("ssh", path=runtime_env.get("PATH")) is None:
        raise OpenShellLaunchError(
            "ssh is required for incremental OpenShell output synchronization, but its CLI is not on PATH"
        )
    image = runtime_env.get(IMAGE_ENV, "").strip() or DEFAULT_IMAGE
    image_id = None
    if image == DEFAULT_IMAGE:
        docker = shutil.which("docker", path=runtime_env.get("PATH"))
        if docker is None:
            raise OpenShellLaunchError(
                f"Default image {image!r} requires Docker for local discovery/build; set {IMAGE_ENV} "
                "to an image available to the OpenShell gateway"
            )
        runtime_image_source = runtime_image_source or resolve_runtime_image_source(runtime_env)
        if runtime_image_source is None:
            raise OpenShellLaunchError("Default runtime image source was not resolved")
        image, image_id = _acquire_default_image(
            docker=docker,
            runtime_env=runtime_env,
            source=runtime_image_source,
        )
    runtime_env[IMAGE_ENV] = image
    if manifest.model_refs is not None:
        prepared.manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    sandbox_otlp_endpoint = None
    if otlp_endpoint := runtime_env.get("OTLP_ENDPOINT", "").strip():
        sandbox_otlp_endpoint = _sandbox_otlp_endpoint(otlp_endpoint)
        runtime_env["OTLP_ENDPOINT"] = sandbox_otlp_endpoint.url
    policy_path = _render_runtime_policy(
        prepared,
        runtime_env,
        otlp_endpoint=sandbox_otlp_endpoint,
    )
    runtime_env["EXPERIMENTER_OUTPUT_DIR"] = str(experiment_dir.expanduser().resolve())
    runtime_env.setdefault(BRIDGE_PROVIDER_ENV, f"experimenter-bridge-{secrets.token_hex(4)}")
    runtime_env.setdefault(BRIDGE_PROVIDER_TYPE_ENV, runtime_env[BRIDGE_PROVIDER_ENV])
    if runtime_env.get("EXPERIMENTER_CODING_AGENT_MODEL"):
        runtime_env.setdefault(CODING_PROVIDER_ENV, f"experimenter-coding-model-{secrets.token_hex(4)}")
        runtime_env.setdefault(CODING_PROVIDER_TYPE_ENV, runtime_env[CODING_PROVIDER_ENV])
    else:
        runtime_env.pop(CODING_PROVIDER_ENV, None)
        runtime_env.pop(CODING_PROVIDER_TYPE_ENV, None)
    _validate_runtime_settings(runtime_env)
    # Cover provider setup as well as the sandbox process. A SIGTERM at either
    # point must release the sandbox, provider, and bridge.
    with _graceful_sigterm():
        bridge = HarborBridge.start(prepared=prepared, runtime_env=runtime_env)
        providers_attempted = False
        run_completed = False
        try:
            providers_attempted = True
            _configure_providers(prepared, runtime_env)
            script_path = Path(__file__).with_name("run.sh")
            # Save the actual image and policy before launch so recovery and
            # benchmark retries report what ran, even if current settings change.
            metadata_path = prepared.root / "host" / "launch.json"
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            metadata = OpenShellLaunchMetadata.model_validate(
                {
                    "image": image,
                    "image_id": image_id,
                    "policy_mode": runtime_env.get(POLICY_MODE_ENV, "strict").strip() or "strict",
                }
            )
            # Replace the file atomically so readers never see partial JSON.
            temporary = metadata_path.with_name(".launch.json.tmp")
            try:
                temporary.write_text(metadata.model_dump_json(indent=2) + "\n", encoding="utf-8")
                temporary.replace(metadata_path)
            finally:
                temporary.unlink(missing_ok=True)
            output = _run_sandbox_script(
                script_path,
                prepared.sandbox_input,
                experiment_dir.expanduser().resolve(),
                policy_path,
                runtime_env,
                tuple(prepared.agent_env.values()),
            )
            run_completed = True
            return OpenShellLaunchResult(output=output, image=image, image_id=image_id)
        finally:
            try:
                provider_deleted = not providers_attempted or _delete_bridge_provider(openshell, runtime_env)
            finally:
                bridge.stop()
            if not provider_deleted:
                message = f"Could not delete ephemeral OpenShell provider {runtime_env[BRIDGE_PROVIDER_ENV]!r}"
                if run_completed:
                    raise OpenShellLaunchError(message)
                presentation().warning(message)
