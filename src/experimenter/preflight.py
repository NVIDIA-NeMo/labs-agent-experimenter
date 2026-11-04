# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preflight checks: four natural-signature suites, two presentations (auto-run + doctor).

Read-only. Certain-failure conditions are ``severity="required"`` (the main
flow hard-errors on them); environment probes that can false-negative are
``severity="advisory"`` (warn and continue). Doctor prints everything.
"""

import asyncio
import importlib.util
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from experimenter.experimenter.components.evaluator.dataset_layout import (
    TASK_CONFIG_FILENAME,
    find_task_dirs,
    is_task_dir,
)
from experimenter.experimenter.components.evaluator.entrypoint import (
    DEFAULT_AGENT_IMPORT_PATH,
    find_entrypoint_module,
    split_import_path,
)
from experimenter.experimenter.components.repository import (
    _redact_url,
    looks_like_git,
    split_agent_source_uri,
    split_git_ref,
)
from experimenter.model_clients import configured_model_refs, resolve_model_clients
from experimenter.profile import AgentProfile, resolve_profile_path
from experimenter.resolve import ResolveError, classify_dataset_value

CheckStatus = Literal["pass", "warn", "fail"]
CheckSeverity = Literal["required", "advisory"]


class CheckResult(BaseModel):
    """One required or advisory readiness check."""

    name: str = Field(description="Stable identifier for this readiness check.")
    group: str = Field(description="Report section containing related checks.")
    status: CheckStatus = Field(description="Whether the check passed, warned, or failed.")
    severity: CheckSeverity = Field(description="Whether failure blocks execution or is advisory.")
    message: str = Field(description="Human-readable result of the check.")
    hint: str | None = Field(default=None, description="Suggested action for a warning or failure.")


def make_check_result(
    name: str,
    group: str,
    ok: bool,
    severity: CheckSeverity,
    pass_message: str,
    fail_message: str,
    *,
    hint: str | None = None,
) -> CheckResult:
    """Build a passing, blocking, or advisory result from a boolean probe."""
    if ok:
        status: CheckStatus = "pass"
    elif severity == "required":
        status = "fail"
    else:
        status = "warn"
    return CheckResult(
        name=name,
        group=group,
        status=status,
        severity=severity,
        message=pass_message if ok else fail_message,
        hint=None if ok else hint,
    )


def format_report(results: list[CheckResult]) -> str:
    """Format checks into deterministic grouped terminal output."""
    marks: dict[CheckStatus, str] = {"pass": "✓", "warn": "⚠", "fail": "✗"}
    lines: list[str] = []
    for group in sorted({result.group for result in results}):
        lines.append(group.capitalize())
        for result in (item for item in results if item.group == group):
            lines.append(f"  {marks[result.status]} {result.message}")
            if result.hint and result.status != "pass":
                lines.append(f"      hint: {result.hint}")
    return "\n".join(lines)


def required_failures(results: list[CheckResult]) -> list[CheckResult]:
    """Return required failures that block a command."""
    return [result for result in results if result.status == "fail" and result.severity == "required"]


def advisories(results: list[CheckResult]) -> list[CheckResult]:
    """Return non-blocking warnings."""
    return [result for result in results if result.status == "warn"]


_SKELETON_HINT = (
    "Create optimizer.yaml next to your agent:\n  agent: <name>\n  datasets:\n    train: ./path\n    validation: ./path"
)


def _default_run_cmd(argv: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=15, check=False)
    except FileNotFoundError as exc:
        return 127, str(exc)
    except subprocess.TimeoutExpired:
        return 124, ""
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def _default_http_ok(url: str) -> bool:
    try:
        return httpx.get(url, timeout=5, follow_redirects=True).status_code < 500
    except Exception:
        # Boolean reachability probe: any failure (including a malformed URL,
        # which raises httpx.InvalidURL, not HTTPError) means "not reachable".
        return False


class Probes(BaseModel):
    """Injectable system probes; defaults hit the real system."""

    model_config = {"arbitrary_types_allowed": True}

    run_cmd: Callable[[list[str]], tuple[int, str]] = _default_run_cmd
    http_ok: Callable[[str], bool] = _default_http_ok


def check_profile(profile: AgentProfile | None, profile_error: str | None) -> list[CheckResult]:
    """Profile presence/parse check. Doctor-only on purpose: the auto path
    announces a present profile via the loader, and a missing one is fine
    when flags fully specify the run."""
    if profile_error is not None:
        return [
            CheckResult(
                name="profile-parse",
                group="profile",
                status="fail",
                severity="required",
                message=profile_error,
                hint=_SKELETON_HINT,
            )
        ]
    if profile is None:
        return [
            CheckResult(
                name="profile-found",
                group="profile",
                status="fail",
                severity="required",
                message="no optimizer.yaml found (searched cwd and parents)",
                hint=_SKELETON_HINT,
            )
        ]
    return [
        CheckResult(
            name="profile-found",
            group="profile",
            status="pass",
            severity="required",
            message=f"profile for agent {profile.agent!r} at {profile.profile_dir}",
        )
    ]


def check_environment(
    *,
    profile: AgentProfile | None,
    probes: Probes | None = None,
) -> list[CheckResult]:
    """Check direct model configuration, Docker, and Harbor before a run."""
    p = probes or Probes()
    results = check_models()
    code, _ = p.run_cmd(["docker", "info"])
    results.append(
        make_check_result(
            "docker",
            "runtime",
            code == 0,
            "required",
            "docker daemon running",
            "docker daemon not running",
            hint="start Docker; Harbor evaluation requires it",
        )
    )
    has_harbor = importlib.util.find_spec("harbor") is not None
    results.append(
        make_check_result(
            "harbor-import",
            "runtime",
            has_harbor,
            "required",
            "harbor importable",
            "harbor not importable",
            hint="uv sync",
        )
    )
    return results


def check_models() -> list[CheckResult]:
    """Check that direct model connections are configured."""
    try:
        refs = configured_model_refs()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        return [
            CheckResult(
                name="agent-models",
                group="models",
                status="fail",
                severity="required",
                message=str(exc),
                hint="configure EXPERIMENTER_DEFAULT_MODEL and EXPERIMENTER_DEFAULT_ENDPOINT",
            )
        ]
    return [
        CheckResult(
            name="agent-models",
            group="models",
            status="pass",
            severity="required",
            message="; ".join(f"{role}={connection.model}" for role, connection in refs.connections().items()),
        )
    ]


async def check_model_connectivity(*, timeout_seconds: float = 20) -> list[CheckResult]:
    """Send one small request per distinct connection, then close the clients.

    Opt-in because these requests use provider quota. Never include exception
    bodies in the report: a provider or proxy may echo credential material.
    """
    try:
        clients = await resolve_model_clients()
    except Exception as exc:
        return [
            CheckResult(
                name="model-connectivity",
                group="models",
                status="fail",
                severity="required",
                message=f"Client initialization failed ({type(exc).__name__})",
                hint="check the direct model configuration and credential variables",
            )
        ]
    results: list[CheckResult] = []
    checked: dict[int, tuple[bool, str]] = {}
    try:
        for role, client in {"default": clients.default, **clients.overrides}.items():
            if id(client) not in checked:
                try:
                    await asyncio.wait_for(
                        client.acall([{"role": "user", "content": "Reply OK."}], max_tokens=128, num_retries=0),
                        timeout=timeout_seconds,
                    )
                    checked[id(client)] = (True, "model answered a test request")
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    code = f"; HTTP {status}" if isinstance(status, int) else ""
                    checked[id(client)] = (False, f"Test request failed ({type(exc).__name__}{code})")
            passed, message = checked[id(client)]
            results.append(
                CheckResult(
                    name=f"model-connectivity-{role}",
                    group="models",
                    status="pass" if passed else "fail",
                    severity="required",
                    message=message,
                    hint=None if passed else "check endpoint, served model, protocol, and credential access",
                )
            )
    finally:
        await clients.aclose()
    return results


def check_artifacts(
    profile: AgentProfile | None,
    *,
    agent_source: str | None = None,
    evaluator: dict | None = None,
    probes: Probes | None = None,
) -> list[CheckResult]:
    """Check agent source and candidate persistence prerequisites.

    The optional effective-value kwargs replace the profile-derived values when
    provided: the auto path passes its RESOLVED inputs so checks validate what
    the run will actually use (flags/--config may have overridden the profile),
    while doctor passes nothing because there the profile values are the
    effective ones. A profileless auto path supplies all effective values
    directly. No dataset checks here: the
    experiment flow's resolved dataset URIs are proven-existing by construction,
    so dataset validation lives only in check_datasets (doctor).
    """
    p = probes or Probes()
    results: list[CheckResult] = []
    results += _check_agent_source(profile, p, agent_source=agent_source, evaluator=evaluator)
    return results


def check_datasets(profile: AgentProfile) -> list[CheckResult]:
    """Classify and validate the profile's train/validation dataset refs
    (path-exists / registry-ref pass). Doctor-only: the experiment flow
    resolves its datasets, which proves they exist.

    Existing is not enough to evaluate: Harbor reads the task directories a
    dataset holds, so a directory holding none fails the run.
    """
    results: list[CheckResult] = []
    for label, value in (("train", profile.datasets.train), ("validation", profile.datasets.validation)):
        try:
            kind = classify_dataset_value(value, profile.profile_dir, registry_url=profile.datasets.registry_url)
        except ResolveError as exc:
            results.append(
                CheckResult(
                    name=f"dataset-{label}", group="artifacts", status="fail", severity="required", message=str(exc)
                )
            )
            continue
        if kind == "path":
            results.append(_check_dataset_path(label, resolve_profile_path(value, profile.profile_dir)))
        else:
            results.append(
                CheckResult(
                    name=f"dataset-{label}",
                    group="artifacts",
                    status="pass",
                    severity="required",
                    message=f"{label}: registry ref {value!r}, resolved at run time",
                )
            )
    return results


def _check_dataset_path(label: str, path: Path) -> CheckResult:
    """Check one resolved local dataset directory for the tasks a run evaluates."""
    if not path.is_dir():
        return CheckResult(
            name=f"dataset-{label}",
            group="artifacts",
            status="fail",
            severity="required",
            message=(
                f"{label} dataset path is not a directory: {path}"
                if path.exists()
                else f"{label} dataset path missing: {path}"
            ),
        )
    has_tasks = bool(find_task_dirs(path))
    return make_check_result(
        f"dataset-{label}",
        "artifacts",
        has_tasks,
        "required",
        f"{label} dataset at {path}",
        f"{label} dataset holds no task directories: {path}",
        hint=(
            f"{path} is itself a task directory; point {label} at the directory holding it"
            if is_task_dir(path)
            else f"each task is a subdirectory with a {TASK_CONFIG_FILENAME}"
        ),
    )


def _check_agent_source(
    profile: AgentProfile | None,
    p: Probes,
    *,
    agent_source: str | None = None,
    evaluator: dict | None = None,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    source = agent_source or (profile.agent_source if profile is not None else None)
    repo: str | None = None
    if source is not None and looks_like_git(source):
        try:
            core, _ = split_agent_source_uri(source)  # drop the #path fragment
        except ValueError as exc:
            return [
                CheckResult(
                    name="agent-source-path",
                    group="agent-source",
                    status="fail",
                    severity="required",
                    message=str(exc),
                    hint="use a normalized relative POSIX path without traversal, pathspecs, or .git components",
                )
            ]
        repo, _ = split_git_ref(core)  # drop the @ref pin (splits on ".git@", so ssh://git@host survives)
    elif source is not None:
        base_dir = profile.profile_dir if profile is not None else Path.cwd()
        path = resolve_profile_path(source, base_dir)
        results.append(
            make_check_result(
                "agent-source-dir",
                "agent-source",
                path.is_dir(),
                "required",
                f"agent source at {path}",
                f"agent source dir missing: {path}",
            )
        )
        if path.is_dir():
            results.append(_check_agent_entrypoint(path, evaluator))
    git_available = True
    if repo is not None:
        git_code, _ = p.run_cmd(["git", "--version"])
        git_available = git_code == 0
        results.append(
            make_check_result(
                "git-installed",
                "agent-source",
                git_available,
                "required",
                "git is available",
                "'git' is not available but the agent source requires it",
                hint="install git, or use a local agent source",
            )
        )
    if repo is not None and git_available:
        code, _ = p.run_cmd(["git", "ls-remote", repo])
        safe_repo = _redact_url(repo)
        failure_message = (
            f"git ls-remote timed out for {safe_repo}"
            if code == 124
            else f"git ls-remote failed for {safe_repo} (exit status {code})"
        )
        results.append(
            make_check_result(
                "agent-source-git",
                "agent-source",
                code == 0,
                "advisory",
                f"git source reachable: {safe_repo}",
                failure_message,
                hint="could not reach the git remote; the run will fail at clone time if this persists",
            )
        )
    return results


def _check_agent_entrypoint(agent_dir: Path, evaluator: dict | None) -> CheckResult:
    """Resolve the evaluator's entrypoint inside a local agent directory.

    The evaluator imports it from that directory alone, so an entrypoint it
    cannot find there fails every trial of every candidate.
    """
    configured = (evaluator or {}).get("import_path")
    import_path = DEFAULT_AGENT_IMPORT_PATH if configured is None else str(configured)
    try:
        module_name, attribute = split_import_path(import_path)
    except ValueError as exc:
        return CheckResult(
            name="agent-entrypoint",
            group="agent-source",
            status="fail",
            severity="required",
            message=f"evaluator import_path {import_path!r} is unusable: {exc}",
            hint="set evaluator.import_path in the experiment config to <module>:<attribute>",
        )
    found = find_entrypoint_module(agent_dir, module_name)
    expected = Path(*module_name.split("."))
    return make_check_result(
        "agent-entrypoint",
        "agent-source",
        found is not None,
        "required",
        f"evaluator entrypoint {import_path} at {found}",
        f"evaluator cannot import {module_name!r} from the agent source: {agent_dir}",
        hint=(
            f"add {expected}.py defining {attribute} to the agent directory, "
            "or point evaluator.import_path in the experiment config at the module you have"
        ),
    )
