# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run reproducible Experimenter benchmarks from a versioned YAML contract."""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import yaml

from experimenter.harbor_bridge.baseline_reuse import BASELINE_REUSE_REQUIRED
from experimenter.openshell.launcher import BRIDGE_MAX_EVALUATIONS_ENV, _graceful_sigterm
from experimenter.processes import run_process

from .config import load_experiment_config
from .environment import ENVIRONMENT_PREPARED, load_environment_file, require_host_environment
from .runner import (
    run_pairing,
    select_baselines,
    select_benchmarks,
    validate_registry_links,
    validate_required_images,
)
from .source import (
    experimenter_project,
    load_contract_sources,
    load_registries,
    materialize_experimenter_checkout,
    pinned_environment,
    verify_experimenter_checkout,
)

_TRACE_ANALYSIS_SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "trace_analysis.py"
_HOST_RUNTIME_ENVIRONMENT_NAMES = frozenset(
    {
        "DBUS_SESSION_BUS_ADDRESS",
        "DOCKER_CERT_PATH",
        "DOCKER_CONFIG",
        "DOCKER_CONTEXT",
        "DOCKER_HOST",
        "DOCKER_TLS_VERIFY",
        "HOME",
        "EXPERIMENTER_HARBOR_BRIDGE_BIND",
        "EXPERIMENTER_BRIDGE_MAX_CONCURRENT_AGENT_SETUPS",
        "EXPERIMENTER_REMOVE_SANDBOX_MARKER",
        "EXPERIMENTER_BRIDGE_MAX_CONCURRENT_EVALUATIONS",
        "EXPERIMENTER_HARBOR_BRIDGE_PORT",
        "EXPERIMENTER_HARBOR_BRIDGE_PROVIDER",
        "EXPERIMENTER_HARBOR_BRIDGE_PROVIDER_TYPE",
        "EXPERIMENTER_HARBOR_BRIDGE_SETUP_CACHE",
        "EXPERIMENTER_HARBOR_BRIDGE_TOKEN",
        "EXPERIMENTER_HARBOR_BRIDGE_URL",
        "EXPERIMENTER_IMAGE",
        "EXPERIMENTER_KEEP_SANDBOX",
        "EXPERIMENTER_OUTPUT_SYNC_INTERVAL",
        "EXPERIMENTER_PLATFORM",
        "EXPERIMENTER_POLICY_MODE",
        "EXPERIMENTER_RUNTIME_CACHE",
        "EXPERIMENTER_SANDBOX_NAME",
        "NOOA_VIEWER_AUTH_TOKEN",
        "OPENSHELL_GATEWAY_ENDPOINT",
        "OTLP_ENDPOINT",
        "PATH",
        "XDG_CONFIG_HOME",
        "XDG_RUNTIME_DIR",
    }
)


def _write_index(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _recovery_hint(error: Exception) -> str:
    """Return an operator-facing recovery action for known run-lock failures."""
    message = str(error)
    if message.startswith("Output family configuration mismatch:"):
        return "To resume, restore the changed YAML settings; to intentionally change them, choose a new --output directory."
    if message.startswith("Registry ref ") and " does not resolve" in message:
        return "Use the commit recorded in the YAML config or fetch that commit into the registry repository."
    if message.startswith("Registry benchmark ") and "missing contract-required images" in message:
        return "Advance registry_sha to a revision that declares every required_benchmark_images entry."
    if message.startswith("OpenShell gateway is unavailable") or message.startswith("OpenShell CLI is not installed"):
        return "Follow the `Fix:` command in the error, then rerun with a validate_only YAML config."
    return "Read this pairing\x27s error field in index.json and its iteration status/log files before retrying."


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Versioned YAML benchmark contract.")
    parser.add_argument("--output", type=Path, required=True, help="User-owned output directory.")
    parser.add_argument(
        "--env-file", type=Path, help="Override the repository .env file; file values override shell variables."
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Explicitly permit uncommitted Experimenter source changes (not reproducible).",
    )
    parser.add_argument(
        "--reuse-baseline-from",
        type=Path,
        help="Reuse a compatible baseline. Optimizer families share completed validation and held-out evidence.",
    )
    parser.add_argument("--resolved-experimenter-checkout", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


@contextmanager
def _clean_environment(config: Any) -> Iterator[None]:
    """Expose contract variables and required host runtime settings."""
    require_host_environment(config.envs_from_host)
    original = dict(os.environ)
    os.environ.clear()
    os.environ.update({name: original[name] for name in _HOST_RUNTIME_ENVIRONMENT_NAMES if name in original})
    os.environ.update({name: original[name] for name in config.envs_from_host})
    os.environ.update(config.environment)
    bridge_limit = getattr(config, "bridge_max_concurrent_evaluations", None)
    if bridge_limit is not None:
        os.environ[BRIDGE_MAX_EVALUATIONS_ENV] = str(bridge_limit)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(original)


async def run(args: argparse.Namespace) -> int:
    """Run a experiment from a versioned YAML contract."""
    load_environment_file(getattr(args, "env_file", None))
    config = load_experiment_config(args.config)
    require_host_environment(config.envs_from_host)
    if (
        config.require_shared_baseline
        and not config.baseline_only
        and not config.validate_only
        and args.reuse_baseline_from is None
    ):
        raise ValueError(BASELINE_REUSE_REQUIRED)
    if args.resolved_experimenter_checkout is None and getattr(config, "benchmark_path", None) is None:
        checkout = materialize_experimenter_checkout(
            config.experimenter_repository,
            config.experimenter_sha,
            config.cache_dir.resolve(),
        )
        checkout = experimenter_project(checkout, config.experimenter_project_path)
        python, environment = pinned_environment(checkout)
        environment[ENVIRONMENT_PREPARED] = "1"
        # Older pinned revisions require cache_dir in the YAML. Keep the source
        # contract portable while passing the resolved value across the re-exec.
        payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        payload["cache_dir"] = str(config.cache_dir.resolve())
        sandbox_name = os.environ.get("EXPERIMENTER_SANDBOX_NAME")
        if os.environ.get("EXPERIMENTER_REMOVE_SANDBOX_MARKER") and sandbox_name:
            if (
                "EXPERIMENTER_SANDBOX_NAME" not in config.envs_from_host
                and "EXPERIMENTER_SANDBOX_NAME" not in config.environment
            ):
                # The output-family fingerprint stores host variable names but
                # not their values, so resume may use a fresh sandbox name.
                payload["envs_from_host"].append("EXPERIMENTER_SANDBOX_NAME")
        config.cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="benchmark-contract-", dir=config.cache_dir) as temporary:
            snapshot = Path(temporary) / "benchmark.yaml"
            snapshot.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
            command = [
                str(python),
                "-m",
                "benchmarks.run",
                "--config",
                str(snapshot),
                "--output",
                str(args.output.resolve()),
                "--resolved-experimenter-checkout",
                str(checkout),
            ]
            if args.allow_dirty:
                command.append("--allow-dirty")
            if args.reuse_baseline_from is not None:
                command.extend(("--reuse-baseline-from", str(args.reuse_baseline_from.resolve())))
            benchmark_status, cancelled = run_process(command, cwd=checkout, env=environment)
        if cancelled:
            return benchmark_status
        analysis_status = 0
        output = args.output.resolve()
        if not config.validate_only and (output / "index.json").is_file():
            analysis_status = subprocess.run(
                [sys.executable, str(_TRACE_ANALYSIS_SCRIPT), str(output)],
                check=False,
            ).returncode
        if analysis_status:
            print(
                f"Trace analysis failed with exit code {analysis_status}; preserving benchmark exit code",
                file=sys.stderr,
            )
        return benchmark_status
    checkout = (
        args.resolved_experimenter_checkout.resolve()
        if args.resolved_experimenter_checkout is not None
        else Path(config.experimenter_repository).resolve()
    )
    current = Path.cwd().resolve()
    if checkout != current:
        raise RuntimeError(f"Resolved Experimenter checkout is {checkout}, but runner is executing from {current}")
    verify_experimenter_checkout(config.experimenter_sha, allow_dirty=args.allow_dirty)
    with _clean_environment(config):
        return await _run(args, config)


async def _run(args: argparse.Namespace, config: Any) -> int:
    """Run a experiment from a versioned YAML contract."""
    if getattr(config, "benchmark_path", None) is not None:
        loaded, git_repository = load_contract_sources(config)
    else:
        loaded, git_repository = load_registries(config.registry_url, config.registry_sha, config.cache_dir.resolve())
    validate_registry_links(loaded)
    benchmarks = select_benchmarks(loaded, config.benchmark_name, False)
    output = args.output.resolve()
    model_refs = config.model_refs()
    if model_refs is not None:
        for connection in model_refs.connections().values():
            connection.validate()
    index_path = output / "index.json"
    index: dict[str, Any] = {
        "schema_version": 1,
        "registry_commit": loaded.resolved_commit,
        "iteration": config.iteration,
        "pairings": [],
    }
    failed = False
    for benchmark in benchmarks:
        for baseline in select_baselines(loaded, benchmark, config.baselines):
            pairing_loaded = loaded
            pairing_git_repository = git_repository
            pairing_benchmark = benchmark
            pairing_baseline = baseline
            record: dict[str, Any] = {
                "benchmark": pairing_benchmark.reference,
                "baseline": pairing_baseline.reference,
                "profile": config.profile_name,
                "registry_commit": pairing_loaded.resolved_commit,
                "status": "running",
            }
            index["pairings"].append(record)
            _write_index(index_path, index)
            try:
                validate_required_images(pairing_benchmark, config.required_benchmark_images)
                result = await run_pairing(
                    loaded=pairing_loaded,
                    git_repository=pairing_git_repository,
                    benchmark=pairing_benchmark,
                    baseline=pairing_baseline,
                    profile_name=config.profile_name,
                    profile=config.profile,
                    output_root=output,
                    cache_dir=config.cache_dir.resolve(),
                    iteration=config.iteration,
                    model_refs=model_refs,
                    coding_agent=config.coding_agent,
                    codex=config.codex,
                    allowed_hosts=config.allowed_hosts,
                    experimenter_sha=config.experimenter_sha,
                    allow_dirty=args.allow_dirty,
                    host_environment=config.envs_from_host,
                    explicit_environment=config.environment,
                    validate_only=config.validate_only,
                    baseline_only=config.baseline_only,
                    reuse_baseline_from=args.reuse_baseline_from,
                )
                status = (
                    "validated"
                    if config.validate_only
                    else "baseline-completed"
                    if config.baseline_only
                    else "completed"
                )
                record.update(status=status, result=str(result))
            except Exception as error:  # noqa: BLE001 - batch contract records and continues after every pairing
                failed = True
                detail = f"{type(error).__name__}: {error}"
                recovery = _recovery_hint(error)
                record.update(status="failed", error=detail, recovery=recovery)
                print(
                    f"FAILED {benchmark.reference} / {baseline.reference}: {detail}\nRecovery: {recovery}",
                    file=sys.stderr,
                )
            _write_index(index_path, index)
    print(index_path)
    return int(failed)


def main() -> None:
    with _graceful_sigterm():
        try:
            status = asyncio.run(run(parse_args()))
        except KeyboardInterrupt:
            status = 128 + signal.SIGINT
    raise SystemExit(status)


if __name__ == "__main__":
    main()
