# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reproducible benchmark orchestration with shared baselines and isolated iterations."""

import asyncio
import fcntl
import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit, urlunsplit

import yaml
from harbor.models.registry import DatasetMetadata
from harbor.models.task.id import GitTaskId, LocalTaskId, PackageTaskId
from harbor.registry.client.factory import RegistryClientFactory
from pydantic import BaseModel, ConfigDict, Field

from experimenter.codex.config import CodexRunConfig
from experimenter.codex.launch import CodexLaunchMetadata
from experimenter.codex.launch import launch as launch_codex
from experimenter.codex.launch import read_launch_metadata as read_codex_launch_metadata
from experimenter.codex.prepare import STRATEGY as CODEX_STRATEGY
from experimenter.codex.prepare import codex_version
from experimenter.coding_agent.config import CodingAgentConfig
from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import DatasetRef, EvaluationResult, RewardRecord
from experimenter.experimenter.agent import resolve_strategy_metadata
from experimenter.experimenter.components.evaluator.harbor import (
    DEFAULT_TRACE_ARTIFACT_SOURCE,
    HarborDataset,
    trials_from_job_dir,
)
from experimenter.experimenter.components.evaluator.harbor_egress import (
    verify_egress_sidecar_override,
)
from experimenter.experimenter.components.evaluator.harbor_native import (
    HarborEvaluatorConfig,
    HarborNativeOutcomeEvaluator,
)
from experimenter.experimenter.experimenter_backend import load_winner
from experimenter.experimenter.runner import load_run_checkpoint
from experimenter.harbor_bridge.baseline_reuse import (
    BASELINE_REUSE_WARNING,
    optimizer_baseline_paths,
    recorded_force_build,
    reusable_optimizer_iterations,
    stage_baseline_evaluations,
    stage_prepared_baseline,
    validate_optimizer_validation,
)
from experimenter.harbor_bridge.baseline_reuse import (
    agent_source_digest as _agent_digest,
)
from experimenter.model_clients import ConfiguredModelRefs
from experimenter.openshell.launcher import (
    RuntimeImageSource,
    launch_openshell_run,
    resolve_runtime_image_source,
)
from experimenter.openshell.preparation import (
    OpenShellLaunchMetadata,
    prepare_openshell_run,
    read_openshell_launch_metadata,
    recover_completed_openshell_output,
)
from experimenter.resolve import ResolvedExperimentInputs, resolve_dataset
from experiments.token_usage import aggregate

from .config import RunProfile
from .registry import BaselineSpec, BenchmarkSpec, LoadedRegistries
from .source import (
    export_git_tree,
    local_dataset_digest,
    read_git_file,
    verify_experimenter_checkout,
)

_ROLE_COPY_MAX_WORKERS = 8
logger = logging.getLogger(__name__)
# Bump when task export/overlay semantics change. Registry and task revisions
# below cover source/template changes; this covers changes to the materializer.
_TASK_SOURCE_CACHE_VERSION = 2


class _OptimizerResult(BaseModel):
    """Completed optimizer stage, persisted before held-out scoring."""

    model_config = ConfigDict(extra="forbid")

    fingerprint: str
    run_id: str
    summary: str
    execution: OpenShellLaunchMetadata | CodexLaunchMetadata = Field(discriminator="mode")
    winner_label: str


@dataclass(frozen=True)
class MaterializedBaseline:
    """The immutable AUT and its separately materialized Experimenter spec."""

    agent_dir: Path
    agent_spec_path: Path


def _canonical_task_id(task: GitTaskId | LocalTaskId | PackageTaskId) -> str:
    if isinstance(task, PackageTaskId):
        return task.name
    if isinstance(task, GitTaskId):
        return task.get_name()
    if isinstance(task, LocalTaskId):
        return task.get_name()
    raise TypeError(f"Unsupported Harbor task id: {type(task).__name__}")


def _json_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@contextmanager
def _cache_lock(path: Path) -> Iterator[None]:
    """Serialize publication of a shared benchmark-cache entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _configuration_changes(existing: dict[str, Any], expected: dict[str, Any]) -> str:
    """Describe top-level lock fields that differ without exposing secrets."""
    return ", ".join(key for key, value in expected.items() if key != "fingerprint" and existing.get(key) != value)


def _baseline_contract(config: dict[str, Any]) -> dict[str, Any]:
    """Return the inputs that make a three-split baseline result reusable."""
    benchmark = config.get("benchmark")
    profile = config.get("profile")
    task_ids = config.get("task_ids")
    baseline = config.get("baseline")
    registry = config.get("registry")
    if not isinstance(benchmark, dict) or not isinstance(profile, dict) or not isinstance(task_ids, dict):
        raise ValueError("baseline source resolved-config.yaml is missing baseline inputs")
    if not isinstance(baseline, dict) or not isinstance(registry, dict):
        raise ValueError("baseline source resolved-config.yaml is missing baseline inputs")
    dataset = benchmark.get("dataset")
    if not isinstance(dataset, str):
        raise ValueError("baseline source resolved-config.yaml is missing benchmark.dataset")
    if "local_dataset" in registry.get("digests", {}):
        dataset = str(Path(dataset).resolve())
    source = baseline.get("source")
    if not isinstance(source, dict):
        raise ValueError("baseline source resolved-config.yaml is missing baseline source")
    # Local recipes pin the whole repository commit, even when only optimizer
    # code changed. Compare the pinned agent subtree instead of that commit.
    repository = registry.get("repository")
    if isinstance(repository, str) and isinstance(source.get("commit"), str) and isinstance(source.get("path"), str):
        repository_path = Path(urlsplit(repository).path if repository.startswith("file:") else repository)
        if repository_path.is_dir():
            revision = subprocess.run(
                ["git", "-C", str(repository_path), "rev-parse", f"{source['commit']}:{source['path']}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if revision.returncode == 0:
                source = {"path": source["path"], "tree": revision.stdout.strip()}
    return {
        # Framework skills and the agent spec affect the optimizer, not the
        # already-evaluated AUT. The pinned source is the durable AUT identity:
        # older runners wrote AGENT-SPEC.md into that source tree before hashing
        # it, so their recorded digest is not comparable with current runs.
        "baseline_source": source,
        "dataset": dataset,
        "task_ids": task_ids,
        "baseline_attempts": profile.get("evaluation_attempts"),
        "baseline_retry": config.get("baseline_retry"),
        "baseline_concurrency": profile.get("evaluation_concurrency"),
        "baseline_timeout_multiplier": profile.get("agent_timeout_multiplier", 1.0),
        "baseline_force_build": profile.get("force_build", True),
        "allowed_hosts": config.get("allowed_hosts"),
        "environment": config.get("environment"),
        "registry_digests": registry.get("digests"),
        "registry_commit": registry.get("resolved_commit")
        if "local_dataset" not in registry.get("digests", {})
        else None,
    }


def _verified_local_baseline_subset(source: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Verify recorded local inputs and byte-identical tasks in each selected split."""
    source_digests = source["registry_digests"]
    expected_digests = expected["registry_digests"]
    if set(source_digests) != {"local_dataset"} or set(expected_digests) != {"local_dataset"}:
        return False
    source_root, expected_root = Path(source["dataset"]), Path(expected["dataset"])
    if not source_root.is_dir() or not expected_root.is_dir():
        return False
    if any(
        not tasks or len(set(tasks)) != len(tasks) or not set(tasks).issubset(source["task_ids"].get(split, []))
        for split, tasks in expected["task_ids"].items()
    ):
        return False
    for root, digests in ((source_root, source_digests), (expected_root, expected_digests)):
        if local_dataset_digest(root) != digests["local_dataset"]:
            return False
    selected = [task for tasks in expected["task_ids"].values() for task in tasks]
    if any(not (root / task / "task.toml").is_file() for root in (source_root, expected_root) for task in selected):
        return False
    return local_dataset_digest(source_root, selected) == local_dataset_digest(expected_root, selected)


def _load_reusable_baseline(
    source_family: Path,
    *,
    expected_contract: dict[str, Any],
    expected_trials: dict[str, int],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Load a completed standalone or optimization baseline when its inputs match."""
    source = source_family.expanduser().resolve()
    config_path = source / "resolved-config.yaml"
    summary_path = source / "baseline" / "summary.json"
    optimizer_source: Path | None = None
    if not summary_path.is_file():
        iterations = reusable_optimizer_iterations(source)
        if len(iterations) != 1:
            raise ValueError(
                "Reusable optimization baseline requires exactly one iteration with a completed held-out baseline; wait for its baseline evaluation to finish"
            )
        optimizer_source = iterations[0] / "experiment"
        summary_path = iterations[0] / "baseline" / "summary.json"
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Reusable baseline source cannot be read: {config_path}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Reusable baseline source must contain a YAML mapping: {config_path}")
    if optimizer_source is not None and "force_build" not in config.get("profile", {}):
        # Older Terminal-Bench runners selected prebuilt images implicitly. Read
        # the recorded execution policy rather than substituting today's default.
        config["profile"]["force_build"] = recorded_force_build(
            summary_path.parent / "heldout-results" / "heldout-baseline"
        )
    source_contract = _baseline_contract(config)
    source_tasks = source_contract["task_ids"]
    expected_tasks = expected_contract["task_ids"]
    test_subset = (
        optimizer_source is not None
        and source_tasks.get("train") == expected_tasks.get("train")
        and source_tasks.get("validation") == expected_tasks.get("validation")
        and 0 < len(expected_tasks["test"]) < len(source_tasks["test"])
        and set(expected_tasks["test"]).issubset(source_tasks["test"])
    )
    if test_subset:
        source_contract = {**source_contract, "task_ids": expected_tasks}
    local_subset = (
        optimizer_source is None
        and source_contract != expected_contract
        and _verified_local_baseline_subset(source_contract, expected_contract)
    )
    if local_subset:
        source_contract = {
            **source_contract,
            **{key: expected_contract[key] for key in ("dataset", "task_ids", "registry_digests")},
        }
    if source_contract != expected_contract:
        changed = ", ".join(key for key, value in expected_contract.items() if source_contract.get(key) != value)
        raise ValueError(f"Reusable baseline is incompatible (changed: {changed or 'unknown'})")
    summary = _complete_baseline(
        summary_path,
        {"test": len(source_tasks["test"]) * config["profile"]["evaluation_attempts"]}
        if optimizer_source is not None
        else {split: len(tasks) * config["profile"]["evaluation_attempts"] for split, tasks in source_tasks.items()},
    )
    if summary is None:
        raise ValueError(f"Reusable baseline is incomplete or invalid: {summary_path}")
    metadata = {
        "source_family": str(source),
        "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
    }
    if optimizer_source is not None:
        metadata["optimizer_source"] = str(optimizer_source)
        metadata["baseline_dir"] = str(summary_path.parent)
        if optimizer_baseline_paths(optimizer_source):
            evaluation = (config["profile"].get("optimizer") or {}).get("outcome_evaluator_config", {})
            attempts = evaluation.get("n_attempts", config["profile"]["evaluation_attempts"])
            validate_optimizer_validation(optimizer_source, task_ids=source_tasks["validation"], attempts=attempts)
            metadata["validation_source"] = str(optimizer_source)
    if test_subset:
        metadata["selected_test_tasks"] = json.dumps(expected_tasks["test"])
    if local_subset:
        metadata["selected_tasks"] = json.dumps(expected_tasks)
    return summary, metadata


def _link_reusable_baseline(*, family: Path, reuse_metadata: dict[str, str]) -> None:
    """Link a new family's baseline artifacts to their verified source family."""
    source_baseline = Path(reuse_metadata.get("baseline_dir", str(Path(reuse_metadata["source_family"]) / "baseline")))
    if not source_baseline.is_dir():
        raise ValueError(f"Reusable baseline artifacts cannot be read: {source_baseline}")
    destination = family / "baseline"
    if destination.exists() or destination.is_symlink():
        raise RuntimeError(f"Reusable baseline destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source_baseline, target_is_directory=True)


def _validate_openshell_gateway() -> None:
    """Fail before evaluation when the selected OpenShell gateway cannot serve sandboxes."""
    executable = shutil.which("openshell")
    if executable is None:
        raise RuntimeError(
            "OpenShell CLI is not installed. Fix: run `uv tool install openshell==0.0.99` and ensure its bin directory is on PATH."
        )
    completed = subprocess.run(
        [executable, "gateway", "info"],
        check=False,
        capture_output=True,
        text=True,
    )
    detail = completed.stderr.strip() or completed.stdout.strip()
    if completed.returncode != 0 and "gateway info is not supported by this gateway version" in detail:
        completed = subprocess.run(
            [executable, "sandbox", "list", "--limit", "1", "--names"],
            check=False,
            capture_output=True,
            text=True,
        )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or f"exit status {completed.returncode}"
        raise RuntimeError(
            "OpenShell gateway is unavailable. "
            "Fix: start the gateway, then run `openshell gateway list` and `openshell gateway select <name>`. "
            f"Gateway check: {detail}"
        )


def _validate_codex_runtime(codex: CodexRunConfig) -> None:
    """Fail before evaluation when an unattended Codex run cannot start: no Docker, Codex or endpoint key."""
    provider = codex.codex.provider
    if provider is None:
        raise RuntimeError("experimenter-codex benchmark runs need codex.codex.provider")
    if not os.environ.get(provider.api_key_env):
        raise RuntimeError(f"Codex endpoint key {provider.api_key_env} is not set. Fix: export it or add it to .env.")
    if subprocess.run(["docker", "info"], check=False, capture_output=True).returncode != 0:  # noqa: S607
        raise RuntimeError("Docker is not running. Fix: start Docker; the Codex harness runs Harbor task containers.")
    if codex_version() == "unknown":
        raise RuntimeError("The bundled Codex did not run. Fix: uv sync --frozen.")


def _safe_url(value: str) -> str:
    parsed = urlsplit(value)
    hostname = parsed.hostname or ""
    if parsed.port is not None:
        hostname = f"{hostname}:{parsed.port}"
    return urlunsplit((parsed.scheme, hostname, parsed.path, "", ""))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _write_yaml(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def summarize_evaluation(result: EvaluationResult, *, task_count: int, attempts: int) -> dict[str, Any]:
    """Summarize aggregate metrics, reward denominators, and harness reliability."""
    expected = task_count * attempts
    rewards = [
        trial.metrics["reward"].value
        for trial in result.trials
        if trial.status == "completed" and "reward" in trial.metrics
    ]
    reward_sum = sum(rewards)
    errors = [
        {"trial": trial.id, "task_id": trial.task_id, "error": trial.error}
        for trial in result.trials
        if trial.status == "failed" or trial.error is not None
    ]
    return {
        "evaluation": RewardRecord(
            metrics=dict(result.aggregate_metrics), trials=result.trials, metadata=dict(result.metadata)
        ).model_dump(mode="json"),
        "tokens": {
            key: value
            for key, value in aggregate(
                [
                    {key: trial.metadata.get("n_" + key) for key in ("input_tokens", "output_tokens", "cache_tokens")}
                    for trial in result.trials
                ]
            ).items()
            if key in {"input_tokens", "output_tokens", "cache_tokens"}
        },
        "token_coverage": aggregate(
            [
                {key: trial.metadata.get("n_" + key) for key in ("input_tokens", "output_tokens")}
                for trial in result.trials
            ]
        ),
        "expected_trials": expected,
        "observed_trials": len(result.trials),
        "missing_trials": max(0, expected - len(result.trials)),
        "aggregate_metrics": dict(result.aggregate_metrics),
        "reward_sum": reward_sum,
        "mean_reward_over_expected": reward_sum / expected if expected else None,
        "mean_reward_excluding_errors": reward_sum / len(rewards) if rewards else None,
        "harness_error_count": len(errors),
        "harness_errors": errors,
    }


def _complete_summary(path: Path, expected_trials: int) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return _complete_summary_document(payload, expected_trials)


def _complete_summary_document(payload: Any, expected_trials: int) -> dict[str, Any] | None:
    """Validate a previously read evaluation summary."""
    if not isinstance(payload, dict) or payload.get("expected_trials") != expected_trials:
        return None
    observed = payload.get("observed_trials")
    missing = payload.get("missing_trials")
    if not isinstance(observed, int) or not isinstance(missing, int) or observed + missing != expected_trials:
        return None
    return payload


def _complete_baseline(path: Path, expected_trials: dict[str, int]) -> dict[str, Any] | None:
    """Return a baseline only when every configured dataset split completed."""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        return None
    splits = payload.get("splits")
    if not isinstance(splits, dict) or set(splits) != set(expected_trials):
        return None
    if any(
        _complete_summary_document(splits.get(role), expected) is None for role, expected in expected_trials.items()
    ):
        return None
    return payload


def _complete_iteration(path: Path, *, fingerprint: str, iteration: int, expected_trials: int) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    if payload.get("fingerprint") != fingerprint or payload.get("iteration") != iteration:
        return False
    baseline = payload.get("shared_baseline")
    if not isinstance(baseline, dict) or not isinstance(baseline.get("splits"), dict):
        return False
    if _complete_summary_document(baseline["splits"].get("test"), expected_trials) is None:
        return False
    winner = payload.get("winner")
    if not isinstance(winner, dict):
        return False
    return (
        winner.get("expected_trials") == expected_trials
        and isinstance(winner.get("observed_trials"), int)
        and isinstance(winner.get("missing_trials"), int)
        and winner["observed_trials"] + winner["missing_trials"] == expected_trials
    )


def _trace_artifact_source(profile: RunProfile) -> str:
    if profile.optimizer is None:
        return DEFAULT_TRACE_ARTIFACT_SOURCE
    return str(profile.optimizer.outcome_evaluator_config.get("trace_dir", DEFAULT_TRACE_ARTIFACT_SOURCE))


async def _evaluate_split(
    *,
    agent_dir: Path,
    dataset: HarborDataset,
    root: Path,
    jobs_dir: Path,
    job_name: str,
    attempts: int,
    concurrency: int,
    agent_timeout_multiplier: float,
    force_build: bool = True,
    allowed_hosts: list[str],
    agent_env: dict[str, str],
    trace_dir: str,
) -> dict[str, Any]:
    started = time.monotonic()
    result = await HarborNativeOutcomeEvaluator(experiment_dir=root).run(
        agent=agent_dir,
        dataset=dataset,
        options=HarborEvaluatorConfig(
            job_name=job_name,
            jobs_dir=jobs_dir,
            n_attempts=attempts,
            n_concurrent_trials=concurrency,
            quiet=True,
            force_rerun=False,
            agent_timeout_multiplier=agent_timeout_multiplier,
            force_build=force_build,
            agent_setup_timeout_multiplier=2.0,
            environment_build_timeout_multiplier=2.0,
            allowed_hosts=list(allowed_hosts),
            agent_env=dict(agent_env),
            trace_dir=trace_dir,
        ),
    )
    summary = summarize_evaluation(result, task_count=len(dataset.tasks), attempts=attempts)
    summary["elapsed_seconds"] = time.monotonic() - started
    summary["job_name"] = job_name
    return summary


async def _evaluate_baseline(
    *,
    agent_dir: Path,
    dataset: HarborDataset,
    task_ids: dict[str, list[str]],
    root: Path,
    attempts: int,
    concurrency: int,
    agent_timeout_multiplier: float,
    force_build: bool = True,
    allowed_hosts: list[str],
    agent_env: dict[str, str],
    trace_dir: str,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Evaluate the selected corpus once, then aggregate trials by role."""
    started = time.monotonic()
    evaluator = HarborNativeOutcomeEvaluator(experiment_dir=root)
    result = await evaluator.run(
        agent=agent_dir,
        dataset=dataset,
        options=HarborEvaluatorConfig(
            job_name="baseline-full",
            jobs_dir=Path("baseline/results"),
            n_attempts=attempts,
            n_concurrent_trials=concurrency,
            quiet=True,
            force_rerun=False,
            agent_timeout_multiplier=agent_timeout_multiplier,
            force_build=force_build,
            agent_setup_timeout_multiplier=2.0,
            environment_build_timeout_multiplier=2.0,
            allowed_hosts=list(allowed_hosts),
            agent_env=dict(agent_env),
            trace_dir=trace_dir,
        ),
    )
    elapsed_seconds = time.monotonic() - started
    summaries: dict[str, dict[str, Any]] = {}
    for role, role_task_ids in task_ids.items():
        selected = set(role_task_ids)
        trials = [trial for trial in result.trials if trial.task_id in selected]
        role_result = EvaluationResult(
            id=f"{result.id}-{role}",
            trials=trials,
            aggregate_metrics=await evaluator.aggregate_results(trials),
            metadata=dict(result.metadata),
        )
        summary = summarize_evaluation(role_result, task_count=len(role_task_ids), attempts=attempts)
        summary["job_name"] = "baseline-full"
        summaries[role] = summary
    return summaries, elapsed_seconds


def _build_required_images(benchmark: BenchmarkSpec, registry_root: Path) -> None:
    """Build a benchmark's local prerequisite images in declaration order."""
    for required in benchmark.required_images:
        dockerfile = registry_root / required.dockerfile
        context = registry_root / required.context
        if not dockerfile.is_file():
            raise FileNotFoundError(f"Required image Dockerfile does not exist: {dockerfile}")
        if not context.is_dir():
            raise FileNotFoundError(f"Required image build context does not exist: {context}")
        build = subprocess.run(
            ["docker", "build", "-t", required.image, "-f", str(dockerfile), str(context)],
            check=False,
        )
        if build.returncode != 0:
            raise RuntimeError(f"Failed to build required image {required.image}")


async def _validate_datasets(datasets: dict[str, HarborDataset], allowed_hosts: list[str]) -> None:
    """Run Harbor static verifier preflight for every evaluation split.

    An allowlist is what makes Harbor inject the egress-control sidecar, so it is
    also what exposes a run to the sidecar's 15s plain-HTTP read ceiling. Confirm
    the override is in place here, alongside the other checks that run before any
    Docker work starts -- a run that trips that ceiling does not fail, it just
    silently loses every model call slower than 15s.
    """
    if allowed_hosts:
        verify_egress_sidecar_override()
    await asyncio.gather(*(dataset.validate() for dataset in datasets.values()))


async def _reuse_test_subset(
    *,
    family: Path,
    dataset: HarborDataset,
    attempts: int,
    source_summary: dict[str, Any],
    metadata: dict[str, str],
) -> tuple[Path, dict[str, Any]]:
    """Copy every saved attempt for selected test tasks and recompute their summary."""
    selected = set(json.loads(metadata["selected_test_tasks"]))
    if selected != {task.id for task in dataset.tasks}:
        raise ValueError("Reusable baseline test selection differs from the current dataset")
    job_name = source_summary["splits"]["test"]["job_name"]
    if not isinstance(job_name, str) or Path(job_name).name != job_name:
        raise ValueError("Reusable baseline job name is invalid")
    source_job = Path(metadata["baseline_dir"]) / "heldout-results" / job_name
    trials = [trial for trial in trials_from_job_dir(source_job, dataset.tasks) if trial.task_id in selected]
    expected = Counter({task_id: attempts for task_id in selected})
    if Counter(trial.task_id for trial in trials) != expected or len({trial.id for trial in trials}) != len(trials):
        raise ValueError("Reusable baseline subset is missing configured attempts or contains duplicate trials")
    destination = family / "baseline" / "heldout-results" / job_name
    if not destination.exists():
        temporary = destination.with_name(f".{job_name}.partial")
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        for trial in trials:
            if Path(trial.id).name != trial.id:
                raise ValueError("Reusable baseline trial identity is invalid")
            shutil.copytree(source_job / trial.id, temporary / trial.id)
        temporary.rename(destination)
    copied_trials = trials_from_job_dir(destination, dataset.tasks)
    if Counter(trial.task_id for trial in copied_trials) != expected:
        raise ValueError("Copied reusable baseline subset has incomplete task coverage")
    result = EvaluationResult(
        id=job_name,
        trials=copied_trials,
        aggregate_metrics=await HarborNativeOutcomeEvaluator().aggregate_results(copied_trials),
    )
    test_summary = summarize_evaluation(result, task_count=len(selected), attempts=attempts)
    test_summary["job_name"] = job_name
    summary = {
        "schema_version": 1,
        "splits": {"test": test_summary},
        "reused_from": metadata["source_family"],
        "source_summary_sha256": metadata["summary_sha256"],
    }
    summary_path = family / "baseline" / "summary.json"
    _write_json(summary_path, summary)
    return summary_path, summary


async def _reuse_local_baseline_subset(
    *,
    family: Path,
    datasets: dict[str, HarborDataset],
    attempts: int,
    source_summary: dict[str, Any],
    metadata: dict[str, str],
) -> tuple[Path, dict[str, Any]]:
    """Summarize selected saved trials and retain their original artifacts and provenance."""
    selections = json.loads(metadata["selected_tasks"])
    source_results = Path(metadata["source_family"]) / "baseline/results"
    splits: dict[str, dict[str, Any]] = {}
    evaluator = HarborNativeOutcomeEvaluator()
    for split, selected in selections.items():
        dataset = datasets[split]
        if Counter(selected) != Counter(task.id for task in dataset.tasks):
            raise ValueError("Reusable baseline subset differs from the current dataset")
        job_name = source_summary["splits"][split]["job_name"]
        if not isinstance(job_name, str) or Path(job_name).name != job_name:
            raise ValueError("Reusable baseline job name is invalid")
        trials = [
            trial
            for trial in trials_from_job_dir(source_results / job_name, dataset.tasks)
            if trial.task_id in selected
        ]
        if Counter(trial.task_id for trial in trials) != Counter({task: attempts for task in selected}) or len(
            {trial.id for trial in trials}
        ) != len(trials):
            raise ValueError("Reusable baseline subset is missing configured attempts or contains duplicate trials")
        result = EvaluationResult(
            id=f"{job_name}-{split}", trials=trials, aggregate_metrics=await evaluator.aggregate_results(trials)
        )
        splits[split] = summarize_evaluation(result, task_count=len(selected), attempts=attempts)
        splits[split]["job_name"] = job_name
    baseline = family / "baseline"
    baseline.mkdir(parents=True, exist_ok=True)
    if not (baseline / "results").is_symlink():
        (baseline / "results").symlink_to(source_results, target_is_directory=True)
    summary = {
        "schema_version": 1,
        "splits": splits,
        "reused_from": metadata["source_family"],
        "source_summary_sha256": metadata["summary_sha256"],
    }
    summary_path = baseline / "summary.json"
    _write_json(summary_path, summary)
    return summary_path, summary


async def _ensure_baseline(
    *,
    family: Path,
    baseline_dir: Path,
    datasets: dict[str, HarborDataset],
    task_ids: dict[str, list[str]],
    profile: RunProfile,
    allowed_hosts: list[str],
    agent_env: dict[str, str],
    expected_trials: dict[str, int],
    reused_baseline: dict[str, Any] | None,
    reuse_metadata: dict[str, str] | None,
) -> tuple[Path, dict[str, Any]]:
    """Return the completed shared baseline, evaluating or linking it when needed."""
    summary_path = family / "baseline" / "summary.json"
    reusable_roles = (
        {"test": expected_trials["test"]}
        if reuse_metadata and "optimizer_source" in reuse_metadata
        else expected_trials
    )
    summary = _complete_baseline(summary_path, reusable_roles)
    if summary is not None:
        return summary_path, summary
    if reused_baseline is not None:
        assert reuse_metadata is not None
        if "selected_tasks" in reuse_metadata:
            return await _reuse_local_baseline_subset(
                family=family,
                datasets=datasets,
                attempts=profile.evaluation_attempts,
                source_summary=reused_baseline,
                metadata=reuse_metadata,
            )
        if "selected_test_tasks" in reuse_metadata:
            return await _reuse_test_subset(
                family=family,
                dataset=datasets["test"],
                attempts=profile.evaluation_attempts,
                source_summary=reused_baseline,
                metadata=reuse_metadata,
            )
        _link_reusable_baseline(family=family, reuse_metadata=reuse_metadata)
        return summary_path, reused_baseline

    splits, elapsed_seconds = await _evaluate_baseline(
        agent_dir=baseline_dir,
        dataset=datasets["full"],
        task_ids=task_ids,
        root=family,
        attempts=profile.evaluation_attempts,
        concurrency=profile.evaluation_concurrency,
        agent_timeout_multiplier=profile.agent_timeout_multiplier,
        force_build=profile.force_build,
        allowed_hosts=allowed_hosts,
        agent_env=agent_env,
        trace_dir=_trace_artifact_source(profile),
    )
    # A combined Harbor job has one wall-clock duration.  Keep it outside the
    # role summaries: treating that duration as if every role ran separately
    # makes dashboard totals three times too large.
    summary = {"schema_version": 1, "shared_elapsed_seconds": elapsed_seconds, "splits": splits}
    _write_json(summary_path, summary)
    return summary_path, summary


def _resolved_optimizer_config(
    *,
    profile: RunProfile,
    coding_agent: CodingAgentConfig | None,
    allowed_hosts: list[str],
    agent_env: dict[str, str],
) -> EvolutionaryOptimizerConfig:
    """Resolve evaluator settings from YAML without changing pinned optimizer values."""
    if profile.optimizer is None and coding_agent is None:
        raise ValueError("Full runs require an optimizer or coding-agent configuration")
    if profile.optimizer is not None:
        config = profile.optimizer.model_copy(deep=True)
    else:
        assert coding_agent is not None
        config = EvolutionaryOptimizerConfig(
            outcome_evaluator_config={
                "n_attempts": (
                    coding_agent.evaluation_attempts
                    if coding_agent.evaluation_attempts is not None
                    else profile.evaluation_attempts
                ),
                "n_concurrent_trials": (
                    coding_agent.evaluation_concurrency
                    if coding_agent.evaluation_concurrency is not None
                    else profile.evaluation_concurrency
                ),
                "agent_timeout_multiplier": profile.agent_timeout_multiplier,
                "evaluation_timeout_sec": coding_agent.evaluation_timeout_sec,
                **(
                    {"retry": {"max_retries": coding_agent.evaluation_retries}}
                    if coding_agent.evaluation_retries is not None
                    else {}
                ),
            },
        )
    return config.model_copy(
        update={
            "outcome_evaluator_config": {
                **config.outcome_evaluator_config,
                "force_build": config.outcome_evaluator_config.get("force_build", profile.force_build),
                "allowed_hosts": list(allowed_hosts),
                "agent_env": dict(agent_env),
            }
        },
        deep=True,
    )


async def _run_optimizer(
    *,
    baseline_dir: Path,
    agent_spec_path: Path,
    train: DatasetRef,
    validation: DatasetRef,
    experiment_dir: Path,
    allowed_hosts: list[str],
    agent_env: dict[str, str],
    profile: RunProfile,
    framework_skills: list[Path],
    model_refs: ConfiguredModelRefs | None,
    coding_agent: CodingAgentConfig | None = None,
    runtime_image_source: RuntimeImageSource | None,
    baseline_family: Path | None = None,
    baseline_validation_only: bool = False,
    registry_provenance: dict[str, object] | None = None,
) -> None:
    config = _resolved_optimizer_config(
        profile=profile,
        coding_agent=coding_agent,
        allowed_hosts=allowed_hosts,
        agent_env=agent_env,
    )
    inputs = ResolvedExperimentInputs(
        agent=str(baseline_dir),
        ethos=str(agent_spec_path),
        train_dataset=train,
        validation_dataset=validation,
        config=config,
        framework_skills_dirs=framework_skills,
    )
    prepared = await prepare_openshell_run(
        inputs,
        experiment_dir=experiment_dir,
        coding_agent=coding_agent,
        model_refs=model_refs,
    )
    if baseline_family is not None:
        if baseline_validation_only:
            stage_baseline_evaluations(
                baseline_family, prepared.root / "host/bridge/baseline-reuse", validation_only=True
            )
        else:
            stage_prepared_baseline(
                baseline_family,
                prepared.root / "host/bridge/baseline-reuse",
                sandbox_input=prepared.sandbox_input,
                catalog_root=prepared.catalog_root,
                agent_env=prepared.agent_env,
                registry_provenance=registry_provenance,
            )
    runtime_env = dict(os.environ)
    if coding_agent is None:
        strategy_settings = profile.optimizer.strategy_config if profile.optimizer is not None else {}
        if (
            profile.optimizer is not None
            and profile.optimizer.strategy == "autosaddler"
            and strategy_settings.get("sdk_backend") == "codex"
        ):
            sdk_model = strategy_settings.get("sdk_model")
            if not isinstance(sdk_model, str) or not sdk_model:
                raise ValueError("AutoSaddler Codex requires sdk_model")
            runtime_env["EXPERIMENTER_CODING_AGENT_MODEL"] = sdk_model
            inference_base = (
                runtime_env.get("INFERENCE_API_BASE")
                or runtime_env.get("INFERENCE_BASE_URL")
                or agent_env.get("INFERENCE_BASE_URL")
            )
            if not inference_base:
                raise ValueError("AutoSaddler Codex requires an inference base URL")
            runtime_env["EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL"] = inference_base
    else:
        runtime_env["EXPERIMENTER_CODING_AGENT_MODEL"] = coding_agent.model
        runtime_env["EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL"] = coding_agent.inference_base_url
    # Pairings run sequentially. Keep the synchronous launcher on the main
    # thread so its signal handler can interrupt the shell and run cleanup.
    launch_openshell_run(
        prepared,
        experiment_dir=experiment_dir,
        env=runtime_env,
        runtime_image_source=runtime_image_source,
    )


async def _run_codex_optimizer(
    *,
    baseline_dir: Path,
    agent_spec_path: Path,
    train: DatasetRef,
    validation: DatasetRef,
    experiment_dir: Path,
    allowed_hosts: list[str],
    agent_env: dict[str, str],
    profile: RunProfile,
    framework_skills: list[Path],
    codex: CodexRunConfig,
) -> None:
    """Prepare, drive and publish an Experimenter Codex run where the runner reads every optimizer's result."""
    config = _resolved_optimizer_config(
        profile=profile, coding_agent=None, allowed_hosts=allowed_hosts, agent_env=agent_env
    )
    inputs = ResolvedExperimentInputs(
        agent=str(baseline_dir),
        ethos=str(agent_spec_path),
        train_dataset=train,
        validation_dataset=validation,
        config=config,
        framework_skills_dirs=framework_skills,
    )
    experiment_dir.mkdir(parents=True, exist_ok=True)
    await launch_codex(
        inputs,
        codex,
        experiment_dir=experiment_dir,
        environment=dict(os.environ),
        progress=lambda message: print(f"[experimenter-codex] {message}", flush=True),
    )


def _winner_dir(experiment_dir: Path) -> tuple[str, Path]:
    winner = load_winner(experiment_dir / "eval-and-optimize")
    agents = (experiment_dir / "eval-and-optimize" / "agents").resolve()
    path = (agents / winner.label).resolve()
    path.relative_to(agents)
    if not path.is_dir():
        raise FileNotFoundError(f"Winner agent directory not found: {path}")
    return winner.label, path


def _completed_optimizer_result(
    experiment_dir: Path, result_path: Path, fingerprint: str, strategy_name: str
) -> tuple[str, dict[str, Any], str, Path] | None:
    checkpoint_root = experiment_dir
    run = load_run_checkpoint(checkpoint_root)
    if run is None:
        checkpoint_root = experiment_dir / "openshell-live"
        run = load_run_checkpoint(checkpoint_root)
    if run is None or run.status != "completed":
        if result_path.exists():
            raise ValueError(f"Optimizer result has no completed run: {result_path}")
        return None
    if run.strategy != strategy_name:
        raise ValueError(f"Completed optimizer run uses strategy {run.strategy!r}, not {strategy_name!r}")
    if not run.summary:
        raise ValueError(f"Completed optimizer run {run.id!r} has no summary")
    execution: OpenShellLaunchMetadata | CodexLaunchMetadata
    if (codex_launch := read_codex_launch_metadata(experiment_dir)) is not None:
        execution = codex_launch
    else:
        execution = OpenShellLaunchMetadata.model_validate(read_openshell_launch_metadata(experiment_dir))
    winner_label, winner_dir = _winner_dir(checkpoint_root)
    existing_result = result_path.exists()
    if existing_result:
        saved = _OptimizerResult.model_validate_json(result_path.read_text(encoding="utf-8"))
        if (saved.fingerprint, saved.run_id, saved.winner_label, saved.summary, saved.execution) != (
            fingerprint,
            run.id,
            winner_label,
            run.summary,
            execution,
        ):
            raise ValueError(f"Optimizer result does not match its run or benchmark contract: {result_path}")
    else:
        saved = _OptimizerResult(
            fingerprint=fingerprint,
            run_id=run.id,
            summary=run.summary,
            execution=execution,
            winner_label=winner_label,
        )
    if checkpoint_root != experiment_dir:
        recover_completed_openshell_output(experiment_dir, strategy_name=strategy_name)
        winner_dir = experiment_dir / "eval-and-optimize" / "agents" / winner_label
    if not existing_result:
        _write_json(result_path, saved.model_dump(mode="json"))
    return saved.summary, saved.execution.model_dump(), winner_label, winner_dir


async def _dataset_metadata(loaded: LoadedRegistries, benchmark: BenchmarkSpec) -> Any:
    if loaded.local_dataset is not None:
        return DatasetMetadata(
            name=benchmark.id,
            task_ids=[
                LocalTaskId(path=path)
                for path in sorted(loaded.local_dataset.iterdir())
                if path.is_dir() and (path / "task.toml").is_file()
            ],
        )
    client = RegistryClientFactory.create(registry_path=loaded.harbor_registry_path)
    return await client.get_dataset_metadata(benchmark.dataset)


def _selected_tasks(profile: RunProfile, metadata: Any) -> dict[str, list[str]]:
    selected: dict[str, list[str]] = {}
    source_identities: dict[str, str] = {}
    available_by_id = {_canonical_task_id(task): task for task in metadata.task_ids}
    available = list(available_by_id)
    for role in ("train", "validation", "test"):
        values = list(getattr(profile.tasks, role))
        unknown = sorted(set(values) - set(available))
        if unknown:
            raise ValueError(f"Profile contains unknown {role} task IDs: {unknown}")
        selected[role] = values
        for task_id in values:
            task = available_by_id[task_id]
            identity = json.dumps(task.model_dump(mode="json"), sort_keys=True)
            previous = source_identities.get(identity)
            if previous is not None and not (
                profile.tasks.allow_task_overlap and {previous, role} == {"train", "validation"}
            ):
                raise ValueError(f"The same task source is selected for both {previous} and {role}: {task_id}")
            source_identities[identity] = role
    return selected


def _combined_task_ids(task_ids: dict[str, list[str]]) -> list[str]:
    """Combine split selections once, preserving the declared split order."""
    return list(dict.fromkeys(task_id for role in ("train", "validation", "test") for task_id in task_ids[role]))


async def _materialize_dataset(
    loaded: LoadedRegistries,
    benchmark: BenchmarkSpec,
    cache_dir: Path,
) -> Path:
    if loaded.local_dataset is not None:
        return loaded.local_dataset
    client = RegistryClientFactory.create(registry_path=loaded.harbor_registry_path)

    async def download(name: str, output_dir: Path, registry_url: str | None) -> None:
        del registry_url
        await client.download_dataset(name, output_dir=output_dir, export=True)

    registry_key = loaded.harbor_registry_path.as_uri()
    return Path(
        await resolve_dataset(
            benchmark.dataset,
            loaded.root,
            registry_url=registry_key,
            cache_dir=cache_dir / "datasets",
            download=download,
        )
    )


def _hydrate_git_task_sources(
    dataset_path: Path,
    tasks: dict[str, list[str]],
    metadata: Any,
    *,
    registry_repository: str,
    registry_commit: str,
    git_repository: Path,
    cache_dir: Path,
) -> Path:
    """Return selected Git tasks in an immutable LFS-hydrated cache tree.

    Harbor's Git dataset export is intentionally lightweight and retains LFS
    pointers.  Re-export only selected Git task directories through our pinned
    registry checkout, which resolves those pointers before the role copies are
    isolated for evaluation.
    """
    selected = {task_id for role in ("train", "validation", "test") for task_id in tasks[role]}
    dataset_root = dataset_path.resolve()
    lfs_pointer = b"version https://git-lfs.github.com/spec/v1\n"

    def has_lfs_pointer(path: Path) -> bool:
        with path.open("rb") as handle:
            return handle.read(len(lfs_pointer)).startswith(lfs_pointer)

    if not any(
        path.is_file() and has_lfs_pointer(path) for task_id in selected for path in (dataset_root / task_id).rglob("*")
    ):
        return dataset_path
    by_name = {_canonical_task_id(task): task for task in metadata.task_ids}
    git_tasks = [by_name[task_id] for task_id in selected if isinstance(by_name[task_id], GitTaskId)]
    if not git_tasks:
        return dataset_path
    if any(_safe_url(task.git_url) != _safe_url(registry_repository) for task in git_tasks):
        raise ValueError("Selected Git tasks must use the pinned benchmark registry repository for LFS hydration")

    groups: dict[str, list[GitTaskId]] = {}
    for task in git_tasks:
        groups.setdefault(task.git_commit_id, []).append(task)
    sources: dict[str, Path] = {}
    source_keys: dict[str, str] = {}
    for commit, source_tasks in groups.items():
        source_paths = sorted(task.path.as_posix() for task in source_tasks)
        key = _json_digest(
            {
                "version": _TASK_SOURCE_CACHE_VERSION,
                "repository": _safe_url(registry_repository),
                "registry_commit": registry_commit,
                "commit": commit,
                "paths": source_paths,
            }
        )
        source_keys[commit] = key
        sources[commit] = export_git_tree(
            git_repository,
            commit,
            cache_dir / "lfs-task-sources" / key,
            source_paths=source_paths,
        ).resolve()
    key = _json_digest(
        {
            "source": str(dataset_root),
            "task_sources": source_keys,
            "tasks": sorted(selected),
            "source_digests": {task_id: _agent_digest(dataset_root / task_id) for task_id in sorted(selected)},
            "git_tasks": sorted((task.get_name(), task.git_commit_id, task.path.as_posix()) for task in git_tasks),
        }
    )
    hydrated_root = cache_dir / "lfs-hydrated-datasets" / key
    with _cache_lock(hydrated_root.with_suffix(".lock")):
        if hydrated_root.is_dir():
            return hydrated_root
        if hydrated_root.exists():
            raise ValueError(f"Hydrated dataset cache path is not a directory: {hydrated_root}")
        with tempfile.TemporaryDirectory(dir=hydrated_root.parent, prefix=f".{hydrated_root.name}.") as temporary:
            published = Path(temporary) / "dataset"
            published.mkdir()
            for task_id in selected:
                shutil.copytree(dataset_root / task_id, published / task_id)
            for task in git_tasks:
                source_root = sources[task.git_commit_id]
                source = (source_root / task.path).resolve()
                destination = (published / task.get_name()).resolve()
                try:
                    source.relative_to(source_root)
                    destination.relative_to(published)
                except ValueError as exc:
                    raise ValueError(f"Unsafe selected Git task path: {task.get_name()}") from exc
                if not (source / "task.toml").is_file() or not (destination / "task.toml").is_file():
                    raise ValueError(f"Git task source is incomplete: {task.get_name()}")
                shutil.copytree(source, destination, dirs_exist_ok=True)
            shutil.move(str(published), hydrated_root)
    return hydrated_root


def _materialize_role_datasets(
    dataset_path: Path,
    tasks: dict[str, list[str]],
    cache_dir: Path,
) -> dict[str, Path]:
    """Copy each selected role into a physically isolated task tree.

    The flat registry corpus is intentionally shared, but the Experimenter
    workspace must never receive a train reference from which validation or
    test task artifacts can be discovered.  Keep the selection in a
    deterministic cache tree so all consumers receive a path containing only
    that role's task directories.
    """
    source_root = dataset_path.resolve()
    selection = {role: list(tasks[role]) for role in ("train", "validation", "test")}
    source_digests: dict[str, str] = {}
    for task_ids in selection.values():
        for task_id in task_ids:
            source = source_root / task_id
            if source.parent != source_root or not (source / "task.toml").is_file():
                raise ValueError(f"Flat dataset is missing selected task: {task_id}")
            source_digests[task_id] = _agent_digest(source)
    # The flat Harbor cache has a stable path even when LFS pointers are
    # replaced in place. Include task content in the cache key so an older
    # pointer-only role copy can never survive a successful hydration.
    key = _json_digest({"source": str(source_root), "tasks": selection, "source_digests": source_digests})
    root = cache_dir / "role-datasets" / key
    paths = {role: root / role for role in selection}

    def complete() -> bool:
        for role, task_ids in selection.items():
            destination = paths[role]
            if not destination.is_dir():
                return False
            available = {
                entry.name for entry in destination.iterdir() if entry.is_dir() and (entry / "task.toml").is_file()
            }
            if available != set(task_ids):
                return False
        return True

    if complete():
        return paths
    if root.exists():
        if not root.is_dir():
            raise ValueError(f"Role dataset cache path is not a directory: {root}")
        shutil.rmtree(root)

    try:
        copies: list[tuple[Path, Path]] = []
        for role, task_ids in selection.items():
            destination = paths[role]
            destination.mkdir(parents=True)
            for task_id in task_ids:
                source = source_root / task_id
                if source.parent != source_root or not (source / "task.toml").is_file():
                    raise ValueError(f"Flat dataset is missing selected {role} task: {task_id}")
                copies.append((source, destination / task_id))

        # Task directories do not share destinations, so their archive-sized I/O
        # can proceed independently. Bound concurrency to avoid overwhelming a
        # shared cache volume when a benchmark contains many tasks.
        if copies:
            with ThreadPoolExecutor(max_workers=min(_ROLE_COPY_MAX_WORKERS, len(copies))) as executor:
                list(executor.map(lambda copy: shutil.copytree(*copy), copies))
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return paths


def _materialize_baseline(
    baseline: BaselineSpec,
    git_repository: Path,
    cache_dir: Path,
) -> MaterializedBaseline:
    path_key = _json_digest(baseline.model_dump(mode="json"))[:12]
    target = cache_dir / "baselines" / baseline.source.commit / path_key
    export_git_tree(git_repository, baseline.source.commit, target, source_path=baseline.source.path)
    spec = cache_dir / "baseline-specs" / baseline.source.commit / f"{path_key}.md"
    if not spec.is_file():
        if baseline.agent_spec_path is not None:
            content = read_git_file(git_repository, baseline.source.commit, baseline.agent_spec_path)
        else:
            assert baseline.agent_spec is not None
            content = baseline.agent_spec
        spec.parent.mkdir(parents=True, exist_ok=True)
        spec.write_text(content.rstrip() + "\n", encoding="utf-8")
    for required in ("main.py", "pyproject.toml"):
        if not (target / required).is_file():
            raise FileNotFoundError(f"Baseline {baseline.reference} is missing {required} at {baseline.source.commit}")
    return MaterializedBaseline(agent_dir=target, agent_spec_path=spec)


def validate_registry_links(loaded: LoadedRegistries) -> None:
    """Validate every cross-registry baseline reference and framework skill path."""
    for benchmark in loaded.benchmark_registry.benchmarks:
        for reference in benchmark.baselines:
            baseline = loaded.baseline_registry.by_reference(reference)
            for relative in baseline.framework_skills:
                path = (loaded.root / relative).resolve()
                path.relative_to(loaded.root.resolve())
                if not (path / "SKILL.md").is_file():
                    raise FileNotFoundError(
                        f"Baseline {baseline.reference} framework skill is missing SKILL.md: {relative}"
                    )


def select_benchmarks(loaded: LoadedRegistries, benchmark: str | None, run_all: bool) -> list[BenchmarkSpec]:
    if run_all:
        return list(loaded.benchmark_registry.benchmarks)
    return [loaded.benchmark_registry.by_reference(benchmark or loaded.benchmark_registry.default_benchmark)]


def select_baselines(loaded: LoadedRegistries, benchmark: BenchmarkSpec, requested: list[str]) -> list[BaselineSpec]:
    compatible = [loaded.baseline_registry.by_reference(reference) for reference in benchmark.baselines]
    if not requested:
        return compatible
    selected = [loaded.baseline_registry.by_reference(reference) for reference in requested]
    incompatible = [baseline.reference for baseline in selected if baseline.reference not in benchmark.baselines]
    if incompatible:
        raise ValueError(f"Baselines are not compatible with {benchmark.reference}: {incompatible}")
    return selected


def validate_required_images(benchmark: BenchmarkSpec, expected: list[str]) -> None:
    """Require the pinned registry to declare every image named by the run contract."""
    declared = {required.image for required in benchmark.required_images}
    missing = sorted(set(expected) - declared)
    if missing:
        raise RuntimeError(
            f"Registry benchmark {benchmark.reference} is missing contract-required images: {', '.join(missing)}"
        )


async def run_pairing(
    *,
    loaded: LoadedRegistries,
    git_repository: Path,
    benchmark: BenchmarkSpec,
    baseline: BaselineSpec,
    profile_name: str,
    profile: RunProfile,
    output_root: Path,
    cache_dir: Path,
    iteration: int,
    allowed_hosts: list[str],
    model_refs: ConfiguredModelRefs | None,
    experimenter_sha: str,
    coding_agent: CodingAgentConfig | None = None,
    codex: CodexRunConfig | None = None,
    allow_dirty: bool = False,
    host_environment: list[str] | None = None,
    explicit_environment: dict[str, str] | None = None,
    validate_only: bool = False,
    baseline_only: bool = False,
    reuse_baseline_from: Path | None = None,
) -> Path:
    """Run one pinned benchmark and baseline pairing.

    Args:
        loaded: Immutable benchmark and baseline registries resolved from the pinned registry commit.
        git_repository: Local checkout that supplies the pinned baseline source.
        benchmark: Versioned benchmark contract to evaluate.
        baseline: Versioned baseline agent contract.
        profile_name: Stable label used to isolate this run family in the output tree.
        profile: Complete evaluation and optional optimizer settings.
        output_root: User-owned root directory for all generated artifacts.
        cache_dir: Cache for immutable registry, dataset, and baseline materializations.
        iteration: One-based optimizer iteration number.
        allowed_hosts: Harbor network allowlist for agent trials.
        model_refs: Experimenter model references; required only for a full run.
        experimenter_sha: Required Git commit for the running Experimenter checkout.
        allow_dirty: Permit uncommitted source only for baseline/validation scoring.
        host_environment: Exact host environment variable names retained for the run.
        explicit_environment: Non-secret environment variables injected into the run.
        validate_only: Materialize and statically validate all split verifiers without trials.
        baseline_only: Evaluate the shared train, validation, and test baseline without optimizing.
        reuse_baseline_from: Completed compatible family whose shared baseline may be linked.

    Returns:
        The validated family directory, baseline summary, or completed iteration summary.

    Raises:
        RuntimeError: If the configured source commit, output family, or execution runtime is incompatible.
        ValueError: If a reusable baseline is incomplete or its locked contract differs.
    """
    if allow_dirty and not validate_only and not baseline_only:
        raise ValueError("--allow-dirty is incompatible with OpenShell runtime image reproducibility")
    if not baseline_only and not validate_only and reuse_baseline_from is None:
        logger.warning(BASELINE_REUSE_WARNING)
    family = output_root / benchmark.id / profile_name / baseline.id
    # Host credentials are resolved by Harbor's task declarations. Forward only
    # the contract's explicit, non-secret agent settings.
    agent_environment = dict(explicit_environment or {})
    config_path = family / "resolved-config.yaml"
    existing_checkout: dict[str, Any] | None = None
    if config_path.is_file():
        existing = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict):
            raise ValueError(f"{config_path} must contain a YAML mapping")
        if "workspace" in existing:
            raise ValueError(
                f"{config_path} contains unsupported field: workspace. "
                "Complete the family with the version that created it, or select a fresh --output directory. "
                "Use --reuse-baseline-from to reuse a compatible completed baseline in the new family."
            )
        existing_checkout = existing.get("experimenter_checkout")
        if not isinstance(existing_checkout, dict) or not isinstance(existing_checkout.get("commit"), str):
            raise ValueError(f"{config_path} is missing experimenter_checkout.commit")
    checkout = verify_experimenter_checkout(experimenter_sha, allow_dirty=allow_dirty)
    metadata = await _dataset_metadata(loaded, benchmark)
    tasks = _selected_tasks(profile, metadata)
    materialized_baseline = _materialize_baseline(baseline, git_repository, cache_dir)
    baseline_dir = materialized_baseline.agent_dir
    baseline_expected_trials = {
        role: len(tasks[role]) * profile.evaluation_attempts for role in ("train", "validation", "test")
    }
    baseline_retry = HarborEvaluatorConfig().retry.model_dump(mode="json")
    for field in ("include_exceptions", "exclude_exceptions"):
        if baseline_retry[field] is not None:
            baseline_retry[field] = sorted(baseline_retry[field])
    family_config = {
        "schema_version": 1,
        "baseline_retry": baseline_retry,
        "registry": {
            "repository": loaded.repository,
            "requested_ref": loaded.requested_ref,
            "resolved_commit": loaded.resolved_commit,
            "digests": loaded.registry_digests,
        },
        "benchmark": benchmark.model_dump(mode="json"),
        "baseline": {**baseline.model_dump(mode="json"), "sha256": _agent_digest(baseline_dir)},
        "profile_name": profile_name,
        "profile": profile.model_dump(mode="json"),
        "task_ids": tasks,
        # The family records its optimizer boundary, even when scoring only.
        "execution_mode": "openshell",
        "allowed_hosts": allowed_hosts,
        "host_environment": sorted(host_environment or []),
        "allow_dirty": allow_dirty,
        "environment": explicit_environment or {},
        "optimizer_models": model_refs.snapshot() if model_refs is not None else None,
        "improver": "coding-agent" if coding_agent is not None else "experimenter",
        "coding_agent": coding_agent.model_dump(mode="json") if coding_agent is not None else None,
        # Existing output families may have recorded a tracked-diff hash under
        # older lock semantics. Preserve it for fingerprint compatibility;
        # new families deliberately lock only the source commit.
        "experimenter_checkout": checkout,
    }
    if codex is not None:
        # Only Codex families carry these keys, so every other family's fingerprint is unchanged.
        family_config["execution_mode"] = "codex"
        family_config["improver"] = "experimenter-codex"
        family_config["codex"] = codex.model_dump(mode="json")
    if baseline_only and existing_checkout is not None and config_path.is_file():
        existing = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if isinstance(existing, dict) and isinstance(existing.get("optimizer_models"), dict):
            family_config["optimizer_models"] = existing["optimizer_models"]
    reused_baseline: dict[str, Any] | None = None
    reuse_metadata: dict[str, str] | None = None
    if reuse_baseline_from is not None:
        reused_baseline, reuse_metadata = _load_reusable_baseline(
            reuse_baseline_from,
            expected_contract=_baseline_contract(family_config),
            expected_trials=baseline_expected_trials,
        )
        if baseline_only and "validation_source" in reuse_metadata:
            raise ValueError("Baseline-only reuse requires completed train, validation and test baseline evidence")
        if (
            not baseline_only
            and not validate_only
            and "validation" not in reused_baseline["splits"]
            and "validation_source" not in reuse_metadata
        ):
            raise ValueError("Shared baseline must contain validation results; run a baseline-only configuration first")
        family_config["baseline_reuse"] = reuse_metadata
    fingerprint = _json_digest(family_config)
    family_config["fingerprint"] = fingerprint
    if config_path.is_file():
        existing = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict):
            raise ValueError(f"{config_path} must contain a YAML mapping")
        if existing.get("fingerprint") != fingerprint:
            # A baseline-only run has no optimizer or runtime dependency. Let the
            # first full iteration add them while preserving the shared baseline
            # contract.
            if (
                not baseline_only
                and existing.get("optimizer_models") is None
                and _baseline_contract(existing) == _baseline_contract(family_config)
            ):
                _write_yaml(config_path, family_config)
            else:
                changed = _configuration_changes(existing, family_config)
                raise RuntimeError(f"Output family configuration mismatch: {family} (changed: {changed or 'unknown'})")
    else:
        _write_yaml(config_path, family_config)
    iteration_dir = family / "iterations" / f"iteration-{iteration:04d}"
    experiment_dir = iteration_dir / "experiment"
    optimizer_result_path = iteration_dir / "optimizer.json"
    completed_optimizer = None
    if not validate_only and not baseline_only:
        if codex is not None:
            strategy_name = CODEX_STRATEGY
        elif coding_agent is not None:
            strategy_name = "coding-agent-control"
        elif profile.optimizer is not None:
            strategy_name = resolve_strategy_metadata(profile.optimizer.strategy)[0]
        else:
            raise ValueError("Full runs require an optimizer or coding-agent configuration")
        if not _complete_iteration(
            iteration_dir / "summary.json",
            fingerprint=fingerprint,
            iteration=iteration,
            expected_trials=baseline_expected_trials["test"],
        ):
            completed_optimizer = _completed_optimizer_result(
                experiment_dir, optimizer_result_path, fingerprint, strategy_name
            )
            if completed_optimizer is None:
                if codex is not None:
                    _validate_codex_runtime(codex)
                else:
                    _validate_openshell_gateway()
    dataset_path = await _materialize_dataset(loaded, benchmark, cache_dir)
    dataset_path = _hydrate_git_task_sources(
        dataset_path,
        tasks,
        metadata,
        registry_repository=loaded.repository,
        registry_commit=loaded.resolved_commit,
        git_repository=git_repository,
        cache_dir=cache_dir,
    )
    role_dataset_paths = _materialize_role_datasets(dataset_path, tasks, cache_dir)
    baseline_datasets = {
        role: HarborDataset.from_ref(
            # The role tree is the selection boundary.  Do not repeat the task
            # IDs as DatasetRef metadata: downstream OpenShell manifests can
            # combine metadata selections, which turns intentionally shared
            # train/validation tasks into a duplicate list.
            DatasetRef(uri=str(role_dataset_paths[role]), metadata={"id": role})
        )
        for role in ("train", "validation", "test")
    }
    baseline_datasets["full"] = HarborDataset.from_ref(
        DatasetRef(
            uri=str(dataset_path),
            metadata={
                "id": "baseline-full",
                "task_ids": _combined_task_ids(tasks),
            },
        )
    )
    _build_required_images(benchmark, loaded.root)
    await _validate_datasets(baseline_datasets, allowed_hosts)
    if validate_only:
        return family

    test_dataset = baseline_datasets["test"]
    expected = baseline_expected_trials["test"]
    family_baseline_path = family / "baseline" / "summary.json"
    if baseline_only or reused_baseline is not None:
        baseline_summary_path, baseline_summary = await _ensure_baseline(
            family=family,
            baseline_dir=baseline_dir,
            datasets=baseline_datasets,
            task_ids=tasks,
            profile=profile,
            allowed_hosts=allowed_hosts,
            agent_env=agent_environment,
            expected_trials=baseline_expected_trials,
            reused_baseline=reused_baseline,
            reuse_metadata=reuse_metadata,
        )
    else:
        baseline_summary_path = family_baseline_path
        baseline_summary = _complete_baseline(family_baseline_path, baseline_expected_trials)
        if baseline_summary is None and (family_baseline_path.exists() or family_baseline_path.is_symlink()):
            raise RuntimeError(
                f"Existing family baseline is incomplete or invalid: {family_baseline_path}. "
                "Resume its baseline-only run or remove the broken artifact before optimizing."
            )
    if baseline_only:
        return baseline_summary_path

    if model_refs is None and coding_agent is None and codex is None:
        raise RuntimeError("Optimizer model references are required unless --baseline-only is selected")

    iteration_summary_path = iteration_dir / "summary.json"
    if _complete_iteration(
        iteration_summary_path,
        fingerprint=fingerprint,
        iteration=iteration,
        expected_trials=expected,
    ):
        return iteration_summary_path
    iteration_dir.mkdir(parents=True, exist_ok=True)
    resolved_run_path = iteration_dir / "resolved-run.yaml"
    resolved_run = {
        "schema_version": 1,
        "fingerprint": fingerprint,
        "iteration": iteration,
        "started_at": datetime.now(UTC).isoformat(),
        "experimenter_checkout": checkout,
        "shared_baseline": str(baseline_summary_path) if baseline_summary is not None else None,
        "shared_baseline_sha256": (
            hashlib.sha256(baseline_summary_path.read_bytes()).hexdigest() if baseline_summary is not None else None
        ),
    }
    if resolved_run_path.exists():
        saved_run = yaml.safe_load(resolved_run_path.read_text(encoding="utf-8"))
        if not isinstance(saved_run, dict) or (saved_run.get("fingerprint"), saved_run.get("iteration")) != (
            fingerprint,
            iteration,
        ):
            raise ValueError(f"Iteration record does not match its benchmark contract: {resolved_run_path}")
        resolved_run = saved_run
    else:
        _write_yaml(resolved_run_path, resolved_run)
    train = DatasetRef(uri=str(role_dataset_paths["train"]), metadata={"id": "train"})
    validation = DatasetRef(
        uri=str(role_dataset_paths["validation"]),
        metadata={"id": "validation"},
    )
    framework_skills = [(loaded.root / relative).resolve() for relative in baseline.framework_skills]
    if completed_optimizer is None and codex is not None:
        await _run_codex_optimizer(
            baseline_dir=baseline_dir,
            agent_spec_path=materialized_baseline.agent_spec_path,
            train=train,
            validation=validation,
            experiment_dir=experiment_dir,
            allowed_hosts=allowed_hosts,
            agent_env=agent_environment,
            profile=profile,
            framework_skills=framework_skills,
            codex=codex,
        )
        completed_optimizer = _completed_optimizer_result(
            experiment_dir, optimizer_result_path, fingerprint, strategy_name
        )
        if completed_optimizer is None:
            raise ValueError(f"Codex optimization produced no completed run: {experiment_dir}")
    if completed_optimizer is None:
        runtime_image_source = resolve_runtime_image_source()
        await _run_optimizer(
            baseline_dir=baseline_dir,
            agent_spec_path=materialized_baseline.agent_spec_path,
            train=train,
            validation=validation,
            experiment_dir=experiment_dir,
            allowed_hosts=allowed_hosts,
            agent_env=agent_environment,
            profile=profile,
            framework_skills=framework_skills,
            model_refs=model_refs,
            coding_agent=coding_agent,
            runtime_image_source=runtime_image_source,
            baseline_family=(
                Path(reuse_metadata["validation_source"])
                if reuse_metadata is not None and "validation_source" in reuse_metadata
                else family
                if reuse_metadata is not None and "selected_tasks" in reuse_metadata
                else Path(reuse_metadata["source_family"])
                if reuse_metadata is not None
                else None
            ),
            baseline_validation_only=reuse_metadata is not None and "validation_source" in reuse_metadata,
            registry_provenance=(
                {
                    "dataset": benchmark.dataset,
                    "resolved_commit": loaded.resolved_commit,
                    "digests": loaded.registry_digests,
                }
                if loaded.local_dataset is None
                else None
            ),
        )
        completed_optimizer = _completed_optimizer_result(
            experiment_dir, optimizer_result_path, fingerprint, strategy_name
        )
        if completed_optimizer is None:
            raise ValueError(f"Optimizer produced no completed run: {experiment_dir}")
    optimizer_summary, execution, winner_label, winner_dir = completed_optimizer
    if baseline_summary is None:
        iteration_baseline_path = iteration_dir / "baseline" / "summary.json"
        baseline_summary = _complete_baseline(iteration_baseline_path, {"test": expected})
        if baseline_summary is None:
            baseline_test = await _evaluate_split(
                agent_dir=baseline_dir,
                dataset=test_dataset,
                root=iteration_dir,
                jobs_dir=Path("baseline/heldout-results"),
                job_name="heldout-baseline",
                attempts=profile.evaluation_attempts,
                concurrency=profile.evaluation_concurrency,
                agent_timeout_multiplier=profile.agent_timeout_multiplier,
                force_build=profile.force_build,
                allowed_hosts=allowed_hosts,
                agent_env=agent_environment,
                trace_dir=_trace_artifact_source(profile),
            )
            baseline_summary = {"schema_version": 1, "splits": {"test": baseline_test}}
            _write_json(iteration_baseline_path, baseline_summary)
        baseline_summary_path = iteration_baseline_path
    resolved_run["shared_baseline"] = str(baseline_summary_path)
    resolved_run["shared_baseline_sha256"] = hashlib.sha256(baseline_summary_path.read_bytes()).hexdigest()
    _write_yaml(resolved_run_path, resolved_run)
    winner_summary_path = iteration_dir / "winner" / "summary.json"
    winner_summary = _complete_summary(winner_summary_path, expected)
    if winner_summary is None:
        winner_summary = await _evaluate_split(
            agent_dir=winner_dir,
            dataset=test_dataset,
            root=iteration_dir,
            jobs_dir=Path("winner/heldout-results"),
            job_name="heldout-winner",
            attempts=profile.evaluation_attempts,
            concurrency=profile.evaluation_concurrency,
            agent_timeout_multiplier=profile.agent_timeout_multiplier,
            force_build=profile.force_build,
            allowed_hosts=allowed_hosts,
            agent_env=agent_environment,
            trace_dir=_trace_artifact_source(profile),
        )
        _write_json(winner_summary_path, winner_summary)
    summary = {
        "schema_version": 1,
        "fingerprint": fingerprint,
        "iteration": iteration,
        "shared_baseline": baseline_summary,
        "optimizer": {"summary": optimizer_summary, "execution": execution, "winner_label": winner_label},
        "winner": winner_summary,
    }
    _write_json(iteration_summary_path, summary)
    return iteration_summary_path
