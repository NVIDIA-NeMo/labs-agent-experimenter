# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run and evaluate the pinned Codex benchmark control inside OpenShell."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import uuid
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, TextIO, cast

import tomlkit
from codex_cli_bin import bundled_codex_path
from pydantic import BaseModel, ConfigDict

from experimenter.coding_agent.config import CodingAgentConfig
from experimenter.coding_agent.history import CodingAgentEvaluationScope
from experimenter.coding_agent.models import write_routed_model_catalog
from experimenter.entities import (
    Candidate,
    DatasetRef,
    EvaluationResult,
    ExperimentRun,
    Proposal,
    ResourceRef,
    RewardMap,
    RewardRecord,
    TokenObservation,
)
from experimenter.experimenter.components.evaluator.remote_harbor import (
    RemoteHarborDataset,
    RemoteHarborDatasetBinding,
    RemoteHarborEvaluatorConfig,
    RemoteHarborOutcomeEvaluator,
)
from experimenter.experimenter.context import ExperimentContext
from experimenter.experimenter.experimenter_backend import LocalExperimenterBackend
from experimenter.experimenter.runner import validate_existing_run
from experimenter.harbor_bridge.contracts import (
    IDENTIFIER_MAX_LENGTH,
    EnvelopeTask,
    EvaluationEnvelope,
    EvaluationSubmission,
)
from experimenter.harbor_bridge.envelopes import transport_tree_digest
from experimenter.openshell.preparation import SandboxRunManifest
from experimenter.runtime_layout import AGENTS_ROOT, TRAIN_TASKS_ROOT

_RUNTIME_MARKER_ENV = "EXPERIMENTER_OPEN_SHELL_RUNTIME"
_BRIDGE_URL_ENV = "EXPERIMENTER_HARBOR_BRIDGE_URL"
_MANIFEST_ENV = "EXPERIMENTER_CODING_AGENT_MANIFEST"
_OUTPUT_ENV = "EXPERIMENTER_CODING_AGENT_OUTPUT"
_CODEX_PROVIDER = "nvidia"
_EVALUATION_STATE_FILE = ".coding-agent-evaluation-state.json"
_TERMINAL_GOAL_STATUSES = {"blocked", "budgetLimited", "complete", "paused", "usageLimited"}


_BASELINE_FILE = "coding-agent-baseline.json"


class _BaselineRecord(BaseModel):
    """Control-owned linkage between original source and its first complete measurement."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    source_digest: str
    envelope: EvaluationEnvelope
    policy: dict[str, Any]
    objectives: list[str]
    status: Literal["pending", "completed"] = "pending"
    invocation: int | None = None
    submission: EvaluationSubmission | None = None
    result_digest: str | None = None


def _write_baseline(output: Path, record: _BaselineRecord) -> None:
    path = output / _BASELINE_FILE
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _baseline_policy(options: RemoteHarborEvaluatorConfig) -> dict[str, Any]:
    """Preserve measurement settings while omitting transport credentials and locations."""
    policy = options.model_dump(
        mode="json",
        exclude={
            "bridge_url",
            "bridge_token_env",
            "jobs_dir",
            "job_name",
            "force_rerun",
            "poll_interval_sec",
            "request_timeout_sec",
            "dependency_setup_read_timeout_sec",
            "dependency_close_read_timeout_sec",
            "evaluation_timeout_sec",
            "queue_timeout_sec",
            "bridge_request_retries",
            "max_archive_bytes",
            "agent_env",
            "allowed_hosts",
        },
    )
    # Harbor stores these as sets. Their JSON list order differs across the
    # controller and evaluation subprocesses, but does not change the policy.
    if isinstance(policy.get("retry"), dict):
        for field in ("include_exceptions", "exclude_exceptions"):
            if policy["retry"].get(field) is not None:
                policy["retry"][field] = sorted(policy["retry"][field])
    return policy


def _baseline_context(manifest_path: Path, manifest: SandboxRunManifest, source: Path) -> _BaselineRecord:
    binding = RemoteHarborDatasetBinding.model_validate_json(
        (manifest_path.parent / manifest.validation_dataset).read_text(encoding="utf-8")
    )
    raw = {**manifest.config.outcome_evaluator_config, "bridge_url": "http://bridge.invalid"}
    raw.pop("agent_env", None)
    raw.pop("allowed_hosts", None)
    policy = _baseline_policy(RemoteHarborEvaluatorConfig.model_validate(raw))
    return _BaselineRecord(
        source_digest=transport_tree_digest(source),
        envelope=EvaluationEnvelope(
            id=binding.envelope_id,
            digest=binding.envelope_digest,
            tasks=[EnvelopeTask(task_id=task.task_id) for task in binding.tasks],
        ),
        policy=policy,
        objectives=[target.name for target in manifest.config.objective_function],
    )


def _initialize_baseline(manifest_path: Path, manifest: SandboxRunManifest, output: Path, source: Path) -> None:
    _write_baseline(output, _baseline_context(manifest_path, manifest, source))


def _validate_baseline_result(record: _BaselineRecord, result: EvaluationResult) -> None:
    n_attempts = int(record.policy.get("n_attempts", 1))
    if isinstance(shared_policy := result.metadata.get("baseline_evaluation_policy"), dict):
        n_attempts = int(shared_policy["attempts"])
    expected = Counter({task.task_id: n_attempts for task in record.envelope.tasks})
    actual = Counter(trial.task_id for trial in result.trials)
    ids = [trial.id for trial in result.trials]
    attempts = [(trial.task_id, trial.attempt) for trial in result.trials if trial.attempt is not None]
    if (
        n_attempts < 1
        or not result.trials
        or actual != expected
        or any(not trial_id for trial_id in ids)
        or len(ids) != len(set(ids))
        or len(attempts) != len(set(attempts))
    ):
        raise RuntimeError("Initial validation baseline has incomplete or duplicate task/attempt coverage")
    if any(
        name not in result.aggregate_metrics or not math.isfinite(result.aggregate_metrics[name])
        for name in record.objectives
    ):
        raise RuntimeError("Initial validation baseline lacks a finite objective metric")


def _complete_baseline(
    *,
    output: Path,
    invocation: int,
    result: EvaluationResult,
    metadata_path: Path,
    history_path: Path,
    options: RemoteHarborEvaluatorConfig,
) -> None:
    record_path = output / _BASELINE_FILE
    if not record_path.is_file():
        return
    record = _BaselineRecord.model_validate_json(record_path.read_text(encoding="utf-8"))
    if record.status == "completed":
        return
    submission = EvaluationSubmission.model_validate_json(metadata_path.read_text(encoding="utf-8"))
    if (
        submission.candidate.digest != record.source_digest
        or submission.envelope != record.envelope
        or submission.run_profile != record.policy.get("run_profile")
        or submission.run_profile != options.run_profile
        or _baseline_policy(options) != record.policy
    ):
        raise RuntimeError("Initial validation baseline submission does not match original source/dataset/policy")
    _validate_baseline_result(record, result)
    record.status = "completed"
    record.invocation = invocation
    record.submission = submission
    record.result_digest = hashlib.sha256(history_path.read_bytes()).hexdigest()
    _write_baseline(output, record)


def codex_app_server_usage(path: Path, model: str) -> list[TokenObservation]:
    """Read the latest cumulative token total for each Codex app-server thread."""
    totals: dict[str, TokenObservation] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            record = codex_app_server_usage_event(event, model)
            if record is not None:
                totals[record.id] = record
    return [totals[key] for key in sorted(totals)]


def codex_app_server_usage_event(event: dict, model: str) -> TokenObservation | None:
    """Normalize one cumulative Codex app-server token update."""
    if not isinstance(event, dict) or event.get("method") != "thread/tokenUsage/updated":
        return None
    params = event.get("params") or {}
    if not isinstance(params, dict):
        return None
    thread_id = params.get("threadId")
    token_usage = params.get("tokenUsage") or {}
    if not isinstance(token_usage, dict):
        return None
    total = token_usage.get("total")
    if not isinstance(thread_id, str) or not isinstance(total, dict):
        return None
    return TokenObservation(
        id=f"codex:{thread_id}",
        model=model,
        input_tokens=total.get("inputTokens"),
        cache_tokens=total.get("cachedInputTokens"),
        output_tokens=total.get("outputTokens"),
        source="Codex app-server",
    )


def _runtime_paths() -> tuple[Path, Path]:
    if os.environ.get(_RUNTIME_MARKER_ENV) != "1":
        raise RuntimeError("The coding-agent control requires an OpenShell runtime")
    manifest = os.environ.get(_MANIFEST_ENV)
    output = os.environ.get(_OUTPUT_ENV)
    if not manifest or not output:
        raise RuntimeError(f"{_MANIFEST_ENV} and {_OUTPUT_ENV} are required")
    return Path(manifest).resolve(), Path(output).resolve()


def _load_manifest(path: Path) -> SandboxRunManifest:
    manifest = SandboxRunManifest.model_validate_json(path.read_text(encoding="utf-8"))
    if manifest.improver != "coding-agent" or manifest.coding_agent is None:
        raise ValueError("Prepared manifest is not a coding-agent run")
    return manifest


def _dataset(manifest_path: Path, manifest: SandboxRunManifest, split: Literal["train", "validation"]):
    if split == "train":
        ref = DatasetRef(uri=Path(TRAIN_TASKS_ROOT).as_uri(), metadata={"id": "train"})
    else:
        binding = (manifest_path.parent / manifest.validation_dataset).resolve()
        ref = DatasetRef(uri=binding.as_uri(), metadata={"id": "validation", "remote_harbor_binding": True})
    return RemoteHarborDataset.from_ref(ref)


def _candidate_job_name(split: str, name: str | None) -> str | None:
    if name is None:
        return None
    job_name = f"agent-1-{split}-candidate-{name}"
    if len(job_name) > IDENTIFIER_MAX_LENGTH or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) is None:
        raise ValueError("Evaluation name is too long or contains unsupported characters")
    return job_name


def _evaluator_options(
    manifest: SandboxRunManifest,
    *,
    output: Path,
    split: str,
    invocation: int | None,
    name: str | None = None,
) -> RemoteHarborEvaluatorConfig:
    suffix = f"{invocation:04d}" if invocation is not None else "final"
    job_name = _candidate_job_name(split, name)
    raw = {
        **manifest.config.outcome_evaluator_config,
        "bridge_url": os.environ[_BRIDGE_URL_ENV],
        "jobs_dir": output / "eval-and-optimize" / "results" / f"agent-1-{split}-control-{suffix}",
        "job_name": job_name or (f"agent-1-{split}-control-final" if invocation is None else None),
        "force_rerun": True,
    }
    raw.pop("agent_env", None)
    raw.pop("allowed_hosts", None)
    return RemoteHarborEvaluatorConfig.model_validate(raw)


def _consume_evaluation_budget(output: Path, maximum: int | None) -> int:
    counter = output / ".coding-agent-evaluation-count"
    try:
        used = int(counter.read_text(encoding="utf-8")) if counter.is_file() else 0
    except ValueError as exc:
        raise RuntimeError("Coding-agent evaluation counter is invalid") from exc
    if maximum is not None and used >= maximum:
        raise RuntimeError(f"Coding-agent evaluation budget exhausted ({maximum})")
    used += 1
    counter.parent.mkdir(parents=True, exist_ok=True)
    counter.write_text(f"{used}\n", encoding="utf-8")
    return used


def _candidate_snapshots(output: Path) -> list[Path]:
    return sorted((output / "coding-agent-candidates").glob("candidate-*/agent-1"))


def _register_candidate(output: Path, candidate: Path, maximum: int, *, name: str | None = None) -> Path:
    """Build and provisionally register a candidate; measurements reuse its identity."""
    baseline = _BaselineRecord.model_validate_json((output / _BASELINE_FILE).read_text(encoding="utf-8"))
    digest = transport_tree_digest(candidate)
    if name == "baseline" and digest != baseline.source_digest:
        raise ValueError("The baseline candidate identity is reserved for unchanged original source")
    if digest == baseline.source_digest and (name is None or name == "baseline" or baseline.status != "completed"):
        return candidate
    if baseline.status != "completed":
        raise RuntimeError("Establish the initial validation baseline before editing agent-1")
    snapshots = _candidate_snapshots(output)
    for snapshot in snapshots:
        record_path = snapshot.parent / "candidate.json"
        record = json.loads(record_path.read_text()) if record_path.is_file() else {}
        if name is not None and record.get("name") == name:
            if transport_tree_digest(snapshot) != digest:
                raise ValueError("Candidate identity already belongs to different source; choose a new candidate name")
            return snapshot
        if name is None and transport_tree_digest(snapshot) == digest:
            return snapshot
    if len(snapshots) >= maximum:
        raise RuntimeError(f"Coding-agent candidate budget exhausted ({maximum}); restore your best tried candidate")
    # Compilation checks the generated Python without importing or executing it.
    # A failed build is not a candidate, matching evolutionary builder accounting.
    for path in candidate.rglob("*.py"):
        if not {".git", ".venv", "__pycache__"}.intersection(path.relative_to(candidate).parts):
            try:
                compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
            except (SyntaxError, ValueError) as exc:
                raise ValueError(f"Candidate build failed: {path.relative_to(candidate)}") from exc
    root = output / "coding-agent-candidates"
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / f".pending-{uuid.uuid4().hex}"
    destination = root / f"candidate-{len(snapshots) + 1:04d}"
    try:
        shutil.copytree(candidate, temporary / "agent-1", ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__"))
        if transport_tree_digest(temporary / "agent-1") != digest:
            raise RuntimeError("Candidate changed while it was being snapshotted")
        (temporary / "candidate.json").write_text(json.dumps({"name": name, "source_digest": digest}) + "\n")
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination / "agent-1"


def _write_evaluation_state(output: Path, state: dict[str, Any]) -> None:
    """Publish an atomic, non-secret status document for the Codex control."""
    path = output / _EVALUATION_STATE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def evaluation_status(output: Path) -> dict[str, Any]:
    """Return the latest interactive evaluation state without starting work."""
    path = output / _EVALUATION_STATE_FILE
    if not path.is_file():
        return {"status": "idle", "message": "No interactive evaluation has started."}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError("Coding-agent evaluation state is invalid") from exc
    if not isinstance(state, dict) or not isinstance(state.get("status"), str):
        raise RuntimeError("Coding-agent evaluation state is invalid")
    return state


@contextmanager
def _evaluation_lock(output: Path, split: str, *, wait: bool = False) -> Iterator[None]:
    """Prevent Codex from starting overlapping Harbor evaluations."""
    lock_path = output / ".coding-agent-evaluation.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            flags = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(lock, flags)
        except BlockingIOError as exc:
            raise RuntimeError(
                "Another coding-agent evaluation is still running. Use `experimenter-coding-agent-control status` until it "
                "returns the completed result; do not start a replacement evaluation."
            ) from exc
        lock.seek(0)
        lock.truncate()
        lock.write(f"{os.getpid()} {split}\n")
        lock.flush()
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


async def evaluate(
    split: Literal["train", "validation"],
    *,
    manifest_path: Path,
    output: Path,
    count_toward_budget: bool = True,
    name: str | None = None,
    candidate_name: str | None = None,
) -> EvaluationResult:
    """Evaluate the current coding-agent candidate through the Harbor Bridge."""
    manifest = _load_manifest(manifest_path)
    assert manifest.coding_agent is not None
    candidate = Path(AGENTS_ROOT) / "agent-1"
    if not candidate.is_dir():
        raise FileNotFoundError(f"Coding-agent candidate is missing: {candidate}")
    _candidate_job_name(split, name)
    _candidate_job_name(split, candidate_name)
    with _evaluation_lock(output, split, wait=not count_toward_budget):
        invocation = (
            _consume_evaluation_budget(
                output,
                manifest.coding_agent.max_evaluations if manifest.coding_agent.candidate_count is None else None,
            )
            if count_toward_budget
            else None
        )
        candidate_state = (
            {
                "candidates_tried": len(_candidate_snapshots(output)),
                "candidate_count": manifest.coding_agent.candidate_count,
                "candidate_source": str(candidate),
            }
            if manifest.coding_agent.candidate_count is not None
            else {}
        )
        if invocation is not None:
            _write_evaluation_state(
                output, {"status": "running", "split": split, "invocation": invocation, **candidate_state}
            )
        new_snapshot: Path | None = None
        submission_metadata: Path | None = None
        try:
            dataset = _dataset(manifest_path, manifest, split)
            options = _evaluator_options(manifest, output=output, split=split, invocation=invocation, name=name)
            evaluator = RemoteHarborOutcomeEvaluator(options, experiment_dir=output)
            if count_toward_budget and manifest.coding_agent.candidate_count is not None:
                previous = _candidate_snapshots(output)
                working = candidate
                candidate = _register_candidate(
                    output, candidate, manifest.coding_agent.candidate_count, name=candidate_name
                )
                if candidate != working and candidate not in previous:
                    new_snapshot = candidate
                submission_metadata = evaluator._result_dir(candidate, dataset, options) / "metadata.json"
                candidate_state.update(
                    candidates_tried=len(_candidate_snapshots(output)), candidate_source=str(candidate)
                )
                _write_evaluation_state(
                    output, {"status": "running", "split": split, "invocation": invocation, **candidate_state}
                )
            pending_path = output / _BASELINE_FILE
            evaluation_candidate = candidate
            if invocation is not None and split == "validation" and pending_path.is_file():
                pending = _BaselineRecord.model_validate_json(pending_path.read_text(encoding="utf-8"))
                if pending.status == "pending":
                    if transport_tree_digest(candidate) != pending.source_digest:
                        raise RuntimeError("Establish the initial validation baseline before editing agent-1")
                    evaluation_candidate = Path(AGENTS_ROOT) / "agent-0"
            result = await evaluator.run(evaluation_candidate, dataset)
            history = output / "coding-agent-evaluations"
            history.mkdir(parents=True, exist_ok=True)
            suffix = f"{invocation:04d}" if invocation is not None else "final"
            history_path = history / f"{suffix}-{split}.json"
            scope = CodingAgentEvaluationScope(
                candidate=candidate.name,
                revision=name,
                task_ids=[task.id for task in dataset.tasks],
                attempts=1 if options.run_profile == "smoke" else options.n_attempts,
            )
            saved = result.model_copy(update={"metadata": {**result.metadata, "coding_agent": scope.model_dump()}})
            temporary = history_path.with_name(f".{history_path.name}.{uuid.uuid4().hex}.tmp")
            try:
                temporary.write_text(saved.model_dump_json(indent=2) + "\n", encoding="utf-8")
                temporary.replace(history_path)
            finally:
                temporary.unlink(missing_ok=True)
            if invocation is not None and split == "validation" and pending_path.is_file():
                _complete_baseline(
                    output=output,
                    invocation=invocation,
                    result=result,
                    metadata_path=evaluator._result_dir(evaluation_candidate, dataset, options) / "metadata.json",
                    history_path=history_path,
                    options=options,
                )
        except BaseException as exc:
            # The evaluator writes provenance only after validating the archive
            # and the complete submission contract, before attempting the POST.
            # Local preflight failures are not candidate evaluation attempts.
            if new_snapshot is not None and (submission_metadata is None or not submission_metadata.is_file()):
                shutil.rmtree(new_snapshot.parent)
                candidate_state.update(
                    candidates_tried=len(_candidate_snapshots(output)),
                    candidate_source=str(Path(AGENTS_ROOT) / "agent-1"),
                    candidate_slot_released=True,
                )
            if invocation is not None:
                status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
                _write_evaluation_state(
                    output,
                    {
                        "status": status,
                        "split": split,
                        "invocation": invocation,
                        "error": None if status == "cancelled" else f"{type(exc).__name__}: {exc}",
                        **candidate_state,
                    },
                )
            raise
        if invocation is not None:
            _write_evaluation_state(
                output,
                {
                    "status": "completed",
                    "split": split,
                    "invocation": invocation,
                    "result": _score_document(result),
                    **candidate_state,
                },
            )
        return result


async def _run_cli_evaluation(
    split: Literal["train", "validation"],
    *,
    manifest_path: Path,
    output: Path,
    name: str | None = None,
    candidate_name: str | None = None,
) -> EvaluationResult:
    """Cancel the remote evaluation cleanly when Codex terminates its command."""
    task = asyncio.create_task(
        evaluate(split, manifest_path=manifest_path, output=output, name=name, candidate_name=candidate_name)
    )
    loop = asyncio.get_running_loop()
    installed: list[signal.Signals] = []

    def request_cancellation() -> None:
        if not task.done() and not task.cancelling():
            task.cancel()

    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signum, request_cancellation)
        except (NotImplementedError, RuntimeError):
            continue
        installed.append(signum)
    try:
        return await task
    finally:
        for signum in installed:
            loop.remove_signal_handler(signum)


def _score_document(result: EvaluationResult) -> dict[str, Any]:
    completed = [trial for trial in result.trials if trial.status == "completed"]
    trial_counts = result.metadata.get("trial_counts") or {
        "total": len(result.trials),
        "completed": len(completed),
        "errors": len(result.trials) - len(completed),
    }
    reward_metrics = result.metadata.get("reward_metrics") or {
        "including_errors": result.aggregate_metrics.get("reward"),
        "excluding_errors": result.aggregate_metrics.get("reward"),
    }
    return {
        "evaluation": result.id,
        "aggregate_metrics": result.aggregate_metrics,
        "reward_metrics": reward_metrics,
        "trial_counts": trial_counts,
        "trials": [
            {
                "task_id": trial.task_id,
                "status": trial.status,
                "metrics": {name: metric.value for name, metric in trial.metrics.items()},
                "error": trial.error,
            }
            for trial in result.trials
        ],
    }


def _write_codex_config(home: Path, manifest: SandboxRunManifest) -> Path:
    assert manifest.coding_agent is not None
    home.mkdir(parents=True, exist_ok=True)
    model_catalog = write_routed_model_catalog(
        home,
        manifest.coding_agent.model,
        supports_parallel_tool_calls=manifest.coding_agent.supports_parallel_tool_calls,
    )
    document = tomlkit.document()
    document["model"] = manifest.coding_agent.model
    document["model_provider"] = _CODEX_PROVIDER
    document["model_reasoning_effort"] = manifest.coding_agent.reasoning_effort
    document["model_catalog_json"] = str(model_catalog)
    # The container owns PATH; /etc/profile drops its virtualenv in login shells.
    document["allow_login_shell"] = False
    features = tomlkit.table()
    features["goals"] = True
    # Pinned Codex captures snapshots through a login shell, resetting PATH too.
    features["shell_snapshot"] = False
    document["features"] = features
    providers = tomlkit.table()
    provider = tomlkit.table()
    provider["name"] = "NVIDIA Inference API"
    provider["base_url"] = manifest.coding_agent.inference_base_url.rstrip("/")
    provider["env_key"] = "INFERENCE_API_KEY"
    provider["wire_api"] = "responses"
    providers[_CODEX_PROVIDER] = provider
    document["model_providers"] = providers
    path = home / "config.toml"
    path.write_text(tomlkit.dumps(document), encoding="utf-8")
    return path


def _format_duration(seconds: int) -> str:
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
    if minutes:
        parts.append(f"{minutes} minute{'s' if minutes != 1 else ''}")
    if seconds or not parts:
        parts.append(f"{seconds} second{'s' if seconds != 1 else ''}")
    return " ".join(parts)


def _initial_prompt(config: CodingAgentConfig, *, ethos_path: Path | None = None) -> str:
    """Keep the original workspace/workflow contract shared across budget modes."""
    ethos_instruction = (
        f"- Before editing the agent, read its ETHOS file at `{ethos_path}` and preserve its requirements. "
        "If you cannot read it, report the failure before proceeding.\n"
        if ethos_path is not None
        else ""
    )
    candidate_mode = config.candidate_count is not None
    candidate_option = " --candidate <candidate-id>" if candidate_mode else ""
    failure_accounting = (
        "candidate accounting is described below."
        if candidate_mode
        else "failed calls still consume the evaluation budget."
    )
    if candidate_mode:
        objective = f"""Persistent optimization objective:
- Before doing any other work, call `create_goal`: try exactly {config.candidate_count} built candidates,
  compare the evidence, and leave your preferred working candidate in `/workspace/agents/agent-1`.
  Do not set a token budget. Keep the goal active until the candidate budget is used and selection is finished.
- Reaching a reward target, finding a strong candidate, or running out of ideas is not permission to stop early.
  Mark the goal blocked only for a concrete technical impediment after reasonable recovery attempts."""
        cycle_requirement = ""
    else:
        target_gain = f"{config.target_validation_gain:.2f}"
        target_percentage_points = f"{config.target_validation_gain * 100:g}"
        objective = f"""Persistent optimization objective:
- Before doing any other work, call `create_goal` with this objective: improve the validation reward of the agent under test by at least +{target_gain} absolute ({target_percentage_points} percentage points) over its initial measurement, complete at least {config.min_optimization_cycles} distinct evidence-driven change-and-validation cycles, and leave the best verified candidate in `agent-1`. Do not set a token budget on this goal; the experiment's wall-clock and evaluation limits below are authoritative.
- Keep that goal active across turns. Mark it complete only after both the required gain and minimum cycle count are verified. If either condition is unmet, continue working automatically rather than ending the run. Mark it blocked only for a concrete technical impediment that persists after reasonable recovery attempts; exhausted ideas, a weak result, or a failed hypothesis are not blockers."""
        cycle_requirement = f"""- A cycle counts only when it tests a distinct candidate change and produces a completed validation result. Re-running an unchanged candidate, inspecting files, or performing train-only checks does not count. Complete at least {config.min_optimization_cycles} cycles, even if an earlier cycle reaches the target, and preserve the best verified candidate while exploring later ideas.
"""
    return f"""{objective}

Requested improvement:
{config.prompt}

Experiment workspace contract:
- Your current working directory is `/workspace/agents/agent-1`. This is the candidate that every interactive evaluation and the final automatic verification will evaluate. Leave your best working implementation here when you finish.
- `/workspace/agents/agent-0` is the unchanged baseline reference. You may inspect it, but treat it as read-only. Editing it would not change already-recorded baseline scores and would make the run harder to reproduce.
{ethos_instruction}- The complete training tasks are available in `/workspace/tasks/train`, including their instructions, environments, tests, and any training-only reference solutions. Use them to understand failures and build general fixes.
- Validation task contents are private. `experimenter-coding-agent-control evaluate validation` returns measured results through the host Harbor Bridge without exposing those tasks.

Evaluation workflow:
- Run `experimenter-coding-agent-control evaluate train{candidate_option} --name <name>`  to measure the current `agent-1` on training tasks.
- Run `experimenter-coding-agent-control evaluate validation{candidate_option} --name <name>` sparingly to compare promising candidates on hidden validation tasks.
- Reuse the same name only while the candidate is unchanged. The same name on the same split identifies one bridge submission; changing the candidate under that name is rejected.
- Treat `reward_metrics.including_errors` as the comparable optimization score. Also inspect `reward_metrics.excluding_errors` and `trial_counts.errors`: a higher completed-only score caused by more errored trials is not an improvement.
- An evaluation can run silently for a long time, and your command tool may yield while its command remains `in_progress`. This is not a detached or failed evaluation. Run `experimenter-coding-agent-control status` to inspect it without starting another evaluation. Poll `status` at reasonable intervals until it returns `"status": "completed"`, then analyze its `result` before doing anything else.
- Never invoke `evaluate` again while `status` is `running`, never start unrelated commands in parallel with an evaluation, and never finish your turn before its status is `completed`, `failed`, or `cancelled`. Overlapping evaluations are rejected.
- Start by evaluating the unchanged `agent-1` on validation and record that score before editing it. If that measurement fails or is cancelled, the baseline remains pending: retry unchanged source before editing. Use a fresh evaluation name after a failed or cancelled named submission; {failure_accounting}
- Then repeat this complete cycle: inspect task-level evidence; form a concrete, general hypothesis; edit `agent-1`; run focused train checks when useful; evaluate the changed candidate on validation; compare it with both the initial baseline and the best result so far; keep the stronger candidate; and choose the next hypothesis from the observed failures and regressions.
{cycle_requirement}- Keep a concise ledger of each candidate, hypothesis, validation score, delta from the initial measurement, and keep/revert decision so that later changes do not accidentally replace a stronger candidate. Do not modify evaluation tasks or their verifiers.

Budget and stopping:
{_budget_prompt(config)}- Before finishing, verify that `agent-1` is working and contains the best candidate you found. Summarize the hypotheses tried, evaluation evidence, remaining weaknesses, and final choice.
"""


def _budget_prompt(config: CodingAgentConfig) -> str:
    """Describe only the accounting and stopping rules specific to each budget."""
    if config.candidate_count is not None:
        return f"""- Use `--candidate baseline` for the initial unchanged baseline; this identity is reserved for original source.
- Use a new candidate identity (c1, c2, ...) for every hypothesis you build. Reuse that exact identity for train,
  validation and retries of unchanged source, with a fresh submission name where needed. Distinct built candidates
  count separately even when their source bytes are identical. Re-evaluating an existing candidate never adds a slot.
- Every successfully built, submitted candidate consumes one slot, even if evaluation fails.
  Local archive or submission-validation failures before a request can be sent do not consume a slot; check status.
  The harness snapshots it under the output directory's `coding-agent-candidates/candidate-NNNN/agent-1`.
  The unchanged baseline, failed Python builds, train plus validation of the same candidate, and final automatic
  verification do not consume additional slots. Restore snapshots to compare or select earlier candidates.
- Status additionally reports candidates_tried, candidate_count and candidate_source (the absolute snapshot path).
- The budget is exactly {config.candidate_count} built candidates. There is no overall wall-clock or
  evaluation-call budget in this mode; each evaluation still has its configured timeout.
- Continue with different hypotheses until all candidate slots have been tried, regardless of measured gain.
  A failed evaluation still counts as an attempt; retrying its unchanged source costs no additional candidate.
- Once the budget is used, do not create or evaluate new source versions. Finish any evaluations of tried source
  needed to choose the best candidate in your judgment. Restore that exact snapshot into `agent-1`, or restore
  the original baseline if none is preferable. Do not edit the selected source after restoring it.
- Then mark the goal complete and summarize the candidates tried, evaluation evidence, and your final choice.
  The harness automatically verifies the selected `agent-1` on train and validation.
"""
    assert config.max_runtime_seconds is not None
    target_gain = f"{config.target_validation_gain:.2f}"
    return f"""- Elapsed time is the primary budget. You have at most {_format_duration(config.max_runtime_seconds)} for interactive optimization.
- You may make at most {config.max_evaluations} interactive evaluation calls. This is a hard safety ceiling, not a suggested stopping point or a requirement to spend calls without a hypothesis. Final automatic train and validation verification do not consume it.
- The voluntary stopping conditions are conjunctive: you need both at least {config.min_optimization_cycles} completed cycles and at least +{target_gain} absolute validation reward over the initial measurement. Reaching only one condition is not success and is not permission to stop.
- After the minimum cycle count, continue evidence-driven cycles while below the target and enough wall-clock time remains for another useful cycle. Change strategy when a line of attack stalls: revisit traces and task-level failures, compare with `agent-0`, revert to the best candidate, and test a materially different hypothesis.
- Do not stop early to conserve unused evaluation calls, because one attempt failed, because progress is uncertain, or to spend time polishing a report. Keep `agent-1` usable after every cycle so the external timeout can safely preserve and verify the best candidate.
- The harness enforces the wall-clock deadline. If it expires, it will stop Codex and automatically evaluate the current candidate. Before that external stop, voluntarily finish below the required gain only if the remaining time cannot support one useful cycle or a concrete technical blocker prevents progress. Never claim success unless both completion conditions are met.
"""


def _install_framework_skills(manifest_path: Path, manifest: SandboxRunManifest) -> None:
    skills_root = Path.home() / ".agents" / "skills"
    for relative in manifest.framework_skills_dirs:
        source = (manifest_path.parent / relative).resolve()
        prefix, separator, suffix = source.name.partition("-")
        # Current staging preserves skill names; older manifests used a numeric
        # prefix. Strip only that legacy prefix, never a skill's own name.
        name = suffix if separator and prefix.isdecimal() else source.name
        target = skills_root / name
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, target)


def _initial_validation_result(
    output: Path,
    *,
    manifest_path: Path | None = None,
    manifest: SandboxRunManifest | None = None,
    source: Path | None = None,
) -> EvaluationResult:
    """Load only the explicitly established unchanged-source baseline measurement."""
    path = output / _BASELINE_FILE
    if not path.is_file():
        raise RuntimeError("Codex control did not record the required initial validation baseline")
    record = _BaselineRecord.model_validate_json(path.read_text(encoding="utf-8"))
    if record.status != "completed" or record.invocation is None or record.submission is None:
        raise RuntimeError("Codex control did not complete the required initial validation baseline")
    if manifest_path is not None and manifest is not None and source is not None:
        expected = _baseline_context(manifest_path, manifest, source)
        for field in ("source_digest", "envelope", "policy", "objectives"):
            if getattr(record, field) != getattr(expected, field):
                raise RuntimeError("Initial validation baseline context changed")
    submission = record.submission
    if (
        submission.candidate.digest != record.source_digest
        or submission.envelope != record.envelope
        or submission.run_profile != record.policy.get("run_profile")
    ):
        raise RuntimeError("Initial validation baseline submission provenance changed")
    history = output / "coding-agent-evaluations" / f"{record.invocation:04d}-validation.json"
    content = history.read_bytes()
    if hashlib.sha256(content).hexdigest() != record.result_digest:
        raise RuntimeError("Initial validation baseline result changed")
    result = EvaluationResult.model_validate_json(content)
    _validate_baseline_result(record, result)
    return result


def _candidate_record(
    *,
    label: str,
    run_id: str,
    artifact: Path,
    ancestor: str | None,
    description: str,
    rewards: dict[str, RewardRecord] | None = None,
) -> Candidate:
    proposal = Proposal(
        ancestor=ancestor,
        description=description,
        kind="coding-agent-control" if ancestor is not None else "import",
        payload={},
    )
    candidate = Candidate(
        label=label,
        run_id=run_id,
        ancestor=ancestor,
        generation=0 if ancestor is None else 1,
        generated_from=proposal,
        description=description,
        artifact=ResourceRef(uri=artifact.resolve().as_uri(), description=description),
        rewards=RewardMap(rewards or {}),
    )
    return candidate


def _terminate_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=10)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _run_codex_app_server(
    command: list[str],
    *,
    cwd: Path,
    environment: dict[str, str],
    initial_prompt: str,
    timeout: int | None,
    log_path: Path,
    on_usage: Callable[[TokenObservation], None] | None = None,
    usage_model: str | None = None,
    candidate_budget: int | None = None,
    candidate_output: Path | None = None,
) -> tuple[str, str]:
    """Run one persistent Codex thread until its native Goal reaches a terminal state."""
    process = subprocess.Popen(  # noqa: S603
        command,
        cwd=cwd,
        env=environment,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=1,
        start_new_session=True,
    )
    timed_out = threading.Event()

    def terminate() -> None:
        if process.poll() is not None:
            return
        timed_out.set()
        _terminate_process(process)

    def drain_stderr() -> None:
        assert process.stderr is not None
        with log_path.with_name("codex-stderr.log").open("w", encoding="utf-8") as stream:
            for line in process.stderr:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)

    def send(message: dict[str, Any], stream: TextIO) -> None:
        line = json.dumps(message, separators=(",", ":"))
        stream.write(line + "\n")
        stream.flush()

    assert process.stdin is not None
    assert process.stdout is not None
    stdin = cast(TextIO, process.stdin)
    client_log_path = log_path.with_name("codex-client.jsonl")
    request_id = 0

    def request(method: str, params: dict[str, Any], client_stream: TextIO) -> int:
        nonlocal request_id
        request_id += 1
        message = {"id": request_id, "method": method, "params": params}
        send(message, stdin)
        send(message, client_stream)
        return request_id

    timer = threading.Timer(timeout, terminate) if timeout is not None else None
    stderr_thread = threading.Thread(target=drain_stderr, name="codex-app-server-stderr", daemon=True)
    stderr_thread.start()
    if timer is not None:
        timer.start()
    thread_id: str | None = None
    terminal_goal_status: str | None = None
    goal_seen = False
    turn_started = False
    turn_request_id: int | None = None
    try:
        with (
            log_path.open("w", encoding="utf-8") as stream,
            client_log_path.open("w", encoding="utf-8") as client_stream,
        ):
            initialize_id = request(
                "initialize",
                {
                    "clientInfo": {"name": "experimenter", "version": "1"},
                    "capabilities": {"experimentalApi": True},
                },
                client_stream,
            )
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if message.get("id") == initialize_id:
                    if "error" in message:
                        raise RuntimeError(f"Codex app-server initialize failed: {message['error']}")
                    initialized = {"method": "initialized"}
                    send(initialized, stdin)
                    send(initialized, client_stream)
                    request(
                        "thread/start",
                        {
                            "approvalPolicy": "never",
                            "cwd": str(cwd),
                            "ephemeral": False,
                            "sandbox": "danger-full-access",
                        },
                        client_stream,
                    )
                    continue
                if message.get("id") == 2:
                    if "error" in message:
                        raise RuntimeError(f"Codex thread/start failed: {message['error']}")
                    thread = message.get("result", {}).get("thread", {})
                    thread_id = thread.get("id")
                    if not isinstance(thread_id, str):
                        raise RuntimeError("Codex thread/start returned no thread id")
                    turn_request_id = request(
                        "turn/start",
                        {"input": [{"type": "text", "text": initial_prompt}], "threadId": thread_id},
                        client_stream,
                    )
                    continue
                if turn_request_id is not None and message.get("id") == turn_request_id:
                    if "error" in message:
                        raise RuntimeError(f"Codex turn/start failed: {message['error']}")
                    turn_started = True
                    continue
                method = message.get("method")
                params = message.get("params", {})
                if on_usage is not None and usage_model is not None:
                    usage = codex_app_server_usage_event(message, usage_model)
                    if usage is not None:
                        on_usage(usage)
                if method == "thread/goal/updated" and params.get("threadId") == thread_id:
                    goal_seen = True
                    status = params.get("goal", {}).get("status")
                    if status in _TERMINAL_GOAL_STATUSES:
                        terminal_goal_status = str(status)
                elif method == "thread/goal/cleared" and params.get("threadId") == thread_id:
                    raise RuntimeError("Codex cleared its optimization Goal before completing it")
                elif method == "turn/completed" and params.get("threadId") == thread_id:
                    turn_status = params.get("turn", {}).get("status")
                    if turn_status == "failed":
                        raise RuntimeError("Codex turn failed; see the app-server trace")
                    if terminal_goal_status is not None:
                        assert thread_id is not None
                        if candidate_budget is not None and terminal_goal_status == "complete":
                            assert candidate_output is not None
                            used = len(_candidate_snapshots(candidate_output))
                            if used < candidate_budget:
                                terminal_goal_status = None
                                turn_request_id = request(
                                    "turn/start",
                                    {
                                        "threadId": thread_id,
                                        "input": [
                                            {
                                                "type": "text",
                                                "text": (
                                                    f"Only {used}/{candidate_budget} candidate slots have been tried. "
                                                    "Reactivate your goal and continue building and trying candidates. "
                                                    "Do not finish early because of reward gain or exhausted ideas."
                                                ),
                                            }
                                        ],
                                    },
                                    client_stream,
                                )
                                continue
                        _terminate_process(process)
                        return terminal_goal_status, thread_id
                    if turn_started and not goal_seen:
                        raise RuntimeError("Codex completed its first turn without creating the required Goal")
        returncode = process.wait()
    finally:
        if timer is not None:
            timer.cancel()
            timer.join()
        _terminate_process(process)
        stderr_thread.join(timeout=10)
    if timed_out.is_set():
        return "timeLimit", thread_id or "unknown"
    raise RuntimeError(f"Codex app-server exited with status {returncode}; see {log_path}")


async def run_control(manifest_path: Path, *, output: Path) -> str:
    """Run one persistent Codex session, then persist its final train/validation measurements."""
    manifest = _load_manifest(manifest_path)
    assert manifest.coding_agent is not None
    source = (manifest_path.parent / manifest.agent).resolve()
    backend = LocalExperimenterBackend(path=output)
    validate_existing_run(root=output.resolve(), strategy_name="coding-agent-control", supports_resume=False)
    run_id = str(uuid.uuid4())
    run = ExperimentRun(
        id=run_id,
        agent=str(source),
        strategy="coding-agent-control",
        config_snapshot={"coding_agent": manifest.coding_agent.model_dump(mode="json")},
    )
    await backend.create_run(run=run)
    agents = Path(AGENTS_ROOT)
    baseline = agents / "agent-0"
    candidate = agents / "agent-1"
    if not baseline.exists():
        shutil.copytree(source, baseline)
    if not candidate.exists():
        shutil.copytree(source, candidate)
    ctx = ExperimentContext(
        backend=backend,
        run=run,
        root=output,
        agent_dir=source,
    )
    baseline_record = _candidate_record(
        label="agent-0",
        run_id=run_id,
        artifact=baseline,
        ancestor=None,
        description="baseline: the agent under test, unchanged",
    )
    await ctx.create_candidate(baseline_record)
    winner_record = _candidate_record(
        label="agent-1",
        run_id=run_id,
        artifact=candidate,
        ancestor="agent-0",
        description="standard coding-agent control result",
    )
    await ctx.create_candidate(winner_record)

    try:
        _initialize_baseline(manifest_path, manifest, output, source)

        codex_home = output / "codex-home"
        _write_codex_config(codex_home, manifest)
        _install_framework_skills(manifest_path, manifest)
    except Exception:
        run.status = "failed"
        await backend.update_run(run=run)
        raise
    log_dir = output / "coding-agent"
    log_dir.mkdir(parents=True, exist_ok=True)
    command = [
        str(bundled_codex_path()),
        "app-server",
        "--listen",
        "stdio://",
    ]
    environment = {
        **os.environ,
        # OpenShell can replace image PATH; keep this interpreter's installed CLIs available.
        # Do not resolve Python's symlink: its parent identifies the active virtualenv.
        "PATH": os.pathsep.join(part for part in (str(Path(sys.executable).parent), os.environ.get("PATH")) if part),
        "CODEX_HOME": str(codex_home),
        _MANIFEST_ENV: str(manifest_path),
        _OUTPUT_ENV: str(output),
    }
    log_path = log_dir / "codex.jsonl"
    event_loop = asyncio.get_running_loop()
    observed_usage: dict[str, TokenObservation] = {}

    def record_usage(usage: TokenObservation) -> None:
        observed_usage[usage.id] = usage
        asyncio.run_coroutine_threadsafe(ctx.record_usage(list(observed_usage.values())), event_loop).result()

    try:
        try:
            goal_status, thread_id = await asyncio.to_thread(
                _run_codex_app_server,
                command,
                cwd=candidate,
                environment=environment,
                initial_prompt=_initial_prompt(
                    manifest.coding_agent,
                    ethos_path=(manifest_path.parent / manifest.ethos).resolve()
                    if manifest.ethos is not None
                    else None,
                ),
                timeout=(
                    manifest.coding_agent.max_runtime_seconds if manifest.coding_agent.candidate_count is None else None
                ),
                log_path=log_path,
                on_usage=record_usage,
                usage_model=manifest.coding_agent.model,
                candidate_budget=manifest.coding_agent.candidate_count,
                candidate_output=output,
            )
        finally:
            if log_path.is_file():
                await ctx.record_usage(codex_app_server_usage(log_path, manifest.coding_agent.model))
    except Exception:
        run.status = "failed"
        await backend.update_run(run=run)
        raise
    time_budget_reached = goal_status == "timeLimit"

    try:
        initial_validation = _initial_validation_result(
            output, manifest_path=manifest_path, manifest=manifest, source=source
        )
        if transport_tree_digest(baseline) != transport_tree_digest(source):
            raise RuntimeError("The original agent-0 baseline source changed during Codex control")
        if manifest.coding_agent.candidate_count is not None:
            snapshots = _candidate_snapshots(output)
            if goal_status != "complete" or len(snapshots) != manifest.coding_agent.candidate_count:
                raise RuntimeError(
                    f"Codex did not complete its candidate budget: {len(snapshots)}/"
                    f"{manifest.coding_agent.candidate_count} tried, Goal status {goal_status}"
                )
            selected_digest = transport_tree_digest(candidate)
            if selected_digest not in {transport_tree_digest(path) for path in [baseline, *snapshots]}:
                raise RuntimeError("Codex selected untried source instead of a candidate snapshot or the baseline")
        evaluations = {
            split: await evaluate(split, manifest_path=manifest_path, output=output, count_toward_budget=False)
            for split in ("train", "validation")
        }
        baseline_record.rewards = RewardMap(
            {
                "validation": RewardRecord(
                    metrics={name: float(value) for name, value in initial_validation.aggregate_metrics.items()},
                    trials=initial_validation.trials,
                    metadata=initial_validation.metadata,
                )
            }
        )
        await ctx.save_candidate(baseline_record)
        winner_record.rewards = RewardMap(
            {
                split: RewardRecord(
                    metrics={name: float(value) for name, value in result.aggregate_metrics.items()},
                    trials=result.trials,
                    metadata=result.metadata,
                )
                for split, result in evaluations.items()
            }
        )
        await ctx.save_candidate(winner_record)
        completion = "reached its time budget" if time_budget_reached else f"finished with Goal status {goal_status}"
        if manifest.coding_agent.candidate_count is not None:
            completion = f"tried {manifest.coding_agent.candidate_count} candidates and selected its preferred source"
        run.status = "completed"
        run.runtime_metadata = {"codex_thread_id": thread_id, "codex_goal_status": goal_status}
        if manifest.coding_agent.candidate_count is not None:
            run.runtime_metadata["candidates_tried"] = len(_candidate_snapshots(output))
        run.winner_agent = "agent-1"
        run.summary = f"Standard coding-agent control {completion}; agent-1 is the final edited candidate."
        await ctx.report_progress(completed=1, total=1, unit="run")
    except Exception:
        run.status = "failed"
        await backend.update_run(run=run)
        raise
    return run.summary or "Standard coding-agent control completed."


def main() -> None:
    """Run the control or expose its bounded evaluation command to Codex."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--manifest", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("split", choices=("train", "validation"))
    evaluate_parser.add_argument("--name", help="Submission name for this measurement; use a fresh name after failure")
    evaluate_parser.add_argument(
        "--candidate", help="Candidate identity reused across splits and retries; baseline is reserved"
    )
    subparsers.add_parser("status")
    args = parser.parse_args()
    if args.command == "run":
        print(asyncio.run(run_control(args.manifest, output=args.output)))
        return
    manifest_path, output = _runtime_paths()
    if args.command == "status":
        print(json.dumps(evaluation_status(output), indent=2))
        return
    result = asyncio.run(
        _run_cli_evaluation(
            args.split, manifest_path=manifest_path, output=output, name=args.name, candidate_name=args.candidate
        )
    )
    print(json.dumps(_score_document(result), indent=2))


if __name__ == "__main__":
    main()
