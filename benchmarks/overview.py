# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only overview and bounded artifact access for submitted benchmark runs."""

import fcntl
import json
import math
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from benchmarks.submissions import SubmissionError, _directory, _record, output_root
from experimenter.coding_agent.history import CodingAgentEvaluationScope
from experimenter.entities import EvaluationResult


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _active(directory: Path) -> bool:
    try:
        fd = os.open(directory / "worker.lock", os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False
    finally:
        os.close(fd)


def _modified(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _latest_run_snapshot(output: Path) -> tuple[Path, dict[str, Any]] | None:
    if not output.is_dir():
        return None
    patterns = (
        "*/*/*/iterations/*/experiment/eval-and-optimize/run.json",
        "*/*/*/iterations/*/experiment/openshell-live/eval-and-optimize/run.json",
    )
    paths = sorted((path for pattern in patterns for path in output.glob(pattern)), key=_modified, reverse=True)
    for path in paths:
        if not path.resolve().is_relative_to(output.resolve()):
            continue
        if payload := _read_json(path):
            return path, payload
    return None


def _timestamp(value: object) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (ValueError, OverflowError):
        return None


def _trial_task_id(result: dict[str, Any], trial_name: str) -> str:
    """Resolve Harbor task identity from metadata or the trial name."""
    task_ref = result.get("task_id")
    if isinstance(task_ref, dict):
        task_path = task_ref.get("path")
        if isinstance(task_path, str) and task_path:
            return Path(task_path).name
    task_name = result.get("task_name")
    if isinstance(task_name, str) and task_name:
        return task_name.rsplit("/", 1)[-1]
    return trial_name.rsplit("__", 1)[0]


def _job_progress(
    output: Path, job: Path, *, candidate: str | None, split: str, task_ids: set[str], role: str | None = None
) -> dict[str, Any] | None:
    if not job.resolve().is_relative_to(output.resolve()):
        return None
    config = _read_json(job / "config.json")
    if not config:
        return None
    # Harbor omits default values when persisting job configuration.
    attempts = config.get("n_attempts", 1)
    if type(attempts) is not int or attempts < 1 or not task_ids:
        return None
    summary = _read_json(job / "result.json") or {}
    completed = errors = 0
    last_trial_finished: float | None = None
    for result_path in job.glob("*/result.json"):
        if not result_path.resolve().is_relative_to(output.resolve()):
            continue
        result = _read_json(result_path)
        if not result or not result.get("finished_at"):
            continue
        trial = result.get("trial_name")
        if not isinstance(trial, str) or _trial_task_id(result, trial) not in task_ids:
            continue
        completed += 1
        errors += bool(result.get("exception_info"))
        finished = _timestamp(result.get("finished_at"))
        if finished is not None:
            last_trial_finished = max(last_trial_finished or finished, finished)
    return {
        "evaluation": job.name,
        "candidate": candidate,
        "split": split,
        "role": role,
        "completed": completed,
        "total": len(task_ids) * attempts,
        "errors": errors,
        "state": "completed" if summary.get("finished_at") else "running",
        "last_trial_finished_at": last_trial_finished,
        "finished_at": _timestamp(summary.get("finished_at")),
    }


def _host_jobs(output: Path, pattern: str) -> list[tuple[Path, dict[str, Any], list[str]]]:
    """Find host Harbor jobs with explicit attempt counts and task selections."""
    jobs = []
    for path in sorted(output.glob(pattern)):
        if not path.resolve().is_relative_to(output.resolve()):
            continue
        config = _read_json(path) or {}
        attempts = config.setdefault("n_attempts", 1)
        if type(attempts) is not int or attempts < 1:
            continue
        datasets = config.get("datasets")
        if not isinstance(datasets, list):
            continue
        task_ids = list(
            dict.fromkeys(
                task
                for dataset in datasets
                if isinstance(dataset, dict)
                for task in (dataset.get("task_names") or [])
                if isinstance(task, str)
            )
        )
        if task_ids:
            jobs.append((path.parent, config, task_ids))
    return jobs


def _baseline_jobs(output: Path) -> list[tuple[Path, dict[str, Any], list[str]]]:
    """Find the shared full-corpus baseline, without counting split summaries twice."""
    return _host_jobs(output, "*/*/*/baseline/results/*/config.json")


def _evaluation_progress(output: Path, *, iteration: Path | None = None) -> list[dict[str, Any]]:
    """Read live host trials without waiting for the sandbox artifact download."""
    pattern = "*/*/*/iterations/*/experiment/openshell-runtime/host/bridge/jobs/*/submission.json"
    submissions = sorted(output.glob(pattern), key=_modified, reverse=True)
    rows: list[dict[str, Any]] = []
    latest_iteration = iteration
    for path in submissions:
        if not path.resolve().is_relative_to(output.resolve()):
            continue
        iteration = path.parents[6]
        if latest_iteration is None:
            latest_iteration = iteration
        if iteration != latest_iteration:
            continue
        submission = _read_json(path)
        if not submission:
            continue
        envelope = submission.get("envelope")
        tasks = envelope.get("tasks") if isinstance(envelope, dict) else None
        if not isinstance(tasks, list):
            continue
        request = submission.get("request_id")
        if not isinstance(request, str) or Path(request).name != request or request in {".", ".."}:
            continue
        job = path.parent / "results" / request
        if not job.resolve().is_relative_to(output.resolve()):
            continue
        task_ids = {
            task["task_id"] for task in tasks if isinstance(task, dict) and isinstance(task.get("task_id"), str)
        }
        candidate = submission.get("candidate_label")
        split = "train" if "-train" in request else "validation" if "-validation" in request else "evaluation"
        row = _job_progress(
            output, job, candidate=candidate if isinstance(candidate, str) else None, split=split, task_ids=task_ids
        )
        if row is not None:
            rows.append(row)
    # Held-out comparisons run on the host after the optimizer exits OpenShell.
    pattern = "*/*/*/iterations/*/*/heldout-results/*/config.json"
    for path in output.glob(pattern):
        iteration = path.parents[3]
        if latest_iteration is not None and iteration != latest_iteration:
            continue
        if not path.resolve().is_relative_to(output.resolve()):
            continue
        config = _read_json(path) or {}
        datasets = config.get("datasets") or []
        task_ids = {
            task
            for dataset in datasets
            if isinstance(dataset, dict)
            for task in dataset.get("task_names") or []
            if isinstance(task, str)
        }
        role = path.parents[2].name
        optimizer = _read_json(iteration / "optimizer.json") or {}
        candidate = "agent-0" if role == "baseline" else optimizer.get("winner_label")
        row = _job_progress(output, path.parent, candidate=candidate, split="test", task_ids=task_ids, role=role)
        if row is not None:
            rows.append(row)
    for job, _, task_ids in _baseline_jobs(output):
        row = _job_progress(
            output, job, candidate="agent-0", split="all tasks", task_ids=set(task_ids), role="baseline"
        )
        if row is not None:
            rows.append(row)
    return rows


def _codex_evaluation_state(output: Path, experiment: Path, request: str) -> str | None:
    """Use synchronized terminal state only when its metadata identifies this request."""
    live = experiment / "openshell-live"
    state_path = live / ".coding-agent-evaluation-state.json"
    if not state_path.resolve().is_relative_to(output.resolve()):
        return None
    state = _read_json(state_path) or {}
    invocation, split = state.get("invocation"), state.get("split")
    if (
        type(invocation) is not int
        or invocation < 1
        or not isinstance(split, str)
        or split not in {"train", "validation"}
    ):
        return None
    metadata = (
        live / f"eval-and-optimize/results/agent-1-{split}-control-{invocation:04d}" / f"agent-1-{split}/metadata.json"
    )
    if not metadata.resolve().is_relative_to(output.resolve()):
        return None
    submission = _read_json(metadata) or {}
    status = state.get("status")
    return status if isinstance(status, str) and submission.get("request_id") == request else None


def _codex_progress(
    output: Path, experiment: Path, evaluations: list[dict[str, Any]]
) -> tuple[str, list[dict[str, Any]]]:
    """Project serialized Codex evaluations without reviving unfinished historical jobs."""
    paths = sorted(
        (experiment / "openshell-runtime/host/bridge/jobs").glob("*/submission.json"),
        key=_modified,
        reverse=True,
    )
    latest = paths[0] if paths else None
    submission = (
        _read_json(latest) if latest is not None and latest.resolve().is_relative_to(output.resolve()) else None
    ) or {}
    request = submission.get("request_id")
    terminal = _codex_evaluation_state(output, experiment, request) if isinstance(request, str) else None
    active = None
    projected = []
    for row in evaluations:
        if row.get("role") is not None:
            projected.append(row)
            continue
        row = dict(row)
        prefix = f"{row['candidate']}-{row['split']}-candidate-"
        row["display_name"] = row["evaluation"].removeprefix(prefix)
        if row["evaluation"] == request:
            if row["state"] == "running" and terminal in {"failed", "cancelled"}:
                row["state"] = terminal
            active = row
        if row["state"] != "running" or row is active:
            projected.append(row)
    phase = "codex: optimizing between evaluations"
    if active is not None and active["state"] == "running":
        phase = f"codex: evaluating {active['split']}"
        if request == f"agent-1-{active['split']}-control-final":
            phase = f"codex: final verification on {active['split']}"
    elif latest is not None and active is None and terminal not in {"failed", "cancelled"}:
        phase = "codex: preparing evaluation"
    return phase, projected


def status(run_id: str) -> dict[str, Any]:
    directory = _directory(run_id)
    record = _record(directory)
    state = record["state"]
    if state == "running" and not _active(directory):
        record = _record(directory)
        state = record["state"]
        if state == "running":
            state = "cancelled" if (directory / "cancel.requested").exists() else "interrupted"
    elif state == "running" and (directory / "cancel.requested").exists():
        state = "cancelling"
    index = _read_json(directory / "output" / "index.json") or {}
    pairings = index.get("pairings") if isinstance(index.get("pairings"), list) else []
    current = pairings[-1] if pairings and isinstance(pairings[-1], dict) else {}
    snapshot = _latest_run_snapshot(directory / "output")
    run = snapshot[1] if snapshot else {}
    checkpoint = snapshot[0].parent.parent if snapshot else None
    experiment = checkpoint.parent if checkpoint is not None and checkpoint.name == "openshell-live" else checkpoint
    codex = run.get("strategy") == "coding-agent-control" and experiment is not None
    progress = {
        "completed": run.get("progress_completed"),
        "total": run.get("progress_total"),
        "unit": run.get("progress_unit"),
    }
    attempts = record.get("attempts") or []
    latest = attempts[-1] if attempts else {}
    started_at = _timestamp(latest.get("started_at")) or _timestamp(record.get("created_at"))
    finished_at = _timestamp(latest.get("finished_at")) or datetime.now().timestamp()
    phase = run.get("progress_note") or current.get("status") or ("preparing" if state == "running" else state)
    evaluations = _evaluation_progress(directory / "output", iteration=experiment.parent if codex else None)
    if codex:
        phase, evaluations = _codex_progress(directory / "output", experiment, evaluations)
        if progress == {"completed": 0, "total": None, "unit": "step"}:
            progress = {"completed": None, "total": None, "unit": None}
    heldout = [row for row in evaluations if row["split"] == "test"]
    if heldout:
        phase = "final evaluation"
    elif any(row["split"] == "all tasks" for row in evaluations):
        phase = "baseline-full"
    elif run.get("status") == "completed" and state == "running":
        phase = "preparing final evaluation"
    codex_inactive = codex and state not in {"running", "cancelling"}
    if codex_inactive:
        phase = state
    completed_evaluations = sorted(
        (row for row in evaluations if row["state"] == "completed"), key=lambda row: row["finished_at"] or 0
    )
    visible = heldout or [row for row in evaluations if row["state"] == "running"]
    if codex_inactive:
        visible = [row for row in visible if row["state"] != "running"]
    if not visible and not codex:
        visible = evaluations[:1]
    winner = run.get("winner_agent") or _winner(directory / "output", current)
    milestones: list[dict[str, str]] = []
    if winner and run.get("status") == "completed":
        milestones.append({"id": f"winner:{winner}", "message": f"Selected winner {winner}", "kind": "completed"})
    activity = [
        {
            "id": f"evaluation:{row['evaluation']}:{row['finished_at']}",
            "message": f"{row.get('display_name') or row['candidate'] or row['evaluation']} · {row['split']} evaluation finished"
            + (f" ({row['errors']} harness errors)" if row["errors"] else ""),
            "kind": "error" if row["errors"] else "completed",
        }
        for row in completed_evaluations
        if row["split"] != "test"
    ]
    activity.extend(milestones)
    activity.extend(
        {
            "id": f"evaluation:{row['evaluation']}:{row['finished_at']}",
            "message": f"{row['role'].capitalize()} {row['candidate'] or row['evaluation']} · test evaluation finished"
            + (f" ({row['errors']} harness errors)" if row["errors"] else ""),
            "kind": "error" if row["errors"] else "completed",
        }
        for row in completed_evaluations
        if row["split"] == "test"
    )
    return {
        "id": run_id,
        "state": state,
        "profile": record.get("profile"),
        "created_at": record.get("created_at"),
        "elapsed_seconds": max(0, finished_at - started_at) if started_at is not None else None,
        "phase": phase,
        "progress": progress,
        "trial_progress": visible,
        "recent_activity": activity[-4:],
        "last_trial_finished_at": max((row["last_trial_finished_at"] or 0 for row in evaluations), default=0) or None,
        "winner": winner,
        "error": current.get("error") if current.get("status") == "failed" else None,
        "log": str(directory / latest["log"]) if isinstance(latest, dict) and latest.get("log") else None,
        "artifacts": str(directory / "output"),
        "attempt": latest.get("number") if isinstance(latest, dict) else None,
    }


def _winner(output: Path, pairing: dict[str, Any]) -> str | None:
    result = pairing.get("result")
    if not isinstance(result, str):
        return None
    path = Path(result).resolve()
    if not path.is_relative_to(output.resolve()):
        return None
    summary = _read_json(path)
    if not summary:
        return None
    optimizer = summary.get("optimizer")
    return optimizer.get("winner_label") if isinstance(optimizer, dict) else None


def list_runs() -> list[dict[str, Any]]:
    root = output_root() / "experimenter" / "submissions"
    if not root.is_dir():
        return []
    rows = []
    for directory in root.iterdir():
        if not directory.is_dir() or not directory.name.startswith("exp_"):
            continue
        try:
            rows.append(status(directory.name))
        except (OSError, SubmissionError):
            rows.append(
                {
                    "id": directory.name,
                    "state": "invalid",
                    "profile": None,
                    "created_at": None,
                    "phase": "invalid",
                    "progress": {},
                }
            )
    return sorted(rows, key=lambda row: row.get("created_at") or "", reverse=True)


def _evaluation_attempts(iteration: Path, evaluation: Path, metadata: dict[str, Any]) -> int:
    """Recover the host-selected attempt count without inspecting credentials."""
    if metadata.get("run_profile") == "smoke":
        return 1
    runtime = _read_json(iteration / "experiment/openshell-runtime/host/bridge/runtime-config.json") or {}
    checkpoint_paths = [
        iteration / "experiment/eval-and-optimize/run.json",
        iteration / "experiment/openshell-live/eval-and-optimize/run.json",
    ]
    checkpoint = next(
        (
            payload
            for checkpoint_path in sorted(checkpoint_paths, key=_modified, reverse=True)
            if (payload := _read_json(checkpoint_path))
        ),
        {},
    )
    snapshot = checkpoint.get("config_snapshot") or {}
    evaluator = snapshot.get("outcome_evaluator_config") if isinstance(snapshot, dict) else None
    counts = [runtime.get("standard_attempts"), evaluator.get("n_attempts") if isinstance(evaluator, dict) else None]
    for path in evaluation.glob("artifacts/results/*/config.json"):
        config = _read_json(path)
        if config and not path.parent.name.endswith("-setup-cache"):
            counts.insert(0, config.get("n_attempts"))
    return next((count for count in counts if type(count) is int and count > 0), 1)


def _summarize_trials(
    *,
    iteration: str,
    name: str,
    candidate: str | None,
    task_ids: list[str],
    attempts: int,
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Use the same attempt denominators for native and optimizer evaluations."""
    tasks = []
    reward_sum = 0.0
    for task_id in task_ids:
        task_results = [result for trial, result in results.items() if _trial_task_id(result, trial) == task_id]
        observed = len(task_results)
        if observed > attempts:
            raise SubmissionError(
                f"Evaluation {name} has more trial records for {task_id} than its {attempts} configured attempts"
            )
        task_reward = 0.0
        errors = 0
        for result in task_results:
            verifier = result.get("verifier_result")
            rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
            reward = rewards.get("reward") if isinstance(rewards, dict) else None
            if result.get("exception_info") or not isinstance(reward, (int, float)) or isinstance(reward, bool):
                errors += 1
            else:
                task_reward += float(reward)
        reward_sum += task_reward
        tasks.append(
            {
                "task_id": task_id,
                "state": "pending"
                if observed == 0
                else "running"
                if observed < attempts
                else "failed"
                if errors
                else "completed",
                "completed": observed,
                "total": attempts,
                "errors": errors,
                "reward": task_reward / attempts if observed == attempts else None,
            }
        )
    completed = sum(task["completed"] for task in tasks)
    total = len(tasks) * attempts
    return {
        "iteration": iteration,
        "evaluation": name,
        "candidate": candidate,
        "state": "completed" if total and completed == total else ("running" if completed else "pending"),
        "completed": completed,
        "total": total,
        "reward": reward_sum / total if total and completed == total else None,
        "errors": sum(task["errors"] for task in tasks),
        "tasks": tasks,
    }


def _codex_history_row(path: Path, iteration: str, result: EvaluationResult) -> dict[str, Any]:
    """Read saved scores and scope directly; legacy coverage stays unknown."""
    scope = (
        CodingAgentEvaluationScope.model_validate(result.metadata["coding_agent"])
        if "coding_agent" in result.metadata
        else None
    )
    task_ids = scope.task_ids if scope else list(dict.fromkeys(trial.task_id for trial in result.trials))
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Duplicate configured task IDs")
    attempts = scope.attempts if scope else None
    tasks = []
    for task_id in dict.fromkeys([*task_ids, *(trial.task_id for trial in result.trials)]):
        trials = [trial for trial in result.trials if trial.task_id == task_id]
        rewards = [
            metric.value
            for trial in trials
            if trial.status == "completed"
            and not trial.error
            and (metric := trial.metrics.get("reward")) is not None
            and math.isfinite(metric.value)
        ]
        errors = len(trials) - len(rewards)
        complete = attempts is not None and len(trials) == attempts
        tasks.append(
            {
                "task_id": task_id,
                "completed": len(trials),
                "total": attempts,
                "errors": errors,
                "state": "unknown"
                if attempts is None
                else "pending"
                if not trials
                else "incomplete"
                if not complete
                else "failed"
                if errors
                else "completed",
                "reward": sum(rewards) / attempts if complete else None,
            }
        )
    total = len(task_ids) * attempts if attempts is not None else None
    complete = (
        total is not None and len(tasks) == len(task_ids) and all(task["completed"] == attempts for task in tasks)
    )
    reward = result.aggregate_metrics.get("reward")
    return {
        "iteration": iteration,
        "history": path.stem,
        "evaluation": f"{path.stem}: {scope.revision}" if scope and scope.revision else path.stem,
        "candidate": scope.candidate if scope else None,
        "split": path.stem.split("-", maxsplit=1)[1],
        "state": "unknown" if total is None else "completed" if complete else "incomplete",
        "completed": len(result.trials),
        "total": total,
        "reward": reward if reward is not None and math.isfinite(reward) else None,
        "errors": sum(task["errors"] for task in tasks),
        "tasks": tasks,
    }


def _codex_history(output: Path) -> tuple[list[dict[str, Any]], set[tuple[tuple[str, ...], str]]]:
    """Prefer valid published results to live copies, keyed by invocation filename."""
    records: dict[tuple[tuple[str, ...], str], dict[str, Any]] = {}
    represented: set[tuple[tuple[str, ...], str]] = set()
    for suffix in ("", "openshell-live/"):
        for path in sorted(output.glob(f"*/*/*/iterations/*/experiment/{suffix}coding-agent-evaluations/*.json")):
            if not re.fullmatch(
                r"(?:\d{4,}|final)-(?:train|validation)", path.stem
            ) or not path.resolve().is_relative_to(output):
                continue
            location = path.relative_to(output).parts[:5]
            invocation, split = path.stem.split("-", maxsplit=1)
            key = (location, path.stem)
            if key in records:
                continue
            payload = _read_json(path)
            try:
                result = EvaluationResult.model_validate(payload)
                if len({trial.id for trial in result.trials}) != len(result.trials):
                    raise ValueError("Duplicate trial IDs")
                records[key] = _codex_history_row(path, location[-1], result)
                represented.add((location, f"agent-1-{split}-control-{invocation}"))
            except ValueError:
                continue
    return [records[key] for key in sorted(records)], represented


def evaluations(run_id: str) -> list[dict[str, Any]]:
    """Summarize saved Harbor trials for each candidate evaluation."""
    directory = _directory(run_id)
    _record(directory)
    output = (directory / "output").resolve()
    if not output.is_relative_to(directory.resolve()):
        raise SubmissionError("Submission output must stay inside its run directory")
    patterns = (
        "*/*/*/iterations/*/experiment/eval-and-optimize/results/*/metadata.json",
        "*/*/*/iterations/*/experiment/openshell-live/eval-and-optimize/results/*/metadata.json",
    )
    metadata_paths = (path for pattern in patterns for path in output.glob(pattern))
    # A completed published result can coexist with an earlier live checkpoint.
    latest: dict[tuple[tuple[str, ...], str], Path] = {}
    for path in metadata_paths:
        if not path.resolve().is_relative_to(output):
            continue
        relative = path.relative_to(output)
        key = (relative.parts[:5], path.parent.name)
        if key not in latest or _modified(path) > _modified(latest[key]):
            latest[key] = path

    rows, represented = _codex_history(output)
    for (location, name), path in sorted(latest.items()):
        if (location, name) in represented:
            continue
        iteration = location[-1]
        metadata = _read_json(path)
        envelope = metadata.get("envelope") if metadata else None
        requested = envelope.get("tasks") if isinstance(envelope, dict) else None
        if not isinstance(requested, list):
            continue
        task_ids = [task.get("task_id") for task in requested if isinstance(task, dict)]
        task_ids = [task_id for task_id in task_ids if isinstance(task_id, str)]
        attempts = _evaluation_attempts(output.joinpath(*location), path.parent, metadata or {})
        results: dict[str, dict[str, Any]] = {}
        for result_path in sorted(path.parent.glob("artifacts/results/*/*/result.json"), key=_modified):
            if not result_path.resolve().is_relative_to(output):
                continue
            result = _read_json(result_path)
            trial_name = result.get("trial_name") if result else None
            if isinstance(trial_name, str) and result is not None:
                request = metadata.get("request_id") if metadata else None
                if result_path.parents[1].name.endswith("-setup-cache"):
                    continue
                if isinstance(request, str) and result_path.parents[1].name != request:
                    continue
                if "finished_at" in result and not result["finished_at"]:
                    continue
                # Attempts have distinct trial names. Deduplicate copied evidence
                # by full trial identity, never by the shared task prefix.
                results[trial_name] = result
        rows.append(
            _summarize_trials(
                iteration=iteration,
                name=name,
                candidate=metadata.get("candidate_label") if metadata else None,
                task_ids=task_ids,
                attempts=attempts,
                results=results,
            )
        )
    host_jobs = [("baseline", "agent-0", job, config, task_ids) for job, config, task_ids in _baseline_jobs(output)]
    for job, config, task_ids in _host_jobs(output, "*/*/*/iterations/*/*/heldout-results/*/config.json"):
        iteration_dir = job.parents[2]
        optimizer = _read_json(iteration_dir / "optimizer.json") or {}
        candidate = "agent-0" if job.parents[1].name == "baseline" else optimizer.get("winner_label")
        host_jobs.append((iteration_dir.name, candidate, job, config, task_ids))
    for iteration, candidate, job, config, task_ids in host_jobs:
        results = {}
        for result_path in sorted(job.glob("*/result.json"), key=_modified):
            if not result_path.resolve().is_relative_to(output):
                continue
            result = _read_json(result_path)
            trial = result.get("trial_name") if result else None
            if isinstance(trial, str) and result and result.get("finished_at"):
                results[trial] = result
        rows.append(
            _summarize_trials(
                iteration=iteration,
                name=job.name,
                candidate=candidate,
                task_ids=task_ids,
                attempts=config["n_attempts"],
                results=results,
            )
        )

    return rows


def _artifact(run_id: str, name: str) -> Path:
    directory = _directory(run_id).resolve()
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or relative.parts == ():
        raise SubmissionError("Artifact path must be relative to the submitted run")
    target = (directory / relative).resolve()
    if not target.is_relative_to(directory) or not target.is_file():
        raise SubmissionError(f"Artifact does not exist in run {run_id}: {name}")
    if relative.parts[0] not in {"output"} and not (
        len(relative.parts) == 1 and relative.name.startswith("attempt-") and relative.suffix == ".log"
    ):
        raise SubmissionError("Only benchmark output and attempt logs are downloadable")
    return target


def artifacts(run_id: str, *, prefix: str = "", limit: int = 200) -> list[str]:
    if limit < 1:
        raise SubmissionError("Artifact limit must be positive")
    directory = _directory(run_id)
    _record(directory)
    files = []
    for path in directory.glob("attempt-*.log"):
        files.append(path)
    output = directory / "output"
    if output.is_dir():
        files.extend(path for path in output.rglob("*") if path.is_file())
    names = []
    for path in files:
        name = path.relative_to(directory).as_posix()
        if name.startswith(prefix) and path.resolve().is_relative_to(directory.resolve()):
            names.append(name)
    return sorted(names)[:limit]


def download(run_id: str, name: str, destination: Path) -> Path:
    source = _artifact(run_id, name)
    destination = destination.expanduser().resolve()
    if destination.exists():
        raise SubmissionError(f"Destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination
