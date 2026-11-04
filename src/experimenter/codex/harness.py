# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The trusted harness of an Experimenter Codex run: an MCP server outside Codex's sandbox.

``experimenter codex serve`` runs it in its own terminal, so the user sees every
evaluation, review and task shell as it happens. Every Codex thread of the run,
subagents included, connects to it over streamable HTTP on localhost with the run's
bearer token, so the run has one set of task shells, one evaluation limit and one
cleanup.

The harness runs unsandboxed, as the Harbor bridge does on the host, while every shell
command Codex runs stays inside its sandbox, which cannot read the held-out tasks or
the harness's files. Evaluations run local Harbor through the bridge's own runner, and
their results reach the agent only through ``filter_result``: for a held-out split that
is the traces, the agent's own artifacts and the scores, never a verifier file, verifier
output or a reference to the task's tests.

Tools: ``evaluate``, ``status`` and ``wait``; ``task_shell_open``/``exec``/``close`` for
live train-task environments (never validation); and ``review``, the harness-run build
review pass, which runs the candidate in fresh harness-owned shells as NOOA's
``verify_change`` does. Shells live in this process, so no session handle or capability
reaches the sandbox.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import fcntl
import hashlib
import hmac
import json
import re
import shutil
import signal
import socket
import subprocess
import time
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from experimenter.entities import EvaluationResult, ResourceRef
from experimenter.harbor_bridge.contracts import (
    ArchiveReference,
    DependencyExecRequest,
    DependencyStartRequest,
    EnvelopeTask,
    EvaluationEnvelope,
    EvaluationSubmission,
    RunProfile,
    default_standard_retry,
)
from experimenter.harbor_bridge.dependencies import HarborDependencySessionManager
from experimenter.runtime_layout import validate_candidate_label

SERVER_NAME = "experimenter"
# Trial resources a held-out split may return: the agent's trace and the files the agent itself
# wrote. Everything else Harbor collects (result.json, config.json, trial.log, the verifier's
# reward and stdout, the trial directory) can carry the expected answer.
HELD_OUT_RESOURCE_PREFIXES = ("trace:", "artifact:agent/")
_CANDIDATE_IGNORE = shutil.ignore_patterns(".venv", "__pycache__", ".git", ".pytest_cache", ".ruff_cache")
# A role's shell is reclaimed after 45 idle minutes; a close-all keeps shells used in the last 35.
TASK_SHELL_IDLE_SECONDS = 2700
REVIEW_IN_USE_SECONDS = 2100
# Longest agent-chosen evaluation name kept in a request id (which may be 256 characters).
_NAME_MAX_LENGTH = 64
REVIEW_REQUESTS = Path("eval-and-optimize") / "review-requests"
REVIEW_RESULTS = Path("eval-and-optimize") / "results"
EVALUATION_HISTORY = "evaluations"
_REVIEW_ENTRYPOINT = (
    "cd /workspace && /installed-agent/venv/bin/python -m main --prompt-file /workspace/input/instruction.md "
    "--trace-path /workspace/traces/trace.jsonl > /tmp/agent.log 2>&1; echo exit=$?"
)
_REVIEW_RUN_SECONDS = 1800
# A review's answer is whatever the candidate wrote during the run, wherever its task's contract
# puts it (DABStep: /workdir/answer.txt; the smoke tasks: /workspace/artifacts/output.txt).
_REVIEW_MARKER = "/tmp/review-started"
_REVIEW_OUTPUT_FILES = 10
_REVIEW_OUTPUT_BYTES = 2_000
_REVIEW_OUTPUTS_SCRIPT = f"""
import json, os
since = os.stat({_REVIEW_MARKER!r}).st_mtime
skip = ("/proc", "/sys", "/dev", "/run", "/tmp", "/var", "/usr", "/etc", "/lib", "/lib64", "/bin", "/sbin",
        "/boot", "/opt", "/root", "/installed-agent", "/workspace/traces", "/workspace/input")
found = []
for root, dirs, files in os.walk("/"):
    dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not os.path.join(root, d).startswith(skip))
    for name in sorted(files):
        path = os.path.join(root, name)
        try:
            modified = os.lstat(path).st_mtime
        except OSError:
            continue
        if modified >= since and not os.path.islink(path) and not name.endswith(".pyc"):
            found.append(path)
outputs = []
for path in found[:{_REVIEW_OUTPUT_FILES}]:
    with open(path, "rb") as handle:
        outputs.append({{"path": path, "content": handle.read({_REVIEW_OUTPUT_BYTES}).decode("utf-8", "replace")}})
print(json.dumps({{"outputs": outputs, "more": max(len(found) - {_REVIEW_OUTPUT_FILES}, 0)}}))
"""
# exec output is capped at 30,000 characters by the bridge; keep each read below it.
_REVIEW_READ_LIMIT = 20_000


class SplitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_dir: Path = Field(description="Harbor task directories of this split, one per task id.")
    held_out: bool = Field(description="Whether results must be filtered before the agent sees them.")


class HarnessConfig(BaseModel):
    """Everything the harness needs; written by ``prepare``, unreadable from the sandbox."""

    model_config = ConfigDict(extra="forbid")

    output: Path = Field(description="Codex's working directory, writable by the agent.")
    agents_root: Path = Field(description="Candidate directories, one per agent label.")
    state_root: Path = Field(description="Evaluation counter, states and review ledger; denied to the sandbox.")
    work_root: Path = Field(description="Harbor job directories; denied to the sandbox.")
    splits: dict[str, SplitConfig]
    port: int = Field(ge=0, le=65535, description="Localhost port Codex's configuration names.")
    token_file: Path
    agent_env: dict[str, str] = Field(default_factory=dict, description="Non-secret agent-under-test settings.")
    secrets_file: Path | None = Field(
        default=None,
        description=(
            "JSON mapping of secret agent-under-test variables, in a directory the sandbox cannot read. "
            "Codex runs without secrets in its environment, because its shells inherit that environment."
        ),
    )
    allowed_hosts: list[str] = Field(default_factory=list)
    max_concurrent_evaluations: int = Field(default=3, ge=1)
    max_evaluations: int | None = None
    profile: RunProfile = Field(
        default_factory=lambda: RunProfile(
            attempts=1,
            concurrency=50,
            retry=default_standard_retry(),
            quiet=True,
            agent_timeout_multiplier=3.0,
            verifier_timeout_multiplier=1.0,
            setup_timeout_multiplier=1.0,
            build_timeout_multiplier=1.0,
        )
    )
    setup_cache: Path | None = None
    max_concurrent_agent_setups: int | None = 32
    max_task_shells: int = Field(default=50, ge=1, description="Live task environments at once, as the bridge allows.")
    max_review_passes: int | None = Field(
        default=None,
        ge=1,
        description="max_fix_attempts + 1: the review passes a build may run, as NOOA's verify_change allows.",
    )
    trace_lister: Path | None = Field(
        default=None, description="The skill's trace_spans.py, run inside review shells to list a trace."
    )


LOG_FILE: Path | None = None  # set by `experimenter codex serve`: the run's evaluator/harness.log


def log(message: str) -> None:
    """One line on the harness's terminal, and in the run's log: what the user watches while the loop runs."""
    line = f"{time.strftime('%H:%M:%S')} {message}"
    print(line, flush=True)
    if LOG_FILE is not None:
        with LOG_FILE.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def write_json_atomically(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class EvaluationLedger:
    """The evaluation counter and every evaluation's state, kept where the sandbox cannot write."""

    def __init__(self, state_root: Path) -> None:
        self.root = state_root
        self.counter = state_root / "evaluation-count"
        self.latest = state_root / "evaluation-state.json"
        self.states = state_root / "evaluations"

    def consume(self, maximum: int | None) -> int:
        """Take the next invocation number, refusing one past ``maximum``."""
        self.root.mkdir(parents=True, exist_ok=True)
        # Concurrent evaluations each take a number; the counter needs its own lock.
        with (self.root / "evaluation-count.lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            used = self.used()
            if maximum is not None and used >= maximum:
                raise RuntimeError(f"Evaluation budget exhausted ({maximum})")
            used += 1
            self.counter.write_text(f"{used}\n", encoding="utf-8")
            return used

    def used(self) -> int:
        try:
            return int(self.counter.read_text(encoding="utf-8")) if self.counter.is_file() else 0
        except ValueError as exc:
            raise RuntimeError("Evaluation counter is invalid") from exc

    def write(self, state: dict[str, Any]) -> None:
        """Keep the latest state at its fixed path and each invocation's own, for listing running ones."""
        write_json_atomically(self.latest, state)
        invocation = state.get("invocation")
        if isinstance(invocation, int):
            write_json_atomically(self.states / f"{invocation:04d}.json", state)

    def running(self) -> list[dict[str, Any]]:
        running = []
        for path in sorted(self.states.glob("[0-9]*.json")):
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(state, dict) and state.get("status") == "running":
                running.append(state)
        return running

    def status(self, max_evaluations: int | None) -> dict[str, Any]:
        """The latest state plus the call count; ``running`` lists every evaluation still running."""
        budget = {"evaluations_used": self.used(), "max_evaluations": max_evaluations}
        if not self.latest.is_file():
            return {"status": "idle", "message": "No evaluation has started.", **budget}
        try:
            state = json.loads(self.latest.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError("Evaluation state is invalid") from exc
        running = self.running()
        others = [entry for entry in running if entry.get("invocation") != state.get("invocation")]
        if not others:
            return {**state, **budget}
        # The latest document is the last one written, not the last one running: once another
        # evaluation finishes first, it alone would read "completed" while one still runs.
        return {**state, **budget, "status": "running", "latest_status": state["status"], "running": running}

    def cancel_running(self) -> list[int]:
        """Mark evaluations a stopped harness left ``running`` as cancelled; their Harbor jobs are gone."""
        cancelled = []
        for state in self.running():
            invocation = state.get("invocation")
            if isinstance(invocation, int):
                write_json_atomically(self.states / f"{invocation:04d}.json", {**state, "status": "cancelled"})
                cancelled.append(invocation)
        if cancelled and self.latest.is_file():
            latest = json.loads(self.latest.read_text(encoding="utf-8"))
            if latest.get("invocation") in cancelled:
                write_json_atomically(self.latest, {**latest, "status": "cancelled"})
        return cancelled


def score_document(result: EvaluationResult, result_path: Path | None = None) -> dict[str, Any]:
    """What ``wait`` and ``status`` return about a completed evaluation."""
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
        # The full EvaluationResult, including trial trace references, to record with state_io.py.
        "result_path": str(result_path) if result_path is not None else None,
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


def _copy_resource(source: Path, work_dir: Path, export_root: Path) -> Path | None:
    """Copy one regular file or directory below ``work_dir``; refuse anything else."""
    if source.is_symlink():
        return None
    resolved = source.resolve()
    if resolved == work_dir or not resolved.is_relative_to(work_dir) or not resolved.exists():
        return None
    destination = export_root / resolved.relative_to(work_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if resolved.is_dir():
        shutil.copytree(resolved, destination, symlinks=False, dirs_exist_ok=True)
    else:
        shutil.copy2(resolved, destination)
    return destination


def _exported(ref: ResourceRef, work_dir: Path, export_root: Path) -> ResourceRef | None:
    if not ref.uri.startswith("file://"):
        return None
    copied = _copy_resource(Path(ref.uri.removeprefix("file://")), work_dir, export_root)
    return None if copied is None else ref.model_copy(update={"uri": copied.as_uri()})


def filter_result(result: EvaluationResult, *, work_dir: Path, export_root: Path, held_out: bool) -> EvaluationResult:
    """Copy what the agent may read to ``export_root`` and point the result at the copies.

    Train results keep every resource below ``work_dir``, as the bridge returns them:
    NOOA's analyzer and the rationalizers read train verifier output. Held-out results keep
    only traces and agent artifacts, lose the metric specs' links to the verifier tests,
    and replace trial errors, which can quote verifier output, with a generic marker.
    """
    work_dir = work_dir.resolve()
    filtered = EvaluationResult.model_validate_json(result.model_dump_json())
    for trial in filtered.trials:
        if trial.trace is not None:
            trial.trace = _exported(trial.trace, work_dir, export_root)
        kept: dict[str, ResourceRef] = {}
        for name, ref in trial.resources.items():
            if held_out and not name.startswith(HELD_OUT_RESOURCE_PREFIXES):
                continue
            if (copied := _exported(ref, work_dir, export_root)) is not None:
                kept[name] = copied
        trial.resources = kept
        trial.outputs = {
            key: value
            for key, value in (
                (key, _exported(value, work_dir, export_root) if isinstance(value, ResourceRef) else value)
                for key, value in trial.outputs.items()
            )
            if value is not None
        }
        for metric in trial.metrics.values():
            if metric.spec is None or metric.spec.ref is None:
                continue
            metric.spec.ref = None if held_out else _exported(metric.spec.ref, work_dir, export_root)
        if held_out and trial.error is not None:
            trial.error = {"type": "trial_failed", "message": "held-out trial failed; details withheld"}
    return filtered


def _fake_digest(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def request_name(name: str | None) -> str | None:
    """The agent's free-form evaluation name, reduced to what a request id may contain.

    The name only labels the request id and its work directory, so it is cleaned rather than
    refused: Codex once named an evaluation ``agent-11 validation`` and lost it to the id pattern.
    """
    if name is None:
        return None
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-._")[:_NAME_MAX_LENGTH].rstrip("-._")
    return cleaned or None


class LocalTaskShells:
    """Live train-task environments in this process, through the bridge's session manager.

    A role's shell is reclaimed after 45 idle minutes; the harness's review shells are
    never touched by a role's close-all.
    """

    def __init__(self, config: HarnessConfig, agent_env: dict[str, str]) -> None:
        self.config = config
        self.manager = HarborDependencySessionManager(
            max_concurrent_sessions=config.max_task_shells,
            capacity_wait_timeout_sec=600.0,
            allowed_hosts=tuple(config.allowed_hosts),
            agent_env=agent_env,
            force_build=config.profile.force_build,
        )
        self.shells: dict[str, dict[str, Any]] = {}

    def train_dir(self) -> Path:
        train = [split for split in self.config.splits.values() if not split.held_out]
        if not train:
            raise ValueError("no train split is configured; task shells exist only for train tasks")
        return train[0].dataset_dir

    async def open(self, task_id: str, candidate: str | None, owner: str) -> str:
        task_dir = self.train_dir() / task_id
        if not task_dir.is_dir():
            raise ValueError(f"unknown train task {task_id!r}; task shells exist only for train tasks")
        await self.close_idle(TASK_SHELL_IDLE_SECONDS)
        handle = f"{task_id}-{uuid.uuid4().hex[:8]}"
        work_dir = (self.config.work_root / "shells" / handle).resolve()
        work_dir.mkdir(parents=True)
        candidate_dir = None
        if candidate is not None:
            source = self.config.agents_root / validate_candidate_label(candidate)
            if not source.is_dir():
                raise ValueError(f"candidate directory is missing: {source}")
            candidate_dir = work_dir / "candidate"
            shutil.copytree(source, candidate_dir, symlinks=False, ignore=_CANDIDATE_IGNORE)
        request = DependencyStartRequest(
            request_id=handle,
            envelope_id="train",
            envelope_digest=_fake_digest("train"),
            task_id=task_id,
            candidate_label=candidate,
            candidate=ArchiveReference(digest=_fake_digest(handle)) if candidate is not None else None,
        )
        session_id = await self.manager.start(
            request, task_dir=task_dir, work_dir=work_dir, candidate_dir=candidate_dir
        )
        self.shells[handle] = {"session": session_id, "owner": owner, "used": time.time(), "work_dir": work_dir}
        log(f"shell {handle} opened ({owner}{', ' + candidate if candidate else ''}); {len(self.shells)} open")
        return handle

    def _shell(self, handle: str) -> dict[str, Any]:
        shell = self.shells.get(handle)
        if shell is None:
            raise ValueError(f"no open task shell {handle!r}; open one with task_shell_open")
        return shell

    async def exec(self, handle: str, command: str, timeout: int = 120) -> dict[str, Any]:
        shell = self._shell(handle)
        shell["used"] = time.time()
        try:
            response = await self.manager.execute(
                shell["session"], DependencyExecRequest(command=command, timeout_sec=timeout)
            )
        finally:
            shell["used"] = time.time()
        return {"stdout": response.stdout, "stderr": response.stderr, "returncode": response.returncode}

    async def close(self, handle: str) -> None:
        shell = self.shells.pop(handle, None)
        if shell is None:
            raise ValueError(f"no open task shell {handle!r}")
        try:
            await self.manager.stop(shell["session"])
        finally:
            shutil.rmtree(shell["work_dir"], ignore_errors=True)
            log(f"shell {handle} closed; {len(self.shells)} open")

    async def close_unused(self, in_use_seconds: float) -> dict[str, list[str]]:
        """A role's close-all: keep harness shells and any shell used within ``in_use_seconds``."""
        cutoff = time.time() - in_use_seconds
        closed, kept = [], []
        for handle, shell in list(self.shells.items()):
            if shell["owner"] == "harness" or shell["used"] >= cutoff:
                kept.append(handle)
                continue
            try:
                await self.close(handle)
            except Exception:  # noqa: BLE001 - one broken shell must not stop the rest
                self.shells.pop(handle, None)
            closed.append(handle)
        return {"closed": closed, "kept_in_use": kept}

    async def close_idle(self, idle_seconds: float) -> list[str]:
        return (await self.close_unused(idle_seconds))["closed"]


def review_name(candidate: str, number: int) -> str:
    return f"build-{validate_candidate_label(candidate)}-pass-{number}"


def review_task_ids(output: Path, candidate: str, train_task_ids: Sequence[str]) -> list[str]:
    """The fixed review set, chosen as NOOA's ``CodeEditBuilder._verification_tasks_for_change`` does.

    Targets are the proposal's task ids that exist in the train split (the first two train tasks
    when none do); controls are up to two non-target train tasks, in dataset order, that the
    ancestor completed without error. The harness computes it so that a builder cannot leave the
    controls out.
    """
    run_dir = output / "eval-and-optimize"
    proposal_path = next(iter(sorted(run_dir.glob(f"proposals/round-*/proposal-{candidate}.json"))), None)
    if proposal_path is not None:
        proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    else:
        record = run_dir / "candidates" / f"{candidate}.json"
        if not record.is_file():
            raise FileNotFoundError(f"No proposal or candidate record for {candidate}; review needs one")
        proposal = json.loads(record.read_text(encoding="utf-8")).get("generated_from") or {}
    payload = proposal.get("payload") or {}
    targets = [task for task in payload.get("task_ids") or [] if task in train_task_ids]
    if not targets:
        return list(train_task_ids[:2])
    passing: set[str] = set()
    ancestor_path = run_dir / "candidates" / f"{proposal.get('ancestor')}.json"
    if ancestor_path.is_file():
        train = (json.loads(ancestor_path.read_text(encoding="utf-8")).get("rewards") or {}).get("train") or {}
        passing = {
            str(trial.get("task_id"))
            for trial in train.get("trials") or []
            if isinstance(trial, dict) and trial.get("status") == "completed" and trial.get("error") is None
        }
    controls = [task for task in train_task_ids if task not in targets and task in passing][:2]
    return [*targets, *controls]


def review_outputs(stdout: str, stderr: str) -> dict[str, Any]:
    """The files a review run wrote, and the answer they make: one file's content, or each file's.

    An answer that names a collection failure is not an agent failure: the run's exit code is
    in ``run``.
    """
    try:
        listing = json.loads(stdout)
        outputs = [{"path": str(item["path"]), "content": str(item["content"])} for item in listing["outputs"]]
        more = int(listing.get("more", 0))
    except (ValueError, KeyError, TypeError):
        detail = (stderr or stdout).strip()[-500:]
        return {"outputs": [], "answer": f"<outputs not collected: {detail or 'no listing'}>"}
    if not outputs:
        answer = "<the run wrote no file>"
    elif len(outputs) == 1:
        answer = outputs[0]["content"].strip()
    else:
        answer = "\n".join(f"{item['path']}: {item['content'].strip()}" for item in outputs)
    if more:
        answer += f"\n(+{more} more files)"
    return {"outputs": outputs, "answer": answer}


async def _review_task(shells: LocalTaskShells, candidate: str, task_id: str, trace_lister: Path | None) -> dict:
    record: dict[str, Any] = {"task_id": task_id}
    for attempt in (1, 2):
        handle = None
        try:
            handle = await shells.open(task_id, candidate, "harness")
            await shells.exec(handle, f"touch {_REVIEW_MARKER}")
            run = await shells.exec(handle, _REVIEW_ENTRYPOINT, _REVIEW_RUN_SECONDS)
            record["run"] = run["stdout"].strip()
            script = base64.b64encode(_REVIEW_OUTPUTS_SCRIPT.encode()).decode("ascii")
            collected = await shells.exec(
                handle, f"printf %s {script} | base64 -d | /installed-agent/venv/bin/python -"
            )
            record.update(review_outputs(collected["stdout"], collected["stderr"]))
            agent_log = await shells.exec(handle, f"tail -c {_REVIEW_READ_LIMIT // 4} /tmp/agent.log")
            record["agent_log_tail"] = agent_log["stdout"]
            if trace_lister is not None:
                script = base64.b64encode(trace_lister.read_bytes()).decode("ascii")
                listing = await shells.exec(
                    handle,
                    (
                        f"printf %s {script} | base64 -d > /tmp/trace_spans.py && /installed-agent/venv/bin/python "
                        f"/tmp/trace_spans.py /workspace/traces | head -c {_REVIEW_READ_LIMIT}"
                    ),
                )
                record["trace_listing"] = listing["stdout"] or listing["stderr"]
            record.pop("error", None)
            return record
        except Exception as exc:  # noqa: BLE001 - one task's failure is recorded, not fatal to the pass
            record["error"] = f"attempt {attempt}: {type(exc).__name__}: {exc}"
        finally:
            if handle is not None:
                with contextlib.suppress(Exception):  # the idle reaper reclaims a shell that would not close
                    await shells.close(handle)
    return record


async def review_pass(
    shells: LocalTaskShells, output: Path, request: dict[str, Any], *, trace_lister: Path | None, log_path: Path
) -> dict[str, Any]:
    """Run one review pass in fresh harness-owned shells and write its result and log entry."""
    candidate, number = str(request["candidate"]), int(request["pass"])
    task_ids = [str(task) for task in request["task_ids"]]
    started = time.time()
    tasks = list(await asyncio.gather(*(_review_task(shells, candidate, task, trace_lister) for task in task_ids)))
    result = {
        "produced_by": "harness",
        "candidate": candidate,
        "pass": number,
        "task_ids": task_ids,
        "tasks": tasks,
        "seconds": round(time.time() - started, 1),
    }
    name = review_name(candidate, number)
    write_json_atomically(output / REVIEW_RESULTS / f"{name}.json", result)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as entries:
        entries.write(json.dumps({"review": name, "task_ids": task_ids, "finished_at": time.time()}) + "\n")
    return result


def review_audit(output: Path, state_root: Path) -> dict[str, Any]:
    """Compare every review pass the builds recorded with the passes the harness actually ran."""
    ran: set[str] = set()
    entries = state_root / "reviews.jsonl"
    if entries.is_file():
        for line in entries.read_text(encoding="utf-8").splitlines():
            try:
                ran.add(json.loads(line)["review"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    unbacked = []
    for path in sorted((output / "eval-and-optimize" / "builds").glob("agent-*.json")):
        try:
            build = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for index, review in enumerate(build.get("review_passes") or []):
            number = review.get("pass", index + 1) if isinstance(review, dict) else index + 1
            name = f"build-{path.stem}-pass-{number}"
            if name not in ran:
                unbacked.append(name)
    return {"harness_reviews": len(ran), "recorded_passes_without_a_harness_run": unbacked}


class Reviews:
    """Harness-run build reviews.

    Each pass runs once. Its result is also kept in ``state_root/reviews``, which the sandbox
    cannot read or change, so deleting the agent-visible copy restores it rather than rerunning
    the pass (a builder once did that to get a fourth review).
    """

    def __init__(self, config: HarnessConfig, shells: LocalTaskShells) -> None:
        self.config = config
        self.shells = shells
        self.running: dict[str, asyncio.Task[Any]] = {}

    def _ledger(self, name: str) -> Path:
        return self.config.state_root / "reviews" / f"{name}.json"

    async def request(self, candidate: str, number: int, timeout: float) -> dict[str, Any]:
        output = self.config.output
        limit = self.config.max_review_passes
        if number < 1 or (limit is not None and number > limit):
            raise ValueError(
                f"review pass {number} is outside this run's budget: passes 1..{limit} "
                "(max_fix_attempts repairs, then the final pass)"
            )
        name = review_name(candidate, number)
        result_path = output / REVIEW_RESULTS / f"{name}.json"
        ledger = self._ledger(name)
        if ledger.is_file():
            # The pass already ran: hand back the harness's own copy, whatever the agent did to its file.
            recorded = ledger.read_bytes()
            if not result_path.is_file() or result_path.read_bytes() != recorded:
                result_path.parent.mkdir(parents=True, exist_ok=True)
                result_path.write_bytes(recorded)
        elif name not in self.running:
            task_ids = review_task_ids(output, candidate, sorted(p.name for p in self.shells.train_dir().iterdir()))
            request = {"candidate": candidate, "pass": number, "task_ids": task_ids}
            write_json_atomically(output / REVIEW_REQUESTS / f"{name}.json", request)
            log(f"review {name} started on {', '.join(task_ids)}")
            self.running[name] = asyncio.create_task(self._run(name, request))
        if name in self.running:
            try:
                await asyncio.wait_for(asyncio.shield(self.running[name]), timeout=timeout)
            except TimeoutError:
                return {"review": name, "waited": "timeout", "hint": "call review again to keep waiting"}
        result = json.loads(result_path.read_text(encoding="utf-8"))
        return {
            "review": name,
            "result_path": str(result_path),
            "tasks": [
                {"task_id": task.get("task_id"), "answer": task.get("answer"), "error": task.get("error")}
                for task in result.get("tasks", [])
            ],
            **({"error": result["error"]} if result.get("error") else {}),
        }

    async def _run(self, name: str, request: dict[str, Any]) -> None:
        output = self.config.output
        result_path = output / REVIEW_RESULTS / f"{name}.json"
        try:
            await review_pass(
                self.shells,
                output,
                request,
                trace_lister=self.config.trace_lister,
                log_path=self.config.state_root / "reviews.jsonl",
            )
            log(f"review {name} finished")
        except Exception as exc:  # noqa: BLE001 - a failed review is reported to the waiting builder
            write_json_atomically(
                result_path,
                {"produced_by": "harness", **request, "tasks": [], "error": f"{type(exc).__name__}: {exc}"},
            )
            log(f"review {name} failed: {type(exc).__name__}: {exc}")
        ledger = self._ledger(name)
        ledger.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result_path, ledger)
        self.running.pop(name, None)


class Evaluator:
    """Runs evaluations with the bridge's Harbor runner and keeps their states in the ledger."""

    def __init__(self, config: HarnessConfig) -> None:
        secrets: dict[str, str] = {}
        if config.secrets_file is not None and config.secrets_file.is_file():
            secrets = json.loads(config.secrets_file.read_text(encoding="utf-8"))
        self.config = config
        self.agent_env = {**config.agent_env, **secrets}
        self.ledger = EvaluationLedger(config.state_root)
        self.slots = asyncio.Semaphore(config.max_concurrent_evaluations)
        self.tasks: dict[int, asyncio.Task[None]] = {}

    def start(self, split: str, candidate: str, name: str | None, tasks: list[str] | None) -> dict[str, Any]:
        if split not in self.config.splits:
            raise ValueError(f"unknown split {split!r}; known: {sorted(self.config.splits)}")
        candidate_dir = self.config.agents_root / validate_candidate_label(candidate)
        if not candidate_dir.is_dir():
            raise ValueError(f"candidate directory is missing: {candidate_dir}")
        split_config = self.config.splits[split]
        available = sorted(path.name for path in split_config.dataset_dir.iterdir() if path.is_dir())
        if tasks:
            if split_config.held_out:
                raise ValueError("a held-out split is evaluated whole; it takes no task subset")
            unknown = sorted(set(tasks) - set(available))
            if unknown:
                raise ValueError(f"unknown {split} tasks: {unknown}")
        task_ids = tasks or available
        # Cleaned before an invocation number is spent, so a name can never fail the request.
        name = request_name(name)
        invocation = self.ledger.consume(self.config.max_evaluations)
        state = {"status": "running", "split": split, "candidate": candidate, "invocation": invocation}
        self.ledger.write(state)
        log(f"evaluation {invocation} started: {candidate} on {split} ({len(task_ids)} tasks)")
        self.tasks[invocation] = asyncio.create_task(
            self._run(invocation, split, candidate_dir, candidate, name, task_ids)
        )
        return state

    async def _run(
        self, invocation: int, split: str, candidate_dir: Path, candidate: str, name: str | None, task_ids: list[str]
    ) -> None:
        # Harbor's native evaluator loads the NOOA framework; only an evaluation needs it.
        from experimenter.harbor_bridge.runner import HarborBridgeRunner  # noqa: PLC0415

        output = self.config.output
        split_config = self.config.splits[split]
        request_id = f"{invocation:04d}-{candidate}-{split}" + (f"-{name}" if name else "")
        work_dir = (self.config.work_root / request_id).resolve()
        try:
            async with self.slots:
                work_dir.mkdir(parents=True, exist_ok=False)
                snapshot = work_dir / "candidate"
                shutil.copytree(candidate_dir, snapshot, symlinks=False, ignore=_CANDIDATE_IGNORE)
                submission = EvaluationSubmission(
                    request_id=request_id,
                    candidate_label=candidate,
                    envelope=EvaluationEnvelope(
                        id=split,
                        digest=_fake_digest(split),
                        tasks=[EnvelopeTask(task_id=task) for task in task_ids],
                    ),
                    candidate=ArchiveReference(digest=_fake_digest(request_id)),
                )
                runner = HarborBridgeRunner(
                    agent_env=self.agent_env,
                    setup_cache=self.config.setup_cache,
                    max_concurrent_agent_setups=self.config.max_concurrent_agent_setups,
                )
                profile = self.config.profile.model_copy(update={"allowed_hosts": tuple(self.config.allowed_hosts)})
                result = await runner.run(
                    submission=submission,
                    profile=profile,
                    candidate_dir=snapshot,
                    dataset_dir=split_config.dataset_dir,
                    work_dir=work_dir,
                )
            export_root = output / "eval-and-optimize" / "results" / request_id
            filtered = filter_result(result, work_dir=work_dir, export_root=export_root, held_out=split_config.held_out)
            history_path = output / EVALUATION_HISTORY / f"{invocation:04d}-{split}.json"
            history_path.parent.mkdir(parents=True, exist_ok=True)
            history_path.write_text(filtered.model_dump_json(indent=2) + "\n", encoding="utf-8")
            scores = score_document(filtered, history_path)
            self.ledger.write(
                {
                    "status": "completed",
                    "split": split,
                    "candidate": candidate,
                    "invocation": invocation,
                    "result": scores,
                }
            )
            counts = scores["trial_counts"]
            log(
                f"evaluation {invocation} completed: {candidate} on {split}, reward "
                f"{filtered.aggregate_metrics.get('reward')}, {counts.get('completed')}/{counts.get('total')} trials"
            )
        except BaseException as exc:
            status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
            error = None if status == "cancelled" else f"{type(exc).__name__}: {exc}"[:2000]
            self.ledger.write(
                {
                    "status": status,
                    "split": split,
                    "candidate": candidate,
                    "invocation": invocation,
                    "error": error,
                }
            )
            log(f"evaluation {invocation} {status}" + (f": {error}" if error else ""))
            if status == "cancelled":
                raise

    def status(self) -> dict[str, Any]:
        return self.ledger.status(self.config.max_evaluations)

    async def wait(self, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            status = self.status()
            if status.get("status") != "running" and not self.ledger.running():
                return status
            if time.monotonic() >= deadline:
                return {**status, "waited": "timeout"}
            await asyncio.sleep(5)


def pending_work(config: HarnessConfig) -> list[str]:
    """Review passes requested but not yet answered, and evaluations still running."""
    output = config.output
    pending = [
        f"review {path.stem}"
        for path in sorted((output / REVIEW_REQUESTS).glob("build-*-pass-*.json"))
        if not (output / REVIEW_RESULTS / path.name).is_file()
    ]
    pending += [
        f"evaluation {state.get('invocation')} ({state.get('candidate')} {state.get('split')})"
        for state in EvaluationLedger(config.state_root).running()
    ]
    return pending


def sweep_leftover_shells(roots: list[Path]) -> list[str]:
    """Remove task-shell containers and networks an earlier harness of this run left behind.

    A killed harness cannot stop its shells; a shell's Compose project keeps running then.
    Harbor labels each project with its task's environment directory, so the run's own task
    roots identify them.
    """
    roots = [root.resolve() for root in roots]

    def docker(*arguments: str) -> str:
        completed = subprocess.run(["docker", *arguments], capture_output=True, text=True, check=False)  # noqa: S603, S607
        return completed.stdout

    label = "com.docker.compose.project.working_dir"
    removed: list[str] = []
    projects: set[str] = set()
    for line in docker(
        "ps", "-a", "--format", '{{.ID}} {{.Label "' + label + '"}} {{.Label "com.docker.compose.project"}}'
    ).splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        identifier, working_dir, project = parts[0], Path(parts[1]), parts[2]
        if any(working_dir.is_relative_to(root) for root in roots):
            docker("rm", "-f", identifier)
            removed.append(identifier)
            projects.add(project)
    for project in projects:
        docker("network", "rm", f"{project}_default")
    return removed


def task_roots(config: HarnessConfig) -> list[Path]:
    """Every split's task directories: Harbor labels each Compose project with one of them."""
    return [split.dataset_dir for split in config.splits.values()]


def build_server(config: HarnessConfig) -> tuple[Any, Evaluator, Reviews, LocalTaskShells]:
    """The MCP server and the objects behind its tools."""
    from mcp.server.fastmcp import FastMCP  # noqa: PLC0415

    evaluator = Evaluator(config)
    shells = LocalTaskShells(config, evaluator.agent_env)
    reviews = Reviews(config, shells)
    # Stateless JSON responses: a long tool call is one HTTP request, and a reconnecting
    # Codex thread needs no session state.
    server = FastMCP(SERVER_NAME, stateless_http=True, json_response=True)

    @server.tool()
    async def evaluate(
        split: Literal["train", "validation"],
        candidate: str,
        name: str | None = None,
        tasks: list[str] | None = None,
    ) -> dict[str, Any]:
        """Start evaluating candidate agent-N on a split and return at once; follow it with `wait`.

        Validation is held out: it is always evaluated whole, and its results carry the scores,
        the agent's traces and its own artifacts, never the verifier's files or output.
        """
        return evaluator.start(split, candidate, name, tasks)

    @server.tool()
    def status() -> dict[str, Any]:
        """The latest evaluation state, with every running evaluation under `running`."""
        return evaluator.status()

    @server.tool()
    async def wait(timeout_sec: float = 1500) -> dict[str, Any]:
        """Block until no evaluation is running or `timeout_sec` passes; then return the status.

        Each completed evaluation's `result.result_path` is the result to record with
        `state_io.py --evaluation-result`.
        """
        return await evaluator.wait(timeout_sec)

    @server.tool()
    async def task_shell_open(task: str, candidate: str | None = None) -> dict[str, Any]:
        """Open a live environment for one train task (NOOA's task shell); returns its `shell` handle.

        With `candidate` the candidate's source is mounted too. Validation tasks are never
        available. Close it with `task_shell_close` when done.
        """
        return {"shell": await shells.open(task, candidate, "agent")}

    @server.tool()
    async def task_shell_exec(shell: str, command: str, timeout_sec: int = 120) -> dict[str, Any]:
        """Run one shell command in an open task shell; stdout and stderr are capped at 30,000 characters."""
        return await shells.exec(shell, command, timeout_sec)

    @server.tool()
    async def task_shell_close(shell: str | None = None, all: bool = False) -> dict[str, Any]:  # noqa: A002
        """Close one task shell, or with `all` (the round runner only) every role's shell unused for 35 minutes.

        The harness's review shells are never closed this way.
        """
        if all:
            return await shells.close_unused(REVIEW_IN_USE_SECONDS)
        if shell is None:
            raise ValueError("name a shell, or pass all=true")
        await shells.close(shell)
        return {"closed": [shell]}

    @server.tool()
    async def review(candidate: str, pass_number: int, timeout_sec: float = 1500) -> dict[str, Any]:
        """Run build review pass `pass_number` for `candidate` in the harness and return what each task answered.

        The harness picks the tasks (the proposal's targets plus up to two train tasks the
        ancestor completed), opens a fresh candidate-backed shell per task, runs the agent's
        entrypoint and records its answer, log tail and trace in `result_path`. A pass takes
        up to about 30 minutes; on `waited: timeout` call `review` again with the same
        arguments to keep waiting.
        """
        return await reviews.request(candidate, pass_number, timeout_sec)

    return server, evaluator, reviews, shells


class BearerAuth:
    """Refuse every HTTP request without the run's token: other local users can reach localhost."""

    def __init__(self, app: Any, token: str) -> None:
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            supplied = dict(scope.get("headers") or []).get(b"authorization", b"")
            if not hmac.compare_digest(supplied, self.expected):
                await send(
                    {"type": "http.response.start", "status": 401, "headers": [(b"content-type", b"text/plain")]}
                )
                await send({"type": "http.response.body", "body": b"unauthorized"})
                return
        await self.app(scope, receive, send)


def load_config(path: Path) -> HarnessConfig:
    return HarnessConfig.model_validate_json(path.read_text(encoding="utf-8"))


def bind(port: int) -> socket.socket:
    """Bind the run's localhost port; the Codex configuration already names it."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", port))
    listener.listen(128)
    return listener


async def serve(config: HarnessConfig, listener: socket.socket) -> None:
    """Serve the run's MCP endpoint until interrupted, then stop every task shell and evaluation."""
    import uvicorn  # noqa: PLC0415

    token = config.token_file.read_text(encoding="utf-8").strip()
    server, evaluator, reviews, _shells = build_server(config)

    class Server(uvicorn.Server):
        # uvicorn re-raises a captured SIGTERM once serving ends, which would kill this process
        # before the sweep below; the handlers installed here only ask it to stop.
        @contextlib.contextmanager
        def capture_signals(self) -> Iterator[None]:
            yield

    http = Server(uvicorn.Config(BearerAuth(server.streamable_http_app(), token), log_level="warning", lifespan="on"))
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        loop.add_signal_handler(signum, lambda: setattr(http, "should_exit", True))
    try:
        await http.serve(sockets=[listener])
    finally:
        log("stopping: cancelling evaluations and reviews, removing task containers")
        for task in [*evaluator.tasks.values(), *reviews.running.values()]:
            task.cancel()
        await asyncio.gather(*evaluator.tasks.values(), *reviews.running.values(), return_exceptions=True)
        removed = await asyncio.to_thread(sweep_leftover_shells, task_roots(config))
        log(f"stopped; removed {len(removed)} task containers")
