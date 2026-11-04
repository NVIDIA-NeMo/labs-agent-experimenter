# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``experimenter codex run``: drive a prepared run without a person, for benchmarks and CI.

The same run an interactive user drives with ``serve`` and ``start``: this starts the
harness, runs the pinned Codex as an app-server over JSON-RPC, hands it the loop skill,
waits until its Goal ends, stops the harness and finalizes. Nobody can approve anything,
so the run must use ``approval_policy: never``, and a thread that does not come back
confined by the permission profile is refused before its first turn.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO, cast

from experimenter.codex.finalize import finalize
from experimenter.codex.harness import HarnessConfig, load_config, pending_work
from experimenter.codex.layout import RunLayout
from experimenter.codex.prepare import LOOP_SKILL, PrepareError, load_prepared
from experimenter.codex.start import codex_binary, harness_problem, session_environment

TERMINAL_GOAL_STATUSES = {"blocked", "budgetLimited", "complete", "paused", "usageLimited"}


class HeadlessError(RuntimeError):
    """The unattended run could not be driven to a terminal Goal."""


def initial_prompt(layout: RunLayout) -> str:
    """What a user would type: run the loop skill. The app-server has no `$skill` picker, so name its file."""
    skill = layout.skills / LOOP_SKILL / "SKILL.md"
    return (
        f"Use the `{LOOP_SKILL}` skill: read {skill} and run the Experimenter loop for this run to completion, "
        f"exactly as it specifies. Its loop inputs are in {layout.loop_inputs}. Nobody is watching this session: "
        "never wait for a reply, and continue between rounds on your own."
    )


def terminate_process(process: subprocess.Popen[Any], *, grace: float = 10.0) -> None:
    """SIGTERM the process group, then SIGKILL it if it does not exit within ``grace`` seconds."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=grace)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def require_confined_thread(sandbox: object) -> None:
    """Refuse a thread whose effective sandbox can read the host or reach the network.

    A codex-sandbox run once went unconfined because ``thread/start`` sent a sandbox
    override; this driver sends none, so the permission profile applies, and checks it.
    """
    if not isinstance(sandbox, dict) or sandbox.get("type") in (None, "dangerFullAccess"):
        raise HeadlessError(f"Codex thread is not confined by the permission profile: {sandbox!r}")
    if sandbox.get("networkAccess"):
        raise HeadlessError(f"Codex thread has network access: {sandbox!r}")


class HarnessResume:
    """Resume a loop whose Goal ended while the harness still had its work in hand.

    A run driver once marked its Goal blocked six minutes into a build review that finished
    two minutes later. A blocked or paused Goal with harness work pending is not a blocker:
    wait for that work, then hand the thread back with what arrived. A Goal ending with
    nothing pending ends the run.
    """

    def __init__(self, config: HarnessConfig, *, max_resumes: int = 3, max_wait: float = 3600, poll: float = 10):
        self.config, self.max_resumes, self.max_wait, self.poll = config, max_resumes, max_wait, poll
        self.resumes = 0

    def __call__(self, status: str) -> str | None:
        if status not in {"blocked", "paused"} or self.resumes >= self.max_resumes:
            return None
        pending = pending_work(self.config)
        if not pending:
            return None
        deadline = time.monotonic() + self.max_wait
        while pending_work(self.config) and time.monotonic() < deadline:
            time.sleep(self.poll)
        still = pending_work(self.config)
        self.resumes += 1
        done = [item for item in pending if item not in still]
        return (
            f"Your Goal is `{status}`, but the harness was still working when you stopped: "
            + "; ".join(pending)
            + ". "
            + (f"These have now finished: {'; '.join(done)}. " if done else "")
            + (f"Still running: {'; '.join(still)}. " if still else "")
            + "A pending review or evaluation is never a blocker. Your Goal is active again; read the "
            "results (the `review` and `wait` tools return them), and continue the loop from where you stopped."
        )


def run_app_server(
    command: list[str],
    *,
    cwd: Path,
    environment: dict[str, str],
    prompt: str,
    timeout: float | None,
    log_path: Path,
    on_terminal: Callable[[str], str | None] | None = None,
    progress: Callable[[str], None] = print,
) -> tuple[str, str]:
    """Run one persistent Codex thread until its Goal reaches a terminal state; returns (status, thread id).

    ``on_terminal`` sees each terminal Goal status when its turn ends; a message it returns
    starts another turn in the same thread instead of ending the run. Codex cannot reactivate
    its own Goal (`update_goal` only ends it, `create_goal` refuses while it is unfinished), so
    the driver sets it active; the status stays terminal until Codex reports otherwise.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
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

    def on_timeout() -> None:
        if process.poll() is None:
            timed_out.set()
            terminate_process(process)

    def drain_stderr() -> None:
        assert process.stderr is not None
        with log_path.with_name("codex-stderr.log").open("w", encoding="utf-8") as stream:
            for line in process.stderr:
                stream.write(line)
                stream.flush()

    assert process.stdin is not None and process.stdout is not None
    stdin = cast(TextIO, process.stdin)
    request_id = 0
    ids: dict[str, int] = {}

    def send(message: dict[str, Any]) -> None:
        stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
        stdin.flush()

    def request(method: str, params: dict[str, Any]) -> None:
        nonlocal request_id
        request_id += 1
        ids[method] = request_id
        send({"id": request_id, "method": method, "params": params})

    timer = threading.Timer(timeout, on_timeout) if timeout is not None else None
    stderr_thread = threading.Thread(target=drain_stderr, name="codex-app-server-stderr", daemon=True)
    stderr_thread.start()
    if timer is not None:
        timer.start()
    thread_id: str | None = None
    terminal: str | None = None
    goal_seen = turn_started = False
    try:
        with log_path.open("w", encoding="utf-8") as stream:
            request(
                "initialize",
                {
                    "clientInfo": {"name": "experimenter-codex", "version": "1"},
                    "capabilities": {"experimentalApi": True},
                },
            )
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                identifier = message.get("id")
                if identifier is not None and identifier == ids.get("initialize"):
                    if "error" in message:
                        raise HeadlessError(f"Codex app-server initialize failed: {message['error']}")
                    send({"method": "initialized"})
                    # No sandbox override: the run's permission profile applies.
                    request("thread/start", {"approvalPolicy": "never", "cwd": str(cwd), "ephemeral": False})
                    continue
                if identifier is not None and identifier == ids.get("thread/start"):
                    if "error" in message:
                        raise HeadlessError(f"Codex thread/start failed: {message['error']}")
                    result = message.get("result", {})
                    require_confined_thread(result.get("sandbox"))
                    thread_id = result.get("thread", {}).get("id")
                    if not isinstance(thread_id, str):
                        raise HeadlessError("Codex thread/start returned no thread id")
                    progress(f"Codex thread {thread_id} started, confined by the permission profile")
                    request("turn/start", {"input": [{"type": "text", "text": prompt}], "threadId": thread_id})
                    continue
                if identifier is not None and identifier == ids.get("turn/start"):
                    if "error" in message:
                        raise HeadlessError(f"Codex turn/start failed: {message['error']}")
                    turn_started = True
                    continue
                if identifier is not None and identifier == ids.get("thread/goal/set"):
                    if "error" in message:
                        raise HeadlessError(f"Codex thread/goal/set failed: {message['error']}")
                    continue
                method, params = message.get("method"), message.get("params") or {}
                if params.get("threadId") != thread_id:
                    continue
                if method == "thread/goal/updated":
                    status = (params.get("goal") or {}).get("status")
                    if not goal_seen:
                        progress(f"Goal {status}")
                    goal_seen = True
                    terminal = str(status) if status in TERMINAL_GOAL_STATUSES else None
                elif method == "thread/goal/cleared":
                    raise HeadlessError("Codex cleared its optimization Goal before completing it")
                elif method == "turn/completed":
                    if (params.get("turn") or {}).get("status") == "failed":
                        raise HeadlessError(f"Codex turn failed; see {log_path}")
                    if terminal is not None:
                        assert thread_id is not None
                        resume = on_terminal(terminal) if on_terminal is not None else None
                        if resume is not None:
                            progress(f"Goal {terminal} with harness work pending; resuming the thread")
                            # Activate the Goal while the resumed turn runs, so Codex keeps
                            # continuing after it; an idle thread is never left blocked.
                            request("turn/start", {"input": [{"type": "text", "text": resume}], "threadId": thread_id})
                            request("thread/goal/set", {"threadId": thread_id, "status": "active"})
                            continue
                        progress(f"Goal {terminal}")
                        return terminal, thread_id
                    if turn_started and not goal_seen:
                        raise HeadlessError("Codex completed its first turn without creating the required Goal")
        returncode = process.wait()
    finally:
        if timer is not None:
            timer.cancel()
        terminate_process(process)
        stderr_thread.join(timeout=10)
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                pipe.close()
    if timed_out.is_set():
        return "timeLimit", thread_id or "unknown"
    raise HeadlessError(f"Codex app-server exited with status {returncode}; see {log_path}")


def start_harness(layout: RunLayout, *, ready_timeout: float = 120.0) -> subprocess.Popen[bytes]:
    """`experimenter codex serve` as a child process, once it answers with the run's token."""
    log = (layout.evaluator / "harness-stdout.log").open("ab")
    process = subprocess.Popen(  # noqa: S603
        [sys.executable, "-m", "experimenter.cli", "codex", "serve", "--run-dir", str(layout.root)],
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=log,
        start_new_session=True,
    )
    deadline = time.monotonic() + ready_timeout
    while (problem := harness_problem(layout, timeout=2.0)) is not None:
        if process.poll() is not None:
            raise HeadlessError(f"the harness exited with {process.returncode}; see {log.name}")
        if time.monotonic() > deadline:
            terminate_process(process)
            raise HeadlessError(f"the harness did not start within {ready_timeout:.0f}s: {problem}")
        time.sleep(0.5)
    return process


def stop_harness(process: subprocess.Popen[bytes], *, timeout: float = 900.0) -> None:
    """Ctrl-C, as a user would: the harness cancels its work and removes its task containers."""
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        terminate_process(process)


def run(layout: RunLayout, *, timeout: float | None = None, progress: Callable[[str], None] = print) -> dict:
    """Drive a prepared run to the end of its loop and finalize it; returns finalize's report."""
    prepared = load_prepared(layout)
    if (prepared.get("config") or {}).get("codex", {}).get("approval_policy", "never") != "never":
        raise PrepareError("an unattended run needs codex.approval_policy: never; nobody can approve anything")
    config = load_config(layout.harness_config)
    harness = start_harness(layout)
    try:
        progress(f"harness for {layout.root} is up")
        status, thread_id = run_app_server(
            [str(codex_binary()), "app-server", "--listen", "stdio://"],
            cwd=layout.output,
            environment=session_environment(layout, os.environ),
            prompt=initial_prompt(layout),
            timeout=timeout,
            log_path=layout.evaluator / "codex" / "app-server.jsonl",
            on_terminal=HarnessResume(config),
            progress=progress,
        )
    finally:
        stop_harness(harness)
    report = finalize(layout, allow_pending=True)
    return {**report, "goal_status": status, "thread_id": thread_id}
