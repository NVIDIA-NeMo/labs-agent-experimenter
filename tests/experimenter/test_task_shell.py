# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import shlex
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from types import TracebackType

import pytest
from nooa.tools import Match

from experimenter.entities import (
    Dataset,
    DependencyCommandResult,
    DependencyRuntime,
    Task,
)
from experimenter.experimenter.components.coder import _close_remote_shell
from experimenter.experimenter.components.task_shell import (
    RemoteShellTools,
    TaskShellTools,
    task_shell_context_documentation,
)


class _Runtime(DependencyRuntime):
    files: dict[str, str] = {}
    last_timeout: float | None = None

    async def execute(
        self,
        command: str,
        *,
        stdin: str | None = None,
        timeout: float = 30.0,
    ) -> DependencyCommandResult:
        self.last_timeout = timeout
        if command == "pwd -P":
            return DependencyCommandResult(stdout="/app/personal-site\n", stderr="", returncode=0)
        if command.startswith("cat -- "):
            path = shlex.split(command)[-1]
            if path not in self.files:
                return DependencyCommandResult(stdout="", stderr="missing", returncode=1)
            return DependencyCommandResult(stdout=self.files[path], stderr="", returncode=0)
        if " && cat > " in command:
            path = shlex.split(command.split(" && cat > ", maxsplit=1)[1])[-1]
            self.files[path] = stdin or ""
            return DependencyCommandResult(stdout="", stderr="", returncode=0)
        return DependencyCommandResult(stdout=f"ran:{command}", stderr="", returncode=0)


class _Context(AbstractAsyncContextManager[DependencyRuntime | None]):
    def __init__(self, runtime: _Runtime, events: list[str]) -> None:
        self.runtime = runtime
        self.events = events

    async def __aenter__(self) -> DependencyRuntime:
        self.events.append("enter")
        return self.runtime

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        del exc_type, exc, traceback
        self.events.append("exit")
        return False


def _dataset() -> Dataset:
    return Dataset(id="train", tasks=[Task(id="task-1"), Task(id="task-2")])


async def test_remote_shell_allowlists_tasks_and_starts_lazily(tmp_path: Path) -> None:
    candidate = tmp_path / "agent-5"
    candidate.mkdir()
    (candidate / "main.py").write_text("before\n", encoding="utf-8")
    events: list[str] = []
    candidates: list[Path | None] = []
    runtime = _Runtime()

    def factory(task: Task, *, candidate: Path | None = None) -> _Context:
        assert task.id == "task-1"
        candidates.append(candidate)
        return _Context(runtime, events)

    remote = RemoteShellTools(dataset=_dataset(), dependency_context=factory, candidate=candidate)
    with pytest.raises(ValueError, match="training dataset"):
        await remote.attach("validation-task")

    shell = await remote.attach("task-1")
    assert events == []
    (candidate / "main.py").write_text("after\n", encoding="utf-8")

    result = await shell.run("pwd")

    assert result.stdout == "ran:pwd"
    assert runtime.last_timeout == 1800.0
    assert events == ["enter"]
    assert candidates[0] is not None
    assert (candidates[0] / "main.py").read_text(encoding="utf-8") == "before\n"
    await shell.close()
    assert events == ["enter", "exit"]
    await remote.close()
    assert events == ["enter", "exit"]


async def test_task_shell_file_operations_use_nooa_result_types() -> None:
    events: list[str] = []
    runtime = _Runtime(files={"notes.txt": "one\ntwo\nthree\n"})

    def factory(task: Task, *, candidate: Path | None = None) -> _Context:
        del task, candidate
        return _Context(runtime, events)

    shell = await TaskShellTools.create(
        task=Task(id="task-1"),
        dependency_context=factory,
    )

    match = await shell.read("notes.txt", lines=(2, 3))
    assert isinstance(match, Match)
    assert match.text == "two\nthree\n"
    assert match.resolved_path == "/app/personal-site/notes.txt"

    edited = await shell.replace(match, "changed\n")
    assert edited.path == "notes.txt"
    assert runtime.files["notes.txt"] == "one\nchanged\n"

    created = await shell.write_file("scratch/new.txt", "payload\n")
    assert created.path == "scratch/new.txt"
    assert runtime.files["scratch/new.txt"] == "payload\n"
    await shell.close()
    assert events == ["enter", "exit"]


async def test_remote_shell_close_cleans_every_started_session_after_failure() -> None:
    events: list[str] = []

    def factory(task: Task, *, candidate: Path | None = None) -> _Context:
        del candidate
        return _Context(_Runtime(), events)

    remote = RemoteShellTools(dataset=_dataset(), dependency_context=factory)
    first = await remote.attach("task-1")
    second = await remote.attach("task-2")
    await first.run("true")
    await second.run("true")

    with pytest.raises(RuntimeError, match="builder failed"):
        try:
            raise RuntimeError("builder failed")
        finally:
            await remote.close()

    assert events == ["enter", "enter", "exit", "exit"]


async def test_task_shell_concurrent_first_commands_share_one_runtime() -> None:
    """Concurrent first use must not create and leak two Harbor sessions."""
    events: list[str] = []

    def factory(task: Task, *, candidate: Path | None = None) -> _Context:
        del task, candidate
        return _Context(_Runtime(), events)

    shell = await TaskShellTools.create(task=Task(id="task-1"), dependency_context=factory)
    first, second = await asyncio.gather(shell.run("first"), shell.run("second"))

    assert {first.stdout, second.stdout} == {"ran:first", "ran:second"}
    assert events == ["enter"]
    await shell.close()
    assert events == ["enter", "exit"]


async def test_remote_shells_snapshot_parallel_candidates_independently(tmp_path: Path) -> None:
    """Each parallel Builder's tool owns snapshots of only its candidate."""
    first_candidate = tmp_path / "agent-5"
    second_candidate = tmp_path / "agent-6"
    first_candidate.mkdir()
    second_candidate.mkdir()
    (first_candidate / "main.py").write_text("first\n", encoding="utf-8")
    (second_candidate / "main.py").write_text("second\n", encoding="utf-8")
    seen: list[str] = []

    def factory(task: Task, *, candidate: Path | None = None) -> _Context:
        del task
        assert candidate is not None
        seen.append((candidate / "main.py").read_text(encoding="utf-8"))
        return _Context(_Runtime(), [])

    first = RemoteShellTools(dataset=_dataset(), dependency_context=factory, candidate=first_candidate)
    second = RemoteShellTools(dataset=_dataset(), dependency_context=factory, candidate=second_candidate)
    first_shell, second_shell = await asyncio.gather(first.attach("task-1"), second.attach("task-1"))
    await asyncio.gather(first_shell.run("true"), second_shell.run("true"))

    assert seen == ["first\n", "second\n"]
    await asyncio.gather(first.close(), second.close())


async def test_builder_cleanup_finishes_when_caller_is_cancelled() -> None:
    """Cancellation waits for remote session cleanup before propagating."""
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    class SlowRemote:
        async def close(self) -> None:
            started.set()
            await release.wait()
            finished.set()

    cleanup = asyncio.create_task(_close_remote_shell(SlowRemote()))  # type: ignore[arg-type]
    await started.wait()
    cleanup.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await cleanup
    assert finished.is_set()


def test_task_shell_prompt_documents_the_canonical_runtime_layout() -> None:
    documentation = task_shell_context_documentation()

    for expected in (
        "Commands start in the task's configured working directory",
        "$EXPERIMENTER_AGENT_ROOT (/workspace/agents/agent-N)",
        "$EXPERIMENTER_AGENT_PYTHON -m main",
        "The task's PATH is preserved",
        "$EXPERIMENTER_INPUT_DIR",
        "$ARTIFACTS_DIR",
        "$TRACE_DIR",
        "candidate-backed task shell for runtime validation",
        "full agent entry point",
        "model or inference loop",
        "default command timeout is 1800 seconds",
        "Starting a task shell is expensive and time-consuming",
        "keep the same shell open for the complete inspection",
        "Call task_shell.close() once that inspection is complete",
        "untouched snapshot",
        "A missing artifact is not a reason to close, reattach, or rerun",
    ):
        assert expected in documentation

    assert "/app" not in documentation
