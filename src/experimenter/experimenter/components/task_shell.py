# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task-scoped shell tools backed by evaluator-owned runtime contexts."""

from __future__ import annotations

import asyncio
import difflib
import shlex
import tempfile
from contextlib import AbstractAsyncContextManager
from pathlib import Path

from nooa import hidden
from nooa.tools import Match, ShellResult
from nooa.tools.shell_tools import FileWrite

from experimenter.entities import Dataset, DependencyRuntime, DependencyRuntimeError, Task
from experimenter.experimenter.components.evaluator.base import TaskDependencyContext
from experimenter.harbor_bridge.archives import create_directory_archive, extract_directory_archive


class TaskShellTools:
    """Buffered shell and file operations in one disposable training-task runtime.

    The runtime starts lazily on the first operation. Its filesystem and services
    persist until ``close()``, but each ``run()`` is a separate shell process: use
    one command for related ``cd`` or ``export`` operations. Every command starts in
    the task's configured working directory, matching normal candidate execution.

    Candidate source, when supplied, is a writable snapshot inside this disposable
    runtime. Changes made here are never copied back. Reproduce durable edits with
    the Builder's local ``self.shell`` and attach again to test a fresh snapshot.

    Starting a task shell is expensive and time-consuming. Keep the same shell open
    for the complete inspection: run the candidate, then inspect its answer, logs,
    trace, and any resulting state in that shell. Call ``close()`` once inspection
    is complete, or earlier only when the next check deliberately requires an
    untouched snapshot. A missing artifact is not a reason to close and rerun.
    """

    def __init__(
        self,
        *,
        task: Task,
        dependency_context: TaskDependencyContext,
        candidate: Path | None = None,
        snapshot_dir: tempfile.TemporaryDirectory[str] | None = None,
    ) -> None:
        self.task_id = task.id
        self._task = task
        self._dependency_context = dependency_context
        self._candidate = candidate
        self._snapshot_dir = snapshot_dir
        self._context: AbstractAsyncContextManager[DependencyRuntime | None] | None = None
        self._runtime: DependencyRuntime | None = None
        self._closed = False
        self._start_lock = asyncio.Lock()

    @classmethod
    async def create(
        cls,
        *,
        task: Task,
        dependency_context: TaskDependencyContext,
        candidate: Path | None = None,
    ) -> TaskShellTools:
        """Create a lazy task shell and snapshot candidate source immediately."""
        if candidate is None:
            return cls(task=task, dependency_context=dependency_context)

        source = candidate.expanduser().resolve()
        snapshot_dir = tempfile.TemporaryDirectory(prefix=f"experimenter-task-shell-{task.id}-")
        root = Path(snapshot_dir.name)
        archive = root / "candidate.tar.gz"
        snapshot = root / source.name
        try:
            create_directory_archive(source, archive)
            extract_directory_archive(archive, snapshot)
        except BaseException:
            snapshot_dir.cleanup()
            raise
        return cls(
            task=task,
            dependency_context=dependency_context,
            candidate=snapshot,
            snapshot_dir=snapshot_dir,
        )

    def __repr__(self) -> str:
        state = "closed" if self._closed else "started" if self._runtime is not None else "not-started"
        return f"TaskShellTools(task_id={self.task_id!r}, state={state!r})"

    async def run(
        self,
        command: str,
        *,
        stdin: str | None = None,
        timeout: float = 1800.0,
    ) -> ShellResult:
        """Run one buffered command in the task runtime.

        Filesystem and service changes persist until ``close()``. Shell-process
        state such as ``cd`` and ``export`` does not persist across calls.
        """
        runtime = await self._ensure_runtime()
        execute = getattr(runtime, "execute", None)
        if execute is None:
            raise DependencyRuntimeError(f"Task {self.task_id!r} runtime does not support command execution")
        result = await execute(command, stdin=stdin, timeout=timeout)
        return ShellResult(stdout=result.stdout, stderr=result.stderr, returncode=result.returncode)

    async def read(self, path: str, lines: tuple[int, int] | None = None) -> Match:
        """Read a UTF-8 text file from the task runtime and return an editable Match."""
        result = await self.run(f"cat -- {shlex.quote(path)}")
        if not result.success:
            raise FileNotFoundError(result.stderr or f"Could not read {path}")
        content = result.stdout
        all_lines = content.splitlines(keepends=True)
        total = len(all_lines)
        remote_path = Path(path)
        resolved_path = remote_path
        if not remote_path.is_absolute():
            working_directory = await self.run("pwd -P")
            if not working_directory.success:
                raise DependencyRuntimeError(working_directory.stderr or "Could not determine task working directory")
            resolved_path = Path(working_directory.stdout.strip()) / remote_path
        if lines is None:
            return Match(path, 1, total, content, resolved_path=str(resolved_path))
        start, end = lines
        start = max(1, start)
        end = min(total, end)
        return Match(path, start, end, "".join(all_lines[start - 1 : end]), resolved_path=str(resolved_path))

    async def replace(
        self,
        target: Match | str,
        old_or_new: str = "",
        new: str | None = None,
    ) -> FileWrite:
        """Replace a Match region or one unique string in a task-runtime text file."""
        if isinstance(target, Match):
            current = await self.read(target.path)
            lines = current.text.splitlines(keepends=True)
            replacement = old_or_new
            after = lines[target.end :]
            if replacement and not replacement.endswith("\n") and after:
                replacement += "\n"
            updated = "".join(lines[: target.start - 1]) + replacement + "".join(after)
            await self._write(target.path, updated)
            diff = f"--- a/{target.path}\n+++ b/{target.path}\n@@ -{target.start},{target.end - target.start + 1} @@\n"
            return FileWrite(
                path=target.path,
                message=f"Edited {target.path} (replaced lines {target.start}-{target.end})",
                diff=diff,
                new_text=replacement,
            )
        if not isinstance(target, str):
            raise TypeError(f"target must be a Match or file path str, got {type(target).__name__}")
        if new is None:
            raise ValueError("replace(path, old, new) requires 3 arguments. Did you mean replace(match, new_text)?")
        current = (await self.read(target)).text
        count = current.count(old_or_new)
        if count == 0:
            raise ValueError(
                f"old text not found in {target}. It must match exactly once — check whitespace and indentation."
            )
        if count > 1:
            raise ValueError(
                f"old text matched {count} times in {target}. It must match exactly once — add surrounding context."
            )
        updated = current.replace(old_or_new, new, 1)
        await self._write(target, updated)
        diff = "".join(
            difflib.unified_diff(
                current.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{target}",
                tofile=f"b/{target}",
            )
        )
        return FileWrite(path=target, message=f"Edited {target}", diff=diff, new_text=new)

    async def write_file(self, path: str, content: str) -> FileWrite:
        """Create or overwrite a UTF-8 text file in the disposable task runtime."""
        await self._write(path, content)
        line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return FileWrite(path=path, message=f"Created {path} ({line_count} lines)", new_text=content)

    async def close(self) -> None:
        """Destroy this task runtime and release bridge capacity."""
        if self._closed:
            return
        self._closed = True
        async with self._start_lock:
            try:
                if self._context is not None:
                    await self._context.__aexit__(None, None, None)
            finally:
                self._runtime = None
                self._context = None
                if self._snapshot_dir is not None:
                    self._snapshot_dir.cleanup()
                    self._snapshot_dir = None

    async def _ensure_runtime(self) -> DependencyRuntime:
        if self._closed:
            raise DependencyRuntimeError(f"Task shell for {self.task_id!r} is closed")
        if self._runtime is not None:
            return self._runtime
        async with self._start_lock:
            if self._closed:
                raise DependencyRuntimeError(f"Task shell for {self.task_id!r} is closed")
            if self._runtime is not None:
                return self._runtime
            context = (
                self._dependency_context(self._task)
                if self._candidate is None
                else self._dependency_context(self._task, candidate=self._candidate)
            )
            self._context = context
            runtime = await context.__aenter__()
            if runtime is None or getattr(runtime, "execute", None) is None:
                await context.__aexit__(None, None, None)
                self._context = None
                raise DependencyRuntimeError(f"Task {self.task_id!r} has no executable runtime")
            self._runtime = runtime
            return runtime

    async def _write(self, path: str, content: str) -> None:
        parent = str(Path(path).parent)
        result = await self.run(
            f"mkdir -p {shlex.quote(parent)} && cat > {shlex.quote(path)}",
            stdin=content,
        )
        if not result.success:
            raise OSError(result.stderr or f"Could not write {path}")


class RemoteShellTools:
    """Attach disposable shells to allowlisted training tasks for one candidate.

    ``attach(task_id)`` snapshots the Builder's current local candidate and
    returns a task-bound shell. Starting one is expensive and time-consuming, so
    reuse it across all dependent checks in one inspection. Close it once that
    inspection is complete, or when a deliberately untouched snapshot is needed.
    Use the local ``self.shell`` for durable edits; attached runtimes are temporary.
    """

    def __init__(
        self,
        *,
        dataset: Dataset,
        dependency_context: TaskDependencyContext,
        candidate: Path | None = None,
    ) -> None:
        self._tasks = {task.id: task for task in dataset.list_tasks()}
        self._dependency_context = dependency_context
        self._candidate = candidate
        self._shells: list[TaskShellTools] = []
        self._closed = False

    async def attach(self, task_id: str) -> TaskShellTools:
        """Return a lazy task shell; reuse it for one full inspection, then close it."""
        if self._closed:
            raise RuntimeError("RemoteShellTools is closed")
        task = self._tasks.get(task_id)
        if task is None:
            raise ValueError(f"Task {task_id!r} is not in the configured training dataset")
        shell = await TaskShellTools.create(
            task=task,
            dependency_context=self._dependency_context,
            candidate=self._candidate,
        )
        self._shells.append(shell)
        return shell

    @hidden
    async def close(self) -> None:
        """Close every attached task shell, including shells never started."""
        if self._closed:
            return
        self._closed = True
        results = await asyncio.gather(*(shell.close() for shell in self._shells), return_exceptions=True)
        self._shells.clear()
        errors = [result for result in results if isinstance(result, BaseException)]
        if errors:
            raise BaseExceptionGroup("Failed to close task shells", errors)


def task_shell_context_documentation() -> str:
    """Return concise documentation for the two task-shell interfaces."""
    return (
        "Local self.shell edits the authoritative candidate and can inspect static training task definitions. "
        "Those /workspace/tasks/train paths are local-only and are not mounted into a task runtime. "
        "self.remote_shell.attach(task_id) opens a disposable Harbor task runtime; when a candidate was "
        "supplied, it snapshots that candidate, and otherwise the runtime is task-only. "
        "Harbor stages that task's instruction at /workspace/input/instruction.md before attach() returns. "
        "Commands start in the task's configured working directory; use pwd to inspect it. "
        "For candidate-backed shells, the candidate source is at "
        "$EXPERIMENTER_AGENT_ROOT (/workspace/agents/agent-N); task inputs, outputs, and traces are at "
        "$EXPERIMENTER_INPUT_DIR, $ARTIFACTS_DIR, and $TRACE_DIR. "
        "Candidate-backed shells receive the same configured model, endpoint, reasoning settings, and "
        "execution-time inference credential as evaluation. Do not print credentials or write them to files. "
        "The task's PATH is preserved: use $EXPERIMENTER_AGENT_PYTHON for the installed agent interpreter, "
        "rather than assuming python selects the agent virtualenv. Run the candidate with "
        "$EXPERIMENTER_AGENT_PYTHON -m main --prompt-file $EXPERIMENTER_INPUT_DIR/instruction.md "
        "--trace-path $TRACE_DIR/trace.jsonl. "
        "Harbor-internal /logs or verifier paths and oracle files are not part of this interface. "
        "Use a candidate-backed task shell for runtime validation against a relevant task. You may run the "
        "full agent entry point, including its model or inference loop, and inspect its output and trace. "
        "The default command timeout is 1800 seconds; the inspection session also has a separate Harbor "
        "deadline. Do not lower the command timeout for a full agent execution. "
        "A task-only shell is for inspecting task-visible inputs and documentation; it contains no agent source. "
        "Runtime files and services persist until close, but each run() call is a separate buffered shell process; "
        "remote edits are never copied back. Starting a task shell is expensive and time-consuming, so keep the "
        "same shell open for the complete inspection, including candidate execution and inspection of its answer, "
        "logs, trace, and resulting state. Call task_shell.close() once that inspection is complete, or earlier only "
        "when the next check deliberately requires an untouched snapshot. A missing artifact is not a reason to "
        "close, reattach, or rerun; search the current snapshot or report it missing."
    )


__all__ = [
    "RemoteShellTools",
    "TaskDependencyContext",
    "TaskShellTools",
    "task_shell_context_documentation",
]
