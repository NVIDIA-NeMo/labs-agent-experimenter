# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Interactive agent used to keep a normal Harbor trial open for TaskShell."""

from __future__ import annotations

import asyncio
import contextlib
import shlex
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import ClassVar, Iterator, override

from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from experimenter.entities import DependencyCommandResult, DependencyRuntimeError
from experimenter.harbor_bridge.trusted_agent import TrustedCandidateAgent
from experimenter.runtime_layout import ARTIFACTS_ROOT, INPUT_ROOT, TRACES_ROOT


@dataclass
class _Command:
    command: str
    stdin: str | None
    timeout: float
    result: asyncio.Future[DependencyCommandResult]


_STOP = object()


class TaskShellChannel:
    """In-process command channel served from inside Harbor's agent phase."""

    def __init__(self) -> None:
        loop = asyncio.get_running_loop()
        self.ready: asyncio.Future[None] = loop.create_future()
        self.stopped: asyncio.Future[None] = loop.create_future()
        self._commands: asyncio.Queue[_Command | object] = asyncio.Queue()
        self._closed = False

    async def execute(
        self,
        command: str,
        *,
        stdin: str | None = None,
        timeout: float = 30.0,
    ) -> DependencyCommandResult:
        """Submit one command to the active Harbor agent phase."""
        if self._closed or self.stopped.done():
            raise DependencyRuntimeError("Harbor task-shell trial is not running")
        result = asyncio.get_running_loop().create_future()
        await self._commands.put(_Command(command=command, stdin=stdin, timeout=timeout, result=result))
        done, _ = await asyncio.wait((result, self.stopped), return_when=asyncio.FIRST_COMPLETED)
        if result in done:
            return result.result()
        if not result.done():
            result.cancel()
        raise DependencyRuntimeError("Harbor task-shell trial stopped while a command was running")

    async def close(self) -> None:
        """Let the interactive agent return so Harbor can finalize the trial."""
        if self._closed:
            return
        self._closed = True
        await self._commands.put(_STOP)

    async def serve(
        self,
        environment: BaseEnvironment,
        *,
        env: dict[str, str] | None,
    ) -> None:
        """Execute commands while Harbor keeps its normal agent phase active."""
        if self._closed:
            return
        sensitive_values = sorted(
            {
                value
                for name, value in (env or {}).items()
                if value
                and any(marker in name.upper() for marker in ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"))
            },
            key=len,
            reverse=True,
        )

        def redact(output: str | None) -> str:
            sanitized = output or ""
            for value in sensitive_values:
                sanitized = sanitized.replace(value, "[REDACTED]")
            return sanitized

        if not self.ready.done():
            self.ready.set_result(None)
        try:
            while True:
                request = await self._commands.get()
                if request is _STOP:
                    return
                assert isinstance(request, _Command)
                if request.result.cancelled():
                    continue
                wrapped = (
                    request.command
                    if request.stdin is None
                    else f"printf %s {shlex.quote(request.stdin)} | (\n{request.command}\n)"
                )
                try:
                    result = await environment.exec(
                        wrapped,
                        env=env,
                        timeout_sec=max(1, int(request.timeout)),
                    )
                    request.result.set_result(
                        DependencyCommandResult(
                            stdout=redact(result.stdout),
                            stderr=redact(result.stderr),
                            returncode=result.return_code,
                        )
                    )
                except BaseException as exc:
                    message = redact(str(exc))
                    if isinstance(exc, Exception) and message != str(exc):
                        request.result.set_exception(DependencyRuntimeError(f"{type(exc).__name__}: {message}"))
                    else:
                        request.result.set_exception(exc)
        finally:
            if not self.stopped.done():
                self.stopped.set_result(None)
            while not self._commands.empty():
                request = self._commands.get_nowait()
                if isinstance(request, _Command) and not request.result.done():
                    request.result.set_exception(DependencyRuntimeError("Harbor task-shell trial stopped"))


class InteractiveTaskShellAgent(TrustedCandidateAgent):
    """Bridge-owned Harbor agent that waits for TaskShell commands."""

    channel: ClassVar[TaskShellChannel]

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        """Install the candidate through Harbor's normal agent setup phase."""
        if self.candidate_dir is None:
            await environment.exec(
                f"mkdir -p {INPUT_ROOT} {ARTIFACTS_ROOT} {TRACES_ROOT}",
                user="root",
            )
            return
        await super().setup(environment)

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        """Stage Harbor's instruction and serve commands until detached."""
        await self.stage_instruction(instruction, environment)
        command_env = self.task_shell_env()
        try:
            await self.channel.serve(environment, env=command_env)
        finally:
            context.metadata = {
                **(context.metadata or {}),
                "task_shell": "closed",
            }


@contextlib.contextmanager
def task_shell_agent_import(
    candidate_dir: Path | None,
    *,
    candidate_label: str | None,
    channel: TaskShellChannel,
) -> Iterator[str]:
    """Register one request-scoped interactive agent for a Harbor trial."""
    if (candidate_dir is None) != (candidate_label is None):
        raise ValueError("candidate_dir and candidate_label must be provided together")
    module_name = f"{__package__}._task_shell_{uuid.uuid4().hex}"
    module = ModuleType(module_name)
    adapter = type(
        f"InteractiveTaskShellAgent_{uuid.uuid4().hex}",
        (InteractiveTaskShellAgent,),
        {
            "candidate_dir": candidate_dir,
            "candidate_label": candidate_label,
            "candidate_writable": True,
            "channel": channel,
        },
    )
    setattr(module, "InteractiveTaskShellAgent", adapter)
    sys.modules[module_name] = module
    try:
        yield f"{module_name}:InteractiveTaskShellAgent"
    finally:
        sys.modules.pop(module_name, None)


__all__ = ["TaskShellChannel", "task_shell_agent_import"]
