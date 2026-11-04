# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bridge-owned Harbor environments for bounded dependency analysis."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from experimenter.entities import ResourceRef
from experimenter.experimenter.components.evaluator.harbor import (
    HarborDependencyContext,
    HarborDependencyRuntime,
)
from experimenter.harbor_bridge.contracts import (
    IDENTIFIER_MAX_LENGTH,
    DependencyExecRequest,
    DependencyExecResponse,
    DependencyStartRequest,
)

_OUTPUT_LIMIT = 30_000
_SESSION_SUFFIX_LENGTH = 16


class DependencyCapacityError(RuntimeError):
    """Raised when dependency runtime capacity is not released promptly."""


def _truncate(value: str, stream: str) -> str:
    if len(value) <= _OUTPUT_LIMIT:
        return value
    return value[:_OUTPUT_LIMIT] + f"\n... ({stream} truncated)"


@dataclass
class _Session:
    context: HarborDependencyContext
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class HarborDependencySessionManager:
    """Own active Harbor task environments for dependency analysis.

    Requests above the configured capacity wait for an existing inspection
    environment to be released.  Starting an environment can start a Harbor
    task's Docker dependencies, so returning a capacity error would make
    otherwise valid concurrent Rationalizer and TraceAnalyzer work fail merely
    because another analysis is in progress.
    """

    def __init__(
        self,
        *,
        max_concurrent_sessions: int = 2,
        capacity_wait_timeout_sec: float = 30.0,
        allowed_hosts: tuple[str, ...] = (),
        agent_env: dict[str, str] | None = None,
        force_build: bool = False,
    ) -> None:
        if max_concurrent_sessions < 1:
            raise ValueError("max_concurrent_sessions must be positive")
        if capacity_wait_timeout_sec <= 0:
            raise ValueError("capacity_wait_timeout_sec must be positive")
        self._sessions: dict[str, _Session] = {}
        self._lock = asyncio.Lock()
        self._capacity = asyncio.Semaphore(max_concurrent_sessions)
        self._capacity_wait_timeout_sec = capacity_wait_timeout_sec
        self._allowed_hosts = allowed_hosts
        self._agent_env = dict(agent_env or {})
        self._force_build = force_build

    async def start(
        self,
        request: DependencyStartRequest,
        *,
        task_dir: Path,
        work_dir: Path,
        candidate_dir: Path | None = None,
    ) -> str:
        """Start the configured resource and return its session identifier."""
        try:
            await asyncio.wait_for(self._capacity.acquire(), timeout=self._capacity_wait_timeout_sec)
        except TimeoutError:
            raise DependencyCapacityError("Timed out waiting for dependency runtime capacity") from None
        release_capacity = True
        runtime = HarborDependencyRuntime(
            task_path=ResourceRef(uri=task_dir.resolve().as_uri()),
            # Candidate shells follow evaluation policy. Read-only task inspection
            # reuses the prepared image rather than rebuilding for each trace.
            force_build=self._force_build if candidate_dir is not None else False,
            delete=True,
            candidate_path=candidate_dir,
            candidate_label=request.candidate_label,
            allowed_hosts=self._allowed_hosts,
            agent_env=dict(self._agent_env),
        )
        context = HarborDependencyContext(runtime, temp_root=work_dir / "runtime")
        entered = False
        try:
            await context.__aenter__()
            entered = True
            request_prefix = request.request_id[: IDENTIFIER_MAX_LENGTH - _SESSION_SUFFIX_LENGTH - 1]
            session_id = f"{request_prefix}-{uuid4().hex[:_SESSION_SUFFIX_LENGTH]}"
            async with self._lock:
                self._sessions[session_id] = _Session(context)
            entered = False
            release_capacity = False
        except BaseException:
            if entered:
                await context.__aexit__(None, None, None)
            raise
        finally:
            if release_capacity:
                self._capacity.release()
        return session_id

    async def execute(self, session_id: str, request: DependencyExecRequest) -> DependencyExecResponse:
        """Execute the requested operation through the configured runtime."""
        async with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(session_id)
        async with session.lock:
            result = await session.context.execute(
                request.command,
                stdin=request.stdin,
                timeout=request.timeout_sec,
            )
        return DependencyExecResponse(
            stdout=_truncate(result.stdout, "stdout"),
            stderr=_truncate(result.stderr, "stderr"),
            returncode=result.returncode,
        )

    async def stop(self, session_id: str) -> None:
        """Stop the configured resource and release its capacity."""
        async with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            raise KeyError(session_id)
        try:
            async with session.lock:
                await session.context.__aexit__(None, None, None)
        finally:
            self._capacity.release()

    async def close(self) -> None:
        """Close all active resources owned by this manager."""
        async with self._lock:
            session_ids = list(self._sessions)
        results = await asyncio.gather(*(self.stop(session_id) for session_id in session_ids), return_exceptions=True)
        errors = [result for result in results if isinstance(result, Exception)]
        if errors:
            raise ExceptionGroup("Failed to stop Harbor dependency sessions", errors)
