# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bound remote agent lifetime when Harbor cancels its host-side execution."""

import asyncio
import shlex
import uuid

from harbor.agents.installed.base import BaseInstalledAgent
from harbor.environments.base import BaseEnvironment, ExecResult

EXECUTION_ID_ENV = "EXPERIMENTER_AGENT_EXECUTION_ID"

# Tool processes can create new sessions or become orphaned. A process-group
# signal misses those; the per-execution marker follows their inherited env.
STOP_EXECUTION_CODE = """
import os
from pathlib import Path
import signal
import sys

marker = (sys.argv[1] + '=' + sys.argv[2]).encode()
for proc in Path('/proc').iterdir():
    if not proc.name.isdecimal():
        continue
    pid = int(proc.name)
    if pid in (1, os.getpid()):
        continue
    try:
        if marker in (proc / 'environ').read_bytes().split(b'\\0'):
            os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, FileNotFoundError, PermissionError):
        pass
"""


async def execute_agent(
    agent: BaseInstalledAgent,
    environment: BaseEnvironment,
    *,
    command: str,
    env: dict[str, str],
    python: str,
    cwd: str | None = None,
    timeout_sec: int | None = None,
) -> ExecResult:
    """Preserve normal execution; stop only its marked processes on failure."""
    execution_id = uuid.uuid4().hex
    try:
        return await agent.exec_as_agent(
            environment,
            command=command,
            env={**env, EXECUTION_ID_ENV: execution_id},
            timeout_sec=timeout_sec,
            **({"cwd": cwd} if cwd is not None else {}),
        )
    except BaseException:
        cleanup = shlex.join([python, "-c", STOP_EXECUTION_CODE, EXECUTION_ID_ENV, execution_id])
        try:
            await asyncio.shield(agent.exec_as_root(environment, command=cleanup, timeout_sec=15))
        except Exception as error:
            # Preserve the original timeout/cancellation and avoid printing
            # execution environments or command output containing credentials.
            agent.logger.error("Agent process cleanup failed: %s", type(error).__name__)
        raise
