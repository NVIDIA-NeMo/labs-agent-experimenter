# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cancellation stops the remote execution, including detached tool children."""

import asyncio
import contextlib
import logging
import os
import shlex
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from harbor.agents.installed.base import BaseInstalledAgent
from harbor.environments.base import BaseEnvironment, ExecResult

from experimenter.harbor_bridge.execution import EXECUTION_ID_ENV, execute_agent


@pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="Linux agent process cleanup")
async def test_cancellation_stops_agent_and_detached_child_but_not_other_execution(tmp_path: Path) -> None:
    ready = asyncio.Event()
    child_file = tmp_path / "child.pid"
    process: asyncio.subprocess.Process | None = None
    unrelated: asyncio.subprocess.Process | None = None
    child_pid: int | None = None

    async def execute(environment: BaseEnvironment, *, env: dict[str, str], **kwargs: object) -> ExecResult:
        nonlocal process, unrelated, child_pid
        launch = (
            "import subprocess,sys,time; from pathlib import Path; "
            "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True); "
            f"Path({str(child_file)!r}).write_text(str(child.pid)); time.sleep(60)"
        )
        process = await asyncio.create_subprocess_exec(sys.executable, "-c", launch, env={**os.environ, **env})
        while not child_file.exists():
            await asyncio.sleep(0.01)
        child_pid = int(child_file.read_text())
        unrelated = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import time; time.sleep(60)",
            env={**os.environ, EXECUTION_ID_ENV: env[EXECUTION_ID_ENV] + "-other"},
        )
        ready.set()
        # Match Docker exec: cancelling this wait does not kill the process.
        await process.wait()
        return ExecResult(return_code=0, stdout="", stderr="")

    async def cleanup(environment: BaseEnvironment, *, command: str, timeout_sec: int) -> ExecResult:
        assert timeout_sec == 15
        cleaner = await asyncio.create_subprocess_exec(*shlex.split(command))
        assert await asyncio.wait_for(cleaner.wait(), 5) == 0
        return ExecResult(return_code=0, stdout="", stderr="")

    agent = cast(
        BaseInstalledAgent,
        SimpleNamespace(
            exec_as_agent=execute,
            exec_as_root=cleanup,
            logger=logging.getLogger(__name__),
        ),
    )
    task = asyncio.create_task(
        execute_agent(
            agent,
            cast(BaseEnvironment, object()),
            command="agent",
            env={},
            python=sys.executable,
        )
    )
    try:
        await asyncio.wait_for(ready.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert process is not None and await asyncio.wait_for(process.wait(), 5) == -signal.SIGKILL
        assert child_pid is not None
        for _ in range(100):
            stat_path = Path(f"/proc/{child_pid}/stat")
            if not stat_path.exists() or stat_path.read_text().split(")", 1)[1].strip().startswith("Z"):
                break
            await asyncio.sleep(0.01)
        else:
            pytest.fail("Detached agent tool survived cancellation")
        assert unrelated is not None and unrelated.returncode is None
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        for proc in (process, unrelated):
            if proc is not None and proc.returncode is None:
                proc.kill()
                await proc.wait()
        if child_pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(child_pid, signal.SIGKILL)


async def test_cleanup_failure_preserves_original_error_and_hides_details(caplog: pytest.LogCaptureFixture) -> None:
    async def fail(environment: BaseEnvironment, **kwargs: object) -> ExecResult:
        raise ValueError("original execution failure")

    async def cleanup(environment: BaseEnvironment, **kwargs: object) -> ExecResult:
        raise RuntimeError("sensitive cleanup output")

    agent = cast(
        BaseInstalledAgent,
        SimpleNamespace(
            exec_as_agent=fail,
            exec_as_root=cleanup,
            logger=logging.getLogger(__name__),
        ),
    )
    with pytest.raises(ValueError, match="original execution failure"):
        await execute_agent(agent, cast(BaseEnvironment, object()), command="agent", env={}, python=sys.executable)
    assert "cleanup failed: RuntimeError" in caplog.text
    assert "sensitive cleanup output" not in caplog.text
