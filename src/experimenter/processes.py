# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Signal handling for supervised benchmark subprocesses."""

import signal
import subprocess
from collections.abc import Mapping
from pathlib import Path
from types import FrameType
from typing import BinaryIO


def run_process(
    command: list[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    stdin: int | None = None,
    stdout: BinaryIO | None = None,
    stderr: int | None = None,
) -> tuple[int, bool]:
    """Forward cancellation once and wait for the child's cleanup before returning.

    A separate session keeps a process-group cancellation from interrupting every
    layer's cleanup simultaneously. Unlike subprocess.run(), a cancellation
    handler must not raise into communicate(), which would SIGKILL the child.
    """
    process: subprocess.Popen[bytes] | None = None
    cancelled = False
    termination_sent = False

    def terminate() -> None:
        nonlocal termination_sent
        if process is not None and not termination_sent:
            termination_sent = True
            try:
                process.terminate()
            except ProcessLookupError:
                pass

    def cancel(_signum: int, _frame: FrameType | None) -> None:
        nonlocal cancelled
        cancelled = True
        terminate()

    previous_term = signal.signal(signal.SIGTERM, cancel)
    previous_int = signal.signal(signal.SIGINT, cancel)
    try:
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdin=stdin, stdout=stdout, stderr=stderr, start_new_session=True
        )
        # A signal may arrive while Popen is still constructing the child.
        if cancelled:
            terminate()
        return process.wait(), cancelled
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)
