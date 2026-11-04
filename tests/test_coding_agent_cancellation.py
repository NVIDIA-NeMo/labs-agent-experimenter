# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import signal
from collections.abc import Callable
from pathlib import Path

import pytest

from experimenter.coding_agent import control
from experimenter.entities import EvaluationResult


@pytest.mark.asyncio
async def test_cli_evaluation_requests_cancellation_once_during_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()
    cleaning = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    handlers: dict[signal.Signals, Callable[[], None]] = {}

    async def evaluate(*_args: object, **_kwargs: object) -> EvaluationResult:
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cleaning.set()
            await release.wait()
            finished.set()
            raise
        raise AssertionError("unreachable")

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(control, "evaluate", evaluate)
    monkeypatch.setattr(loop, "add_signal_handler", lambda signum, callback: handlers.setdefault(signum, callback))
    monkeypatch.setattr(loop, "remove_signal_handler", lambda signum: handlers.pop(signum, None) is not None)
    task = asyncio.create_task(
        control._run_cli_evaluation("validation", manifest_path=tmp_path / "run.json", output=tmp_path)
    )
    await started.wait()
    handlers[signal.SIGINT]()
    await cleaning.wait()
    handlers[signal.SIGTERM]()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set(), "The second signal interrupted evaluator cleanup"
