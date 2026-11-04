# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Concurrent creation cannot overwrite another run's identity."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock

import pytest

from experimenter.entities import ExperimentRun
from experimenter.experimenter import experimenter_backend as backend_module
from experimenter.experimenter.experimenter_backend import LocalExperimenterBackend


def test_concurrent_run_creation_is_exclusive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = LocalExperimenterBackend(path=tmp_path)
    run_path = tmp_path / "eval-and-optimize" / "run.json"
    creators_ready = Barrier(2)
    write_lock = Lock()
    real_exists = Path.exists
    real_write = backend_module._atomic_write

    def synchronized_exists(path: Path) -> bool:
        existed = real_exists(path)
        if path == run_path:
            creators_ready.wait(timeout=10)
        return existed

    def serialized_replace(path: Path, text: str) -> None:
        # Force both nonexclusive replacements to finish, rather than allowing
        # their shared temporary filename to fail accidentally.
        with write_lock:
            real_write(path, text)

    monkeypatch.setattr(Path, "exists", synchronized_exists)
    monkeypatch.setattr(backend_module, "_atomic_write", serialized_replace)

    def create(identity: str) -> str | None:
        run = ExperimentRun(id=identity, strategy="evolutionary", agent="source")
        try:
            asyncio.run(backend.create_run(run=run))
        except FileExistsError:
            return None
        return identity

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(create, ("run-left", "run-right")))
    successful = [identity for identity in results if identity is not None]
    assert len(successful) == 1
    stored = ExperimentRun.model_validate_json(run_path.read_text())
    assert stored.id == successful[0]
    assert not list(run_path.parent.glob(".*.tmp"))
