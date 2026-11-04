# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Process-level cancellation checks without Docker or model calls."""

import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from experimenter.harbor_bridge.contracts import BridgeRuntimeConfig


def test_native_benchmark_sigterm_waits_for_async_cleanup(tmp_path: Path) -> None:
    script = tmp_path / "benchmark.py"
    ready = tmp_path / "ready"
    cleaned = tmp_path / "cleaned"
    script.write_text(
        "import asyncio\n"
        "from pathlib import Path\n"
        "from benchmarks import run\n"
        "async def evaluate(args):\n"
        f"    Path({str(ready)!r}).touch()\n"
        "    try:\n"
        "        await asyncio.Event().wait()\n"
        "    finally:\n"
        "        await asyncio.sleep(0.1)\n"
        f"        Path({str(cleaned)!r}).touch()\n"
        "run.run = evaluate\n"
        "run.parse_args = lambda: None\n"
        "run.main()\n"
    )
    with (tmp_path / "benchmark.log").open("wb") as log:
        process = subprocess.Popen([sys.executable, str(script)], stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 15
            while not ready.exists():
                assert process.poll() is None, (tmp_path / "benchmark.log").read_text()
                assert time.monotonic() < deadline
                time.sleep(0.01)
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=5) == 130
            assert cleaned.exists()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_bridge_sigterm_cancels_inflight_request_and_reports_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cleanup_fails: bool
) -> None:
    monkeypatch.setenv("EXPERIMENTER_HARBOR_BRIDGE_TOKEN", "disposable-test-token")
    ready = tmp_path / "ready"
    serving = tmp_path / "serving"
    cleaned = tmp_path / "cleaned"
    config = tmp_path / "runtime.json"
    config.write_text(
        BridgeRuntimeConfig(storage_root=tmp_path / "jobs", catalog_root=tmp_path / "catalog").model_dump_json()
    )
    script = tmp_path / "bridge.py"
    script.write_text(
        "import asyncio\n"
        "from contextlib import asynccontextmanager\n"
        "from pathlib import Path\n"
        "from fastapi import FastAPI\n"
        "from experimenter.harbor_bridge import service\n"
        "@asynccontextmanager\n"
        "async def lifespan(app):\n"
        f"    Path({str(ready)!r}).touch()\n"
        "    yield\n"
        "    await asyncio.sleep(0.05)\n"
        f"    Path({str(cleaned)!r}).touch()\n"
        f"    app.state.shutdown_failed = {cleanup_fails!r}\n"
        "app = FastAPI(lifespan=lifespan)\n"
        "@app.get('/exec')\n"
        "async def execute():\n"
        f"    Path({str(serving)!r}).touch()\n"
        "    await asyncio.Event().wait()\n"
        "service.create_app = lambda **kwargs: app\n"
        "service.main()\n"
    )
    with socket.socket() as listener, (tmp_path / "bridge.log").open("wb") as log:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        process = subprocess.Popen(
            [sys.executable, str(script), "--runtime-config", str(config), "--socket-fd", str(listener.fileno())],
            pass_fds=(listener.fileno(),),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 15
            while not ready.exists():
                assert process.poll() is None, (tmp_path / "bridge.log").read_text()
                assert time.monotonic() < deadline
                time.sleep(0.01)
            with socket.create_connection(listener.getsockname(), timeout=5) as request:
                request.sendall(b"GET /exec HTTP/1.1\r\nHost: localhost\r\n\r\n")
                while not serving.exists():
                    assert process.poll() is None
                    assert time.monotonic() < deadline
                    time.sleep(0.01)
                process.terminate()
                assert process.wait(timeout=5) == (1 if cleanup_fails else 0)
            assert cleaned.exists()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
