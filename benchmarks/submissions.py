# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-user, durable background submissions for pinned Experimenter benchmarks."""

import argparse
import fcntl
import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from benchmarks.config import load_experiment_config
from benchmarks.environment import ENVIRONMENT_PREPARED, load_environment_file, require_host_environment
from benchmarks.settings import SettingsError, cache_root, output_root
from benchmarks.settings import configure as configure_settings
from experimenter.harbor_bridge.baseline_reuse import BASELINE_REUSE_REQUIRED, BASELINE_REUSE_WARNING
from experimenter.processes import run_process

logger = logging.getLogger(__name__)


class SubmissionError(ValueError):
    """A submission cannot be started or controlled safely."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def configure(output: Path, cache: Path) -> tuple[Path, Path]:
    """Save the per-user output and shared cache roots."""
    try:
        return configure_settings(output=output, cache=cache)
    except SettingsError as error:
        raise SubmissionError(str(error)) from error


def _directory(run_id: str) -> Path:
    if not run_id.startswith("exp_") or len(run_id) != 36 or any(c not in "0123456789abcdef" for c in run_id[4:]):
        raise SubmissionError(f"Invalid run ID: {run_id}")
    return output_root() / "experimenter" / "submissions" / run_id


def _write_record(directory: Path, record: dict[str, Any]) -> None:
    temporary = directory / "record.json.tmp"
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(directory / "record.json")


def _record(directory: Path) -> dict[str, Any]:
    try:
        payload = json.loads((directory / "record.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SubmissionError(f"Missing or invalid submission record: {directory}") from error
    if not isinstance(payload, dict):
        raise SubmissionError(f"Invalid submission record: {directory}")
    return payload


def _lock(directory: Path) -> int:
    fd = os.open(directory / "worker.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        os.close(fd)
        raise SubmissionError("This run already has an active worker") from error
    return fd


def _launch(directory: Path, record: dict[str, Any], lock_fd: int) -> None:
    attempts = record.setdefault("attempts", [])
    attempt = len(attempts) + 1
    log = directory / f"attempt-{attempt}.log"
    with log.open("ab") as stream:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "benchmarks.submissions",
                "worker",
                str(directory),
                str(lock_fd),
                str(attempt),
            ],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=(lock_fd,),
        )
    attempts.append({"number": attempt, "started_at": _now(), "log": log.name, "pid": process.pid})
    record.update(state="running", pid=process.pid, updated_at=_now())
    _write_record(directory, record)


def _require_environment(config: Any) -> None:
    try:
        require_host_environment(config.envs_from_host)
    except ValueError as error:
        raise SubmissionError(str(error)) from None


def submit(
    config_path: Path,
    *,
    env_file: Path | None = None,
    reuse_baseline_from: Path | None = None,
) -> str:
    load_environment_file(env_file)
    source = config_path.expanduser().resolve()
    config = load_experiment_config(source)
    _require_environment(config)
    if not config.baseline_only and not config.validate_only and reuse_baseline_from is None:
        if config.require_shared_baseline:
            raise SubmissionError(BASELINE_REUSE_REQUIRED)
        logger.warning(BASELINE_REUSE_WARNING)
    if reuse_baseline_from is not None:
        reuse_baseline_from = reuse_baseline_from.expanduser().resolve()
        completed_iterations = [
            path
            for path in (reuse_baseline_from / "iterations").glob("*/baseline/summary.json")
            if (path.parent.parent / "optimizer.json").is_file()
        ]
        if not (reuse_baseline_from / "baseline" / "summary.json").is_file() and len(completed_iterations) != 1:
            raise SubmissionError(f"Completed reusable baseline is missing: {reuse_baseline_from}")
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if getattr(config, "benchmark_path", None) is not None:
        payload.update(
            benchmark_path=str(config.benchmark_path),
            experimenter_repository=config.experimenter_repository,
            experimenter_sha=config.experimenter_sha,
            registry_url=config.registry_url,
            registry_sha=config.registry_sha,
        )
    payload["cache_dir"] = str(cache_root())
    root = output_root() / "experimenter" / "submissions"
    root.mkdir(parents=True, exist_ok=True)
    run_id = "exp_" + uuid.uuid4().hex
    directory = root / run_id
    directory.mkdir(mode=0o700)
    snapshot = directory / "benchmark.yaml"
    snapshot.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    record = {
        "schema_version": 1,
        "id": run_id,
        "state": "submitted",
        "profile": config.profile_name,
        "config_sha256": digest,
        "source_config": str(source),
        "created_at": _now(),
        "attempts": [],
    }
    if reuse_baseline_from is not None:
        record["reuse_baseline_from"] = str(reuse_baseline_from.expanduser().resolve())
    _write_record(directory, record)
    lock_fd = _lock(directory)
    try:
        _launch(directory, record, lock_fd)
    finally:
        os.close(lock_fd)
    return run_id


def resume(run_id: str, *, env_file: Path | None = None) -> None:
    load_environment_file(env_file)
    directory = _directory(run_id)
    lock_fd = _lock(directory)
    try:
        # Read state only after taking the lock: a finishing worker may have
        # changed it between an earlier read and lock acquisition.
        record = _record(directory)
        if record["state"] == "completed":
            raise SubmissionError("A completed run cannot be resumed")
        snapshot = directory / "benchmark.yaml"
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != record["config_sha256"]:
            raise SubmissionError("Saved benchmark configuration changed; refusing resume")
        _require_environment(load_experiment_config(snapshot))
        (directory / "cancel.requested").unlink(missing_ok=True)
        (directory / "remove-sandbox.requested").unlink(missing_ok=True)
        _launch(directory, record, lock_fd)
    finally:
        os.close(lock_fd)


def cancel(run_id: str, *, remove_sandbox: bool = False) -> None:
    directory = _directory(run_id)
    record = _record(directory)
    fd = None
    try:
        fd = _lock(directory)
    except SubmissionError:
        pass
    else:
        os.close(fd)
        raise SubmissionError("This run has no active worker")
    (directory / "cancel.requested").touch()
    if remove_sandbox:
        (directory / "remove-sandbox.requested").touch()
    try:
        os.killpg(record["pid"], signal.SIGTERM)
    except ProcessLookupError:
        raise SubmissionError("Worker exited before cancellation; use resume to continue") from None


def _worker(directory: Path, lock_fd: int, attempt: int) -> int:
    cancelled = False

    def stop(_signum: int, _frame: Any) -> None:
        nonlocal cancelled
        cancelled = True

    prior_term = signal.signal(signal.SIGTERM, stop)
    prior_int = signal.signal(signal.SIGINT, stop)
    # The parent passes the lock before recording the new PID. Wait for that
    # handoff so a fast child cannot read the previous attempt on resume.
    for _ in range(100):
        record = _record(directory)
        if len(record["attempts"]) == attempt and record.get("pid") == os.getpid():
            break
        time.sleep(0.05)
    else:
        raise SubmissionError("Submission worker did not receive its attempt record")
    exit_code = 1
    state = "failed"
    config = load_experiment_config(directory / "benchmark.yaml")
    sandbox_name = config.environment.get("EXPERIMENTER_SANDBOX_NAME")
    if "EXPERIMENTER_SANDBOX_NAME" in config.envs_from_host:
        sandbox_name = os.environ.get("EXPERIMENTER_SANDBOX_NAME")
    full_run = not config.baseline_only and not config.validate_only
    if full_run and not sandbox_name:
        sandbox_name = os.environ.get("EXPERIMENTER_SANDBOX_NAME")
        if not sandbox_name:
            sandbox_name = "exp-" + hashlib.sha256(f"{directory.name}:{attempt}".encode()).hexdigest()[:14]
    try:
        if cancelled or (directory / "cancel.requested").exists():
            exit_code = 130
            return exit_code
        with (directory / record["attempts"][-1]["log"]).open("ab") as stream:
            command = [
                sys.executable,
                "-m",
                "benchmarks.run",
                "--config",
                str(directory / "benchmark.yaml"),
                "--output",
                str(directory / "output"),
            ]
            if record.get("reuse_baseline_from") is not None:
                command.extend(("--reuse-baseline-from", record["reuse_baseline_from"]))
            exit_code, interrupted = run_process(
                command,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    ENVIRONMENT_PREPARED: "1",
                    "EXPERIMENTER_REMOVE_SANDBOX_MARKER": str(directory / "remove-sandbox.requested"),
                    **({"EXPERIMENTER_SANDBOX_NAME": sandbox_name} if sandbox_name else {}),
                    # Watch reads host checkpoints; the runtime default is 30 minutes.
                    "EXPERIMENTER_OUTPUT_SYNC_INTERVAL": os.environ.get("EXPERIMENTER_OUTPUT_SYNC_INTERVAL", "60"),
                },
            )
            cancelled = cancelled or interrupted
        state = "completed" if exit_code == 0 else "failed"
    except Exception as error:  # noqa: BLE001 - record worker failure before exit
        with (directory / record["attempts"][-1]["log"]).open("a", encoding="utf-8") as stream:
            stream.write(f"Worker failed: {type(error).__name__}: {error}\n")
    finally:
        if (directory / "remove-sandbox.requested").exists() and full_run and sandbox_name:
            with (directory / record["attempts"][-1]["log"]).open("a", encoding="utf-8") as stream:
                try:
                    removed = subprocess.run(
                        ["openshell", "sandbox", "delete", sandbox_name],
                        stdin=subprocess.DEVNULL,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                    if removed.returncode:
                        stream.write(
                            f"OpenShell sandbox removal exited with code {removed.returncode}: {sandbox_name}\n"
                        )
                except OSError as error:
                    stream.write(f"OpenShell sandbox removal failed for {sandbox_name}: {error}\n")
        if (cancelled or (directory / "cancel.requested").exists()) and exit_code in (
            0,
            130,
            143,
            -signal.SIGINT,
            -signal.SIGTERM,
        ):
            state = "cancelled"
        record = _record(directory)
        if (cancelled or (directory / "cancel.requested").exists()) and state == "failed":
            record["error"] = f"Runner exited with code {exit_code} during cancellation; inspect the attempt log."
        record["attempts"][-1].update(finished_at=_now(), exit_code=exit_code, state=state)
        record.update(state=state, updated_at=_now())
        _write_record(directory, record)
        signal.signal(signal.SIGTERM, prior_term)
        signal.signal(signal.SIGINT, prior_int)
        os.close(lock_fd)
    return exit_code


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["worker"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("lock_fd", type=int)
    parser.add_argument("attempt", type=int)
    args = parser.parse_args()
    raise SystemExit(_worker(args.directory, args.lock_fd, args.attempt))


if __name__ == "__main__":
    main()
