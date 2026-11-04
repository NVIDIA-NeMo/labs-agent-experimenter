#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that every Harbor trial under a run directory collected a trace.

A run can finish green while every trial scored without trace evidence, which is
the failure ASE-1014 exists to remove. This reads the trial directories the run
left behind and fails when any completed trial has an empty or failed trace
artifact.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TRACE_DESTINATION = "artifacts/traces"


def _manifests(trial_dir: Path) -> list[Path]:
    """Return the trial's artifact manifests, including one per multi-step step."""
    return [trial_dir / "artifacts" / "manifest.json", *sorted(trial_dir.glob("steps/*/artifacts/manifest.json"))]


def _trace_entries(trial_dir: Path) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    for manifest in _manifests(trial_dir):
        try:
            parsed = json.loads(manifest.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError, UnicodeError):
            continue
        if isinstance(parsed, list):
            entries.extend(
                entry for entry in parsed if isinstance(entry, dict) and entry.get("destination") == TRACE_DESTINATION
            )
    return entries


def _trace_files(trial_dir: Path) -> list[Path]:
    roots = [trial_dir / "artifacts" / "traces", *trial_dir.glob("steps/*/artifacts/traces")]
    return [path for root in roots for path in root.rglob("*") if path.is_file()]


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: verify_trace_collection.py <run-output-dir>", file=sys.stderr)
        return 2
    root = Path(sys.argv[1]).resolve()

    # A job directory also holds result.json and config.json; only a trial has trial.log.
    trials = sorted(path.parent for path in root.rglob("result.json") if (path.parent / "trial.log").is_file())
    if not trials:
        print(f"FAIL: no Harbor trial directories under {root}")
        return 1

    failures: list[str] = []
    traced = 0
    crashed = 0
    for trial_dir in trials:
        try:
            result = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeError):
            failures.append(f"{trial_dir}: unreadable result.json")
            continue

        entries = _trace_entries(trial_dir)
        files = _trace_files(trial_dir)
        if files:
            traced += 1
        if result.get("exception_info") is not None:
            # The agent died; Harbor could not copy from a stopped container.
            crashed += 1
            continue
        if not entries:
            failures.append(f"{trial_dir}: completed trial declared no trace artifact")
        elif any(entry.get("status") == "failed" for entry in entries):
            sources = sorted({str(entry.get("source")) for entry in entries})
            failures.append(f"{trial_dir}: trace collection failed for {', '.join(sources)}")
        elif not files:
            sources = sorted({str(entry.get("source")) for entry in entries})
            failures.append(
                f"{trial_dir}: trace collection reported ok but collected nothing from {', '.join(sources)}"
            )

    print(f"trials={len(trials)} with_traces={traced} agent_crashed={crashed} problems={len(failures)}")
    for failure in failures:
        print(f"  FAIL {failure}")
    if failures:
        return 1
    print("OK: every completed trial collected a trace from its declared artifact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
