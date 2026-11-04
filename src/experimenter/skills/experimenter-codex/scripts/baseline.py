#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Commit the agent under test, unchanged, as candidate agent-0 — the deterministic baseline steps.

Mirrors the standard loop's baseline step: the source is copied into
``<candidate_root>/agent-0`` as a fork copies it (or, when the harness pre-seeded it there,
stripped the same way in place),
and its ``Candidate`` record is written with generation 0 and a ``baseline`` proposal. Only
``architecture.md`` needs a model and stays with the baseline skill.

    baseline.py --run-dir eval-and-optimize --agent-source <dir> --candidate-root <dir>

``run_id`` is the ``id`` of ``<run-dir>/run.json``, which the loop writes first.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

# Run from this directory, as every skill script is: its siblings are importable there.
from check_records import check_candidate  # ty: ignore[unresolved-import]

LABEL = "agent-0"
DESCRIPTION = "baseline: agent-under-test unchanged"
# What a fork never inherits, as the standard loop's ``_ignore_forked`` (``context.py``) strips
# it when its import builder copies the agent in: the run's layout and hygiene directories at
# every depth, evaluator scratch by pattern, and the generated top-level ``architecture.md``,
# which the baseline step writes afresh.
RUN_LAYOUT = frozenset({"eval-and-optimize", "artifacts", "dataset", "scratch"})
HYGIENE = frozenset({"__pycache__", ".git", ".runtime-cache", ".claude", ".uv", ".venv"})
EVALUATOR_SCRATCH_GLOBS = ("*traces*", "*eval-and-optimize_*")
GENERATED_DOCS = frozenset({"architecture.md"})


def ignore_forked(source_root: Path) -> Callable[[str, list[str]], set[str]]:
    root = source_root.resolve()

    def ignore(directory: str, contents: list[str]) -> set[str]:
        skip = RUN_LAYOUT | HYGIENE
        if Path(directory).resolve() == root:
            skip = skip | GENERATED_DOCS
        return {
            name
            for name in contents
            if name in skip or any(fnmatch.fnmatch(name, pattern) for pattern in EVALUATOR_SCRATCH_GLOBS)
        }

    return ignore


def strip_forked(root: Path) -> None:
    """Remove from *root*, in place, what ``ignore_forked`` keeps out of a copy."""
    ignore = ignore_forked(root)
    for directory, subdirectories, files in os.walk(root):
        for name in ignore(directory, [*subdirectories, *files]):
            path = Path(directory) / name
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
            if name in subdirectories:
                subdirectories.remove(name)


def commit_baseline(run_dir: Path, agent_source: Path, candidate_root: Path) -> dict:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    run_id = run.get("id")
    if not run_id:
        raise ValueError(f"{run_dir / 'run.json'} needs `id` before the baseline is committed")
    record_path = run_dir / "candidates" / f"{LABEL}.json"
    if record_path.exists():
        raise FileExistsError(f"{record_path} already exists; the baseline is committed once per run")
    target = candidate_root / LABEL
    if target.is_dir() and any(target.iterdir()):
        strip_forked(target)  # pre-seeded by the harness with the unchanged agent: record it in place
    else:
        if not agent_source.is_dir():
            raise FileNotFoundError(f"agent source {agent_source} does not exist")
        shutil.copytree(agent_source, target, ignore=ignore_forked(agent_source), dirs_exist_ok=True)
    record = {
        "run_id": run_id,
        "label": LABEL,
        "ancestor": None,
        "generation": 0,
        "generated_from": {"ancestor": None, "description": DESCRIPTION, "kind": "baseline", "payload": {}},
        "description": DESCRIPTION,
        "artifact": {"uri": target.resolve().as_uri(), "description": "candidate working directory"},
        "rewards": {},
        "trajectory_detail": None,
        "killed_generation": None,
        "discarded": False,
    }
    problems = check_candidate(record)
    if problems:
        raise ValueError(f"baseline record is invalid: {problems}")
    record_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = record_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(record_path)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="eval-and-optimize/")
    parser.add_argument("--agent-source", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        record = commit_baseline(arguments.run_dir, arguments.agent_source, arguments.candidate_root)
    except (OSError, ValueError) as error:
        print(f"baseline not committed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"committed": record["label"], "run_id": record["run_id"], "artifact": record["artifact"]["uri"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
