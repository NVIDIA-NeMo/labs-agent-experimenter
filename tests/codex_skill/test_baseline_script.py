# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from experimenter.entities import Candidate

SCRIPTS = Path(__file__).parents[2] / "src" / "experimenter" / "skills" / "experimenter-codex" / "scripts"


def _module() -> Any:
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location("skill_baseline", SCRIPTS / "baseline.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPTS))


BASELINE = _module()


def _run_dir(root: Path) -> Path:
    run_dir = root / "eval-and-optimize"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps({"id": "run-1", "agent": "agent", "strategy": "experimenter-codex"}))
    return run_dir


def test_baseline_copies_the_source_without_artifacts_and_loads_as_a_noaa_candidate(tmp_path: Path) -> None:
    source = tmp_path / "agent"
    (source / "pkg").mkdir(parents=True)
    (source / "main.py").write_text("print('hi')\n")
    (source / "pkg" / "tool.py").write_text("X = 1\n")
    for artifact in (".venv", "__pycache__", "eval-and-optimize", ".git"):
        (source / artifact).mkdir()
        (source / artifact / "junk").write_text("x")
    run_dir = _run_dir(tmp_path)

    record = BASELINE.commit_baseline(run_dir, source, tmp_path / "agents")

    copied = tmp_path / "agents" / "agent-0"
    assert sorted(path.name for path in copied.iterdir()) == ["main.py", "pkg"]
    assert record["generation"] == 0 and record["description"] == record["generated_from"]["description"]
    stored = json.loads((run_dir / "candidates" / "agent-0.json").read_text())
    assert Candidate.model_validate(stored).label == "agent-0"


def test_a_pre_seeded_agent_0_is_recorded_in_place_and_never_recommitted(tmp_path: Path) -> None:
    seeded = tmp_path / "agents" / "agent-0"
    seeded.mkdir(parents=True)
    (seeded / "main.py").write_text("seeded\n")
    run_dir = _run_dir(tmp_path)

    BASELINE.commit_baseline(run_dir, tmp_path / "missing-source", tmp_path / "agents")

    assert (seeded / "main.py").read_text() == "seeded\n"
    with pytest.raises(FileExistsError, match="committed once per run"):
        BASELINE.commit_baseline(run_dir, tmp_path / "missing-source", tmp_path / "agents")


def test_a_pre_seeded_agent_0_is_stripped_as_a_fork_would_be(tmp_path: Path) -> None:
    """``prepare`` seeds agent-0 verbatim; the standard baseline is a fork, which strips these."""
    seeded = tmp_path / "agents" / "agent-0"
    (seeded / "pkg" / "__pycache__").mkdir(parents=True)
    (seeded / ".git").mkdir()
    (seeded / "main.py").write_text("seeded\n")
    (seeded / "architecture.md").write_text("stale\n")
    (seeded / "pkg" / "architecture.md").write_text("kept\n")
    (seeded / "run-traces.jsonl").write_text("{}\n")

    BASELINE.commit_baseline(_run_dir(tmp_path), tmp_path / "missing-source", tmp_path / "agents")

    kept = sorted(path.relative_to(seeded).as_posix() for path in seeded.rglob("*"))
    assert kept == ["main.py", "pkg", "pkg/architecture.md"]


def test_baseline_needs_the_run_record_first(tmp_path: Path) -> None:
    run_dir = tmp_path / "eval-and-optimize"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps({"agent": "agent", "strategy": "experimenter-codex"}))

    with pytest.raises(ValueError, match="needs `id`"):
        BASELINE.commit_baseline(run_dir, tmp_path, tmp_path / "agents")


def test_baseline_strips_what_a_standard_fork_strips(tmp_path: Path) -> None:
    """The same names the standard loop's ``_ignore_forked`` drops, at the same depths."""
    from experimenter.experimenter.context import _ignore_forked

    source = tmp_path / "agent"
    (source / "docs").mkdir(parents=True)
    names = ["main.py", "architecture.md", "artifacts", "dataset", "scratch", ".claude", ".uv", ".runtime-cache"]
    names += ["run_traces", "x_eval-and-optimize_1", ".pytest_cache", "node_modules", "mod.pyc"]
    for name in names:
        (source / name).write_text("x")
        (source / "docs" / name).write_text("x")

    for directory in (source, source / "docs"):
        contents = sorted(path.name for path in directory.iterdir())
        assert BASELINE.ignore_forked(source)(str(directory), contents) == _ignore_forked(source)(
            str(directory), contents
        )
    BASELINE.commit_baseline(_run_dir(tmp_path), source, tmp_path / "agents")
    copied = tmp_path / "agents" / "agent-0"
    assert not (copied / "architecture.md").exists() and (copied / "docs" / "architecture.md").exists()
    assert not (copied / "run_traces").exists() and (copied / "node_modules").exists()
