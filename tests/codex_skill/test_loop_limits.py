# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The candidate limit and the train batch, against NOOA's evolutionary loop."""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from experimenter.entities import EvaluationResult
from experimenter.experimenter.strategies.evolutionary import EvolutionaryStrategy

SCRIPTS = Path(__file__).parents[2] / "src" / "experimenter" / "skills" / "experimenter-codex" / "scripts"


def _module(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"skill_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BUDGET = _module("candidate_budget")
BATCH = _module("train_batch")


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        (["agent-0"], {"built": 0, "remaining": 5, "max_proposals": 3, "stop": False}),
        (["agent-0", "agent-1", "agent-2", "agent-3"], {"built": 3, "remaining": 2, "max_proposals": 2, "stop": False}),
        ([f"agent-{n}" for n in range(6)], {"built": 5, "remaining": 0, "max_proposals": 0, "stop": True}),
    ],
)
def test_the_candidate_limit_caps_the_round_and_stops_the_run(labels: list[str], expected: dict) -> None:
    """NOOA: remaining = max_candidates - built; stop at zero, else propose min(max_proposals, remaining)."""
    assert BUDGET.budget(labels, max_candidates=5, max_proposals=3) == expected


def _nooa_batch(task_ids: list[str], *, size: int, seed: int, round_num: int) -> list[str]:
    """What NOOA's batch mode evaluates the survivors on, from its own code."""
    strategy = object.__new__(EvolutionaryStrategy)
    seen: list[list[str]] = []

    async def evaluate(ctx: Any, candidate: Any, split: str, task_ids: list[str] | None = None) -> tuple:
        seen.append(list(task_ids or []))
        return candidate, EvaluationResult(id="r")

    strategy._evaluate_agent = evaluate  # ty: ignore[invalid-assignment]
    tasks = [SimpleNamespace(id=task) for task in task_ids]
    ctx = SimpleNamespace(datasets={"train": SimpleNamespace(id="train", list_tasks=lambda: tasks)})
    survivor = SimpleNamespace(label="agent-1", rewards={})
    asyncio.run(
        strategy._evaluate_train_candidates(
            ctx=ctx, max_train_batch_tasks=size, train_batch_seed=seed, survivors=[survivor], round_num=round_num
        )
    )
    return seen[0]


@pytest.mark.parametrize(("size", "seed", "round_num"), [(3, 0, 0), (3, 0, 1), (4, 7, 5), (20, 1, 2)])
def test_the_train_batch_is_the_one_nooa_draws(size: int, seed: int, round_num: int) -> None:
    task_ids = [f"task-{n:02d}" for n in (9, 3, 7, 1, 5, 2, 8, 4, 6, 0)]

    drawn = BATCH.batch(task_ids, size=size, seed=seed, round_num=round_num)

    assert drawn == _nooa_batch(task_ids, size=size, seed=seed, round_num=round_num)
    assert len(drawn) == min(size, len(task_ids)) and drawn == sorted(drawn)


def test_the_train_batch_script_reads_task_directories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("t3", "t1", "t2"):
        (tmp_path / "train" / name).mkdir(parents=True)
        (tmp_path / "train" / name / "task.toml").write_text("[task]\n")
    (tmp_path / "train" / "notes").mkdir()
    out = tmp_path / "round-1-train-batch.json"
    arguments = [
        "--train-dir",
        str(tmp_path / "train"),
        "--size",
        "2",
        "--seed",
        "0",
        "--round",
        "1",
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", ["train_batch.py", *arguments])

    BATCH.main()

    expected = BATCH.batch(["t1", "t2", "t3"], size=2, seed=0, round_num=1)
    assert json.loads(out.read_text()) == {"round": 1, "task_ids": expected}
