# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from doubles import FakeBackend, make_candidate, make_context

from benchmarks.results import _candidate_evaluation
from experimenter.entities import RewardRecord, RunUsage, TokenObservation, TrialResult
from experimenter.experimenter.budget import budget_checkpoint


def trial(identity: str, **counts: int | None) -> TrialResult:
    return TrialResult(id=identity, task_id="same-task", status="completed", metadata={**counts})


def test_checkpoint_deduplicates_trials_and_preserves_unknown_counts() -> None:
    first = trial("first", n_input_tokens=100, n_output_tokens=10, n_cache_tokens=50)
    result = budget_checkpoint([first, first, trial("retry", n_input_tokens=999)], RunUsage())
    assert result["evaluation"] == {
        "entries": 2,
        "covered": 1,
        "input_tokens": 100,
        "output_tokens": 10,
        "cache_tokens": 50,
    }
    assert result["coverage"] == "partial"
    empty = budget_checkpoint([], RunUsage())["evaluation"]
    assert isinstance(empty, dict)
    assert empty["input_tokens"] is None


@pytest.mark.asyncio
async def test_validation_snapshot_is_durable_excludes_test_and_does_not_change_with_later_usage(
    tmp_path: Path,
) -> None:
    backend = FakeBackend()
    ctx = make_context(root=tmp_path, backend=backend)
    candidate = await ctx.create_candidate(make_candidate(label="agent-0"))
    await ctx.record_usage(
        [TokenObservation(id="call", source="trace", model="model", input_tokens=1000, output_tokens=20)]
    )
    await ctx.record_reward(
        candidate,
        channel="test",
        result=RewardRecord(metrics={"reward": 1.0}, trials=[trial("test", n_input_tokens=99999)]),
    )
    await ctx.record_reward(
        candidate,
        channel="train",
        result=RewardRecord(metrics={"reward": 0.2}, trials=[trial("train", n_input_tokens=100, n_output_tokens=10)]),
    )
    await ctx.record_reward(
        candidate,
        channel="validation",
        result=RewardRecord(metrics={"reward": 0.5}, trials=[trial("val", n_input_tokens=200, n_output_tokens=20)]),
    )
    snapshot = candidate.rewards["validation"].metadata["budget_checkpoint"]
    assert isinstance(snapshot, dict)
    assert snapshot["evaluation"]["entries"] == 2
    assert snapshot["evaluation"]["input_tokens"] == 300
    assert snapshot["optimizer_models"]["model"]["input_tokens"] == 1000
    await ctx.record_usage(
        [TokenObservation(id="call", source="trace", model="model", input_tokens=2000, output_tokens=40)]
    )
    assert snapshot["optimizer_models"]["model"]["input_tokens"] == 1000
    # A fresh context recovers earlier train/validation trials from persisted candidates.
    resumed = make_context(root=tmp_path, backend=backend)
    await resumed.record_reward(
        candidate,
        channel="validation",
        result=RewardRecord(metrics={"reward": 0.6}, trials=[trial("val2", n_input_tokens=50, n_output_tokens=5)]),
    )
    resumed_snapshot = candidate.rewards["validation"].metadata["budget_checkpoint"]
    assert isinstance(resumed_snapshot, dict)
    assert resumed_snapshot["evaluation"]["entries"] == 3


def test_publication_preserves_checkpoint_without_exporting_other_metadata(tmp_path: Path) -> None:
    snapshot = budget_checkpoint([], RunUsage())
    evaluation = _candidate_evaluation(
        {"metrics": {"reward": 0.5}, "metadata": {"budget_checkpoint": snapshot, "private": "not exported"}}, tmp_path
    )
    assert evaluation["budget_checkpoint"] == snapshot
    assert "private" not in json.dumps(evaluation)
