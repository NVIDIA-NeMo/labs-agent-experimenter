# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Share completed validation evidence without completing its optimizer."""

import json
from pathlib import Path

import pytest
import yaml

from benchmarks import runner
from experimenter.harbor_bridge.baseline_reuse import (
    optimizer_baseline_paths,
    reusable_optimizer_iterations,
    validate_optimizer_validation,
)


def _validation_record(source: Path) -> Path:
    path = source / "eval-and-optimize/candidates/agent-0.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "label": "agent-0",
                "ancestor": None,
                "rewards": {
                    "validation": {
                        "metrics": {"reward": 0.5},
                        "trials": [
                            {
                                "id": "validation__attempt",
                                "task_id": "validation",
                                "status": "completed",
                                "trace": {"uri": "file:///retained/trace.jsonl"},
                            }
                        ],
                    }
                },
            }
        )
    )
    return path


@pytest.mark.parametrize("live", [False, True], ids=["published-checkpoint", "live-checkpoint"])
def test_optimizer_validation_checkpoint(tmp_path: Path, live: bool) -> None:
    path = _validation_record(tmp_path / "openshell-live" if live else tmp_path)
    assert optimizer_baseline_paths(tmp_path) == [path]
    validate_optimizer_validation(tmp_path, task_ids=["validation"], attempts=1)


@pytest.mark.parametrize(
    "case",
    [
        "missing-checkpoint",
        "ambiguous-checkpoint",
        "changed-label",
        "not-baseline",
        "missing-validation",
        "missing-task",
        "wrong-task",
        "duplicate-trial",
        "running-trial",
        "missing-trace",
        "missing-metrics",
        "missing-reward",
        "nonfinite-reward",
    ],
    ids=lambda case: case,
)
def test_optimizer_validation_rejects_incomplete_evidence(tmp_path: Path, case: str) -> None:
    path = _validation_record(tmp_path)
    record = json.loads(path.read_text())
    validation = record["rewards"]["validation"]
    if case == "changed-label":
        record["label"] = "agent-1"
    elif case == "not-baseline":
        record["ancestor"] = "agent-1"
    elif case == "missing-validation":
        record["rewards"] = {}
    elif case == "missing-task":
        validation["trials"] = []
    elif case == "wrong-task":
        validation["trials"][0]["task_id"] = "other"
    elif case == "duplicate-trial":
        validation["trials"] *= 2
    elif case == "running-trial":
        validation["trials"][0]["status"] = "running"
    elif case == "missing-trace":
        validation["trials"][0]["trace"] = None
    elif case == "missing-metrics":
        validation["metrics"] = None
    elif case == "missing-reward":
        validation["metrics"] = {}
    elif case == "nonfinite-reward":
        validation["metrics"]["reward"] = float("nan")
    path.write_text(json.dumps(record))
    if case == "missing-checkpoint":
        path.unlink()
    elif case == "ambiguous-checkpoint":
        _validation_record(tmp_path / "openshell-live")
    with pytest.raises(ValueError):
        validate_optimizer_validation(tmp_path, task_ids=["validation"], attempts=2 if case == "duplicate-trial" else 1)


def test_optimizer_validation_preserves_failed_attempt(tmp_path: Path) -> None:
    path = _validation_record(tmp_path)
    record = json.loads(path.read_text())
    record["rewards"]["validation"]["trials"][0].update(status="failed", trace=None)
    path.write_text(json.dumps(record))
    validate_optimizer_validation(tmp_path, task_ids=["validation"], attempts=1)


@pytest.mark.parametrize("case", ["active", "completed", "missing-baseline", "missing-heldout"], ids=lambda case: case)
def test_reusable_optimizer_iteration_selection(tmp_path: Path, case: str) -> None:
    iteration = tmp_path / "iterations/iteration-0001"
    baseline = iteration / "baseline"
    baseline.mkdir(parents=True)
    if case != "missing-heldout":
        (baseline / "summary.json").write_text("{}")
    if case == "completed":
        (iteration / "optimizer.json").write_text("{}")
    elif case != "missing-baseline":
        _validation_record(iteration / "experiment")
    assert reusable_optimizer_iterations(tmp_path) == ([iteration] if case in {"active", "completed"} else [])


@pytest.mark.parametrize(
    "optimizer", [None, {"outcome_evaluator_config": {"n_attempts": 1}}], ids=["codex", "evolutionary"]
)
def test_active_optimizer_baseline_loader(tmp_path: Path, optimizer: dict[str, dict[str, int]] | None) -> None:
    iteration = tmp_path / "iterations/iteration-0001"
    _validation_record(iteration / "experiment/openshell-live")
    baseline = iteration / "baseline"
    baseline.mkdir()
    config = {
        "baseline": {"source": {"commit": "a" * 40, "path": "agent"}},
        "benchmark": {"dataset": "example@1"},
        "profile": {"evaluation_attempts": 1, "evaluation_concurrency": 1, "force_build": True, "optimizer": optimizer},
        "task_ids": {"train": ["train"], "validation": ["validation"], "test": ["test"]},
        "registry": {"digests": {}},
    }
    (tmp_path / "resolved-config.yaml").write_text(yaml.safe_dump(config))
    summary = {
        "schema_version": 1,
        "splits": {"test": {"expected_trials": 1, "observed_trials": 1, "missing_trials": 0}},
    }
    (baseline / "summary.json").write_text(json.dumps(summary))
    actual, metadata = runner._load_reusable_baseline(
        tmp_path,
        expected_contract=runner._baseline_contract(config),
        expected_trials={"train": 1, "validation": 1, "test": 1},
    )
    assert actual == summary
    assert metadata["validation_source"] == str(iteration / "experiment")
    assert not (iteration / "optimizer.json").exists()
    assert not (baseline / "results").exists()


def test_baseline_contract_recognizes_local_dataset_symlink(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    alias = tmp_path / "another-worktree/datasets"
    alias.parent.mkdir()
    alias.symlink_to(dataset, target_is_directory=True)
    config = {
        "baseline": {"source": {"commit": "a" * 40, "path": "agent"}},
        "benchmark": {"dataset": str(dataset)},
        "profile": {"evaluation_attempts": 1},
        "task_ids": {"validation": ["validation"]},
        "registry": {"digests": {"local_dataset": "b" * 64}},
    }
    assert runner._baseline_contract(config) == runner._baseline_contract(
        {**config, "benchmark": {"dataset": str(alias)}}
    )
