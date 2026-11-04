# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts for selecting unchanged tasks from a completed local baseline."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchmarks import runner
from benchmarks.config import RunProfile
from benchmarks.source import local_dataset_digest
from experimenter.entities import Task
from experimenter.experimenter.components.evaluator.harbor import HarborDataset


@pytest.fixture
def local_baseline(tmp_path: Path) -> tuple[Path, dict[str, Any], dict[str, HarborDataset]]:
    source = tmp_path / "source"
    original = tmp_path / "original"
    current = tmp_path / "current"
    tasks = {split: [f"{split}-keep", f"{split}-drop"] for split in ("train", "validation", "test")}
    summaries = {}
    for split, ids in tasks.items():
        summaries[split] = {
            "job_name": "baseline-full",
            "expected_trials": 6,
            "observed_trials": 6,
            "missing_trials": 0,
        }
        for task in ids:
            directory = original / task
            directory.mkdir(parents=True)
            (directory / "task.toml").write_text('[metadata]\nversion = "1"\n')
            (directory / "instruction.md").write_text(task)
            for attempt in range(3):
                trial = source / "baseline/results/baseline-full" / f"{task}__{attempt}"
                trial.mkdir(parents=True)
                (trial / "result.json").write_text(
                    json.dumps(
                        {
                            "task_name": task,
                            "trial_name": trial.name,
                            "exception_info": {"exception_type": "AgentTimeoutError"} if attempt == 2 else None,
                            "verifier_result": {"rewards": {"reward": float(attempt == 0)}},
                        }
                    )
                )
        shutil.copytree(original / ids[0], current / ids[0])
    # Non-task files and Python caches do not alter dataset identity.
    (original / "manifest.json").write_text("{}")
    cache = original / "train-keep/__pycache__"
    cache.mkdir()
    (cache / "ignored.pyc").write_bytes(b"cache")
    config = {
        "baseline": {"source": {"commit": "a" * 40, "path": "agent"}},
        "benchmark": {"dataset": str(original)},
        "profile": {"evaluation_attempts": 3, "evaluation_concurrency": 1},
        "task_ids": tasks,
        "registry": {"digests": {"local_dataset": local_dataset_digest(original)}},
    }
    (source / "resolved-config.yaml").write_text(yaml.safe_dump(config))
    (source / "baseline/summary.json").write_text(json.dumps({"schema_version": 1, "splits": summaries}))
    expected = runner._baseline_contract(config)
    expected.update(
        dataset=str(current),
        task_ids={split: [ids[0]] for split, ids in tasks.items()},
        registry_digests={"local_dataset": local_dataset_digest(current)},
    )
    datasets = {
        split: HarborDataset(id=split, tasks=[Task(id=ids[0], uri=(current / ids[0]).as_uri())])
        for split, ids in tasks.items()
    }
    return source, expected, datasets


@pytest.mark.parametrize(
    "change",
    [
        "registry",
        "missing-root",
        "unknown-task",
        "empty-split",
        "duplicate-task",
        "historical-edit",
        "current-edit",
        "missing-task",
        "model",
        "attempts",
        "split-move",
    ],
    ids=[
        "remote-registry",
        "historical-inputs-unavailable",
        "unmeasured-task",
        "empty-selection",
        "duplicate-selection",
        "historical-digest-mismatch",
        "changed-task-contents",
        "selected-package-missing",
        "different-model",
        "different-attempt-count",
        "task-moved-between-splits",
    ],
)
def test_local_subset_rejects_changed_inputs(
    local_baseline: tuple[Path, dict[str, Any], dict[str, HarborDataset]], change: str
) -> None:
    source, expected, _ = local_baseline
    if change == "registry":
        expected["registry_digests"] = {}
    elif change == "missing-root":
        shutil.rmtree(source.parent / "original")
    elif change in {"unknown-task", "empty-split", "duplicate-task", "split-move"}:
        expected["task_ids"]["train"] = {
            "unknown-task": ["unknown"],
            "empty-split": [],
            "duplicate-task": ["train-keep", "train-keep"],
            "split-move": ["validation-keep"],
        }[change]
    elif change == "historical-edit":
        (source.parent / "original/train-keep/instruction.md").write_text("changed")
    elif change in {"current-edit", "missing-task"}:
        current = Path(expected["dataset"])
        if change == "current-edit":
            (current / "train-keep/instruction.md").write_text("changed")
        else:
            shutil.rmtree(current / "train-keep")
        expected["registry_digests"]["local_dataset"] = local_dataset_digest(current)
    elif change == "model":
        expected["environment"] = {"AUT_MODEL_NAME": "another-model"}
    else:
        expected["baseline_attempts"] = 1
    with pytest.raises(ValueError, match="incompatible"):
        runner._load_reusable_baseline(
            source, expected_contract=expected, expected_trials={split: 3 for split in expected["task_ids"]}
        )


@pytest.mark.parametrize(
    "change",
    ["none", "missing-attempt", "duplicate-trial", "selection", "job-name"],
    ids=[
        "reuse-and-resume",
        "missing-attempt",
        "duplicate-trial",
        "different-dataset-selection",
        "invalid-job-path",
    ],
)
async def test_local_subset_reuses_saved_evidence(
    tmp_path: Path, local_baseline: tuple[Path, dict[str, Any], dict[str, HarborDataset]], change: str
) -> None:
    source, expected, datasets = local_baseline
    counts = {split: 3 for split in datasets}
    summary, metadata = runner._load_reusable_baseline(source, expected_contract=expected, expected_trials=counts)
    if change == "missing-attempt":
        (source / "baseline/results/baseline-full/train-keep__1/result.json").unlink()
    elif change == "duplicate-trial":
        shutil.copytree(
            source / "baseline/results/baseline-full/train-keep__1", source / "baseline/results/baseline-full/duplicate"
        )
    elif change == "selection":
        datasets["train"] = HarborDataset(id="train", tasks=[])
    elif change == "job-name":
        summary["splits"]["train"]["job_name"] = "../outside"
    arguments = dict(
        family=tmp_path / "new",
        baseline_dir=tmp_path / "agent",
        datasets=datasets,
        task_ids=expected["task_ids"],
        profile=RunProfile.model_validate(
            {"schema_version": 1, "tasks": expected["task_ids"], "evaluation_attempts": 3, "evaluation_concurrency": 1}
        ),
        allowed_hosts=[],
        agent_env={},
        expected_trials=counts,
        reused_baseline=summary,
        reuse_metadata=metadata,
    )
    if change != "none":
        with pytest.raises(ValueError, match="subset|job name"):
            await runner._ensure_baseline(**arguments)
        return
    path, selected = await runner._ensure_baseline(**arguments)
    assert selected["reused_from"] == str(source)
    assert (path.parent / "results").resolve() == source / "baseline/results"
    for record in selected["splits"].values():
        assert record["observed_trials"] == 3
        assert record["mean_reward_over_expected"] == pytest.approx(1 / 3)
        assert record["harness_error_count"] == 1
    assert await runner._ensure_baseline(**arguments) == (path, selected)
