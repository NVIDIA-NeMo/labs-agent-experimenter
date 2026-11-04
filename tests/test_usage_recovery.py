# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import hashlib
import json
from pathlib import Path

import pytest

from experiments.token_usage import collect_baseline_usage, collect_usage, restore_usage


@pytest.fixture
def baseline_snapshot(tmp_path: Path) -> tuple[dict, Path]:
    family = tmp_path / "family"
    family.mkdir()
    config = family / "resolved-config.yaml"
    config.write_text("model: recorded\n")
    summary = family / "baseline/summary.json"
    summary.parent.mkdir()
    summary.write_text("{}")
    for folder, task, identity, usage in (
        ("one", "one", "execution-one", {"n_input_tokens": 10, "n_output_tokens": 2, "n_cache_tokens": 3}),
        ("copy-one", "one", "execution-one", {"n_input_tokens": 10, "n_output_tokens": 2, "n_cache_tokens": 3}),
        ("two", "two", "execution-two", None),
    ):
        directory = family / "baseline/results/job" / folder
        directory.mkdir(parents=True)
        (directory / "result.json").write_text(
            json.dumps(
                {
                    "id": identity,
                    "trial_name": f"{task}__trial",
                    "config": {"task": {"path": f"/saved/tasks/{task}"}},
                    "agent_result": usage,
                }
            )
        )
    record = {
        "run": {"model": "recorded"},
        "artifacts": {
            "resolved_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
            "summary_sha256": hashlib.sha256(summary.read_bytes()).hexdigest(),
        },
        "experiment": {"resolved_config": {"task_ids": {"train": ["one", "two"]}}},
        "results": {"splits": {"train": {"observed_trials": 2}}},
    }
    return record, family


def test_baseline_recovery_deduplicates_and_preserves_missing_counts(baseline_snapshot):
    record, family = baseline_snapshot
    ledger = collect_baseline_usage(family, record)
    assert len(ledger["rows"]) == 2
    by_task = {row["task_id"]: row for row in ledger["rows"]}
    assert by_task["one"]["total_tokens"] == 12
    assert by_task["two"]["input_tokens"] is None
    assert by_task["two"]["total_tokens"] is None
    assert all(row["stage"] == "train" and not row["reference"] for row in ledger["rows"])


def test_baseline_recovery_rejects_changed_config(baseline_snapshot):
    record, family = baseline_snapshot
    (family / "resolved-config.yaml").write_text("model: foreign\n")
    with pytest.raises(ValueError, match="Submitted baseline differs"):
        collect_baseline_usage(family, record)


def test_baseline_recovery_rejects_incomplete_exports(baseline_snapshot):
    record, family = baseline_snapshot
    (family / "baseline/results/job/two/result.json").unlink()
    with pytest.raises(ValueError, match="Expected 2 recorded baseline trials"):
        collect_baseline_usage(family, record)


def test_baseline_recovery_rejects_conflicting_execution_identity(baseline_snapshot):
    record, family = baseline_snapshot
    path = family / "baseline/results/job/two/result.json"
    raw = json.loads(path.read_text())
    raw["id"] = "execution-one"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Conflicting baseline execution identity"):
        collect_baseline_usage(family, record)


@pytest.fixture
def historical_snapshot() -> tuple[dict, dict]:
    old = {
        "run": {"id": "submission"},
        "artifacts": {"record_digest": "digest"},
        "optimization": {
            "run_id": "native-run",
            "iteration": "iteration-0001",
            "winner": "seed",
            "baseline": "seed",
            "sources_sha256": {"source.json": "hash"},
            "candidates": [
                {
                    "id": "seed",
                    "round": 0,
                    "evaluations": {"validation": {"score": 0.5, "tasks": [{"trial_id": "trial"}]}},
                }
            ],
        },
        "usage": {
            "version": 1,
            "note": "Historical recorded usage.",
            "rows": [
                {
                    "id": "execution",
                    "trial_id": "trial",
                    "stage": "validation",
                    "reference": False,
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "cache_tokens": 3,
                    "total_tokens": 12,
                }
            ],
        },
    }
    current = copy.deepcopy(old)
    current.pop("usage")
    current["source"] = {"baseline_test_model": "hosted-baseline-model"}
    current["optimization"]["candidates"][0]["evaluations"]["test"] = {
        "tasks": [{"trial_id": "later-test", "input_tokens": 5, "output_tokens": 2, "cache_tokens": 1}]
    }
    return current, old


def test_restore_keeps_historical_counts_and_later_baseline_as_reference(historical_snapshot):
    current, old = historical_snapshot
    before = copy.deepcopy(old)
    ledger = restore_usage(current, old)
    assert ledger["rows"][0] == old["usage"]["rows"][0]
    assert ledger["rows"][1]["reference"] is True
    assert ledger["rows"][1]["model"] == "hosted-baseline-model"
    assert sum(row["total_tokens"] for row in ledger["rows"] if not row["reference"]) == 12
    assert old == before


@pytest.mark.parametrize("field", ["run_id", "sources_sha256"])
def test_restore_rejects_foreign_publication(historical_snapshot, field: str):
    current, old = historical_snapshot
    current["optimization"][field] = "foreign"
    with pytest.raises(ValueError, match="different publication evidence"):
        restore_usage(current, old)


def test_restore_rejects_changed_scores(historical_snapshot):
    current, old = historical_snapshot
    current["optimization"]["candidates"][0]["evaluations"]["validation"]["score"] = 0.75
    with pytest.raises(ValueError, match="different evaluation scores"):
        restore_usage(current, old)


def test_restore_documents_unavailable_local_serving_price(historical_snapshot):
    current, old = historical_snapshot
    model = "openai/deepseek-ai/DeepSeek-V4-Flash-0731"
    current["run"]["model"] = old["run"]["model"] = model
    old["usage"]["rows"][0]["model"] = model
    ledger = restore_usage(current, old)
    assert "hardware cost" in ledger["unpriced_model_reasons"][model]
    assert ledger["rows"][0]["total_tokens"] == 12


@pytest.mark.parametrize("summary_export", ["direct", "openshell"])
def test_control_summary_assigns_split_without_inventing_candidate_generation(tmp_path: Path, summary_export: str):
    iteration = tmp_path / "iterations/iteration-0001"
    live = iteration / "experiment/eval-and-optimize"
    trial = live / "results/control-validation-0001/job/trial"
    trial.mkdir(parents=True)
    (live / "run.json").write_text(json.dumps({"id": "native-run"}))
    (trial / "result.json").write_text(
        json.dumps(
            {
                "id": "execution",
                "trial_name": "trial",
                "agent_result": {"n_input_tokens": 10, "n_output_tokens": 2},
            }
        )
    )
    summary_parent = live.parent if summary_export == "direct" else live.parent / "openshell-live"
    summaries = summary_parent / "coding-agent-evaluations"
    summaries.mkdir(parents=True)
    (summaries / "0001-validation.json").write_text(json.dumps({"trials": [{"id": "trial"}]}))
    record = {
        "run": {"model": "aut"},
        "optimization": {
            "run_id": "native-run",
            "kind": "coding-agent-control",
            "baseline": "seed",
            "winner": "selected",
            "candidates": [],
        },
    }
    ledger = collect_usage(tmp_path, iteration, record)
    row = ledger["rows"][0]
    assert row["stage"] == "validation"
    assert row["total_tokens"] == 12
    assert row["candidate"] is None
    assert row["generation"] is None
