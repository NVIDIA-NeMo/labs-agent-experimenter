# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from experiments.backfill_interrupted_codex import collect_interrupted_usage, digest


@pytest.fixture
def interrupted_snapshot(tmp_path: Path) -> tuple[dict, Path, Path]:
    family = tmp_path / "benchmark/profile/baseline"
    live = family / "iterations/iteration-0001/experiment/openshell-live"
    summaries = live / "coding-agent-evaluations"
    summaries.mkdir(parents=True)
    selected = "agent-1-invocation-0002"
    holdout = tmp_path / "evaluations" / selected / "test"
    holdout.mkdir(parents=True)
    config = family / "resolved-config.yaml"
    config.write_text("model: recorded-model\n")
    for invocation in (1, 2, 3):
        relative = f"results/evaluation-{invocation}/trial-{invocation}"
        trial_dir = live / "eval-and-optimize" / relative
        trial_dir.mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"execution-{invocation}",
                    "trial_name": f"trial-{invocation}",
                    "agent_result": {"n_input_tokens": 100, "n_output_tokens": 10, "n_cache_tokens": 20},
                }
            )
        )
        (summaries / f"{invocation:04d}-validation.json").write_text(
            json.dumps(
                {
                    "trials": [
                        {
                            "id": f"trial-{invocation}",
                            "task_id": "task-1",
                            "resources": {
                                "trial_dir": {"uri": f"file:///workspace/experimenter/run/eval-and-optimize/{relative}"}
                            },
                        }
                    ]
                }
            )
        )
    (holdout / "summary.json").write_text("{}")
    test_dir = holdout / "results/job/test-trial"
    test_dir.mkdir(parents=True)
    (test_dir / "result.json").write_text(
        json.dumps(
            {
                "id": "test-execution",
                "trial_name": "test-trial",
                "agent_result": {"n_input_tokens": 50, "n_output_tokens": 5, "n_cache_tokens": 0},
            }
        )
    )
    codex_dir = live / "coding-agent"
    codex_dir.mkdir()
    event = {
        "method": "thread/tokenUsage/updated",
        "params": {
            "threadId": "thread-1",
            "tokenUsage": {"total": {"inputTokens": 200, "outputTokens": 15, "cachedInputTokens": 50}},
        },
    }
    (codex_dir / "codex.jsonl").write_text((json.dumps(event) + "\n") * 2)
    record = {
        "run": {"id": "published-run", "model": "recorded-model"},
        "artifacts": {
            "resolved_config_sha256": digest(config),
            "baseline_validation_sha256": digest(summaries / "0001-validation.json"),
            "candidate_validation_sha256": digest(summaries / "0002-validation.json"),
            "candidate_test_summary_sha256": digest(holdout / "summary.json"),
        },
        "optimization": {
            "kind": "coding-agent-control",
            "winner": None,
            "iteration": "iteration-0001",
            "baseline": "agent-0",
            "holdout_selection": {"candidate": selected},
            "models": {"smart": "codex-model"},
            "candidates": [
                {"id": "agent-0", "evaluations": {"validation": {"tasks": [{"id": "task-1"}]}}},
                {"id": selected, "evaluations": {"test": {"expected_trials": 1}}},
            ],
        },
    }
    return record, family, live


def test_excludes_later_evaluations_and_counts_cumulative_codex_once(interrupted_snapshot):
    record, family, _ = interrupted_snapshot
    ledger = collect_interrupted_usage(record, family, 2)
    assert [row.get("trial_id") for row in ledger["rows"]] == ["trial-1", "trial-2", "test-trial", None]
    assert sum(row["total_tokens"] for row in ledger["rows"]) == 490
    assert ledger["rows"][-1]["generation"] is None
    assert ledger["coverage"] == "partial"
    assert all("0003-validation.json" not in path for path in ledger["sources_sha256"])


def test_rejects_changed_publication_sources(interrupted_snapshot):
    record, family, _ = interrupted_snapshot
    (family / "resolved-config.yaml").write_text("model: different-model\n")
    with pytest.raises(ValueError, match="Submitted snapshot differs"):
        collect_interrupted_usage(record, family, 2)


def test_rejects_missing_holdout_trials(interrupted_snapshot):
    record, family, _ = interrupted_snapshot
    record["optimization"]["candidates"][1]["evaluations"]["test"]["expected_trials"] = 2
    with pytest.raises(ValueError, match="Expected 2 held-out trials, found 1"):
        collect_interrupted_usage(record, family, 2)


def test_rejects_trial_artifact_path_traversal(interrupted_snapshot):
    record, family, live = interrupted_snapshot
    summary_path = live / "coding-agent-evaluations/0002-validation.json"
    summary = json.loads(summary_path.read_text())
    summary["trials"][0]["resources"]["trial_dir"]["uri"] = (
        "file:///workspace/experimenter/run/eval-and-optimize/../../outside"
    )
    summary_path.write_text(json.dumps(summary))
    record["artifacts"]["candidate_validation_sha256"] = digest(summary_path)
    with pytest.raises(ValueError, match="escaped its evaluation directory"):
        collect_interrupted_usage(record, family, 2)
