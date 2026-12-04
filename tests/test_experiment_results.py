# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import copy
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchmarks import results as experiment_results
from benchmarks.runner import summarize_evaluation
from experimenter.entities import Candidate, EvaluationResult, ExperimentRun, Proposal, ResourceRef, RewardRecord
from experimenter.experimenter.experimenter_backend import LocalExperimenterBackend


def _evaluation_payload(task_id: str, rewards: list[float | None], metric: str = "reward") -> dict[str, Any]:
    """Create a current evaluation payload with explicit per-trial outcomes."""
    return RewardRecord.model_validate(
        {
            "metrics": {metric: sum(reward or 0 for reward in rewards) / len(rewards)},
            "trials": [
                {
                    "id": f"{task_id}-{index}",
                    "task_id": task_id,
                    "attempt": index,
                    "status": "failed" if reward is None else "completed",
                    "error": {"type": "test-error"} if reward is None else None,
                    "metrics": {} if reward is None else {metric: {"name": metric, "value": reward}},
                }
                for index, reward in enumerate(rewards)
            ],
        }
    ).model_dump(mode="json")


@pytest.mark.parametrize("metric", ["reward", "accuracy", "progress"], ids=["reward", "accuracy", "progress"])
def test_evaluation_contract_is_shared_by_candidates_and_runner_summaries(metric: str) -> None:
    payload = _evaluation_payload("task", [1.0, 0.5, None], metric)
    summary = {
        "evaluation": payload,
        "aggregate_metrics": payload["metrics"],
        "expected_trials": 3,
        "observed_trials": 3,
        "harness_error_count": 1,
    }
    candidate = experiment_results._candidate_evaluation(payload, metric=metric)
    recorded = experiment_results._summary_evaluation(summary, metric=metric)

    assert candidate.keys() == recorded.keys()
    for field in (
        "tasks",
        "error_count",
        "observed_trials",
        "total_trials",
        "metric",
        "score_including_errors",
        "score_excluding_errors",
    ):
        assert candidate[field] == recorded[field]
    assert candidate["expected_trials"] is None
    assert recorded["expected_trials"] == 3
    assert recorded["score_excluding_errors"] == 0.75
    assert all("source_result_sha256" in trial for trial in recorded["tasks"])


@pytest.mark.parametrize("metric", ["progress", "accuracy"])
def test_failed_partial_credit_is_retained_in_nonreward_exports(metric: str) -> None:
    payload = _evaluation_payload("task", [0.5, 0.25, None], metric)
    payload["trials"][1].update(status="failed", error={"type": "RuntimeError"})
    original = copy.deepcopy(payload)
    summary = {
        "evaluation": payload,
        "aggregate_metrics": payload["metrics"],
        "expected_trials": 3,
        "observed_trials": 3,
        "harness_error_count": 2,
    }
    for evaluation in (
        experiment_results._candidate_evaluation(payload, metric=metric),
        experiment_results._summary_evaluation(summary, metric=metric),
    ):
        assert evaluation["score"] == 0.25
        assert evaluation["score_including_errors"] == 0.25
        assert evaluation["score_excluding_errors"] == 0.5
        assert evaluation["error_count"] == 2
        assert evaluation["tasks"][1]["status"] == "failed"
        assert evaluation["tasks"][1]["outcome"] == "errored"
        assert evaluation["tasks"][1]["reward"] == 0.25
        assert evaluation["aggregation"] == "mean over all recorded trials; measured error metrics retained"
    assert payload == original


def test_binary_reward_export_keeps_existing_error_policy() -> None:
    payload = _evaluation_payload("task", [1.0, 1.0, None])
    payload["trials"][1].update(status="failed", error={"type": "RuntimeError"})
    evaluation = experiment_results._candidate_evaluation(payload)
    assert evaluation["score_including_errors"] == pytest.approx(1 / 3)
    assert evaluation["score_excluding_errors"] == 1.0
    assert evaluation["error_count"] == 2


def test_recorded_custom_score_and_error_diagnostics_have_separate_contracts() -> None:
    payload = _evaluation_payload("task", [1.0, 0.5, None], "progress")
    payload["metrics"]["progress"] = 0.75
    candidate = experiment_results._candidate_evaluation(payload, metric="progress")
    summary = experiment_results._summary_evaluation(
        {"evaluation": payload, "aggregate_metrics": payload["metrics"]}, metric="progress"
    )
    for evaluation in (candidate, summary):
        assert evaluation["score"] == 0.75
        assert evaluation["score_including_errors"] == 0.5
        assert evaluation["score_excluding_errors"] == 0.75
        assert evaluation["aggregation"] == "recorded aggregate"


@pytest.mark.parametrize("payload", [None, [], "summary-only"], ids=["absent", "list", "text"])
def test_summary_evaluation_requires_current_payload(payload: object) -> None:
    with pytest.raises(experiment_results.ResultError, match="Evaluation payload is required"):
        experiment_results._summary_evaluation({"evaluation": payload})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("observed_trials", 3, id="trial-count-mismatch"),
        pytest.param("harness_error_count", 0, id="error-count-mismatch"),
    ],
)
def test_summary_evaluation_rejects_inconsistent_counts(field: str, value: int) -> None:
    summary = {"evaluation": _evaluation_payload("task", [1.0, None]), "observed_trials": 2, "harness_error_count": 1}
    summary[field] = value
    with pytest.raises(experiment_results.ResultError, match=field):
        experiment_results._summary_evaluation(summary)


@pytest.mark.parametrize(
    "reference", ["file", "run-relative", "sandbox-file"], ids=["local-file", "run-root", "downloaded-sandbox"]
)
def test_trial_evidence_is_uniform_for_local_and_run_references(tmp_path: Path, reference: str) -> None:
    path = tmp_path / "results/trial/result.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "started_at": "2026-11-03T00:00:00+00:00",
                "finished_at": "2026-11-03T00:00:10+00:00",
                "agent_result": {"n_input_tokens": 123, "n_output_tokens": 45},
            }
        )
    )
    payload = _evaluation_payload("task", [1.0])
    references = {
        "file": path.as_uri(),
        "run-relative": "/eval-and-optimize/results/trial/result.json",
        "sandbox-file": "file:///workspace/experimenter/run/eval-and-optimize/results/trial/result.json",
    }
    payload["trials"][0]["resources"] = {"result": {"uri": references[reference]}}

    evaluation = experiment_results._candidate_evaluation(payload, tmp_path)

    task = evaluation["tasks"][0]
    assert task["seconds"] == 10.0
    assert (task["input_tokens"], task["output_tokens"]) == (123, 45)
    assert task["source_result_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("uri", [None, 0, False, [], {}], ids=["null", "integer", "boolean", "list", "mapping"])
def test_trial_reference_rejects_non_string_uri(tmp_path: Path, uri: object) -> None:
    payload = _evaluation_payload("task", [1.0])
    payload["trials"][0]["resources"] = {"result": {"uri": uri}}
    with pytest.raises(experiment_results.ResultError, match="Trial 'task-0' result URI must be a string"):
        experiment_results._summary_evaluation({"evaluation": payload})


def test_relocated_sandbox_reference_stays_inside_downloaded_run(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-result.json"
    outside.write_text("{}")
    trial = {"resources": {"result": {"uri": "file:///workspace/run/eval-and-optimize/../outside-result.json"}}}
    assert experiment_results._trial_result_path(trial, tmp_path) is None


def test_local_file_reference_takes_priority_over_relocated_copy(tmp_path: Path) -> None:
    local = tmp_path / "original/eval-and-optimize/results/result.json"
    local.parent.mkdir(parents=True)
    local.write_text("{}")
    downloaded = tmp_path / "downloaded"
    trial = {"resources": {"result": {"uri": local.as_uri()}}}
    assert experiment_results._trial_result_path(trial, downloaded) == local


@pytest.mark.parametrize(
    ("primary", "expected", "score", "aggregation"),
    [
        pytest.param(
            {"id": "mean_reward_over_expected", "value": 0.8},
            10,
            0.8,
            "mean over expected trials",
            id="incomplete-expected-trial-mean",
        ),
        pytest.param({"id": "custom", "value": 0.8}, 10, 0.8, "recorded aggregate", id="custom-summary-score"),
        pytest.param(
            {}, 10, 1.0, "mean over all recorded trials; errored trials count as zero", id="observed-trial-mean"
        ),
    ],
)
def test_summary_aggregation_describes_final_score(
    primary: dict[str, Any], expected: int, score: float, aggregation: str
) -> None:
    summary = {
        "evaluation": _evaluation_payload("task", [1.0] * 8),
        "aggregate_metrics": {"reward": score},
        "primary_metric": primary,
        "expected_trials": expected,
        "observed_trials": 8,
        "harness_error_count": 0,
    }
    evaluation = experiment_results._summary_evaluation(summary)
    assert evaluation["score"] == score
    assert evaluation["aggregation"] == aggregation
    assert evaluation["score_including_errors"] == 1.0
    assert evaluation["score_excluding_errors"] == 1.0


@pytest.mark.parametrize(
    "uri",
    ["", "https://remote/result.json", "/eval-and-optimize/../outside.json"],
    ids=["unavailable", "remote", "outside-run-root"],
)
def test_trial_reference_is_unavailable_without_a_local_result(tmp_path: Path, uri: str) -> None:
    assert experiment_results._trial_result_path({"resources": {"result": {"uri": uri}}}, tmp_path) is None


def test_trial_metadata_is_retained_without_a_local_result() -> None:
    payload = _evaluation_payload("task", [1.0])
    payload["trials"][0]["metadata"] = {"n_input_tokens": 5, "n_output_tokens": 2}
    task = experiment_results._candidate_evaluation(payload)["tasks"][0]
    assert (task["input_tokens"], task["output_tokens"]) == (5, 2)
    assert task["seconds"] is None
    assert task["source_result_sha256"] is None


@pytest.mark.parametrize(
    ("rewards", "expected_mean", "expected_variance"),
    [
        pytest.param([0.2, 0.4, 0.6], 0.4, 0.04, id="three-different-attempts"),
        pytest.param([0.5, 0.5], 0.5, 0.0, id="identical-attempts"),
        pytest.param([0.0, 1.0], 0.5, 0.5, id="two-attempts-use-sample-variance"),
    ],
)
def test_attempt_statistics(rewards: list[float], expected_mean: float, expected_variance: float) -> None:
    evaluation = {"tasks": [{"id": "x", "attempt": index, "reward": reward} for index, reward in enumerate(rewards)]}
    stats = experiment_results._attempt_statistics(evaluation, ["x"])
    assert stats == pytest.approx(
        {"n": len(rewards), "mean": expected_mean, "variance": expected_variance, "sd": expected_variance**0.5}
    )


@pytest.mark.parametrize(
    "evaluation",
    [
        pytest.param({}, id="no-task-evidence"),
        pytest.param({"tasks": [{"id": "x", "reward": 1}]}, id="attempt-identities-absent"),
        pytest.param({"tasks": [{"id": "x", "attempt": 1, "reward": 1}]}, id="single-attempt"),
        pytest.param({"tasks": [{"id": "x", "attempt": 1, "reward": 1}] * 2}, id="duplicate-task"),
        pytest.param({"tasks": [{"id": "x", "attempt": 1, "outcome": "missing"}]}, id="missing-outcome"),
        pytest.param({"tasks": [{"id": "x", "attempt": 1, "outcome": "errored"}]}, id="unknown-error-policy"),
        pytest.param({"tasks": [{"id": "x", "attempt": 1, "reward": None}]}, id="unscored-task"),
        pytest.param({"tasks": [{"id": "x", "attempt": 1, "reward": float("nan")}]}, id="nonfinite-reward"),
        pytest.param({"tasks": [{"id": "x", "attempt": 1, "reward": True}]}, id="boolean-reward"),
        pytest.param({"tasks": [{"id": "x", "attempt": 1, "reward": 1}], "expected_trials": 2}, id="missing-trial"),
        pytest.param(
            {"tasks": [{"id": "x", "attempt": 1, "reward": 1}, {"id": "y", "attempt": 2, "reward": 1}]},
            id="different-task-manifests",
        ),
    ],
)
def test_attempt_statistics_unavailable(evaluation: dict[str, Any]) -> None:
    assert experiment_results._attempt_statistics(evaluation, ["x"]) is None


def test_attempt_statistics_requires_manifest_and_preserves_error_policy() -> None:
    evaluation = {
        "tasks": [
            {"id": "x", "attempt": 1, "reward": 1, "outcome": "errored"},
            {"id": "x", "attempt": 2, "reward": 1},
        ],
        "aggregation": "mean over all recorded trials; errored trials count as zero",
    }
    assert experiment_results._attempt_statistics(evaluation, []) is None
    original = copy.deepcopy(evaluation)
    assert experiment_results._attempt_statistics(evaluation, ["x"]) == pytest.approx(
        {"n": 2, "mean": 0.5, "variance": 0.5, "sd": 0.5**0.5}
    )
    assert evaluation == original


def repeat_evaluation() -> dict[str, Any]:
    return {
        "expected_trials": 4,
        "primary_metric": {"adapter": "default_reward_v1", "id": "mean_reward_over_expected", "value": 0.5},
        "tasks": [
            {"id": task, "trial_id": f"{task}-{index}", "reward": reward, "outcome": "scored"}
            for task, rewards in (("x", [0.2, 0.4]), ("y", [0.6, 0.8]))
            for index, reward in enumerate(rewards)
        ],
    }


def test_task_repeat_statistics_estimates_variance_of_a_complete_run() -> None:
    evaluation = repeat_evaluation()
    original = copy.deepcopy(evaluation)
    stats = experiment_results._task_repeat_statistics(evaluation, ["x", "y"])
    assert stats == pytest.approx(
        {"n": 2, "mean": 0.5, "variance": 0.01, "sd": 0.1, "method": "independent-task-repeats"}
    )
    assert evaluation == original
    evaluation["tasks"][0].update(outcome="errored", reward=None)
    evaluation["primary_metric"]["value"] = 0.45
    assert experiment_results._task_repeat_statistics(evaluation, ["x", "y"]) is not None


@pytest.mark.parametrize(
    "aggregation",
    [
        pytest.param("mean over expected trials", id="summary-reward"),
        pytest.param("mean over all recorded trials; errored trials count as zero", id="candidate-reward"),
    ],
)
@pytest.mark.parametrize("metric", ["reward", "accuracy"], ids=["default-reward", "custom-objective"])
def test_optimization_task_repeats_are_included_by_default(tmp_path: Path, aggregation: str, metric: str) -> None:
    evaluation = repeat_evaluation()
    evaluation.pop("primary_metric")
    evaluation["total_trials"] = evaluation.pop("expected_trials")
    evaluation.update(score=0.5, metric=metric, aggregation=aggregation)
    record = {
        "run": {"id": "optimization-repeats"},
        "subbenchmark": {"task_ids": {"test": ["x", "y"]}},
        "optimization": {
            "baseline": "base",
            "winner": "winner",
            "candidates": [{"id": "base", "evaluations": {"test": copy.deepcopy(evaluation)}}],
            "baseline_evaluations": {"test": copy.deepcopy(evaluation)},
            "selected_evaluations": {"test": copy.deepcopy(evaluation)},
        },
    }

    experiment_results._attach_attempt_statistics([record], tmp_path)

    compact = experiment_results._dashboard_summary(record)["optimization"]
    evaluations = [
        compact["candidates"][0]["evaluations"]["test"],
        compact["baseline_evaluations"]["test"],
        compact["selected_evaluations"]["test"],
    ]
    for result in evaluations:
        assert result["score"] == 0.5
        assert result["task_repeat_statistics"] == pytest.approx(
            {"n": 2, "mean": 0.5, "variance": 0.01, "sd": 0.1, "method": "independent-task-repeats"}
        )


@pytest.mark.parametrize(
    ("path", "value"),
    [
        pytest.param(("tasks",), [], id="no-trials"),
        pytest.param(("expected_trials",), 5, id="missing-trial"),
        pytest.param(("primary_metric", "adapter"), "custom", id="custom-metric"),
        pytest.param(("primary_metric", "id"), "accuracy", id="different-score"),
        pytest.param(("primary_metric", "value"), None, id="unknown-mean"),
        pytest.param(("primary_metric", "value"), 0.9, id="mean-mismatch"),
        pytest.param(("tasks", 0, "id"), "unknown", id="unknown-task"),
        pytest.param(("tasks", 0, "trial_id"), None, id="missing-execution-identity"),
        pytest.param(("tasks", 0, "trial_id"), "x-1", id="duplicate-trial"),
        pytest.param(("tasks", 0, "outcome"), "missing", id="missing-outcome"),
        pytest.param(("tasks", 0, "reward"), True, id="boolean-reward"),
        pytest.param(("tasks", 0, "reward"), float("nan"), id="nonfinite-reward"),
    ],
)
def test_task_repeat_statistics_requires_complete_comparable_evidence(path: tuple[Any, ...], value: Any) -> None:
    evaluation = repeat_evaluation()
    target = evaluation
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    assert experiment_results._task_repeat_statistics(evaluation, ["x", "y"]) is None


@pytest.mark.parametrize("manifest", [[], ["x", "x"], ["x", "y", "missing"]], ids=["empty", "duplicate", "unmeasured"])
def test_task_repeat_statistics_requires_a_complete_manifest(manifest: list[str]) -> None:
    assert experiment_results._task_repeat_statistics(repeat_evaluation(), manifest) is None


def test_task_repeat_statistics_requires_multiple_repeats_of_every_task() -> None:
    evaluation = repeat_evaluation()
    evaluation["tasks"] = evaluation["tasks"][::2]
    evaluation["expected_trials"] = 2
    assert experiment_results._task_repeat_statistics(evaluation, ["x", "y"]) is None


def test_published_cve_rewards_supply_variance_without_changing_means(tmp_path: Path) -> None:
    directory = Path(__file__).parents[1] / "experiments/results/cve-analysis"
    record = json.loads(next(directory.glob("*c8be36dc/result.json")).read_text())
    record["subbenchmark"] = experiment_results._subbenchmark(record["experiment"]["resolved_config"])
    original = copy.deepcopy(record)
    experiment_results._attach_attempt_statistics([record], tmp_path)
    assert sum(len(value["tasks"]) for value in record["results"]["splits"].values()) == 255
    for split, evaluation in record["results"]["splits"].items():
        stats = evaluation.pop("task_repeat_statistics")
        assert stats["mean"] == evaluation["primary_metric"]["value"]
        assert stats["n"] == 3
        assert len(evaluation["tasks"]) == evaluation["expected_trials"]
        assert all(task["attempt"] is None and len(task["source_result_sha256"]) == 64 for task in evaluation["tasks"])
        assert {task["id"] for task in evaluation["tasks"]} == set(record["subbenchmark"]["task_ids"][split])
        evaluation["task_repeat_statistics"] = stats
    assert record["results"]["splits"]["test"]["task_repeat_statistics"]["variance"] == pytest.approx(1 / 864)
    compact = experiment_results._dashboard_summary(record)
    assert compact["results"]["splits"]["test"]["task_repeat_statistics"]["sd"] == pytest.approx((1 / 864) ** 0.5)
    for evaluation in record["results"]["splits"].values():
        evaluation.pop("task_repeat_statistics")
    assert record == original


def test_baseline_summary_records_the_same_candidate_evaluation(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    family = root / "digbench/digbench-nooa-lightning/digbench-nooa"
    index = json.loads((root / "index.json").read_text())
    index["pairings"][0]["benchmark"] = "demo@1.0"
    (root / "index.json").write_text(json.dumps(index))
    config = yaml.safe_load((family / "resolved-config.yaml").read_text())
    config["benchmark"]["id"] = "demo"
    config["profile"]["evaluation_attempts"] = 3
    (family / "resolved-config.yaml").write_text(yaml.safe_dump(config))
    result = EvaluationResult.model_validate(
        {
            "id": "baseline",
            "aggregate_metrics": {"reward": 2 / 3},
            "trials": [
                {
                    "id": f"trial-{attempt}",
                    "task_id": "digbench__p-3",
                    "attempt": attempt,
                    "status": "completed" if attempt < 2 else "failed",
                    "metrics": {"reward": {"name": "reward", "value": 1.0}} if attempt < 2 else {},
                }
                for attempt in range(3)
            ],
        }
    )
    summary = summarize_evaluation(result, task_count=1, attempts=3)
    reward = RewardRecord.model_validate(summary["evaluation"])
    assert list(reward.trials) == list(result.trials)
    assert reward.metrics == result.aggregate_metrics
    (family / "baseline/summary.json").write_text(
        json.dumps({"schema_version": 1, "joint": summary, "splits": {"test": summary}})
    )
    shutil.rmtree(family / "baseline/results")
    destination = tmp_path / "records"
    path = experiment_results.record_artifact_root(root, results_dir=destination)[0]
    record = json.loads(path.read_text())
    evaluation = record["results"]["splits"]["test"]
    optimizer_evaluation = experiment_results._candidate_evaluation(reward.model_dump(mode="json"))
    assert evaluation["tasks"] == optimizer_evaluation["tasks"]
    assert evaluation["score"] == pytest.approx(2 / 3)
    assert evaluation["score_excluding_errors"] == 1.0
    assert evaluation["error_count"] == 1
    assert evaluation["aggregation"] == "mean over expected trials"
    assert evaluation["tasks"][2]["outcome"] == "errored"
    assert experiment_results.record_artifact_root(root, results_dir=destination) == [path]
    assert json.loads(path.read_text()) == record
    incomplete_export = copy.deepcopy(record)
    incomplete_export["results"]["splits"]["test"].pop("score")
    incomplete_export["results"]["splits"]["test"].pop("tasks")
    path.write_text(json.dumps(incomplete_export))
    assert experiment_results.record_artifact_root(root, results_dir=destination) == [path]
    refreshed = json.loads(path.read_text())
    assert refreshed["run"]["id"] == record["run"]["id"]
    assert refreshed["results"]["splits"]["test"] == evaluation
    loaded = experiment_results.load_results(destination)[0]
    experiment_results._attach_attempt_statistics([loaded], destination)
    assert loaded["results"]["splits"]["test"]["attempt_statistics"]["variance"] == pytest.approx(1 / 3)
    compact = experiment_results._dashboard_summary(loaded)["results"]["splits"]["test"]
    assert compact["score"] == evaluation["score"]
    assert compact["task_coverage"] == {"total": 3, "scored": 2}
    assert "tasks" not in compact


def test_summary_evaluation_preserves_the_published_score() -> None:
    summary = {
        "primary_metric": {"id": "mean_reward_over_expected", "value": None},
        "aggregate_metrics": {"reward": 0.8},
        "evaluation": {"metrics": {"reward": 0.8}, "trials": []},
    }
    evaluation = experiment_results._summary_evaluation(summary)
    assert evaluation["score"] is None
    assert evaluation["score_including_errors"] is None


def test_record_rejects_a_baseline_without_evaluation_payload(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    path = next(root.rglob("baseline/summary.json"))
    summary = json.loads(path.read_text())
    summary["splits"]["test"].pop("evaluation")
    path.write_text(json.dumps(summary))
    with pytest.raises(experiment_results.ResultError, match="Evaluation payload is required"):
        experiment_results.record_artifact_root(root, results_dir=tmp_path / "records")


def test_digbench_baseline_records_weighted_levels_score(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    family = root / "digbench/digbench-nooa-lightning/digbench-nooa"
    baseline = family / "baseline"
    result = EvaluationResult.model_validate(
        {
            "id": "baseline",
            "aggregate_metrics": {"reward": 1.0},
            "trials": [
                {
                    "id": f"trial-{attempt + 1}",
                    "task_id": "digbench__p-3",
                    "attempt": attempt,
                    "status": "completed",
                    "metrics": {"reward": {"name": "reward", "value": 1.0}},
                }
                for attempt in range(3)
            ],
        }
    )
    summary = summarize_evaluation(result, task_count=1, attempts=3)
    (baseline / "summary.json").write_text(
        json.dumps({"schema_version": 1, "joint": summary, "splits": {"test": summary}})
    )
    for path in (baseline / "results/baseline-full").glob("*/result.json"):
        path.write_text(json.dumps({"config": {"task": {"path": "/datasets/digbench__p-3"}}}))
    destination = tmp_path / "records"
    path = experiment_results.record_artifact_root(root, results_dir=destination)[0]
    record = json.loads(path.read_text())
    evaluation = record["results"]["splits"]["test"]
    assert evaluation["primary_metric"]["measured_trials"] == 3
    assert evaluation["score"] == pytest.approx(1 / 3)
    assert evaluation["score_including_errors"] == evaluation["primary_metric"]["value"]
    assert evaluation["score_excluding_errors"] is None
    assert evaluation["metric"] == "Levels solved"
    assert evaluation["aggregation"] == "total solved levels / total available levels"
    assert len(evaluation["tasks"]) == 3
    record = experiment_results.load_results(destination)[0]
    evaluation = record["results"]["splits"]["test"]
    experiment_results._attach_attempt_statistics([record], destination)
    assert "attempt_statistics" not in evaluation
    assert "task_repeat_statistics" not in evaluation
    compact = experiment_results._dashboard_summary(record)["results"]["splits"]["test"]
    assert compact["score"] == evaluation["score"]
    assert compact["metric"] == "Levels solved"
    assert experiment_results.record_artifact_root(root, results_dir=destination) == [path]


def test_dashboard_repeat_statistics_use_verified_evidence(tmp_path: Path) -> None:
    path = next((Path(__file__).parents[1] / "experiments/results/dabstep").glob("*fc9b95f9/result.json"))
    record = json.loads(path.read_text())
    original = copy.deepcopy(record)
    experiment_results._attach_attempt_statistics([record], path.parents[2])
    repeats = record["repeat_evaluations"]["test"]
    assert repeats["baseline"] == pytest.approx(
        {"n": 3, "mean": 0.5186125211505922, "variance": 0.0010328360260077117, "sd": 0.032137766350630405}
    )
    assert repeats["winner"] == pytest.approx(
        {"n": 3, "mean": 0.8257191201353637, "variance": 8.589072981353174e-6, "sd": 0.0029307120263432867}
    )
    assert (
        record["optimization"]["candidates"][0]["evaluations"]["test"]["score"]
        == original["optimization"]["candidates"][0]["evaluations"]["test"]["score"]
    )
    assert json.loads(path.read_text()) == original
    summary = experiment_results._dashboard_summary(record)
    assert summary["repeat_evaluations"] == record["repeat_evaluations"]
    assert "attempt_statistics" not in summary["optimization"]["candidates"][0]["evaluations"]["test"]
    experiment_results._exclude_dashboard_splits([record], [{"benchmark": "dabstep", "split": "test"}])
    assert record["repeat_evaluations"] == {}

    # Hash verification happens before consuming repeat evidence.
    with pytest.raises(experiment_results.ResultError, match="hash mismatch"):
        experiment_results._attach_attempt_statistics([copy.deepcopy(original)], tmp_path)
    destination = (
        experiment_results._result_path(
            tmp_path, original["run"]["benchmark"], original["run"]["profile"], original["run"]["id"]
        ).parent
        / "verified-test-repeats.json"
    )
    destination.parent.mkdir(parents=True)
    destination.write_text("{}")
    with pytest.raises(experiment_results.ResultError, match="hash mismatch"):
        experiment_results._attach_attempt_statistics([copy.deepcopy(original)], tmp_path)
    for case in ("wrong-scope", "noncomparable"):
        evidence = json.loads((path.parent / "verified-test-repeats.json").read_text())
        if case == "wrong-scope":
            evidence["split"] = "validation"
        else:
            evidence["baseline"]["repetitions"][0]["trials"].pop()
        destination.write_text(json.dumps(evidence))
        invalid = copy.deepcopy(original)
        invalid["artifacts"]["additive_evidence_sha256"][destination.name] = hashlib.sha256(
            destination.read_bytes()
        ).hexdigest()
        with pytest.raises(experiment_results.ResultError, match="scope mismatch|noncomparable"):
            experiment_results._attach_attempt_statistics([invalid], tmp_path)


def test_dashboard_native_attempt_statistics_survive_compaction(tmp_path: Path) -> None:
    evaluation = {"score": 0.5, "tasks": [{"id": "x", "attempt": i, "reward": i} for i in (0, 1)]}
    record = {
        "run": {"id": "native"},
        "subbenchmark": {"task_ids": {"test": ["x"]}},
        "optimization": {
            "baseline": "base",
            "winner": "winner",
            "candidates": [{"id": "base", "evaluations": {"test": evaluation}}],
            "selected_evaluations": {"test": copy.deepcopy(evaluation)},
            "baseline_evaluations": {"test": copy.deepcopy(evaluation)},
        },
    }
    experiment_results._attach_attempt_statistics([record], tmp_path)
    stats = evaluation["attempt_statistics"]
    assert stats == pytest.approx({"n": 2, "mean": 0.5, "variance": 0.5, "sd": 0.5**0.5})
    summary = experiment_results._dashboard_summary(record)
    assert summary["optimization"]["candidates"][0]["evaluations"]["test"]["attempt_statistics"] == stats
    for role in ("selected_evaluations", "baseline_evaluations"):
        assert summary["optimization"][role]["test"]["attempt_statistics"] == stats


def baseline_repetition_record(identifier: str, score: float) -> dict[str, Any]:
    return {
        "run": {"id": identifier, "status": "completed", "benchmark": "demo@1", "baseline": "nooa@1", "model": "model"},
        "source": {"baseline_commit": "baseline", "registry_commit": "registry", "experimenter_commit": "runner"},
        "subbenchmark": {"id": "suite", "task_ids": {"test": ["x"]}},
        "experiment": {
            "resolved_config": {"profile": {"evaluation_attempts": 1}, "environment": {"reasoning": "high"}}
        },
        "artifacts": {"summary_sha256": identifier},
        "results": {
            "splits": {
                "test": {
                    "expected_trials": 1,
                    "observed_trials": 1,
                    "primary_metric": {"id": "reward", "value": score, "inputs_digest": identifier},
                }
            }
        },
    }


def test_baseline_repetitions_preserve_latest_scores_and_deduplicate_evidence() -> None:
    first, second = baseline_repetition_record("first", 0.2), baseline_repetition_record("second", 0.4)
    duplicate = copy.deepcopy(first)
    duplicate["run"]["id"] = "duplicate"
    second["experiment"]["resolved_config"].update(
        {"fingerprint": "other", "workspace": "other", "repeat_evaluation": {"repeat": 2}}
    )
    original = copy.deepcopy([first, second, duplicate])
    summaries = experiment_results._baseline_repetitions(
        [first, second, duplicate], [{"baseline": ["first", "second", "duplicate"]}]
    )
    assert len(summaries) == 1
    assert summaries[0]["stats"] == pytest.approx({"n": 2, "mean": 0.3, "variance": 0.02, "sd": 0.02**0.5})
    assert summaries[0]["runs"] == ["duplicate", "second"]
    assert [first, second, duplicate] == original
    del first["results"]["splits"]["test"]["primary_metric"]["inputs_digest"]
    assert (
        experiment_results._baseline_repetitions([first, second], [{"baseline": ["first", "second"]}])[0]["stats"]["n"]
        == 2
    )


@pytest.mark.parametrize(
    ("path", "value"),
    [
        pytest.param(("run", "status"), "partial", id="unfinished-run"),
        pytest.param(("optimization",), {"kind": "experimenter"}, id="optimization-run"),
        pytest.param(("run", "model"), "different-model", id="different-model"),
        pytest.param(("run", "baseline"), "different-baseline", id="different-agent"),
        pytest.param(("source", "baseline_commit"), "different", id="different-source-revision"),
        pytest.param(("source", "registry_commit"), "different", id="different-registry"),
        pytest.param(("source", "experimenter_commit"), "different", id="different-runner"),
        pytest.param(("source", "baseline_commit"), None, id="unknown-source-revision"),
        pytest.param(
            ("experiment", "resolved_config", "environment", "reasoning"), "low", id="different-generation-settings"
        ),
        pytest.param(
            ("experiment", "resolved_config", "repeat_evaluation"),
            {"contract_sha256": "different"},
            id="different-repeat-contract",
        ),
        pytest.param(("results", "splits", "test", "observed_trials"), 0, id="missing-trials"),
        pytest.param(("results", "splits", "test", "expected_trials"), 2, id="different-task-coverage"),
        pytest.param(("results", "splits", "test", "primary_metric", "value"), None, id="missing-score"),
        pytest.param(("results", "splits", "test", "primary_metric", "value"), float("nan"), id="nonfinite-score"),
        pytest.param(("subbenchmark", "task_ids", "test"), [], id="missing-manifest"),
    ],
)
def test_baseline_repetitions_require_matching_complete_runs(path: tuple[str, ...], value: Any) -> None:
    records = [baseline_repetition_record("first", 0.2), baseline_repetition_record("second", 0.4)]
    target = records[1]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert experiment_results._baseline_repetitions(records, [{"baseline": ["first", "second"]}]) == []
    assert experiment_results._baseline_repetitions(records, []) == []


def test_published_baseline_repetitions_separate_source_revisions_and_task_splits(tmp_path: Path) -> None:
    results_dir = Path(__file__).parents[1] / "experiments/results"
    records = experiment_results.load_results(results_dir)
    # The legacy overview curation pins the Tau and GAIA2 repetition groups; the live
    # overview may promote different runs.
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    shutil.copy(Path(__file__).parent / "fixtures/dashboard/legacy-overview.json", legacy_dir / "overview.json")
    config = experiment_results._overview_config(legacy_dir, records)
    summaries = experiment_results._baseline_repetitions(records, config["measurement_groups"])
    tau = next(group for group in summaries if group["benchmark"] == "tau2-bench")
    assert tau["split"] == "test"
    assert tau["stats"] == pytest.approx(
        {"n": 6, "mean": 7 / 24, "variance": 0.0007227891156462592, "sd": 0.026884737596752906}
    )
    gaia = [group for group in summaries if group["benchmark"] == "gaia2"]
    assert {group["split"] for group in gaia} == {"train", "validation", "test"}
    for group in gaia:
        assert group["stats"]["n"] == 2
        assert "20260918T184107Z-72a04f57" not in group["runs"]
    live = experiment_results._overview_config(results_dir, records)
    output = experiment_results.build_dashboard(results_dir, tmp_path / "dashboard")
    # The dashboard omits the key when the live overview yields no repetition groups.
    assert _dashboard_payload(output)["overview"].get(
        "baseline_repetitions", []
    ) == experiment_results._baseline_repetitions(records, live.get("measurement_groups", []))
    experiment_results._exclude_dashboard_splits(records, [{"benchmark": "tau2-bench", "split": "test"}])
    assert all(
        group["benchmark"] != "tau2-bench"
        for group in experiment_results._baseline_repetitions(records, config["measurement_groups"])
    )


def test_completed_gaia2_holdout_preserves_winner_and_coverage() -> None:
    path = (
        Path(__file__).parents[1]
        / "experiments/results/gaia2"
        / "20261001T083213Z-gaia2-nooa-experimenter-deepseek-v4-flash-autosaddler-v1-6c44aece/result.json"
    )
    record = json.loads(path.read_text())
    experiment_results.validate_result(record)
    assert record["run"]["status"] == "completed"
    assert record["optimization"]["winner"] == "agent-76"
    candidate = next(c for c in record["optimization"]["candidates"] if c["id"] == "agent-76")
    evaluation = candidate["evaluations"]["test"]
    assert evaluation["expected_trials"] == evaluation["observed_trials"] == 300
    assert len(record["subbenchmark"]["task_ids"]["test"]) == 300
    assert evaluation["error_count"] == 3
    assert evaluation["score"] == pytest.approx(123.408261 / 300)
    assert evaluation["score_excluding_errors"] == pytest.approx(123.408261 / 297)
    original = candidate["evaluation_history"]["test"][0]
    assert original["error_count"] == 17
    assert original["score"] == pytest.approx(117.408261 / 300)
    assert "one retry" in record["source"]["test_retry_protocol"]
    retry = json.loads((path.parent / "holdout-error-retry.json").read_text())
    assert len(retry["trials"]) == len({trial["task_id"] for trial in retry["trials"]}) == 17
    assert sum(trial["reward"] or 0 for trial in retry["trials"]) == 6
    assert sum(trial["error_type"] is not None for trial in retry["trials"]) == 3
    assert retry["total_executed_attempts"] == 317
    assert set(trial["task_id"] for trial in retry["trials"]) <= set(record["subbenchmark"]["task_ids"]["test"])

    # Keep checking manual-selection validation without depending on an obsolete
    # checked-in partial snapshot. This changes only the in-memory test record.
    record["run"]["status"] = "partial"
    record["optimization"]["winner"] = None
    selection = {"candidate": "agent-76", "basis": "validation", "reason": "Selected before holdout"}
    record["optimization"]["holdout_selection"] = selection
    experiment_results.validate_result(record)
    selection["basis"] = "test"
    with pytest.raises(experiment_results.ResultError, match="holdout selection"):
        experiment_results.validate_result(record)
    selection["basis"] = "validation"
    selection["candidate"] = "unknown"
    with pytest.raises(experiment_results.ResultError, match="holdout selection"):
        experiment_results.validate_result(record)


def test_summary_evaluation_reads_runner_aggregate_reward() -> None:
    evaluation = experiment_results._summary_evaluation(
        {
            "mean_reward_over_expected": None,
            "aggregate_metrics": {"reward": 0.75},
            "expected_trials": 4,
            "observed_trials": 4,
            "evaluation": _evaluation_payload("task", [0.75] * 4),
        }
    )

    assert evaluation["score"] == 0.75


def _write_fixture(root: Path) -> Path:
    run_root = root / "copied-run"
    pairing_root = run_root / "digbench" / "digbench-nooa-lightning" / "digbench-nooa"
    summary_path = pairing_root / "baseline" / "summary.json"
    summary_path.parent.mkdir(parents=True)
    summary = {
        "schema_version": 1,
        "joint": {
            "expected_trials": 3,
            "observed_trials": 3,
            "missing_trials": 0,
            "passes": 2,
            "reward_sum": 2.0,
            "mean_reward_over_expected": 2 / 3,
            "harness_error_count": 1,
            "harness_errors": [
                {
                    "split": "test",
                    "task_id": "digbench__p-3",
                    "trial": "trial-3",
                    "error": {
                        "type": "RuntimeError token=must-not-be-committed",
                        "message": (
                            "Agent process failed with exit code 1: LiteLLM:WARNING: "
                            "Failed to fetch remote model cost map. Falling back to local backup.\n"
                            "Traceback (most recent call last):\n"
                            '  File "/localhome/example/private/agent.py", line 12, in solve\n'
                            "Authorization: Bearer must-not-be-committed\n"
                            "api_key='another-secret-value'\n"
                            "{'password': 'not-present-in-config'}\n"
                            "    raise session.build_failure_error()\n"
                            "nooa.errors.GenerationError: Generation failed after 300 iterations."
                        ),
                    },
                }
            ],
            "tokens": {"input_tokens": 1234, "output_tokens": 56, "cache_tokens": 7},
        },
        "splits": {
            "test": {
                "evaluation": _evaluation_payload("digbench__p-3", [1.0, 1.0, None]),
                "expected_trials": 3,
                "observed_trials": 3,
                "missing_trials": 0,
                "passes": 2,
                "reward_sum": 2.0,
                "mean_reward_over_expected": 2 / 3,
                "harness_error_count": 1,
                "elapsed_seconds": 42.0,
                "tokens": {"input_tokens": 1234, "output_tokens": 56, "cache_tokens": 7},
            }
        },
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    config = {
        "schema_version": 1,
        "profile_name": "digbench-nooa-lightning",
        "fingerprint": "f" * 64,
        "benchmark": {"id": "digbench", "version": "1.0"},
        "baseline": {
            "id": "digbench-nooa",
            "version": "1.0",
            "source": {"commit": "b" * 40},
        },
        "environment": {
            "AUT_MODEL_NAME": "openai/nvidia/nemotron-3.5-lightning",
            "INFERENCE_BASE_URL": "https://inference.example/v1",
            "INFERENCE_API_KEY": "must-not-be-committed",
        },
        "experimenter_checkout": {"commit": "e" * 40, "root": "/localhome/example/private"},
        "baseline_reuse": {"source_family": "/localhome/example/baseline"},
        "profile": {"evaluation_attempts": 1},
        "registry": {
            "repository": "https://git.example/registry.git",
            "resolved_commit": "r" * 40,
            "digests": {"benchmark-registry.yaml": "d" * 64},
        },
        "task_ids": {"test": ["digbench__p-3"]},
    }
    (pairing_root / "resolved-config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    trial_root = pairing_root / "baseline" / "results" / "baseline-full"
    verifier_results = (("trial-1", 2), ("trial-2", 1))
    for trial, levels_beaten in verifier_results:
        (trial_root / trial).mkdir(parents=True)
        (trial_root / trial / "result.json").write_text(
            json.dumps({"trial_name": trial, "task_id": "digbench__p-3"}), encoding="utf-8"
        )
        verifier = trial_root / trial / "verifier" / "result.json"
        verifier.parent.mkdir(parents=True)
        verifier.write_text(
            json.dumps({"status": "scored", "levels_beaten": levels_beaten, "max_level": 4}),
            encoding="utf-8",
        )
    failed_state = trial_root / "trial-3" / "agent" / "digbench_state.json"
    failed_state.parent.mkdir(parents=True)
    (trial_root / "trial-3" / "result.json").write_text(
        json.dumps({"trial_name": "trial-3", "task_id": "digbench__p-3"}), encoding="utf-8"
    )
    failed_state.write_text(
        json.dumps({"game": "P-3", "state": {"level": 2, "max_level": 4, "status": "in_progress"}}),
        encoding="utf-8",
    )
    index = {
        "schema_version": 1,
        "pairings": [
            {
                "benchmark": "digbench@1.0",
                "baseline": "digbench-nooa@1.0",
                "profile": "digbench-nooa-lightning",
                "result": "/remote/machine/artifacts/copied-run/summary.json",
                "status": "baseline-completed",
            }
        ],
    }
    (run_root / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return run_root


def test_primary_metrics_support_aggregate_reward_summaries(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.json"
    summary_path.write_text("{}", encoding="utf-8")
    summary = {
        "splits": {
            "train": {
                "aggregate_metrics": {"reward": 6 / 27},
                "expected_trials": 27,
                "observed_trials": 27,
            },
            "validation": {
                "aggregate_metrics": {"reward": 6 / 17},
                "expected_trials": 17,
                "observed_trials": 17,
            },
            "test": {
                "aggregate_metrics": {"reward": 3 / 16},
                "expected_trials": 16,
                "observed_trials": 16,
            },
        }
    }

    metrics = experiment_results._primary_metrics("dataspace@1.0", summary_path, summary)

    assert metrics["train"]["value"] == pytest.approx(6 / 27)
    assert metrics["train"]["numerator"] == pytest.approx(6)
    assert metrics["joint"]["value"] == pytest.approx(15 / 60)
    assert metrics["joint"]["numerator"] == pytest.approx(15)
    assert metrics["joint"]["denominator"] == 60
    assert metrics["joint"]["measured_trials"] == 60


def test_aggregate_rewards_count_harness_errors_as_zero_reward(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.json"
    summary_path.write_text("{}", encoding="utf-8")
    summary = {
        "splits": {
            "test": {
                "aggregate_metrics": {"reward": 91 / 344},
                "expected_trials": 344,
                "observed_trials": 344,
            },
            "train": {
                "aggregate_metrics": {"reward": 2 / 10},
                "expected_trials": 10,
                "observed_trials": 10,
            },
            "validation": {
                # The aggregate is calculated from 98 runnable trials: 24 / 98.
                "aggregate_metrics": {"reward": 24 / 98},
                "expected_trials": 100,
                "observed_trials": 100,
                "harness_error_count": 2,
            },
        }
    }

    metrics = experiment_results._primary_metrics("dabstep@2.1", summary_path, summary)

    assert metrics["validation"]["numerator"] == pytest.approx(24)
    assert metrics["validation"]["denominator"] == 100
    assert metrics["validation"]["value"] == pytest.approx(24 / 100)
    assert metrics["joint"]["numerator"] == 117
    assert metrics["joint"]["denominator"] == 454
    assert metrics["joint"]["value"] == pytest.approx(117 / 454)


def test_fully_errored_split_remains_in_joint_denominator(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.json"
    summary_path.write_text("{}", encoding="utf-8")
    summary = {
        "splits": {
            "train": {
                "aggregate_metrics": {"reward": 4 / 37},
                "expected_trials": 41,
                "observed_trials": 41,
                "harness_error_count": 4,
            },
            "validation": {
                "aggregate_metrics": {},
                "expected_trials": 28,
                "observed_trials": 28,
                "harness_error_count": 28,
            },
            "test": {
                "aggregate_metrics": {"reward": 3 / 27},
                "expected_trials": 28,
                "observed_trials": 28,
                "harness_error_count": 1,
            },
        }
    }

    metrics = experiment_results._primary_metrics("tau2-bench@2.0", summary_path, summary)

    assert metrics["validation"]["value"] == 0
    assert metrics["validation"]["numerator"] == 0
    assert metrics["validation"]["denominator"] == 28
    assert metrics["joint"]["numerator"] == 7
    assert metrics["joint"]["denominator"] == 97
    assert metrics["joint"]["value"] == pytest.approx(7 / 97)


def test_split_only_summary_synthesizes_joint_coverage_and_errors() -> None:
    summary = {
        "splits": {
            "train": {
                "expected_trials": 41,
                "observed_trials": 41,
                "missing_trials": 0,
                "harness_error_count": 4,
                "elapsed_seconds": 10.0,
            },
            "validation": {
                "expected_trials": 28,
                "observed_trials": 28,
                "missing_trials": 0,
                "harness_error_count": 28,
                "elapsed_seconds": 20.0,
            },
            "test": {
                "expected_trials": 28,
                "observed_trials": 28,
                "missing_trials": 0,
                "harness_error_count": 1,
                "elapsed_seconds": 30.0,
            },
        }
    }

    joint = experiment_results._synthesized_joint_metrics(summary)

    assert joint == {
        "expected_trials": 97,
        "observed_trials": 97,
        "missing_trials": 0,
        "harness_error_count": 33,
        "elapsed_seconds": 60.0,
    }


def test_shared_job_elapsed_is_not_counted_once_per_split() -> None:
    summary = {
        "shared_elapsed_seconds": 30.0,
        "splits": {
            role: {"expected_trials": 1, "observed_trials": 1, "missing_trials": 0, "harness_error_count": 0}
            for role in ("train", "validation", "test")
        },
    }

    joint = experiment_results._synthesized_joint_metrics(summary)

    assert joint["elapsed_seconds"] == 30.0
    assert joint["elapsed_is_shared"] is True


@pytest.mark.parametrize("partial_overlap", [False, True])
def test_record_shared_baseline_counts_unique_trials_without_rewriting_evidence(
    tmp_path: Path, partial_overlap: bool
) -> None:
    root = tmp_path / "run"
    family = root / "terminal-bench-2-1/profile/nooa"
    job = family / "baseline/results/baseline-full"
    job.mkdir(parents=True)
    roles = {
        "train": ["a", "b", "c"],
        "validation": ["b", "c", "d"] if partial_overlap else ["a", "b", "c"],
        "test": ["e"] if partial_overlap else ["d", "e"],
    }
    summary = {
        "shared_elapsed_seconds": 30.0,
        "splits": {
            role: {
                "expected_trials": len(tasks) * 5,
                "evaluation": {
                    "metrics": {},
                    "trials": [
                        trial
                        for task in tasks
                        for trial in _evaluation_payload(
                            task, [None if task == "e" and index == 0 else float(task in "abd") for index in range(5)]
                        )["trials"]
                    ],
                },
                "observed_trials": len(tasks) * 5,
                "missing_trials": 0,
                "harness_error_count": int("e" in tasks),
                "reward_sum": sum(task in {"a", "b", "d"} for task in tasks) * 5,
                "mean_reward_over_expected": sum(task in {"a", "b", "d"} for task in tasks) / len(tasks),
            }
            for role, tasks in roles.items()
        },
    }
    summary_path = family / "baseline/summary.json"
    summary_path.write_text(json.dumps(summary))
    config = {
        "profile_name": "profile",
        "task_ids": roles,
        "profile": {"evaluation_attempts": 5},
        "benchmark": {"id": "terminal-bench-2-1"},
        "baseline": {"id": "nooa"},
    }
    (family / "resolved-config.yaml").write_text(yaml.safe_dump(config))
    (root / "index.json").write_text(
        json.dumps(
            {
                "pairings": [
                    {
                        "benchmark": "terminal-bench-2-1",
                        "profile": "profile",
                        "baseline": "nooa",
                        "status": "baseline-completed",
                        "result": str(summary_path),
                    }
                ]
            }
        )
    )
    (job / "config.json").write_text(json.dumps({"n_attempts": 5, "datasets": [{"task_names": list("abcde")}]}))
    for task in "abcde":
        for attempt in range(5):
            trial = job / f"{task}__{attempt}"
            trial.mkdir()
            (trial / "result.json").write_text(
                json.dumps(
                    {
                        "trial_name": trial.name,
                        "finished_at": "2026-10-15T19:00:00Z",
                        "exception_info": {"exception_type": "AgentTimeoutError"}
                        if task == "e" and attempt == 0
                        else None,
                        "verifier_result": {"rewards": {"reward": float(task in "abd")}},
                    }
                )
            )
    duplicate = job / "copied-evidence"
    duplicate.mkdir()
    (duplicate / "result.json").write_bytes((job / "a__0/result.json").read_bytes())
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    destination = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")[0]
    result = json.loads(destination.read_text())
    joint = result["results"]["joint"]
    assert joint["expected_trials"] == joint["observed_trials"] == 25
    assert joint["harness_error_count"] == 1
    assert joint["elapsed_seconds"] == 30.0
    assert joint["primary_metric"]["denominator"] == 25
    assert joint["primary_metric"]["numerator"] == 15
    assert joint["primary_metric"]["value"] == pytest.approx(0.6)
    assert before == {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert experiment_results.record_artifact_root(root, results_dir=tmp_path / "results") == [destination]
    (job / "config.json").write_text(json.dumps({"n_attempts": 3}))
    with pytest.raises(experiment_results.ResultError, match="attempt count"):
        experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")
    (job / "config.json").write_text(json.dumps({"n_attempts": 5, "datasets": [{"task_names": list("abcde")}]}))
    (job / "a__1/result.json").unlink()
    with pytest.raises(experiment_results.ResultError, match="missing original trial"):
        experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")


def test_backfill_relocates_remote_paths_and_is_idempotent(tmp_path: Path) -> None:
    run_root = _write_fixture(tmp_path)
    results_dir = tmp_path / "results"

    first = experiment_results.backfill_artifacts(run_root, results_dir=results_dir)
    first_result = json.loads(first[0].read_text(encoding="utf-8"))
    legacy_path = results_dir / "digbench-nooa-lightning" / first_result["run"]["id"] / "result.json"
    legacy_path.parent.mkdir(parents=True)
    first[0].replace(legacy_path)
    second = experiment_results.backfill_artifacts(run_root, results_dir=results_dir)

    assert first == second
    assert not legacy_path.exists()
    assert len(list(results_dir.rglob("result.json"))) == 1
    result = json.loads(first[0].read_text(encoding="utf-8"))
    timestamp, _, short_id = result["run"]["id"].rpartition("-")
    assert first[0] == (results_dir / "digbench" / f"{timestamp}-digbench-nooa-lightning-{short_id}" / "result.json")
    assert result["run"]["capture_mode"] == "backfill"
    assert result["run"]["quality_status"] == "complete_with_errors"
    assert result["run"]["model"] == "openai/nvidia/nemotron-3.5-lightning"
    assert result["source"]["experimenter_commit"] == "e" * 40
    assert result["experiment"]["resolved_config"]["environment"]["INFERENCE_API_KEY"] == "<redacted>"
    assert result["experiment"]["resolved_config"]["experimenter_checkout"]["root"] == "<redacted>"
    assert result["experiment"]["resolved_config"]["baseline_reuse"]["source_family"] == "<redacted>"
    assert result["results"]["joint"]["mean_reward_over_expected"] == pytest.approx(2 / 3)
    primary = result["results"]["joint"]["primary_metric"]
    assert primary["id"] == "levels_solved_ratio"
    assert primary["numerator"] == 4
    assert primary["denominator"] == 12
    assert primary["value"] == pytest.approx(1 / 3)
    assert primary["measured_trials"] == 3
    assert result["results"]["splits"]["test"]["primary_metric"]["measured_trials"] == 3
    assert result["results"]["failures"][0]["message"] == (
        "nooa.errors.GenerationError: Generation failed after 300 iterations."
    )
    assert "build_failure_error" in result["results"]["failures"][0]["details"]
    assert "LiteLLM" not in result["results"]["failures"][0]["details"]
    assert "must-not-be-committed" not in json.dumps(result)
    assert "another-secret-value" not in json.dumps(result)
    assert "not-present-in-config" not in json.dumps(result)
    assert "/localhome/" not in json.dumps(result)
    assert "<redacted-path>" in result["results"]["failures"][0]["details"]
    assert result["results"]["failures"][0]["type"] == "RuntimeError token=<redacted>"
    assert "Authorization: <redacted>" in result["results"]["failures"][0]["details"]
    assert "api_key=<redacted>" in result["results"]["failures"][0]["details"]
    assert "'password': <redacted>" in result["results"]["failures"][0]["details"]
    assert "harness_errors" not in result["results"]["joint"]


def test_backfill_refreshes_records_from_an_older_generator(tmp_path: Path) -> None:
    run_root = _write_fixture(tmp_path)
    results_dir = tmp_path / "results"
    result_path = experiment_results.backfill_artifacts(run_root, results_dir=results_dir)[0]
    stale = json.loads(result_path.read_text(encoding="utf-8"))
    stale["artifacts"]["generator_version"] = 1
    stale["results"]["joint"].pop("primary_metric")
    result_path.write_text(json.dumps(stale), encoding="utf-8")

    refreshed = experiment_results.backfill_artifacts(run_root, results_dir=results_dir)

    assert refreshed == [result_path]
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["artifacts"]["generator_version"] == experiment_results.RESULT_GENERATOR_VERSION
    assert result["results"]["joint"]["primary_metric"]["id"] == "levels_solved_ratio"


def test_backfill_refreshes_when_primary_metric_inputs_change(tmp_path: Path) -> None:
    run_root = _write_fixture(tmp_path)
    results_dir = tmp_path / "results"
    result_path = experiment_results.backfill_artifacts(run_root, results_dir=results_dir)[0]
    state_path = next(run_root.rglob("trial-3/agent/digbench_state.json"))
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["state"]["level"] = 3
    state_path.write_text(json.dumps(state), encoding="utf-8")

    refreshed = experiment_results.backfill_artifacts(run_root, results_dir=results_dir)

    assert refreshed == [result_path]
    assert len(list(results_dir.rglob("result.json"))) == 1
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["results"]["joint"]["primary_metric"]["numerator"] == 5


def _dashboard_payload(output: Path) -> dict[str, Any]:
    manifest = json.loads(output.read_text().split('id="dashboard-manifest">')[1].split("</script>")[0])
    return json.loads((output.parent / manifest["overview"]).read_text())


def _dashboard_records(output: Path) -> list[dict[str, Any]]:
    return [
        json.loads((output.parent / summary["detail_path"]).read_text())
        for path in _dashboard_payload(output)["benchmarks"].values()
        for summary in json.loads((output.parent / path).read_text())
    ]


def test_dashboard_summary_omits_heavy_data_and_preserves_coverage() -> None:
    def candidate(identifier: str, score: float) -> dict[str, Any]:
        return {
            "id": identifier,
            "round": 2,
            "description": "heavy candidate instructions",
            "evaluations": {
                "validation": {
                    "score": score,
                    "score_including_errors": score,
                    "score_excluding_errors": 0.5,
                    "error_count": 1,
                    "total_trials": 4,
                    "tasks": [
                        {"reward": 0, "outcome": "failed"},
                        {"reward": 1, "outcome": "successful"},
                        {"reward": 0, "outcome": "errored"},
                        {"reward": None, "outcome": "missing"},
                    ],
                }
            },
        }

    record = {
        "run": {"id": "run", "benchmark": "gaia2"},
        "subbenchmark": {
            "id": "split",
            "task_ids": {"validation": ["one", "two"]},
            "protocol": {"task_ids": ["heavy manifest"], "benchmark": "gaia2", "metric": "reward"},
        },
        "experiment": {
            "resolved_config": {"baseline": {"agent_spec": "heavy prompt"}, "environment": {"JUDGE_MODEL": "judge"}}
        },
        "optimization": {
            "baseline": "base",
            "winner": "winner",
            "candidates": [
                candidate("base", 0.9),
                candidate("winner", 0.3),
                candidate("observed", 0.8),
                candidate("other", 0.2),
            ],
        },
        "usage": {"rows": ["heavy ledger"]},
    }
    original = json.dumps(record)
    summary = experiment_results._dashboard_summary(record)
    assert json.dumps(record) == original
    assert "heavy" not in json.dumps(summary)
    assert "usage" not in summary
    assert summary["subbenchmark"]["task_counts"] == {"validation": 2}
    assert summary["experiment"]["resolved_config"]["environment"] == {"JUDGE_MODEL": "judge"}
    optimization = summary["optimization"]
    assert optimization["winner"] == "winner"
    assert optimization["candidate_count"] == 4
    assert optimization["max_round"] == 2
    assert [c["id"] for c in optimization["candidates"]] == ["base", "winner", "observed"]
    assert optimization["candidates"][0]["evaluations"]["validation"]["task_coverage"] == {"scored": 2, "total": 4}
    evaluation = optimization["candidates"][0]["evaluations"]["validation"]
    assert evaluation["score_including_errors"] == 0.9
    assert evaluation["score_excluding_errors"] == 0.5
    assert evaluation["error_count"] == 1
    assert evaluation["total_trials"] == 4

    # A manually validation-selected holdout must survive compaction even when
    # there is no final winner and another candidate has higher validation.
    holdout_record = json.loads(original)
    holdout_record["optimization"]["winner"] = None
    holdout_record["optimization"]["holdout_selection"] = {
        "candidate": "other",
        "basis": "validation",
        "reason": "Selected before test",
    }
    holdout_record["optimization"]["candidates"][-1]["evaluations"]["test"] = {"score": 0.25}
    optimization = experiment_results._dashboard_summary(holdout_record)["optimization"]
    assert optimization["winner"] is None
    assert optimization["holdout_selection"] == holdout_record["optimization"]["holdout_selection"]
    selected = next(c for c in optimization["candidates"] if c["id"] == "other")
    assert selected["evaluations"]["test"]["score"] == 0.25


def test_dashboard_payloads_keep_unpromoted_runs_out_of_initial_load(tmp_path: Path) -> None:
    records = [
        {"run": {"id": identifier, "benchmark": benchmark}, "subbenchmark": {"id": "split"}}
        for identifier, benchmark in [("pinned", "gaia2"), ("repeat", "gaia2"), ("hidden", "tau2-bench")]
    ]
    overview = {
        "runs": [{"id": "pinned", "promoted": True}],
        "measurement_groups": [{"baseline": [], "optimization": ["repeat"]}],
    }
    path = experiment_results._publish_dashboard_data(records, overview, tmp_path)
    payload = json.loads((tmp_path / path).read_text())
    assert [r["run"]["id"] for r in payload["records"]] == ["pinned", "repeat"]
    assert set(payload["benchmarks"]) == {"gaia2", "tau2-bench"}
    assert payload["routes"]["hidden"] == ["tau2-bench", "split"]
    hidden = json.loads((tmp_path / payload["benchmarks"]["tau2-bench"]).read_text())[0]
    assert json.loads((tmp_path / hidden["detail_path"]).read_text()) == records[-1]
    assert experiment_results._publish_dashboard_data(records, overview, tmp_path) == path
    records[-1]["run"]["status"] = "completed"
    changed = experiment_results._publish_dashboard_data(records, overview, tmp_path)
    assert changed != path
    assert json.loads((tmp_path / hidden["detail_path"]).read_text()) != records[-1]


def test_build_dashboard_publishes_lazy_data(tmp_path: Path) -> None:
    run_root = _write_fixture(tmp_path)
    results_dir = tmp_path / "results"
    experiment_results.backfill_artifacts(run_root, results_dir=results_dir)

    output = experiment_results.build_dashboard(results_dir, tmp_path / "dashboard")
    html = output.read_text(encoding="utf-8")

    assert "Agent Benchmark Dashboard" in html
    assert 'id="tab-budget"' in html
    assert "function renderOptimizationBudget(record)" in html
    assert 'id="sub-picker"' in html
    assert 'id="report-split"' in html
    assert '<option value="validation">Validation</option><option value="test" selected>Test</option>' in html
    assert 'id="official-frontiers"' in html
    payload = _dashboard_payload(output)
    official = json.dumps(payload["official"])
    assert '<details class="panel official-panel"' in html
    assert 'class="official-progress-marker"' in html
    assert "NOOA baseline" in html
    assert "LangChain baseline" in html
    assert "nooa-baseline-marker" in html
    assert "langchain-baseline-marker" in html
    assert "Official benchmark SOTA references" in html
    assert "Not directly comparable" in html
    assert "<summary>Comparison notes</summary>" in html
    assert "External SOTA references provide context only and are not directly comparable" in html
    assert "Gray dots: each run" not in html
    assert "Reference only: do not calculate or interpret a performance gap" in html
    assert "Claude Opus 4.6 (high) + OpenClaw 2026.4.1" in official
    assert "NVIDIA KGMON (NeMo Agent Toolkit) Data Explorer" in official
    assert "https://huggingface.co/spaces/adyen/DABstep" in official
    assert 'id="model-summary-rows"' in html
    assert 'id="candidate-rows"' in html
    assert 'id="lineage-graph"' in html
    assert "Reproducibility and resolved configuration" in html
    assert "digbench-nooa-lightning" in json.dumps(_dashboard_records(output))
    assert "https://cdn" not in html
    assert 'id="results-data"' not in html
    assert 'id="dashboard-manifest"' in html


def test_dashboard_preserves_external_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Result text must neither close the data script nor become a template marker.
    results = [
        {
            "run": {"id": "run-1", "benchmark": "gaia2"},
            "subbenchmark": {"id": "split-1"},
            "text": '</script><script>alert("&")</script> __GENERATED__ __STYLES__ __SCRIPT__ __DATA__ __OFFICIAL_RESULTS__ café',
        }
    ]
    monkeypatch.setattr(experiment_results, "load_results", lambda _: results)

    output = experiment_results.build_dashboard(tmp_path / "results", tmp_path / "dashboard")
    html = output.read_text(encoding="utf-8")
    assert _dashboard_records(output) == results
    assert results[0]["text"] not in html


def test_dashboard_builds_without_results_from_another_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    output = experiment_results.build_dashboard(tmp_path / "missing-results", tmp_path / "dashboard")
    html = output.read_text(encoding="utf-8")

    assert _dashboard_payload(output)["records"] == []
    assert _dashboard_payload(output)["benchmarks"] == {}
    assert "__STYLES__" not in html
    assert "__SCRIPT__" not in html
    assert "__GENERATED__" not in html
    assert "__OFFICIAL_RESULTS__" not in html
    assert "No committed result records" in html
    assert "navigate();" in html
    assert {path.name for path in output.parent.iterdir()} == {"index.html", "data"}


def test_dashboard_embeds_explicit_overview_promotions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    results = [{"run": {"id": "run-1", "benchmark": "tau2-bench"}, "subbenchmark": {"id": "split-1"}}]
    monkeypatch.setattr(experiment_results, "load_results", lambda _: results)
    promotions = {
        "runs": [{"id": "run-1", "promoted": True}],
        "subbenchmarks": [{"benchmark": "tau2-bench", "id": "split-1", "promoted": True}],
    }
    (results_dir / "overview.json").write_text(json.dumps(promotions), encoding="utf-8")

    output = experiment_results.build_dashboard(results_dir, tmp_path / "dashboard")
    html = output.read_text(encoding="utf-8")
    assert _dashboard_payload(output)["overview"] == promotions
    assert "sharedOptimizationComparisons(overviewRecords.filter" in html
    assert "promotedRuns.has(record.run.id)&&promotedSubbenchmarks.has" in html


def test_dashboard_excludes_curated_split_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    results = [
        {
            "run": {"id": "run-1", "benchmark": "dabstep"},
            "subbenchmark": {"id": "split-1"},
            "results": {
                "splits": {"validation": {"score": 0.5}, "test": {"score": 0.9}},
                "failures": [
                    {"split": "validation", "message": "kept"},
                    {"split": "test", "message": "removed"},
                ],
            },
            "optimization": {
                "candidates": [
                    {
                        "evaluations": {
                            "validation": {"score": 0.6, "tasks": []},
                            "test": {"score": 0.95, "tasks": []},
                        }
                    }
                ]
            },
        }
    ]
    monkeypatch.setattr(experiment_results, "load_results", lambda _: results)
    config = {
        "runs": [{"id": "run-1", "promoted": True}],
        "subbenchmarks": [{"benchmark": "dabstep", "id": "split-1", "promoted": True}],
        "excluded_splits": [{"benchmark": "dabstep", "split": "test", "reason": "Test ground truth is unreliable."}],
    }
    (results_dir / "overview.json").write_text(json.dumps(config), encoding="utf-8")

    output = experiment_results.build_dashboard(results_dir, tmp_path / "dashboard")
    dashboard_result = _dashboard_records(output)[0]

    assert dashboard_result["results"]["splits"] == {"validation": {"score": 0.5}}
    assert dashboard_result["results"]["failures"] == [{"split": "validation", "message": "kept"}]
    assert dashboard_result["optimization"]["candidates"][0]["evaluations"] == {
        "validation": {"score": 0.6, "tasks": []}
    }


@pytest.mark.parametrize(
    "config",
    [
        {"runs": [], "subbenchmarks": [], "default": True},
        {"runs": "run-1", "subbenchmarks": []},
        {"runs": [{"id": "run-1"}], "subbenchmarks": []},
        {"runs": [{"id": "unknown", "promoted": True}], "subbenchmarks": []},
        {"runs": [], "subbenchmarks": [{"benchmark": "tau2-bench", "id": "split-1"}]},
        {
            "runs": [],
            "subbenchmarks": [{"benchmark": "tau2-bench", "id": "unknown", "promoted": True}],
        },
    ],
)
def test_dashboard_rejects_invalid_overview_promotions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: object
) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "overview.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(
        experiment_results,
        "load_results",
        lambda _: [{"run": {"id": "run-1", "benchmark": "tau2-bench"}, "subbenchmark": {"id": "split-1"}}],
    )

    with pytest.raises(experiment_results.ResultError, match="overview|runs|run|subbenchmark"):
        experiment_results.build_dashboard(results_dir, tmp_path / "dashboard")


@pytest.mark.parametrize(
    "baseline_mode, error",
    [(None, None), ("shared", None), ("per-run", None), ("other", "baseline_mode"), (True, "baseline_mode")],
)
def test_dashboard_embeds_explicit_comparison_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, baseline_mode: str | bool | None, error: str | None
) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    results = [
        {"run": {"id": run_id, "benchmark": "tau2-bench"}, "subbenchmark": {"id": "split-1"}}
        for run_id in ("local", "hosted")
    ]
    monkeypatch.setattr(experiment_results, "load_results", lambda _: results)
    comparison: dict[str, Any] = {"id": "initial-demo", "runs": ["local", "hosted"], "baseline": "local"}
    if baseline_mode is not None:
        comparison["baseline_mode"] = baseline_mode
    promotions = {
        "runs": [
            {"id": "local", "promoted": True},
            {"id": "hosted", "promoted": True},
        ],
        "subbenchmarks": [{"benchmark": "tau2-bench", "id": "split-1", "promoted": True}],
        "comparisons": [comparison],
    }
    (results_dir / "overview.json").write_text(json.dumps(promotions), encoding="utf-8")

    if error:
        with pytest.raises(experiment_results.ResultError, match=error):
            experiment_results.build_dashboard(results_dir, tmp_path / "dashboard")
        return

    output = experiment_results.build_dashboard(results_dir, tmp_path / "dashboard")
    html = output.read_text(encoding="utf-8")

    assert _dashboard_payload(output)["overview"]["comparisons"] == promotions["comparisons"]
    assert "comparisonOverrides" in html


@pytest.mark.parametrize(
    "change, error",
    [
        ({}, None),
        ({"anchor": "baseline"}, "anchor"),
        ({"baseline": ["missing"]}, "known IDs"),
        ({"baseline": ["baseline", "baseline"]}, "unique"),
        ({"baseline": ["optimization"]}, "wrong role"),
        ({"baseline": ["different-model"]}, "model"),
        ({"optimization": []}, "known IDs"),
        ({"note": ""}, "note"),
    ],
)
def test_dashboard_measurement_groups(tmp_path: Path, change: dict[str, Any], error: str | None) -> None:
    results = [
        {
            "run": {"id": run_id, "benchmark": "gaia2", "model": model},
            "subbenchmark": {"id": "split-1"},
            "optimization": {"run_id": run_id} if run_id == "optimization" else None,
        }
        for run_id, model in [("baseline", "model"), ("optimization", "model"), ("different-model", "other")]
    ]
    group = {
        "anchor": "optimization",
        "baseline": ["baseline"],
        "optimization": ["optimization"],
        "note": "Observed range, not a confidence interval.",
        **change,
    }
    config = {
        "runs": [{"id": "optimization", "promoted": True}],
        "subbenchmarks": [{"benchmark": "gaia2", "id": "split-1", "promoted": True}],
        "measurement_groups": [group],
    }
    (tmp_path / "overview.json").write_text(json.dumps(config), encoding="utf-8")
    if error:
        with pytest.raises(experiment_results.ResultError, match=error):
            experiment_results._overview_config(tmp_path, results)
    else:
        assert experiment_results._overview_config(tmp_path, results) == config


def _published_trace_analysis(analysis: dict[str, Any]) -> dict[str, Any]:
    """The published report is the source pruned to the evidence its findings cite."""
    cited = {reference for finding in analysis["findings"] for reference in finding["evidence_refs"]}
    return {**analysis, "evidence_catalog": [e for e in analysis["evidence_catalog"] if e["ref"] in cited]}


def _trace_analysis_fixture() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "generated_at": "2026-08-28T10:00:00Z",
        "status": "completed",
        "source": {
            "artifact_name": "copied-run",
            "analyzed_agent_names": ["EvolutionaryStrategy"],
            "discovered_trace_count": 2,
            "analyzed_trace_count": 2,
            "failed_trace_count": 0,
            "trace_errors": [],
        },
        "coverage": {
            "extracted_candidate_count": 3,
            "model_reviewed_candidate_count": 3,
            "fallback_candidate_count": 0,
            "accounted_candidate_count": 3,
            "omitted_candidate_count": 0,
        },
        "summary": {
            "headline": "Two tool failures were identified.",
            "finding_count": 2,
            "affected_trace_count": 1,
            "error_mention_count": 17,
            "category_counts": {"tool_failure": 2},
            "subject_counts": {"analyzed_agent": 2},
            "severity_counts": {"medium": 2},
        },
        "evidence_catalog": [
            {
                "ref": index,
                "extractor": "error-mention-reviewer",
                "occurrences": 2 if index == 1 else 1,
                "evidence": {
                    "trace": "run/artifacts/traces/trace-1.jsonl",
                    "session_id": "session-1",
                    "turn_index": index,
                    "location": "error" if index < 3 else "message[system]",
                    "trace_root_agent": "EvolutionaryStrategy",
                    "agent_name": "CodeEditBuilder",
                    "method_name": "apply_change",
                    "content_type": "execution_error" if index < 3 else "model_input",
                    "excerpt": {
                        1: "Tool call failed",
                        2: "Retry failed",
                        3: "Discuss possible errors",
                    }[index],
                },
            }
            for index in range(1, 4)
        ],
        "findings": [
            {
                "id": "finding-1",
                "reviewer": "error-mention-reviewer",
                "is_issue": True,
                "category": "tool_failure",
                "subject": "analyzed_agent",
                "evidence_basis": "direct_observation",
                "severity": "medium",
                "confidence": 0.9,
                "summary": "Tool call failed",
                "explanation": "The tool output records a failure.",
                "occurrences": 2,
                "evidence_refs": [1],
                "evidence": [
                    {
                        "trace": "run/artifacts/traces/trace-1.jsonl",
                        "session_id": "session-1",
                        "turn_index": 1,
                        "location": "error",
                        "trace_root_agent": "EvolutionaryStrategy",
                        "agent_name": "CodeEditBuilder",
                        "method_name": "apply_change",
                        "content_type": "execution_error",
                        "excerpt": "Tool call failed",
                    }
                ],
            },
            {
                "id": "finding-2",
                "reviewer": "error-mention-reviewer",
                "is_issue": True,
                "category": "tool_failure",
                "subject": "analyzed_agent",
                "evidence_basis": "direct_observation",
                "severity": "medium",
                "confidence": 0.8,
                "summary": "Retry also failed",
                "explanation": "A retry recorded the same failure.",
                "occurrences": 1,
                "evidence_refs": [2],
                "evidence": [
                    {
                        "trace": "run/artifacts/traces/trace-1.jsonl",
                        "session_id": "session-1",
                        "turn_index": 2,
                        "location": "error",
                        "trace_root_agent": "EvolutionaryStrategy",
                        "agent_name": "CodeEditBuilder",
                        "method_name": "apply_change",
                        "content_type": "execution_error",
                        "excerpt": "Retry failed",
                    }
                ],
            },
        ],
    }


def test_trace_analysis_is_copied_summarized_and_rendered(tmp_path: Path) -> None:
    run_root = _write_fixture(tmp_path)
    analysis = _trace_analysis_fixture()
    (run_root / "trace_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    results_dir = tmp_path / "results"

    result_path = experiment_results.record_artifact_root(run_root, results_dir=results_dir)[0]
    result = json.loads(result_path.read_text(encoding="utf-8"))

    assert result["results"]["trace_analysis"]["category_counts"] == {"tool_failure": 2}
    assert result["results"]["trace_analysis"]["finding_count"] == 2
    assert result["results"]["trace_analysis"]["model_reviewed_candidate_count"] == 3
    assert result["results"]["trace_analysis"]["fallback_candidate_count"] == 0
    assert result["artifacts"]["trace_analysis_sha256"]
    assert json.loads(
        result_path.with_name("trace_analysis.json").read_text(encoding="utf-8")
    ) == _published_trace_analysis(analysis)

    result["artifacts"]["output_root"] = "artifacts/copied-run"
    result["artifacts"]["resolved_config"] = "artifacts/copied-run/resolved-config.yaml"
    result_path.write_text(json.dumps(result), encoding="utf-8")
    analysis["summary"]["headline"] = "Updated trace-analysis headline."
    (run_root / "trace_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    refreshed_path = experiment_results.record_artifact_root(run_root, results_dir=results_dir)[0]
    assert refreshed_path == result_path
    refreshed = json.loads(refreshed_path.read_text(encoding="utf-8"))
    assert refreshed["results"]["trace_analysis"]["headline"] == "Updated trace-analysis headline."
    assert refreshed["artifacts"]["output_root"] == "artifacts/copied-run"
    assert refreshed["artifacts"]["resolved_config"] == "artifacts/copied-run/resolved-config.yaml"

    dashboard_dir = tmp_path / "dashboard"
    html = experiment_results.build_dashboard(results_dir, dashboard_dir).read_text(encoding="utf-8")
    report_path = dashboard_dir / "reports" / result["run"]["id"] / "trace_analysis.json"
    assert "Trace issues" in html
    assert "Trace analysis" in html
    assert "tool_failure" in json.dumps(_dashboard_records(dashboard_dir / "index.html"))
    assert "Candidates reviewed" in html
    assert "Open detailed analysis" in html
    assert "Analysis agents" in html
    assert "Main findings for the analyzed agent" in html
    assert "Analyzed agent" in html
    assert "EvolutionaryStrategy" in json.dumps(_dashboard_records(dashboard_dir / "index.html"))
    assert "Subject:" in html
    assert "origin unavailable" in html
    assert "fetch(`./${analysis.report_path}`)" in html
    assert "legacy.get('view')==='trace'" in html
    assert (
        _dashboard_records(dashboard_dir / "index.html")[0]["results"]["trace_analysis"]["report_path"]
        == f"reports/{result['run']['id']}/trace_analysis.json"
    )
    assert json.loads(report_path.read_text(encoding="utf-8")) == _published_trace_analysis(analysis)


def test_dashboard_rejects_a_missing_detailed_trace_report(tmp_path: Path) -> None:
    run_root = _write_fixture(tmp_path)
    results_dir = tmp_path / "results"
    result_path = experiment_results.record_artifact_root(run_root, results_dir=results_dir)[0]
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["results"]["trace_analysis"] = {
        "status": "completed",
        "headline": "Analysis exists",
        "discovered_trace_count": 1,
        "analyzed_trace_count": 1,
        "failed_trace_count": 0,
        "finding_count": 0,
        "affected_trace_count": 0,
        "error_mention_count": 0,
        "category_counts": {},
        "severity_counts": {},
        "extracted_candidate_count": 0,
        "model_reviewed_candidate_count": 0,
        "fallback_candidate_count": 0,
        "omitted_candidate_count": 0,
        "top_findings": [],
    }
    result["artifacts"]["trace_analysis_sha256"] = "a" * 64
    result_path.write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(experiment_results.ResultError, match="Detailed trace analysis is missing"):
        experiment_results.build_dashboard(results_dir, tmp_path / "dashboard")


def test_validation_rejects_absolute_artifact_paths(tmp_path: Path) -> None:
    run_root = _write_fixture(tmp_path)
    result_path = experiment_results.backfill_artifacts(run_root, results_dir=tmp_path / "results")[0]
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["artifacts"]["output_root"] = "/remote/artifacts/run"

    with pytest.raises(experiment_results.ResultError, match="repository-relative"):
        experiment_results.validate_result(result)

    result["artifacts"]["output_root"] = None
    result["experiment"]["resolved_config"]["environment"]["API_TOKEN"] = "secret"
    with pytest.raises(experiment_results.ResultError, match="unredacted credential"):
        experiment_results.validate_result(result)

    result["experiment"]["resolved_config"]["environment"]["API_TOKEN"] = "<redacted>"
    result["results"]["failures"][0]["details"] = "Authorization: Bearer exposed-value"
    with pytest.raises(experiment_results.ResultError, match="unredacted credential text"):
        experiment_results.validate_result(result)


def test_record_does_not_invent_a_config_from_a_historical_profile(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "published")[0]
    assert json.loads(path.read_text())["source"]["config_path"] is None


def test_record_links_an_explicit_current_contract(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    config = Path(__file__).parents[1] / "experiments/digbench-baseline.yaml"
    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "published", config_path=config)[0]
    assert json.loads(path.read_text())["source"]["config_path"] == "experiments/digbench-baseline.yaml"


def test_record_does_not_invent_a_launcher(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "published")[0]
    assert json.loads(path.read_text())["run"]["launcher"] is None


@pytest.mark.parametrize(
    ("benchmark", "historical_profile", "canonical_profile"),
    (
        ("tau2-bench@2.0", "banking-knowledge-nooa-lightning", "tau2-banking-knowledge-nooa-lightning"),
        ("dabstep@2.1", "full", "dabstep-nooa-super"),
        ("terminal-bench-ii@1.8", "nooa-ultra", "terminal-bench-ii-nooa-ultra"),
        (
            "gaia2@1.0",
            "nooa-nemotron-3-super-v3-full",
            "gaia2-nooa-nemotron-3-super-v3",
        ),
    ),
)
def test_historical_profiles_get_canonical_storage_names(
    benchmark: str, historical_profile: str, canonical_profile: str
) -> None:
    assert experiment_results._canonical_profile_name(benchmark, historical_profile) == canonical_profile


def _write_optimization_fixture(root: Path, *, completed: bool = True) -> Path:
    run_root = root / "new-optimization"
    family = run_root / "new-benchmark/custom-profile/custom-agent"
    live = family / "iterations/iteration-0002/experiment/eval-and-optimize"
    (live / "candidates").mkdir(parents=True)
    config = {
        "profile_name": "custom-profile",
        "fingerprint": "fixture-fingerprint",
        "benchmark": {"id": "new-benchmark", "version": "1"},
        "baseline": {"id": "custom-agent", "source": {"commit": "agent-revision"}},
        "environment": {"AUT_MODEL_NAME": "model-one", "API_KEY": "private-key"},
        "optimizer_models": {"default": "smart-model", "fast": "fast-model"},
        "profile": {"evaluation_attempts": 2},
        "task_ids": {"train": ["task-a"], "validation": ["task-b"], "test": ["task-c"]},
    }
    (family / "resolved-config.yaml").write_text(yaml.safe_dump(config))
    (run_root / "index.json").write_text(
        json.dumps(
            {"pairings": [{"benchmark": "new-benchmark@1", "profile": "custom-profile", "baseline": "custom-agent@1"}]}
        )
    )
    backend = LocalExperimenterBackend(path=live.parent)
    asyncio.run(
        backend.create_run(
            run=ExperimentRun.model_validate(
                {
                    "id": "optimizer-uuid",
                    "agent": "custom-agent",
                    "strategy": "experimenter",
                    "status": "completed" if completed else "running",
                    "winner_agent": "agent-1" if completed else None,
                }
            )
        )
    )
    for label, ancestor, generation, score in [
        ("agent-0", None, 0, 0.25),
        ("agent-1", "agent-0", 1, 0.75),
        ("agent-2", "agent-0", 1, 1.0),
    ]:
        candidate = {
            "label": label,
            "run_id": "optimizer-uuid",
            "generated_from": Proposal(ancestor=ancestor, description="API_KEY=private-key", kind="code-change"),
            "artifact": ResourceRef(uri="/eval-and-optimize/agents/" + label),
            "ancestor": ancestor,
            "generation": generation,
            "description": "API_KEY=private-key",
            "rewards": {
                "validation": {
                    "metrics": {"reward": score},
                    "trials": [
                        {
                            "task_id": "task-b",
                            "id": label + "-trial-1",
                            "attempt": 1,
                            "status": "completed",
                            "metrics": {"reward": {"name": "reward", "value": score}},
                        },
                        {
                            "task_id": "task-b",
                            "id": label + "-trial-2",
                            "attempt": 2,
                            "status": "failed",
                            "error": {"message": "private-key"},
                            "metrics": {},
                        },
                    ],
                }
            },
        }
        asyncio.run(backend.create_candidate(run_id="optimizer-uuid", candidate=Candidate.model_validate(candidate)))
    iteration = live.parent.parent
    (iteration / "resolved-run.yaml").write_text(
        yaml.safe_dump(
            {
                "fingerprint": "fixture-fingerprint",
                "iteration": 2,
                "started_at": "2026-09-10T00:00:00Z",
                "experimenter_checkout": {"commit": "pinned-optimizer"},
            }
        )
    )
    if completed:
        (iteration / "summary.json").write_text(
            json.dumps(
                {
                    "fingerprint": "fixture-fingerprint",
                    "iteration": 2,
                    "optimizer": {"winner_label": "agent-1"},
                    "shared_baseline": {
                        "splits": {
                            "test": {
                                "aggregate_metrics": {"reward": 0.2},
                                "evaluation": _evaluation_payload("task-c", [0.2, 0.2]),
                                "expected_trials": 2,
                                "observed_trials": 2,
                                "missing_trials": 0,
                            }
                        }
                    },
                    "winner": {
                        "aggregate_metrics": {"reward": 0.8},
                        "evaluation": _evaluation_payload("task-c", [0.8, 0.8]),
                        "expected_trials": 2,
                        "observed_trials": 2,
                        "missing_trials": 0,
                    },
                }
            )
        )
    return run_root


def test_selected_baseline_keeps_both_test_measurements(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    live = root / "new-benchmark/custom-profile/custom-agent/iterations/iteration-0002/experiment/eval-and-optimize"
    run = json.loads((live / "run.json").read_text())
    run["winner_agent"] = "agent-0"
    (live / "run.json").write_text(json.dumps(run))
    summary_path = live.parent.parent / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["optimizer"]["winner_label"] = "agent-0"
    summary_path.write_text(json.dumps(summary))
    paths = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")
    record = json.loads(paths[0].read_text())
    optimization = record["optimization"]
    assert optimization["winner"] == optimization["baseline"] == "agent-0"
    assert optimization["baseline_evaluations"]["test"]["score"] == 0.2
    assert optimization["selected_evaluations"]["test"]["score"] == 0.8
    seed = next(c for c in optimization["candidates"] if c["id"] == "agent-0")
    assert seed["evaluations"]["test"]["score"] == 0.2
    output = experiment_results.build_dashboard(tmp_path / "results", tmp_path / "site")
    compact = _dashboard_records(output)[0]["optimization"]
    assert compact["baseline_evaluations"]["test"]["score"] == 0.2
    assert compact["selected_evaluations"]["test"]["score"] == 0.8
    overview = experiment_results._dashboard_summary(record)["optimization"]
    assert overview["baseline_evaluations"]["test"]["score"] == 0.2
    assert overview["selected_evaluations"]["test"]["score"] == 0.8
    assert experiment_results.record_artifact_root(root, results_dir=tmp_path / "results") == paths
    experiment_results._exclude_dashboard_splits([record], [{"benchmark": "new-benchmark", "split": "test"}])
    assert "test" not in optimization["baseline_evaluations"]
    assert "test" not in optimization["selected_evaluations"]
    assert "test" not in seed["evaluations"]


def test_replaced_candidate_test_is_retained_as_history(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    live = root / "new-benchmark/custom-profile/custom-agent/iterations/iteration-0002/experiment/eval-and-optimize"
    path = live / "candidates/agent-1.json"
    child = json.loads(path.read_text())
    child["rewards"]["test"] = {"metrics": {"reward": 0.6}, "trials": []}
    path.write_text(json.dumps(child))
    record_path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")[0]
    optimization = json.loads(record_path.read_text())["optimization"]
    candidate = next(c for c in optimization["candidates"] if c["id"] == "agent-1")
    assert candidate["evaluation_history"]["test"][0]["score"] == 0.6
    assert candidate["evaluations"]["test"]["score"] == 0.8
    assert optimization["selected_evaluations"]["test"]["score"] == 0.8


def test_optimization_record_to_build_is_generic_and_idempotent(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    results_dir = tmp_path / "results"
    paths = experiment_results.record_artifact_root(root, results_dir=results_dir)
    assert experiment_results.record_artifact_root(root, results_dir=results_dir) == paths
    family_baseline = root / "new-benchmark/custom-profile/custom-agent/baseline/summary.json"
    family_baseline.parent.mkdir()
    family_baseline.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "splits": {"test": {"aggregate_metrics": {"reward": 0.9}, "expected_trials": 1, "observed_trials": 1}},
            }
        )
    )
    assert experiment_results.record_artifact_root(root, results_dir=results_dir) == paths
    assert len(list(results_dir.rglob("result.json"))) == 1
    record = json.loads(paths[0].read_text())
    assert "private-key" not in paths[0].read_text()
    assert record["optimization"]["winner"] == "agent-1"
    assert record["optimization"]["kind"] == "experimenter"
    candidates = {c["id"]: c for c in record["optimization"]["candidates"]}
    assert candidates["agent-1"]["parent"] == "agent-0"
    assert candidates["agent-2"]["parent"] == "agent-0"
    assert candidates["agent-1"]["evaluations"]["test"]["score"] == 0.8
    assert candidates["agent-0"]["evaluations"]["test"]["score"] == 0.2
    assert candidates["agent-1"]["evaluations"]["test"]["score"] - candidates["agent-0"]["evaluations"]["test"][
        "score"
    ] == pytest.approx(0.6)
    assert "test" not in candidates["agent-2"]["evaluations"]
    trials = candidates["agent-1"]["evaluations"]["validation"]["tasks"]
    assert [t["attempt"] for t in trials] == [1, 2]
    assert trials[1]["reward"] is None and trials[1]["outcome"] == "errored"
    assert trials[0]["input_tokens"] is None
    output = experiment_results.build_dashboard(results_dir, tmp_path / "site")
    html = output.read_text()
    embedded = _dashboard_records(output)
    assert embedded[0]["optimization"]["winner"] == "agent-1"
    assert '<option value="test" selected>Test</option>' in html
    assert "new-benchmark" in _dashboard_payload(output)["benchmarks"]
    assert "gaia2-snapshot.json" not in html
    assert "createDashboardData" in html
    assert "fetch(`./${analysis.report_path}`)" in html
    assert "Codex control" in html
    assert "AutoSaddler" in html


@pytest.mark.parametrize(
    ("strategy", "coding_agent", "expected_kind"),
    [
        ("evolutionary", False, "experimenter"),
        ("autosaddler", False, "autosaddler"),
        ("autosaddler", True, "coding-agent-control"),
    ],
)
def test_optimization_record_classifies_reported_optimizer(
    tmp_path: Path, strategy: str, coding_agent: bool, expected_kind: str
) -> None:
    root = _write_optimization_fixture(tmp_path)
    config_path = root / "new-benchmark/custom-profile/custom-agent/resolved-config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["profile"]["optimizer"] = {"strategy": strategy}
    if coding_agent:
        config["coding_agent"] = {"adapter": "codex", "model": "coding-model"}
    config_path.write_text(yaml.safe_dump(config))
    run_path = next(root.rglob("eval-and-optimize/run.json"))
    run = json.loads(run_path.read_text())
    run["strategy"] = expected_kind
    run_path.write_text(json.dumps(run))

    paths = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")
    record = json.loads(paths[0].read_text())
    assert record["optimization"]["kind"] == expected_kind
    site = experiment_results.build_dashboard(tmp_path / "results", tmp_path / "site")
    assert _dashboard_records(site)[0]["optimization"]["kind"] == expected_kind


def test_optimization_record_refreshes_older_generator_output(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    results_dir = tmp_path / "results"
    result_path = experiment_results.record_artifact_root(root, results_dir=results_dir)[0]
    stale = json.loads(result_path.read_text())
    stale["artifacts"]["generator_version"] = 1
    next(candidate for candidate in stale["optimization"]["candidates"] if candidate["id"] == "agent-1")["evaluations"][
        "validation"
    ]["score"] = 0.1
    result_path.write_text(json.dumps(stale))

    refreshed_path = experiment_results.record_artifact_root(root, results_dir=results_dir)[0]
    refreshed = json.loads(refreshed_path.read_text())

    assert refreshed_path == result_path
    assert refreshed["artifacts"]["generator_version"] == experiment_results.RESULT_GENERATOR_VERSION
    child = next(candidate for candidate in refreshed["optimization"]["candidates"] if candidate["id"] == "agent-1")
    assert child["evaluations"]["validation"]["score"] == 0.375
    assert child["evaluations"]["validation"]["score_excluding_errors"] == 0.75
    assert child["evaluations"]["validation"]["error_count"] == 1


def test_optimization_record_uses_configured_objective_metric(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    family = root / "new-benchmark/custom-profile/custom-agent"
    config_path = family / "resolved-config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["profile"]["optimizer"] = {"objective_function": [{"name": "progress", "direction": "maximize"}]}
    config_path.write_text(yaml.safe_dump(config))

    for path in (family / "iterations/iteration-0002/experiment/eval-and-optimize/candidates").glob("*.json"):
        candidate = json.loads(path.read_text())
        reward = candidate["rewards"]["validation"]
        reward["metrics"]["progress"] = 0.6
        for trial in reward["trials"]:
            trial["metrics"]["progress"] = {"name": "progress", "value": 0.6}
        path.write_text(json.dumps(candidate))

    summary_path = family / "iterations/iteration-0002/summary.json"
    summary = json.loads(summary_path.read_text())
    summary["shared_baseline"]["splits"]["test"]["aggregate_metrics"]["progress"] = 0.2
    summary["winner"]["aggregate_metrics"]["progress"] = 0.8
    summary_path.write_text(json.dumps(summary))

    result_path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")[0]
    result = json.loads(result_path.read_text())
    candidates = {candidate["id"]: candidate for candidate in result["optimization"]["candidates"]}

    assert candidates["agent-1"]["evaluations"]["validation"]["metric"] == "progress"
    assert candidates["agent-1"]["evaluations"]["validation"]["score"] == 0.6
    assert candidates["agent-1"]["evaluations"]["validation"]["tasks"][0]["reward"] == 0.6
    assert candidates["agent-0"]["evaluations"]["test"]["score"] == 0.2
    assert candidates["agent-1"]["evaluations"]["test"]["score"] == 0.8

    saved = root / "evaluations/agent-1/test/summary.json"
    saved.parent.mkdir(parents=True)
    saved.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "agent": "agent-1",
                "split": "test",
                "aggregate_metrics": {"reward": 0.1, "progress": 0.85},
                "evaluation": _evaluation_payload("task-c", [0.85], "progress"),
            }
        ),
        encoding="utf-8",
    )
    updated_path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")[0]
    updated = json.loads(updated_path.read_text(encoding="utf-8"))
    child = next(candidate for candidate in updated["optimization"]["candidates"] if candidate["id"] == "agent-1")
    assert child["evaluations"]["test"]["metric"] == "progress"
    assert child["evaluations"]["test"]["score"] == 0.85


def test_saved_split_evaluations_update_optimization_scores(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path, completed=False)
    results_dir = tmp_path / "results"
    baseline = root / "evaluations/agent-0/test/summary.json"
    candidate = root / "evaluations/agent-1/test/summary.json"
    for path, agent, reward in [(baseline, "agent-0", 0.4), (candidate, "agent-1", 0.9)]:
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "agent": agent,
                    "split": "test",
                    "aggregate_metrics": {"reward": reward},
                    "evaluation": _evaluation_payload("task-c", [reward, reward]),
                    "expected_trials": 2,
                    "observed_trials": 2,
                }
            ),
            encoding="utf-8",
        )

    path = experiment_results.record_artifact_root(root, results_dir=results_dir, include_incomplete=True)[0]
    record = json.loads(path.read_text(encoding="utf-8"))
    scores = {
        item["id"]: item["evaluations"]["test"]
        for item in record["optimization"]["candidates"]
        if "test" in item["evaluations"]
    }
    assert record["run"]["status"] == "partial"
    assert scores["agent-0"]["score"] == 0.4
    assert scores["agent-1"]["score"] == 0.9
    assert scores["agent-1"]["source"] == "standalone split evaluation"
    assert "agent-1/test" in record["optimization"]["split_evaluations_sha256"]

    updated = json.loads(candidate.read_text(encoding="utf-8"))
    updated["aggregate_metrics"]["reward"] = 0.8
    candidate.write_text(json.dumps(updated), encoding="utf-8")
    refreshed = experiment_results.record_artifact_root(root, results_dir=results_dir, include_incomplete=True)[0]
    assert refreshed != path
    assert (
        json.loads(refreshed.read_text(encoding="utf-8"))["optimization"]["candidates"][1]["evaluations"]["test"][
            "score"
        ]
        == 0.8
    )


def test_saved_split_evaluation_updates_baseline_score(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    results_dir = tmp_path / "results"
    original = experiment_results.record_artifact_root(root, results_dir=results_dir)[0]
    summary = root / "evaluations/agent-0/test/summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "agent": "agent-0",
                "split": "test",
                "aggregate_metrics": {"reward": 0.9},
                "evaluation": _evaluation_payload("digbench__p-3", [0.9, 0.9]),
                "expected_trials": 2,
                "observed_trials": 2,
            }
        ),
        encoding="utf-8",
    )

    path = experiment_results.record_artifact_root(root, results_dir=results_dir)[0]
    record = json.loads(path.read_text(encoding="utf-8"))
    assert path != original
    assert record["results"]["splits"]["test"]["primary_metric"]["value"] == 0.9
    assert record["results"]["splits"]["test"]["source"] == "standalone split evaluation"


def test_saved_split_evaluation_rejects_unknown_candidate(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    summary = root / "evaluations/unknown/test/summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps({"schema_version": 1, "agent": "unknown", "split": "test"}), encoding="utf-8")
    with pytest.raises(experiment_results.ResultError, match="unknown candidate"):
        experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")


@pytest.mark.parametrize(
    ("agent", "split", "schema_version"),
    [("wrong", "test", 1), ("agent-0", "wrong", 1), ("agent-0", "test", 2)],
    ids=["wrong-agent", "wrong-split", "wrong-schema"],
)
def test_saved_split_evaluation_rejects_mismatched_summary(
    tmp_path: Path, agent: str, split: str, schema_version: int
) -> None:
    root = _write_fixture(tmp_path)
    summary = root / "evaluations/agent-0/test/summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps({"schema_version": schema_version, "agent": agent, "split": split}), encoding="utf-8")
    with pytest.raises(experiment_results.ResultError, match="does not match its directory"):
        experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")


def test_saved_split_evaluation_requires_one_pairing(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    index = root / "index.json"
    payload = json.loads(index.read_text(encoding="utf-8"))
    payload["pairings"].append(payload["pairings"][0])
    index.write_text(json.dumps(payload), encoding="utf-8")
    summary = root / "evaluations/agent-0/test/summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps({"schema_version": 1, "agent": "agent-0", "split": "test"}), encoding="utf-8")
    with pytest.raises(experiment_results.ResultError, match="exactly one benchmark pairing"):
        experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")


def test_saved_split_evaluation_rejects_candidate_without_optimization(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    summary = root / "evaluations/agent-1/test/summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps({"schema_version": 1, "agent": "agent-1", "split": "test"}), encoding="utf-8")
    with pytest.raises(experiment_results.ResultError, match="unknown candidate"):
        experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")


def test_saved_split_evaluation_adds_first_baseline_split(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    baseline = next(root.rglob("baseline/summary.json"))
    payload = json.loads(baseline.read_text(encoding="utf-8"))
    payload.pop("splits")
    baseline.write_text(json.dumps(payload), encoding="utf-8")
    summary = root / "evaluations/agent-0/test/summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "agent": "agent-0",
                "split": "test",
                "aggregate_metrics": {"reward": 0.7},
                "evaluation": _evaluation_payload("digbench__p-3", [0.7]),
                "expected_trials": 1,
                "observed_trials": 1,
            }
        ),
        encoding="utf-8",
    )
    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")[0]
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["results"]["splits"]["test"]["primary_metric"]["value"] == 0.7


def test_optimization_backfills_only_missing_shared_baseline_splits(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    summary_path = next(root.rglob("iteration-*/summary.json"))
    summary = json.loads(summary_path.read_text())
    summary["shared_baseline"]["splits"].update(
        {
            "train": {
                "aggregate_metrics": {"reward": 0.3},
                "expected_trials": 1,
                "observed_trials": 1,
                "evaluation": _evaluation_payload("task-a", [0.3]),
            },
            "validation": {
                "aggregate_metrics": {"reward": 0.4},
                "expected_trials": 1,
                "observed_trials": 1,
            },
        }
    )
    summary_path.write_text(json.dumps(summary))

    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")[0]
    record = json.loads(path.read_text())
    baseline = next(c for c in record["optimization"]["candidates"] if c["id"] == "agent-0")

    assert {split: evaluation["score"] for split, evaluation in baseline["evaluations"].items()} == {
        "train": 0.3,
        "validation": 0.125,
        "test": 0.2,
    }
    validation = baseline["evaluations"]["validation"]
    assert len(validation["tasks"]) == 2
    assert validation["score_including_errors"] == 0.125
    assert validation["score_excluding_errors"] == 0.25
    assert validation["error_count"] == 1


def test_optimization_can_skip_oversized_trace_analysis(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    config_path = next(root.rglob("resolved-config.yaml"))
    config = yaml.safe_load(config_path.read_text())
    config["coding_agent"] = {"model": "coding-model", "reasoning_effort": "medium"}
    config_path.write_text(yaml.safe_dump(config))
    run_path = next(root.rglob("eval-and-optimize/run.json"))
    run = json.loads(run_path.read_text())
    run["strategy"] = "coding-agent-control"
    run_path.write_text(json.dumps(run))
    (root / "trace_analysis.json").write_text("x" * (experiment_results.MAX_TRACE_ANALYSIS_BYTES + 1))

    path = experiment_results.record_artifact_root(
        root,
        results_dir=tmp_path / "results",
        include_trace_analysis=False,
    )[0]
    record = json.loads(path.read_text())

    assert record["optimization"]["kind"] == "coding-agent-control"
    assert "trace_analysis" not in record["results"]
    assert "trace_analysis_sha256" not in record["artifacts"]


def test_optimization_kind_comes_from_run_entity(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    run_path = next(root.rglob("eval-and-optimize/run.json"))
    run = json.loads(run_path.read_text())
    run["strategy"] = "custom-optimizer"
    run_path.write_text(json.dumps(run))

    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")[0]

    assert json.loads(path.read_text())["optimization"]["kind"] == "custom-optimizer"


def test_incomplete_optimization_requires_explicit_recording(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path, completed=False)
    with pytest.raises(experiment_results.ResultError, match="include-incomplete"):
        experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")
    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results", include_incomplete=True)[0]
    record = json.loads(path.read_text())
    assert record["run"]["status"] == "partial"
    assert record["optimization"]["winner"] is None
    assert all("test" not in c["evaluations"] for c in record["optimization"]["candidates"])


def test_subbenchmark_groups_models_and_revisions_but_separates_tasks(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    config = yaml.safe_load(next(root.rglob("resolved-config.yaml")).read_text())
    original = experiment_results._subbenchmark(config)["id"]
    config["environment"]["AUT_MODEL_NAME"] = "another-model"
    config["baseline"]["source"]["commit"] = "another-revision"
    config["experimenter_checkout"] = {"commit": "new-optimizer"}
    config["profile"]["evaluation_attempts"] = 3
    assert experiment_results._subbenchmark(config)["id"] == original
    config["profile"]["agent_timeout_multiplier"] = 17
    config["benchmark"] = {"id": "new-benchmark", "dataset": "repackaged@2.0"}
    assert experiment_results._subbenchmark(config)["id"] == original
    config["task_ids"]["validation"] = ["another-task"]
    assert experiment_results._subbenchmark(config)["id"] != original


def test_load_results_canonicalizes_a_recorded_legacy_subbenchmark_id(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    result_path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")[0]
    record = json.loads(result_path.read_text())
    canonical_id = record["subbenchmark"]["id"]
    record["subbenchmark"]["id"] = "0" * 64
    result_path.write_text(json.dumps(record))

    loaded = experiment_results.load_results(tmp_path / "results")

    assert loaded[0]["subbenchmark"]["id"] == canonical_id
    assert "0" * 64 in loaded[0]["subbenchmark"]["aliases"]


def test_load_results_rejects_duplicate_optimization_iteration(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    results_dir = tmp_path / "results"
    first = experiment_results.record_artifact_root(root, results_dir=results_dir)[0]
    duplicate = json.loads(first.read_text())
    duplicate["run"]["id"] = "20260910T000001Z-deadbeef"
    duplicate["artifacts"]["record_digest"] = "f" * 64
    second = experiment_results._result_path(
        results_dir,
        duplicate["run"]["benchmark"],
        duplicate["run"]["profile"],
        duplicate["run"]["id"],
    )
    second.parent.mkdir(parents=True)
    second.write_text(json.dumps(duplicate))

    with pytest.raises(experiment_results.ResultError, match="Duplicate optimization run"):
        experiment_results.load_results(results_dir)


def test_optimization_validation_accepts_autosaddler_kind(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")[0]
    record = json.loads(path.read_text())
    record["optimization"]["kind"] = "autosaddler"

    experiment_results.validate_result(record)


def test_recording_identifies_autosaddler_and_its_optimizer_model(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    config_path = next(root.rglob("resolved-config.yaml"))
    config = yaml.safe_load(config_path.read_text())
    config["profile"]["optimizer"] = {
        "strategy": "autosaddler",
        "strategy_config": {"sdk_model": "gpt-autosaddler"},
    }
    config_path.write_text(yaml.safe_dump(config))

    run_path = next(root.rglob("eval-and-optimize/run.json"))
    run = json.loads(run_path.read_text())
    run["strategy"] = "autosaddler"
    run_path.write_text(json.dumps(run))

    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")[0]
    record = json.loads(path.read_text())

    assert record["optimization"]["kind"] == "autosaddler"
    assert record["optimization"]["models"]["smart"] == "gpt-autosaddler"


def test_optimization_validation_rejects_cycles_and_invalid_rewards(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")[0]
    record = json.loads(path.read_text())
    candidates = record["optimization"]["candidates"]
    next(c for c in candidates if c["id"] == "agent-0")["parent"] = "agent-1"
    with pytest.raises(experiment_results.ResultError, match="cyclic"):
        experiment_results.validate_result(record)
    next(c for c in candidates if c["id"] == "agent-0")["parent"] = None
    candidates[0]["evaluations"]["validation"]["score"] = float("nan")
    with pytest.raises(experiment_results.ResultError, match="finite"):
        experiment_results.validate_result(record)


def test_recorded_train_batch_is_not_also_exported_as_smoke(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    family = root / "new-benchmark/custom-profile/custom-agent"
    config_path = family / "resolved-config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["task_ids"]["train"] = ["task-a", "task-extra"]
    config_path.write_text(yaml.safe_dump(config))
    live = family / "iterations/iteration-0002/experiment/eval-and-optimize"
    candidate_path = live / "candidates/agent-1.json"
    candidate = json.loads(candidate_path.read_text())
    candidate["rewards"]["train"] = {
        "metrics": {"reward": 0.5},
        "trials": [
            {
                "id": "train-trial",
                "task_id": "task-a",
                "status": "completed",
                "metrics": {"reward": {"name": "reward", "value": 0.5}},
            }
        ],
    }
    candidate_path.write_text(json.dumps(candidate))
    for suffix, task in [("batch", "task-a"), ("smoke", "task-extra")]:
        folder = live / "results" / ("agent-1-train-subset-1-" + suffix)
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text(json.dumps({"envelope": {"tasks": [{"task_id": task}]}}))
    job = folder / "artifacts/results/job"
    for task in ("task-extra", "out-of-scope"):
        trial = job / (task + "__0")
        trial.mkdir(parents=True)
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "id": "opaque-id",
                    "trial_name": trial.name,
                    "verifier_result": {"rewards": {"reward": 0.75}},
                    "agent_result": {"n_input_tokens": 5, "n_output_tokens": 2},
                }
            )
        )
    (job.parent / "not-a-job").touch()
    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")[0]
    child = next(c for c in json.loads(path.read_text())["optimization"]["candidates"] if c["id"] == "agent-1")
    assert [s["task_ids"] for s in child["smoke"]] == [["task-extra"]]
    subset = child["smoke"][0]
    assert subset["score"] == 0.75
    assert subset["observed_trials"] == 1
    assert subset["tasks"][0]["trial_id"] == "task-extra__0"
    assert subset["tasks"][0]["input_tokens"] == 5
    assert (
        subset["tasks"][0]["source_result_sha256"]
        == hashlib.sha256((job / "task-extra__0/result.json").read_bytes()).hexdigest()
    )


def test_repository_artifacts_use_build_revision_without_git_in_ci(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiment_results, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(experiment_results, "DEFAULT_RESULTS_DIR", tmp_path / "results")
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv("CI_COMMIT_SHA", "a" * 40)
    monkeypatch.setenv("CI_PROJECT_URL", "https://gitlab.example/team/project")
    (tmp_path / "contract.yaml").write_text("name: example\n")

    def unexpected_git(*args: object, **kwargs: object) -> None:
        raise AssertionError("The Pages image does not need Git")

    monkeypatch.setattr(experiment_results.subprocess, "check_output", unexpected_git)
    context = experiment_results._repository_context(
        [
            {"source": {"config_path": "contract.yaml"}},
            {"source": {"config_path": "missing.yaml"}},
            {"source": {"config_path": "../outside.yaml"}},
        ]
    )
    assert context["revision"] == "a" * 40
    assert context["paths"] == ["contract.yaml"]
    assert context["records"] == {}


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({"CI_PROJECT_URL": "https://gitlab.example/team/project"}, "https://gitlab.example/team/project"),
        (
            {"GITHUB_SERVER_URL": "https://github.example/", "GITHUB_REPOSITORY": "team/project"},
            "https://github.example/team/project",
        ),
        ({}, "https://github.com/NVIDIA-NeMo/labs-agent-experimenter"),
    ],
    ids=["gitlab", "github-actions", "default"],
)
def test_repository_url_follows_ci_provider(
    monkeypatch: pytest.MonkeyPatch, environment: dict[str, str], expected: str
) -> None:
    for name in ("CI_PROJECT_URL", "GITHUB_SERVER_URL", "GITHUB_REPOSITORY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    assert experiment_results._repository_url() == expected


@pytest.mark.parametrize("in_ci", [True, False], ids=["pages", "local-build"])
def test_config_links_use_existing_repository_paths_without_changing_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_ci: bool
) -> None:
    monkeypatch.setattr(experiment_results, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("CI", "true" if in_ci else "")
    monkeypatch.setenv("CI_COMMIT_SHA", "a" * 40)
    current = "experiments/example.yaml"
    config = tmp_path / current
    config.parent.mkdir(parents=True)
    config.write_text("name: example\n")
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-m",
            "test: add config",
        ],
        check=True,
        capture_output=True,
    )
    records = [{"source": {"config_path": path}} for path in [current, "benchmarks/configs/retired.yaml"]]
    before = json.dumps(records, sort_keys=True)
    context = experiment_results._repository_context(records)
    assert context["paths"] == [current]
    assert json.dumps(records, sort_keys=True) == before


def test_trace_analysis_publishes_only_cited_evidence(tmp_path: Path) -> None:
    """The catalog doubles as the coverage ledger, so it carries one entry per extracted
    candidate while findings cite only a few. Publishing every entry is what pushes a long
    run past the size limit; the dashboard resolves entries only by reference, so the
    uncited ones are unreachable. Pruning them must not touch the coverage counts."""
    run_root = _write_fixture(tmp_path)
    analysis = _trace_analysis_fixture()
    uncited = max(entry["ref"] for entry in analysis["evidence_catalog"])
    cited = {reference for finding in analysis["findings"] for reference in finding["evidence_refs"]}
    assert uncited not in cited, "fixture must contain an uncited catalog entry"
    (run_root / "trace_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")

    result_path = experiment_results.record_artifact_root(run_root, results_dir=tmp_path / "results")[0]
    published = json.loads(result_path.with_name("trace_analysis.json").read_text(encoding="utf-8"))

    assert [entry["ref"] for entry in published["evidence_catalog"]] == sorted(cited)
    assert published["coverage"]["extracted_candidate_count"] == analysis["coverage"]["extracted_candidate_count"]
    assert published["findings"] == analysis["findings"]


def test_optimization_preserves_trace_analysis_on_reimport(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    analysis = _trace_analysis_fixture()
    (root / "trace_analysis.json").write_text(json.dumps(analysis))
    results_dir = tmp_path / "results"
    path = experiment_results.record_artifact_root(root, results_dir=results_dir)[0]
    result = json.loads(path.read_text())
    assert result["results"]["trace_analysis"]["finding_count"] == 2
    published = json.loads(path.with_name("trace_analysis.json").read_text())
    assert published == _published_trace_analysis(analysis)
    assert published["coverage"] == analysis["coverage"]
    analysis["summary"]["headline"] = "Refreshed optimization trace report"
    (root / "trace_analysis.json").write_text(json.dumps(analysis))
    assert experiment_results.record_artifact_root(root, results_dir=results_dir) == [path]
    assert json.loads(path.read_text())["results"]["trace_analysis"]["headline"] == analysis["summary"]["headline"]
    site = tmp_path / "site"
    experiment_results.build_dashboard(results_dir, site)
    assert json.loads(
        (site / "reports" / result["run"]["id"] / "trace_analysis.json").read_text()
    ) == _published_trace_analysis(analysis)


@pytest.mark.parametrize("include_incomplete", [False, True])
@pytest.mark.parametrize("corruption", ["ownership", "filename", "parent", "cycle", "schema", "run"])
def test_record_rejects_corrupt_current_optimizer_records(
    tmp_path: Path, include_incomplete: bool, corruption: str
) -> None:
    root = _write_optimization_fixture(tmp_path)
    live = next(root.rglob("eval-and-optimize/run.json")).parent
    path = live / "candidates/agent-1.json"
    candidate = json.loads(path.read_text())
    if corruption == "ownership":
        candidate["run_id"] = "different-run"
    elif corruption == "filename":
        path.rename(path.with_name("wrong.json"))
        path = path.with_name("wrong.json")
    elif corruption in {"parent", "cycle"}:
        parent = "agent-999" if corruption == "parent" else "agent-1"
        candidate["ancestor"] = candidate["generated_from"]["ancestor"] = parent
    elif corruption == "schema":
        candidate["description"] = "mismatched private-key"
    else:
        run_path = live / "run.json"
        run = json.loads(run_path.read_text())
        run["status"] = "invalid"
        run_path.write_text(json.dumps(run))
    path.write_text(json.dumps(candidate))
    results = tmp_path / "results"
    with pytest.raises(experiment_results.ResultError) as error:
        experiment_results.record_artifact_root(root, results_dir=results, include_incomplete=include_incomplete)
    assert "private-key" not in str(error.value)
    assert not list(results.rglob("result.json"))


def test_completed_optimizer_without_heldout_is_partial(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    next(root.rglob("iterations/iteration-0002/summary.json")).unlink()
    with pytest.raises(experiment_results.ResultError, match="held-out"):
        experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")
    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results", include_incomplete=True)[0]
    record = json.loads(path.read_text())
    assert record["run"]["status"] == "partial"
    assert record["optimization"]["recorded_status"] == "completed"


def test_optimizer_record_preserves_attempt_metadata_without_changing_identity(tmp_path: Path) -> None:
    root = _write_optimization_fixture(tmp_path)
    results = tmp_path / "results"
    original = experiment_results.record_artifact_root(root, results_dir=results)[0]
    updated = experiment_results.record_artifact_root(
        root,
        results_dir=results,
        started_at="2026-09-11T00:00:00Z",
        finished_at="2026-09-11T01:00:00Z",
        exit_code=0,
        launcher="experimenter benchmark",
    )[0]
    assert updated == original
    run = json.loads(updated.read_text())["run"]
    assert run["started_at"] == "2026-09-10T00:00:00Z"
    assert run["finished_at"] == "2026-09-11T01:00:00Z"
    assert run["benchmark_exit_code"] == 0
    assert run["launcher"] == "experimenter benchmark"


def test_results_cli_records_validates_and_builds_dashboard(tmp_path: Path) -> None:
    import typer
    from typer.testing import CliRunner

    from benchmarks.commands import register_commands

    root = _write_fixture(tmp_path)
    destination = tmp_path / "published"
    app = typer.Typer()
    register_commands(app)
    runner = CliRunner()
    arguments = [
        "benchmark",
        "record",
        str(root),
        "--results-dir",
        str(destination),
        "--launcher",
        "fixture.sh",
        "--started-at",
        "2026-10-01T00:00:00Z",
        "--finished-at",
        "2026-10-01T00:01:00Z",
        "--exit-code",
        "7",
    ]
    for _ in range(2):
        recorded = runner.invoke(app, arguments)
        assert recorded.exit_code == 0, recorded.output
    paths = list(destination.rglob("result.json"))
    assert len(paths) == 1
    run = json.loads(paths[0].read_text())["run"]
    assert run["launcher"] == "fixture.sh"
    assert run["finished_at"] == "2026-10-01T00:01:00Z"
    assert run["benchmark_exit_code"] == 7
    validated = runner.invoke(app, ["benchmark", "results", "validate", "--results-dir", str(destination)])
    assert validated.exit_code == 0, validated.output
    assert "Validated 1 durable result(s)" in validated.output
    output = tmp_path / "dashboard"
    built = runner.invoke(app, ["benchmark", "dashboard", "--results-dir", str(destination), "--output", str(output)])
    assert built.exit_code == 0, built.output
    assert (output / "index.html").is_file()
    assert len(_dashboard_records(output / "index.html")) == 1


def test_results_cli_backfills_and_rejects_invalid_summaries(tmp_path: Path) -> None:
    import typer
    from typer.testing import CliRunner

    from benchmarks.commands import register_commands

    root = _write_fixture(tmp_path)
    destination = tmp_path / "published"
    app = typer.Typer()
    register_commands(app)
    runner = CliRunner()
    imported = runner.invoke(app, ["benchmark", "results", "backfill", str(root), "--results-dir", str(destination)])
    assert imported.exit_code == 0, imported.output
    record = next(destination.rglob("result.json"))
    record.write_text("{}")
    for command in (["results", "validate"], ["dashboard", "--output", str(tmp_path / "invalid-dashboard")]):
        failed = runner.invoke(app, ["benchmark", *command, "--results-dir", str(destination)])
        assert failed.exit_code == 1, failed.output
        assert "Error:" in failed.output
    assert not (tmp_path / "invalid-dashboard").exists()


def test_results_cli_enriches_only_matching_optimization_artifacts(tmp_path: Path) -> None:
    import typer
    from typer.testing import CliRunner

    from benchmarks.commands import register_commands

    root = _write_optimization_fixture(tmp_path)
    family = root / "new-benchmark/custom-profile/custom-agent"
    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "published")[0]
    before = json.loads(path.read_text())
    app = typer.Typer()
    register_commands(app)
    runner = CliRunner()
    enriched = runner.invoke(app, ["benchmark", "results", "enrich-usage", str(path), str(family)])
    assert enriched.exit_code == 0, enriched.output
    after = json.loads(path.read_text())
    assert after["run"] == before["run"]
    assert after["optimization"]["winner"] == before["optimization"]["winner"]
    assert after["optimization"]["candidates"] == before["optimization"]["candidates"]
    assert "usage" in after
    (family / "resolved-config.yaml").write_text("changed: true\n")
    previous = path.read_bytes()
    rejected = runner.invoke(app, ["benchmark", "results", "enrich-usage", str(path), str(family)])
    assert rejected.exit_code == 1
    assert path.read_bytes() == previous


def test_merged_usage_recovery_commands_preserve_result_identity(tmp_path: Path) -> None:
    import typer
    from typer.testing import CliRunner

    from benchmarks.commands import register_commands

    app = typer.Typer()
    register_commands(app)
    runner = CliRunner()
    root = _write_fixture(tmp_path)
    family = root / "digbench/digbench-nooa-lightning/digbench-nooa"
    for trial_path in (family / "baseline/results").glob("*/trial-*/result.json"):
        raw = json.loads(trial_path.read_text())
        raw.update(
            id=raw["trial_name"],
            config={"task": {"path": "digbench__p-3"}},
            agent_result={"n_input_tokens": 10, "n_output_tokens": 2},
        )
        trial_path.write_text(json.dumps(raw))
    path = experiment_results.record_artifact_root(root, results_dir=tmp_path / "published")[0]
    before = json.loads(path.read_text())
    enriched = runner.invoke(app, ["benchmark", "results", "enrich-baseline-usage", str(path), str(family)])
    assert enriched.exit_code == 0, enriched.output
    after = json.loads(path.read_text())
    assert after["run"] == before["run"]
    assert after["results"] == before["results"]
    assert len(after["usage"]["rows"]) == 3
    assert all(row["total_tokens"] == 12 for row in after["usage"]["rows"])

    optimization = _write_optimization_fixture(tmp_path)
    path = experiment_results.record_artifact_root(optimization, results_dir=tmp_path / "published")[0]
    previous = tmp_path / "previous.json"
    previous.write_bytes(path.read_bytes())
    before = json.loads(path.read_text())
    restored = runner.invoke(app, ["benchmark", "results", "restore-usage", str(path), str(previous)])
    assert restored.exit_code == 0, restored.output
    after = json.loads(path.read_text())
    assert after["run"] == before["run"]
    assert after["optimization"] == before["optimization"]
    assert after["usage"]["restored_from"]["result_sha256"] == experiment_results._sha256(previous)
    invalid = json.loads(previous.read_text())
    invalid["run"]["id"] = "foreign-submission"
    previous.write_text(json.dumps(invalid))
    snapshot = path.read_bytes()
    rejected = runner.invoke(app, ["benchmark", "results", "restore-usage", str(path), str(previous)])
    assert rejected.exit_code == 1
    assert path.read_bytes() == snapshot


@pytest.mark.parametrize("role", ["rationalizer", "code_change_proposer", "trace_root_cause_analyzer"])
def test_publication_preserves_explicit_component_connection(tmp_path: Path, role: str) -> None:
    root = _write_optimization_fixture(tmp_path)
    config_path = root / "new-benchmark/custom-profile/custom-agent/resolved-config.yaml"
    config = yaml.safe_load(config_path.read_text())
    rationalizer = {
        "model": "astra",
        "endpoint": "https://astra.example/v1",
        "client": "responses",
        "reasoning_effort": "high",
        "backend_format": "OPENAI_CHAT",
        "api_key_env": "ASTRA_TEST_KEY",
    }
    config["optimizer_models"][role] = rationalizer
    config_path.write_text(yaml.safe_dump(config))
    paths = experiment_results.record_artifact_root(root, results_dir=tmp_path / "results")
    record = json.loads(paths[0].read_text())
    published = record["optimization"]["models"][role]
    for key in ("model", "endpoint", "client", "reasoning_effort", "backend_format"):
        assert published[key] == rationalizer[key]
