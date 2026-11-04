# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from experimenter.entities import Candidate, EvaluationResult, MetricResult, ResourceRef, TrialResult

SKILLS_ROOT = Path(__file__).parents[2] / "src" / "experimenter" / "skills" / "experimenter-codex"


def _module(name: str, filename: str):
    script = SKILLS_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _candidate() -> dict:
    return {
        "run_id": "run",
        "label": "agent-1",
        "ancestor": "agent-0",
        "generation": 1,
        "generated_from": {"ancestor": "agent-0", "description": "fix", "kind": "code-change", "payload": {}},
        "description": "fix",
        "artifact": {"uri": "file:///run/workspace/agents/agent-1", "description": "candidate"},
        "rewards": {},
    }


def _evaluation() -> EvaluationResult:
    return EvaluationResult(
        id="agent-1-validation",
        aggregate_metrics={"reward": 0.5},
        trials=[
            TrialResult(
                id="trial-a",
                task_id="dabstep-0001",
                status="completed",
                trace=ResourceRef(uri="file:///run/workspace/run/eval-and-optimize/results/a", description="trace"),
                metrics={"reward": MetricResult(name="reward", value=1.0)},
            ),
            TrialResult(id="trial-b", task_id="dabstep-0002", status="failed"),
        ],
        metadata={
            "trial_counts": {"total": 2, "completed": 1, "errors": 1},
            "reward_metrics": {"including_errors": 0.5, "excluding_errors": 1.0},
            "job_dir": "/must/not/leak",
        },
    )


class StateIoTest(unittest.TestCase):
    def setUp(self) -> None:
        self.state_io = _module("skill_state_io", "state_io.py")

    def test_harness_result_becomes_an_entity_compatible_reward(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            directory = Path(temporary_dir)
            candidate_path = directory / "agent-1.json"
            result_path = directory / "0003-validation.json"
            candidate_path.write_text(json.dumps(_candidate()))
            result_path.write_text(_evaluation().model_dump_json())

            self.state_io.write_reward(candidate_path, result_path, channel="validation")

            candidate = Candidate.model_validate_json(candidate_path.read_text())
        record = candidate.rewards["validation"]
        self.assertEqual(record.metrics, {"reward": 0.5})
        self.assertEqual([trial.id for trial in record.trials], ["trial-a", "trial-b"])
        trace = record.trials[0].trace
        assert trace is not None
        self.assertEqual(trace.uri, "file:///run/workspace/run/eval-and-optimize/results/a")
        self.assertEqual(
            record.metadata,
            {
                "eval_path": "experimenter-codex-harness",
                "trial_counts": {"total": 2, "completed": 1, "errors": 1},
                "reward_metrics": {"including_errors": 0.5, "excluding_errors": 1.0},
            },
        )

    def test_write_reward_refuses_a_second_write(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            directory = Path(temporary_dir)
            candidate_path = directory / "candidate.json"
            result_path = directory / "result.json"
            candidate_path.write_text(json.dumps(_candidate()))
            result_path.write_text(json.dumps({"aggregate_metrics": {}, "trials": []}))
            self.state_io.write_reward(candidate_path, result_path, channel="validation")
            with self.assertRaisesRegex(ValueError, "may not be overwritten"):
                self.state_io.write_reward(candidate_path, result_path, channel="validation")

    def test_batch_mode_replaces_only_the_train_channel(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            directory = Path(temporary_dir)
            candidate_path = directory / "candidate.json"
            first, second = directory / "first.json", directory / "second.json"
            candidate_path.write_text(json.dumps(_candidate()))
            first.write_text(json.dumps({"aggregate_metrics": {"reward": 0.0}, "trials": []}))
            second.write_text(json.dumps({"aggregate_metrics": {"reward": 1.0}, "trials": []}))
            self.state_io.write_reward(candidate_path, first, channel="train")
            self.state_io.write_reward(candidate_path, second, channel="train", replace=True)
            self.assertEqual(json.loads(candidate_path.read_text())["rewards"]["train"]["metrics"], {"reward": 1.0})
            with self.assertRaisesRegex(ValueError, "only the train channel"):
                self.state_io.write_reward(candidate_path, second, channel="validation", replace=True)

    def test_a_failed_evaluation_is_recorded_as_the_standard_loop_records_it(self) -> None:
        """``_evaluate_agent`` gives up with an empty result carrying the error's type name."""
        from experimenter.entities import RewardRecord

        with tempfile.TemporaryDirectory() as temporary_dir:
            candidate_path = Path(temporary_dir) / "agent-1.json"
            candidate_path.write_text(json.dumps(_candidate()))

            self.state_io.write_reward(candidate_path, None, channel="validation", failed="TimeoutError")

            candidate = Candidate.model_validate_json(candidate_path.read_text())
        standard = EvaluationResult(
            id="agent-1-validation-evaluation-unavailable", metadata={"infrastructure_error": "TimeoutError"}
        )
        expected = RewardRecord(
            metrics={k: float(v) for k, v in standard.aggregate_metrics.items()},
            trials=list(standard.trials),
            metadata=dict(standard.metadata),
        )
        self.assertEqual(candidate.rewards["validation"], expected)

    def test_a_failed_evaluation_is_refused_for_the_baseline_and_needs_one_outcome(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            directory = Path(temporary_dir)
            candidate_path, result_path = directory / "agent-0.json", directory / "result.json"
            candidate_path.write_text(json.dumps({**_candidate(), "label": "agent-0", "ancestor": None}))
            result_path.write_text(json.dumps({"aggregate_metrics": {}, "trials": []}))
            with self.assertRaisesRegex(ValueError, "baseline"):
                self.state_io.write_reward(candidate_path, None, channel="validation", failed="TimeoutError")
            with self.assertRaisesRegex(ValueError, "either"):
                self.state_io.write_reward(candidate_path, result_path, channel="validation", failed="TimeoutError")
            with self.assertRaisesRegex(ValueError, "either"):
                self.state_io.write_reward(candidate_path, None, channel="validation")
            self.assertEqual(json.loads(candidate_path.read_text())["rewards"], {})

    def test_write_reward_refuses_a_record_without_a_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            directory = Path(temporary_dir)
            candidate_path = directory / "candidate.json"
            result_path = directory / "result.json"
            candidate_path.write_text(json.dumps({"label": "agent-1", "rewards": {}}))
            result_path.write_text(json.dumps({"aggregate_metrics": {}, "trials": []}))
            with self.assertRaisesRegex(ValueError, "Invalid candidate record"):
                self.state_io.write_reward(candidate_path, result_path, channel="train")


class ParetoRankTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ranker = _module("skill_pareto_rank", "pareto_rank.py")

    def test_rank_excludes_missing_scores_and_finds_front(self) -> None:
        candidates = [
            {"label": "agent-0", "rewards": {"validation": {"metrics": {"reward": 0.3, "shape_ok": 1.0}}}},
            {"label": "agent-1", "rewards": {"validation": {"metrics": {"reward": 1.0, "shape_ok": 1.0}}}},
            {"label": "agent-2", "rewards": {"validation": {"metrics": {"reward": 1.0}}}},
        ]
        result = self.ranker.rank(candidates, [("reward", "maximize"), ("shape_ok", "maximize")])
        self.assertEqual(result["pareto_front"], ["agent-1"])
        self.assertEqual(result["missing_objectives"], {"agent-2": ["shape_ok"]})
