# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the finalized three-attempt DABstep test comparison."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

RESULT_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiments/results/dabstep/20261001T085830Z-dabstep-langchain-deepseek-v4-flash-terra-consolidation-fc9b95f9"
)
TASK_COUNT = 394
ATTEMPTS = 3


def test_dabstep_finalized_repeats_have_complete_distinct_trial_evidence() -> None:
    """The final comparison has three traceable scored slots per shared task."""
    evidence_path = RESULT_DIR / "verified-test-repeats.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    result = json.loads((RESULT_DIR / "result.json").read_text(encoding="utf-8"))

    assert evidence["schema_version"] == 1
    assert evidence["benchmark"] == "dabstep@2.1"
    assert evidence["model"] == result["run"]["model"] == "nvidia/deepseek-ai/deepseek-v4-flash"
    assert evidence["endpoint"] == "https://inference-api.nvidia.com/v1"
    assert evidence["split"] == "test"
    assert evidence["task_count"] == TASK_COUNT
    assert evidence["baseline"]["agent_sha256"] != evidence["winner"]["agent_sha256"]
    assert (
        hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        == result["artifacts"]["additive_evidence_sha256"][evidence_path.name]
    )
    assert "answer_retries" not in result["results"]

    common_task_ids = set(result["subbenchmark"]["protocol"]["task_ids"]["test"])
    assert len(common_task_ids) == TASK_COUNT
    assert (
        evidence["task_ids_sha256"] == hashlib.sha256(("\n".join(sorted(common_task_ids)) + "\n").encode()).hexdigest()
    )

    all_replacements = []
    for role in ("baseline", "winner"):
        record = evidence[role]
        configs = record["source_job_configs"]
        assert configs[f"heldout-{role}"]["concurrency"] == 10
        assert configs[f"heldout-{role}-n3-add2"]["concurrency"] == 50
        if role == "winner":
            assert configs["heldout-winner-missing-answer-r1"]["concurrency"] == 10
            assert configs["heldout-winner-missing-answer-r2"]["concurrency"] == 10
            assert configs["heldout-winner-execution-r1"]["concurrency"] == 1
        repetitions = record["repetitions"]
        assert len(repetitions) == ATTEMPTS
        assert [item["attempt"] for item in repetitions] == [1, 2, 3]
        trial_ids = set()
        all_rewards = []
        all_errors = 0
        source_jobs = Counter()
        for repetition in repetitions:
            trials = repetition["trials"]
            assert len(trials) == TASK_COUNT
            assert {item["task_id"] for item in trials} == common_task_ids
            ids = {item["trial_id"] for item in trials}
            assert len(ids) == TASK_COUNT
            assert not trial_ids.intersection(ids)
            trial_ids.update(ids)
            rewards = [float(item["reward"] or 0) for item in trials]
            all_rewards.extend(rewards)
            errors = sum(item["error_type"] is not None for item in trials)
            all_errors += errors
            assert math.isclose(sum(rewards), repetition["reward_sum"], abs_tol=1e-12)
            assert math.isclose(sum(rewards) / TASK_COUNT, repetition["mean_reward"], abs_tol=1e-12)
            assert errors == repetition["error_count"]
            for item in trials:
                assert 0 <= float(item["reward"] or 0) <= 1
                assert len(item["trial_result_sha256"]) == 64
                assert item["source_job"] in configs
                source_jobs[item["source_job"]] += 1
                superseded = item["superseded_trial"]
                if superseded is not None:
                    assert role == "winner" and repetition["attempt"] in (2, 3)
                    assert (
                        item["source_job"].startswith("heldout-winner-missing-answer-r")
                        or item["source_job"] == "heldout-winner-execution-r1"
                    )
                    assert superseded["reward"] == 0
                    assert len(superseded["trial_result_sha256"]) == 64
                    assert superseded["reason"] in {"missing_file", "empty_answer", "agent_timeout", "process_exit_137"}
                    if superseded["reason"] == "agent_timeout":
                        assert superseded["error_type"] == "AgentTimeoutError"
                    elif superseded["reason"] == "process_exit_137":
                        assert superseded["agent_returncode"] == 137
                    else:
                        assert superseded["answer_status"] == superseded["reason"]
                    all_replacements.append((item, superseded))
        mean = sum(all_rewards) / (TASK_COUNT * ATTEMPTS)
        assert math.isclose(mean, record["repetition_mean"], abs_tol=1e-12)
        assert math.isclose(mean, record["summary"]["mean_reward"], abs_tol=1e-12)
        assert record["summary"]["observed_trials"] == TASK_COUNT * ATTEMPTS
        assert record["summary"]["harness_error_count"] == all_errors
        assert source_jobs == record["summary"]["source_jobs"]

    assert len(all_replacements) == evidence["finalization_provenance"]["winner"]["selected_slot_count"] == 39
    assert len({item[0]["trial_id"] for item in all_replacements}) == len(all_replacements)
    assert len({item[1]["trial_id"] for item in all_replacements}) == len(all_replacements)
    assert (
        Counter(item[1]["reason"] for item in all_replacements)
        == evidence["finalization_provenance"]["winner"]["selection_counts"]
    )
    assert math.isclose(
        sum(float(item[0]["reward"] or 0) for item in all_replacements),
        evidence["finalization_provenance"]["winner"]["replacement_reward_sum"],
        abs_tol=1e-12,
    )
    repeated = result["results"]["repeated_test"]
    assert repeated["task_count"] == TASK_COUNT
    assert repeated["attempts"] == ATTEMPTS
    assert math.isclose(repeated["baseline_mean"], evidence["baseline"]["repetition_mean"])
    assert math.isclose(repeated["winner_mean"], evidence["winner"]["repetition_mean"])
    assert math.isclose(repeated["mean_reward_delta"], evidence["comparison"]["mean_reward_delta"])
