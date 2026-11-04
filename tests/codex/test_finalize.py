# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Finalize leaves a valid ExperimentRun with a winner and audits what the agent cannot write."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from experimenter.codex import finalize as finalize_module
from experimenter.codex.harness import EvaluationLedger, HarnessConfig, SplitConfig
from experimenter.codex.layout import RunLayout
from experimenter.entities import Candidate, ExperimentRun


def _layout(tmp_path: Path) -> RunLayout:
    layout = RunLayout.at(tmp_path / "run")
    layout.create()
    for label in ("agent-0", "agent-1", "agent-2"):
        (layout.agents_root / label).mkdir()
    (layout.train_tasks / "t1").mkdir(parents=True)
    layout.validation_tasks.mkdir(parents=True)
    layout.harness_token.write_text("t\n")
    layout.harness_config.write_text(
        HarnessConfig(
            output=layout.output,
            agents_root=layout.agents_root,
            state_root=layout.evaluator / "state",
            work_root=layout.evaluator / "work",
            splits={
                "train": SplitConfig(dataset_dir=layout.train_tasks, held_out=False),
                "validation": SplitConfig(dataset_dir=layout.validation_tasks, held_out=True),
            },
            port=1,
            token_file=layout.harness_token,
        ).model_dump_json()
    )
    layout.prepared.write_text(
        json.dumps({"schema_version": 1, "agent": "/src/agent", "config": {"max_rounds": 5}, "strategy": "x"})
    )
    (layout.run_dir / "candidates").mkdir(parents=True)
    return layout


def _candidate(layout: RunLayout, label: str, *, reward: float | None, ancestor: str | None = "agent-0") -> None:
    description = "baseline" if ancestor is None else f"change {label}"
    record: dict[str, Any] = {
        "run_id": "run-1",
        "label": label,
        "ancestor": ancestor,
        "generation": 0 if ancestor is None else 1,
        "generated_from": {"ancestor": ancestor, "description": description, "kind": "code-change", "payload": {}},
        "description": description,
        "artifact": {"uri": "file:///elsewhere", "description": "candidate"},
        "rewards": {} if reward is None else {"validation": {"metrics": {"reward": reward}}},
    }
    (layout.run_dir / "candidates" / f"{label}.json").write_text(json.dumps(record))


def _loop_run(layout: RunLayout, **fields: Any) -> None:
    document = {"id": "run-1", "agent": "a", "strategy": "experimenter-codex", "status": "running", **fields}
    (layout.run_dir / "run.json").write_text(json.dumps(document))


def _run(layout: RunLayout) -> ExperimentRun:
    return ExperimentRun.model_validate_json((layout.run_dir / "run.json").read_text())


def test_finalize_keeps_the_winner_the_loop_selected(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    _candidate(layout, "agent-0", reward=0.5, ancestor=None)
    _candidate(layout, "agent-1", reward=0.9)
    _candidate(layout, "agent-2", reward=0.6)
    _loop_run(layout, status="completed", winner_agent="agent-2", runtime_metadata={"stop_reason": "converged"})

    report = finalize_module.finalize(layout)

    run = _run(layout)
    assert (report["winner"], run.winner_agent, run.status) == ("agent-2", "agent-2", "completed")
    assert run.id == "run-1" and run.strategy == "experimenter-codex"
    assert run.runtime_metadata["stop_reason"] == "converged"
    assert run.config_snapshot == {"max_rounds": 5} and run.progress_total == 5
    assert "selected by the loop" in report["summary"]


def test_a_candidate_limited_run_reports_its_progress_in_candidates(tmp_path: Path) -> None:
    """As NOOA does: built candidates of max_candidates, the baseline excluded."""
    layout = _layout(tmp_path)
    prepared = json.loads(layout.prepared.read_text())
    layout.prepared.write_text(json.dumps({**prepared, "config": {"max_rounds": None, "max_candidates": 30}}))
    for label, reward in (("agent-0", 0.5), ("agent-1", 0.6), ("agent-2", 0.7)):
        _candidate(layout, label, reward=reward, ancestor=None if label == "agent-0" else "agent-0")
    _loop_run(layout, status="completed", winner_agent="agent-2", progress_completed=4)

    finalize_module.finalize(layout)

    run = _run(layout)
    assert (run.progress_completed, run.progress_total, run.progress_unit) == (2, 30, "candidate")


def test_finalize_falls_back_to_the_best_validation_reward_when_the_loop_was_stopped(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    _candidate(layout, "agent-0", reward=0.5, ancestor=None)
    _candidate(layout, "agent-1", reward=0.9)
    _candidate(layout, "agent-2", reward=0.9)
    _loop_run(layout, winner_agent="agent-2")

    report = finalize_module.finalize(layout)

    assert report["winner"] == "agent-1"  # tied with agent-2; the oldest wins
    assert "fallback" in report["summary"] and "did not record a stop reason" in report["summary"]


def test_finalize_creates_a_baseline_when_nothing_was_recorded(tmp_path: Path) -> None:
    layout = _layout(tmp_path)

    report = finalize_module.finalize(layout)

    baseline = Candidate.model_validate_json((layout.run_dir / "candidates" / "agent-0.json").read_text())
    assert report["winner"] == "agent-0" and baseline.is_baseline
    assert baseline.run_id == _run(layout).id


def test_finalize_pins_artifacts_and_repairs_only_a_drifted_description(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    _candidate(layout, "agent-0", reward=0.5, ancestor=None)
    _candidate(layout, "agent-1", reward=0.9)
    path = layout.run_dir / "candidates" / "agent-1.json"
    drifted = json.loads(path.read_text())
    drifted["description"] = "my own summary"
    path.write_text(json.dumps(drifted))
    broken = json.loads(path.read_text())
    broken["ancestor"] = "agent-7"
    (layout.run_dir / "candidates" / "agent-2.json").write_text(json.dumps({**broken, "label": "agent-2"}))

    report = finalize_module.finalize(layout)

    repaired = Candidate.model_validate_json(path.read_text())
    assert repaired.description == "change agent-1"
    assert repaired.artifact.uri == (layout.agents_root / "agent-1").as_uri()
    assert "agent-2" in report["summary"] and report["winner"] == "agent-1"


def test_finalize_waits_for_harness_work(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    EvaluationLedger(layout.evaluator / "state").write(
        {"status": "running", "split": "validation", "candidate": "agent-1", "invocation": 1}
    )

    with pytest.raises(RuntimeError, match="evaluation 1"):
        finalize_module.finalize(layout)


def _session(layout: RunLayout, name: str, *events: dict[str, Any]) -> None:
    path = layout.codex_home / "sessions" / "2026" / "10" / "20" / f"rollout-{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(event) + "\n" for event in events))


def _turn(layout: RunLayout, *, sandbox: str = "workspace-write", network: bool = False, deny: bool = True) -> dict:
    entries = [{"path": {"type": "path", "path": str(layout.workspace)}, "access": "write"}]
    if deny:
        entries += [
            {"path": {"type": "path", "path": str(layout.held_out)}, "access": "deny"},
            {"path": {"type": "path", "path": str(layout.evaluator)}, "access": "deny"},
        ]
    return {
        "type": "turn_context",
        "payload": {
            "model": "gpt-x",
            "approval_policy": "never",
            "sandbox_policy": {"type": sandbox, "network_access": network},
            "permission_profile": {"type": "managed", "file_system": {"type": "restricted", "entries": entries}},
        },
    }


def _tokens(total: int) -> dict:
    usage = {
        "input_tokens": total,
        "cached_input_tokens": total // 2,
        "output_tokens": 10,
        "reasoning_output_tokens": 4,
    }
    return {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": usage}}}


def test_the_session_audit_reads_confinement_escalations_and_usage(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    meta = {"type": "session_meta", "payload": {"id": "main", "cli_version": "0.144.4"}}
    _session(layout, "main", meta, _turn(layout), _tokens(100), _tokens(250))
    escalation = {
        "type": "response_item",
        "payload": {
            "type": "function_call",
            "name": "shell",
            "arguments": '{"sandbox_permissions": "require_escalated"}',
        },
    }
    sub = {"type": "session_meta", "payload": {"id": "sub", "cli_version": "0.144.4"}}
    _session(layout, "sub", sub, _turn(layout, sandbox="danger-full-access"), escalation, _tokens(40))
    _session(layout, "net", {"type": "session_meta", "payload": {"id": "net"}}, _turn(layout, network=True))
    _session(layout, "open", {"type": "session_meta", "payload": {"id": "open"}}, _turn(layout, deny=False))

    audit = finalize_module.session_audit(layout.codex_home, held_out=layout.held_out, evaluator=layout.evaluator)

    assert audit["sessions"] == 4 and audit["codex_versions"] == ["0.144.4"]
    assert [entry.split(":")[0] for entry in audit["unconfined_turns"]] == ["net", "open", "sub"]
    assert audit["escalation_requests"] == ["sub: shell"]
    by_id = {observation.id: observation for observation in audit["usage"]}
    assert by_id["codex:main"].input_tokens == 250 and by_id["codex:sub"].input_tokens == 40


def test_finalize_records_usage_and_warns_about_unconfined_turns(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    _candidate(layout, "agent-0", reward=0.5, ancestor=None)
    meta = {"type": "session_meta", "payload": {"id": "main", "cli_version": "0.154.0"}}
    _session(layout, "main", meta, _turn(layout, sandbox="danger-full-access"), _tokens(100))

    report = finalize_module.finalize(layout)

    run = _run(layout)
    assert run.usage.input_tokens == 100 and run.usage.models["gpt-x"]["output_tokens"] == 10
    assert run.runtime_metadata["unconfined_turns"] == 1 and "WARNING" in report["summary"]
    audit = json.loads((layout.run_dir / "audit.json").read_text())
    assert audit["codex"]["unconfined_turns"] and audit["harness"]["evaluations_used"] == 0
