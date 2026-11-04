# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoring explanations remain grounded in trace evidence, including zero-turn traces."""

from __future__ import annotations

import inspect

from experimenter.experimenter.components.trace_scorer import (
    GoalTreeTrajectoryScorer,
    GroupLeafScore,
)


def _run_contract() -> str:
    """The prompt with whitespace collapsed, so assertions do not hinge on where it wraps."""
    doc = inspect.getdoc(GoalTreeTrajectoryScorer.score_group)
    assert doc is not None, "GoalTreeTrajectoryScorer.score_group must keep its docstring; it is the prompt"
    return " ".join(doc.lower().split())


def test_contract_tells_the_scorer_what_to_do_with_no_turns() -> None:
    """Without this, the only permitted evidence source is unreachable and the run dies."""
    contract = _run_contract()
    assert "no turns" in contract


def test_contract_offers_an_alternative_grounding() -> None:
    """Permission to return nothing is not enough; the reason must still be evidence-backed."""
    contract = _run_contract()
    assert "call graph" in contract, "a turn-less trace still carries a call graph to cite"
    for required in ("methods that ran", "order", "status"):
        assert required in contract, f"the contract must name {required!r} as evidence to cite"


def test_score_schema_contains_only_consumed_fields() -> None:
    score = GroupLeafScore(score=0.6, reason="handle_lookup ran and returned OK; solve dispatched to it")
    assert score.model_dump() == {"score": 0.6, "reason": "handle_lookup ran and returned OK; solve dispatched to it"}
    assert set(GroupLeafScore.model_json_schema()["properties"]) == {"score", "reason"}


def test_contract_requires_specific_evidence_without_outcome_metrics() -> None:
    contract = _run_contract()
    assert "exact function names" in contract
    assert "do not use `trial.metrics`" in contract
    assert "span_ids" not in contract


def test_scoring_tool_schema_retains_explicit_agent_labels() -> None:
    """Responses strict schemas erase dynamic maps, so use fixed score entries."""
    from typing import get_type_hints

    from nooa import CodeActStrategy
    from nooa.unifiedllm import ResponsesClient

    return_type = get_type_hints(GoalTreeTrajectoryScorer.score_group)["return"]
    tool = CodeActStrategy()._build_return_result_tool(return_type, "score_group")
    client = object.__new__(ResponsesClient)
    schema = client._convert_tool_to_schema(tool)
    result = schema["parameters"]["properties"]["result"]
    assert result["type"] == "array"
    assert set(result["items"]["properties"]) == {"agent_id", "score", "reason"}
    assert set(result["items"]["required"]) == {"agent_id", "score", "reason"}


def test_scoring_postcondition_routes_missing_scores_to_correction_feedback() -> None:
    from types import SimpleNamespace
    from typing import get_type_hints

    from nooa.config.truncation_config import TruncationConfig
    from nooa.strategies.codeact import CodeActSession
    from nooa.strategies.current_call import CurrentCall

    method = GoalTreeTrajectoryScorer.score_group
    strategy = method._strategy_override
    call = CurrentCall(
        id="score-test", method_name="score_group", decorator="agent", kwargs={"trials": {"agent-0": None}}
    )
    runtime = SimpleNamespace(agent=object(), get_generation_id=lambda: "test", truncation_config=TruncationConfig())
    session = CodeActSession(max_iterations=15, max_retries=3, target_method_name="score_group", event_manager=None)
    return_type = get_type_hints(method)["return"]
    result, error = strategy._handle_return_result(runtime, {"result": []}, return_type, session, call)
    assert result is None
    assert error is not None and "agent-0" in error
    assert session.error_count == 1 and not session.is_exhausted()
    corrected, error = strategy._handle_return_result(
        runtime,
        {"result": [{"agent_id": "agent-0", "score": 0.7, "reason": "lookup returned the expected value"}]},
        return_type,
        session,
        call,
    )
    assert error is None
    assert corrected[0].agent_id == "agent-0" and corrected[0].score == 0.7
    assert session.error_count == 1


def test_scoring_postcondition_accepts_reordered_complete_labels() -> None:
    from nooa.strategies.current_call import CurrentCall
    from nooa.strategy_validation import run_postconditions

    from experimenter.experimenter.components.trace_scorer import AgentLeafScore

    call = CurrentCall(
        id="complete",
        method_name="score_group",
        decorator="agent",
        kwargs={"trials": {"agent-0": None, "agent-1": None}},
    )
    scores = [
        AgentLeafScore(agent_id=label, score=score, reason="observed")
        for label, score in [("agent-1", 0.8), ("agent-0", 0.2)]
    ]
    strategy = GoalTreeTrajectoryScorer.score_group._strategy_override
    run_postconditions(object(), scores, call, strategy.config.postconditions)


def test_scoring_postcondition_rejects_missing_duplicate_and_foreign_labels() -> None:
    import pytest
    from nooa import InvariantError
    from nooa.strategies.current_call import CurrentCall
    from nooa.strategy_validation import run_postconditions

    from experimenter.experimenter.components.trace_scorer import AgentLeafScore

    call = CurrentCall(
        id="incomplete",
        method_name="score_group",
        decorator="agent",
        args=({"agent-0": None, "agent-1": None},),
        param_names=["trials"],
    )
    strategy = GoalTreeTrajectoryScorer.score_group._strategy_override
    for labels in ([], ["agent-0"], ["agent-0", "agent-0"], ["agent-0", "agent-2"]):
        scores = [AgentLeafScore(agent_id=label, score=0.5, reason="observed") for label in labels]
        with pytest.raises(InvariantError, match="exactly one score"):
            run_postconditions(object(), scores, call, strategy.config.postconditions)
