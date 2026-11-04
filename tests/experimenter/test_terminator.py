# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Terminator step.

Early stopping only: the round budget belongs to the loop, so a terminator cannot be
the only thing standing between a config and an unbounded run. Every Terminator is
constructed with an injected ``FakeLLMClient`` so the tests need no
``EXPERIMENTER_API_*`` env vars and make no network calls.
"""

import json

import pytest
from doubles import make_candidate, seed_reward
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

from experimenter.entities import Candidate, MetricTarget, RewardRecord
from experimenter.experimenter.components.terminator import (
    ConvergenceTerminator,
    TerminationDecision,
)


def _candidate(label: str, generation: int, val_reward: dict[str, float] | None = None) -> Candidate:
    """A committed candidate carrying only what convergence reads."""
    c = make_candidate(label=label, generation=generation)
    if val_reward:
        seed_reward(c, "validation", RewardRecord(metrics=val_reward))
    return c


def _candidates(*cands: Candidate) -> list[Candidate]:
    return list(cands)


def _exec_response(code: str) -> LLMResponse:
    """A scripted LLM turn that drives CodeAct's ``execute_python`` tool with ``code``."""
    return LLMResponse(
        raw_response=None,
        finish_reason="tool_calls",
        parts=(ToolCall(id="call_exec", name="execute_python", arguments=json.dumps({"code": code})),),
    )


def _terminator(
    *, stop_verdict: bool | None = None, objectives: list[MetricTarget] | None = None
) -> ConvergenceTerminator:
    """Build a Terminator with an injected fake LLM.

    When ``stop_verdict`` is None the fake makes no scripted response (used by tests
    that never reach the qualitative check). Otherwise the qualitative_stop_check
    strategy resolves to that boolean via a scripted ``return_result``.
    """
    if stop_verdict is None:
        return ConvergenceTerminator(llm=FakeLLMClient(), objective_metrics=objectives)
    fake = FakeLLMClient(scripted_responses=[_exec_response(f"return_result(result={stop_verdict})")])
    return ConvergenceTerminator(llm=fake, objective_metrics=objectives)


async def test_run_stops_on_convergence_when_budget_not_hit() -> None:
    term = _terminator(objectives=[MetricTarget(name="score", direction="maximize")])
    # Minimum met and budget not exhausted (round 3 < max_rounds 15).
    tree = _candidates(
        _candidate("agent-0", 0, {"score": 0.9}),
        _candidate("agent-1", 1, {"score": 0.5}),
        _candidate("agent-2", 2, {"score": 0.6}),
    )
    decision = await term.run(
        round_num=3,
        candidates=tree,
        prior_analysis="prior analysis",
    )
    assert decision.stop is True
    assert "converged" in decision.reason


@pytest.mark.parametrize("completed_rounds", [0, 1, 9, 10])
async def test_minimum_counts_completed_rounds_excluding_baseline(completed_rounds: int) -> None:
    term = ConvergenceTerminator(
        llm=FakeLLMClient(),
        min_rounds_before_stopping=10,
        objective_metrics=[MetricTarget(name="score", direction="maximize")],
    )
    tree = [_candidate("agent-0", 0, {"score": 0.9})] + [
        _candidate(f"agent-{number}", number, {"score": 0.5}) for number in range(1, completed_rounds + 1)
    ]
    decision = await term.run(round_num=completed_rounds, candidates=tree, prior_analysis="No improvement")
    assert decision.stop is (completed_rounds >= 10)


async def test_explicit_objective_target_can_stop_before_convergence_minimum() -> None:
    term = ConvergenceTerminator(
        llm=FakeLLMClient(),
        min_rounds_before_stopping=10,
        objective_metrics=[MetricTarget(name="score", direction="maximize", target=1.0)],
    )
    decision = await term.run(round_num=0, candidates=[_candidate("agent-0", 0, {"score": 1.0})])
    assert decision.stop
    assert "objective reached" in decision.reason


async def test_run_continues_when_neither_triggers() -> None:
    term = _terminator()
    decision = await term.run(
        round_num=0,
        candidates=_candidates(),
        prior_analysis=None,  # round 0: no convergence check
    )
    assert decision == TerminationDecision(stop=False)


# ---------------------------------------------------------------------------
# assess_convergence gating (no LLM, no deterministic work)
# ---------------------------------------------------------------------------


async def test_assess_convergence_no_prior_analysis_does_not_stop() -> None:
    term = _terminator()
    decision = await term.assess_convergence(
        candidates=_candidates(),
        prior_analysis=None,
    )
    assert decision == TerminationDecision(stop=False)


async def test_has_converged_false_when_too_few_rounds() -> None:
    term = _terminator()
    tree = _candidates(
        _candidate("agent-0", 0, {"score": 0.5}),
        _candidate("agent-1", 1, {"score": 0.6}),
    )
    # Only 2 distinct scored rounds < min_rounds_before_stopping=3 -> False, no LLM.
    assert (
        await term._has_converged(
            candidates=tree,
            prior_analysis="ignored",
            min_rounds_before_stopping=3,
            objective_metrics=[MetricTarget(name="score", direction="maximize")],
            regression_metrics=[],
        )
        is False
    )


async def test_has_converged_ignores_unscored_nodes() -> None:
    term = _terminator()
    # Two scored rounds + an unscored ({}) node. The unscored node must NOT count toward the
    # round set (val_reward is {} for unscored, so a truthy filter excludes it); with only two
    # scored rounds < min_rounds_before_stopping=3 the check returns False.
    tree = _candidates(
        _candidate("agent-0", 0, {"score": 0.5}),
        _candidate("agent-1", 1, {"score": 0.6}),
        _candidate("agent-2", 2, {}),  # unscored — must be ignored
    )
    assert (
        await term._has_converged(
            candidates=tree,
            prior_analysis="ignored",
            min_rounds_before_stopping=3,
            objective_metrics=[MetricTarget(name="score", direction="maximize")],
            regression_metrics=[],
        )
        is False
    )


async def test_has_converged_true_when_front_stagnates() -> None:
    term = _terminator()
    # Best candidate is the round-0 baseline; later rounds never beat it, so the
    # full Pareto front (a0) is a subset of the old front (a0) -> converged.
    tree = _candidates(
        _candidate("agent-0", 0, {"score": 0.9}),
        _candidate("agent-1", 1, {"score": 0.5}),
        _candidate("agent-2", 2, {"score": 0.6}),
    )
    assert (
        await term._has_converged(
            candidates=tree,
            prior_analysis="ignored",
            min_rounds_before_stopping=2,
            objective_metrics=[MetricTarget(name="score", direction="maximize")],
            regression_metrics=[],
        )
        is True
    )


# ---------------------------------------------------------------------------
# Qualitative fallback (deterministic check inconclusive -> LLM decides)
# ---------------------------------------------------------------------------


async def test_qualitative_fallback_true() -> None:
    term = _terminator(stop_verdict=True)
    # Newest round (a2=0.7) is the unique front, NOT in the old front -> not a
    # deterministic stop, so the qualitative check is consulted.
    tree = _candidates(
        _candidate("agent-0", 0, {"score": 0.5}),
        _candidate("agent-1", 1, {"score": 0.6}),
        _candidate("agent-2", 2, {"score": 0.7}),
    )
    assert (
        await term._has_converged(
            candidates=tree,
            prior_analysis="plateaued: same root cause every round",
            min_rounds_before_stopping=2,
            objective_metrics=[MetricTarget(name="score", direction="maximize")],
            regression_metrics=[],
        )
        is True
    )


async def test_qualitative_fallback_false_propagates_through_assess_convergence() -> None:
    term = _terminator(stop_verdict=False)
    tree = _candidates(
        _candidate("agent-0", 0, {"score": 0.5}),
        _candidate("agent-1", 1, {"score": 0.6}),
        _candidate("agent-2", 2, {"score": 0.7}),
    )
    decision = await term.assess_convergence(
        candidates=tree,
        prior_analysis="still improving",
    )
    assert decision == TerminationDecision(stop=False)
