# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hard candidate limits apply independently of the convergence terminator."""

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from doubles import FakeBackend, make_candidate, make_context
from pydantic import ValidationError

from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import Candidate, Proposal
from experimenter.experimenter.strategies.evolutionary import EvolutionaryStrategy


@pytest.mark.parametrize(
    ("limit", "round_limit", "existing", "fail_first", "expected_batches"),
    [
        pytest.param(5, None, 0, False, [3, 2], id="partial-final-batch"),
        pytest.param(0, None, 0, False, [], id="baseline-only"),
        pytest.param(3, None, 0, False, [3], id="exact-batch"),
        pytest.param(None, 2, 0, False, [3, 3], id="round-only-budget"),
        pytest.param(3, None, 2, False, [1], id="resume-counts-killed-history"),
        pytest.param(2, None, 2, False, [], id="resume-already-at-limit"),
        pytest.param(2, None, 0, True, [2, 2], id="failed-builds-do-not-count"),
    ],
)
async def test_candidate_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int | None,
    round_limit: int | None,
    existing: int,
    fail_first: bool,
    expected_batches: list[int],
) -> None:
    """Count built variants, retain validation, and bound uncooperative proposers."""
    config = EvolutionaryOptimizerConfig(
        max_candidates=limit,
        max_rounds=round_limit,
        terminator=None,
        analyzer=None,
        trajectory_scorer=None,
    )
    loop = EvolutionaryStrategy(working_dir=tmp_path, config=config)
    ctx = make_context(root=tmp_path, backend=FakeBackend())
    history = [make_candidate()]
    history.extend(
        make_candidate(label=f"agent-{i}", ancestor="agent-0", generation=1, killed_generation=1)
        for i in range(1, existing + 1)
    )
    if existing:
        # An interrupted round's candidate is discarded before the budget is counted.
        history.append(make_candidate(label="agent-999", ancestor="agent-0", generation=3))
    monkeypatch.setattr(ctx, "candidates", AsyncMock(return_value=history))
    discard = AsyncMock(side_effect=history.remove)
    monkeypatch.setattr(ctx, "discard_candidate", discard)
    progress = AsyncMock(wraps=ctx.report_progress)
    monkeypatch.setattr(ctx, "report_progress", progress)
    monkeypatch.setattr(loop, "_detect_last_round", lambda: 2 if existing else None)
    monkeypatch.setattr(loop, "_ensure_baseline", AsyncMock())
    monkeypatch.setattr(loop, "_record_baseline_validation", AsyncMock())
    monkeypatch.setattr(loop, "_record_trace_usage", AsyncMock())
    monkeypatch.setattr(loop, "_analyze_round", AsyncMock(return_value=""))
    evaluate = AsyncMock(return_value={})
    monkeypatch.setattr(loop, "_evaluate_validation_candidates", evaluate)
    monkeypatch.setattr(loop, "_finalize", AsyncMock(return_value=history[0]))
    # Keep all candidates to avoid invoking a model for selection.
    config.max_survivors = 100
    selector = AsyncMock()
    selector.survivors.side_effect = lambda candidates, **kwargs: candidates
    monkeypatch.setattr(loop, "_selector", lambda _: selector)
    requested: list[int] = []
    batches: list[int] = []
    built: list[Candidate] = []

    async def propose(**kwargs: object) -> list[Proposal]:
        run_config = kwargs["config"]
        assert isinstance(run_config, EvolutionaryOptimizerConfig)
        assert run_config.max_proposals == config.max_proposals
        max_proposals = kwargs["max_proposals"]
        assert isinstance(max_proposals, int)
        requested.append(max_proposals)
        assert len(requested) <= len(expected_batches), "search exceeded its hard limit"
        # Deliberately ignore the requested cap: the loop must still enforce it.
        return [Proposal(ancestor="agent-0", kind="code-change", description="change", payload={})] * 10

    async def build(*, proposals: list[Proposal], generation: int, **kwargs: object) -> list[Candidate]:
        batches.append(len(proposals))
        if fail_first and len(batches) == 1:
            return []
        result = [
            make_candidate(label=f"agent-{existing + len(built) + i + 1}", ancestor="agent-0", generation=generation)
            for i in range(len(proposals))
        ]
        built.extend(result)
        return result

    monkeypatch.setattr(loop, "_propose_improvements", propose)
    monkeypatch.setattr(loop, "_build_candidates", build)

    assert await loop._run(ctx) is history[0]
    assert batches == expected_batches
    assert requested == expected_batches
    assert discard.await_count == (1 if existing else 0)
    if expected_batches:
        final_progress = progress.call_args.kwargs
        assert final_progress["unit"] == ("candidate" if limit is not None else "round")
        assert final_progress["total"] == (limit if limit is not None else round_limit)
        assert final_progress["completed"] == (existing + len(built) if limit is not None else len(batches))
    evaluated = {candidate.label for call in evaluate.call_args_list for candidate in call.kwargs["candidates"]}
    assert {candidate.label for candidate in built} <= evaluated


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({"max_candidates": -1}, id="negative-candidates"),
        pytest.param({"max_rounds": -1}, id="negative-rounds"),
    ],
)
def test_invalid_search_limits(settings: dict[str, int | None]) -> None:
    with pytest.raises(ValidationError):
        EvolutionaryOptimizerConfig.model_validate(settings)


def test_other_strategies_own_their_limits() -> None:
    config = EvolutionaryOptimizerConfig(strategy="autosaddler", max_rounds=None)
    assert config.max_rounds is None
