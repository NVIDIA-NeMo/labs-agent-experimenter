# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Winner selection considers the complete evolution tree."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

from experimenter.entities import Candidate, MetricTarget, Proposal, ResourceRef, RewardMap, RewardRecord
from experimenter.experimenter.components.models import EvolutionTree
from experimenter.experimenter.components.selector import ParetoDiversitySelector, SelectorConfig
from experimenter.experimenter.strategies.evolutionary import EvolutionaryStrategy

REWARD = MetricTarget(name="reward", direction="maximize")
QUALITY = MetricTarget(name="quality", direction="maximize")
LATENCY = MetricTarget(name="latency", direction="minimize")


def _candidate(
    label: str,
    generation: int,
    *,
    ancestor: str | None = None,
    killed_generation: int | None = None,
    **metrics: float,
) -> Candidate:
    description = "baseline" if generation == 0 else f"change {label}"
    return Candidate(
        run_id="run-1",
        label=label,
        generation=generation,
        ancestor=ancestor,
        description=description,
        generated_from=Proposal(ancestor=ancestor, description=description, kind="import"),
        artifact=ResourceRef(uri=f"file:///tmp/{label}"),
        rewards=RewardMap({"validation": RewardRecord(metrics=metrics)}),
        killed_generation=killed_generation,
    )


@pytest.mark.parametrize(
    ("candidates", "objectives", "regressions", "expected"),
    [
        pytest.param([], [REWARD], [], None, id="no-candidates"),
        pytest.param(
            [_candidate("agent-0", 0, unrelated=1.0)],
            [REWARD],
            [],
            None,
            id="no-objective-measurements",
        ),
        pytest.param(
            [_candidate("agent-0", 0, reward=0.5), _candidate("agent-1", 1, reward=0.5)],
            [REWARD],
            [],
            "agent-0",
            id="baseline-wins-tie",
        ),
        pytest.param(
            [
                _candidate("agent-0", 0, reward=0.5),
                _candidate("agent-1", 1, reward=0.7),
                _candidate("agent-2", 1, killed_generation=1, reward=0.9),
            ],
            [REWARD],
            [],
            "agent-2",
            id="eliminated-candidate-can-win",
        ),
        pytest.param(
            [
                _candidate("agent-0", 0, reward=0.5, quality=0.5),
                _candidate("agent-1", 1, killed_generation=1, reward=0.8, quality=0.6),
                _candidate("agent-2", 2, reward=0.9, quality=0.9),
            ],
            [REWARD, QUALITY],
            [],
            "agent-2",
            id="survivor-wins-multiple-objectives",
        ),
        pytest.param(
            [
                _candidate("agent-0", 0, reward=0.5, latency=10.0),
                _candidate("agent-1", 1, reward=0.4, latency=1.0),
            ],
            [REWARD],
            [],
            "agent-0",
            id="non-objective-metric-is-ignored",
        ),
        pytest.param(
            [
                _candidate("agent-0", 0, reward=0.5, latency=1.0),
                _candidate("agent-1", 1, killed_generation=1, reward=0.9, latency=2.0),
            ],
            [REWARD],
            [LATENCY],
            "agent-0",
            id="regression-disqualifies-eliminated-candidate",
        ),
        pytest.param(
            [_candidate("agent-0", 0, reward=0.5, latency=1.0), _candidate("agent-1", 1, reward=0.8)],
            [REWARD],
            [LATENCY],
            "agent-1",
            id="missing-protected-metric-does-not-establish-regression",
        ),
    ],
)
@pytest.mark.asyncio
async def test_final_winner(
    tmp_path: Path,
    candidates: list[Candidate],
    objectives: list[MetricTarget],
    regressions: list[MetricTarget],
    expected: str | None,
) -> None:
    """Finalization ranks every tree node and marks the selected candidate best."""
    tree = EvolutionTree.from_candidates(candidates)
    strategy = EvolutionaryStrategy(working_dir=tmp_path)
    selector = ParetoDiversitySelector(objective_metrics=objectives, regression_metrics=regressions)

    winner = await strategy._finalize(evolution_tree=tree, selector=selector)

    assert (winner.label if winner is not None else None) == expected
    assert [label for label, node in tree.nodes.items() if node.is_best] == ([] if expected is None else [expected])


@pytest.mark.parametrize(
    ("older", "newer", "objectives", "regressions", "channels", "expected"),
    [
        pytest.param(
            {"validation": {"reward": 0.5}, "train": {"reward": 0.4}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.8}},
            [REWARD],
            [],
            ["validation"],
            "agent-10",
            id="higher-train-reward-breaks-validation-tie",
        ),
        pytest.param(
            {"validation": {"reward": 0.5, "quality": 0.4}},
            {"validation": {"reward": 0.5, "quality": 0.8}},
            [REWARD],
            [],
            ["validation"],
            "agent-2",
            id="unconfigured-validation-metric-is-ignored",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.4}},
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.8}},
            [REWARD],
            [],
            ["validation"],
            "agent-10",
            id="trajectory-metric-breaks-tie",
        ),
        pytest.param(
            {"validation": {"reward": 0.6}, "train": {"reward": 0.4}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.8}},
            [REWARD],
            [],
            ["validation"],
            "agent-2",
            id="validation-precedes-train",
        ),
        pytest.param(
            {"validation": {"reward": 0.5, "quality": 0.5}, "train": {"reward": 0.4, "quality": 0.8}},
            {"validation": {"reward": 0.5, "quality": 0.5}, "train": {"reward": 0.8, "quality": 0.4}},
            [REWARD, QUALITY],
            [],
            ["validation"],
            "agent-2",
            id="conflicting-secondary-metrics-use-creation-order",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "train": {"reward": 0.4}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.4}},
            [REWARD],
            [],
            ["validation"],
            "agent-2",
            id="equal-secondary-metrics-use-creation-order",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.8}},
            [REWARD],
            [],
            ["validation"],
            "agent-2",
            id="missing-channel-is-not-zero",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "train": {"reward": 0.4}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.8, "quality": 0.1}},
            [REWARD],
            [],
            ["validation"],
            "agent-10",
            id="compare-common-secondary-dimensions",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}},
            {"validation": {"reward": 0.5}},
            [REWARD],
            [],
            ["validation"],
            "agent-2",
            id="no-secondary-metrics-use-creation-order",
        ),
        pytest.param(
            {"validation": {"latency": 1.0}, "train": {"latency": 3.0}},
            {"validation": {"latency": 1.0}, "train": {"latency": 2.0}},
            [LATENCY],
            [],
            ["validation"],
            "agent-10",
            id="minimized-objective-direction-applies-to-train",
        ),
        pytest.param(
            {"validation": {"reward": 0.5, "latency": 3.0}},
            {"validation": {"reward": 0.5, "latency": 2.0}},
            [REWARD],
            [LATENCY],
            ["validation"],
            "agent-2",
            id="protected-metric-only-guards-regressions",
        ),
        pytest.param(
            {"validation": {"reward": 0.5, "latency": 2.0}, "train": {"reward": 0.4}},
            {"validation": {"reward": 0.5, "latency": 3.0}, "train": {"reward": 0.8}},
            [REWARD],
            [LATENCY],
            ["validation"],
            "agent-2",
            id="regression-guard-precedes-tiebreak",
        ),
        pytest.param(
            {"validation": {"reward": 0.8, "quality": 0.4}, "train": {"reward": 0.4}},
            {"validation": {"reward": 0.4, "quality": 0.8}, "train": {"reward": 0.8}},
            [REWARD, QUALITY],
            [],
            ["validation"],
            "agent-2",
            id="primary-tradeoff-is-not-a-tie",
        ),
        pytest.param(
            {"train": {"reward": 0.5}, "validation": {"reward": 0.4}},
            {"train": {"reward": 0.5}, "validation": {"reward": 0.8}},
            [REWARD],
            [],
            ["train"],
            "agent-2",
            id="configured-primary-channel-is-respected",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "train": {"reward": 0.4}, "other": {"reward": 0.8}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.8}, "other": {"reward": 0.4}},
            [REWARD],
            [],
            ["validation"],
            "agent-10",
            id="unrelated-channel-is-ignored",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.8}, "train": {"reward": 0.4}},
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.4}, "train": {"reward": 0.8}},
            [REWARD],
            [],
            ["validation"],
            "agent-2",
            id="trajectory-precedes-train",
        ),
        pytest.param(
            {"validation": {"reward": 0.6}, "validation-trajectory": {"aggregate": 0.4}},
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.8}},
            [REWARD],
            [],
            ["validation"],
            "agent-2",
            id="validation-precedes-trajectory",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.8, "quality": 0.4}},
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.4, "quality": 0.8}},
            [REWARD],
            [],
            ["validation"],
            "agent-2",
            id="aggregate-precedes-individual-rubric-scores",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.8}, "train": {"reward": 0.4}},
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.8}, "train": {"reward": 0.8}},
            [REWARD],
            [],
            ["validation"],
            "agent-10",
            id="equal-trajectory-proceeds-to-train",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.8}, "train": {"reward": 0.4}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.8}},
            [REWARD],
            [],
            ["validation"],
            "agent-10",
            id="missing-trajectory-skips-to-train",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "validation-trajectory": {"quality": 0.8}, "train": {"reward": 0.4}},
            {"validation": {"reward": 0.5}, "validation-trajectory": {"quality": 0.4}, "train": {"reward": 0.8}},
            [REWARD],
            [],
            ["validation"],
            "agent-10",
            id="missing-aggregate-skips-to-train",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "test": {"reward": 0.4}},
            {"validation": {"reward": 0.5}, "test": {"reward": 0.8}},
            [REWARD],
            [],
            ["validation"],
            "agent-2",
            id="test-scores-never-break-ties",
        ),
        pytest.param(
            {"validation": {"reward": 0.5, "quality": 0.5}, "train": {"reward": 0.4, "quality": 0.8}},
            {"validation": {"reward": 0.5, "quality": 0.5}, "train": {"reward": 0.8}},
            [REWARD, QUALITY],
            [],
            ["validation"],
            "agent-2",
            id="missing-train-objective-skips-train-stage",
        ),
    ],
)
@pytest.mark.parametrize("reverse", [False, True], ids=["creation-order", "reverse-order"])
def test_winner(
    older: dict[str, dict[str, float]],
    newer: dict[str, dict[str, float]],
    objectives: list[MetricTarget],
    regressions: list[MetricTarget],
    channels: list[str],
    expected: str,
    reverse: bool,
) -> None:
    """Primary ties use trajectory aggregate, then train objectives, then creation order."""
    candidates = [_candidate("agent-2", 1), _candidate("agent-10", 1)]
    for candidate, rewards in zip(candidates, [older, newer], strict=True):
        candidate.rewards = RewardMap({channel: RewardRecord(metrics=metrics) for channel, metrics in rewards.items()})
    if reverse:
        candidates.reverse()
    selector = ParetoDiversitySelector(
        config=SelectorConfig(objectives=channels), objective_metrics=objectives, regression_metrics=regressions
    )

    winner = selector.winner(candidates, evolution_tree=EvolutionTree.from_candidates(candidates))

    assert winner is not None
    assert winner.label == expected


@pytest.mark.asyncio
async def test_codeact_selector_can_query_analysis_and_failed_siblings() -> None:
    baseline = _candidate("agent-0", 0, reward=0.5)
    child = _candidate("agent-1", 1, ancestor=baseline.label, reward=0.4)
    failed = _candidate("agent-2", 1, ancestor=baseline.label, killed_generation=2, reward=0.1)
    tree = EvolutionTree.from_candidates([baseline, child, failed])
    tree.nodes[child.label].analysis = {"agent_id": child.label, "trial_analyses": [{"task_id": "task-7"}]}
    code = "\n".join(
        [
            'assert evolution_tree.nodes["agent-1"].analysis["trial_analyses"][0]["task_id"] == "task-7"',
            'assert {c.label for c in ranked} == {"agent-0", "agent-1"}',
            'assert [n.label for n in evolution_tree.lineage("agent-1")] == ["agent-0", "agent-1"]',
            'assert {n.label for n in evolution_tree.children("agent-0")} == {"agent-1", "agent-2"}',
            'assert evolution_tree.nodes["agent-2"].candidate.killed_generation == 2',
            "return_result(result=[ranked[0]])",
        ]
    )
    model = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                raw_response=None,
                finish_reason="tool_calls",
                parts=(ToolCall(id="explore_tree", name="execute_python", arguments=json.dumps({"code": code})),),
            )
        ]
    )
    selector = ParetoDiversitySelector(llm=model)

    selected = await selector.survivors([baseline.slim(), child.slim()], k=1, evolution_tree=tree)

    assert [candidate.label for candidate in selected] == [baseline.label]
    assert model.call_count == 1
