# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from doubles import make_context

from experimenter.entities import (
    Candidate,
    Dataset,
    MetricResult,
    MetricTarget,
    ResourceRef,
    RewardMap,
    RewardRecord,
    TrialResult,
)
from experimenter.experimenter.components.goal_tree import GoalNode, GoalTree, GoalTreeConfig
from experimenter.experimenter.components.trace_explorer import TraceExplorer
from experimenter.experimenter.components.trace_scorer import (
    AgentLeafScore,
    GoalTreeTrajectoryScorer,
    GroupLeafScore,
    _trace_group_priority,
)

_QUALITY = MetricTarget(name="accuracy", direction="maximize")
_COST = MetricTarget(name="cost", direction="minimize")


def _trial(task_id: str, metrics: dict[str, float]) -> TrialResult:
    return TrialResult(
        id=task_id,
        task_id=task_id,
        status="completed",
        trace=ResourceRef(uri=f"file:///traces/{task_id}.json"),
        metrics={name: MetricResult(name=name, value=value) for name, value in metrics.items()},
    )


@pytest.mark.parametrize(
    ("metrics", "objectives", "expected"),
    [
        pytest.param([{"accuracy": 0.0}] * 3, [_QUALITY], (0, (0.0,), "task"), id="three-shared-failures"),
        pytest.param([{"cost": 10.0}] * 3, [_COST], (0, (-10.0,), "task"), id="minimize-objective"),
        pytest.param([{"accuracy": 0.0}, {"accuracy": 1.0}], [_QUALITY], (1, (), "task"), id="different-outcomes"),
        pytest.param([{"reward": 0.0}] * 3, [_QUALITY], (1, (), "task"), id="unconfigured-reward-is-not-objective"),
        pytest.param([{"accuracy": 0.0}, {}], [_QUALITY], (1, (), "task"), id="incomplete-metric"),
        pytest.param([{"accuracy": float("nan")}] * 3, [_QUALITY], (1, (), "task"), id="nan-is-not-a-tie"),
        pytest.param([{"accuracy": float("inf")}] * 3, [_QUALITY], (1, (), "task"), id="infinite-is-not-a-tie"),
        pytest.param(
            [{"accuracy": 0.5, "reward": 0.0}, {"accuracy": 0.5, "reward": 1.0}],
            [_QUALITY],
            (0, (0.5,), "task"),
            id="unconfigured-metrics-do-not-break-tie",
        ),
        pytest.param(
            [{"accuracy": 0.5, "cost": 10.0}] * 3,
            [_QUALITY, _COST],
            (0, (0.5, -10.0), "task"),
            id="all-objectives-tied",
        ),
        pytest.param(
            [{"accuracy": 0.5, "cost": 10.0}, {"accuracy": 0.5, "cost": 5.0}],
            [_QUALITY, _COST],
            (1, (), "task"),
            id="second-objective-breaks-tie",
        ),
        pytest.param([{"accuracy": 0.5}] * 3, [_QUALITY, _COST], (1, (), "task"), id="every-objective-required"),
        pytest.param(
            [{"accuracy": 0.5, "cost": 10.0}] * 3,
            [_COST, _QUALITY],
            (0, (-10.0, 0.5), "task"),
            id="configured-objective-order",
        ),
    ],
)
def test_trace_group_priority(
    metrics: list[dict[str, float]], objectives: list[MetricTarget], expected: tuple[int, tuple[float, ...], str]
) -> None:
    trials = {f"agent-{i}": _trial("task", values) for i, values in enumerate(metrics)}
    assert _trace_group_priority("task", trials, objectives) == expected


@pytest.mark.parametrize(
    ("cap", "expected_tasks"),
    [
        pytest.param(1, ["z-failure-1"], id="shared-failure-before-success-and-disagreement"),
        pytest.param(3, ["z-failure-1", "z-failure-2", "y-partial"], id="lowest-ties-first-stable-order"),
        pytest.param(4, ["z-failure-1", "z-failure-2", "y-partial", "b-success"], id="fill-budget"),
        pytest.param(5, ["a-mixed", "b-success", "y-partial", "z-failure-2", "z-failure-1"], id="all-tasks-fit"),
        pytest.param(None, ["a-mixed", "b-success", "y-partial", "z-failure-2", "z-failure-1"], id="uncapped"),
        pytest.param(0, ["a-mixed", "b-success", "y-partial", "z-failure-2", "z-failure-1"], id="zero-cap"),
    ],
)
@pytest.mark.parametrize(
    "objectives",
    [[_QUALITY], [_COST], [_QUALITY, _COST]],
    ids=["maximize-custom-metric", "minimize-custom-metric", "multiple-objectives"],
)
async def test_sampling_scores_comparable_traces(
    tmp_path: Path, cap: int | None, expected_tasks: list[str], objectives: list[MetricTarget]
) -> None:
    async def unexpected_trace_load(ref: ResourceRef) -> TraceExplorer:
        raise AssertionError(f"Sampling test must use the mocked score_group, not load {ref.uri}")

    scorer = GoalTreeTrajectoryScorer(
        workspace=tmp_path,
        load_trace=unexpected_trace_load,
        max_trajectory_tasks=cap,
        config=GoalTreeConfig(min_initial_nodes=1),
    )
    tree_path = scorer._goal_tree_path(0)
    tree_path.parent.mkdir(parents=True)
    tree_path.write_text(
        GoalTree(task_id="dataset", root=GoalNode(id="goal", goal="Make progress", weight=1.0)).to_json()
    )
    candidates = []
    for i in range(3):
        outcomes = {
            "a-mixed": float(i > 0),
            "b-success": 1.0,
            "y-partial": 0.5,
            "z-failure-2": 0.0,
            "z-failure-1": 0.0,
        }

        def metrics(score: float) -> dict[str, float]:
            return {
                "accuracy": score,
                "cost": 1.0 - score,
                "reward": 1.0 - score,
            }

        trials = [_trial(task_id, metrics(score)) for task_id, score in outcomes.items()]
        # An incomplete zero-score group must not displace comparable failures.
        if i == 0:
            trials.append(_trial("0-incomplete", metrics(0.0)))
        candidates.append(
            Candidate.model_construct(
                label=f"agent-{i}", rewards=RewardMap({"validation": RewardRecord(trials=trials)})
            )
        )

    scored_tasks = []

    async def score_group(node: GoalNode, trials: dict[str, TrialResult], dataset: Dataset) -> list[AgentLeafScore]:
        scored_tasks.append(next(iter(trials.values())).task_id)
        assert set(trials) == {candidate.label for candidate in candidates}
        return [
            AgentLeafScore(agent_id=label, score=(i + 1) / 4, reason="Observed progress")
            for i, label in enumerate(trials)
        ]

    object.__setattr__(scorer, "score_group", score_group)
    ctx = make_context(root=tmp_path, objective_metrics=objectives)
    results = await scorer.run(ctx, candidates=candidates)

    assert scored_tasks == expected_tasks
    for i, candidate in enumerate(candidates):
        assert list(candidate.trajectory_detail["goal"]) == expected_tasks
        assert results[candidate.label].metrics["aggregate"] == (i + 1) / 4


@pytest.mark.parametrize("failure", [False, True], ids=["empty-result", "scorer-error"])
async def test_unmeasured_trajectories_do_not_invent_zero_rewards(tmp_path: Path, failure: bool) -> None:
    async def unexpected_trace_load(ref: ResourceRef) -> TraceExplorer:
        raise AssertionError(ref.uri)

    scorer = GoalTreeTrajectoryScorer(
        workspace=tmp_path, load_trace=unexpected_trace_load, config=GoalTreeConfig(min_initial_nodes=1)
    )
    path = scorer._goal_tree_path(0)
    path.parent.mkdir(parents=True)
    path.write_text(GoalTree(task_id="dataset", root=GoalNode(id="goal", goal="Progress", weight=1.0)).to_json())
    candidates = [
        Candidate.model_construct(
            label=f"agent-{i}",
            rewards=RewardMap({"validation": RewardRecord(trials=[_trial("task", {"accuracy": 0.0})])}),
        )
        for i in range(2)
    ]

    async def score_group(node: GoalNode, trials: dict[str, TrialResult], dataset: Dataset) -> list[GroupLeafScore]:
        if failure:
            raise RuntimeError("Trace scoring unavailable")
        return []

    object.__setattr__(scorer, "score_group", score_group)
    ctx = make_context(root=tmp_path, objective_metrics=[_QUALITY])
    assert await scorer.run(ctx, candidates=candidates) == {}
