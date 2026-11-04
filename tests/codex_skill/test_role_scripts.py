# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The skill loop's deterministic role scripts against NOOA's own selector and terminator."""

import asyncio
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from experimenter.entities import MetricTarget
from experimenter.experimenter.components.models import EvolutionTree, pareto_sort
from experimenter.experimenter.components.selector import ParetoDiversitySelector

SCRIPTS = Path(__file__).parents[2] / "src" / "experimenter" / "skills" / "experimenter-codex" / "scripts"


def _module(name: str) -> Any:
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(f"skill_{name}", SCRIPTS / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPTS))


RANK = _module("pareto_rank")
TERMINATE = _module("terminate")


def _candidate(label: str, generation: int, reward: float | None, killed: int | None = None, **extra: float) -> dict:
    metrics = {} if reward is None else {"reward": reward, **extra}
    return {
        "label": label,
        "generation": generation,
        "killed_generation": killed,
        "rewards": {"validation": {"metrics": metrics}} if metrics else {},
    }


def test_ranked_pool_is_noaas_pareto_sort_of_live_candidates() -> None:
    population = [
        _candidate("agent-0", 0, 0.3, latency=2.0),
        _candidate("agent-1", 1, 0.5, latency=3.0),
        _candidate("agent-2", 1, 0.4, latency=1.0),
        _candidate("agent-3", 1, 0.2, latency=4.0),
        _candidate("agent-4", 1, 0.9, latency=0.5, killed=1),
    ]
    objectives = [("reward", "maximize"), ("latency", "minimize")]

    ranked = RANK.rank(population, objectives)["ranked_pool"]

    targets = [MetricTarget(name="reward", direction="maximize"), MetricTarget(name="latency", direction="minimize")]
    live = [c for c in population if c["killed_generation"] is None]
    expected = pareto_sort(
        live,
        lambda c: {
            t.name: (c["rewards"]["validation"]["metrics"][t.name] * (1 if t.direction == "maximize" else -1))
            for t in targets
        },
    )
    assert ranked == [c["label"] for c in expected] == ["agent-1", "agent-2", "agent-0", "agent-3"]


def test_winner_includes_killed_candidates_and_breaks_ties_by_numeric_label() -> None:
    population = [
        _candidate("agent-0", 0, 0.3),
        _candidate("agent-10", 2, 0.6),
        _candidate("agent-2", 2, 0.6, killed=2),
        _candidate("agent-5", 1, None),
    ]

    assert RANK.winner(population, [("reward", "maximize")], []) == "agent-2"


def test_winner_drops_baseline_regressions_unless_all_regress() -> None:
    population = [
        _candidate("agent-0", 0, 0.3, latency=1.0),
        _candidate("agent-1", 1, 0.9, latency=5.0),
        _candidate("agent-2", 1, 0.5, latency=1.0),
    ]
    objectives, regressions = [("reward", "maximize")], [("latency", "minimize")]

    assert RANK.winner(population, objectives, regressions) == "agent-2"
    assert RANK.winner(population[:2], objectives, [("reward", "minimize")]) == "agent-0"
    assert RANK.winner([_candidate("agent-0", 0, None)], objectives, []) is None


@pytest.mark.parametrize(
    ("older", "newer", "objectives", "regressions", "expected"),
    [
        pytest.param(
            {"validation": {"reward": 0.5}, "train": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.4}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.8}},
            [("reward", "maximize")],
            [],
            "agent-10",
            id="trajectory-breaks-equal-validation-and-train",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "train": {"reward": 0.8}, "validation-trajectory": {"aggregate": 0.4}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.4}, "validation-trajectory": {"aggregate": 0.8}},
            [("reward", "maximize")],
            [],
            "agent-10",
            id="trajectory-precedes-train",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "train": {"reward": 0.4}, "validation-trajectory": {"aggregate": 0.8}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.8}, "validation-trajectory": {"aggregate": 0.8}},
            [("reward", "maximize")],
            [],
            "agent-10",
            id="equal-trajectory-proceeds-to-train",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "train": {"reward": 0.4}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.8}},
            [("reward", "maximize")],
            [],
            "agent-10",
            id="train-breaks-tie-without-trajectory",
        ),
        pytest.param(
            {"validation": {"latency": 2.0}, "train": {"latency": 3.0}},
            {"validation": {"latency": 2.0}, "train": {"latency": 1.0}},
            [("latency", "minimize")],
            [],
            "agent-10",
            id="train-respects-minimized-objective",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "train": {"reward": 0.4}, "validation-trajectory": {"aggregate": 0.8}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.8}},
            [("reward", "maximize")],
            [],
            "agent-10",
            id="missing-trajectory-skips-to-train",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "train": {"reward": 0.4}, "validation-trajectory": {"quality": 0.8}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.8}, "validation-trajectory": {"aggregate": 0.4}},
            [("reward", "maximize")],
            [],
            "agent-10",
            id="missing-aggregate-skips-to-train",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.8}},
            [("reward", "maximize")],
            [],
            "agent-2",
            id="missing-train-channel-is-not-zero",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "train": {}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.8}},
            [("reward", "maximize")],
            [],
            "agent-2",
            id="empty-train-metrics-skip-stage",
        ),
        pytest.param(
            {"validation": {"reward": 0.5, "quality": 0.5}, "train": {"reward": 0.4, "quality": 0.4}},
            {"validation": {"reward": 0.5, "quality": 0.5}, "train": {"reward": 0.8}},
            [("reward", "maximize"), ("quality", "maximize")],
            [],
            "agent-2",
            id="missing-train-objective-skips-stage",
        ),
        pytest.param(
            {"validation": {"reward": 0.5, "latency": 2.0}, "train": {"reward": 0.4, "latency": 1.0}},
            {"validation": {"reward": 0.5, "latency": 2.0}, "train": {"reward": 0.8, "latency": 3.0}},
            [("reward", "maximize"), ("latency", "minimize")],
            [],
            "agent-2",
            id="train-tradeoff-uses-creation-order",
        ),
        pytest.param(
            {"validation": {"reward": 0.8, "quality": 0.4}, "validation-trajectory": {"aggregate": 0.4}},
            {"validation": {"reward": 0.4, "quality": 0.8}, "validation-trajectory": {"aggregate": 0.8}},
            [("reward", "maximize"), ("quality", "maximize")],
            [],
            "agent-2",
            id="primary-tradeoff-ignores-trajectory",
        ),
        pytest.param(
            {"validation": {"reward": 0.6}, "validation-trajectory": {"aggregate": 0.4}, "train": {"reward": 0.4}},
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.8}, "train": {"reward": 0.8}},
            [("reward", "maximize")],
            [],
            "agent-2",
            id="primary-reward-precedes-secondary-scores",
        ),
        pytest.param(
            {"validation": {"reward": 0.5, "latency": 1.0}, "validation-trajectory": {"aggregate": 0.4}},
            {"validation": {"reward": 0.5, "latency": 2.0}, "validation-trajectory": {"aggregate": 0.8}},
            [("reward", "maximize")],
            [("latency", "minimize")],
            "agent-2",
            id="regression-guard-precedes-trajectory",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.0, "quality": 0.8}},
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.4, "quality": 0.1}},
            [("reward", "maximize")],
            [],
            "agent-10",
            id="zero-aggregate-is-measured-and-rubrics-are-ignored",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "train": {"reward": 0.0}},
            {"validation": {"reward": 0.5}, "train": {"reward": 0.4}},
            [("reward", "maximize")],
            [],
            "agent-10",
            id="zero-train-reward-is-measured",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "test": {"reward": 0.4}},
            {"validation": {"reward": 0.5}, "test": {"reward": 0.8}},
            [("reward", "maximize")],
            [],
            "agent-2",
            id="test-rewards-never-break-ties",
        ),
        pytest.param(
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.8}, "train": {"reward": 0.5}},
            {"validation": {"reward": 0.5}, "validation-trajectory": {"aggregate": 0.8}, "train": {"reward": 0.5}},
            [("reward", "maximize")],
            [],
            "agent-2",
            id="equal-secondary-measurements-use-numeric-label",
        ),
    ],
)
@pytest.mark.parametrize("reverse", [False, True], ids=["creation-order", "reverse-order"])
def test_winner_matches_standard_selector(
    older: dict[str, dict[str, float]],
    newer: dict[str, dict[str, float]],
    objectives: list[tuple[str, str]],
    regressions: list[tuple[str, str]],
    expected: str,
    reverse: bool,
) -> None:
    """Both loops select the same winner from equal persisted reward measurements."""
    population = [_candidate("agent-2", 1, None), _candidate("agent-10", 1, None, killed=2)]
    for candidate, rewards in zip(population, [older, newer], strict=True):
        candidate["rewards"] = {channel: {"metrics": metrics} for channel, metrics in rewards.items()}
    if reverse:
        population.reverse()
    candidates = _entities(population)
    selector = ParetoDiversitySelector(
        objective_metrics=[MetricTarget(name=name, direction=direction) for name, direction in objectives],
        regression_metrics=[MetricTarget(name=name, direction=direction) for name, direction in regressions],
    )

    standard = selector.winner(candidates, evolution_tree=EvolutionTree.from_candidates(candidates))

    assert standard is not None
    assert RANK.winner(population, objectives, regressions) == standard.label == expected


@pytest.mark.parametrize("stage", ["trajectory", "train"], ids=["trajectory-groups", "train-groups"])
def test_winner_compares_secondary_scores_within_primary_ties(stage: str) -> None:
    """An incomparable candidate's missing measurements do not disable another group's tie-break."""
    population = [
        _candidate("agent-2", 1, 0.8, quality=0.4),
        _candidate("agent-10", 1, 0.8, quality=0.4),
        _candidate("agent-11", 1, 0.4, quality=0.8),
    ]
    for candidate, value in zip(population[:2], [0.4, 0.8], strict=True):
        if stage == "trajectory":
            candidate["rewards"]["validation-trajectory"] = {"metrics": {"aggregate": value}}
        else:
            candidate["rewards"]["train"] = {"metrics": {"reward": value, "quality": 0.5}}
    candidates = _entities(population)
    objectives = [("reward", "maximize"), ("quality", "maximize")]
    selector = ParetoDiversitySelector(
        objective_metrics=[MetricTarget(name=name, direction=direction) for name, direction in objectives]
    )

    standard = selector.winner(candidates, evolution_tree=EvolutionTree.from_candidates(candidates))

    assert standard is not None
    assert RANK.winner(population, objectives, []) == standard.label == "agent-10"


def test_winner_train_uses_only_trajectory_finalists() -> None:
    """A candidate removed by trajectory cannot disable the remaining train comparison."""
    population = [_candidate(f"agent-{index}", index, 0.5) for index in range(3)]
    for candidate, trajectory in zip(population, [0.4, 0.8, 0.8], strict=True):
        candidate["rewards"]["validation-trajectory"] = {"metrics": {"aggregate": trajectory}}
    for candidate, reward in zip(population[1:], [0.4, 0.8], strict=True):
        candidate["rewards"]["train"] = {"metrics": {"reward": reward}}
    candidates = _entities(population)
    selector = ParetoDiversitySelector()

    standard = selector.winner(candidates, evolution_tree=EvolutionTree.from_candidates(candidates))

    assert standard is not None
    assert RANK.winner(population, [("reward", "maximize")], []) == standard.label == "agent-2"


def test_winner_cli(tmp_path: Path) -> None:
    """Persisted candidates use trajectory tie-breaking through the winner CLI."""
    for index, aggregate in enumerate([0.4, 0.8]):
        candidate = _candidate(f"agent-{index}", index, 0.5)
        candidate["rewards"].update(
            {"train": {"metrics": {"reward": 0.5}}, "validation-trajectory": {"metrics": {"aggregate": aggregate}}}
        )
        (tmp_path / f"agent-{index}.json").write_text(json.dumps(candidate), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "pareto_rank.py"),
            "--candidates-dir",
            str(tmp_path),
            "--objective",
            "reward:maximize",
            "--winner",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(result.stdout) == {"winner": "agent-1"}


REWARD = [{"name": "reward", "direction": "maximize", "target": None}]


def test_terminate_stops_on_a_target_met_by_a_live_or_baseline_candidate() -> None:
    target = [{"name": "reward", "direction": "maximize", "target": 0.8}]
    killed_child = [_candidate("agent-0", 0, 0.3), _candidate("agent-1", 1, 0.9, killed=1)]
    killed_baseline = [_candidate("agent-0", 0, 0.9, killed=1), _candidate("agent-1", 1, 0.5)]

    assert TERMINATE.decide(killed_child, target, 5, "analysis", 5)["stop"] is False
    decision = TERMINATE.decide(killed_baseline, target, 5, None, 0)
    assert decision["stop"] and decision["stop_reason"] == "objective_reached"


def test_terminate_continues_without_prior_analysis_or_before_the_generation_window_fills() -> None:
    population = [_candidate(f"agent-{g}", g, 0.3) for g in range(3)]

    assert TERMINATE.decide(population, REWARD, 5, None, 5)["reason"] == "no prior round analysis"
    young = TERMINATE.decide(population, REWARD, 5, "analysis", 5)
    assert young["stop"] is False and young["qualitative_check"] is False


def test_terminate_converges_on_a_static_front_and_asks_for_judgment_when_it_moved() -> None:
    static = [_candidate("agent-0", 0, 0.6)] + [_candidate(f"agent-{g}", g, 0.4) for g in range(1, 5)]
    moved = [_candidate("agent-0", 0, 0.3)] + [_candidate(f"agent-{g}", g, 0.3 + g / 10) for g in range(1, 5)]

    converged = TERMINATE.decide(static, REWARD, 5, "analysis", 5)
    assert converged["stop"] and converged["stop_reason"] == "converged"
    judge = TERMINATE.decide(moved, REWARD, 5, "analysis", 5)
    assert judge["stop"] is False and judge["qualitative_check"] is True


def _entities(population: list[dict]) -> list[Any]:
    from experimenter.entities import Candidate, Proposal, ResourceRef, RewardMap, RewardRecord

    return [
        Candidate(
            run_id="r",
            label=c["label"],
            generation=c["generation"],
            killed_generation=c["killed_generation"],
            generated_from=Proposal(ancestor=None, description="d", kind="baseline", payload={}),
            description="d",
            artifact=ResourceRef(uri="file:///agents/" + c["label"], description="d"),
            rewards=RewardMap(
                {channel: RewardRecord(metrics=reward.get("metrics") or {}) for channel, reward in c["rewards"].items()}
            ),
        )
        for c in population
    ]


@pytest.mark.parametrize("min_rounds", [1, 3, 5])
def test_terminate_matches_noaas_convergence_rule(min_rounds: int) -> None:
    from experimenter.experimenter.components.terminator import ConvergenceTerminator

    population = [_candidate("agent-0", 0, 0.5)] + [_candidate(f"agent-{g}", g, 0.5 - g / 100) for g in range(1, 6)]
    terminator = ConvergenceTerminator(min_rounds_before_stopping=min_rounds)

    async def noaa_converged() -> bool:
        decision = await terminator.assess_convergence(candidates=_entities(population), prior_analysis="analysis")
        return decision.stop

    assert TERMINATE.decide(population, REWARD, min_rounds, "analysis", 6)["stop"] is asyncio.run(noaa_converged())


@pytest.mark.parametrize("min_rounds", [0, 1, 3])
@pytest.mark.parametrize("round_num", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("moved", [False, True])
def test_terminate_matches_noaas_run_including_its_round_gate(min_rounds: int, round_num: int, moved: bool) -> None:
    """``ConvergenceTerminator.run``: target first, then the round gate, then convergence; 0 disables the gate."""
    from experimenter.experimenter.components.terminator import ConvergenceTerminator

    def reward(generation: int) -> float:
        return 0.3 + generation / 10 if moved else (0.6 if generation == 0 else 0.4)

    population = [_candidate(f"agent-{g}", g, reward(g)) for g in range(round_num + 1)]
    prior = "analysis" if round_num > 0 else None
    terminator = ConvergenceTerminator(min_rounds_before_stopping=min_rounds)
    judged: list[str] = []

    async def qualitative_stop_check(analysis: str, *_: Any) -> bool:
        judged.append(analysis)
        return False

    object.__setattr__(terminator, "qualitative_stop_check", qualitative_stop_check)
    expected = asyncio.run(terminator.run(round_num=round_num, candidates=_entities(population), prior_analysis=prior))

    decision = TERMINATE.decide(population, REWARD, min_rounds, prior, round_num)
    assert decision["stop"] is expected.stop
    assert decision["qualitative_check"] is bool(judged)


def test_terminate_and_ranking_leave_out_discarded_candidates() -> None:
    discarded = {**_candidate("agent-1", 1, 0.9), "discarded": True}
    population = [_candidate("agent-0", 0, 0.3), discarded, _candidate("agent-2", 1, None)]
    target = [{"name": "reward", "direction": "maximize", "target": 0.8}]

    assert TERMINATE.decide(population, target, 0, "analysis", 1)["stop_reason"] != "objective_reached"
    ranking = RANK.rank(population, [("reward", "maximize")])
    assert "agent-1" not in ranking["ranked_pool"] and ranking["pareto_front"] == ["agent-0"]
    assert ranking["missing_objectives"] == {"agent-2": ["reward"]}
    assert RANK.winner(population, [("reward", "maximize")], []) == "agent-0"


def test_a_failed_evaluation_ranks_and_stops_like_a_missing_score() -> None:
    """An empty validation channel (state_io.py --failed) counts as unmeasured, as in the standard loop."""
    failed = _candidate("agent-1", 1, None)
    failed["rewards"] = {
        "validation": {"metrics": {}, "summary": None, "trials": [], "metadata": {"infrastructure_error": "E"}}
    }
    population = [_candidate("agent-0", 0, 0.3), failed]

    ranking = RANK.rank(population, [("reward", "maximize")])
    assert ranking["missing_objectives"] == {"agent-1": ["reward"]} and ranking["pareto_front"] == ["agent-0"]
    assert sorted(ranking["ranked_pool"]) == ["agent-0", "agent-1"]
    assert RANK.winner(population, [("reward", "maximize")], []) == "agent-0"
    assert TERMINATE.decide(population, REWARD, 1, "analysis", 1)["stop"] is True
