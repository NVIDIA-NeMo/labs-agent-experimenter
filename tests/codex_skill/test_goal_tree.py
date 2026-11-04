# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``goal_tree.py`` is NOOA's goal-tree validation and trajectory aggregation, standard library only.

Each test runs the same input through NOOA's own classes (``GoalTree``, ``GoalTreeConfig``,
``GoalTreeTrajectoryScorer._reward_trajectories``) and through the script, and requires the
same outcome.
"""

import asyncio
import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from experimenter.entities import Candidate, MetricTarget, TrialResult
from experimenter.experimenter.components import goal_tree as nooa_goal_tree
from experimenter.experimenter.components import trace_scorer

SKILLS_ROOT = Path(__file__).parents[2] / "src" / "experimenter" / "skills" / "experimenter-codex"


def _module() -> Any:
    spec = importlib.util.spec_from_file_location("skill_goal_tree", SKILLS_ROOT / "scripts" / "goal_tree.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GT = _module()


def _leaf(node_id: str, weight: float, **extra: Any) -> dict[str, Any]:
    return {"id": node_id, "goal": f"Observable step {node_id}.", "weight": weight, "children": [], **extra}


def _tree(*children: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": "train",
        "generated_at": "2026-10-16T00:00:00+00:00",
        "frozen": True,
        "root": {"id": "answer-task", "goal": "Answer the question.", "weight": 1.0, "children": list(children)},
    }


VALID = _tree(_leaf("establish-method", 0.25), _leaf("retrieve-and-compute", 0.55), _leaf("validate-and-render", 0.2))
UPDATED = _tree(
    {
        **_leaf("establish-method", 0.25),
        "children": [
            _leaf(
                "interpret-unrestricted-applicability",
                1.0,
                added_at_generation=0,
                added_because="null applicability lists",
                added_by="analyzer",
            )
        ],
    },
    _leaf("retrieve-and-compute", 0.55),
    _leaf("validate-and-render", 0.2),
)


def _variants() -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {"valid": VALID, "updated": UPDATED}
    bad_sum = copy.deepcopy(VALID)
    bad_sum["root"]["children"][0]["weight"] = 0.5
    cases["weights do not sum"] = bad_sum
    duplicate = copy.deepcopy(VALID)
    duplicate["root"]["children"][1]["id"] = "establish-method"
    cases["duplicate id"] = duplicate
    empty_goal = copy.deepcopy(VALID)
    empty_goal["root"]["children"][2]["goal"] = "  "
    cases["empty goal"] = empty_goal
    root_weight = copy.deepcopy(VALID)
    root_weight["root"]["weight"] = 0.9
    cases["root weight"] = root_weight
    too_few = _tree(_leaf("only-phase", 1.0))
    cases["too few initial nodes"] = too_few
    too_many = _tree(*[_leaf(f"phase-{index}", 0.25) for index in range(4)])
    cases["too many initial nodes"] = too_many
    too_deep_initial = _tree({**_leaf("phase-a", 1.0), "children": [_leaf("sub-a", 1.0)]})
    cases["initial node too deep"] = too_deep_initial
    too_deep = copy.deepcopy(UPDATED)
    too_deep["root"]["children"][0]["children"][0]["children"] = [
        _leaf("too-deep", 1.0, added_at_generation=1, added_by="analyzer")
    ]
    cases["exceeds max depth"] = too_deep
    weight_range = copy.deepcopy(VALID)
    weight_range["root"]["children"][0]["weight"] = 1.5
    cases["weight out of range"] = weight_range
    no_root = {"task_id": "train"}
    cases["no root"] = no_root
    return cases


def _nooa_accepts(raw: dict[str, Any]) -> bool:
    try:
        nooa_goal_tree.GoalTreeConfig().validate_tree(nooa_goal_tree.GoalTree.model_validate(copy.deepcopy(raw)))
    except ValueError:
        return False
    return True


def _script_accepts(raw: dict[str, Any]) -> bool:
    try:
        GT.validate_tree(GT.parse_tree(copy.deepcopy(raw)))
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("name", sorted(_variants()))
def test_validation_agrees_with_nooa(name: str) -> None:
    raw = _variants()[name]
    assert _script_accepts(raw) == _nooa_accepts(raw) == (name in {"valid", "updated"})


def test_limits_match_nooa_defaults() -> None:
    config = nooa_goal_tree.GoalTreeConfig()
    assert (GT.MAX_DEPTH, GT.MAX_INITIAL_DEPTH, GT.MIN_INITIAL_NODES, GT.MAX_INITIAL_NODES) == (
        config.max_depth,
        config.max_initial_depth,
        config.min_initial_nodes,
        config.max_initial_nodes,
    )


@pytest.mark.parametrize("raw", [VALID, UPDATED])
def test_check_rewrites_in_nooa_layout(tmp_path: Path, raw: dict[str, Any]) -> None:
    minimal = json.loads(json.dumps(raw))
    for node in GT.iter_nodes(minimal["root"]):
        for key in ("added_at_generation", "added_because", "added_by"):
            node.setdefault(key, None)
    path = tmp_path / "round-0-goal.json"
    path.write_text(json.dumps({"root": minimal["root"], "task_id": "train", "generated_at": raw["generated_at"]}))

    tree = GT.parse_tree(json.loads(path.read_text()))

    assert GT.to_json(tree) == nooa_goal_tree.GoalTree.model_validate(minimal).to_json()


def test_new_nodes_are_stamped_as_nooa_update_does() -> None:
    previous = GT.parse_tree(copy.deepcopy(VALID))
    proposed = copy.deepcopy(UPDATED)
    child = proposed["root"]["children"][0]["children"][0]
    child.pop("added_at_generation")
    child.pop("added_by")
    tree = GT.parse_tree(proposed)

    GT.stamp_new_nodes(tree, previous, 3)

    stamped = GT.iter_nodes(tree["root"])[2]
    assert (stamped["added_at_generation"], stamped["added_by"]) == (3, "analyzer")
    assert all(node["added_at_generation"] is None for node in GT.iter_nodes(tree["root"]) if node is not stamped)


# Per-task rewards: 0004 and 0005 tell the agents apart; 0019, 0028 and 0049 are objective
# ties, which NOOA scores first (worst first), so a cap of 3 picks those.
REWARDS = {"dabstep-0019": 0.0, "dabstep-0028": 0.0, "dabstep-0049": 1.0}


def _reward(label: str, task: str) -> float:
    return REWARDS.get(task, float(label.endswith("0")))


def _candidate(label: str, run_dir: Path, tasks: list[str]) -> dict[str, Any]:
    trials = [
        {
            "id": f"{label}-{task}",
            "task_id": task,
            "attempt": None,
            "status": "completed",
            "trace": {"uri": (run_dir / "traces" / f"{label}-{task}.jsonl").as_uri(), "description": "trace"},
            "outputs": {},
            "resources": {},
            "metrics": {"reward": {"name": "reward", "value": _reward(label, task), "metadata": {}}},
            "error": None,
            "metadata": {},
        }
        for task in tasks
    ]
    return {
        "run_id": "run",
        "label": label,
        "ancestor": None,
        "generation": 0,
        "generated_from": {"ancestor": None, "description": "baseline", "kind": "baseline", "payload": {}},
        "description": "baseline",
        "artifact": {"uri": f"file:///agents/{label}", "description": "candidate"},
        "rewards": {"validation": {"metrics": {"reward": 1.0}, "summary": None, "trials": trials, "metadata": {}}},
        "trajectory_detail": None,
        "killed_generation": None,
        "discarded": False,
    }


def _score(label: str, node_id: str, task: str) -> float:
    # Deterministic, label-, node- and task-dependent, and distinct per label.
    return round((sum(map(ord, label + node_id + task)) % 97) / 100, 2)


def test_record_matches_nooa_reward_trajectories(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval-and-optimize"
    (eval_dir / "analysis").mkdir(parents=True)
    (eval_dir / "candidates").mkdir()
    (eval_dir / "analysis" / "round-0-goal.json").write_text(json.dumps(VALID))
    (eval_dir / "analysis" / "round-1-goal.json").write_text(json.dumps(UPDATED))
    with pytest.raises(GT.TreeError, match="round-2-goal.json is missing"):
        GT.plan(eval_dir, ["agent-0", "agent-2"], 1, 3)
    tasks = {
        "agent-0": ["dabstep-0004", "dabstep-0005", "dabstep-0016", "dabstep-0019", "dabstep-0028", "dabstep-0049"],
        "agent-2": ["dabstep-0004", "dabstep-0005", "dabstep-0016", "dabstep-0019", "dabstep-0028", "dabstep-0049"],
        # agent-4 lacks 0016, so NOOA drops that task for everyone.
        "agent-4": ["dabstep-0004", "dabstep-0005", "dabstep-0019", "dabstep-0028", "dabstep-0049"],
    }
    for label, label_tasks in tasks.items():
        (eval_dir / "candidates" / f"{label}.json").write_text(json.dumps(_candidate(label, tmp_path, label_tasks)))
    labels = sorted(tasks)

    plan = GT.plan(eval_dir, labels, 0, 3)
    assert plan["tasks"] == ["dabstep-0019", "dabstep-0028", "dabstep-0049"]
    assert {group["node_id"] for group in plan["groups"]} == {
        "interpret-unrestricted-applicability",
        "retrieve-and-compute",
        "validate-and-render",
    }
    for group in plan["groups"]:
        output = Path(group["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        scores = {
            label: {"score": _score(label, group["node_id"], group["task_id"]), "reason": "cited", "span_ids": []}
            for label in group["traces"]
        }
        if group["node_id"] == "validate-and-render" and group["task_id"] == "dabstep-0028":
            continue  # a failed scoring call, which NOOA skips
        output.write_text(json.dumps(scores))

    summary = GT.record(eval_dir, labels, 0, 3)
    assert len(summary["failed_groups"]) == 1

    scorer = trace_scorer.GoalTreeTrajectoryScorer.__new__(trace_scorer.GoalTreeTrajectoryScorer)
    scorer.workspace = tmp_path
    scorer._goal_config = nooa_goal_tree.GoalTreeConfig()
    scorer._max_trajectory_tasks = 3

    async def score_group(node: Any, trials: dict[str, TrialResult], dataset: Any) -> list[Any]:
        task = next(iter(trials.values())).task_id
        if node.id == "validate-and-render" and task == "dabstep-0028":
            raise RuntimeError("scoring failed")
        return [
            trace_scorer.AgentLeafScore(agent_id=label, score=_score(label, node.id, task), reason="cited")
            for label in trials
        ]

    object.__setattr__(scorer, "score_group", score_group)
    candidates = [Candidate.model_validate(_candidate(label, tmp_path, tasks[label])) for label in labels]
    objectives = [MetricTarget(name="reward", direction="maximize")]
    expected = asyncio.run(
        scorer._reward_trajectories(dataset=None, candidates=candidates, objective_metrics=objectives)
    )

    for label in labels:
        written = json.loads((eval_dir / "candidates" / f"{label}.json").read_text())
        assert written["rewards"]["validation-trajectory"]["metrics"] == pytest.approx(expected[label]["reward"])
        assert written["trajectory_detail"] == expected[label]["details"]
        assert written["rewards"]["validation"]["metrics"] == {"reward": 1.0}
        Candidate.model_validate(written)


def test_groups_skip_when_nooa_would(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval-and-optimize"
    (eval_dir / "analysis").mkdir(parents=True)
    (eval_dir / "candidates").mkdir()
    assert GT.plan(eval_dir, ["agent-0", "agent-1"], 0, 5)["skip"] == "no goal tree found"
    (eval_dir / "analysis" / "round-0-goal.json").write_text(json.dumps(VALID))
    (eval_dir / "analysis" / "round-1-goal.json").write_text(json.dumps(VALID))
    (eval_dir / "candidates" / "agent-0.json").write_text(json.dumps(_candidate("agent-0", tmp_path, ["t1"])))
    assert GT.plan(eval_dir, ["agent-0"], 0, 5)["skip"] == "only one agent to score"
    without = _candidate("agent-1", tmp_path, [])
    without["rewards"] = {}
    (eval_dir / "candidates" / "agent-1.json").write_text(json.dumps(without))
    assert GT.plan(eval_dir, ["agent-0", "agent-1"], 0, 5)["skip"] == "fewer than two agents have traces"


def _scored_run(tmp_path: Path, labels: list[str], *, traceless: str | None = None) -> Path:
    eval_dir = tmp_path / "eval-and-optimize"
    (eval_dir / "analysis").mkdir(parents=True)
    (eval_dir / "candidates").mkdir()
    (eval_dir / "analysis" / "round-0-goal.json").write_text(json.dumps(VALID))
    (eval_dir / "analysis" / "round-1-goal.json").write_text(json.dumps(VALID))
    previous = {"metrics": {"aggregate": 0.42}, "summary": None, "trials": [], "metadata": {}}
    for label in labels:
        candidate = _candidate(label, tmp_path, [] if label == traceless else ["dabstep-0004", "dabstep-0005"])
        candidate["rewards"][GT.CHANNEL] = previous
        (eval_dir / "candidates" / f"{label}.json").write_text(json.dumps(candidate))
    return eval_dir


def _channel(eval_dir: Path, label: str) -> dict[str, Any]:
    return json.loads((eval_dir / "candidates" / f"{label}.json").read_text())["rewards"][GT.CHANNEL]


def test_a_traceless_candidate_keeps_its_previous_channel(tmp_path: Path) -> None:
    """NOOA's ``_reward_trajectories`` skips an agent with no scored node (``if not node_means``)."""
    eval_dir = _scored_run(tmp_path, ["agent-0", "agent-2", "agent-4"], traceless="agent-4")
    plan = GT.plan(eval_dir, ["agent-0", "agent-2", "agent-4"], 0, 5)
    for group in plan["groups"]:
        Path(group["output"]).parent.mkdir(parents=True, exist_ok=True)
        Path(group["output"]).write_text(
            json.dumps({label: {"score": 0.5, "reason": "r"} for label in group["traces"]})
        )

    summary = GT.record(eval_dir, ["agent-0", "agent-2", "agent-4"], 0, 5)

    assert summary["unscored"] == ["agent-4"] and sorted(summary["aggregate"]) == ["agent-0", "agent-2"]
    assert _channel(eval_dir, "agent-4")["metrics"] == {"aggregate": 0.42}
    assert _channel(eval_dir, "agent-0")["metrics"]["aggregate"] == pytest.approx(0.5)


def test_when_every_group_fails_no_channel_is_rewritten(tmp_path: Path) -> None:
    eval_dir = _scored_run(tmp_path, ["agent-0", "agent-2"])

    summary = GT.record(eval_dir, ["agent-0", "agent-2"], 0, 5)

    assert summary["aggregate"] == {} and summary["unscored"] == ["agent-0", "agent-2"]
    assert summary["failed_groups"]
    assert all(_channel(eval_dir, label)["metrics"] == {"aggregate": 0.42} for label in ("agent-0", "agent-2"))
