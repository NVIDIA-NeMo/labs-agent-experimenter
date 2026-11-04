#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The goal-tree trajectory scorer, minus its two LLM calls.

The code half of the standard loop's trajectory scorer (``src/experimenter/experimenter/components/trace_scorer.py``) and
its goal-tree validation (``src/experimenter/experimenter/components/goal_tree.py``), standard library only. The goal-tree subagent and the trajectory-scorer subagents do the LLM half.

    goal_tree.py check <tree> [--previous <tree> --round <r>]
        GoalTree.validate_structure + GoalTreeConfig.validate_tree. With --previous it
        first stamps new nodes as GoalTreeGenerator.update does. Rewrites the file in
        GoalTree.to_json() layout.
    goal_tree.py groups --eval-dir <eval-and-optimize> --labels a,b --round <r> --max-tasks <k>
        The (leaf, task) groups to score this round, each with every candidate's trace.
    goal_tree.py check-scores <file> --labels a,b
        One scorer's output: GroupLeafScore per candidate.
    goal_tree.py record --eval-dir <eval-and-optimize> --labels a,b --round <r> --max-tasks <k>
        Writes the ``validation-trajectory`` channel and ``trajectory_detail`` of every
        candidate from the scorers' files, as GoalTreeTrajectoryScorer.run does. A candidate
        with no scored group gets no record and keeps its previous channel (``unscored``).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# GoalTreeConfig defaults; `experimenter codex prepare` refuses a trajectory_scorer_config that changes them.
MAX_DEPTH = 3
MAX_INITIAL_DEPTH = 2
MIN_INITIAL_NODES = 3
MAX_INITIAL_NODES = 4

NODE_KEYS = ("id", "goal", "weight", "children", "added_at_generation", "added_because", "added_by")
CHANNEL = "validation-trajectory"


class TreeError(ValueError):
    """A goal tree the standard loop's models or GoalTreeConfig would reject."""


def _node(raw: Any, path: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise TreeError(f"{path} must be an object")
    node_id, goal, weight = raw.get("id"), raw.get("goal"), raw.get("weight")
    if not isinstance(node_id, str):
        raise TreeError(f"{path}.id must be a string")
    if not isinstance(goal, str):
        raise TreeError(f"{path}.goal must be a string")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0.0 <= weight <= 1.0:
        raise TreeError(f"{path}.weight must be a number in [0, 1]")
    children = raw.get("children", [])
    if not isinstance(children, list):
        raise TreeError(f"{path}.children must be a list")
    generation = raw.get("added_at_generation")
    if generation is not None and (isinstance(generation, bool) or not isinstance(generation, int)):
        raise TreeError(f"{path}.added_at_generation must be an integer or null")
    for key in ("added_because", "added_by"):
        if raw.get(key) is not None and not isinstance(raw.get(key), str):
            raise TreeError(f"{path}.{key} must be a string or null")
    return {
        "id": node_id,
        "goal": goal,
        "weight": float(weight),
        "children": [_node(child, f"{path}.children[{index}]") for index, child in enumerate(children)],
        "added_at_generation": generation,
        "added_because": raw.get("added_because"),
        "added_by": raw.get("added_by"),
    }


def iter_nodes(node: dict[str, Any]) -> list[dict[str, Any]]:
    """``GoalTree._iter_nodes``: every node, depth-first."""
    return [node, *[descendant for child in node["children"] for descendant in iter_nodes(child)]]


def traverse_tree(node: dict[str, Any]) -> list[dict[str, Any]]:
    """``traverse_tree``: the leaves, depth-first."""
    if not node["children"]:
        return [node]
    return [leaf for child in node["children"] for leaf in traverse_tree(child)]


def leaf_weights_by_id(node: dict[str, Any], cumulative_weight: float = 1.0) -> dict[str, float]:
    """``leaf_weights_by_id``: each leaf's product of weights along its path."""
    node_weight = cumulative_weight * node["weight"]
    if not node["children"]:
        return {node["id"]: node_weight}
    weights: dict[str, float] = {}
    for child in node["children"]:
        weights.update(leaf_weights_by_id(child, node_weight))
    return weights


def parse_tree(raw: Any) -> dict[str, Any]:
    """Validate as ``GoalTree`` (fields and ``validate_structure``), filling its defaults."""
    if not isinstance(raw, dict):
        raise TreeError("goal tree must be an object")
    if not isinstance(raw.get("task_id"), str):
        raise TreeError("task_id must be a string")
    generated_at = raw.get("generated_at", datetime.now(UTC).isoformat())
    if not isinstance(generated_at, str):
        raise TreeError("generated_at must be a string")
    frozen = raw.get("frozen", True)
    if not isinstance(frozen, bool):
        raise TreeError("frozen must be a boolean")
    if "root" not in raw:
        raise TreeError("root is required")
    tree = {
        "task_id": raw["task_id"],
        "generated_at": generated_at,
        "frozen": frozen,
        "root": _node(raw["root"], "root"),
    }
    if abs(tree["root"]["weight"] - 1.0) > 1e-3:
        raise TreeError(f"root weight must be 1.0, got {tree['root']['weight']}")
    seen: set[str] = set()
    for node in iter_nodes(tree["root"]):
        if node["id"] in seen:
            raise TreeError(f"duplicate node id {node['id']!r}")
        seen.add(node["id"])
        if not node["goal"].strip():
            raise TreeError(f"node {node['id']!r} has empty goal")
        if node["children"]:
            total = sum(child["weight"] for child in node["children"])
            if abs(total - 1.0) > 1e-3:
                raise TreeError(f"children of {node['id']!r} have weights summing to {total:.3f}; expected 1.0")
    return tree


def validate_tree(tree: dict[str, Any]) -> dict[str, Any]:
    """``GoalTreeConfig.validate_tree`` with the default limits."""

    def visit(node: dict[str, Any], depth: int) -> None:
        if depth > MAX_DEPTH:
            raise TreeError(f"goal tree exceeds max depth {MAX_DEPTH} at node {node['id']!r}")
        if node["added_at_generation"] is None and depth > MAX_INITIAL_DEPTH:
            raise TreeError(f"initial goal tree nodes exceed max depth {MAX_INITIAL_DEPTH} at node {node['id']!r}")
        for child in node["children"]:
            visit(child, depth + 1)

    visit(tree["root"], 1)
    initial = [node for node in iter_nodes(tree["root"]) if node["added_at_generation"] is None]
    if not MIN_INITIAL_NODES <= len(initial) <= MAX_INITIAL_NODES:
        raise TreeError(
            f"initial goal tree must have {MIN_INITIAL_NODES}-{MAX_INITIAL_NODES} nodes, got {len(initial)}"
        )
    return tree


def stamp_new_nodes(tree: dict[str, Any], previous: dict[str, Any], round_num: int) -> None:
    """``GoalTreeGenerator.update``: a node the previous tree lacked is the analyzer's, from this round."""
    prior_ids = {node["id"] for node in iter_nodes(previous["root"])}
    for node in iter_nodes(tree["root"]):
        if node["id"] not in prior_ids and node["added_at_generation"] is None:
            node["added_at_generation"] = round_num
            if node["added_by"] is None:
                node["added_by"] = "analyzer"


def _ordered(node: dict[str, Any]) -> dict[str, Any]:
    return {
        key: [_ordered(child) for child in node["children"]] if key == "children" else node[key] for key in NODE_KEYS
    }


def to_json(tree: dict[str, Any]) -> str:
    """``GoalTree.to_json()``: ``model_dump`` field order, indent 2."""
    return json.dumps(
        {
            "task_id": tree["task_id"],
            "generated_at": tree["generated_at"],
            "frozen": tree["frozen"],
            "root": _ordered(tree["root"]),
        },
        indent=2,
    )


def load_tree(path: Path) -> dict[str, Any]:
    """``GoalTree.from_path``: parse, then apply the config limits."""
    return validate_tree(parse_tree(json.loads(path.read_text(encoding="utf-8"))))


def latest_tree_path(analysis_dir: Path) -> Path | None:
    """``_latest_goal_tree_path``: the highest-numbered ``round-N-goal.json``."""
    best: tuple[int, Path] | None = None
    for path in analysis_dir.glob("round-*-goal.json"):
        try:
            number = int(path.stem.split("-")[1])
        except (IndexError, ValueError):
            continue
        if best is None or number > best[0]:
            best = (number, path)
    return best[1] if best else None


def _candidates(eval_dir: Path, labels: list[str]) -> dict[str, dict[str, Any]]:
    return {
        label: json.loads((eval_dir / "candidates" / f"{label}.json").read_text(encoding="utf-8")) for label in labels
    }


def _objectives(eval_dir: Path) -> list[tuple[str, str]]:
    """The run's objective function as (name, direction); the default is reward, maximized."""
    try:
        snapshot = json.loads((eval_dir / "run.json").read_text(encoding="utf-8")).get("config_snapshot") or {}
    except (OSError, ValueError):
        snapshot = {}
    targets = [
        (str(target["name"]), str(target.get("direction", "maximize")))
        for target in snapshot.get("objective_function") or []
        if isinstance(target, dict) and target.get("name")
    ]
    return targets or [("reward", "maximize")]


def _trial_metrics(trial: dict[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    for name, metric in (trial.get("metrics") or {}).items():
        value = metric.get("value") if isinstance(metric, dict) else metric
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values[name] = float(value)
    return values


def _group_priority(
    task_id: str, trials: dict[str, dict[str, float]], objectives: list[tuple[str, str]]
) -> tuple[int, tuple[float, ...], str]:
    """``_trace_group_priority``: objective ties first, worst first in configured order, then task id."""
    scores = []
    for metrics in trials.values():
        projected = []
        for name, direction in objectives:
            if name not in metrics:
                return (1, (), task_id)
            projected.append(metrics[name] if direction == "maximize" else -metrics[name])
        if not all(math.isfinite(value) for value in projected):
            return (1, (), task_id)
        scores.append(tuple(projected))
    if len(set(scores)) == 1:
        return (0, scores[0], task_id)
    return (1, (), task_id)


def plan(eval_dir: Path, labels: list[str], round_num: int, max_tasks: int | None) -> dict[str, Any]:
    """``_reward_trajectories`` up to the scoring calls: which (leaf, task) groups to score."""
    tree_path = latest_tree_path(eval_dir / "analysis")
    if tree_path is None:
        return {"skip": "no goal tree found"}
    expected = eval_dir / "analysis" / f"round-{round_num + 1}-goal.json"
    if not expected.is_file():
        # GoalTreeTrajectoryScorer.run updates the tree from round r's analysis before it scores.
        raise TreeError(f"{expected} is missing: run the goal-tree update for round {round_num} first")
    try:
        tree = load_tree(tree_path)
    except (OSError, ValueError) as exc:
        return {"skip": f"invalid goal tree {tree_path}: {exc}"}
    if len(labels) == 1:
        return {"skip": "only one agent to score"}
    traces_by_task: dict[str, dict[str, str]] = {}
    metrics_by_task: dict[str, dict[str, dict[str, float]]] = {}
    for label, candidate in _candidates(eval_dir, labels).items():
        record = (candidate.get("rewards") or {}).get("validation")
        if not record:
            continue
        for trial in record.get("trials") or []:
            trace = trial.get("trace")
            uri = trace.get("uri") if isinstance(trace, dict) else None
            if not uri:
                continue
            if label not in traces_by_task.setdefault(trial["task_id"], {}):
                traces_by_task[trial["task_id"]][label] = uri
                metrics_by_task.setdefault(trial["task_id"], {})[label] = _trial_metrics(trial)
    with_traces = {label for by_label in traces_by_task.values() for label in by_label}
    if len(with_traces) < 2:
        return {"skip": "fewer than two agents have traces"}
    complete = {task: by_label for task, by_label in traces_by_task.items() if set(by_label) == with_traces}
    tasks = sorted(complete)
    if max_tasks and len(tasks) > max_tasks:
        # Process evidence is most useful when outcomes cannot distinguish agents,
        # especially shared failures where partial progress can guide improvement.
        objectives = _objectives(eval_dir)
        tasks.sort(key=lambda task: _group_priority(task, metrics_by_task[task], objectives))
        tasks = tasks[:max_tasks]
    if not tasks:
        return {"skip": "no complete trace groups"}
    leaves = traverse_tree(tree["root"])
    scratch = eval_dir / "analysis" / "scratch"
    return {
        "skip": None,
        "tree": str(tree_path),
        "agents": sorted(with_traces),
        "tasks": tasks,
        "groups": [
            {
                "node_id": leaf["id"],
                "goal": leaf["goal"],
                "task_id": task,
                "traces": dict(sorted(complete[task].items())),
                "output": str(scratch / f"trajectory-{round_num}-{leaf['id']}-{task}.json"),
            }
            for leaf in leaves
            for task in tasks
        ],
    }


def check_scores(document: Any, labels: list[str]) -> list[str]:
    """``dict[str, GroupLeafScore]`` for exactly the group's candidates."""
    if not isinstance(document, dict):
        return ["scores must be an object keyed by agent label"]
    problems = [f"{label}: missing score" for label in labels if label not in document]
    problems += [f"{label}: not in this group" for label in document if label not in labels]
    for label, entry in document.items():
        if not isinstance(entry, dict):
            problems.append(f"{label}: must be an object with score, reason, span_ids")
            continue
        score = entry.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0.0 <= score <= 1.0:
            problems.append(f"{label}: score must be a number in [0, 1]")
        if not isinstance(entry.get("reason"), str) or not entry["reason"].strip():
            problems.append(f"{label}: reason must cite the trace evidence")
        span_ids = entry.get("span_ids", [])
        if not isinstance(span_ids, list) or not all(isinstance(item, str) for item in span_ids):
            problems.append(f"{label}: span_ids must be a list of span id strings")
    return problems


def _detail(entry: dict[str, Any]) -> dict[str, Any]:
    """``_trajectory_detail_from_reward``: the reward and its explanation."""
    detail: dict[str, Any] = {"reward": float(entry.get("reward", entry.get("score", 0.0)))}
    explanation = entry.get("reason") or entry.get("explanation") or ""
    if explanation:
        detail["explanation"] = str(explanation)
    return detail


def record(eval_dir: Path, labels: list[str], round_num: int, max_tasks: int | None) -> dict[str, Any]:
    """Aggregate the scorers' files and write each candidate's channel, as ``run`` does."""
    groups = plan(eval_dir, labels, round_num, max_tasks)
    if groups["skip"] is not None:
        return {"skipped": groups["skip"]}
    tree = load_tree(Path(groups["tree"]))
    leaves = traverse_tree(tree["root"])
    weights = leaf_weights_by_id(tree["root"])
    scores: dict[str, dict[str, dict[str, dict[str, Any]]]] = {leaf["id"]: {} for leaf in leaves}
    failed: list[str] = []
    for group in groups["groups"]:
        output = Path(group["output"])
        try:
            document = json.loads(output.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            failed.append(f"{output.name}: {exc}")
            continue
        problems = check_scores(document, list(group["traces"]))
        if problems:
            # A failed scoring call is skipped; the channel is optional.
            failed.append(f"{output.name}: {'; '.join(problems)}")
            continue
        scores[group["node_id"]][group["task_id"]] = {label: _detail(entry) for label, entry in document.items()}
    written: dict[str, Any] = {}
    skipped: list[str] = []
    for label, candidate in _candidates(eval_dir, labels).items():
        details = {
            leaf["id"]: {task: by_label[label] for task, by_label in scores[leaf["id"]].items() if label in by_label}
            for leaf in leaves
        }
        node_means = {
            node_id: sum(item["reward"] for item in by_task.values()) / len(by_task)
            for node_id, by_task in details.items()
            if by_task
        }
        if not node_means:
            # No scored group for this candidate: no record, so its last channel stays, as in ``run``.
            skipped.append(label)
            continue
        aggregate = sum(weights[leaf["id"]] * node_means.get(leaf["id"], 0.0) for leaf in leaves)
        candidate.setdefault("rewards", {})[CHANNEL] = {
            "metrics": {"aggregate": aggregate, **node_means},
            "summary": None,
            "trials": [],
            "metadata": {},
        }
        candidate["trajectory_detail"] = details
        _atomic_write(eval_dir / "candidates" / f"{label}.json", candidate)
        written[label] = round(aggregate, 6)
    return {"tree": groups["tree"], "aggregate": written, "unscored": skipped, "failed_groups": failed}


def _atomic_write(path: Path, value: object) -> None:
    # state_io.atomic_write_json, inlined so this script can run on its own.
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _labels(text: str) -> list[str]:
    return [label.strip() for label in text.split(",") if label.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("path", type=Path)
    check.add_argument("--previous", type=Path, help="the tree this one updates (GoalTreeGenerator.update)")
    check.add_argument("--round", type=int, help="the round whose analysis the update read")
    for name in ("groups", "record"):
        command = commands.add_parser(name)
        command.add_argument("--eval-dir", type=Path, required=True)
        command.add_argument("--labels", required=True, help="this round's candidates: survivors and new builds")
        command.add_argument("--round", type=int, required=True)
        command.add_argument("--max-tasks", type=int, default=None)
    scores = commands.add_parser("check-scores")
    scores.add_argument("path", type=Path)
    scores.add_argument("--labels", required=True)
    arguments = parser.parse_args()

    if arguments.command == "check":
        try:
            tree = parse_tree(json.loads(arguments.path.read_text(encoding="utf-8")))
            if arguments.previous is not None:
                if arguments.round is None:
                    raise TreeError("--previous needs --round")
                stamp_new_nodes(
                    tree, parse_tree(json.loads(arguments.previous.read_text(encoding="utf-8"))), arguments.round
                )
            validate_tree(tree)
        except (OSError, ValueError) as exc:
            print(f"{arguments.path}: {exc}", file=sys.stderr)
            return 1
        arguments.path.write_text(to_json(tree), encoding="utf-8")
        print(f"{arguments.path}: ok ({len(traverse_tree(tree['root']))} leaves)")
        return 0
    if arguments.command == "check-scores":
        problems = check_scores(json.loads(arguments.path.read_text(encoding="utf-8")), _labels(arguments.labels))
        for problem in problems:
            print(f"{arguments.path}: {problem}", file=sys.stderr)
        if not problems:
            print(f"{arguments.path}: ok")
        return 1 if problems else 0
    run = plan if arguments.command == "groups" else record
    try:
        result = run(arguments.eval_dir, _labels(arguments.labels), arguments.round, arguments.max_tasks)
    except TreeError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
