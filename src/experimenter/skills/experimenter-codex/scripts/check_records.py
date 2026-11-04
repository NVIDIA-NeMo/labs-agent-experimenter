#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check skill-written analysis and proposal records against the Experimenter's record shapes.

Standard library only, like the other helpers. It mirrors the structural rules the
standard loop's models enforce (``CandidateAnalysis``, ``CodeChange``) so a record they
would refuse is caught when it is written, not when the run is continued.
It checks shape, never judgment: whether a diagnosis is right is the analyst's call.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

OPTIMIZATION_TYPES = frozenset(
    {
        "edit_method",
        "edit_concrete_method",
        "edit_tool",
        "edit_skill",
        "edit_context",
        "edit_llm",
        "edit_config",
        "add_method",
        "add_concrete_method",
        "add_subagent",
        "add_tool",
        "add_llm",
        "add_skill",
        "remove_method",
        "remove_concrete_method",
        "remove_subagent",
        "remove_tool",
        "remove_llm",
        "remove_skill",
        "split_method",
        "merge_method",
        "make_method_concrete",
        "make_method_abstract",
    }
)
# AnalyzerConfig's defaults; the run's own values come from loop-inputs.md.
MAX_TRIALS = 5
MAX_DIVERGENT_PAIRS = 3
MECHANICAL_ISSUE_TYPES = frozenset({"environment", "infrastructure", "evaluation", "tool"})
CANDIDATE_LABEL = re.compile(r"agent-[0-9]+")


def _text(value: Any, where: str, problems: list[str], *, allow_empty: bool = False) -> None:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        problems.append(f"{where} must be a non-empty string")


def _number_map(value: Any, where: str, problems: list[str]) -> None:
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and isinstance(item, (int, float)) and not isinstance(item, bool)
        for key, item in value.items()
    ):
        problems.append(f"{where} must map metric names to numbers")


def _copied_diagnostics(trials: list[Any]) -> list[str]:
    """Flag failure diagnostics repeated verbatim across different tasks.

    Each diagnostic is read off its own trace, so two tasks cannot share the same
    decisive span text or the same root-cause wording; a shared mechanism belongs in a
    failure cluster instead.
    """
    problems: list[str] = []
    seen: dict[tuple[str, str], str] = {}
    for trial in trials:
        if not isinstance(trial, dict) or not isinstance(trial.get("diagnostic"), dict):
            continue
        diagnostic = trial["diagnostic"]
        if diagnostic.get("outcome") != "FAILURE":
            continue
        point = diagnostic.get("failure_point")
        texts = {"root_cause": diagnostic.get("root_cause")}
        if isinstance(point, dict):
            texts["failure_point"] = f"{point.get('observation')}\n{point.get('mistake')}"
        for field, text in texts.items():
            if not isinstance(text, str) or not text.strip():
                continue
            earlier = seen.setdefault((field, " ".join(text.split())), trial.get("task_id"))
            if earlier != trial.get("task_id"):
                problems.append(
                    f"trial {trial.get('task_id')!r} repeats the {field} of trial {earlier!r} verbatim; "
                    "diagnose each failure from its own trace and put the shared mechanism in a cluster"
                )
    return problems


def check_candidate_analysis(
    analysis: Any,
    *,
    label: str | None = None,
    max_trials: int = MAX_TRIALS,
    max_divergent_pairs: int = MAX_DIVERGENT_PAIRS,
) -> list[str]:
    """Return every structural problem in one ``CandidateAnalysis`` document.

    ``max_trials`` and ``max_divergent_pairs`` are the run's ``AnalyzerConfig`` limits: the
    standard analyzer triages at most that many trials and narrates at most that many
    divergent peer pairs.
    """
    problems: list[str] = []
    if not isinstance(analysis, dict):
        return ["analysis must be an object"]
    _text(analysis.get("agent_id"), "agent_id", problems)
    if label is not None and analysis.get("agent_id") != label:
        problems.append(f"agent_id {analysis.get('agent_id')!r} does not match its key {label!r}")
    _number_map(analysis.get("aggregate_metrics"), "aggregate_metrics", problems)

    trials = analysis.get("trial_analyses")
    if not isinstance(trials, list):
        problems.append("trial_analyses must be a list")
        trials = []
    if len(trials) > max_trials:
        problems.append(f"trial_analyses has {len(trials)} trials; analyze at most max_trials ({max_trials})")
    for index, trial in enumerate(trials):
        where = f"trial_analyses[{index}]"
        if not isinstance(trial, dict):
            problems.append(f"{where} must be an object")
            continue
        for key in ("task_id", "trial_id", "selection_reason"):
            _text(trial.get(key), f"{where}.{key}", problems)
        _number_map(trial.get("metrics"), f"{where}.metrics", problems)
        diagnostic = trial.get("diagnostic")
        if not isinstance(diagnostic, dict):
            problems.append(f"{where}.diagnostic must be an object")
            continue
        if diagnostic.get("outcome") not in {"SUCCESS", "FAILURE"}:
            problems.append(f"{where}.diagnostic.outcome must be SUCCESS or FAILURE")
        for key in ("summary", "root_cause"):
            _text(diagnostic.get(key), f"{where}.diagnostic.{key}", problems)
        if "task_context" in diagnostic:
            _text(diagnostic.get("task_context"), f"{where}.diagnostic.task_context", problems, allow_empty=True)
        point = diagnostic.get("failure_point")
        if point is not None:
            if not isinstance(point, dict):
                problems.append(
                    f"{where}.diagnostic.failure_point must be null or an object "
                    "{span_index, observation, mistake}, not a string"
                )
            else:
                if not isinstance(point.get("span_index"), int) or isinstance(point.get("span_index"), bool):
                    problems.append(f"{where}.diagnostic.failure_point.span_index must be an integer")
                for key in ("observation", "mistake"):
                    _text(point.get(key), f"{where}.diagnostic.failure_point.{key}", problems)
    problems.extend(_copied_diagnostics(trials))

    classification = analysis.get("failure_classification")
    if not isinstance(classification, dict):
        problems.append("failure_classification must be an object")
    else:
        clusters = classification.get("clusters")
        if not isinstance(clusters, list):
            problems.append("failure_classification.clusters must be a list")
            clusters = []
        for index, cluster in enumerate(clusters):
            where = f"failure_classification.clusters[{index}]"
            if not isinstance(cluster, dict):
                problems.append(f"{where} must be an object")
                continue
            for key in ("root_cause", "pattern"):
                _text(cluster.get(key), f"{where}.{key}", problems)
            tasks = cluster.get("affected_tasks")
            if not isinstance(tasks, list) or not tasks or not all(isinstance(task, str) and task for task in tasks):
                problems.append(f"{where}.affected_tasks must be a non-empty list of task ids")
            elif len(tasks) != len(set(tasks)):
                problems.append(f"{where}.affected_tasks must not repeat a task id")
        mechanical = classification.get("mechanical")
        if not isinstance(mechanical, list):
            problems.append("failure_classification.mechanical must be a list")
            mechanical = []
        for index, error in enumerate(mechanical):
            where = f"failure_classification.mechanical[{index}]"
            if not isinstance(error, dict):
                problems.append(f"{where} must be an object")
                continue
            _text(error.get("task_id"), f"{where}.task_id", problems)
            _text(error.get("description"), f"{where}.description", problems)
            if error.get("issue_type") not in MECHANICAL_ISSUE_TYPES:
                problems.append(f"{where}.issue_type must be one of {sorted(MECHANICAL_ISSUE_TYPES)}")

    peers = analysis.get("peer_comparison")
    if not isinstance(peers, dict):
        problems.append("peer_comparison must be an object")
    else:
        for key in ("divergent_trials", "complementary_patterns"):
            if not isinstance(peers.get(key), list):
                problems.append(f"peer_comparison.{key} must be a list")
        divergent = peers.get("divergent_trials")
        if isinstance(divergent, list) and len(divergent) > max_divergent_pairs:
            problems.append(
                f"peer_comparison.divergent_trials has {len(divergent)} pairs; keep the max_divergent_pairs "
                f"({max_divergent_pairs}) with the largest metric gap"
            )
    return problems


# Optimization types whose lever is executable logic, not text the solver reads.
CODE_CHANGE_TYPES = frozenset(
    {"add_concrete_method", "edit_concrete_method", "add_tool", "edit_tool", "make_method_concrete"}
)


def _functions(root: Path) -> dict[str, ast.AST]:
    """Map ``module:Qualified.name`` to every function definition under *root*."""
    found: dict[str, ast.AST] = {}
    for path in sorted(root.rglob("*.py")):
        if any(part.startswith(".") or part in {"__pycache__", "tests"} for part in path.relative_to(root).parts):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        module = path.relative_to(root).with_suffix("").as_posix()

        def visit(node: ast.AST, prefix: str, module: str = module) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = f"{prefix}{child.name}"
                    found[f"{module}:{name}"] = child
                    visit(child, f"{name}.")
                elif isinstance(child, ast.ClassDef):
                    visit(child, f"{prefix}{child.name}.")

        visit(tree, "")
    return found


def _short(key: str) -> str:
    return key.rsplit(":", 1)[-1].rsplit(".", 1)[-1]


def _is_text(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) or node.value is None or node.value is Ellipsis
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _is_text(node.left) and _is_text(node.right)
    return isinstance(node, ast.Name)  # a variable holding text built in this same body


def _prompt_only(function: ast.AST, prompt_only_names: set[str]) -> bool:
    """True when a function body only stores, returns or forwards instruction text."""
    body = list(getattr(function, "body", []))
    if body and isinstance(body[0], ast.Expr) and _is_text(body[0].value):
        body = body[1:]  # docstring

    def text_call(node: ast.AST | None) -> bool:
        if isinstance(node, ast.Await):
            node = node.value
        if not isinstance(node, ast.Call):
            return False
        target = node.func
        name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
        return name in prompt_only_names

    for statement in body:
        if isinstance(statement, ast.Pass):
            continue
        if isinstance(statement, ast.Expr) and (_is_text(statement.value) or text_call(statement.value)):
            continue
        if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            value = statement.value
            if value is not None and (_is_text(value) or text_call(value)):
                continue
        if isinstance(statement, ast.Return) and (
            statement.value is None or _is_text(statement.value) or text_call(statement.value)
        ):
            continue
        return False
    return True


def check_implementation(candidate_dir: Path, ancestor_dir: Path, optimization_type: str) -> list[str]:
    """Require a code-level optimization type to change executable logic, not only prompt text.

    Functions added or changed relative to the ancestor are classified. A function that only
    stores, returns or concatenates text, or calls such functions, is prompt-only. The full
    DABStep run typed every build add/edit_concrete_method while each "method" only injected
    instructions into the context, so every round re-tested the same lever.
    """
    if optimization_type not in CODE_CHANGE_TYPES:
        return []
    before, after = _functions(ancestor_dir), _functions(candidate_dir)
    changed = {key: node for key, node in after.items() if key not in before or ast.dump(node) != ast.dump(before[key])}
    if not changed:
        return [f"{optimization_type} must add or change a function; no function differs from the ancestor"]
    prompt_only: set[str] = set()
    while True:  # fixpoint: helpers that only call prompt-only helpers are prompt-only too
        grown = {_short(key) for key, node in after.items() if _prompt_only(node, prompt_only)}
        if grown == prompt_only:
            break
        prompt_only = grown
    if any(not _prompt_only(node, prompt_only) for node in changed.values()):
        return []
    return [
        f"{optimization_type} changed only prompt-text functions ({', '.join(sorted(changed))}); "
        "implement the rule as executable logic, or type the change edit_context/edit_skill/edit_method"
    ]


def omitted_survivors(labels: list[str], candidates_dir: Path) -> list[str]:
    """Live candidates (no ``killed_generation``) that a round-level check was not given.

    The analysis, unresolved and proposals checks cover every survivor, as the proposer
    reads every survivor's analysis. A narrower ``--labels`` would hide the
    clusters and peer divergences of the survivors it leaves out.
    """
    live = []
    for path in sorted(candidates_dir.glob("*.json")):
        candidate = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(candidate, dict) and candidate.get("killed_generation") is None:
            live.append(candidate.get("label") or path.stem)
    return [
        f"{label}: survivor missing from --labels; pass every candidate without killed_generation ({', '.join(live)})"
        for label in live
        if label not in labels
    ]


def check_unresolved(analyses: dict[str, Any], candidates_dir: Path, labels: list[str]) -> list[str]:
    """List train failures no survivor has fixed; they forbid ending the loop on zero proposals."""
    outcomes = {
        label: _train_outcomes(json.loads((candidates_dir / f"{label}.json").read_text(encoding="utf-8")))
        for label in labels
        if (candidates_dir / f"{label}.json").is_file()
    }
    mechanical = {
        error.get("task_id")
        for label in labels
        for error in ((analyses.get(label) or {}).get("failure_classification") or {}).get("mechanical") or []
        if isinstance(error, dict)
    }
    tasks = set().union(*(set(o) for o in outcomes.values())) if outcomes else set()
    unresolved = sorted(
        task for task in tasks if task not in mechanical and not any(o.get(task) for o in outcomes.values())
    )
    if not unresolved:
        return []
    return [
        f"train failures no survivor fixes: {', '.join(unresolved)}. Zero proposals is not allowed while "
        "these remain and budget allows a round; change the mechanism (prompt text -> executable code, "
        "or a different lever) instead of stopping"
    ]


def check_usable_proposals(proposals: list[Any], labels: list[str], max_proposals: int) -> list[str]:
    """What the standard proposer drops or truncates (``_usable_improvements``, ``_validate_improvements``).

    It drops a proposal whose ancestor is not a survivor or whose ``optimization_type`` is
    unknown, drops a repeated description (compared after stripping), and keeps at most
    ``max_proposals``. The skill refuses these instead, so the round builds exactly the
    checked set.
    """
    problems: list[str] = []
    seen: dict[str, int] = {}
    for index, proposal in enumerate(proposals):
        if not isinstance(proposal, dict):
            continue
        where = f"proposal {index + 1}"
        if proposal.get("ancestor") not in labels:
            problems.append(f"{where}: ancestor {proposal.get('ancestor')!r} is not a survivor ({', '.join(labels)})")
        if (proposal.get("payload") or {}).get("optimization_type") not in OPTIMIZATION_TYPES:
            problems.append(f"{where}: payload.optimization_type must be one of the OptimizationType values")
        description = proposal.get("description")
        if isinstance(description, str):
            if description.strip() in seen:
                problems.append(f"{where}: same description as proposal {seen[description.strip()]}; drop one")
            seen.setdefault(description.strip(), index + 1)
    if len(proposals) > max_proposals:
        problems.append(f"{len(proposals)} proposals, more than max_proposals ({max_proposals}); keep the first")
    return problems


def check_proposal_set(
    proposals: list[Any], analyses: dict[str, Any], labels: list[str], max_proposals: int
) -> list[str]:
    """The budget-saturation rule: one proposal per unresolved root cause, up to the budget.

    Each failure cluster in the survivors' analyses is a root cause. One proposal may cover several clusters only when it names the stable ``shared_contract``
    that owns them all. Then those clusters count once.
    """
    clusters: dict[frozenset[str], str] = {}
    for label in labels:
        classification = (analyses.get(label) or {}).get("failure_classification") or {}
        for cluster in classification.get("clusters") or []:
            if not isinstance(cluster, dict):
                continue
            tasks = frozenset(task for task in cluster.get("affected_tasks") or [] if isinstance(task, str))
            if tasks:
                clusters.setdefault(tasks, str(cluster.get("root_cause") or "")[:80])
    payloads = [proposal.get("payload") or {} for proposal in proposals if isinstance(proposal, dict)]
    consolidated = 0
    for payload in payloads:
        covered = [tasks for tasks in clusters if tasks & set(payload.get("task_ids") or [])]
        if len(covered) > 1 and payload.get("shared_contract"):
            consolidated += len(covered) - 1
    required = min(max_proposals, len(clusters) - consolidated)
    if len(proposals) >= required:
        return []
    targeted = [set(payload.get("task_ids") or []) for payload in payloads]
    uncovered = [
        f"[{', '.join(sorted(tasks))}] {cause}"
        for tasks, cause in clusters.items()
        if not any(task_ids & tasks for task_ids in targeted)
        or any(
            task_ids & tasks
            and not payload.get("shared_contract")
            and any(task_ids & other for other in clusters if other != tasks)
            for task_ids, payload in zip(targeted, payloads)
        )
    ]
    return [
        f"{len(proposals)} proposal(s) for {len(clusters)} analyzed root cause(s) with max_proposals "
        f"{max_proposals}: write one per root cause up to the budget, consolidating causes only "
        f"under a named shared_contract. Root causes without a proposal of their own: "
        f"{'; '.join(uncovered) or 'none listed'}"
    ]


STOP_REASONS = {"objective_reached", "max_rounds", "max_candidates", "converged", "no_proposals", "budget_exhausted"}
# The Experimenter's ExperimentRun and Candidate models reject any other key.
RUN_KEYS = {
    "id",
    "agent",
    "config_snapshot",
    "strategy",
    "status",
    "progress_completed",
    "progress_total",
    "progress_unit",
    "progress_note",
    "runtime_metadata",
    "usage",
    "winner_agent",
    "summary",
}
CANDIDATE_KEYS = {
    "run_id",
    "label",
    "ancestor",
    "generation",
    "generated_from",
    "description",
    "artifact",
    "rewards",
    "trajectory_detail",
    "killed_generation",
    "discarded",
}


def check_run(run: Any) -> list[str]:
    """Return every structural problem in ``run.json``, which must stay a valid ExperimentRun."""
    if not isinstance(run, dict):
        return ["run.json must be an object"]
    problems = [f"run.json has key {key!r}, which ExperimentRun does not allow" for key in sorted(set(run) - RUN_KEYS)]
    for key in ("id", "agent", "strategy"):
        _text(run.get(key), key, problems)
    if run.get("status") not in {"running", "completed", "failed"}:
        problems.append("status must be running, completed or failed")
    for key in ("config_snapshot", "runtime_metadata"):
        if not isinstance(run.get(key, {}), dict):
            problems.append(f"{key} must be an object")
    return problems


def check_train_batch(batch: Any, candidates: dict[str, Any], labels: list[str]) -> list[str]:
    """Require every survivor's train channel to be this round's batch, as batch mode evaluates it."""
    task_ids = batch.get("task_ids") if isinstance(batch, dict) else None
    if not isinstance(task_ids, list) or not task_ids:
        return ["the batch file must list task_ids"]
    expected = set(task_ids)
    problems = []
    for label in labels:
        train = ((candidates.get(label) or {}).get("rewards") or {}).get("train")
        trials = train.get("trials") if isinstance(train, dict) else None
        if isinstance(train, dict) and (train.get("metadata") or {}).get("infrastructure_error"):
            continue  # its batch evaluation failed and was recorded with state_io.py --failed
        if not isinstance(trials, list) or not trials:
            problems.append(f"{label} has no train channel for this round's batch")
            continue
        seen = {trial.get("task_id") for trial in trials if isinstance(trial, dict)}
        if seen != expected:
            missing = sorted(expected - seen)
            extra = sorted(str(task) for task in seen - expected)
            problems.append(
                f"{label}'s train channel is not this round's batch (missing {missing}, extra {extra}): evaluate it "
                "on the batch and record it with state_io.py --replace"
            )
    return problems


def rounds_from_summaries(analysis_dir: Path) -> int | None:
    """Rounds the run completed: one past the highest ``round-<N>-summary.md``, or None without any."""
    rounds = [
        int(match.group(1))
        for path in analysis_dir.glob("round-*-summary.md")
        if (match := re.fullmatch(r"round-([0-9]+)-summary\.md", path.name)) is not None
    ]
    return max(rounds) + 1 if rounds else None


def check_finalize(run: Any, candidates: list[Any], *, rounds_completed: int | None = None) -> list[str]:
    """Require a completed run to name a stop reason the loop's state supports.

    These are the loop's only ways out: an objective target met, the round or
    candidate limit, Pareto convergence (which ``min_rounds_before_stopping`` gates), a
    round whose re-proposal still produced nothing, or an external budget the run actually
    has. Without a terminator, neither an objective target nor convergence stops the run.
    The round count is ``rounds_completed`` (from the round summaries); without it,
    ``progress_completed`` when it counts rounds. With ``progress_unit: candidate`` it counts
    candidates, so it says nothing about ``max_rounds``.
    """
    if not isinstance(run, dict):
        return ["run.json must be an object"]
    if run.get("status") != "completed":
        return []
    problems = check_run(run)
    if problems:
        return problems
    snapshot = run.get("config_snapshot") or {}
    reason = (run.get("runtime_metadata") or {}).get("stop_reason")
    if reason not in STOP_REASONS:
        return [
            f"runtime_metadata.stop_reason must be one of {', '.join(sorted(STOP_REASONS))} before status is completed"
        ]
    rounds = rounds_completed
    if rounds is None and run.get("progress_unit") != "candidate":
        rounds = run.get("progress_completed")
    generations = {
        candidate.get("generation", 0)
        for candidate in candidates
        if isinstance(candidate, dict)
        and (((candidate.get("rewards") or {}).get("validation") or {}).get("metrics") or {})
    }
    max_rounds = snapshot.get("max_rounds")
    if reason == "max_rounds" and not (
        isinstance(max_rounds, int) and isinstance(rounds, int) and rounds >= max_rounds
    ):
        return [f"stop_reason max_rounds but the run completed {rounds} round(s) of max_rounds {max_rounds}"]
    if reason == "max_candidates":
        limit = snapshot.get("max_candidates")
        built = sum(isinstance(c, dict) and c.get("label") not in (None, "agent-0") for c in candidates)
        if not isinstance(limit, int) or built < limit:
            return [f"stop_reason max_candidates but the run built {built} of max_candidates {limit}"]
    if reason in {"converged", "objective_reached"} and "terminator" in snapshot and snapshot["terminator"] is None:
        return [f"stop_reason {reason} but the run has no terminator: it stops only on its limits or no proposals"]
    if reason == "converged":
        minimum = snapshot.get("min_rounds_before_stopping")
        if not isinstance(minimum, int) or len(generations) < minimum:
            return [
                f"stop_reason converged needs {minimum} scored generations (min_rounds_before_stopping); the run has "
                f"{len(generations)}. A younger run cannot converge: continue"
            ]
    if reason == "objective_reached" and not any(
        isinstance(target, dict) and target.get("target") is not None
        for target in snapshot.get("objective_function") or []
    ):
        return ["stop_reason objective_reached but no objective_function entry sets a target"]
    if reason == "budget_exhausted" and snapshot.get("max_evaluations") is None:
        return ["stop_reason budget_exhausted but the run has no max_evaluations"]
    if reason == "no_proposals" and isinstance(rounds, int):
        newest = max((c.get("generation", 0) for c in candidates if isinstance(c, dict)), default=0)
        if newest > rounds:
            return [f"stop_reason no_proposals but round {rounds} built generation {newest} candidates"]
    return []


def _train_outcomes(candidate: Any) -> dict[str, bool]:
    """Map each train task to whether its trial passed (reward > 0 and completed)."""
    outcomes: dict[str, bool] = {}
    rewards = candidate.get("rewards") if isinstance(candidate, dict) else None
    train = rewards.get("train") if isinstance(rewards, dict) else None
    trials = train.get("trials") if isinstance(train, dict) else None
    for trial in trials if isinstance(trials, list) else []:
        if not isinstance(trial, dict) or not isinstance(trial.get("task_id"), str):
            continue
        metric = (trial.get("metrics") or {}).get("reward")
        value = metric.get("value") if isinstance(metric, dict) else metric
        passed = trial.get("status") == "completed" and isinstance(value, (int, float)) and value > 0
        outcomes[trial["task_id"]] = outcomes.get(trial["task_id"], False) or passed
    return outcomes


def check_analysis_coverage(
    analyses: dict[str, Any],
    candidates_dir: Path,
    *,
    max_trials: int = MAX_TRIALS,
    max_divergent_pairs: int = MAX_DIVERGENT_PAIRS,
) -> list[str]:
    """Check analyses against the candidates' recorded train trials.

    Every failing train trial (up to ``max_trials``) needs a trial analysis, every
    failing task must land in a cluster or a mechanical error, and survivors analyzed
    together that disagree on a task must say so in their peer comparison.
    """
    problems: list[str] = []
    outcomes: dict[str, dict[str, bool]] = {}
    for label in analyses:
        path = candidates_dir / f"{label}.json"
        if not path.is_file():
            problems.append(f"{label}: no candidate record at {path} to check coverage against")
            continue
        outcomes[label] = _train_outcomes(json.loads(path.read_text(encoding="utf-8")))
    for label, analysis in analyses.items():
        if label not in outcomes or not isinstance(analysis, dict):
            continue
        failing = sorted(task for task, passed in outcomes[label].items() if not passed)
        analyzed = {trial.get("task_id") for trial in analysis.get("trial_analyses") or [] if isinstance(trial, dict)}
        unanalyzed = [task for task in failing if task not in analyzed]
        if unanalyzed and len(analyzed & set(failing)) < min(len(failing), max_trials):
            problems.append(
                f"{label}: failing train trial(s) without a trial analysis: {', '.join(unanalyzed)} "
                f"(analyze every failure, up to max_trials {max_trials})"
            )
        classification = analysis.get("failure_classification") or {}
        placed: set[str] = set()
        for cluster in classification.get("clusters") or []:
            if isinstance(cluster, dict):
                placed.update(task for task in cluster.get("affected_tasks") or [] if isinstance(task, str))
        for error in classification.get("mechanical") or []:
            if isinstance(error, dict) and isinstance(error.get("task_id"), str):
                placed.add(error["task_id"])
        unplaced = [task for task in failing if task in analyzed and task not in placed]
        if unplaced:
            problems.append(f"{label}: analyzed failure(s) in no cluster or mechanical error: {', '.join(unplaced)}")
        divergent = [
            task
            for other, other_outcomes in outcomes.items()
            if other != label
            for task, passed in outcomes[label].items()
            if task in other_outcomes and other_outcomes[task] != passed
        ]
        peers = analysis.get("peer_comparison") or {}
        if divergent and max_divergent_pairs > 0 and not peers.get("divergent_trials"):
            problems.append(
                f"{label}: peer_comparison.divergent_trials is empty although analyzed peers disagree on "
                f"{', '.join(sorted(set(divergent)))}"
            )
    return problems


PRIVATE_TASK_PATHS = ("tests/", "/tests", "solution/", "solve.sh", "/logs/verifier")


def reference_answer(task_dir: Path) -> str | None:
    """The answer a task's oracle solution writes, when it writes a literal one (Harbor's solve.sh heredoc)."""
    solve = task_dir / "solution" / "solve.sh"
    if not solve.is_file():
        return None
    match = re.search(r"<<\s*'?(\w+)'?[^\n]*\n(.*?)\n\1\b", solve.read_text(encoding="utf-8"), re.DOTALL)
    answer = match.group(2).strip() if match else ""
    return answer or None


def _normalized(text: str) -> str:
    return " ".join(text.split()).lower()


def check_rationale(rationale: Any, *, task_id: str | None = None, task_dir: Path | None = None) -> list[str]:
    """A ``Rationale``: a public reference trajectory whose first step reads the instruction.

    With ``task_dir``, the trajectory must also deliver the task's reference answer: "a grounded
    rationale that produces a fully passing task run".
    """
    if not isinstance(rationale, dict):
        return ["rationale must be an object"]
    problems: list[str] = []
    _text(rationale.get("task_name"), "task_name", problems)
    if task_id is not None and rationale.get("task_name") != task_id:
        problems.append(f"task_name {rationale.get('task_name')!r} does not match the file's task {task_id!r}")
    steps = rationale.get("steps")
    if not isinstance(steps, list) or not steps:
        return [*problems, "steps must be a non-empty list of {thought, action, command, observation}"]
    for index, step in enumerate(steps):
        where = f"steps[{index}]"
        if not isinstance(step, dict):
            problems.append(f"{where} must be an object")
            continue
        for key in ("thought", "action"):
            _text(step.get(key), f"{where}.{key}", problems)
        command = step.get("command")
        if command is not None and not (isinstance(command, str) and command.strip()):
            problems.append(f"{where}.command must be a command string or null")
        if not isinstance(step.get("observation", ""), str):
            problems.append(f"{where}.observation must be a string")
        text = f"{command or ''}\n{step.get('observation', '')}"
        if any(marker in text for marker in PRIVATE_TASK_PATHS):
            problems.append(
                f"{where} uses private task material (tests, reference solution, verifier output); "
                "the steps are the agent's public trajectory"
            )
    first = steps[0]
    if isinstance(first, dict) and first.get("command") is not None:
        problems.append("steps[0] must read the task instruction with command null")
    expected = reference_answer(task_dir) if task_dir is not None else None
    last = steps[-1] if isinstance(steps[-1], dict) else {}
    delivered = _normalized(f"{last.get('command') or ''} {last.get('observation') or ''}")
    if expected is not None and "," in expected:
        # A list answer: the same items in any order (the standard loop's dabstep-1753 rationale sorts them).
        tokens = {token.rstrip(".") for token in re.findall(r"[^\s,;:'\"\[\]()]+", delivered)}
        missing_items = [item.strip().lower() for item in expected.split(",") if item.strip().lower() not in tokens]
        expected_found = not missing_items
    else:
        expected_found = expected is None or _normalized(expected) in delivered
    if not expected_found:
        problems.append(
            "the final step does not deliver the task's reference answer, so this trajectory would fail the "
            "verifier. Investigate the discrepancy (definition, population, filter, rounding) until the public "
            "steps reproduce it; never write a rationale the verifier rejects"
        )
    return problems


def check_proposal(proposal: Any) -> list[str]:
    """Return every structural problem in one scratch proposal file."""
    problems: list[str] = []
    if not isinstance(proposal, dict):
        return ["proposal must be an object"]
    _text(proposal.get("ancestor"), "ancestor", problems)
    _text(proposal.get("description"), "description", problems)
    if proposal.get("kind") != "code-change":
        problems.append("kind must be 'code-change'")
    payload = proposal.get("payload")
    if not isinstance(payload, dict):
        return [*problems, "payload must be an object"]
    _text(payload.get("root_cause"), "payload.root_cause", problems)
    if payload.get("optimization_type") not in OPTIMIZATION_TYPES:
        problems.append("payload.optimization_type must be one of the OptimizationType values")
    architecture = payload.get("expected_architecture")
    if not isinstance(architecture, str) or not architecture.startswith("flowchart "):
        problems.append("payload.expected_architecture must be Mermaid source starting with 'flowchart '")
    tasks = payload.get("task_ids", [])
    if not isinstance(tasks, list) or not all(isinstance(task, str) and task for task in tasks):
        problems.append("payload.task_ids must be a list of task ids")
    causes = payload.get("supporting_root_causes", [])
    if not isinstance(causes, list) or not all(isinstance(cause, str) for cause in causes):
        problems.append("payload.supporting_root_causes must be a list of strings")
    contract = payload.get("shared_contract")
    if contract is not None and not isinstance(contract, str):
        problems.append("payload.shared_contract must be a string or null")
    problems.extend(
        _check_evidence(payload.get("evidence"), "payload.evidence", tasks if isinstance(tasks, list) else [])
    )
    return problems


def _check_evidence(evidence: Any, where: str, task_ids: list[Any]) -> list[str]:
    """Require a concrete record of what was inspected for every task the work targets.

    A skill step that only says "inspect the task data first" is easy to skip unnoticed;
    writing down what was read makes the step auditable and its omission visible.
    """
    problems: list[str] = []
    if not isinstance(evidence, list) or not evidence:
        return [f"{where} must list what you inspected: [{{task_id, inspected: [paths or rows], finding}}]"]
    covered: set[str] = set()
    for index, entry in enumerate(evidence):
        item = f"{where}[{index}]"
        if not isinstance(entry, dict):
            problems.append(f"{item} must be an object")
            continue
        _text(entry.get("task_id"), f"{item}.task_id", problems)
        _text(entry.get("finding"), f"{item}.finding", problems)
        inspected = entry.get("inspected")
        if not isinstance(inspected, list) or not inspected or not all(isinstance(x, str) and x for x in inspected):
            problems.append(f"{item}.inspected must be a non-empty list of the files, rows or traces you read")
        task_id = entry.get("task_id")
        if isinstance(task_id, str):
            covered.add(task_id)
    missing = [task for task in task_ids if isinstance(task, str) and task not in covered]
    if missing:
        problems.append(f"{where} has no entry for targeted task(s): {', '.join(missing)}")
    return problems


def check_commit_order(candidate: Any, builds_dir: Path) -> list[str]:
    """A non-baseline candidate may only be committed after its build was reviewed.

    The open-ended DABStep run wrote candidates/agent-1.json before agent-1's first review
    pass; a resume at that point would treat an unreviewed build as finished.
    """
    if not isinstance(candidate, dict) or candidate.get("ancestor") is None:
        return []
    label = candidate.get("label")
    path = builds_dir / f"{label}.json"
    if not path.is_file():
        return [f"no build record {path}: commit a candidate only after its build and review passes"]
    build = json.loads(path.read_text(encoding="utf-8"))
    problems = [f"build record: {problem}" for problem in check_build(build)]
    if not (build.get("review_passes") if isinstance(build, dict) else None):
        problems.append("committed before any review pass: review (and repair) first, commit last")
    elif isinstance(build, dict):
        ancestor_path = builds_dir.parent / "candidates" / f"{candidate['ancestor']}.json"
        problems.extend(_check_review_controls(build, ancestor_path))
        problems.extend(_check_review_runs(build, builds_dir.parent))
    return problems


def _check_review_runs(build: dict[str, Any], run_dir: Path) -> list[str]:
    """Every review pass needs the result file the harness wrote for it.

    Review runs are code, in the harness. Builders that drove the task shells themselves lost or
    skipped every run and recorded "inconclusive" passes with nothing behind them.
    """
    problems = []
    for index, review in enumerate(build.get("review_passes") or []):
        number = review.get("pass", index + 1) if isinstance(review, dict) else index + 1
        path = run_dir / "results" / f"build-{build.get('label')}-pass-{number}.json"
        if not path.is_file():
            problems.append(
                f"review_passes[{index}] has no {path.relative_to(run_dir)}: request every pass with "
                "the harness's `review` tool and judge what the harness records"
            )
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            document = {}
        if not isinstance(document, dict) or document.get("produced_by") != "harness":
            problems.append(f"{path.name} was not produced by the harness; never write a review result yourself")
            continue
        ran = document.get("task_ids")
        if isinstance(review, dict) and sorted(ran or []) != sorted(review.get("task_ids") or []):
            problems.append(f"review_passes[{index}].task_ids differ from the tasks {path.name} ran: {ran}")
        if isinstance(review, dict):
            problems.extend(_check_review_judged_from_result(review, index, document, path.name))
    return problems


def _check_review_judged_from_result(
    review: dict[str, Any], index: int, document: dict[str, Any], name: str
) -> list[str]:
    """A pass is judged from what the harness recorded, not written before or without it.

    A builder that gave up waiting recorded "inconclusive: the harness never produced the
    result" a minute before the harness wrote a complete one.
    """
    ran = {str(task.get("task_id")): task for task in document.get("tasks") or [] if isinstance(task, dict)}
    problems = []
    for entry in review.get("tasks") or []:
        if not isinstance(entry, dict) or entry.get("task_id") not in ran:
            continue
        recorded = ran[entry["task_id"]]
        if "answer" in recorded and entry.get("answer") != recorded["answer"]:
            problems.append(
                f"review_passes[{index}] task {entry['task_id']}: answer must be copied from {name} "
                f"({recorded['answer']!r}); judge the pass from what the harness recorded"
            )
    failed = [task for task, recorded in ran.items() if recorded.get("error")]
    if review.get("verdict") == "inconclusive" and not failed:
        problems.append(
            f"review_passes[{index}] is inconclusive but {name} ran every task; judge each task from its answer and trace"
        )
    return problems


def _check_review_controls(build: dict[str, Any], ancestor_path: Path) -> list[str]:
    """Every review pass covers up to two ancestor-passing regression controls.

    The review set adds two non-target train tasks the ancestor completed without error; a round-12 build reviewed only its target and claimed a pass.
    A pass that reviews none of the targets is the harness's fallback for a proposal with no target
    task in train: it reviews the first two train tasks and no controls, as the standard builder's
    ``_verification_tasks_for_change`` does.
    """
    if not ancestor_path.is_file():
        return []
    ancestor = json.loads(ancestor_path.read_text(encoding="utf-8"))
    train = ((ancestor.get("rewards") or {}).get("train") or {}) if isinstance(ancestor, dict) else {}
    targets = set(build.get("target_task_ids") or [])
    healthy = {
        str(trial.get("task_id") or str(trial.get("id", "")).split("__")[0])
        for trial in train.get("trials") or []
        if isinstance(trial, dict) and trial.get("status") == "completed" and trial.get("error") is None
    } - targets
    required = min(2, len(healthy))
    problems = []
    for index, review in enumerate(build.get("review_passes") or []):
        tasks = set(review.get("task_ids") or []) if isinstance(review, dict) else set()
        if not tasks & targets:
            continue
        if len(tasks & healthy) < required:
            problems.append(
                f"review_passes[{index}] reviews {len(tasks & healthy)} regression control(s); add {required} "
                f"non-target train tasks the ancestor completed without error (e.g. {', '.join(sorted(healthy)[:3])})"
            )
    return problems


# How a review-pass repair changed the candidate. "wiring" makes code consume the changed unit's
# result: the answer is computed from it, or checked against it and corrected, in code. "logic"
# corrects the unit's own code. "prompt" edits instructions, context or documentation only, which
# includes handing the unit's result to the LLM as context, however mandatory it is worded.
REPAIR_KINDS = {"wiring", "logic", "prompt"}


def check_rejection(
    rejections_dir: Path, *, label: str, round_num: int, results_dir: Path, max_fix_attempts: int
) -> list[str]:
    """A builder's rejection, which only a build that cannot complete may record.

    Every build is committed unless something fails outright: review defects are
    repaired up to ``max_fix_attempts`` and then committed anyway. The first full
    codex-sandbox run lost agent-7 to a builder that rejected after one defect pass and
    wrote its own ``rejections/agent-7.json``.
    """
    problems: list[str] = []
    strays = sorted(
        path.name for path in rejections_dir.glob("*.json") if re.fullmatch(r"round-\d+\.json", path.name) is None
    )
    problems += [f"{name}: rejections live only in rejections/round-<N>.json" for name in strays]
    path = rejections_dir / f"round-{round_num}.json"
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [*problems, f"{path.name} is missing or not JSON: append the BuildRejection there"]
    if not isinstance(entries, list):
        return [*problems, f"{path.name} must be a list of BuildRejection records"]
    for index, entry in enumerate(entries):
        where = f"{path.name}[{index}]"
        if not isinstance(entry, dict):
            problems.append(f"{where} must be an object")
            continue
        if entry.get("generation") != round_num:
            problems.append(f"{where}.generation must be {round_num}")
        for key in ("description", "error_type", "reason"):
            _text(entry.get(key), f"{where}.{key}", problems)
    passes = sorted(results_dir.glob(f"build-{label}-pass-*.json"))
    if passes and len(passes) < max_fix_attempts + 1:
        problems.append(
            f"{label} reached review ({len(passes)} of {max_fix_attempts + 1} passes) and so was buildable: a review "
            "defect is repaired and the build committed after the last pass, never rejected (build skill steps 6 "
            "and 9: every build that does not fail outright is committed)"
        )
    return problems


def check_build(build: Any, *, max_fix_attempts: int | None = None) -> list[str]:
    """Return every structural problem in one ``builds/<label>.json`` record."""
    problems: list[str] = []
    if not isinstance(build, dict):
        return ["build record must be an object"]
    label = build.get("label")
    if not isinstance(label, str) or CANDIDATE_LABEL.fullmatch(label) is None:
        problems.append("label must match agent-<N>")
    targets = build.get("target_task_ids")
    if not isinstance(targets, list) or not all(isinstance(task, str) and task for task in targets):
        problems.append("target_task_ids must be a list of task ids")
        targets = []
    problems.extend(_check_evidence(build.get("evidence"), "evidence", targets))
    if build.get("optimization_type") in CODE_CHANGE_TYPES:
        coverage = build.get("contract_coverage")
        if not isinstance(coverage, list) or not coverage:
            problems.append(
                "contract_coverage must list every input dimension the documented rule defines, "
                "each {dimension, status: handled|rejected, note}"
            )
        else:
            for index, entry in enumerate(coverage):
                where = f"contract_coverage[{index}]"
                if not isinstance(entry, dict):
                    problems.append(f"{where} must be an object")
                    continue
                _text(entry.get("dimension"), f"{where}.dimension", problems)
                if entry.get("status") not in {"handled", "rejected"}:
                    problems.append(
                        f"{where}.status must be handled or rejected; code may not silently ignore a "
                        "documented dimension"
                    )
    units = build.get("primary_change_units")
    if not isinstance(units, int) or isinstance(units, bool) or units < 1:
        problems.append("primary_change_units must be a positive integer counted from the final diff")
    passes = build.get("review_passes")
    if not isinstance(passes, list) or not passes:
        problems.append("review_passes must list every review pass, including the final read-only one")
        passes = []
    budget = build.get("max_fix_attempts")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        problems.append("max_fix_attempts must record the build's repair budget")
    elif max_fix_attempts is not None and budget != max_fix_attempts:
        # Iteration 2's agent-26 builder recorded 3 against the run's 2 and took a fourth review.
        problems.append(f"max_fix_attempts is {budget}, but the run's budget (run.json) is {max_fix_attempts}")
        budget = max_fix_attempts
    elif len(passes) > budget + 1:
        problems.append(
            f"{len(passes)} review passes exceed max_fix_attempts + 1 = {budget + 1}; the pass after the "
            "last repair is the final one"
        )
    for index, review in enumerate(passes):
        item = f"review_passes[{index}]"
        if not isinstance(review, dict):
            problems.append(f"{item} must be an object")
            continue
        tasks = review.get("task_ids")
        if not isinstance(tasks, list) or not tasks:
            problems.append(f"{item}.task_ids must list the fixed review set")
        if review.get("verdict") not in {"ready", "defect", "inconclusive"}:
            problems.append(f"{item}.verdict must be ready, defect or inconclusive")
        _text(review.get("observation"), f"{item}.observation", problems)
        repair = review.get("repair")
        if repair is not None and not isinstance(repair, str):
            problems.append(f"{item}.repair must be a string describing the one repair, or null")
        problems.extend(_check_review_tasks(review, item, tasks if isinstance(tasks, list) else [], targets))
        if review.get("verdict") == "defect" and isinstance(budget, int) and index < budget:
            if not isinstance(repair, str) or not repair.strip():
                problems.append(
                    f"{item} found a defect while repair budget remains ({index} of {budget} repairs used); "
                    "record the one repair in its repair field"
                )
            elif index == len(passes) - 1:
                problems.append(f"{item} repaired a defect but no review pass follows the repair")
    return problems


def _check_review_tasks(review: dict[str, Any], item: str, task_ids: list[Any], targets: list[Any]) -> list[str]:
    """Require per-task trajectory findings, and no "ready" verdict over an unaddressed target."""
    problems: list[str] = []
    entries = review.get("tasks")
    if not isinstance(entries, list) or not entries:
        return [f"{item}.tasks must hold one entry per reviewed task, written from its output and trajectory"]
    seen: dict[str, Any] = {}
    for index, entry in enumerate(entries):
        where = f"{item}.tasks[{index}]"
        if not isinstance(entry, dict):
            problems.append(f"{where} must be an object")
            continue
        task_id = entry.get("task_id")
        _text(task_id, f"{where}.task_id", problems)
        _text(entry.get("trajectory_finding"), f"{where}.trajectory_finding", problems)
        if not isinstance(entry.get("output_ok"), bool):
            problems.append(f"{where}.output_ok must be true or false")
        if task_id in targets and not isinstance(entry.get("addresses_root_cause"), bool):
            problems.append(f"{where}.addresses_root_cause must be true or false for a target task")
        if task_id in targets and not isinstance(entry.get("unit_executed"), bool):
            problems.append(
                f"{where}.unit_executed must be true or false for a target task: did the trace show the changed "
                "unit running?"
            )
        if task_id in targets and not isinstance(entry.get("result_used"), bool):
            problems.append(
                f"{where}.result_used must be true or false for a target task: did the answer derive from the "
                "changed unit's result, i.e. did the changed unit actually influence the answer?"
            )
        if isinstance(task_id, str):
            seen[task_id] = entry
    missing = [task for task in task_ids if isinstance(task, str) and task not in seen]
    if missing:
        problems.append(f"{item}.tasks has no entry for reviewed task(s): {', '.join(missing)}")
    unaddressed = [
        task for task, entry in seen.items() if task in targets and entry.get("addresses_root_cause") is False
    ]
    bypassed = [
        task
        for task, entry in seen.items()
        if task in targets and (entry.get("unit_executed") is False or entry.get("result_used") is False)
    ]
    if review.get("verdict") == "ready" and bypassed:
        problems.append(
            f"{item}.verdict is ready but the changed unit did not run or did not shape the answer for target(s) "
            f"{', '.join(bypassed)}"
        )
    repair = review.get("repair")
    if isinstance(repair, str) and repair.strip():
        kind = review.get("repair_kind")
        if kind not in REPAIR_KINDS:
            problems.append(f"{item}.repair_kind must be one of {', '.join(sorted(REPAIR_KINDS))}")
        elif bypassed and kind != "wiring":
            problems.append(
                f"{item}: the changed unit was bypassed for {', '.join(bypassed)}, so the repair must be "
                f"'wiring' (code that calls the unit and passes its result on), not '{kind}'"
            )
    if review.get("verdict") == "ready" and unaddressed:
        problems.append(
            f"{item}.verdict is ready but target(s) {', '.join(unaddressed)} do not address the root cause; "
            "that is a defect to repair while budget remains"
        )
    return problems


def check_architecture(text: str) -> list[str]:
    """Require an architecture.md that carries the agent's graph as Mermaid source."""
    problems: list[str] = []
    if "```mermaid" not in text or "flowchart " not in text:
        problems.append("architecture.md must contain a ```mermaid block with a flowchart of the execution graph")
    if len(text.strip()) < 200:
        problems.append("architecture.md must also describe the nodes, tools, prompts and data flow in prose")
    return problems


def check_candidate(candidate: Any, *, round_num: int | None = None) -> list[str]:
    """Return every structural problem in one ``candidates/<label>.json`` record.

    Mirrors ``Candidate``'s own invariants. ``ancestor`` and ``description`` are copies
    of the embedded Proposal, and a record whose copies have drifted is refused.
    """
    problems: list[str] = []
    if not isinstance(candidate, dict):
        return ["candidate must be an object"]
    problems += [f"key {key!r} is not a Candidate field; remove it" for key in sorted(set(candidate) - CANDIDATE_KEYS)]
    _text(candidate.get("run_id"), "run_id", problems)
    label = candidate.get("label")
    if not isinstance(label, str) or CANDIDATE_LABEL.fullmatch(label) is None:
        problems.append("label must match agent-<N>")
    generation = candidate.get("generation", 0)
    if not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
        problems.append("generation must be a non-negative integer")
    elif round_num is not None and generation != round_num + 1:
        # The loop assigns it; iteration 2's builders wrote off-by-one values for 3 candidates.
        problems.append(f"generation must be {round_num + 1}: a candidate built from a round-{round_num} proposal")
    origin = candidate.get("generated_from")
    if not isinstance(origin, dict):
        problems.append("generated_from must be the embedded Proposal object")
        origin = {}
    else:
        _text(origin.get("description"), "generated_from.description", problems)
        _text(origin.get("kind"), "generated_from.kind", problems)
        if not isinstance(origin.get("payload", {}), dict):
            problems.append("generated_from.payload must be an object")
    if candidate.get("ancestor") != origin.get("ancestor"):
        problems.append("ancestor must equal generated_from.ancestor (copy it; do not write your own)")
    if candidate.get("description") != origin.get("description"):
        problems.append("description must equal generated_from.description (copy it; do not write your own)")
    artifact = candidate.get("artifact")
    uri = artifact.get("uri") if isinstance(artifact, dict) else None
    if not isinstance(uri, str) or not uri.startswith("file:///"):
        problems.append("artifact.uri must be the candidate directory's absolute file:/// URI")
    if not isinstance(candidate.get("rewards", {}), dict):
        problems.append("rewards must be an object keyed by channel")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="kind", required=True)
    analysis = commands.add_parser("analysis", help="one CandidateAnalysis, or a label-keyed map of them")
    analysis.add_argument("path", type=Path)
    analysis.add_argument(
        "--candidates-dir",
        type=Path,
        help="also check coverage of each candidate's failing train trials and peer divergences",
    )
    analysis.add_argument(
        "--labels",
        help="comma-separated survivors analyzed this round; restricts the coverage and peer checks to them",
    )
    analysis.add_argument("--max-trials", type=int, default=MAX_TRIALS, help="loop input max_trials")
    analysis.add_argument(
        "--max-divergent-pairs", type=int, default=MAX_DIVERGENT_PAIRS, help="loop input max_divergent_pairs"
    )
    proposal = commands.add_parser("proposal", help="one scratch proposal file")
    proposal.add_argument("path", type=Path)
    candidate = commands.add_parser("candidate", help="one candidates/<label>.json record")
    candidate.add_argument("path", type=Path)
    candidate.add_argument(
        "--builds-dir", type=Path, help="also require a reviewed build record for a non-baseline candidate"
    )
    candidate.add_argument(
        "--round", dest="round_num", type=int, help="the round in the proposal's path: generation must be round + 1"
    )
    implementation = commands.add_parser(
        "implementation", help="does a code-level change contain executable logic, not only prompt text?"
    )
    implementation.add_argument("candidate_dir", type=Path)
    implementation.add_argument("ancestor_dir", type=Path)
    implementation.add_argument("--optimization-type", required=True)
    unresolved = commands.add_parser("unresolved", help="train failures no survivor fixes (gate for zero proposals)")
    unresolved.add_argument("analyses", type=Path)
    unresolved.add_argument("--candidates-dir", type=Path, required=True)
    unresolved.add_argument("--labels", required=True)
    proposals = commands.add_parser("proposals", help="a round's proposals against the survivors' failure clusters")
    proposals.add_argument("round_dir", type=Path)
    proposals.add_argument("--analyses", type=Path, required=True)
    proposals.add_argument("--labels", required=True)
    proposals.add_argument("--candidates-dir", type=Path, required=True)
    proposals.add_argument("--max-proposals", type=int, required=True)
    run = commands.add_parser("run", help="run.json must stay a valid ExperimentRun")
    run.add_argument("path", type=Path)
    train_batch = commands.add_parser("train-batch", help="every survivor's train channel is the round's batch")
    train_batch.add_argument("path", type=Path, help="analysis/round-<N>-train-batch.json")
    train_batch.add_argument("--candidates-dir", type=Path, required=True)
    train_batch.add_argument("--labels", required=True)
    finalize = commands.add_parser("finalize", help="run.json may only be completed with a supported stop_reason")
    finalize.add_argument("path", type=Path)
    finalize.add_argument("--candidates-dir", type=Path, required=True)
    rationale = commands.add_parser("rationale", help="one analysis/rationales/<task>.json")
    rationale.add_argument("path", type=Path)
    rationale.add_argument("--task-dir", type=Path, help="<datasets.train>/<task>: also require the reference answer")
    build = commands.add_parser("build", help="one builds/<label>.json record")
    build.add_argument("path", type=Path)
    build.add_argument("--run", type=Path, help="run.json: the build's max_fix_attempts must be the run's")
    architecture = commands.add_parser("architecture", help="one agents/<label>/architecture.md")
    architecture.add_argument("path", type=Path)
    rejection = commands.add_parser("rejection", help="a builder's rejection of <label> in rejections/")
    rejection.add_argument("rejections_dir", type=Path)
    rejection.add_argument("--label", required=True)
    rejection.add_argument("--round", dest="round_num", type=int, required=True)
    rejection.add_argument("--results-dir", type=Path, required=True)
    rejection.add_argument("--max-fix-attempts", type=int, required=True)
    arguments = parser.parse_args()
    if arguments.kind == "rejection":
        problems = check_rejection(
            arguments.rejections_dir,
            label=arguments.label,
            round_num=arguments.round_num,
            results_dir=arguments.results_dir,
            max_fix_attempts=arguments.max_fix_attempts,
        )
        for problem in problems:
            print(f"{arguments.rejections_dir}: {problem}", file=sys.stderr)
        if not problems:
            print(f"{arguments.rejections_dir}: ok")
        return 1 if problems else 0

    if arguments.kind in {"implementation", "unresolved", "proposals"}:
        if arguments.kind == "proposals":
            subject = arguments.round_dir
            labels = [label.strip() for label in arguments.labels.split(",") if label.strip()]
            documents = [
                json.loads(path.read_text(encoding="utf-8")) for path in sorted(subject.glob("proposal-*.json"))
            ]
            problems = (
                check_usable_proposals(documents, labels, arguments.max_proposals)
                + check_proposal_set(
                    documents,
                    json.loads(arguments.analyses.read_text(encoding="utf-8")),
                    labels,
                    arguments.max_proposals,
                )
                + omitted_survivors(labels, arguments.candidates_dir)
            )
        elif arguments.kind == "implementation":
            subject = arguments.candidate_dir
            problems = check_implementation(
                arguments.candidate_dir, arguments.ancestor_dir, arguments.optimization_type
            )
        else:
            subject = arguments.analyses
            labels = [label.strip() for label in arguments.labels.split(",") if label.strip()]
            problems = check_unresolved(
                json.loads(arguments.analyses.read_text(encoding="utf-8")), arguments.candidates_dir, labels
            ) + omitted_survivors(labels, arguments.candidates_dir)
        for problem in problems:
            print(f"{subject}: {problem}", file=sys.stderr)
        if not problems:
            print(f"{subject}: ok")
        return 1 if problems else 0
    if arguments.kind == "train-batch":
        labels = [label.strip() for label in arguments.labels.split(",") if label.strip()]
        records = {
            path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(arguments.candidates_dir.glob("agent-*.json"))
        }
        problems = check_train_batch(json.loads(arguments.path.read_text(encoding="utf-8")), records, labels)
        for problem in problems:
            print(f"{arguments.path}: {problem}", file=sys.stderr)
        if not problems:
            print(f"{arguments.path}: ok")
        return 1 if problems else 0
    if arguments.kind == "finalize":
        problems = check_finalize(
            json.loads(arguments.path.read_text(encoding="utf-8")),
            [json.loads(path.read_text(encoding="utf-8")) for path in sorted(arguments.candidates_dir.glob("*.json"))],
            rounds_completed=rounds_from_summaries(arguments.path.parent / "analysis"),
        )
        for problem in problems:
            print(f"{arguments.path}: {problem}", file=sys.stderr)
        if not problems:
            print(f"{arguments.path}: ok")
        return 1 if problems else 0
    if arguments.kind == "architecture":
        problems = check_architecture(arguments.path.read_text(encoding="utf-8"))
        for problem in problems:
            print(f"{arguments.path}: {problem}", file=sys.stderr)
        if not problems:
            print(f"{arguments.path}: ok")
        return 1 if problems else 0
    document = json.loads(arguments.path.read_text(encoding="utf-8"))
    if arguments.kind == "rationale":
        problems = check_rationale(document, task_id=arguments.path.stem, task_dir=arguments.task_dir)
    elif arguments.kind == "build":
        budget = None
        if arguments.run is not None:
            snapshot = json.loads(arguments.run.read_text(encoding="utf-8")).get("config_snapshot") or {}
            budget = snapshot.get("max_fix_attempts")
        problems = check_build(document, max_fix_attempts=budget if isinstance(budget, int) else None)
    elif arguments.kind == "proposal":
        problems = check_proposal(document)
    elif arguments.kind == "run":
        problems = check_run(document)
    elif arguments.kind == "candidate":
        problems = check_candidate(document, round_num=arguments.round_num)
        if arguments.builds_dir is not None:
            problems.extend(check_commit_order(document, arguments.builds_dir))
    elif isinstance(document, dict) and "agent_id" not in document:
        problems = [
            f"{label}: {problem}"
            for label, entry in document.items()
            for problem in check_candidate_analysis(
                entry, label=label, max_trials=arguments.max_trials, max_divergent_pairs=arguments.max_divergent_pairs
            )
        ]
    else:
        problems = check_candidate_analysis(
            document, max_trials=arguments.max_trials, max_divergent_pairs=arguments.max_divergent_pairs
        )
    if arguments.kind == "analysis" and arguments.candidates_dir is not None and isinstance(document, dict):
        analyses = {document["agent_id"]: document} if "agent_id" in document else document
        if arguments.labels:
            wanted = {label.strip() for label in arguments.labels.split(",") if label.strip()}
            missing = sorted(wanted - set(analyses))
            problems.extend(f"{label}: survivor has no analysis entry" for label in missing)
            problems.extend(omitted_survivors(sorted(wanted), arguments.candidates_dir))
            analyses = {label: entry for label, entry in analyses.items() if label in wanted}
        problems.extend(
            check_analysis_coverage(
                analyses,
                arguments.candidates_dir,
                max_trials=arguments.max_trials,
                max_divergent_pairs=arguments.max_divergent_pairs,
            )
        )
    for problem in problems:
        print(f"{arguments.path}: {problem}", file=sys.stderr)
    if not problems:
        print(f"{arguments.path}: ok")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
