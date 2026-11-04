# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from experimenter.experimenter.components.analyzer import CandidateAnalysis
from experimenter.experimenter.components.models import OptimizationType
from experimenter.experimenter.components.proposer import CodeChange

SKILLS_ROOT = Path(__file__).parents[2] / "src" / "experimenter" / "skills" / "experimenter-codex"


def _checker() -> Any:
    spec = importlib.util.spec_from_file_location("skill_check_records", SKILLS_ROOT / "scripts" / "check_records.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECK = _checker()

VALID_ANALYSIS: dict[str, Any] = {
    "agent_id": "agent-0",
    "aggregate_metrics": {"reward": 0.33},
    "trial_analyses": [
        {
            "task_id": "dabstep-0049",
            "trial_id": "dabstep-0049__abc",
            "selection_reason": "failed train task",
            "metrics": {"reward": 0.0},
            "diagnostic": {
                "trace_reference": "file:///workspace/traces/a",
                "outcome": "FAILURE",
                "task_context": "Find the fraud rate.",
                "summary": "Used the wrong flag.",
                "failure_point": {"span_index": 12, "observation": "filtered on is_refused", "mistake": "wrong flag"},
                "root_cause": "The documented fraud flag was in context but not applied.",
            },
        }
    ],
    "failure_classification": {
        "clusters": [{"root_cause": "wrong fraud flag", "affected_tasks": ["dabstep-0049"], "pattern": "p"}],
        "mechanical": [{"task_id": "dabstep-1464", "issue_type": "tool", "description": "timeout"}],
    },
    "peer_comparison": {"divergent_trials": [], "complementary_patterns": []},
}

VALID_PROPOSAL: dict[str, Any] = {
    "ancestor": "agent-0",
    "description": "Add a documentation-grounding stage before analysis.",
    "kind": "code-change",
    "payload": {
        "root_cause": "The agent underperforms because it guesses field meanings.",
        "supporting_root_causes": ["wrong fraud flag"],
        "shared_contract": None,
        "expected_architecture": "flowchart TD\n  A --> B",
        "optimization_type": "add_concrete_method",
        "task_ids": ["dabstep-0049"],
        "evidence": [
            {
                "task_id": "dabstep-0049",
                "inspected": ["/workspace/tasks/train/dabstep-0049/instruction.md", "payments.csv header"],
                "finding": "fraud is defined by has_fraudulent_dispute only for disputes",
            }
        ],
    },
}


def test_valid_analysis_passes_both_the_checker_and_the_noaa_model() -> None:
    assert CHECK.check_candidate_analysis(VALID_ANALYSIS, label="agent-0") == []
    CandidateAnalysis.model_validate(VALID_ANALYSIS)


def test_string_failure_point_is_rejected_like_the_noaa_model_rejects_it() -> None:
    """The first smoke run wrote failure_point as prose; NOOA could not have loaded it."""
    analysis = copy.deepcopy(VALID_ANALYSIS)
    analysis["trial_analyses"][0]["diagnostic"]["failure_point"] = "Selected the wrong fraud field."

    problems = CHECK.check_candidate_analysis(analysis)

    assert any("failure_point must be null or an object" in problem for problem in problems)
    with pytest.raises(ValidationError):
        CandidateAnalysis.model_validate(analysis)


@pytest.mark.parametrize(
    ("path", "value", "expected"),
    [
        (("trial_analyses", 0, "diagnostic", "outcome"), "PARTIAL", "outcome must be SUCCESS or FAILURE"),
        (("failure_classification", "clusters", 0, "affected_tasks"), [], "non-empty list"),
        (("failure_classification", "mechanical", 0, "issue_type"), "network", "issue_type must be one of"),
        (("agent_id",), "agent-9", "does not match its key"),
    ],
)
def test_analysis_violations_are_reported(path: tuple[Any, ...], value: Any, expected: str) -> None:
    analysis = copy.deepcopy(VALID_ANALYSIS)
    target: Any = analysis
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value

    assert any(expected in problem for problem in CHECK.check_candidate_analysis(analysis, label="agent-0"))


def test_diagnosis_copied_across_trials_is_rejected() -> None:
    """Round 1 of the open run gave all 8 of agent-1's failures one root cause at span 0."""
    analysis = copy.deepcopy(VALID_ANALYSIS)
    copied: dict[str, Any] = copy.deepcopy(analysis["trial_analyses"][0])
    copied.update(task_id="dabstep-0070", trial_id="t-0070")
    analysis["trial_analyses"].append(copied)

    problems = CHECK.check_candidate_analysis(analysis, label="agent-0")

    assert any("'dabstep-0070' repeats the root_cause" in problem for problem in problems)
    assert any("'dabstep-0070' repeats the failure_point" in problem for problem in problems)
    copied["diagnostic"]["root_cause"] = "It summed refunds into the fraud volume because it skipped the manual."
    copied["diagnostic"]["failure_point"] = {"span_index": 7, "observation": "sum(eur_amount)", "mistake": "no filter"}
    assert CHECK.check_candidate_analysis(analysis, label="agent-0") == []


def test_valid_proposal_passes_both_the_checker_and_codechange() -> None:
    assert CHECK.check_proposal(VALID_PROPOSAL) == []
    CodeChange.model_validate(VALID_PROPOSAL["payload"])


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        ("optimization_type", "edit_everything", "optimization_type"),
        ("optimization_type", None, "optimization_type"),
        ("expected_architecture", "```mermaid\nflowchart TD\n```", "expected_architecture"),
        ("root_cause", "", "root_cause"),
    ],
)
def test_proposal_violations_are_reported(key: str, value: Any, expected: str) -> None:
    proposal = copy.deepcopy(VALID_PROPOSAL)
    proposal["payload"][key] = value

    assert any(expected in problem for problem in CHECK.check_proposal(proposal))


def test_optimization_types_match_the_noaa_literal() -> None:
    assert CHECK.OPTIMIZATION_TYPES == frozenset(OptimizationType.__args__)  # type: ignore[attr-defined]


def _candidate_record() -> dict[str, Any]:
    return {
        "run_id": "run",
        "label": "agent-1",
        "ancestor": "agent-0",
        "generation": 1,
        "generated_from": VALID_PROPOSAL,
        "description": VALID_PROPOSAL["description"],
        "artifact": {"uri": "file:///workspace/agents/agent-1", "description": "candidate"},
        "rewards": {},
    }


def test_valid_candidate_passes_both_the_checker_and_the_entity() -> None:
    from experimenter.entities import Candidate

    assert CHECK.check_candidate(_candidate_record()) == []
    Candidate.model_validate(_candidate_record())


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        ("description", "my own summary", "description must equal"),
        ("ancestor", "agent-3", "ancestor must equal"),
        ("label", "candidate-1", "label must match"),
        ("artifact", {"uri": "file://eval-and-optimize/agents/agent-1"}, "absolute file"),
        ("workspace", "default", "is not a Candidate field"),
    ],
)
def test_candidate_violations_are_reported_like_the_entity_rejects_them(key: str, value: Any, expected: str) -> None:
    from experimenter.entities import Candidate

    record = _candidate_record()
    record[key] = value

    assert any(expected in problem for problem in CHECK.check_candidate(record))
    if key in ("description", "ancestor", "workspace"):
        with pytest.raises(ValidationError):
            Candidate.model_validate(record)


@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        (None, "must list what you inspected"),
        ([], "must list what you inspected"),
        ([{"task_id": "dabstep-0049", "inspected": [], "finding": "x"}], "inspected must be a non-empty list"),
        (
            [{"task_id": "dabstep-9999", "inspected": ["a"], "finding": "x"}],
            "no entry for targeted task(s): dabstep-0049",
        ),
    ],
)
def test_proposal_requires_evidence_for_every_target(evidence: Any, expected: str) -> None:
    """The full run's proposer skipped its data inspection; recorded evidence makes that visible."""
    proposal = copy.deepcopy(VALID_PROPOSAL)
    proposal["payload"]["evidence"] = evidence

    assert any(expected in problem for problem in CHECK.check_proposal(proposal))
    CodeChange.model_validate(proposal["payload"])  # NOOA ignores the extension field


VALID_BUILD: dict[str, Any] = {
    "label": "agent-1",
    "max_fix_attempts": 1,
    "target_task_ids": ["dabstep-0049"],
    "evidence": [{"task_id": "dabstep-0049", "inspected": ["manual.md section 5"], "finding": "documented fraud rule"}],
    "primary_change_units": 1,
    "review_passes": [
        {
            "pass": 1,
            "task_ids": ["dabstep-0049", "dabstep-0005"],
            "verdict": "defect",
            "observation": "o",
            "repair": "r",
            "repair_kind": "logic",
            "tasks": [
                {
                    "task_id": "dabstep-0049",
                    "output_ok": False,
                    "trajectory_finding": "still filtered on the dispute flag",
                    "addresses_root_cause": False,
                    "unit_executed": True,
                    "result_used": True,
                },
                {"task_id": "dabstep-0005", "output_ok": True, "trajectory_finding": "unchanged control"},
            ],
        },
        {
            "pass": 2,
            "task_ids": ["dabstep-0049", "dabstep-0005"],
            "verdict": "ready",
            "observation": "o",
            "repair": None,
            "tasks": [
                {
                    "task_id": "dabstep-0049",
                    "output_ok": True,
                    "trajectory_finding": "used the documented fraud rule",
                    "addresses_root_cause": True,
                    "unit_executed": True,
                    "result_used": True,
                },
                {"task_id": "dabstep-0005", "output_ok": True, "trajectory_finding": "unchanged control"},
            ],
        },
    ],
}


def test_valid_build_record_passes() -> None:
    assert CHECK.check_build(VALID_BUILD) == []


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        ("evidence", [], "must list what you inspected"),
        ("primary_change_units", None, "primary_change_units"),
        ("review_passes", [], "review_passes must list every review pass"),
        ("review_passes", [{"pass": 1, "task_ids": ["t"], "verdict": "maybe", "observation": "o"}], "verdict"),
        (
            "review_passes",
            [{"pass": 1, "task_ids": ["t"], "verdict": "defect", "observation": "o"}],
            ".tasks must hold",
        ),
    ],
)
def test_build_record_violations_are_reported(key: str, value: Any, expected: str) -> None:
    build = copy.deepcopy(VALID_BUILD)
    build[key] = value

    assert any(expected in problem for problem in CHECK.check_build(build))


def test_architecture_requires_a_mermaid_flowchart_and_prose() -> None:
    good = "# Agent\n\n```mermaid\nflowchart TD\n  A[Instruction] --> B[Solver]\n```\n\n" + "Node detail. " * 30

    assert CHECK.check_architecture(good) == []
    assert any("mermaid" in problem for problem in CHECK.check_architecture("# Agent\n" + "prose " * 60))
    assert any("prose" in problem for problem in CHECK.check_architecture("```mermaid\nflowchart TD\n```"))


def test_ready_verdict_over_an_unaddressed_target_is_rejected() -> None:
    """The full run committed agent-1 after one pass with every target unresolved and repairs unused."""
    build = copy.deepcopy(VALID_BUILD)
    build["review_passes"] = [copy.deepcopy(build["review_passes"][0])]
    build["review_passes"][0]["verdict"] = "ready"
    build["review_passes"][0]["repair"] = None

    assert any("do not address the root cause" in problem for problem in CHECK.check_build(build))


def test_every_reviewed_task_needs_a_trajectory_finding() -> None:
    build = copy.deepcopy(VALID_BUILD)
    build["review_passes"][1]["tasks"] = build["review_passes"][1]["tasks"][:1]

    assert any("no entry for reviewed task(s): dabstep-0005" in problem for problem in CHECK.check_build(build))


def _write_candidate(directory: Path, label: str, outcomes: dict[str, float]) -> None:
    import json

    trials = [
        {"task_id": task, "status": "completed", "metrics": {"reward": {"name": "reward", "value": value}}}
        for task, value in outcomes.items()
    ]
    (directory / f"{label}.json").write_text(json.dumps({"label": label, "rewards": {"train": {"trials": trials}}}))


def _analysis(label: str, analyzed: list[str], clustered: list[str], divergent: bool = False) -> dict[str, Any]:
    analysis = copy.deepcopy(VALID_ANALYSIS)
    analysis["agent_id"] = label
    template = analysis["trial_analyses"][0]
    analysis["trial_analyses"] = [{**copy.deepcopy(template), "task_id": task} for task in analyzed]
    analysis["failure_classification"]["clusters"] = (
        [{"root_cause": "r", "affected_tasks": clustered, "pattern": "p"}] if clustered else []
    )
    analysis["failure_classification"]["mechanical"] = []
    if divergent:
        analysis["peer_comparison"]["divergent_trials"] = [
            {
                "task_id": "t2",
                "winner": "agent-1",
                "loser": "agent-0",
                "divergence_point": "d",
                "winner_insight": "w",
                "loser_blind_spot": "l",
                "transferable_lesson": "t",
            }
        ]
    return analysis


def test_analysis_must_cover_every_failing_train_trial(tmp_path: Path) -> None:
    """Round 1 of the full run analyzed 3 of agent-1's 7 failures and 2 of agent-3's."""
    _write_candidate(tmp_path, "agent-1", {"t1": 0.0, "t2": 0.0, "t3": 1.0})

    problems = CHECK.check_analysis_coverage({"agent-1": _analysis("agent-1", ["t1"], ["t1"])}, tmp_path)

    assert any("without a trial analysis: t2" in problem for problem in problems)
    assert CHECK.check_analysis_coverage({"agent-1": _analysis("agent-1", ["t1", "t2"], ["t1", "t2"])}, tmp_path) == []


def test_every_analyzed_failure_must_be_placed(tmp_path: Path) -> None:
    _write_candidate(tmp_path, "agent-1", {"t1": 0.0, "t2": 0.0})

    problems = CHECK.check_analysis_coverage({"agent-1": _analysis("agent-1", ["t1", "t2"], ["t1"])}, tmp_path)

    assert any("in no cluster or mechanical error: t2" in problem for problem in problems)


def test_disagreeing_survivors_must_record_divergent_trials(tmp_path: Path) -> None:
    """All three round-1 survivors left peer_comparison empty despite disagreeing on train tasks."""
    _write_candidate(tmp_path, "agent-0", {"t1": 0.0, "t2": 0.0})
    _write_candidate(tmp_path, "agent-1", {"t1": 0.0, "t2": 1.0})
    silent = {
        "agent-0": _analysis("agent-0", ["t1", "t2"], ["t1", "t2"]),
        "agent-1": _analysis("agent-1", ["t1"], ["t1"]),
    }

    problems = CHECK.check_analysis_coverage(silent, tmp_path)

    assert any("agent-0: peer_comparison.divergent_trials is empty" in problem for problem in problems)
    assert any("agent-1: peer_comparison.divergent_trials is empty" in problem for problem in problems)
    recorded = {
        "agent-0": _analysis("agent-0", ["t1", "t2"], ["t1", "t2"], divergent=True),
        "agent-1": _analysis("agent-1", ["t1"], ["t1"], divergent=True),
    }
    assert CHECK.check_analysis_coverage(recorded, tmp_path) == []


BASE_AGENT = '''
class Agent:
    async def solve(self, instruction):
        """Solve."""
        self.context["instruction"] = instruction
        ...
'''

PROMPT_ONLY_AGENT = '''
class Agent:
    async def solve(self, instruction):
        """Solve."""
        self.context["instruction"] = instruction
        await self.prepare_fee_analysis()
        ...

    async def prepare_fee_analysis(self) -> None:
        """Require an auditable applicability table before any fee answer."""
        self.context["fee_analysis_contract"] = """
Inspect the fee schema, then make a reproducible table for every candidate rule.
"""
'''

MANDATORY_PROMPT_AGENT = '''
class Agent:
    async def solve(self, instruction):
        """Solve."""
        fee_contract = await self.prepare_fee_analysis()
        self.context["instruction"] = f"{instruction}\\n\\n{fee_contract}"
        ...

    async def prepare_fee_analysis(self) -> str:
        return """Inspect the fee schema first."""
'''

EXECUTABLE_AGENT = '''
import json


class Agent:
    async def solve(self, instruction):
        """Solve."""
        self.context["instruction"] = instruction
        self.context["applicable_fees"] = self.applicable_fee_ids("R", "B")
        ...

    def applicable_fee_ids(self, account_type, aci):
        rules = json.load(open("/workdir/data/fees.json"))
        return [
            rule["ID"]
            for rule in rules
            if (not rule["account_type"] or account_type in rule["account_type"])
            and (not rule["aci"] or aci in rule["aci"])
        ]
'''


def _agent_dir(root: Path, name: str, source: str) -> Path:
    directory = root / name
    directory.mkdir()
    (directory / "agent.py").write_text(source)
    return directory


@pytest.mark.parametrize("source", [PROMPT_ONLY_AGENT, MANDATORY_PROMPT_AGENT])
def test_code_level_type_with_only_prompt_text_is_rejected(tmp_path: Path, source: str) -> None:
    """Shapes of agent-1 and agent-4 from the full run: "concrete methods" that only inject instructions."""
    ancestor = _agent_dir(tmp_path, "agent-0", BASE_AGENT)
    candidate = _agent_dir(tmp_path, "agent-1", source)

    problems = CHECK.check_implementation(candidate, ancestor, "add_concrete_method")

    assert any("changed only prompt-text functions" in problem for problem in problems)


def test_code_level_type_with_executable_logic_passes(tmp_path: Path) -> None:
    ancestor = _agent_dir(tmp_path, "agent-0", BASE_AGENT)
    candidate = _agent_dir(tmp_path, "agent-1", EXECUTABLE_AGENT)

    assert CHECK.check_implementation(candidate, ancestor, "add_concrete_method") == []


def test_prompt_level_types_are_not_held_to_the_code_rule(tmp_path: Path) -> None:
    ancestor = _agent_dir(tmp_path, "agent-0", BASE_AGENT)
    candidate = _agent_dir(tmp_path, "agent-1", PROMPT_ONLY_AGENT)

    assert CHECK.check_implementation(candidate, ancestor, "edit_method") == []


def test_unresolved_failures_block_an_empty_round(tmp_path: Path) -> None:
    """The full run stopped on zero proposals while six train failures were unfixed by every survivor."""
    _write_candidate(tmp_path, "agent-0", {"t1": 0.0, "t2": 0.0, "t3": 1.0})
    _write_candidate(tmp_path, "agent-1", {"t1": 1.0, "t2": 0.0, "t3": 1.0})

    problems = CHECK.check_unresolved({}, tmp_path, ["agent-0", "agent-1"])

    assert len(problems) == 1 and "t2" in problems[0] and "t1" not in problems[0]
    mechanical = {"agent-0": {"failure_classification": {"mechanical": [{"task_id": "t2"}]}}}
    assert CHECK.check_unresolved(mechanical, tmp_path, ["agent-0", "agent-1"]) == []


def test_code_level_build_must_cover_the_documented_contract() -> None:
    """The smoke run's fee matcher handled two of the documented fee dimensions and silently ignored the rest."""
    build = copy.deepcopy(VALID_BUILD)
    build["optimization_type"] = "add_concrete_method"

    assert any("contract_coverage must list" in problem for problem in CHECK.check_build(build))
    build["contract_coverage"] = [
        {"dimension": "account_type", "status": "handled", "note": "empty list matches"},
        {"dimension": "capture_delay", "status": "ignored", "note": ""},
    ]
    assert any("may not silently ignore" in problem for problem in CHECK.check_build(build))
    build["contract_coverage"][1]["status"] = "rejected"
    assert CHECK.check_build(build) == []


def test_prompt_level_build_needs_no_contract_coverage() -> None:
    build = copy.deepcopy(VALID_BUILD)
    build["optimization_type"] = "edit_method"

    assert CHECK.check_build(build) == []


def test_build_may_not_run_more_passes_than_its_repair_budget_allows() -> None:
    """v2 builds ran four passes on a two-repair budget: an extra "confirmation" pass each time."""
    build = copy.deepcopy(VALID_BUILD)
    build["review_passes"].append(copy.deepcopy(build["review_passes"][1]))

    assert any("exceed max_fix_attempts + 1 = 2" in problem for problem in CHECK.check_build(build))


def test_defect_found_with_repair_budget_left_must_be_repaired_and_rereviewed() -> None:
    """agent-3 of the open run went to validation after one unrepaired defect pass of three."""
    build = copy.deepcopy(VALID_BUILD)
    build["review_passes"] = build["review_passes"][:1]

    assert any("no review pass follows the repair" in problem for problem in CHECK.check_build(build))
    build["review_passes"][0]["repair"] = None
    assert any("defect while repair budget remains" in problem for problem in CHECK.check_build(build))


def test_final_read_only_pass_may_still_report_a_defect() -> None:
    build = copy.deepcopy(VALID_BUILD)
    build["review_passes"][1].update(verdict="defect", tasks=build["review_passes"][0]["tasks"])

    assert CHECK.check_build(build) == []


def test_a_bypassed_unit_must_be_repaired_by_wiring_it_in() -> None:
    """Iteration 3's builds answered "the solver ignored the new stage" with more prompt and context text."""
    build = copy.deepcopy(VALID_BUILD)
    first = build["review_passes"][0]
    first["tasks"][0]["unit_executed"] = False
    first["repair_kind"] = "prompt"

    assert any("repair must be 'wiring'" in problem for problem in CHECK.check_build(build))
    first["repair_kind"] = "wiring"
    assert CHECK.check_build(build) == []


def test_a_unit_that_ran_but_did_not_shape_the_answer_also_needs_wiring() -> None:
    """Iteration 5's agent-1 build: the method ran, the solver bypassed its result, and the repair was context text."""
    build = copy.deepcopy(VALID_BUILD)
    first = build["review_passes"][0]
    first["tasks"][0]["result_used"] = False
    first["repair_kind"] = "prompt"

    assert any("repair must be 'wiring'" in problem for problem in CHECK.check_build(build))


def test_ready_requires_the_unit_to_have_run_and_repairs_to_say_their_kind() -> None:
    build = copy.deepcopy(VALID_BUILD)
    build["review_passes"][1]["tasks"][0]["unit_executed"] = False
    del build["review_passes"][0]["repair_kind"]

    problems = CHECK.check_build(build)

    assert any("did not run or did not shape the answer for target(s) dabstep-0049" in problem for problem in problems)
    assert any("repair_kind must be one of" in problem for problem in problems)


def _harness_results(run_dir: Path, build: dict[str, Any]) -> None:
    """The result files the harness's `review` tool writes for each of a build's passes."""
    import json

    results = run_dir / "results"
    results.mkdir(exist_ok=True)
    for review in build["review_passes"]:
        document = {
            "produced_by": "harness",
            "task_ids": review["task_ids"],
            "tasks": [{"task_id": task} for task in review["task_ids"]],
        }
        (results / f"build-{build['label']}-pass-{review['pass']}.json").write_text(json.dumps(document))


def test_candidate_must_not_be_committed_before_its_build_is_reviewed(tmp_path: Path) -> None:
    """The open-ended run wrote candidates/agent-1.json before agent-1's first review pass."""
    import json

    builds = tmp_path / "builds"
    builds.mkdir()
    unreviewed = copy.deepcopy(VALID_BUILD)
    unreviewed["review_passes"] = []
    (builds / "agent-1.json").write_text(json.dumps(unreviewed))

    problems = CHECK.check_commit_order(_candidate_record(), builds)

    assert any("committed before any review pass" in problem for problem in problems)
    (builds / "agent-1.json").write_text(json.dumps(VALID_BUILD))
    assert any(
        "has no results/build-agent-1-pass-1.json" in p for p in CHECK.check_commit_order(_candidate_record(), builds)
    )
    _harness_results(tmp_path, VALID_BUILD)
    assert CHECK.check_commit_order(_candidate_record(), builds) == []


def test_review_passes_must_cover_ancestor_passing_controls(tmp_path: Path) -> None:
    """NOOA reviews targets plus two ancestor-passing controls; a round-12 build reviewed its target alone."""
    import json

    builds = tmp_path / "builds"
    candidates = tmp_path / "candidates"
    builds.mkdir()
    candidates.mkdir()

    def trial(task: str, *, ok: bool) -> dict[str, Any]:
        return {"id": f"{task}__x", "task_id": task, "status": "completed" if ok else "failed", "error": None}

    ancestor = {
        "rewards": {
            "train": {
                "trials": [
                    trial("dabstep-0049", ok=True),
                    trial("dabstep-0005", ok=True),
                    trial("dabstep-1273", ok=True),
                    trial("dabstep-1871", ok=False),
                ]
            }
        }
    }
    (candidates / "agent-0.json").write_text(json.dumps(ancestor))
    (builds / "agent-1.json").write_text(json.dumps(VALID_BUILD))
    _harness_results(tmp_path, VALID_BUILD)

    problems = CHECK.check_commit_order(_candidate_record(), builds)

    assert len(problems) == 2 and all("reviews 1 regression control(s); add 2" in problem for problem in problems)
    covered = copy.deepcopy(VALID_BUILD)
    for review in covered["review_passes"]:
        review["task_ids"].append("dabstep-1273")
        review["tasks"].append(dict(review["tasks"][-1], task_id="dabstep-1273"))
    (builds / "agent-1.json").write_text(json.dumps(covered))
    _harness_results(tmp_path, covered)
    assert CHECK.check_commit_order(_candidate_record(), builds) == []


def test_baseline_needs_no_build_record(tmp_path: Path) -> None:
    baseline = _candidate_record()
    baseline["ancestor"] = None

    assert CHECK.check_commit_order(baseline, tmp_path) == []


def _clustered(*clusters: list[str]) -> dict[str, Any]:
    return {
        "agent-1": {
            "failure_classification": {
                "clusters": [{"root_cause": f"cause {i}", "affected_tasks": tasks} for i, tasks in enumerate(clusters)]
            }
        }
    }


def _proposal(*task_ids: str) -> dict[str, Any]:
    return {"payload": {"task_ids": list(task_ids)}}


def test_each_failure_cluster_gets_its_own_proposal_up_to_the_budget() -> None:
    """Rounds 0-2 of the restarted run folded two analyzed clusters into one proposal each time."""
    analyses = _clustered(["t1", "t2", "t3"], ["t4", "t5"])

    problems = CHECK.check_proposal_set([_proposal("t1", "t4")], analyses, ["agent-1"], max_proposals=3)

    assert len(problems) == 1 and "1 proposal(s) for 2 analyzed root cause(s)" in problems[0]
    assert "[t1, t2, t3] cause 0" in problems[0] and "[t4, t5] cause 1" in problems[0]
    assert CHECK.check_proposal_set([_proposal("t1"), _proposal("t4")], analyses, ["agent-1"], 3) == []


def test_the_budget_caps_how_many_clusters_need_a_proposal() -> None:
    analyses = _clustered(["t1"], ["t2"], ["t3"])

    assert CHECK.check_proposal_set([_proposal("t1", "t2", "t3")], analyses, ["agent-1"], max_proposals=1) == []
    assert CHECK.check_proposal_set([_proposal("t1")], analyses, ["agent-1"], max_proposals=2) != []


def _scored(generation: int) -> dict[str, Any]:
    return {"generation": generation, "rewards": {"validation": {"metrics": {"reward": 0.5}}}}


def _run(**fields: Any) -> dict[str, Any]:
    return {"id": "run", "agent": "/run/workspace/agents/agent-0", "strategy": "experimenter-codex", **fields}


def _completed(reason: str | None, rounds: int, **snapshot: Any) -> dict[str, Any]:
    config = {"max_rounds": 15, "min_rounds_before_stopping": 5, "objective_function": [], **snapshot}
    return _run(
        status="completed",
        progress_completed=rounds,
        config_snapshot=config,
        runtime_metadata={} if reason is None else {"stop_reason": reason},
    )


def test_run_record_stays_a_valid_experiment_run() -> None:
    from experimenter.entities import ExperimentRun

    completed = _completed("max_rounds", 15)
    assert CHECK.check_run(completed) == []
    ExperimentRun.model_validate(completed)
    stray = {**completed, "stop_reason": "max_rounds"}
    assert any("'stop_reason'" in problem for problem in CHECK.check_run(stray))
    with pytest.raises(ValidationError):
        ExperimentRun.model_validate(stray)
    assert any("id must be" in problem for problem in CHECK.check_run({"status": "running"}))


def test_a_young_run_cannot_finalize_as_converged_or_without_a_reason() -> None:
    """Open-ended iteration 4 marked itself complete after round 0 because the leader looked strong."""
    population = [_scored(0), _scored(1), _scored(1)]

    assert "runtime_metadata.stop_reason must be one of" in CHECK.check_finalize(_completed(None, 1), population)[0]
    assert "needs 5 scored generations" in CHECK.check_finalize(_completed("converged", 1), population)[0]
    assert CHECK.check_finalize(_completed("converged", 5), [_scored(g) for g in range(5)]) == []


@pytest.mark.parametrize(
    ("reason", "rounds", "snapshot", "expected"),
    [
        ("max_rounds", 3, {}, "completed 3 round(s) of max_rounds 15"),
        ("budget_exhausted", 3, {}, "no max_evaluations"),
        ("objective_reached", 3, {}, "no objective_function entry sets a target"),
        ("no_proposals", 1, {}, "built generation 2 candidates"),
    ],
)
def test_each_stop_reason_must_match_the_run_state(
    reason: str, rounds: int, snapshot: dict[str, Any], expected: str
) -> None:
    problems = CHECK.check_finalize(_completed(reason, rounds, **snapshot), [_scored(0), _scored(2)])

    assert len(problems) == 1 and expected in problems[0]


def test_the_candidate_limit_and_a_missing_terminator_bound_the_stop_reasons() -> None:
    built = [_scored(0), _scored(1), _scored(1)]
    for index, candidate in enumerate(built):
        candidate["label"] = f"agent-{index}"
    limited = {"max_rounds": None, "max_candidates": 2, "terminator": None}

    assert CHECK.check_finalize(_completed("max_candidates", 1, **limited), built) == []
    assert (
        "built 1 of max_candidates 2" in CHECK.check_finalize(_completed("max_candidates", 1, **limited), built[:2])[0]
    )
    assert (
        "completed 1 round(s) of max_rounds None"
        in CHECK.check_finalize(_completed("max_rounds", 1, **limited), built)[0]
    )
    for reason in ("converged", "objective_reached"):
        assert "has no terminator" in CHECK.check_finalize(_completed(reason, 9, **limited), built)[0]


def test_every_survivor_must_be_train_evaluated_on_the_rounds_batch() -> None:
    def record(*tasks: str) -> dict[str, Any]:
        return {"rewards": {"train": {"trials": [{"task_id": task} for task in tasks]}}}

    batch = {"round": 2, "task_ids": ["t1", "t3"]}
    candidates = {"agent-1": record("t1", "t3"), "agent-2": record("t1", "t2"), "agent-3": {"rewards": {}}}

    assert CHECK.check_train_batch(batch, candidates, ["agent-1"]) == []
    problems = CHECK.check_train_batch(batch, candidates, ["agent-1", "agent-2", "agent-3"])
    assert len(problems) == 2 and "missing ['t3'], extra ['t2']" in problems[0] and "no train channel" in problems[1]


def test_supported_stops_and_running_runs_pass() -> None:
    population = [_scored(0), _scored(1)]

    assert CHECK.check_finalize(_completed("max_rounds", 15), population) == []
    assert CHECK.check_finalize(_completed("budget_exhausted", 2, max_evaluations=100), population) == []
    assert CHECK.check_finalize(_completed("no_proposals", 1), population) == []
    assert CHECK.check_finalize(_run(status="running"), population) == []


def test_a_named_shared_contract_may_consolidate_clusters_as_in_noaa() -> None:
    analyses = _clustered(["t1", "t2"], ["t3"], ["t4"])
    merged = {"payload": {"task_ids": ["t1", "t3"], "shared_contract": "one applicability matcher owns both"}}

    assert CHECK.check_proposal_set([merged, _proposal("t4")], analyses, ["agent-1"], max_proposals=3) == []
    assert CHECK.check_proposal_set([_proposal("t1", "t3"), _proposal("t4")], analyses, ["agent-1"], 3) != []


def test_round_checks_must_cover_every_survivor(tmp_path: Path) -> None:
    """Iteration 5's round 2 passed --labels agent-3 only, hiding agent-0's clusters and the peer divergence."""
    for label, killed in (("agent-0", None), ("agent-1", 1), ("agent-3", None)):
        (tmp_path / f"{label}.json").write_text(json.dumps({"label": label, "killed_generation": killed}))

    problems = CHECK.omitted_survivors(["agent-3"], tmp_path)

    assert len(problems) == 1 and problems[0].startswith("agent-0: survivor missing from --labels")
    assert CHECK.omitted_survivors(["agent-0", "agent-3"], tmp_path) == []


VALID_RATIONALE: dict[str, Any] = {
    "task_name": "dabstep-0049",
    "steps": [
        {"thought": "Read the question.", "action": "Read the instruction", "command": None, "observation": "q"},
        {
            "thought": "Fraud is defined in the manual.",
            "action": "Read the fraud definition",
            "command": "grep -n fraud /workdir/data/manual.md",
            "observation": "fraud rate = fraudulent volume / total volume",
        },
    ],
}


def test_valid_rationale_passes_and_loads_as_noaas_rationale() -> None:
    from experimenter.experimenter.components.rationale import Rationale

    assert CHECK.check_rationale(VALID_RATIONALE, task_id="dabstep-0049") == []
    Rationale.model_validate(VALID_RATIONALE)


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (lambda r: r["steps"][0].update(command="cat instruction.md"), "steps[0] must read the task instruction"),
        (lambda r: r["steps"][1].update(command="cat /workspace/tasks/train/x/tests/scorer.py"), "private task"),
        (lambda r: r["steps"][1].update(observation="solve.sh writes 0.12"), "private task"),
        (lambda r: r.update(steps=[]), "steps must be a non-empty list"),
        (lambda r: r.update(task_name="dabstep-0070"), "does not match the file's task"),
    ],
)
def test_rationale_violations_are_reported(mutate: Any, expected: str) -> None:
    rationale = copy.deepcopy(VALID_RATIONALE)
    mutate(rationale)

    assert any(expected in problem for problem in CHECK.check_rationale(rationale, task_id="dabstep-0049"))


def test_rationale_must_deliver_the_reference_answer(tmp_path: Path) -> None:
    """Iteration 9's first rationale answered A. NL for dabstep-0049, whose reference answer is B. BE."""
    task = tmp_path / "dabstep-0049"
    (task / "solution").mkdir(parents=True)
    (task / "solution" / "solve.sh").write_text(
        "#!/bin/bash\ncat <<'ANSWER_EOF' > /workdir/answer.txt\nB. BE\nANSWER_EOF\n", encoding="utf-8"
    )
    wrong = copy.deepcopy(VALID_RATIONALE)
    wrong["steps"].append(
        {"thought": "t", "action": "write", "command": "printf 'A. NL' > /workdir/answer.txt", "observation": "A. NL"}
    )
    right = copy.deepcopy(wrong)
    right["steps"][-1].update(command="printf 'B. BE' > /workdir/answer.txt", observation="answer.txt holds B. BE")

    assert CHECK.reference_answer(task) == "B. BE"
    assert any("reference answer" in p for p in CHECK.check_rationale(wrong, task_id="dabstep-0049", task_dir=task))
    assert CHECK.check_rationale(right, task_id="dabstep-0049", task_dir=task) == []
    assert CHECK.check_rationale(right, task_id="dabstep-0049", task_dir=tmp_path / "no-solution") == []


def test_a_list_reference_answer_matches_in_any_order(tmp_path: Path) -> None:
    task = tmp_path / "dabstep-1753"
    (task / "solution").mkdir(parents=True)
    (task / "solution" / "solve.sh").write_text("cat <<'EOF' > /workdir/answer.txt\n384, 36, 150\nEOF\n")
    rationale = copy.deepcopy(VALID_RATIONALE)
    rationale["task_name"] = "dabstep-1753"
    rationale["steps"][-1].update(command="printf '36, 150, 384' > /workdir/answer.txt", observation="Exactly 3 match.")

    assert CHECK.check_rationale(rationale, task_id="dabstep-1753", task_dir=task) == []
    rationale["steps"][-1].update(command="printf '36, 150' > /workdir/answer.txt")
    assert CHECK.check_rationale(rationale, task_id="dabstep-1753", task_dir=task) != []


def _rejection_dirs(tmp_path: Path, passes: int) -> tuple[Path, Path]:
    rejections, results = tmp_path / "rejections", tmp_path / "results"
    rejections.mkdir()
    results.mkdir()
    for number in range(1, passes + 1):
        (results / f"build-agent-7-pass-{number}.json").write_text('{"produced_by": "harness"}')
    return rejections, results


def test_a_build_that_reached_review_with_repairs_left_cannot_be_rejected(tmp_path: Path) -> None:
    """Codex-sandbox iteration 2 lost agent-7: rejected after one defect pass, in its own file."""
    rejections, results = _rejection_dirs(tmp_path, passes=1)
    (rejections / "agent-7.json").write_text('{"label": "agent-7", "outcome": "rejected"}')

    problems = CHECK.check_rejection(rejections, label="agent-7", round_num=3, results_dir=results, max_fix_attempts=2)

    assert any("agent-7.json: rejections live only in" in problem for problem in problems)
    assert any("round-3.json is missing" in problem for problem in problems)


def test_a_rejection_after_the_last_pass_or_without_review_is_accepted(tmp_path: Path) -> None:
    rejections, results = _rejection_dirs(tmp_path, passes=0)
    entry = {"generation": 3, "description": "d", "error_type": "BuildFailed", "reason": "ancestor missing"}
    (rejections / "round-3.json").write_text(json.dumps([entry]))

    assert (
        CHECK.check_rejection(rejections, label="agent-7", round_num=3, results_dir=results, max_fix_attempts=2) == []
    )

    for number in (1, 2):
        (results / f"build-agent-7-pass-{number}.json").write_text("{}")
    problems = CHECK.check_rejection(rejections, label="agent-7", round_num=3, results_dir=results, max_fix_attempts=2)
    assert len(problems) == 1 and "2 of 3 passes" in problems[0]


def test_a_build_cannot_raise_its_own_repair_budget() -> None:
    """Iteration 2's agent-26 builder recorded max_fix_attempts 3 against the run's 2."""
    build = {**VALID_BUILD, "max_fix_attempts": VALID_BUILD["max_fix_attempts"] + 1}

    assert CHECK.check_build(build) == []
    problems = CHECK.check_build(build, max_fix_attempts=VALID_BUILD["max_fix_attempts"])
    assert any("the run's budget (run.json)" in problem for problem in problems)


def test_generation_is_the_round_that_built_the_candidate() -> None:
    """Iteration 2's builders wrote generation 2 for two round-2 builds; NOOA assigns round + 1."""
    record = _candidate_record()

    assert CHECK.check_candidate({**record, "generation": 3}, round_num=2) == []
    problems = CHECK.check_candidate({**record, "generation": 2}, round_num=2)
    assert any("generation must be 3" in problem for problem in problems)


def test_the_analysis_limits_default_to_noaas_analyzer_config() -> None:
    from experimenter.experimenter.components.analyzer import AnalyzerConfig

    assert (CHECK.MAX_TRIALS, CHECK.MAX_DIVERGENT_PAIRS) == (
        AnalyzerConfig().max_trials,
        AnalyzerConfig().max_divergent_pairs,
    )


def test_an_analysis_keeps_to_max_trials_and_max_divergent_pairs() -> None:
    analysis = _analysis("agent-0", ["t1", "t2", "t3"], ["t1", "t2", "t3"], divergent=True)
    pair = analysis["peer_comparison"]["divergent_trials"][0]
    analysis["peer_comparison"]["divergent_trials"] = [dict(pair, task_id=task) for task in ("t1", "t2", "t3")]
    for trial in analysis["trial_analyses"]:
        trial["diagnostic"] = dict(
            trial["diagnostic"], summary=f"summary {trial['task_id']}", root_cause=f"cause {trial['task_id']}"
        )
        trial["diagnostic"]["failure_point"] = dict(trial["diagnostic"]["failure_point"], observation=trial["task_id"])

    assert CHECK.check_candidate_analysis(analysis, label="agent-0") == []
    problems = CHECK.check_candidate_analysis(analysis, label="agent-0", max_trials=2, max_divergent_pairs=2)
    assert any("analyze at most max_trials (2)" in problem for problem in problems)
    assert any("divergent_trials has 3 pairs" in problem for problem in problems)


def test_the_failure_floor_stops_at_max_trials(tmp_path: Path) -> None:
    _write_candidate(tmp_path, "agent-1", {"t1": 0.0, "t2": 0.0, "t3": 0.0})
    two = {"agent-1": _analysis("agent-1", ["t1", "t2"], ["t1", "t2"])}

    assert CHECK.check_analysis_coverage(two, tmp_path, max_trials=2) == []
    assert any("up to max_trials 5" in problem for problem in CHECK.check_analysis_coverage(two, tmp_path))


def test_no_divergent_pairs_are_required_when_max_divergent_pairs_is_zero(tmp_path: Path) -> None:
    _write_candidate(tmp_path, "agent-0", {"t1": 0.0})
    _write_candidate(tmp_path, "agent-1", {"t1": 1.0})
    silent = {"agent-0": _analysis("agent-0", ["t1"], ["t1"]), "agent-1": _analysis("agent-1", [], [])}

    assert CHECK.check_analysis_coverage(silent, tmp_path, max_divergent_pairs=0) == []


def _usable(ancestor: str, description: str, optimization_type: str = "edit_tool") -> dict[str, Any]:
    return {"ancestor": ancestor, "description": description, "payload": {"optimization_type": optimization_type}}


def test_proposals_the_standard_proposer_would_drop_are_refused() -> None:
    """``_usable_improvements`` and ``_validate_improvements``: survivor ancestors, known types, unique text, the cap."""
    labels = ["agent-0", "agent-2"]
    good = [_usable("agent-0", "Parse dates."), _usable("agent-2", "Check units.")]

    assert CHECK.check_usable_proposals(good, labels, max_proposals=2) == []
    problems = CHECK.check_usable_proposals(
        [*good, _usable("agent-1", "Retry."), _usable("agent-0", "  Parse dates. "), _usable("agent-0", "x", "edit")],
        labels,
        max_proposals=2,
    )
    assert any("proposal 3: ancestor 'agent-1' is not a survivor" in problem for problem in problems)
    assert any("proposal 4: same description as proposal 1" in problem for problem in problems)
    assert any("proposal 5: payload.optimization_type" in problem for problem in problems)
    assert any("5 proposals, more than max_proposals (2)" in problem for problem in problems)
    # The standard proposer compares stripped text only; a case change is a different proposal.
    assert CHECK.check_usable_proposals([good[0], _usable("agent-0", "parse dates.")], labels, 2) == []


def test_a_review_of_no_target_in_train_needs_no_controls(tmp_path: Path) -> None:
    """With no target task in train, NOOA and the harness review the first two train tasks and no controls."""
    ancestor = tmp_path / "agent-0.json"
    trials = [{"task_id": task, "status": "completed", "error": None} for task in ("t1", "t2", "t3", "t4")]
    ancestor.write_text(json.dumps({"rewards": {"train": {"trials": trials}}}))
    fallback = {"target_task_ids": ["not-in-train"], "review_passes": [{"task_ids": ["t1", "t2"]}]}
    targeted = {"target_task_ids": ["t1"], "review_passes": [{"task_ids": ["t1"]}]}

    assert CHECK._check_review_controls(fallback, ancestor) == []
    assert "reviews 0 regression control(s); add 2" in CHECK._check_review_controls(targeted, ancestor)[0]


def test_a_survivor_whose_batch_evaluation_failed_passes_the_batch_check() -> None:
    failed = {"rewards": {"train": {"metrics": {}, "trials": [], "metadata": {"infrastructure_error": "TimeoutError"}}}}

    assert CHECK.check_train_batch({"task_ids": ["t1"]}, {"agent-1": failed}, ["agent-1"]) == []


def test_the_state_schema_build_record_example_passes_the_build_check() -> None:
    text = (SKILLS_ROOT / "references" / "state-schema.md").read_text(encoding="utf-8")
    example = text[text.index("## Build records") :].split("```json\n", 1)[1].split("```", 1)[0]

    assert CHECK.check_build(json.loads(example)) == []


def test_max_rounds_is_checked_against_rounds_not_a_candidate_count(tmp_path: Path) -> None:
    """With both limits, progress_completed counts candidates: 5 built in 2 of max_rounds 3 is no max_rounds stop."""
    run = _completed("max_rounds", 5, max_rounds=3, max_candidates=10)
    run["progress_unit"] = "candidate"
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    for round_num in (0, 1):
        (analysis / f"round-{round_num}-summary.md").write_text("summary")
    rounds = CHECK.rounds_from_summaries(analysis)

    assert rounds == 2
    assert "completed 2 round(s) of max_rounds 3" in CHECK.check_finalize(run, [], rounds_completed=rounds)[0]
    assert "completed None round(s)" in CHECK.check_finalize(run, [])[0]
    (analysis / "round-2-summary.md").write_text("summary")
    assert CHECK.check_finalize(run, [], rounds_completed=CHECK.rounds_from_summaries(analysis)) == []
