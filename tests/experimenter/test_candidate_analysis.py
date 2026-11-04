# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from inspect import Parameter, getdoc, signature
from pathlib import Path
from typing import Any

import pytest
from doubles import make_candidate

from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import Dataset, EvaluationResult
from experimenter.experimenter import roles
from experimenter.experimenter.components.analyzer import (
    CandidateAnalysis,
    FailureClassification,
    FailureCluster,
    MechanicalError,
    PeerComparison,
    TrialAnalysis,
)
from experimenter.experimenter.components.models import EvolutionTree
from experimenter.experimenter.components.trace_analyzer import DecisionPoint, Diagnostic
from experimenter.experimenter.components.trace_explorer import TraceExplorer
from experimenter.experimenter.strategies import evolutionary
from experimenter.experimenter.strategies.evolutionary import EvolutionaryStrategy


def test_candidate_analysis_string_preserves_every_model_field() -> None:
    analysis = CandidateAnalysis(
        agent_id="agent-2",
        aggregate_metrics={"reward": 0.25},
        trial_analyses=[
            TrialAnalysis(
                task_id="task-7",
                trial_id="trial-9",
                selection_reason="lowest reward",
                metrics={"reward": 0.0},
                diagnostic=Diagnostic(
                    trace_reference="file:///tmp/trace-9.jsonl",
                    outcome="FAILURE",
                    task_context="Return the exact total.",
                    summary="The returned total omitted a required charge.",
                    failure_point=DecisionPoint(
                        span_index=12,
                        observation="Added only the base amounts.",
                        mistake="Skipped the conditional charge.",
                    ),
                    root_cause="The calculation procedure did not encode conditional charges.",
                ),
            )
        ],
        failure_classification=FailureClassification(
            clusters=[
                FailureCluster(
                    root_cause="Conditional charges are absent from the procedure.",
                    affected_tasks=["task-7", "task-8"],
                    pattern="The base amount is correct but the final total is incomplete.",
                )
            ],
            mechanical=[
                MechanicalError(
                    task_id="task-10",
                    issue_type="infrastructure",
                    description="The task runtime was unavailable.",
                )
            ],
        ),
        peer_comparison=PeerComparison(divergent_trials=[], complementary_patterns=[]),
    )

    rendered = str(analysis)
    payload = json.loads(rendered.split("```json\n", maxsplit=1)[1].removesuffix("\n```"))

    assert rendered.startswith("# Candidate Analysis: agent-2")
    assert payload == analysis.model_dump(mode="json")


def test_proposer_role_leaves_additional_context_to_implementations() -> None:
    parameters = signature(roles.Proposer.run).parameters

    assert list(parameters) == [
        "self",
        "candidates",
        "round_num",
        "max_proposals",
        "hint",
        "kwargs",
    ]
    assert "analysis" not in parameters
    assert parameters["candidates"].annotation == "list[Candidate]"
    assert parameters["kwargs"].kind is Parameter.VAR_KEYWORD


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        pytest.param(roles.Selector.survivors, ["self", "candidates", "k", "kwargs"], id="survivors"),
        pytest.param(roles.Selector.winner, ["self", "candidates", "kwargs"], id="winner"),
    ],
)
def test_selector_role_leaves_additional_context_to_implementations(method: Any, expected: list[str]) -> None:
    parameters = signature(method).parameters

    assert list(parameters) == expected
    assert parameters["candidates"].annotation == "list[Candidate]"
    assert parameters["kwargs"].kind is Parameter.VAR_KEYWORD


def test_candidate_analysis_is_restored_on_its_node(tmp_path) -> None:
    strategy = EvolutionaryStrategy(working_dir=tmp_path)
    tree = EvolutionTree.from_candidates([make_candidate(label="agent-0"), make_candidate(label="agent-1")])
    tree.nodes["agent-0"].analysis = {"agent_id": "agent-0", "trial_analyses": [{"task_id": "task-7"}]}

    strategy._save_node_analyses(analysis_dir=tmp_path, evolution_tree=tree)
    restored = EvolutionTree.from_candidates(
        [node.candidate for node in tree.nodes.values()],
        analyses=strategy._load_candidate_analyses(analysis_dir=tmp_path),
    )

    assert restored.nodes["agent-0"].analysis == tree.nodes["agent-0"].analysis
    assert restored.nodes["agent-1"].analysis is None


def test_interrupted_analysis_write_preserves_previous_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = EvolutionTree.from_candidates([make_candidate(label="agent-0")])
    tree.nodes["agent-0"].analysis = {"agent_id": "agent-0", "round": 1}
    EvolutionaryStrategy._save_node_analyses(analysis_dir=tmp_path, evolution_tree=tree)
    checkpoint = tmp_path / "candidate-analyses.json"
    previous = checkpoint.read_text(encoding="utf-8")
    tree.nodes["agent-0"].analysis = {"agent_id": "agent-0", "round": 2}
    write_text = Path.write_text

    def interrupted_write(path: Path, data: str, *, encoding: str | None = None) -> int:
        write_text(path, data[:10], encoding=encoding)
        raise OSError("interrupted write")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", interrupted_write)
        with pytest.raises(OSError, match="interrupted write"):
            EvolutionaryStrategy._save_node_analyses(analysis_dir=tmp_path, evolution_tree=tree)

    assert checkpoint.read_text(encoding="utf-8") == previous
    assert list(tmp_path.glob(".candidate-analyses.json.*.tmp")) == []
    restored = EvolutionTree.from_candidates(
        [make_candidate(label="agent-0")],
        analyses=EvolutionaryStrategy._load_candidate_analyses(analysis_dir=tmp_path),
    )
    assert restored.nodes["agent-0"].analysis == {"agent_id": "agent-0", "round": 1}

    EvolutionaryStrategy._save_node_analyses(analysis_dir=tmp_path, evolution_tree=tree)
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["agent-0"]["round"] == 2


def test_restore_ignores_missing_analysis_file_and_removed_candidate(tmp_path) -> None:
    tree = EvolutionTree.from_candidates(
        [make_candidate(label="agent-0")],
        analyses=EvolutionaryStrategy._load_candidate_analyses(analysis_dir=tmp_path),
    )
    assert tree.nodes["agent-0"].analysis is None

    (tmp_path / "candidate-analyses.json").write_text(
        json.dumps({"agent-9": {"agent_id": "agent-9"}}), encoding="utf-8"
    )
    tree = EvolutionTree.from_candidates(
        [make_candidate(label="agent-0")],
        analyses=EvolutionaryStrategy._load_candidate_analyses(analysis_dir=tmp_path),
    )
    assert tree.nodes["agent-0"].analysis is None


@pytest.mark.parametrize(
    "stored_analysis",
    [
        pytest.param({"agent-0": "wrong shape"}, id="non-mapping"),
        pytest.param({"agent-0": {"agent_id": "agent-9"}}, id="wrong-candidate"),
    ],
)
def test_restore_rejects_analysis_attached_to_wrong_node(tmp_path, stored_analysis: dict[str, Any]) -> None:
    (tmp_path / "candidate-analyses.json").write_text(json.dumps(stored_analysis), encoding="utf-8")
    with pytest.raises(ValueError, match="Analysis for 'agent-0'"):
        EvolutionTree.from_candidates(
            [make_candidate(label="agent-0")],
            analyses=EvolutionaryStrategy._load_candidate_analyses(analysis_dir=tmp_path),
        )


@pytest.mark.asyncio
async def test_analysis_disabled_returns_empty_report_and_resume_marker(tmp_path) -> None:
    strategy = object.__new__(EvolutionaryStrategy)

    report = await strategy._analyze_round(
        analysis_dir=tmp_path,
        dataset=Dataset(id="analysis-test"),
        evaluations={},
        survivors=[],
        round_num=2,
        config=EvolutionaryOptimizerConfig(analyzer=None),
        evolution_tree=EvolutionTree(),
        load_trace=TraceExplorer.from_ref,
    )

    assert report == ""
    assert (tmp_path / "round-2.md").read_text(encoding="utf-8") == ""


@pytest.mark.asyncio
async def test_new_round_returns_merged_report_after_attaching_analysis(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = make_candidate(label="agent-0")
    tree = EvolutionTree.from_candidates([candidate])

    class Analyzer:
        async def run(self, **_: Any) -> str:
            return "diagnosis"

    class MergingStrategy(EvolutionaryStrategy):
        name = "test-analysis-merge"

        async def merge_analysis(
            self, evolution_tree: EvolutionTree, survivor_labels: list[str], round_num: int
        ) -> str:
            assert evolution_tree is tree
            assert survivor_labels == [candidate.label]
            assert round_num == 1
            assert evolution_tree.nodes[candidate.label].analysis == {"rendered": "diagnosis"}
            return "merged report"

    monkeypatch.setattr(evolutionary, "get_component", lambda *_args, **_kwargs: Analyzer())
    strategy = object.__new__(MergingStrategy)
    object.__setattr__(strategy, "working_dir", tmp_path)
    object.__setattr__(strategy, "_framework_skills_dirs", [])

    report = await strategy._analyze_round(
        analysis_dir=tmp_path,
        dataset=Dataset(id="analysis-test"),
        evaluations={candidate.label: EvaluationResult(id="evaluation-0")},
        survivors=[candidate],
        round_num=1,
        config=EvolutionaryOptimizerConfig(),
        evolution_tree=tree,
        load_trace=TraceExplorer.from_ref,
    )

    assert report == "merged report"
    assert tree.nodes[candidate.label].analysis == {"rendered": "diagnosis"}
    assert (tmp_path / "round-1.md").read_text(encoding="utf-8") == report


@pytest.mark.asyncio
async def test_final_report_receives_tree_and_persists_in_run_directory(tmp_path: Path) -> None:
    candidate = make_candidate(label="agent-0")
    tree = EvolutionTree.from_candidates([candidate])
    tree.nodes[candidate.label].analysis = {"root_cause": "Missing verification"}
    strategy = object.__new__(EvolutionaryStrategy)
    object.__setattr__(strategy, "working_dir", tmp_path)
    received: list[EvolutionTree] = []

    class RecordReport:
        async def __call__(self, report_tree: EvolutionTree) -> str:
            received.append(report_tree)
            return "# Full Optimization Report\n"

    class Selector:
        def winner(self, candidates: list[Any], *, evolution_tree: EvolutionTree) -> Any:
            assert candidates == [candidate]
            assert evolution_tree is tree
            return candidate

    object.__setattr__(strategy, "write_final_report", RecordReport())
    assert await strategy._finalize(evolution_tree=tree, selector=Selector()) is candidate
    assert received == [tree]
    assert tree.nodes[candidate.label].is_best
    assert (tmp_path / "eval-and-optimize" / "OPTIMIZATION.md").read_text() == "# Full Optimization Report\n"
    assert "read_analysis_file" not in (getdoc(EvolutionaryStrategy.write_final_report) or "")


@pytest.mark.asyncio
async def test_empty_final_report_leaves_fallback_to_runner(tmp_path: Path) -> None:
    candidate = make_candidate(label="agent-0")
    tree = EvolutionTree.from_candidates([candidate])
    strategy = object.__new__(EvolutionaryStrategy)
    object.__setattr__(strategy, "working_dir", tmp_path)

    class EmptyReport:
        async def __call__(self, report_tree: EvolutionTree) -> str:
            assert report_tree is tree
            return "  "

    class Selector:
        def winner(self, candidates: list[Any], *, evolution_tree: EvolutionTree) -> Any:
            assert candidates == [candidate]
            assert evolution_tree is tree
            return candidate

    object.__setattr__(strategy, "write_final_report", EmptyReport())
    assert await strategy._finalize(evolution_tree=tree, selector=Selector()) is candidate
    assert not (tmp_path / "eval-and-optimize" / "OPTIMIZATION.md").exists()


@pytest.mark.asyncio
async def test_analyze_round_attaches_structured_analysis_before_proposal(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = make_candidate(label="agent-0")
    tree = EvolutionTree.from_candidates([candidate])
    analysis = CandidateAnalysis(
        agent_id="agent-0",
        aggregate_metrics={"reward": 0.5},
        trial_analyses=[],
        failure_classification=FailureClassification(clusters=[], mechanical=[]),
        peer_comparison=PeerComparison(divergent_trials=[], complementary_patterns=[]),
    )

    class Analyzer:
        async def run(self, **_: Any) -> CandidateAnalysis:
            return analysis

    monkeypatch.setattr(evolutionary, "get_component", lambda *_args, **_kwargs: Analyzer())
    strategy = object.__new__(EvolutionaryStrategy)
    object.__setattr__(strategy, "working_dir", tmp_path)
    object.__setattr__(strategy, "_framework_skills_dirs", [])
    (tmp_path / "round-0.md").write_text("summary", encoding="utf-8")

    await strategy._analyze_round(
        analysis_dir=tmp_path,
        dataset=Dataset(id="analysis-test"),
        evaluations={candidate.label: EvaluationResult(id="evaluation-0")},
        survivors=[candidate],
        round_num=0,
        config=EvolutionaryOptimizerConfig(),
        evolution_tree=tree,
        load_trace=TraceExplorer.from_ref,
    )

    assert tree.nodes[candidate.label].analysis == analysis.model_dump(mode="json")


@pytest.mark.asyncio
async def test_analyze_round_attaches_rendered_analysis_even_with_a_cached_report(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cached_report = "# summarized report\n"
    (tmp_path / "round-3.md").write_text(cached_report, encoding="utf-8")

    class RenderedAnalysis:
        def __init__(self, candidate: str) -> None:
            self.candidate = candidate

        def __str__(self) -> str:
            return f"full analysis for {self.candidate}"

    class Analyzer:
        async def run(self, *, candidate: Any, **_: Any) -> RenderedAnalysis:
            return RenderedAnalysis(candidate.label)

    monkeypatch.setattr(evolutionary, "get_component", lambda *_args, **_kwargs: Analyzer())
    strategy = object.__new__(EvolutionaryStrategy)
    object.__setattr__(strategy, "working_dir", tmp_path)
    object.__setattr__(strategy, "_framework_skills_dirs", [])
    survivors = [make_candidate(label="agent-1"), make_candidate(label="agent-2")]
    tree = EvolutionTree.from_candidates(survivors)

    report = await strategy._analyze_round(
        analysis_dir=tmp_path,
        dataset=Dataset(id="analysis-test"),
        evaluations={
            "agent-1": EvaluationResult(id="evaluation-1"),
            "agent-2": EvaluationResult(id="evaluation-2"),
        },
        survivors=survivors,
        round_num=3,
        config=EvolutionaryOptimizerConfig(),
        evolution_tree=tree,
        load_trace=TraceExplorer.from_ref,
    )

    assert report == cached_report
    assert tree.nodes["agent-1"].analysis == {"rendered": "full analysis for agent-1"}
    assert tree.nodes["agent-2"].analysis == {"rendered": "full analysis for agent-2"}
