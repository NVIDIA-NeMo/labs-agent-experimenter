# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Loop helpers: rolling a round back, and refusing a baseline nothing could measure."""

import json
from pathlib import Path
from typing import Any, cast

import pytest
from doubles import FakeBackend, make_candidate, make_context

from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import Candidate, EvaluationResult, Proposal, TrialResult
from experimenter.experimenter.components.models import EvolutionTree
from experimenter.experimenter.seam import StrategyContext
from experimenter.experimenter.strategies import evolutionary
from experimenter.experimenter.strategies.evolutionary import EvolutionaryStrategy


async def _commit(ctx, description: str, generation: int):
    """Commit a candidate the way a Builder does."""
    proposal = Proposal(ancestor=None, description=description, kind="import", payload={})
    return await ctx.component("builder", "import").build(ctx, proposal, generation=generation)


@pytest.mark.asyncio
async def test_rollback_discards_later_candidates_and_clears_their_evaluator_scratch(tmp_path: Path) -> None:
    """Which candidates go comes from the stored records, not a directory walk.

    The candidate itself is discarded rather than deleted — the record and artifact both
    survive so a wrong rollback stays recoverable. Evaluator scratch *is* removed, since
    it is keyed by label and the re-run would otherwise read the previous round's results.
    """
    ctx = make_context(root=tmp_path, backend=FakeBackend())
    kept = await _commit(ctx, "from the round we roll back to", generation=1)
    rolled_back = await _commit(ctx, "from the round being discarded", generation=2)

    eo = tmp_path / "eval-and-optimize"
    for sub in ("results", "smoke-results", "smoke-dataset", "analysis"):
        (eo / sub).mkdir(parents=True, exist_ok=True)
    rejections_dir = eo / "rejections"
    rejections_dir.mkdir()
    for generation in (1, 2, 3):
        (rejections_dir / f"round-{generation}.json").write_text("[]\n", encoding="utf-8")
    scratch = [
        eo / "results" / f"{rolled_back.label}-validation",
        eo / "smoke-results" / rolled_back.label,
        eo / "smoke-dataset" / rolled_back.label,
    ]
    survivor_scratch = eo / "results" / f"{kept.label}-validation"
    for d in [*scratch, survivor_scratch]:
        d.mkdir(parents=True, exist_ok=True)

    strategy = EvolutionaryStrategy(working_dir=tmp_path)
    await strategy._roll_back_to(ctx=ctx, from_round=1)

    assert [c.label for c in await ctx.candidates()] == [kept.label], "the later candidate is still live"
    discarded = next(c for c in await ctx.candidates(include_discarded=True) if c.label == rolled_back.label)
    assert discarded.discarded is True
    assert ctx.candidate_dir(discarded).exists(), "the artifact must survive a rollback"
    assert not any(d.exists() for d in scratch), "stale evaluator scratch would be read on re-run"
    assert survivor_scratch.exists(), "a survivor's results must not be swept up"
    assert (rejections_dir / "round-1.json").exists()
    assert not (rejections_dir / "round-2.json").exists()
    assert not (rejections_dir / "round-3.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("resume_marker", [False, True], ids=["fresh", "resumed"])
async def test_run_builds_one_tree_with_persisted_candidate_analyses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume_marker: bool
) -> None:
    ctx = make_context(root=tmp_path, backend=FakeBackend())
    candidate = await _commit(ctx, "baseline", generation=0)
    analysis_dir = tmp_path / "eval-and-optimize" / "analysis"
    analysis_dir.mkdir(parents=True)
    if resume_marker:
        (analysis_dir / "round-0.md").write_text("completed", encoding="utf-8")
    analysis = {"agent_id": candidate.label, "root_cause": "Missing verification"}
    (analysis_dir / "candidate-analyses.json").write_text(json.dumps({candidate.label: analysis}), encoding="utf-8")

    strategy = object.__new__(EvolutionaryStrategy)
    config = EvolutionaryOptimizerConfig(max_rounds=0)
    object.__setattr__(strategy, "working_dir", tmp_path)
    object.__setattr__(strategy, "_candidate_root", tmp_path / "eval-and-optimize" / "agents")
    object.__setattr__(strategy, "config", config)
    object.__setattr__(strategy, "_framework_skills_dirs", [])
    monkeypatch.setattr(strategy, "_selector", lambda _config: object())

    async def keep_baseline(**_kwargs: Any) -> Candidate:
        return candidate

    async def no_validation(**_kwargs: Any) -> dict[str, EvaluationResult]:
        return {}

    monkeypatch.setattr(strategy, "_ensure_baseline", keep_baseline)
    monkeypatch.setattr(strategy, "_evaluate_validation_candidates", no_validation)

    trees: list[EvolutionTree] = []
    original_from_candidates = EvolutionTree.from_candidates.__func__

    def capture_tree(
        cls: type[EvolutionTree],
        candidates: list[Candidate],
        **state: Any,
    ) -> EvolutionTree:
        tree = original_from_candidates(cls, candidates, **state)
        trees.append(tree)
        return tree

    monkeypatch.setattr(EvolutionTree, "from_candidates", classmethod(capture_tree))

    async def finalize(*, evolution_tree: EvolutionTree, selector: object) -> Candidate:
        assert evolution_tree.nodes[candidate.label].analysis == analysis
        return candidate

    monkeypatch.setattr(strategy, "_finalize", finalize)

    assert await strategy._run(ctx) is candidate
    assert len(trees) == 1
    assert trees[0].nodes[candidate.label].candidate is candidate


class _CapturingProposer:
    def __init__(self) -> None:
        self.hint: str | None = None
        self.evolution_tree: EvolutionTree | None = None
        self.candidates: list[Candidate] | None = None
        self.extra: dict[str, Any] = {}

    async def run(
        self,
        *,
        candidates: list[Candidate],
        hint: str,
        evolution_tree: EvolutionTree,
        **extra: Any,
    ) -> list[Proposal]:
        self.candidates = candidates
        self.hint = hint
        self.evolution_tree = evolution_tree
        self.extra = extra
        return []


def _write_rejections(root: Path, generation: int, records: list[dict[str, Any]]) -> None:
    rejections_dir = root / "eval-and-optimize" / "rejections"
    rejections_dir.mkdir(parents=True, exist_ok=True)
    (rejections_dir / f"round-{generation}.json").write_text(json.dumps(records), encoding="utf-8")


async def _capture_proposer_context(
    tmp_path: Path,
    *,
    round_num: int,
    config: EvolutionaryOptimizerConfig,
    evolution_tree: EvolutionTree | None = None,
) -> _CapturingProposer:
    proposer = _CapturingProposer()

    class ProposerContext:
        def component(self, *_args: Any, **_kwargs: Any) -> _CapturingProposer:
            return proposer

    tree = evolution_tree if evolution_tree is not None else evolutionary.EvolutionTree()
    strategy = type("StrategyStub", (), {"working_dir": tmp_path})()
    await EvolutionaryStrategy._propose_improvements(
        cast(EvolutionaryStrategy, strategy),
        ctx=cast(StrategyContext, ProposerContext()),
        candidates=[],
        evolution_tree=tree,
        round_num=round_num,
        phase="exploration",
        config=config,
        max_proposals=config.max_proposals,
    )
    return proposer


@pytest.mark.asyncio
async def test_build_rejections_are_explorable_on_their_ancestor_nodes(tmp_path: Path) -> None:
    _write_rejections(
        tmp_path,
        2,
        [
            {
                "generation": 2,
                "ancestor": "agent-0",
                "description": "first failed build",
                "error_type": "RuntimeError",
                "reason": "missing dependency",
            },
            {
                "generation": 2,
                "ancestor": "agent-1",
                "description": "second failed build",
                "error_type": "RuntimeError",
                "reason": "task check failed",
            },
        ],
    )
    _write_rejections(
        tmp_path,
        5,
        [
            {
                "generation": 5,
                "ancestor": "agent-0",
                "description": "recent failed build from baseline",
                "error_type": "RuntimeError",
                "reason": "missing dependency",
            },
            {
                "generation": 5,
                "ancestor": "agent-1",
                "description": "recent failed build from child",
                "error_type": "RuntimeError",
                "reason": "task check failed",
            },
            {
                "generation": 5,
                "description": "legacy rejection",
                "error_type": "RuntimeError",
                "reason": "unknown ancestor",
            },
        ],
    )
    strategy = EvolutionaryStrategy(working_dir=tmp_path)
    tree = EvolutionTree.from_candidates(
        [make_candidate(label="agent-0"), make_candidate(label="agent-1", ancestor="agent-0")],
        rejections=strategy._load_build_rejections(round_num=5),
    )

    proposer = await _capture_proposer_context(
        tmp_path, round_num=5, config=EvolutionaryOptimizerConfig(), evolution_tree=tree
    )

    assert proposer.evolution_tree is tree
    assert [rejection.description for rejection in tree.nodes["agent-0"].rejection_feedback] == [
        "first failed build",
        "recent failed build from baseline",
    ]
    assert [rejection.description for rejection in tree.nodes["agent-1"].rejection_feedback] == [
        "second failed build",
        "recent failed build from child",
    ]
    assert [rejection.description for rejection in tree.unattributed_rejections] == ["legacy rejection"]


@pytest.mark.asyncio
async def test_proposer_receives_the_full_evolution_tree() -> None:
    tree = EvolutionTree.from_candidates(
        [make_candidate(label="agent-0"), make_candidate(label="agent-1", ancestor="agent-0", killed_generation=1)]
    )
    proposer = _CapturingProposer()

    class ProposerContext:
        def component(self, *_args: Any, **_kwargs: Any) -> _CapturingProposer:
            return proposer

    strategy = type("StrategyStub", (), {})()
    await EvolutionaryStrategy._propose_improvements(
        cast(EvolutionaryStrategy, strategy),
        ctx=cast(StrategyContext, ProposerContext()),
        candidates=tree.survivors(),
        evolution_tree=tree,
        round_num=2,
        phase="exploration",
        config=EvolutionaryOptimizerConfig(),
        max_proposals=1,
    )

    assert proposer.evolution_tree is tree
    assert proposer.extra["max_proposals"] == 1
    assert proposer.candidates is not None
    assert [candidate.label for candidate in proposer.candidates] == ["agent-0"]
    assert "analysis" not in proposer.extra
    assert "rejection_feedback" not in proposer.extra
    assert proposer.evolution_tree.nodes["agent-1"].candidate.generated_from.ancestor == "agent-0"


@pytest.mark.asyncio
async def test_legacy_rejection_remains_visible_without_an_ancestor(tmp_path: Path) -> None:
    _write_rejections(
        tmp_path,
        5,
        [
            {
                "generation": 5,
                "description": "add a fail-closed evidence audit",
                "error_type": "IntegrationCheckFailed",
                "reason": "Runtime check failed: task_111",
            }
        ],
    )
    strategy = EvolutionaryStrategy(working_dir=tmp_path)
    tree = EvolutionTree.from_candidates([], rejections=strategy._load_build_rejections(round_num=5))
    proposer = await _capture_proposer_context(
        tmp_path, round_num=5, config=EvolutionaryOptimizerConfig(), evolution_tree=tree
    )

    assert proposer.evolution_tree is not None
    assert [rejection.description for rejection in proposer.evolution_tree.unattributed_rejections] == [
        "add a fail-closed evidence audit"
    ]
    assert proposer.hint == "exploration"


@pytest.mark.asyncio
async def test_unreadable_rejection_file_does_not_hide_later_rounds(tmp_path: Path) -> None:
    _write_rejections(tmp_path, 1, [])
    (tmp_path / "eval-and-optimize" / "rejections" / "round-1.json").write_text("{broken", encoding="utf-8")
    _write_rejections(
        tmp_path,
        2,
        [
            {
                "generation": 2,
                "ancestor": "agent-0",
                "description": "known rejected proposal",
                "error_type": "RuntimeError",
                "reason": "known failure",
            }
        ],
    )
    strategy = EvolutionaryStrategy(working_dir=tmp_path)
    tree = EvolutionTree.from_candidates(
        [make_candidate(label="agent-0")],
        rejections=strategy._load_build_rejections(round_num=2),
    )
    proposer = await _capture_proposer_context(
        tmp_path,
        round_num=2,
        config=EvolutionaryOptimizerConfig(),
        evolution_tree=tree,
    )

    assert proposer.evolution_tree is tree
    assert [rejection.description for rejection in tree.nodes["agent-0"].rejection_feedback] == [
        "known rejected proposal"
    ]


@pytest.mark.asyncio
async def test_baseline_validation_refuses_an_unmeasurable_baseline_and_records_a_measured_one(
    tmp_path: Path,
) -> None:
    """The run's one reference point must exist before anything is compared against it.

    An empty aggregate is indistinguishable from a scored one downstream, so a run
    that cannot measure its own starting point would spend every round ranking
    candidates that are all mutually incomparable and then report no winner.
    """
    ctx = make_context(root=tmp_path, backend=FakeBackend())
    baseline = await _commit(ctx, "baseline: the agent under test, unchanged", generation=0)

    unmeasurable = EvaluationResult(
        id=f"{baseline.label}-validation",
        aggregate_metrics={},
        trials=[
            TrialResult(id="task-a__0", task_id="task-a", status="failed", error={"type": "RewardFileNotFoundError"})
        ],
    )
    with pytest.raises(ValueError, match="RewardFileNotFoundError"):
        await EvolutionaryStrategy._record_baseline_validation(
            ctx=ctx, baseline=baseline, results={baseline.label: unmeasurable}
        )
    assert "validation" not in (await ctx.candidates())[0].rewards, "a refused baseline must not be recorded"

    measured = EvaluationResult(
        id=f"{baseline.label}-validation",
        aggregate_metrics={"reward": 0.4},
        trials=[TrialResult(id="task-a__0", task_id="task-a", status="completed")],
    )
    await EvolutionaryStrategy._record_baseline_validation(
        ctx=ctx, baseline=baseline, results={baseline.label: measured}
    )
    assert (await ctx.candidates())[0].rewards["validation"].metrics == {"reward": 0.4}
