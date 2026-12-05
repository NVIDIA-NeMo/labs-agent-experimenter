# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The candidate contract: fork → build → commit, and what commit refuses.

A Candidate exists only once its artifact does, so nothing durable can point at partial
work. These cover the ways that could be violated — committing a missing artifact,
committing one outside the run's candidate root, letting the derived projections drift
from the Proposal they came from, and updating a Candidate into existence without ever
having built one.
"""

import json
import logging
import shutil
from contextlib import nullcontext
from pathlib import Path

import pytest
from doubles import FakeBackend, make_candidate, make_context

from experimenter.entities import (
    Candidate,
    Dataset,
    Proposal,
    ResourceRef,
    RewardRecord,
    Task,
    TrialResult,
)
from experimenter.experimenter.components.models import EvolutionTree
from experimenter.experimenter.context import ExperimentContext


def _proposal(ancestor: str | None = "agent-0") -> Proposal:
    return Proposal(
        ancestor=ancestor,
        description="add a retrieval step before the planner",
        kind="code-change",
        payload={"optimization_type": "add_method", "task_ids": ["task-1"], "root_cause": "no retrieval step"},
    )


async def _import_baseline(ctx: ExperimentContext, description: str = "baseline") -> Candidate:
    """Build the baseline the way a strategy does: an import Proposal through its Builder."""
    from experimenter.experimenter.components.importer import ImportBuilder, import_proposal

    return await ImportBuilder().build(ctx, import_proposal(description))


@pytest.mark.asyncio
async def test_importing_the_baseline_copies_the_agent_under_test(tmp_path: Path) -> None:
    ctx = make_context(root=tmp_path)
    (ctx.agent_dir / "main.py").write_text("print('hello')\n")

    baseline = await _import_baseline(ctx)

    assert baseline.label == "agent-0", "the first fork takes the first free handle; nothing names it"
    assert baseline.is_baseline
    assert baseline.generated_from.kind == "import"
    assert (ctx.candidate_dir(baseline) / "main.py").read_text() == "print('hello')\n"


@pytest.mark.asyncio
async def test_a_baseline_import_carries_no_owners_scaffolding(tmp_path: Path) -> None:
    """The ignore set is composed from three owners, so no one list can strip too much."""
    ctx = make_context(root=tmp_path)
    (ctx.agent_dir / "main.py").write_text("keep me\n")
    for name in ("__pycache__", ".venv", "dataset", "eval-and-optimize", "my-traces"):
        (ctx.agent_dir / name).mkdir()

    imported = ctx.candidate_dir(await _import_baseline(ctx))

    assert (imported / "main.py").exists()
    for name in ("__pycache__", ".venv", "dataset", "eval-and-optimize", "my-traces"):
        assert not (imported / name).exists(), name


@pytest.mark.asyncio
async def test_forking_a_proposal_branches_from_its_ancestors_artifact(tmp_path: Path) -> None:
    """The ancestor is resolved through its stored artifact, not by treating its id as a path."""
    ctx = make_context(root=tmp_path, backend=FakeBackend())
    baseline = await _import_baseline(ctx)
    (ctx.candidate_dir(baseline) / "main.py").write_text("ancestor code\n")

    fork = await ctx.fork(_proposal(ancestor=baseline.label))

    assert fork.workdir.name == "agent-1"
    assert (fork.workdir / "main.py").read_text() == "ancestor code\n"


@pytest.mark.asyncio
async def test_a_fork_reports_the_upstream_it_was_taken_from(tmp_path: Path) -> None:
    """A Builder cannot diff its finished work without a pristine parent to diff against.

    Once it starts editing, the copy in its workdir is no longer the parent — and
    architecture.md is excluded from the seeding entirely, so the upstream directory is
    the only place it can be read.
    """
    ctx = make_context(root=tmp_path, backend=FakeBackend())
    baseline = await _import_baseline(ctx)

    from_parent = await ctx.fork(_proposal(ancestor=baseline.label))
    from_scratch = await ctx.fork(_proposal(ancestor=None))

    assert from_parent.upstream == ctx.candidate_dir(baseline)
    assert from_scratch.upstream is None, "forked from the agent under test, which is not a candidate"


@pytest.mark.asyncio
async def test_committing_derives_lineage_and_description_from_the_proposal(tmp_path: Path) -> None:
    ctx = make_context(root=tmp_path)
    baseline = await _import_baseline(ctx)
    # The ancestor is the baseline's run-scoped agent-N id.
    proposal = _proposal(ancestor=baseline.label)
    fork = await ctx.fork(proposal)

    candidate = await ctx.commit_candidate(proposal=proposal, artifact=fork.workdir, generation=1)

    assert candidate.ancestor == baseline.label
    assert candidate.ancestor == baseline.label
    assert candidate.description == proposal.description
    assert candidate.generated_from == proposal
    assert candidate.generation == 1
    assert candidate.artifact.uri == fork.workdir.resolve().as_uri()
    assert not candidate.is_baseline


@pytest.mark.asyncio
async def test_committing_a_missing_artifact_is_refused(tmp_path: Path) -> None:
    ctx = make_context(root=tmp_path)

    with pytest.raises(ValueError, match="does not exist"):
        await ctx.commit_candidate(
            proposal=_proposal(ancestor=None),
            artifact=tmp_path / "eval-and-optimize" / "agents" / "never-written",
        )


@pytest.mark.asyncio
async def test_an_artifact_outside_the_candidate_root_is_refused(tmp_path: Path) -> None:
    """The runner must be able to archive and publish every candidate without help."""
    ctx = make_context(root=tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    with pytest.raises(ValueError, match="must live under"):
        await ctx.commit_candidate(proposal=_proposal(ancestor=None), artifact=elsewhere)


@pytest.mark.asyncio
async def test_a_candidate_cannot_be_updated_into_existence(tmp_path: Path) -> None:
    """``commit_candidate`` and ``import_baseline`` are the only ways one is born.

    A create-or-update verb would happily persist a record whose artifact had never been
    validated, which is exactly what "nothing durable points at partial work" forbids.
    """
    ctx = make_context(root=tmp_path)
    # A record assembled by hand has not passed through commit_candidate.
    never_committed = make_candidate(label="agent-7", ancestor=None)

    with pytest.raises(FileNotFoundError, match="record does not exist"):
        await ctx.update_candidate(never_committed, killed_generation=3)


@pytest.mark.asyncio
async def test_same_handle_is_allowed_in_different_runs() -> None:
    backend = FakeBackend()
    first = make_candidate(run_id="run-1", label="agent-0")
    second = make_candidate(run_id="run-2", label="agent-0")

    await backend.create_candidate(run_id="run-1", candidate=first)
    await backend.create_candidate(run_id="run-2", candidate=second)

    assert await backend.get_candidate(run_id="run-1", candidate_label="agent-0") is first
    assert await backend.get_candidate(run_id="run-2", candidate_label="agent-0") is second


@pytest.mark.asyncio
async def test_updating_a_committed_candidate_persists_the_change(tmp_path: Path) -> None:
    """Through the on-disk backend deliberately.

    The in-memory double stores the very object the context hands back, so ``setattr``
    alone would satisfy this and deleting the backend write would leave it green.
    """
    from experimenter.experimenter.experimenter_backend import LocalExperimenterBackend

    ctx = make_context(root=tmp_path, backend=LocalExperimenterBackend(path=tmp_path))
    baseline = await _import_baseline(ctx)

    await ctx.update_candidate(baseline, killed_generation=2)

    reread = json.loads((tmp_path / "eval-and-optimize" / "candidates" / f"{baseline.label}.json").read_text())
    assert reread["killed_generation"] == 2


def test_a_candidate_whose_projections_drift_from_its_origin_is_invalid() -> None:
    proposal = _proposal()

    with pytest.raises(ValueError, match="disagrees with its Proposal"):
        Candidate(
            label="agent-1",
            run_id="run-1",
            ancestor="somewhere-else",
            generated_from=proposal,
            description=proposal.description,
            artifact=ResourceRef(uri="file:///tmp/agent-1"),
        )


def test_the_baseline_is_the_one_without_an_ancestor() -> None:
    assert make_candidate(label="agent-0").is_baseline
    assert not make_candidate(label="agent-1", ancestor="agent-0").is_baseline


@pytest.mark.asyncio
async def test_candidates_are_listed_from_the_store_not_from_a_directory_walk(tmp_path: Path) -> None:
    """A strategy that does not produce one directory per candidate can still list them."""
    from experimenter.experimenter.experimenter_backend import LocalExperimenterBackend

    backend = LocalExperimenterBackend(path=tmp_path)
    ctx = make_context(root=tmp_path, backend=backend)
    committed = await _import_baseline(ctx)

    listed = await ctx.candidates()

    assert [c.label for c in listed] == [committed.label]
    assert (tmp_path / "eval-and-optimize" / "candidates" / f"{committed.label}.json").is_file()
    # Metadata never lands inside the artifact it describes.
    assert not (ctx.candidate_dir(committed) / "metadata.json").exists()


@pytest.mark.asyncio
async def test_a_fork_does_not_inherit_the_ancestors_architecture_doc(tmp_path: Path) -> None:
    """The Builder is told its directory holds the ancestor's source and nothing else.

    `architecture.md` describes the ancestor, not the candidate. Inheriting it makes that
    statement false at the moment the Builder reads it, and hands a code-writing agent a
    description that no longer matches what it is about to change. The CodeEditBuilder re-seeds it
    from ``Fork.upstream`` afterwards, to edit in place against the finished source.
    """
    ctx = make_context(root=tmp_path, backend=FakeBackend())
    baseline = await _import_baseline(ctx)
    ancestor_dir = ctx.candidate_dir(baseline)
    (ancestor_dir / "main.py").write_text("print('ancestor')\n")
    (ancestor_dir / "architecture.md").write_text("# describes agent-0\n")

    fork = await ctx.fork(_proposal(ancestor=baseline.label))

    assert (fork.workdir / "main.py").read_text() == "print('ancestor')\n"
    assert not (fork.workdir / "architecture.md").exists()
    assert fork.upstream is not None
    assert (fork.upstream / "architecture.md").exists(), "still reachable through the fork's upstream"


@pytest.mark.asyncio
async def test_a_record_whose_artifact_is_gone_is_refused_not_guessed(tmp_path: Path) -> None:
    """Resolving it to the parent yields the shared candidate root.

    Callers copy out of and push whatever that returns, so a stale record would take
    every other candidate's code with it.
    """
    ctx = make_context(root=tmp_path)
    baseline = await _import_baseline(ctx)
    shutil.rmtree(ctx.candidate_dir(baseline))

    with pytest.raises(ValueError, match="has no artifact at"):
        ctx.candidate_dir(baseline)


@pytest.mark.asyncio
async def test_a_discarded_candidate_is_hidden_but_kept(tmp_path: Path) -> None:
    """Rolling back a round is the only thing that discards, and that work is redone.

    Keeping both halves is what stops `_reserve` handing out a label a discarded record
    still claims, and leaves a wrong rollback recoverable.
    """
    ctx = make_context(root=tmp_path, backend=FakeBackend())
    baseline = await _import_baseline(ctx)
    artifact = ctx.candidate_dir(baseline)

    await ctx.discard_candidate(baseline)

    assert await ctx.candidates() == [], "nothing may evaluate, rank or publish it"
    assert artifact.exists(), "the artifact survives, so its directory name stays taken"
    (kept,) = await ctx.candidates(include_discarded=True)
    assert kept.discarded is True


@pytest.mark.asyncio
async def test_every_ancestorless_proposal_gets_its_own_directory(tmp_path: Path) -> None:
    """Only the baseline owns the baseline handle.

    A strategy that builds from the agent under test rather than from a parent — the HPO
    case — emits many ancestor-less proposals; sharing one directory would have them
    overwrite each other and the baseline while still reporting distinct rewards.
    """
    ctx = make_context(root=tmp_path)
    baseline_dir = ctx.candidate_dir(await _import_baseline(ctx))

    first = await ctx.fork(_proposal(ancestor=None))
    second = await ctx.fork(_proposal(ancestor=None))

    assert first.workdir != second.workdir
    assert first.workdir != baseline_dir
    assert second.workdir != baseline_dir


@pytest.mark.asyncio
async def test_concurrent_forks_never_share_a_directory(tmp_path: Path) -> None:
    """Builds run under ``asyncio.gather``, so several forks are in flight at once.

    ``_reserve`` picks ``max(existing) + 1`` by listing the directory, which is only safe
    because nothing awaits between choosing the name and creating it — two candidates
    sharing a directory would overwrite each other's source while still reporting
    separate rewards.
    """
    import asyncio

    ctx = make_context(root=tmp_path, backend=FakeBackend())
    baseline = await _import_baseline(ctx)
    proposals = [_proposal(ancestor=baseline.label) for _ in range(8)]

    forks = await asyncio.gather(*(ctx.fork(p) for p in proposals))

    workdirs = [fork.workdir for fork in forks]
    assert len(set(workdirs)) == len(workdirs), f"reservations collided: {sorted(p.name for p in workdirs)}"
    assert ctx.candidate_dir(baseline) not in workdirs


@pytest.mark.asyncio
async def test_a_cancelled_build_unwinds_the_round_rather_than_being_dropped(tmp_path: Path) -> None:
    """Cancellation is not a build failure, and the difference is invisible to `Exception`.

    `asyncio.gather(..., return_exceptions=True)` hands back `CancelledError` as a *value*.
    It derives from `BaseException`, so a filter written as `isinstance(outcome, Exception)`
    lets a cancelled build through: the round carries on with a partial population and
    ranks candidates that were never built. This covered `_build_candidates` before the
    Builder refactor moved it; without it the guard can be dropped and nothing fails.
    """
    import asyncio

    from experimenter.config import EvolutionaryOptimizerConfig
    from experimenter.experimenter.strategies.evolutionary import EvolutionaryStrategy

    class _CancellingBuilder:
        accepts = frozenset({"code-change"})

        async def build(self, ctx: object, proposal: Proposal, *, generation: int) -> None:
            raise asyncio.CancelledError

    optimizer = object.__new__(EvolutionaryStrategy)
    optimizer.working_dir = tmp_path
    optimizer._framework_skills_dirs = []
    optimizer._models = None
    optimizer._new_builder = lambda **_: _CancellingBuilder()  # type: ignore[method-assign]

    ctx = make_context(root=tmp_path, backend=FakeBackend())
    config = EvolutionaryOptimizerConfig()

    with pytest.raises(asyncio.CancelledError):
        await optimizer._build_candidates(
            ctx=ctx,
            dataset=ctx.datasets["validation"],
            proposals=[_proposal(ancestor=None)],
            generation=1,
            config=config,
            evolution_tree=EvolutionTree(),
        )


@pytest.mark.asyncio
async def test_a_failed_build_is_persisted_as_rejection_feedback(tmp_path: Path) -> None:
    from experimenter.config import EvolutionaryOptimizerConfig
    from experimenter.experimenter.strategies.evolutionary import EvolutionaryStrategy

    class _RejectingBuilder:
        accepts = frozenset({"code-change"})

        async def build(self, ctx: object, proposal: Proposal, *, generation: int) -> None:
            raise RuntimeError("Runtime check failed: task-111: NonZeroAgentExitCodeError")

    optimizer = object.__new__(EvolutionaryStrategy)
    optimizer.working_dir = tmp_path
    optimizer._framework_skills_dirs = []
    optimizer._models = None
    optimizer._new_builder = lambda **_: _RejectingBuilder()  # type: ignore[method-assign]
    ctx = make_context(root=tmp_path, backend=FakeBackend())

    evolution_tree = EvolutionTree.from_candidates([make_candidate(label="agent-0")])
    built = await optimizer._build_candidates(
        ctx=ctx,
        dataset=ctx.datasets["validation"],
        proposals=[_proposal(ancestor="agent-0")],
        generation=5,
        config=EvolutionaryOptimizerConfig(),
        evolution_tree=evolution_tree,
    )

    assert built == []
    assert [rejection.description for rejection in evolution_tree.nodes["agent-0"].rejection_feedback] == [
        "add a retrieval step before the planner"
    ]
    records = json.loads((tmp_path / "eval-and-optimize" / "rejections" / "round-5.json").read_text(encoding="utf-8"))
    assert records == [
        {
            "generation": 5,
            "description": "add a retrieval step before the planner",
            "error_type": "RuntimeError",
            "reason": "Runtime check failed: task-111: NonZeroAgentExitCodeError",
            "ancestor": "agent-0",
        }
    ]


@pytest.mark.asyncio
async def test_a_nested_architecture_doc_is_the_agents_own_and_survives(tmp_path: Path) -> None:
    """Only the one beside the agent is ours to strip.

    `architecture.md` is generated *about* the agent and sits at its root, and the fork
    leaves it out so its absence tells the Proposer it has no model of this candidate.
    An agent whose own source ships `docs/architecture.md` is a different file entirely —
    stripping it at every depth silently deletes the user's documentation from every
    candidate, and from the winner copied back over their workspace.
    """
    ctx = make_context(root=tmp_path, backend=FakeBackend())
    (ctx.agent_dir / "architecture.md").write_text("# generated about the agent\n")
    (ctx.agent_dir / "docs").mkdir()
    (ctx.agent_dir / "docs" / "architecture.md").write_text("# the agent's own docs\n")

    imported = ctx.candidate_dir(await _import_baseline(ctx))

    assert not (imported / "architecture.md").exists(), "the generated one is ours to leave out"
    assert (imported / "docs" / "architecture.md").read_text() == "# the agent's own docs\n"


@pytest.mark.asyncio
async def test_the_store_itself_hides_discarded_candidates(tmp_path: Path) -> None:
    """Through the real backend, not the double.

    The filter lives in `list_candidates` rather than at each call site precisely so a
    consumer cannot forget it — which means the check has to go through the backend that
    ships, or it only proves the double agrees with itself.
    """
    from experimenter.experimenter.experimenter_backend import LocalExperimenterBackend

    ctx = make_context(root=tmp_path, backend=LocalExperimenterBackend(path=tmp_path))
    baseline = await _import_baseline(ctx)
    await ctx.discard_candidate(baseline)

    assert await ctx.candidates() == []
    assert [c.label for c in await ctx.candidates(include_discarded=True)] == [baseline.label]
    # The record is still on disk, marked — not removed.
    stored = json.loads((tmp_path / "eval-and-optimize" / "candidates" / f"{baseline.label}.json").read_text())
    assert stored["discarded"] is True


def test_a_candidate_keeps_its_composite_identity_through_serialization() -> None:
    candidate = make_candidate(label="agent-1", ancestor="agent-0")

    for restored in (
        Candidate.model_validate(candidate.model_dump()),
        Candidate.model_validate_json(candidate.model_dump_json()),
        candidate.slim(),
    ):
        assert (restored.run_id, restored.label) == (candidate.run_id, candidate.label)
        assert "id" not in restored.model_dump()


@pytest.mark.asyncio
async def test_a_slim_copy_cannot_be_persisted(tmp_path: Path) -> None:
    """`slim()` empties trials so a candidate can go into an LLM prompt. Persisting one
    writes that loss back for every channel at once, and trajectory scoring — which reads
    validation traces — then reports 0.0 for a candidate that has them. Refused instead.
    """
    ctx = make_context(root=tmp_path, backend=FakeBackend())
    candidate = await _import_baseline(ctx)
    measured = RewardRecord(
        metrics={"reward": 0.5}, trials=[TrialResult(id="t1", task_id="task-a", status="completed")]
    )
    await ctx.record_reward(candidate, channel="validation", result=measured)

    with pytest.raises(ValueError, match="slim"):
        await ctx.record_reward(candidate.slim(), channel="train", result=RewardRecord(metrics={"reward": 1.0}))

    assert (await ctx.candidates())[0].rewards["validation"].trials


@pytest.mark.asyncio
async def test_a_builder_documents_the_candidates_it_builds(tmp_path: Path) -> None:
    """`describe` is a Builder verb so a subclass can replace it. The CodeEditBuilder called
    `create_architecture_doc` directly, which honoured an override for the baseline and
    bypassed it for every candidate built after.
    """
    from experimenter.experimenter.components.coder import CodeEditBuilder

    described: list[Path] = []
    optimization_calls: list[tuple[object, ...]] = []

    class QuietEditor(CodeEditBuilder):
        """Create and modify agent source code as part of the optimization loop."""

        async def describe(self, artifact: Path) -> None:
            described.append(artifact)

        async def apply_change(self, *args: object, **kwargs: object) -> None:
            return None

        async def wire_up_change(self, *args: object, **kwargs: object) -> None:
            return None

        async def verify_change(self, *args: object, **kwargs: object) -> None:
            del kwargs
            optimization_calls.append(args)

    ctx = make_context(
        root=tmp_path,
        backend=FakeBackend(),
        datasets={
            "train": Dataset(id="train", tasks=[Task(id="task-1")]),
            "validation": Dataset(id="validation"),
        },
    )
    baseline = await _import_baseline(ctx)
    proposal = Proposal(
        ancestor=baseline.label,
        description="a change",
        kind="code-change",
        payload={"root_cause": "none", "optimization_type": "edit_config", "task_ids": []},
    )

    builder = QuietEditor(workspace=tmp_path, evaluator=ctx.outcome_evaluator, dataset=ctx.datasets["train"])
    candidate = await builder.build(ctx, proposal, generation=1)

    assert described == [ctx.candidate_dir(candidate)]
    assert len(optimization_calls) == 1
    assert builder.shell._workspace_root == ctx.candidate_dir(candidate)
    assert builder.remote_shell._closed is True


@pytest.mark.asyncio
async def test_verify_change_warns_before_promoting_after_bounded_repair_passes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from experimenter.experimenter.components.coder import CodeEditBuilder, CodeEditBuilderConfig
    from experimenter.experimenter.components.proposer import CodeChange

    passes: list[tuple[int, bool]] = []

    class AlwaysRepairingEditor(CodeEditBuilder):
        async def _refine_subproblem_with_scripts(
            self,
            *args: object,
            validation_pass: int,
            can_repair: bool,
            **kwargs: object,
        ) -> bool:
            del args, kwargs
            passes.append((validation_pass, can_repair))
            return False

    builder = AlwaysRepairingEditor(workspace=tmp_path, config=CodeEditBuilderConfig(max_fix_attempts=2))
    with caplog.at_level(logging.WARNING):
        await builder.verify_change(
            tmp_path,
            "validate one change",
            CodeChange(root_cause="missing behavior", optimization_type="edit_method", task_ids=["task-1"]),
            [Task(id="task-1"), Task(id="task-2")],
        )

    assert passes == [(1, True), (2, True), (3, False)]
    assert "full candidate evaluation will determine acceptance" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("budget", "initial_failures", "validations", "expected_repairs", "expected_validations", "rejected"),
    [
        pytest.param(2, 0, [(True, 0)], 0, 1, False, id="clean-candidate-is-promoted"),
        pytest.param(2, 2, [(True, 0)], 2, 1, False, id="quality-repairs-preserve-validation-budget"),
        pytest.param(2, 0, [(False, 1), (True, 0)], 1, 2, False, id="quality-repair-does-not-skip-validation"),
        pytest.param(2, 0, [(False, 0), (False, 0), (True, 2)], 2, 3, False, id="final-success-gets-quality-repairs"),
        pytest.param(
            2, 0, [(False, 0), (False, 0), (False, 2)], 2, 3, False, id="final-inconclusive-pass-gets-repairs"
        ),
        pytest.param(
            2, 1, [(True, 1), (True, 0)], 2, 2, False, id="quality-repairs-are-shared-across-validation-passes"
        ),
        pytest.param(2, 3, [], 2, 0, True, id="persistent-quality-failure-blocks-promotion"),
        pytest.param(
            2, 0, [(False, 1), (False, 1), (True, 1)], 2, 3, True, id="later-failures-cannot-reset-repair-budget"
        ),
        pytest.param(0, 1, [], 0, 0, True, id="zero-budget-blocks-initial-failure"),
        pytest.param(0, 0, [(True, 1)], 0, 1, True, id="zero-budget-blocks-final-failure"),
        pytest.param(0, 0, [(False, 0)], 0, 1, False, id="zero-budget-preserves-inconclusive-promotion"),
    ],
)
async def test_verify_change_keeps_quality_repairs_separate(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    budget: int,
    initial_failures: int,
    validations: list[tuple[bool, int]],
    expected_repairs: int,
    expected_validations: int,
    rejected: bool,
) -> None:
    """A failed quality gate gets bounded repairs without consuming task validation."""
    from experimenter.experimenter.components.coder import CodeEditBuilder, CodeEditBuilderConfig
    from experimenter.experimenter.components.proposer import CodeChange

    failures = initial_failures
    validation_results = iter(validations)
    validation_calls: list[tuple[int, bool]] = []
    repair_calls: list[tuple[int, bool]] = []

    class ScriptedEditor(CodeEditBuilder):
        async def _check_candidate_quality(self, workdir: Path, original_sources: dict[str, bytes]) -> str | None:
            return "candidate tests failed" if failures else None

        async def _refine_subproblem_with_scripts(
            self,
            *args: object,
            validation_pass: int,
            can_repair: bool,
            quality_feedback: str | None = None,
            **kwargs: object,
        ) -> bool:
            nonlocal failures
            if quality_feedback is not None:
                assert quality_feedback == "candidate tests failed"
                repair_calls.append((validation_pass, can_repair))
                failures -= 1
                # A quality-only repair cannot establish task-level readiness.
                return True
            validation_calls.append((validation_pass, can_repair))
            ready, failures = next(validation_results)
            return ready

    builder = ScriptedEditor(workspace=tmp_path, config=CodeEditBuilderConfig(max_fix_attempts=budget))
    expected_error = pytest.raises(RuntimeError, match="mandatory code-quality checks") if rejected else nullcontext()
    with expected_error, caplog.at_level(logging.WARNING):
        await builder.verify_change(
            tmp_path,
            "validate one change",
            CodeChange(root_cause="missing behavior", optimization_type="edit_method", task_ids=["task-1"]),
            [Task(id="task-1")],
        )

    assert len(repair_calls) == expected_repairs
    assert all(can_repair for _, can_repair in repair_calls)
    assert validation_calls == [(index + 1, index < budget) for index in range(expected_validations)]
    if not rejected:
        assert failures == 0
        ready, failures_before_repair = validations[expected_validations - 1]
        inconclusive = not ready or failures_before_repair > 0
        assert ("full candidate evaluation will determine acceptance" in caplog.text) == inconclusive
