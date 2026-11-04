# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The runner's own contract: prepare inputs, run one strategy, persist and publish."""

import json
from pathlib import Path
from typing import ClassVar, cast

import pytest
from doubles import FakeBackend, FakeEvaluator, make_candidate

from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import (
    Candidate,
    Dataset,
    DatasetRef,
    ExperimentRun,
    MetricTarget,
    RewardRecord,
)
from experimenter.experimenter import runner as runner_module
from experimenter.experimenter.context import ExperimentContext
from experimenter.experimenter.experimenter_backend import LocalExperimenterBackend
from experimenter.experimenter.roles import Strategy
from experimenter.experimenter.runner import ExperimentRunner


class RecordingStrategy:
    """Keeps the context it was handed, then returns (or raises) what it was told to."""

    name: ClassVar[str] = "recording"
    supports_resume: ClassVar[bool] = True

    def __init__(self, winner: Candidate | None = None, error: Exception | None = None) -> None:
        self.winner = winner
        self.error = error
        self.ctx: ExperimentContext | None = None

    async def run(self, ctx: ExperimentContext) -> Candidate | None:
        self.ctx = ctx
        if self.error is not None:
            raise self.error
        if self.winner is not None:
            await ctx.update_candidate(self.winner)
        return self.winner


class NonResumableStrategy(RecordingStrategy):
    supports_resume: ClassVar[bool] = False


def _stub_factories(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace evaluator/dataset construction, which would otherwise need Harbor."""
    monkeypatch.setattr(
        runner_module,
        "EvaluatorFactory",
        lambda: type("F", (), {"build_evaluator": staticmethod(lambda *a, **k: FakeEvaluator())})(),
    )
    monkeypatch.setattr(
        runner_module,
        "DatasetFactory",
        lambda: type(
            "F",
            (),
            {
                "build_dataset": staticmethod(lambda _type, ref, **_options: Dataset(id=ref.uri)),
            },
        )(),
    )


def _make_runner(
    tmp_path: Path,
    *,
    strategy: RecordingStrategy,
    monkeypatch: pytest.MonkeyPatch,
    backend: FakeBackend | None = None,
    config: EvolutionaryOptimizerConfig | None = None,
) -> tuple[ExperimentRunner, FakeBackend]:
    backend = backend or FakeBackend()
    if strategy.winner is not None:
        backend.candidates[(strategy.winner.run_id, strategy.winner.label)] = strategy.winner
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir(exist_ok=True)
    _stub_factories(monkeypatch)
    monkeypatch.setattr(runner_module, "uuid4", lambda: "run-1")
    return (
        ExperimentRunner(
            backend=backend,
            strategy=cast(Strategy, strategy),
            config=config or EvolutionaryOptimizerConfig(),
            root=tmp_path / "experiment",
            agent=agent_dir,
            train_dataset=DatasetRef(uri="train"),
            validation_dataset=DatasetRef(uri="validation"),
        ),
        backend,
    )


@pytest.mark.asyncio
async def test_runner_uses_remote_harbor_with_configured_settings(monkeypatch, tmp_path) -> None:
    settings = {"bridge_url": "http://bridge:8080", "allowed_hosts": ["inference.example"]}
    runner, _ = _make_runner(
        tmp_path,
        strategy=RecordingStrategy(),
        monkeypatch=monkeypatch,
        config=EvolutionaryOptimizerConfig(outcome_evaluator_config=settings),
    )
    evaluator_calls = []
    dataset_calls = []

    class EvaluatorFactory:
        def build_evaluator(self, kind, options, **kwargs):
            evaluator_calls.append((kind, options))
            return FakeEvaluator()

    class DatasetFactory:
        def build_dataset(self, kind, ref, **kwargs):
            dataset_calls.append((kind, ref.uri))
            return Dataset(id=ref.uri)

    monkeypatch.setattr(runner_module, "EvaluatorFactory", EvaluatorFactory)
    monkeypatch.setattr(runner_module, "DatasetFactory", DatasetFactory)

    await runner.run()

    assert evaluator_calls == [("remote-harbor", settings)]
    assert dataset_calls == [("remote-harbor", "train"), ("remote-harbor", "validation")]


@pytest.mark.asyncio
async def test_strategy_failure_marks_the_run_failed(monkeypatch, tmp_path) -> None:
    strategy = RecordingStrategy(error=ValueError("baseline failed"))
    runner, _ = _make_runner(tmp_path, strategy=strategy, monkeypatch=monkeypatch)

    with pytest.raises(ValueError, match="baseline failed"):
        await runner.run()

    assert strategy.ctx is not None
    assert strategy.ctx._run.status == "failed"


@pytest.mark.asyncio
async def test_a_completed_run_persists_its_result_and_winner(monkeypatch, tmp_path) -> None:
    winner = make_candidate(
        run_id="run-1",
        label="agent-1",
        ancestor="agent-0",
        generation=1,
        description="add a tool",
        rewards={"validation": RewardRecord(metrics={"reward": 0.75})},
    )
    (tmp_path / "experiment" / "eval-and-optimize" / "agents" / "agent-1").mkdir(parents=True)
    runner, backend = _make_runner(tmp_path, strategy=RecordingStrategy(winner=winner), monkeypatch=monkeypatch)

    result = await runner.run()

    assert result.winner is winner
    assert "winner=agent-1" in result.summary
    assert backend.results == [result]
    # Default runs retain the winner locally without source-control publication.
    # run.json names the winner by label, because every artifact path is built from
    # the label -- 'agents/agent-1', 'results/agent-1-validation'. Writing the id here
    # yields a reference that resolves to nothing, and an empty lookup downstream reads
    # as "the winner has no results" rather than as a broken reference.
    assert backend.runs[-1].winner_agent == "agent-1"


@pytest.mark.asyncio
async def test_the_winner_is_copied_out_without_any_owners_scaffolding(monkeypatch, tmp_path) -> None:
    winner_dir = tmp_path / "experiment" / "eval-and-optimize" / "agents" / "agent-1"
    winner_dir.mkdir(parents=True)
    winner = make_candidate(
        run_id="run-1",
        label="agent-1",
        ancestor="agent-0",
        generation=1,
        description="add a tool",
        artifact=winner_dir.as_uri(),
    )
    (winner_dir / "main.py").write_text("print('hello')\n")
    (winner_dir / "architecture.md").write_text("# arch")  # the strategy's
    (winner_dir / "dind_environment.py").write_text("# harness")  # the evaluator's
    (winner_dir / "metadata.json").write_text("{}")  # a third-party strategy's real output
    runner, _ = _make_runner(tmp_path, strategy=RecordingStrategy(winner=winner), monkeypatch=monkeypatch)

    await runner.run()

    root = tmp_path / "experiment"
    assert (root / "main.py").read_text() == "print('hello')\n"
    for scaffolding in ("architecture.md", "dind_environment.py"):
        assert not (root / scaffolding).exists(), scaffolding
    # Candidate metadata lives in its own store, so this name is not the host's
    # to strip — a strategy that writes one has produced real output.
    assert (root / "metadata.json").exists()


@pytest.mark.asyncio
async def test_a_run_with_no_winner_still_completes(monkeypatch, tmp_path) -> None:
    runner, backend = _make_runner(tmp_path, strategy=RecordingStrategy(winner=None), monkeypatch=monkeypatch)

    result = await runner.run()

    assert result.winner is None
    assert "winner=none" in result.summary
    assert backend.results == [result]


@pytest.mark.asyncio
async def test_a_missing_strategy_report_falls_back_to_the_compact_summary(monkeypatch, tmp_path) -> None:
    runner, _ = _make_runner(tmp_path, strategy=RecordingStrategy(winner=None), monkeypatch=monkeypatch)

    await runner.run()

    report = (tmp_path / "experiment" / "eval-and-optimize" / "OPTIMIZATION.md").read_text()
    assert "Compact Run Summary" in report
    assert "Optimization complete" in report


@pytest.mark.asyncio
async def test_an_existing_report_is_left_alone(monkeypatch, tmp_path) -> None:
    eo = tmp_path / "experiment" / "eval-and-optimize"
    eo.mkdir(parents=True)
    (eo / "OPTIMIZATION.md").write_text("# The strategy's own report\n")
    runner, _ = _make_runner(tmp_path, strategy=RecordingStrategy(winner=None), monkeypatch=monkeypatch)

    await runner.run()

    assert (eo / "OPTIMIZATION.md").read_text() == "# The strategy's own report\n"


@pytest.mark.asyncio
async def test_resume_refuses_loudly_for_a_strategy_that_cannot(monkeypatch, tmp_path) -> None:
    """These runs cost hours, so a silent restart is the expensive failure."""
    eo = tmp_path / "experiment" / "eval-and-optimize"
    eo.mkdir(parents=True)
    (eo / "run.json").write_text(
        json.dumps({"id": "run-existing", "strategy": "recording", "agent": "a", "status": "running"})
    )
    runner, _ = _make_runner(tmp_path, strategy=NonResumableStrategy(), monkeypatch=monkeypatch)

    with pytest.raises(ValueError, match="does not support resume"):
        await runner.run()


@pytest.mark.asyncio
async def test_resume_reopens_the_existing_run_rather_than_creating_one(monkeypatch, tmp_path) -> None:
    eo = tmp_path / "experiment" / "eval-and-optimize"
    eo.mkdir(parents=True)
    (eo / "run.json").write_text(
        json.dumps({"id": "run-existing", "strategy": "recording", "agent": "a", "status": "failed"})
    )
    strategy = RecordingStrategy()
    runner, backend = _make_runner(tmp_path, strategy=strategy, monkeypatch=monkeypatch)

    await runner.run()

    assert strategy.ctx is not None
    assert strategy.ctx.run_id == "run-existing"
    assert strategy.ctx.resuming is True
    assert backend.runs == []  # nothing was created


@pytest.mark.asyncio
async def test_a_failed_run_is_visible_on_disk(monkeypatch, tmp_path) -> None:
    """The local backend writes run.json, so a failed run survives the process."""
    _stub_factories(monkeypatch)
    monkeypatch.setattr(runner_module, "uuid4", lambda: "run-1")
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    runner = ExperimentRunner(
        backend=LocalExperimenterBackend(path=tmp_path / "experiment"),
        strategy=cast(Strategy, RecordingStrategy(error=ValueError("baseline failed"))),
        config=EvolutionaryOptimizerConfig(),
        root=tmp_path / "experiment",
        agent=agent_dir,
        train_dataset=DatasetRef(uri="train"),
        validation_dataset=DatasetRef(uri="validation"),
    )

    with pytest.raises(ValueError, match="baseline failed"):
        await runner.run()

    saved = json.loads((tmp_path / "experiment" / "eval-and-optimize" / "run.json").read_text(encoding="utf-8"))
    assert saved["status"] == "failed"


def _async(fn):
    async def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


def test_a_run_requires_agent_source(tmp_path) -> None:
    with pytest.raises(ValueError, match="Agent source is required"):
        ExperimentRunner(
            backend=FakeBackend(),
            strategy=cast(Strategy, RecordingStrategy()),
            config=EvolutionaryOptimizerConfig(),
            root=tmp_path,
            agent=None,
            train_dataset=DatasetRef(uri="train"),
            validation_dataset=DatasetRef(uri="validation"),
        )


def test_the_run_entity_carries_a_progress_counter_not_a_round_count() -> None:
    """Not every strategy has rounds, so the entity counts units and names the unit."""
    run = ExperimentRun(id="run-1", strategy="evolutionary", agent="a")
    assert (run.progress_completed, run.progress_total, run.progress_unit) == (0, None, "step")


@pytest.mark.asyncio
async def test_the_run_record_never_carries_the_credential(monkeypatch, tmp_path) -> None:
    """It is written to run.json on disk and mirrored to the platform."""
    monkeypatch.setenv("EXPERIMENTER_API_BASE", "https://example.test/v1")
    monkeypatch.setenv("EXPERIMENTER_API_KEY", "super-secret-key")
    for tier in ("SMART", "MID", "FAST"):
        monkeypatch.setenv(f"EXPERIMENTER_MODELS_{tier}", "vendor/m")

    strategy = RecordingStrategy()
    runner, _ = _make_runner(tmp_path, strategy=strategy, monkeypatch=monkeypatch)
    await runner.run()

    assert strategy.ctx is not None
    assert "super-secret-key" not in json.dumps(strategy.ctx._run.config_snapshot)


@pytest.mark.asyncio
async def test_the_strategy_receives_the_runs_metric_contract(monkeypatch, tmp_path) -> None:
    """A strategy reads the run's objectives off the context it was handed.

    Reading them from a module-level getter instead would make a run report metrics other
    than the ones it optimized, and `config_snapshot` would record the config's while the
    loop used something else.
    """
    objectives = [MetricTarget(name="pass_rate", direction="maximize")]
    guardrails = [MetricTarget(name="latency", direction="minimize")]
    strategy = RecordingStrategy()
    runner, _ = _make_runner(
        tmp_path,
        strategy=strategy,
        monkeypatch=monkeypatch,
        config=EvolutionaryOptimizerConfig(objective_function=objectives, regression_metrics=guardrails),
    )

    await runner.run()

    assert strategy.ctx is not None
    assert strategy.ctx.objective_metrics == objectives, "the strategy was handed different objectives"
    assert strategy.ctx.regression_metrics == guardrails


@pytest.mark.asyncio
async def test_the_winner_copy_out_never_overwrites_the_runs_own_layout(monkeypatch, tmp_path) -> None:
    """A winner artifact containing `eval-and-optimize` must not delete the run.

    `fork` strips the run layout on the way in, but `commit_candidate` accepts any
    artifact under the candidate root, so a strategy that builds without forking -- the
    documented extension point -- can commit one that carries it. The copy-out `rmtree`s
    each destination first, so without this the run deletes its own records while
    finalizing, and there is nothing left to resume.
    """
    artifact = tmp_path / "artifact" / "agent-1"
    (artifact / "eval-and-optimize").mkdir(parents=True)
    # the winner carries a directory named like the run's own
    (artifact / "eval-and-optimize" / "planted.txt").write_text("from the candidate", encoding="utf-8")
    (artifact / "agent.py").write_text("real source", encoding="utf-8")
    winner = make_candidate(
        run_id="run-1",
        label="agent-1",
        ancestor="agent-0",
        generation=1,
        description="x",
        artifact=artifact.as_uri(),
    )

    runner, _ = _make_runner(tmp_path, strategy=RecordingStrategy(winner=winner), monkeypatch=monkeypatch)

    await runner.run()

    # The run's own directory is left alone; had it been copied, rmtree would have taken
    # the live one with it and this file would be sitting inside the result.
    assert not (tmp_path / "experiment" / "eval-and-optimize" / "planted.txt").exists(), (
        "the winner's eval-and-optimize was copied over the run's own"
    )
    # ...and the rest of the winner still copies, so the guard is not simply skipping.
    assert (tmp_path / "experiment" / "agent.py").read_text(encoding="utf-8") == "real source"


@pytest.mark.parametrize(
    "case",
    [
        "corrupt-run",
        "missing-id",
        "empty-id",
        "orphan",
        "corrupt-candidate",
        "foreign-candidate",
        "completed",
        "strategy-mismatch",
        "nonresumable",
    ],
)
async def test_rejected_run_preserves_all_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    _stub_factories(monkeypatch)
    monkeypatch.setattr(runner_module, "uuid4", lambda: "run-1")
    root = tmp_path / "experiment"
    eo = root / "eval-and-optimize"
    source = eo / "source-agent"
    source.mkdir(parents=True)
    (source / "agent.py").write_text("saved baseline")
    checkpoint = {"id": "existing", "agent": "saved", "strategy": "recording", "status": "failed"}
    if case == "missing-id":
        del checkpoint["id"]
    elif case == "empty-id":
        checkpoint["id"] = ""
    elif case == "completed":
        checkpoint["status"] = "completed"
    elif case == "strategy-mismatch":
        checkpoint["strategy"] = "evolutionary"
    if case != "orphan":
        (eo / "run.json").write_text("{interrupted checkpoint" if case == "corrupt-run" else json.dumps(checkpoint))
    if case in {"orphan", "corrupt-candidate", "foreign-candidate"}:
        records = eo / "candidates"
        records.mkdir()
        candidate = make_candidate(run_id="foreign" if case == "foreign-candidate" else "existing")
        (records / "agent-0.json").write_text("{}" if case == "corrupt-candidate" else candidate.model_dump_json())
    (eo / "OPTIMIZATION.md").write_text("saved report")
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "agent.py").write_text("changed input")

    def snapshot() -> dict[str, bytes | None]:
        return {str(path.relative_to(root)): path.read_bytes() if path.is_file() else None for path in root.rglob("*")}

    before = snapshot()
    strategy = NonResumableStrategy() if case == "nonresumable" else RecordingStrategy()
    runner = ExperimentRunner(
        backend=LocalExperimenterBackend(path=root),
        strategy=cast(Strategy, strategy),
        config=EvolutionaryOptimizerConfig(),
        root=root,
        agent=agent,
        train_dataset=DatasetRef(uri="train"),
        validation_dataset=DatasetRef(uri="validation"),
    )
    with pytest.raises(ValueError):
        await runner.run()
    assert snapshot() == before
    assert strategy.ctx is None


async def test_finalization_writes_complete_run_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class RecordingBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.updates: list[ExperimentRun] = []

        async def update_run(self, *, run: ExperimentRun) -> ExperimentRun:
            self.updates.append(run.model_copy(deep=True))
            return await super().update_run(run=run)

    backend = RecordingBackend()
    runner, _ = _make_runner(tmp_path, strategy=RecordingStrategy(), monkeypatch=monkeypatch, backend=backend)
    result = await runner.run()
    assert len(backend.updates) == 1
    saved = backend.updates[0]
    assert saved.status == "completed"
    assert saved.summary == result.summary
    assert saved.winner_agent is None
    assert saved.progress_completed == result.progress_completed
