# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared doubles for the runner, the context, and anything a strategy touches.

Before the runner existed every test that wanted to drive the loop had to assemble a
backend, an evaluator and a bag of ``deps`` by hand. These three build the same things
once: an in-memory backend that records what it was asked to persist, an evaluator that
returns a fixed result, and a context wired from both.

``conftest.py`` re-exports these as fixtures; import the classes directly when a test
needs to build more than one.
"""

import pathlib
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from experimenter.entities import (
    Candidate,
    Dataset,
    EvaluationResult,
    ExperimentRun,
    MetricTarget,
    Proposal,
    ResourceRef,
    RewardRecord,
    TrialResult,
)
from experimenter.experimenter.components.evaluator.base import Evaluator, EvaluatorConfig
from experimenter.experimenter.components.repository import AgentSource
from experimenter.experimenter.context import ExperimentContext
from experimenter.experimenter.experimenter_backend import ExperimenterBackend
from experimenter.experimenter.reporting import RunReporter
from experimenter.experimenter.result import ExperimenterResult


class RecordedEvaluation(dict):
    """One ``persist_evaluation`` call, as keyword arguments."""


class FakeBackend(ExperimenterBackend):
    """In-memory backend that keeps everything it was asked to persist.

    Candidates are keyed by their immutable ``(run_id, label)`` identity.
    """

    def __init__(self) -> None:
        super().__init__(None)
        self.candidates: dict[tuple[str, str], Candidate] = {}
        self.runs: list[ExperimentRun] = []
        self.evaluations: list[RecordedEvaluation] = []
        self.results: list[ExperimenterResult] = []
        self.agent_code_calls: list[tuple[str | Path, Path]] = []

    async def create_run(self, *, run: ExperimentRun) -> ExperimentRun:
        self.runs.append(run)
        return run

    async def update_run(self, *, run: ExperimentRun) -> ExperimentRun:
        return run

    async def create_candidate(self, *, run_id: str, candidate: Candidate) -> Candidate:
        if candidate.run_id != run_id:
            raise ValueError("candidate run does not match requested run")
        key = (run_id, candidate.label)
        if key in self.candidates:
            raise ValueError(f"candidate {candidate.label!r} already exists")
        self.candidates[key] = candidate
        return candidate

    async def update_candidate(self, *, run_id: str, candidate: Candidate) -> Candidate:
        if candidate.run_id != run_id:
            raise ValueError("candidate identity does not match requested run")
        key = (run_id, candidate.label)
        if key not in self.candidates:
            raise FileNotFoundError(f"Candidate record does not exist: {candidate.label!r}")
        self.candidates[key] = candidate
        return candidate

    async def get_candidate(self, *, run_id: str, candidate_label: str) -> Candidate:
        return self.candidates[(run_id, candidate_label)]

    @property
    def by_label(self) -> dict[str, Candidate]:
        """Stored candidates keyed by display handle, for readable assertions."""
        return {c.label: c for c in self.candidates.values()}

    async def list_candidates(self, *, run_id: str, include_discarded: bool = False) -> list[Candidate]:
        return [c for c in self.candidates.values() if c.run_id == run_id and (include_discarded or not c.discarded)]

    async def persist_result(self, *, result: ExperimenterResult) -> None:
        self.results.append(result)

    async def persist_evaluation(self, *, result: EvaluationResult, candidate: Candidate, split: str) -> None:
        self.evaluations.append(RecordedEvaluation(result=result, candidate=candidate, split=split))

    async def get_evaluation_name(self, *, candidate: Candidate, split: str) -> str:
        return f"exp-{candidate.label}-{split}"

    async def get_agent_code(
        self, *, agent: str | Path, dest: Path, clone_depth: int | None = None
    ) -> AgentSource | None:
        self.agent_code_calls.append((agent, dest))
        dest.mkdir(parents=True, exist_ok=True)
        return None

    async def get_ethos(self, *, ethos: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(f"# Ethos from {ethos}\n")
        return dest


class FakeEvaluator(Evaluator):
    """Returns a fixed reward and records the options each run was given."""

    evaluator_type = "harbor"

    def __init__(self, *, reward: float = 0.5, options: EvaluatorConfig | None = None) -> None:
        super().__init__(options or EvaluatorConfig(), None)
        self.reward = reward
        self.runs: list[dict[str, object]] = []

    async def _run(self, agent: Path, dataset: Dataset, options: EvaluatorConfig) -> Sequence[TrialResult]:
        self.runs.append({"agent": agent, "dataset": dataset, "options": options})
        return [
            TrialResult(id=f"{agent.name}-{task.id}", task_id=task.id, status="completed")
            for task in dataset.list_tasks()
        ]

    async def aggregate_results(self, results: Sequence[TrialResult]) -> dict[str, float | int]:
        return {"reward": self.reward}


#: Artifacts must exist -- ``candidate_dir`` refuses a record whose resource has gone,
#: because resolving it to the shared root is what let a stale record copy every
#: candidate's code out as its own. Doubles therefore materialise a real directory.
_ARTIFACT_ROOT = pathlib.Path(tempfile.mkdtemp(prefix="experimenter-doubles-"))


def make_candidate(
    *,
    label: str = "agent-0",
    run_id: str = "run-1",
    generation: int = 0,
    description: str | None = None,
    ancestor: str | None = None,
    optimization_type: str | None = None,
    artifact: str | None = None,
    rewards: Mapping[str, RewardRecord] | None = None,
    killed_generation: int | None = None,
) -> Candidate:
    """A Candidate with a synthetic artifact, for tests that only care about metadata.

    Every real Candidate is created by ``ctx.commit_candidate()`` from a finished
    artifact; a test that is not exercising that path still needs one, so this supplies
    a plausible directory URI and derives the projections the same way the context does.
    """
    text = description if description is not None else ("baseline" if ancestor is None else f"change in {label}")
    # Every candidate has an origin, including the baseline: its Proposal asks for the
    # agent under test to be imported unchanged, and `ancestor is None` is what makes it
    # the baseline.
    proposal = Proposal(
        ancestor=ancestor,
        description=text,
        kind="code-change" if ancestor is not None else "import",
        payload={"optimization_type": optimization_type} if optimization_type else {},
    )
    candidate = Candidate(
        label=label,
        run_id=run_id,
        generation=generation,
        ancestor=ancestor,
        generated_from=proposal,
        description=text,
        artifact=ResourceRef(uri=artifact or _default_artifact(run_id, label)),
        rewards=dict(rewards or {}),
        killed_generation=killed_generation,
    )
    return candidate


def _default_artifact(run_id: str, label: str) -> str:
    """A real, empty directory standing in for a built candidate."""
    path = _ARTIFACT_ROOT / run_id / "eval-and-optimize" / "agents" / label
    path.mkdir(parents=True, exist_ok=True)
    return path.as_uri()


def make_context(
    *,
    root: Path,
    backend: ExperimenterBackend | None = None,
    evaluator: Evaluator | None = None,
    datasets: Mapping[str, Dataset] | None = None,
    run: ExperimentRun | None = None,
    resuming: bool = False,
    reporter: RunReporter | None = None,
    objective_metrics: list[MetricTarget] | None = None,
    regression_metrics: list[MetricTarget] | None = None,
) -> ExperimentContext:
    """Build a context over *root*, defaulting every collaborator to a double."""
    run = run or ExperimentRun(id="run-1", strategy="evolutionary", agent="agent-under-test")
    agent_dir = root / "eval-and-optimize" / "source-agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    return ExperimentContext(
        backend=backend or FakeBackend(),
        run=run,
        root=root,
        agent_dir=agent_dir,
        datasets=datasets or {"train": Dataset(id="train"), "validation": Dataset(id="validation")},
        evaluator=evaluator or FakeEvaluator(),
        resuming=resuming,
        reporter=reporter,
        objective_metrics=objective_metrics,
        regression_metrics=regression_metrics,
    )


def seed_reward(candidate: Candidate, channel: str, record: RewardRecord) -> None:
    """Put a measurement on a candidate for a fixture, without persisting it.

    Production writes go through ``ctx.record_reward``; this exists so a test can build
    a candidate that is already scored without standing up a store.
    """
    dict.__setitem__(candidate.rewards, channel, record)
