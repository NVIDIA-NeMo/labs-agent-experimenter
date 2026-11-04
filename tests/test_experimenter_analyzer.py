# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for TraceRootCauseAnalyzer trace-loading plumbing.

The round-N analysis path silently skips every local trial trace if the
analyzer cannot load one, and a skipped trace is invisible: the round still
produces a diagnosis, just one blind to the trajectory. These tests pin the
plumbing: ``TraceRootCauseAnalyzer`` takes a ``load_trace`` from the context and threads it
into ``TraceAnalyzer.run``.

It takes a loader rather than a platform client so no component signature names a
platform type -- an analyzer shipped by another package reads traces through the
same seam.

``TraceRootCauseAnalyzer`` is built via ``object.__new__`` to skip its LLM-heavy
``__init__``, and the LLM-driven strategy methods (``select_trials``,
``classify_failures``, ``compare_with_peers``) are replaced by callable
*objects* — the agent framework's method guard rejects attaching plain
functions/methods to public attributes, but allows non-function callables.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest
from doubles import make_candidate

from experimenter.entities import MetricTarget, ResourceRef, TrialResult
from experimenter.experimenter.components import analyzer as analyzer_module
from experimenter.experimenter.components import cache
from experimenter.experimenter.components.analyzer import (
    AnalyzerConfig,
    FailureClassification,
    FailureCluster,
    PeerComparison,
    TraceRootCauseAnalyzer,
    TrialSelection,
)
from experimenter.experimenter.components.rationalizer import Rationale
from experimenter.experimenter.components.trace_analyzer import Diagnostic, TraceAnalyzer
from experimenter.experimenter.components.trace_scorer import GoalTreeTrajectoryScorer


@dataclass
class _FakeMetric:
    value: float


@dataclass
class _FakeTrial:
    id: str
    task_id: str
    trace: object
    metrics: dict[str, _FakeMetric]
    status: str = "completed"
    error: object | None = None


@dataclass
class _FakeTask:
    id: str


@dataclass
class _FakeDataset:
    tasks: list[_FakeTask]

    def list_tasks(self) -> list[_FakeTask]:
        return self.tasks


@dataclass
class _FakeEvaluation:
    id: str = "eval-1"
    aggregate_metrics: dict[str, float] = field(default_factory=lambda: {"reward": 1.0})
    trials: list[_FakeTrial] = field(default_factory=list)


class _RecordingTraceAnalyzer:
    """Stand-in for TraceAnalyzer that records the run() call context.

    ``calls`` is a class attribute so subclasses can point it at a per-test list.
    """

    calls: ClassVar[list[dict[str, Any]]] = []

    def __init__(
        self,
        *,
        experiment_dir: Path,
        config: Any,
        framework_skills_dirs: list[Path] | None = None,
        models: Any = None,
    ) -> None:
        self.experiment_dir = experiment_dir
        self.config = config
        self.framework_skills_dirs = framework_skills_dirs or []

    async def run(
        self,
        *,
        trial: Any,
        task: Any,
        source: Any,
        load_trace: Any,
        agent_id: str | None = None,
        rationale: Any = None,
        insight: Any = None,
        selection_reason: str = "",
        objective_metrics: list[dict[str, Any]] | None = None,
        regression_metrics: list[dict[str, Any]] | None = None,
        workspace: Any = None,
    ) -> Diagnostic:
        type(self).calls.append(
            {
                "load_trace": load_trace,
                "agent_id": source.label if hasattr(source, "label") else agent_id,
                "workspace": workspace,
                "source": source,
                "selection_reason": selection_reason,
                "objective_metrics": objective_metrics,
                "regression_metrics": regression_metrics,
                "rationale": rationale,
            }
        )
        return Diagnostic(outcome="SUCCESS", summary="stub", failure_point=None, root_cause="stub")


class _FakeRationalizer:
    def __init__(
        self,
        *,
        workspace: Path,
        config: Any,
        framework_skills_dirs: list[Path] | None = None,
        models: Any = None,
    ) -> None:
        self.workspace = workspace
        self.config = config
        self.framework_skills_dirs = framework_skills_dirs or []

    async def run(self, task: Any, ethos: Any = None) -> Rationale:
        return Rationale(task_name=task.id, steps=[])


# Callable *objects* (not functions) so the framework method guard permits
# assigning them to the analyzer's public strategy attributes.
class _SelectTrials:
    def __init__(self, trials: list[Any]) -> None:
        self._trials = trials

    async def __call__(
        self,
        agent_id: str,
        dataset: Any,
        evaluation: Any,
        objective_metrics: list[dict[str, Any]],
        regression_metrics: list[dict[str, Any]],
    ) -> list[TrialSelection]:
        return [
            TrialSelection(trial_id=trial.id, reason=f"Analyze {trial.id} for this test.") for trial in self._trials
        ]


class _ClassifyFailures:
    async def __call__(
        self,
        agent_id: str,
        diagnoses: Any,
        trials: Any,
        objective_metrics: list[dict[str, Any]],
        regression_metrics: list[dict[str, Any]],
    ) -> FailureClassification:
        return FailureClassification(clusters=[], mechanical=[])


class _CompareWithPeers:
    async def __call__(
        self,
        agent_id: str,
        evaluation: Any,
        diagnoses: Any,
        peer_evaluations: Any = None,
        objective_metrics: list[dict[str, Any]] | None = None,
        regression_metrics: list[dict[str, Any]] | None = None,
    ) -> PeerComparison:
        return PeerComparison(divergent_trials=[], complementary_patterns=[])


class _UnexpectedClassification:
    async def __call__(self, *args: Any, **kwargs: Any) -> FailureClassification:
        raise AssertionError("successful trials must not be classified as failures")


def _a_loader() -> Any:
    """A distinct loader object; identity is what these tests assert on."""

    async def _load(ref: Any) -> Any:  # pragma: no cover - never awaited here
        raise AssertionError("not expected to load in this test")

    return _load


def _make_analyzer(tmp_path: Path, trials: list[Any], *, load_trace: Any = _a_loader()) -> TraceRootCauseAnalyzer:
    """Build an TraceRootCauseAnalyzer without the LLM-heavy __init__ and stub its strategies."""
    analyzer = object.__new__(TraceRootCauseAnalyzer)
    analyzer._workspace_path = tmp_path
    analyzer._load_trace = load_trace
    analyzer._objective_metrics = []
    analyzer._regression_metrics = []
    analyzer._config = AnalyzerConfig()
    analyzer._framework_skills_dirs = []
    # sub-components it builds.
    analyzer.select_trials = _SelectTrials(trials)  # type: ignore[method-assign,assignment]
    analyzer.classify_failures = _ClassifyFailures()  # type: ignore[method-assign,assignment]
    analyzer.compare_with_peers = _CompareWithPeers()  # type: ignore[method-assign,assignment]
    return analyzer


def _install_fakes(monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]) -> None:
    class _TA(_RecordingTraceAnalyzer):
        pass

    _TA.calls = calls
    monkeypatch.setattr(analyzer_module, "TraceAnalyzer", _TA)
    monkeypatch.setattr(analyzer_module, "Rationalizer", _FakeRationalizer)


def _fixtures() -> tuple[_FakeTrial, _FakeDataset, _FakeEvaluation]:
    trial = _FakeTrial(id="trial-1", task_id="task-1", trace=object(), metrics={"reward": _FakeMetric(0.0)})
    dataset = _FakeDataset(tasks=[_FakeTask(id="task-1")])
    return trial, dataset, _FakeEvaluation(trials=[trial])


async def test_run_continues_without_rationale_when_rationalizer_cannot_solve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    _install_fakes(monkeypatch, calls)

    class _UnsuccessfulRationalizer(_FakeRationalizer):
        async def run(self, task: Any, ethos: Any = None) -> Rationale:
            raise ValueError(f"Rationalizer could not solve task {task.id!r}; no rationale created.")

    monkeypatch.setattr(analyzer_module, "Rationalizer", _UnsuccessfulRationalizer)
    trial, dataset, evaluation = _fixtures()
    analyzer = _make_analyzer(tmp_path, [trial])

    result = await analyzer.run(
        candidate=make_candidate(label="agent-0"),
        dataset=cast(Any, dataset),
        evaluation=cast(Any, evaluation),
        round_num=0,
    )

    assert result.agent_id == "agent-0"
    assert len(calls) == 1
    assert calls[0]["rationale"] is None
    assert not list((tmp_path / "eval-and-optimize" / "cache").glob("reference-trajectory-*.json"))


def test_trace_cache_key_uses_trace_uri_namespace() -> None:
    """Trace-analysis cache files must not be named as agent-0nalysis cache files."""
    assert cache.trace_uri_hash("file:///tmp/trace-1.jsonl:objective-metrics:[]").startswith("trace-analysis-")


def test_diagnostic_trace_reference_defaults_to_none_for_cached_entries() -> None:
    """Diagnostic cache records written before trace references remain readable."""
    diagnostic = Diagnostic(outcome="SUCCESS", summary="cached", failure_point=None, root_cause="none")

    assert diagnostic.trace_reference is None


def test_failure_classification_uses_clusters_and_loads_legacy_cache_entries() -> None:
    """The public name matches singleton behavior without invalidating cached analyses."""
    singleton = FailureCluster(root_cause="one", affected_tasks=["task-1"], pattern="one task")
    shared = FailureCluster(root_cause="shared", affected_tasks=["task-2", "task-3"], pattern="two tasks")

    classification = FailureClassification.model_validate(
        {"systematic": [singleton.model_dump(), shared.model_dump()], "mechanical": []}
    )

    assert classification.clusters == [shared, singleton]
    assert classification.model_dump() == {
        "clusters": [shared.model_dump(), singleton.model_dump()],
        "mechanical": [],
    }

    with pytest.raises(ValueError, match="at least 1 item"):
        FailureCluster(root_cause="empty", affected_tasks=[], pattern="invalid")
    with pytest.raises(ValueError, match="must be unique"):
        FailureCluster(root_cause="duplicate", affected_tasks=["task-1", "task-1"], pattern="invalid")


@pytest.mark.asyncio
async def test_trace_analysis_diagnostic_keeps_agent_trial_and_trace_reference(tmp_path: Path) -> None:
    """Agent/trial identify the run; Diagnostic retains the actual trace reference."""

    async def unloadable_trace(_: ResourceRef) -> Any:
        raise ValueError("unavailable")

    analyzer = object.__new__(TraceAnalyzer)
    trial = _FakeTrial(
        id="trial-42",
        task_id="task-1",
        trace=ResourceRef(uri="file:///tmp/trace-abc.jsonl"),
        metrics={},
    )

    diagnostic = await analyzer.run(
        trial=cast(Any, trial),
        task=cast(Any, _FakeTask(id="task-1")),
        source=tmp_path,
        agent_id="release-agent-v2",
        load_trace=unloadable_trace,
    )

    assert diagnostic == Diagnostic(
        trace_reference="file:///tmp/trace-abc.jsonl",
        outcome="FAILURE",
        summary="Trace could not be loaded: ValueError: unavailable",
        failure_point=None,
        root_cause=(
            "Trace data could not be loaded before analysis. Inspect the trial trace ResourceRef, evaluator "
            "local trace artifact and any trial error metadata."
        ),
    )


def test_peer_comparison_respects_minimize_metric_directions(tmp_path: Path) -> None:
    analyzer = _make_analyzer(tmp_path, [])
    focal = _FakeEvaluation(
        trials=[_FakeTrial("focal", "task-1", None, {"quality": _FakeMetric(0.8), "tokens": _FakeMetric(10.0)})]
    )
    peer = _FakeEvaluation(
        trials=[_FakeTrial("peer", "task-1", None, {"quality": _FakeMetric(0.7), "tokens": _FakeMetric(5.0)})]
    )
    directions = analyzer._metric_directions(
        [{"name": "quality", "direction": "maximize"}, {"name": "tokens", "direction": "minimize"}], []
    )

    pairs = analyzer._select_divergent_pairs("focal", cast(Any, focal), cast(Any, {"peer": peer}), directions)
    complementary = analyzer._find_complementary_failures(
        "focal", cast(Any, focal), cast(Any, {"peer": peer}), directions
    )

    assert pairs[0]["winner"] == "peer"
    assert complementary["task-1"]["quality"]["leaders"] == ["focal"]
    assert complementary["task-1"]["tokens"]["leaders"] == ["peer"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_relative_path",
    ["eval-and-optimize/agents/agent-0", "agents/agent-0"],
    ids=["local-layout", "openshell-layout"],
)
async def test_run_threads_the_trace_loader_into_trace_analyzer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent_relative_path: str
) -> None:
    """The platform handles the analyzer was built with reach TraceAnalyzer.run.

    Taken at construction rather than per call, so the ``root-cause-analyzer`` role's
    own signature names no platform types.
    """
    calls: list[dict[str, Any]] = []
    _install_fakes(monkeypatch, calls)
    trial, dataset, evaluation = _fixtures()
    sentinel_loader = _a_loader()
    analyzer = _make_analyzer(tmp_path, [trial], load_trace=sentinel_loader)
    artifact_dir = tmp_path / agent_relative_path
    artifact_dir.mkdir(parents=True)
    candidate = make_candidate(label="agent-0", artifact=artifact_dir.as_uri())

    result = await analyzer.run(
        candidate=candidate,
        dataset=cast(Any, dataset),
        evaluation=cast(Any, evaluation),
        round_num=0,
    )

    assert result.agent_id == "agent-0"
    assert len(calls) == 1
    assert calls[0]["load_trace"] is sentinel_loader
    assert calls[0]["agent_id"] == "agent-0"
    assert calls[0]["source"] is candidate
    assert calls[0]["source"].artifact.uri == artifact_dir.as_uri()
    assert calls[0]["selection_reason"] == "Analyze trial-1 for this test."
    assert calls[0]["objective_metrics"] == []
    assert calls[0]["regression_metrics"] == []


@pytest.mark.parametrize("component", [TraceRootCauseAnalyzer, GoalTreeTrajectoryScorer])
def test_trace_components_require_a_loader(tmp_path: Path, component: type) -> None:
    with pytest.raises(TypeError, match="load_trace"):
        component(workspace=tmp_path)


@pytest.mark.asyncio
async def test_trace_analysis_requires_a_loader(tmp_path: Path) -> None:
    analyzer = object.__new__(TraceAnalyzer)
    trial, _, _ = _fixtures()
    with pytest.raises(TypeError, match="load_trace"):
        await analyzer.run(trial=trial, task=cast(Any, _FakeTask(id="task-1")), source=tmp_path)


@pytest.mark.asyncio
async def test_missing_trace_is_reported_with_a_required_loader(tmp_path: Path) -> None:
    analyzer = object.__new__(TraceAnalyzer)
    trial = TrialResult(id="trial", task_id="task", status="failed", trace=None)
    diagnostic = await analyzer.run(
        trial=trial, task=cast(Any, _FakeTask(id="task")), source=tmp_path, load_trace=_a_loader()
    )
    assert diagnostic.outcome == "FAILURE"
    assert "no trace reference" in diagnostic.summary


@pytest.mark.asyncio
async def test_run_threads_metric_contract_into_trace_analyzer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Trace analysis receives the same objective and regression metrics as selection."""
    calls: list[dict[str, Any]] = []
    _install_fakes(monkeypatch, calls)
    trial, dataset, evaluation = _fixtures()
    objective_metrics = [MetricTarget(name="success_rate", direction="maximize")]
    regression_metrics = [MetricTarget(name="tokens", direction="minimize")]
    analyzer = _make_analyzer(tmp_path, [trial])
    # Objectives arrive at construction, so the role's own signature names no run config.
    analyzer._objective_metrics = objective_metrics
    analyzer._regression_metrics = regression_metrics

    await analyzer.run(
        candidate=make_candidate(label="agent-0"),
        dataset=cast(Any, dataset),
        evaluation=cast(Any, evaluation),
        round_num=0,
    )

    assert calls[0]["objective_metrics"] == [t.model_dump() for t in objective_metrics]
    assert calls[0]["regression_metrics"] == [t.model_dump() for t in regression_metrics]


@pytest.mark.asyncio
async def test_run_threads_numeric_objective_targets_into_trace_analyzer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `target` travels too, so the analyzer can say how far short a run fell."""
    calls: list[dict[str, Any]] = []
    _install_fakes(monkeypatch, calls)
    trial, dataset, evaluation = _fixtures()
    objective_metrics = [MetricTarget(name="reward", direction="maximize", target=1.0)]
    analyzer = _make_analyzer(tmp_path, [trial])
    analyzer._objective_metrics = objective_metrics

    await analyzer.run(
        candidate=make_candidate(label="agent-0"),
        dataset=cast(Any, dataset),
        evaluation=cast(Any, evaluation),
        round_num=0,
    )

    assert calls[0]["objective_metrics"] == [{"name": "reward", "direction": "maximize", "target": 1.0}]


@pytest.mark.asyncio
async def test_trace_analysis_failure_does_not_turn_a_passing_trial_into_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Post-evaluation analysis errors cannot explain or change evaluator rewards."""

    class _FailingTraceAnalyzer(_RecordingTraceAnalyzer):
        async def run(self, **kwargs: Any) -> Diagnostic:
            raise RuntimeError("diagnostic iteration limit")

    monkeypatch.setattr(analyzer_module, "TraceAnalyzer", _FailingTraceAnalyzer)
    monkeypatch.setattr(analyzer_module, "Rationalizer", _FakeRationalizer)
    trial = _FakeTrial(id="trial-pass", task_id="task-pass", trace=object(), metrics={"reward": _FakeMetric(1.0)})
    unselected_failure = _FakeTrial(
        id="trial-fail", task_id="task-fail", trace=object(), metrics={"reward": _FakeMetric(0.0)}
    )
    analyzer = _make_analyzer(tmp_path, [trial])
    analyzer._objective_metrics = [MetricTarget(name="reward", direction="maximize", target=1.0)]
    analyzer.classify_failures = _UnexpectedClassification()  # type: ignore[method-assign,assignment]

    result = await analyzer.run(
        candidate=make_candidate(label="agent-0"),
        dataset=cast(
            Any,
            _FakeDataset(tasks=[_FakeTask(id=trial.task_id), _FakeTask(id=unselected_failure.task_id)]),
        ),
        evaluation=cast(Any, _FakeEvaluation(trials=[trial, unselected_failure])),
        round_num=0,
    )

    diagnostic = result.trial_analyses[0].diagnostic
    assert diagnostic.outcome == "SUCCESS"
    assert diagnostic.root_cause == "analysis_unavailable_after_success"
    assert "does not change the measured trial outcome" in diagnostic.summary
    assert result.failure_classification == FailureClassification(clusters=[], mechanical=[])


@pytest.mark.asyncio
async def test_trace_analysis_failure_remains_a_failure_when_objective_was_not_met(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The success guard must not hide a real failed trial behind analyzer trouble."""

    class _FailingTraceAnalyzer(_RecordingTraceAnalyzer):
        async def run(self, **kwargs: Any) -> Diagnostic:
            raise RuntimeError("diagnostic iteration limit")

    monkeypatch.setattr(analyzer_module, "TraceAnalyzer", _FailingTraceAnalyzer)
    monkeypatch.setattr(analyzer_module, "Rationalizer", _FakeRationalizer)
    trial = _FakeTrial(id="trial-fail", task_id="task-fail", trace=object(), metrics={"reward": _FakeMetric(0.0)})
    analyzer = _make_analyzer(tmp_path, [trial])
    analyzer._objective_metrics = [MetricTarget(name="reward", direction="maximize", target=1.0)]

    result = await analyzer.run(
        candidate=make_candidate(label="agent-0"),
        dataset=cast(Any, _FakeDataset(tasks=[_FakeTask(id=trial.task_id)])),
        evaluation=cast(Any, _FakeEvaluation(aggregate_metrics={"reward": 0.0}, trials=[trial])),
        round_num=0,
    )

    diagnostic = result.trial_analyses[0].diagnostic
    assert diagnostic.outcome == "FAILURE"
    assert diagnostic.root_cause == "analysis_error"
    assert diagnostic.summary == "Trace analysis failed: RuntimeError: diagnostic iteration limit"


@pytest.mark.asyncio
async def test_cached_analysis_is_reused_with_a_required_trace_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run-provided loader instances share the same cached analysis."""
    calls: list[dict[str, Any]] = []
    _install_fakes(monkeypatch, calls)
    trial, dataset, evaluation = _fixtures()

    # Same workspace/tmp_path across both runs, so the on-disk cache persists.
    first_analyzer = _make_analyzer(tmp_path, [trial])
    await first_analyzer.run(
        candidate=make_candidate(label="agent-0"),
        dataset=cast(Any, dataset),
        evaluation=cast(Any, evaluation),
        round_num=0,
    )

    second_analyzer = _make_analyzer(tmp_path, [trial], load_trace=_a_loader())
    await second_analyzer.run(
        candidate=make_candidate(label="agent-0"),
        dataset=cast(Any, dataset),
        evaluation=cast(Any, evaluation),
        round_num=0,
    )

    # Both instances have a loader; its function identity does not invalidate analysis.
    assert len(calls) == 1
    assert callable(calls[0]["load_trace"])


@pytest.mark.asyncio
async def test_empty_evaluation_skips_trial_selection(tmp_path: Path) -> None:
    class UnexpectedSelection(_SelectTrials):
        async def __call__(self, *_args: Any, **_kwargs: Any) -> list[TrialSelection]:
            raise AssertionError("An empty evaluation must not call the trial-selection LLM")

    analyzer = _make_analyzer(tmp_path, [])
    analyzer.select_trials = UnexpectedSelection([])  # type: ignore[method-assign,assignment]

    result = await analyzer.run(
        candidate=make_candidate(label="agent-0"),
        dataset=cast(Any, _FakeDataset(tasks=[])),
        evaluation=cast(Any, _FakeEvaluation()),
    )

    assert result.trial_analyses == []
