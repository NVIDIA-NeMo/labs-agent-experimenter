# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast  # noqa: D100, F401
import os  # noqa: F401
import re  # noqa: F401
from collections import Counter, defaultdict  # noqa: F401
from pathlib import Path

from nooa import hidden

from experimenter.entities import MetricResult, Task, TrialResult

from .rationale import Rationale
from .trace_explorer import SearchResult, SessionData, SessionSummary, TraceExplorer, TurnInfo

# Trace data models and local inspection helpers are useful during diagnosis. Cache,
# storage, model setup, and CodeAct construction are host implementation details.
with hidden:
    import hashlib
    import logging
    from typing import Any, Literal
    from urllib.parse import unquote, urlparse

    from nooa import Agent, CodeActStrategy, Context, strategy
    from nooa.agentdoc import doc, spec
    from nooa.agents import TokenBudgetSummarizer
    from nooa.config import CodeActConfig
    from nooa.config.summarizer_config import TokenBudgetConfig
    from nooa.skill_registry import SkillRegistry
    from nooa.tools import Match, ShellResult, TodoManager
    from pydantic import BaseModel, Field

    from experimenter.entities import Candidate, local_path_from_uri
    from experimenter.experimenter.components import cache
    from experimenter.experimenter.components.evaluator.base import (
        TaskDependencyContext,
        empty_dependency_context,
    )
    from experimenter.experimenter.components.tools import GuardedShellTools
    from experimenter.experimenter.seam import TraceLoader
    from experimenter.model_clients import get_component_model

    from .task_shell import TaskShellTools
    from .util import active_skills_prompt, load_framework_skills


@hidden
class TraceAnalyzerConfig(BaseModel):
    """Configuration for TraceAnalyzer tuning parameters."""

    max_summary_tokens: int = Field(
        default=80_000,
        description="Max tokens the token-budget summarizer may use.",
    )


with hidden:
    logger = logging.getLogger(__name__)


@hidden
def _trace_cache_key(trace_uri: str) -> str:
    parsed = urlparse(trace_uri)
    if parsed.scheme == "file" and parsed.netloc in ("", "localhost"):
        return cache.trace_hash(Path(unquote(parsed.path)).expanduser())
    if parsed.scheme == "":
        return cache.trace_hash(Path(trace_uri).expanduser())
    digest = hashlib.sha256(trace_uri.encode()).hexdigest()
    return f"trace-uri-{digest}"


class TraceOverview(BaseModel):
    """High-level structural overview of a trace execution."""

    outcome: Literal["SUCCESS", "FAILURE"] | None
    status: str = Field(..., description="The status of the trial.")
    number_of_sessions: int = Field(..., description="The number of sessions in the trace.")
    total_turns: int = Field(..., description="The total number of turns in the trace.")
    errors_present: bool = Field(..., description="Whether errors are present in the trace.")
    metrics: dict[str, MetricResult] = Field(..., description="The metrics of the trace.")


class DecisionPoint(BaseModel):
    """The trace-backed decision that directly caused an objective failure."""

    span_index: int = Field(..., description="The span index of the decision point.")
    observation: str = Field(
        ..., description="The concrete command, calculation, predicate, or conclusion at this span."
    )
    mistake: str = Field(..., description="The exact incorrect rule, aggregation, or assumption in that decision.")


class StepAnalysis(BaseModel):
    """Trajectory summary and key decision points from trace analysis."""

    trajectory_summary: str = Field(
        ..., description="A concise summary of the trajectory analysis. Do not use ambiguous or vague language."
    )
    decision_points: list[DecisionPoint] = Field(..., description="The decision points from the trajectory analysis.")


class Diagnostic(BaseModel):
    """A concise, self-contained explanation of why one agent trial failed."""

    trace_reference: str | None = Field(default=None, description="Reference to the trace used for this diagnosis.")
    outcome: Literal["SUCCESS", "FAILURE"] = Field(..., description="Whether the trial met its objective.")
    task_context: str = Field(
        default="",
        description="One or two plain-language sentences stating the requested result, relevant data, and correctness rule.",
    )
    summary: str = Field(
        ...,
        description="Two or three sentences giving the actual result, expected result, and the direct behavior that caused the mismatch.",
    )
    failure_point: DecisionPoint | None = Field(
        default=None,
        description="The decisive pass-blocking decision, not an earlier exploratory or documentation step; null only when unavailable.",
    )
    root_cause: str = Field(
        ...,
        description=(
            "A two-to-four-sentence, evidence-backed explanation of why this agent made the failure-point error."
            "State the relevant observed context, reasoning, procedure, or tool behavior without forcing "
            "a category label. Do not speculate or add separate root causes."
        ),
    )


@hidden
def _outcome_from_eval_passed(eval_passed: bool | None) -> Literal["SUCCESS", "FAILURE"] | None:
    if eval_passed is None:
        return None
    return "SUCCESS" if eval_passed else "FAILURE"


@hidden
class TraceAnalyzer(Agent):
    """Perform deep trace analysis for a single task.

    Spawned by TraceRootCauseAnalyzer.run in parallel — one instance per task.
    Never call this sequentially; always use asyncio.gather.

    When using TraceExplorer return types, prefer attribute access. If you
    encounter a type whose fields aren't in your system prompt, call
    ``doc(TheType)`` before assuming attribute names — don't guess.

    """

    task_shell: TaskShellTools

    def __init__(
        self,
        experiment_dir: Path,
        config: TraceAnalyzerConfig | None = None,
        framework_skills_dirs: list[Path] | None = None,
        **kwargs: Any,
    ):
        """Initialize the trace analyzer for the given experiment directory.

        Args:
            experiment_dir: Absolute path to the experiment root.
            config: Tuning parameters; defaults to ``TraceAnalyzerConfig()`` if ``None``.
            framework_skills_dirs: Optional list of directories containing framework skills to load.
            **kwargs: Forwarded to ``Agent.__init__``.

        """
        super().__init__(llm=kwargs.pop("llm", None) or get_component_model("trace_analyzer"), **kwargs)
        self._config = config or TraceAnalyzerConfig()
        self._experiment_dir = experiment_dir
        self.shell = GuardedShellTools(cwd=experiment_dir)
        self.todos = TodoManager()
        self.context["file_match"] = Context(doc(Match), prefix=True)
        self.context["shell_tools"] = Context(doc(GuardedShellTools, TaskShellTools, ShellResult), prefix=True)
        self.context["trace_documentation"] = Context(
            doc(
                TraceExplorer,
                SessionSummary,
                TurnInfo,
                SessionData,
                SearchResult,
                inline_depth=2,
            ),
            prefix=True,
        )
        self.skills: SkillRegistry = SkillRegistry(self)
        spec(type(self), "skills", hidden=True)
        load_framework_skills(self.skills, framework_skills_dirs or [])
        skills_prompt = active_skills_prompt(self.skills)
        self.context["skills"] = Context(skills_prompt, prefix=True) if skills_prompt is not None else None
        TokenBudgetSummarizer.install(
            self,
            config=TokenBudgetConfig(max_tokens=self._config.max_summary_tokens),
        )

    @hidden
    async def get_overview(self, trace: TraceExplorer, trial: TrialResult) -> TraceOverview:
        """Return a high-level structural overview of the trace.

        Args:
            trace: The loaded trace to inspect.
            trial: Trial result whose status, error, and metrics are attached
                to the overview without assuming evaluator-specific semantics.

        Returns:
            TraceOverview: outcome, number of sessions, total turns, and whether
            runtime errors are present.

        """
        overview_data = await trace.get_overview_data()  # type: ignore[misc] (nooa lacks py.typed marker, so pyright ignores its type annotations)

        if not overview_data:
            return TraceOverview(
                outcome="FAILURE",
                status=trial.status,
                number_of_sessions=0,
                total_turns=0,
                errors_present=trial.error is not None,
                metrics=trial.metrics,
            )

        stats = overview_data.stats
        return TraceOverview(
            outcome=_outcome_from_eval_passed(stats.eval_passed),
            status=trial.status,
            number_of_sessions=stats.session_count,
            total_turns=stats.turn_count,
            errors_present=stats.runtime_errors > 0 or trial.error is not None,
            metrics=trial.metrics,
        )

    @hidden
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=40, cell_timeout=3600.0)))
    async def analyze_trajectory(
        self,
        trace: TraceExplorer,
        trial: TrialResult,
        task: Task,
        overview: TraceOverview,
        rationale: Rationale,
        agent_path: Path,
        selection_reason: str = "",
        objective_metrics: list[dict[str, Any]] | None = None,
        regression_metrics: list[dict[str, Any]] | None = None,
    ) -> StepAnalysis:
        """Trace the agent's path and find where it went wrong.

        Args:
            trace: The loaded trace to inspect from the trial result.
            task: The input task to analyze.
            trial: The output trial result to analyze of the input task.
            overview (TraceOverview): result from get_overview
            rationale (Rationale): reference solution; may have empty steps
            selection_reason: Why the trial was selected for in-depth analysis.
            objective_metrics: Evaluator metric dimensions the optimization run
                aims to improve.
            regression_metrics: Evaluator metric dimensions that must not worsen.
            agent_path: Local path to the agent root.

        Returns:
            StepAnalysis: result with trajectory_summary and decision_points.

        Use overview for context on the trace structure.
        If rationale has steps, use it as compass: where did the agent's reasoning diverge?
        If rationale has no steps, no reference solution is available. Continue
        analysis using the task, trace, metric contract, and inspected source;
        skip reference comparison. Do not require or fabricate a reference
        solution, or infer that the task is unsolvable because the reference is
        missing. State any limits on what the available evidence establishes.
        Before reaching a
        source-level conclusion, inspect ``agent_path`` using ``self.shell.run``
        and read relevant source with ``self.shell.read``. For Experimenter,
        ``agent_path`` comes from ``candidate.artifact.uri``. Inspect source,
        instructions, skills, or configuration. Weave only concrete,
        causal source evidence into the trajectory summary or decision points:
        for example, an instruction that omitted a verification step, code that
        hard-codes a predicate, or a skill that supplies a contradictory procedure.
        Do not infer a source-level cause merely because the trace failed. Never
        claim that no agent files were available unless the directory listing or a
        required file read actually failed; report that concrete failure instead.
        Use ``selection_reason`` to focus on the evidence that motivated this
        analysis. Interpret the trace and ``trial.metrics`` against
        ``objective_metrics`` (dimensions to improve) and ``regression_metrics``
        (dimensions to preserve). Do not invent scalar formulas, weights, or
        thresholds for evaluator-defined metrics.
        Frame decision points around the objective metric shortfall. A regression
        metric may identify a guardrail risk, but is not by itself the failure this
        optimization round is trying to diagnose.

        ``trace`` is already the loaded ``TraceExplorer``. Use its async methods
        directly and always ``await`` them. Do not reopen its resource reference,
        pass a ``file://`` URI to ``self.shell``, or treat that URI as a local path.

        Use ``await self.task_shell.run(...)`` for in-task commands. Its disposable
        runtime starts lazily and persists across calls. ``self.shell`` is local
        to the Experimenter and is only for candidate source and traces. Starting
        a task shell is expensive and time-consuming, so reuse this shell for the
        complete inspection; do not close and recreate it while following the same
        evidence chain. Its owner closes it once the analysis is complete.

        1. Use ``task.inputs``, ``task.resources``, and ``task.metric_specs`` for
           task-side context. Do not assume Harbor paths or hidden verifier/oracle
           resources exist.
        2. Use ``trial.outputs``, ``trial.resources``, ``trial.metrics``,
           ``trial.error``, and ``trial.metadata`` for run-side evidence.
        3. Read ResourceRef descriptions and metadata first; load referenced files
           only when needed.
        4. Review what each trace method/tool call returned.
        5. Search for errors, bad decisions, missed verifier signals, and missing side effects.
        6. Sample turns at beginning, middle, and end for long sessions.
        7. For every problematic span, ask WHY given what the agent knew at that point.
           Inspect the model input/context at the decisive span when needed to distinguish
           missing information from information that was available but not followed.

        Return analysis text and 1-5 key decision point span indices.
        """  # noqa: D413
        ...

    @hidden
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=30, cell_timeout=3600.0)))
    async def diagnose(
        self,
        trace: TraceExplorer,
        analysis: StepAnalysis,
        agent_path: Path,
        objective_metrics: list[dict[str, Any]] | None = None,
        regression_metrics: list[dict[str, Any]] | None = None,
    ) -> Diagnostic:
        """Determine the primary root cause and produce a Diagnostic.

        Args:
            trace (TraceExplorer): the loaded trace to inspect from the trial result.
            analysis (StepAnalysis): result from analyze_trajectory
            agent_path: Local path to the analyzed agent's source.
            objective_metrics: Evaluator metric dimensions the optimization run
                aims to improve.
            regression_metrics: Evaluator metric dimensions that must not worsen.

        Returns:
            Diagnostic: result with outcome, summary, failure_point, and root_cause.

        Produce a detailed but not verbose, self-contained handoff with exactly these contents:

        - ``task_context``: one or two sentences stating the requested result,
          relevant data, and the rule for obtaining it.
        - ``summary``: two or three sentences stating actual versus expected
          result, then the direct incorrect behavior.
        - ``failure_point``: the *decisive pass-blocking* span. Its observation
          must name the observed command, predicate, calculation, or conclusion
          and its important values; its mistake must name the precise semantic
          mismatch and the correct rule.
        - ``root_cause``: two to four sentences explaining *why this agent made
          the failure-point error*. Leverage trace evidence and the actual agent
          source code to explain why the agent made the error.
          Did it lack context? Did it have the information but not use it?
          Is a tool coded incorrectly?

        Inspect ``agent_path`` before making any claim about source availability
        or a source-level cause. If the inspected source has no causal evidence,
        say so plainly; do not say that no source files were available unless a
        concrete listing or read failure establishes that fact.

        Prefer the narrowest demonstrated defect. The failure point answers *what went wrong*; the root
        cause answers *why this agent made that error*. Do not merely restate the failure point as the root cause.
        For example, if the trace shows the agent saw the relevant rule yet used a contradictory
        predicate or computation, explain that it did not follow or apply the available
        information; do not falsely describe it as missing context. Preserve that causal
        distinction exactly: a missing validation, exhaustive check, safeguard, helper, or
        procedure is a possible repair, not the root cause, unless the trace demonstrates
        that the relevant rule was unavailable and that specific omission caused the error.

        Negative example: "The agent did not validate empty-list behavior across all
        predicate dimensions." This restates a missing check and loses the evidence that
        the governing rule was already available.

        Positive example: "The empty-list applicability rule in `manual.md` was present in
        the agent's context, but the agent did not apply it when constructing the MCC
        predicate." This states why the incorrect predicate was produced.

        Preserve the exact semantics from the task or rationale. Do not replace
        a specific operation with a near-synonym: for example, distinguish
        per-transaction truncation to cents from rounding to cents, and state
        whether an operation occurs per transaction or after aggregation.

        Return a complete Diagnostic with outcome, summary, failure_point, and root_cause.
        Use the metric contract to distinguish objective shortfalls from regression
        risks. The root cause must explain an objective metric's underperformance;
        describe regression effects only as constraints. Do not invent scalar
        formulas, weights, or thresholds.
        """  # noqa: D413
        ...

    @hidden
    async def run(
        self,
        trial: TrialResult,
        task: Task,
        source: Candidate | Path,
        load_trace: TraceLoader,
        agent_id: str | None = None,
        dependency_context: TaskDependencyContext = empty_dependency_context,
        rationale: Rationale | None = None,
        selection_reason: str = "",
        objective_metrics: list[dict[str, Any]] | None = None,
        regression_metrics: list[dict[str, Any]] | None = None,
    ) -> Diagnostic:
        """Run the full trace analysis pipeline for one agent trial.

        Args:
            trial: The trial to analyze.
            task: The task to analyze.
            source: Experimenter Candidate or standalone Eval Author source path.
            agent_id: Optional human-readable agent identity for cache inspection.
            rationale: Optional reference solution produced by Rationalizer; used as
                a compass for trajectory analysis. Pass ``None`` to skip comparison.
            selection_reason: Why the analyzer selected this trial for inspection.
            objective_metrics: Evaluator metric dimensions the optimization run
                aims to improve.
            regression_metrics: Evaluator metric dimensions that must not worsen.
            load_trace: Resolves a trace reference to a TraceExplorer, wherever the
                local trace is stored. Supplied by the context.

        Returns:
            Diagnostic: outcome, summary, failure point span index, and root cause.

        """
        candidate = source if isinstance(source, Candidate) else None
        agent_path = (
            local_path_from_uri(source.artifact.uri, context="Candidate artifact")
            if isinstance(source, Candidate)
            else source
        )
        if candidate is not None:
            agent_id = candidate.label

        if not trial.trace:
            return Diagnostic(
                outcome="FAILURE",
                summary=f"Trial {trial.id} has no trace reference.",
                failure_point=None,
                root_cause=(
                    "Trace data was not provided by the evaluator, so trajectory-level root cause analysis could not run."
                ),
            )

        try:
            trace = await load_trace(trial.trace)
        except Exception as exc:
            logger.warning("Skipping unloadable trace %s for trial %s: %s", trial.trace.uri, trial.id, exc)
            return Diagnostic(
                trace_reference=trial.trace.uri,
                outcome="FAILURE",
                summary=f"Trace could not be loaded: {type(exc).__name__}: {exc}",
                failure_point=None,
                root_cause=(
                    "Trace data could not be loaded before analysis. Inspect the trial trace ResourceRef, evaluator "
                    "local trace artifact and any trial error metadata."
                ),
            )

        metric_contract_key = (
            f"{_trace_cache_key(trial.trace.uri)}:selection-reason:{selection_reason}:"
            f"objective-metrics:{objective_metrics or []}:regression-metrics:{regression_metrics or []}"
        )
        key = cache.trace_uri_hash(
            metric_contract_key,
            display_name=f"{agent_id or agent_path.name}-{trial.id}",
        )

        cached = cache.load(self._experiment_dir, key, Diagnostic)
        if cached is not None:
            return cached.model_copy(update={"trace_reference": trial.trace.uri})

        rationale = rationale or Rationale(task_name=task.id, steps=[])

        self.task_shell = await TaskShellTools.create(
            task=task,
            dependency_context=dependency_context,
            candidate=agent_path,
        )
        try:
            overview = await self.get_overview(trace, trial)
            analysis = await self.analyze_trajectory(
                trace=trace,
                trial=trial,
                task=task,
                overview=overview,
                rationale=rationale,
                selection_reason=selection_reason,
                objective_metrics=objective_metrics,
                regression_metrics=regression_metrics,
                agent_path=agent_path,
            )
            diagnostic = await self.diagnose(
                trace=trace,
                analysis=analysis,
                agent_path=agent_path,
                objective_metrics=objective_metrics,
                regression_metrics=regression_metrics,
            )
            diagnostic = diagnostic.model_copy(update={"trace_reference": trial.trace.uri})
            cache.store(self._experiment_dir, key, diagnostic)
        except BaseException:
            try:
                await self.task_shell.close()
            except BaseException:
                pass
            raise
        await self.task_shell.close()
        return diagnostic
