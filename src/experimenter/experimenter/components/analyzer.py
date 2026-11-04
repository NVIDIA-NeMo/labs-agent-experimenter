# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast  # noqa: F401
import json  # noqa: F401
import os  # noqa: F401
import re  # noqa: F401
from collections import Counter, defaultdict  # noqa: F401
from pathlib import Path

from nooa import hidden

from experimenter.entities import (
    Dataset,
    EvaluationResult,
    MetricResult,
    Task,
    TrialResult,
)
from experimenter.experimenter.components.trace_analyzer import Diagnostic
from experimenter.experimenter.components.trace_explorer import TraceExplorer  # noqa: F401

# Keep trace-analysis data and general inspection helpers available to CodeAct. Agent
# construction, orchestration, and model/config plumbing are host concerns.
with hidden:
    import asyncio
    import logging
    from typing import Annotated, Any, Literal, Self

    from nooa import Agent, CodeActStrategy, Context, strategy
    from nooa.agentdoc import doc, spec
    from nooa.agents import TokenBudgetSummarizer
    from nooa.config import CodeActConfig
    from nooa.config.summarizer_config import TokenBudgetConfig
    from nooa.tools import Match, TodoManager
    from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

    from experimenter.entities import Candidate, MetricTarget
    from experimenter.experimenter import roles
    from experimenter.experimenter.components.evaluator.base import (
        TaskDependencyContext,
        empty_dependency_context,
    )
    from experimenter.experimenter.components.trace_analyzer import TraceAnalyzer, TraceAnalyzerConfig
    from experimenter.experimenter.seam import TraceLoader
    from experimenter.model_clients import get_component_model

    from . import cache
    from .rationalizer import Rationale, Rationalizer, RationalizerConfig

    logger = logging.getLogger(__name__)


@hidden
class AnalyzerConfig(BaseModel):
    """Configure tuning parameters for TraceRootCauseAnalyzer."""

    max_summary_tokens: int = Field(
        default=80_000,
        description="Max tokens the token-budget summarizer may use.",
    )
    max_trials: int = Field(
        default=5,
        ge=1,
        description="Max number of trials to analyze in depth per agent per round.",
    )
    max_divergent_pairs: int = Field(
        default=3,
        description="Max peer divergence pairs to narrate in the comparison report.",
    )
    rationalizer: RationalizerConfig = Field(
        default_factory=RationalizerConfig,
        description="Config forwarded to each Rationalizer instance spawned during analysis.",
    )
    trace_analyzer: TraceAnalyzerConfig = Field(
        default_factory=TraceAnalyzerConfig,
        description="Config forwarded to each TraceAnalyzer instance spawned during analysis.",
    )


class FailureCluster(BaseModel):
    """An actionable failure mechanism that can affect one or more tasks."""

    root_cause: str = Field(
        min_length=1,
        description=(
            "One precise causal mechanism copied or synthesized only from the affected "
            "`Diagnostic.root_cause` fields, never from the summary or failure point. Preserve the closest "
            "shared causal abstraction supported by every member: the specific mistaken assumption, missing "
            "context use, or absent step. For example, if the documented rule was available to the agent but it did not "
            "apply that rule, retain that instruction-following cause; do not rewrite it as a missing check, "
            "validation, safeguard, or procedure. Keep this atomic and independently falsifiable; do not restate a shared symptom or "
            "choose an implementation or reusable-component boundary here."
        ),
    )
    affected_tasks: list[str] = Field(
        min_length=1,
        description=(
            "Task IDs whose diagnostics support the same causal mechanism under the same task contract, "
            "so that one correction addresses every member. Different objectives, populations, units, "
            "or output contracts require separate clusters. Shared fields, domains, symptoms, or "
            "vocabulary are not clustering evidence."
        ),
    )
    pattern: str = Field(
        min_length=1,
        description="Brief factual explanation of what the listed tasks have in common and how it caused the objective failure.",
    )

    @field_validator("affected_tasks")
    @classmethod
    def require_unique_tasks(cls, task_ids: list[str]) -> list[str]:
        """Reject empty or repeated task identifiers inside one cluster."""
        if any(not task_id for task_id in task_ids):
            raise ValueError("affected task IDs must be non-empty")
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("affected task IDs must be unique")
        return task_ids


class MechanicalError(BaseModel):
    """Represent an infrastructure or tooling failure not attributable to agent logic."""

    task_id: str
    issue_type: Literal["environment", "infrastructure", "evaluation", "tool"]
    description: str


class FailureClassification(BaseModel):
    """A precise grouping of actionable agent failures and non-agent mechanical errors."""

    clusters: list[FailureCluster] = Field(
        validation_alias=AliasChoices("clusters", "systematic"),
        description="Agent-logic failures grouped by a shared causal mechanism.",
    )
    mechanical: list[MechanicalError]

    @model_validator(mode="after")
    def sort_by_priority(self) -> Self:
        """Present clusters supported by the most affected tasks first."""
        self.clusters.sort(key=lambda cluster: len(cluster.affected_tasks), reverse=True)
        return self

    def __repr__(self) -> str:
        """Return markdown-formatted string representation.

        Returns:
            str: Markdown representation of failure classification.

        """
        lines = ["## Failure Classification"]
        lines.append("\n### Failure Clusters")
        for f in self.clusters:
            lines.append(f"- **{f.root_cause}** (tasks: {', '.join(f.affected_tasks)})")
            lines.append(f"  {f.pattern}")
        if not self.clusters:
            lines.append("None identified.")
        lines.append("\n### Mechanical Errors")
        for e in self.mechanical:
            lines.append(f"- [{e.issue_type}] {e.task_id}: {e.description}")
        if not self.mechanical:
            lines.append("None identified.")
        return "\n".join(lines)


class DivergentTrial(BaseModel):
    """Represent a task where one agent outperformed another with divergence analysis."""

    task_id: str
    winner: str
    loser: str
    divergence_point: str
    winner_insight: str
    loser_blind_spot: str
    transferable_lesson: str

    def __repr__(self) -> str:
        """Return markdown-formatted string representation.

        Returns:
            str: Markdown representation of divergent trial.

        """
        return (
            f"#### {self.task_id} — winner: {self.winner}, loser: {self.loser}\n"
            f"Divergence: {self.divergence_point}\n"
            f"Winner insight: {self.winner_insight}\n"
            f"Loser blind spot: {self.loser_blind_spot}\n"
            f"Lesson: {self.transferable_lesson}"
        )


class ComplementaryPattern(BaseModel):
    """Represent a task set where different agents have complementary pass/fail patterns."""

    agents: list[str]
    description: str


class PeerComparison(BaseModel):
    """Represent comparison results between an agent and its peers, including divergences."""

    divergent_trials: list[DivergentTrial]
    complementary_patterns: list[ComplementaryPattern]

    def __repr__(self) -> str:
        """Return markdown-formatted string representation.

        Returns:
            str: Markdown representation of peer comparison.

        """
        lines = ["## Peer Comparison"]
        lines.append("\n### Divergent Trials")
        for t in self.divergent_trials:
            lines.append(repr(t))
        if not self.divergent_trials:
            lines.append("None found.")
        lines.append("\n### Complementary Patterns")
        for p in self.complementary_patterns:
            lines.append(f"- {', '.join(p.agents)}: {p.description}")
        if not self.complementary_patterns:
            lines.append("None identified.")
        return "\n\n".join(lines)


@hidden
class TrialAnalysis(BaseModel):
    """Represent a single trial's trace analysis result paired with its metrics."""

    task_id: str
    trial_id: str
    selection_reason: str
    metrics: dict[str, float]
    diagnostic: Diagnostic

    def __repr__(self) -> str:
        """Return markdown-formatted string representation.

        Returns:
            str: Markdown representation of trial analysis.

        """
        metrics = ", ".join(f"{name}: {value:.3f}" for name, value in self.metrics.items()) or "no metrics"
        lines = [f"### {self.task_id} / {self.trial_id} ({metrics})"]
        lines.append(f"Selected for analysis: {self.selection_reason}")
        lines.append(f"Outcome: {self.diagnostic.outcome}")
        if self.diagnostic.task_context:
            lines.append(f"Task: {self.diagnostic.task_context}")
        lines.append(f"Summary: {self.diagnostic.summary}")
        if self.diagnostic.failure_point is not None:
            lines.append(f"Failure point: span {self.diagnostic.failure_point}")
        lines.append(f"Root cause: {self.diagnostic.root_cause}")
        return "\n".join(lines)


class TrialSelection(BaseModel):
    """One trial selected for analysis, with the reason it merits attention."""

    trial_id: str = Field(description="ID of a trial from the evaluation result.")
    reason: str = Field(description="Evidence-based reason this trial should be analyzed.")


@hidden
class CandidateAnalysis(BaseModel):
    """Represent the complete analysis of one candidate."""

    agent_id: str
    aggregate_metrics: dict[str, float]
    trial_analyses: list[TrialAnalysis]
    failure_classification: FailureClassification
    peer_comparison: PeerComparison

    def __str__(self) -> str:
        """Render every analysis field at the string-only proposer boundary.

        Returns:
            str: A labelled JSON representation of the candidate analysis.

        """
        return f"# Candidate Analysis: {self.agent_id}\n\n```json\n{self.model_dump_json(indent=2)}\n```"

    def __repr__(self) -> str:
        """Return the same lossless representation used at proposer boundaries."""
        return str(self)


class TraceRootCauseAnalyzer(Agent, roles.Analyzer):
    """Analyze an agent's trace and failure patterns for a single optimization round."""

    config_type = AnalyzerConfig

    name = "trace"

    def __init__(
        self,
        workspace: Path,
        load_trace: TraceLoader,
        config: AnalyzerConfig | None = None,
        framework_skills_dirs: list[Path] | None = None,
        objective_metrics: list[MetricTarget] | None = None,
        regression_metrics: list[MetricTarget] | None = None,
        **kwargs: Any,
    ):
        """Initialize the analyzer for the given workspace.

        Args:
            workspace: Absolute path to the eval-and-optimize workspace root.
            config: Tuning parameters; defaults to ``AnalyzerConfig()`` if ``None``.
            framework_skills_dirs: Optional list of directories containing framework skills to load.
            load_trace: Resolves a trace reference to a TraceExplorer. Taken from the
                context so this signature names no platform type.
            **kwargs: Forwarded to ``Agent.__init__``.

        """
        llm = kwargs.pop("llm", None)
        super().__init__(llm=llm or get_component_model("trace_root_cause_analyzer"), **kwargs)
        self._config = config or AnalyzerConfig()
        self._workspace_path = workspace
        self._load_trace = load_trace
        self._objective_metrics = objective_metrics or []
        self._regression_metrics = regression_metrics or []
        self._framework_skills_dirs: list[Path] = framework_skills_dirs or []
        self.todos = TodoManager()
        self.context["file_match"] = Context(doc(Match), prefix=True)
        self.context["evaluation_contract"] = Context(doc(EvaluationResult) + "\n\n" + doc(MetricResult), prefix=True)
        for field_name in ("role", "name", "config_type"):
            spec(type(self), field_name, hidden=True)
        TokenBudgetSummarizer.install(
            self,
            config=TokenBudgetConfig(max_tokens=self._config.max_summary_tokens),
        )

    @hidden
    @strategy(
        CodeActStrategy(config=CodeActConfig(max_iterations=20, cell_timeout=3600.0)),
    )
    async def select_trials(
        self,
        agent_id: str,
        dataset: Dataset,
        evaluation: EvaluationResult,
        objective_metrics: list[dict[str, Any]],
        regression_metrics: list[dict[str, Any]],
    ) -> Annotated[list[TrialSelection], Field(min_length=1)]:
        """Pick which trials to analyze in depth and explain each choice.

        Args:
            agent_id: The agent to analyze.
            dataset: The dataset to analyze.
            evaluation: The evaluation result to analyze.
            objective_metrics: Metrics the optimization run should improve.
            regression_metrics: Metrics that must not worsen.

        Returns:
            list[TrialSelection]: Selected evaluation trial IDs and the evidence-based
                reason each was selected.

        ## Step 1: Get task and trial objects

        ```python
        tasks_by_id = {task.id: task for task in dataset.list_tasks()}
        trials = list(evaluation.trials)
        ```

        ## Step 2: Inspect metrics, outputs, resources, and errors

        ```python
        trial_metrics = [
            {name: metric.value for name, metric in trial.metrics.items()}
            for trial in trials
        ]
        trial_outputs = [trial.outputs for trial in trials]
        trial_resources = [trial.resources for trial in trials]
        trial_errors = [trial.error for trial in trials]
        ```

        ## Step 3: Triage — pick between one and {self._config.max_trials} trials

        Objective metrics: {objective_metrics}
        Regression metrics: {regression_metrics}

        Prefer trials where:
        - an objective metric is low relative to the other trials or is the
          clearest evidence of why that objective is not improving
        - status/error indicates the evaluator did not complete cleanly
        - the trace reference is missing or unloadable
        - outputs/resources suggest repeated failures across task ids

        Always select at least one trial. If no objective shortfall is apparent,
        select the most informative representative trial and explain why it is
        worth inspecting. A successful trial does not require inventing a failure.

        Regression metrics are guardrails. Do not select a trial solely because
        a regression metric is low unless it exposes why an objective-focused
        change would violate that guardrail.

        Metric names are evaluator-defined. Do not assume particular metric
        names, result directories, private checks, or split paths.

        ## Step 4: Return selected trial IDs and a reason for each

        ```python
        return [
            TrialSelection(
                trial_id=trial.id,
                reason="Concise evidence-based reason to inspect this trace.",
            )
            for trial in selected_trials
        ]
        ```

        Every ``trial_id`` must identify a trial from ``evaluation.trials``.
        State the concrete objective shortfall or representative behavior that
        makes each selected trial useful. Mention a regression risk only as a
        constraint on that objective-focused analysis.
        """
        ...

    @hidden
    @strategy(
        CodeActStrategy(config=CodeActConfig(max_iterations=30, cell_timeout=3600.0)),
    )
    async def classify_failures(
        self,
        agent_id: str,
        diagnostics: dict[str, Diagnostic],
        trials: dict[str, TrialResult],
        objective_metrics: list[dict[str, Any]],
        regression_metrics: list[dict[str, Any]],
    ) -> FailureClassification:
        """Group agent-logic diagnostics by cause and separate mechanical failures.

        **Failure clusters**: return every agent-logic diagnosis. A cluster may contain
        one task when its root cause is unique, or multiple tasks when they share the same
        root cause. Do not discard a one-off merely because it occurs in one task.

        **Causal source of truth**: `diagnostics` and `trials` share trial-ID keys.
        Use the matching trial's task ID for cluster membership. Build cluster causes from
        `Diagnostic.root_cause` only. A diagnostic's `summary` and `failure_point` may
        support `pattern`, but must never supply, broaden, narrow, or replace
        `FailureCluster.root_cause`. A repeated failure mode is not evidence of a
        shared cause. For a one-task cluster, copy its root cause verbatim. For a
        multi-task cluster, state the closest shared causal abstraction entailed by every
        member's root cause. If those root causes support different mechanisms, emit
        separate clusters even when the downstream mistake is identical.

        Bad (promotes the failure or a possible repair into the cause):
        - `root_cause`: "The agent interpreted an empty restriction list as excluding
          the requested value."
        - `root_cause`: "The agent did not validate empty-list behavior across every
          predicate dimension."

        Good (preserves why the failure occurred):
        - `root_cause`: "The relevant rule in `manual.md` was available in the agent's
          context, but the agent did not apply it when constructing the fee predicates."

        Use that shared cause only when every member's `Diagnostic.root_cause` supports
        it; otherwise create separate clusters.

        Cluster diagnostics only when they support the same root cause under the same
        task contract. Each cluster is an independently falsifiable hypothesis; split
        diagnostics when their causal mechanisms or contracts differ. Shared symptoms,
        domains, fields, or possible repairs are not root-cause evidence.

        **Agent logic vs. mechanical errors**: some failures are not the agent's fault —
        infrastructure issues such as missing packages, network errors, evaluator bugs, API
        rate limits, or ambiguous ground truth. Cross-reference each diagnosis against
        `trials`: use `status`, `metrics`, `outputs`, `resources`, `error`, and
        `metadata`. Do not assume result folders, score files, private check
        outputs, or artifact manifests exist. Decide whether the failure is
        an agent logic error (optimizable) or a mechanical error (needs an infra
        fix). Do not penalise the agent for mechanical errors.
        Example: a timeout error could be a mechanical error, if the model request timed out
        or it could be an agent logic error if the agent got stuck in a loop.

        Center failure clusters and root causes on `objective_metrics`: explain
        how the trace behavior causes an objective metric to underperform.
        `regression_metrics` are guardrails; report their risks separately and do
        not classify a regression-only shortfall as the primary failure pattern.
        Do not invent formulas or weights for evaluator metrics.

        Return a FailureClassification with:
        - `clusters`: list of FailureCluster (root_cause, affected_tasks, pattern)
        - `mechanical`: list of MechanicalError (task_id, issue_type, description)

        """
        ...

    @hidden
    async def compare_with_peers(
        self,
        agent_id: str,
        evaluation: EvaluationResult,
        diagnoses: list[Diagnostic],
        peer_evaluations: dict[str, EvaluationResult] | None = None,
        objective_metrics: list[dict[str, Any]] | None = None,
        regression_metrics: list[dict[str, Any]] | None = None,
    ) -> PeerComparison:
        """Compare this agent to peers and return divergent trials and complementary patterns.

        Args:
            agent_id: The agent to compare against its peers.
            evaluation: Evaluation result for the focal agent.
            diagnoses: Per-trial diagnostics for this agent (used by the narration step).
            peer_evaluations: Optional peer evaluation results keyed by agent id.

        Returns:
            PeerComparison: divergent trial narratives and complementary failure patterns.

        """
        if not peer_evaluations:
            return PeerComparison(divergent_trials=[], complementary_patterns=[])

        top_divergent = self._select_divergent_pairs(
            agent_id,
            evaluation,
            peer_evaluations,
            metric_directions=self._metric_directions(objective_metrics or [], regression_metrics or []),
            k=self._config.max_divergent_pairs,
        )
        complementary_raw = self._find_complementary_failures(
            agent_id,
            evaluation,
            peer_evaluations,
            metric_directions=self._metric_directions(objective_metrics or [], regression_metrics or []),
        )

        return await self._narrate_peer_comparison(
            agent_id,
            top_divergent,
            complementary_raw,
            diagnoses,
            objective_metrics or [],
            regression_metrics or [],
        )

    def _select_divergent_pairs(
        self,
        agent_id: str,
        evaluation: EvaluationResult,
        peer_evaluations: dict[str, EvaluationResult],
        metric_directions: dict[str, str],
        k: int = 3,
    ) -> list[dict[str, Any]]:
        """Pick top-k divergent (peer, task) pairs ordered by absolute score delta.

        Args:
            agent_id: The focal agent to compare against each peer.
            evaluation: Evaluation result for the focal agent.
            peer_evaluations: Peer evaluation results keyed by agent id.
            k: Maximum number of pairs to return.

        Returns:
            list[dict[str, Any]]: up to k dicts each with keys ``task_id``,
            ``winner``, ``loser``, ``winner_metrics``, ``loser_metrics`` (per-metric
            means), ``delta`` (L1 magnitude of the per-metric difference),
            ``breakdown_delta`` (direction-normalized per-metric winner advantage), ``winner_trace_ref``,
            ``loser_trace_ref`` (``None`` when unavailable).

        """
        pairs: list[dict[str, Any]] = []
        focal_means = self._task_metric_means(evaluation)
        focal_traces = self._task_trace_refs(evaluation)
        for peer, peer_evaluation in peer_evaluations.items():
            peer_means = self._task_metric_means(peer_evaluation)
            peer_traces = self._task_trace_refs(peer_evaluation)
            for task_id in sorted(set(focal_means) & set(peer_means)):
                fm = focal_means[task_id]
                pm = peer_means[task_id]
                focal_delta = {
                    metric: (fm.get(metric, 0.0) - pm.get(metric, 0.0))
                    * (1.0 if metric_directions.get(metric, "maximize") == "maximize" else -1.0)
                    for metric in sorted(set(fm) | set(pm))
                }
                magnitude = sum(abs(v) for v in focal_delta.values())
                if magnitude == 0.0:
                    continue
                wins = sum(1 for v in focal_delta.values() if v > 0)
                losses = sum(1 for v in focal_delta.values() if v < 0)
                focal_is_winner = wins > losses or (wins == losses and sum(focal_delta.values()) >= 0)
                winner = agent_id if focal_is_winner else peer
                loser = peer if focal_is_winner else agent_id
                sign = 1.0 if focal_is_winner else -1.0
                pairs.append(
                    {
                        "task_id": task_id,
                        "winner": winner,
                        "loser": loser,
                        "winner_metrics": fm if focal_is_winner else pm,
                        "loser_metrics": pm if focal_is_winner else fm,
                        "delta": magnitude,
                        "breakdown_delta": {m: sign * d for m, d in focal_delta.items()},
                        "winner_trace_ref": (focal_traces if focal_is_winner else peer_traces).get(task_id),
                        "loser_trace_ref": (peer_traces if focal_is_winner else focal_traces).get(task_id),
                    }
                )
        pairs.sort(key=lambda p: -p["delta"])
        return pairs[:k]

    def _task_trace_refs(self, evaluation: EvaluationResult) -> dict[str, str]:
        """Return the first trace URI per task id."""
        refs: dict[str, str] = {}
        for trial in evaluation.trials:
            if trial.trace is not None and trial.task_id not in refs:
                refs[trial.task_id] = trial.trace.uri
        return refs

    def _task_metric_means(self, evaluation: EvaluationResult) -> dict[str, dict[str, float]]:
        """Return average value per metric name, keyed by task id."""
        per_task: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for trial in evaluation.trials:
            for metric_name, metric in trial.metrics.items():
                per_task[trial.task_id][metric_name].append(float(metric.value))
        return {
            task_id: {name: sum(values) / len(values) for name, values in metrics.items()}
            for task_id, metrics in per_task.items()
        }

    @staticmethod
    def _metric_directions(
        objective_metrics: list[dict[str, Any]], regression_metrics: list[dict[str, Any]]
    ) -> dict[str, str]:
        """Return metric directions, defaulting dimensions outside the contract to maximize."""
        return {metric["name"]: metric["direction"] for metric in [*objective_metrics, *regression_metrics]}

    def _find_complementary_failures(
        self,
        agent_id: str,
        evaluation: EvaluationResult,
        peer_evaluations: dict[str, EvaluationResult],
        metric_directions: dict[str, str],
    ) -> dict[str, dict[str, dict[str, list[str]]]]:
        """Find tasks where agents split on leaders vs. trailers, per metric.

        Leadership is relative and metric-agnostic: on each metric the agents
        holding the best mean value are leaders, the rest are trailers. A task
        is reported only when at least one metric splits the agents.
        """
        all_means = {agent_id: self._task_metric_means(evaluation)}
        all_means.update({peer: self._task_metric_means(pe) for peer, pe in peer_evaluations.items()})

        task_ids: set[str] = set()
        for means in all_means.values():
            task_ids.update(means)

        complementary: dict[str, dict[str, dict[str, list[str]]]] = {}
        for task_id in sorted(task_ids):
            metric_names: set[str] = set()
            for means in all_means.values():
                metric_names.update(means.get(task_id, {}))
            per_metric: dict[str, dict[str, list[str]]] = {}
            for metric in sorted(metric_names):
                values = {
                    agent: means[task_id][metric]
                    for agent, means in all_means.items()
                    if metric in means.get(task_id, {})
                }
                if len(values) < 2 or min(values.values()) == max(values.values()):
                    continue
                best = (
                    max(values.values())
                    if metric_directions.get(metric, "maximize") == "maximize"
                    else min(values.values())
                )
                per_metric[metric] = {
                    "leaders": sorted(agent for agent, value in values.items() if value == best),
                    "trailers": sorted(agent for agent, value in values.items() if value != best),
                }
            if per_metric:
                complementary[task_id] = per_metric
        return complementary

    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=40, cell_timeout=3600.0)))
    async def _narrate_peer_comparison(
        self,
        agent_id: str,
        top_divergent: list[dict[str, Any]],
        complementary_raw: dict[str, dict[str, dict[str, list[str]]]],
        diagnoses: list[Diagnostic],
        objective_metrics: list[dict[str, Any]],
        regression_metrics: list[dict[str, Any]],
    ) -> PeerComparison:
        """Write the DivergentTrial and ComplementaryPattern narratives from pre-computed data.

        ## Inputs

        `top_divergent` is a list of up to 3 dicts, each with:
          - `task_id`, `winner`, `loser`
          - `winner_metrics`, `loser_metrics`: per-metric mean values for each agent
          - `delta`: L1 magnitude of the per-metric difference (ranking signal)
          - `breakdown_delta`: direction-normalized per-metric winner advantage;
            positive means the winner did better on that dimension
          - `winner_trace_ref`, `loser_trace_ref`: trace URIs if the evaluator emits
            traces, otherwise None

        `complementary_raw` is
        `{task_id: {metric: {"leaders": [agents], "trailers": [agents]}}}`
        — per-metric splits between the best-scoring agents and the rest.

        `objective_metrics` identifies metrics to improve and
        `regression_metrics` identifies metrics to preserve. Use them to explain
        whether a divergence is desirable or a regression risk; do not create a
        scalar ranking.

        ## For each divergent pair

        Produce one DivergentTrial:
          - `task_id`, `winner`, `loser` come from the input dict
          - If both `winner_trace_ref` and `loser_trace_ref` are non-None:
            use TraceExplorer on both to find the earliest turn where reasoning
            diverged. The `breakdown_delta` tells you which dimensions matter
            most (e.g., big insight delta → focus on the moment the loser
            stopped going deeper). Fill in `divergence_point`, `winner_insight`,
            `loser_blind_spot`, `transferable_lesson` from what you see.
          - If either trace ref is None: infer divergence from `breakdown_delta`
            and available metric differences.
            Note in the narrative that this is breakdown-inferred (no trace
            comparison was possible).

        Always emit a DivergentTrial — missing traces is the worse signal, not a
        reason to skip the pair.

        ## For complementary patterns

        Group tasks by which agents lead/trail on each metric. Flag:
          - pairs of agents whose trailing sets are disjoint across metrics (high
            ensemble potential)
          - agents that lead on a metric where higher-scoring peers trail
          - unexpected weaknesses (an agent trailing on a metric it usually leads)

        Build ComplementaryPattern entries with `agents` (the agent set involved)
        and `description` (one or two sentences naming the pattern).

        If `complementary_raw` is empty, return an empty `complementary_patterns` list.

        Return a PeerComparison.
        """
        ...

    def _tasks_by_id(self, dataset: Dataset) -> dict[str, Task]:
        """Return dataset tasks keyed by id."""
        return {task.id: task for task in dataset.list_tasks()}

    @hidden
    async def run(
        self,
        *,
        candidate: Candidate,
        dataset: Dataset,
        evaluation: EvaluationResult,
        dependency_context: TaskDependencyContext = empty_dependency_context,
        peer_evaluations: dict[str, EvaluationResult] | None = None,
        round_num: int | None = None,
        ethos: Path | None = None,
    ) -> CandidateAnalysis:
        """Run the full analysis pipeline for one agent in one optimization round.

        Args:
            candidate: The candidate to analyze; its artifact is where the code lives.
            dataset: The dataset to analyze.
            evaluation: The evaluation result to analyze.
            peer_evaluations: Optional peer evaluation results keyed by agent id.
            round_num: Current optimization round number, if available.
            ethos: Markdown description of the agent under test, when the run has one.

        Returns:
            CandidateAnalysis: per-trial diagnostics, failure classification, and peer
            comparison for the given agent.

        """
        agent_id = candidate.label
        round_key = f":round:{round_num}" if round_num is not None else ""
        # The objectives are part of the question asked, so a change of objective must not
        # replay an analysis produced under the old one.
        cache_key = cache.agent_hash(
            f"{agent_id}:evaluation:{evaluation.id}{round_key}:"
            f"objective-metrics:{self._objective_metrics}:regression-metrics:{self._regression_metrics}",
            display_name=agent_id,
        )
        cached = cache.load(self._workspace_path, cache_key, CandidateAnalysis)
        if cached is not None:
            return cached

        objectives = [t.model_dump() for t in self._objective_metrics]
        regressions = [t.model_dump() for t in self._regression_metrics]
        selections = (
            await self.select_trials(agent_id, dataset, evaluation, objectives, regressions)
            if evaluation.trials
            else []
        )
        trials_by_id = {trial.id: trial for trial in evaluation.trials}
        selected_trials: list[tuple[TrialResult, str]] = []
        for selection in selections:
            trial = trials_by_id.get(selection.trial_id)
            if trial is None:
                logger.warning(
                    "Ignoring selected trial %s for %s because it is absent from evaluation %s",
                    selection.trial_id,
                    agent_id,
                    evaluation.id,
                )
                continue
            selected_trials.append((trial, selection.reason))
        tasks_by_id = self._tasks_by_id(dataset)

        missing_task_diagnostics: dict[str, Diagnostic] = {}
        trial_tasks: list[tuple[TrialResult, Task, str]] = []
        for trial, selection_reason in selected_trials:
            task = tasks_by_id.get(trial.task_id)
            if task is None:
                missing_task_diagnostics[trial.id] = Diagnostic(
                    outcome="FAILURE",
                    summary=f"Trial {trial.id} references missing task {trial.task_id!r}.",
                    failure_point=None,
                    root_cause="evaluation_result_references_unknown_task",
                )
                continue
            trial_tasks.append((trial, task, selection_reason))

        unique_tasks = {task.id: task for _, task, _ in trial_tasks}
        dependency_context_kwargs = (
            {} if dependency_context is empty_dependency_context else {"dependency_context": dependency_context}
        )
        rationales_list = await asyncio.gather(
            *[
                Rationalizer(
                    workspace=self._workspace_path,
                    config=self._config.rationalizer,
                    framework_skills_dirs=self._framework_skills_dirs,
                ).run(
                    task,
                    ethos=ethos,
                    **dependency_context_kwargs,
                )
                for task in unique_tasks.values()
            ],
            return_exceptions=True,
        )
        rationales: dict[str, Rationale] = {}
        for task_id, result in zip(unique_tasks, rationales_list, strict=True):
            if isinstance(result, asyncio.CancelledError):
                raise result
            if isinstance(result, BaseException):
                logger.warning(f"Rationalizer failed for {agent_id}/{task_id}: {result}")
                continue
            rationales[task_id] = result

        diagnoses_list = await asyncio.gather(
            *[
                TraceAnalyzer(
                    experiment_dir=self._workspace_path,
                    config=self._config.trace_analyzer,
                    framework_skills_dirs=self._framework_skills_dirs,
                ).run(
                    trial=trial,
                    task=task,
                    source=candidate,
                    rationale=rationales.get(task.id),
                    selection_reason=selection_reason,
                    objective_metrics=objectives,
                    regression_metrics=regressions,
                    load_trace=self._load_trace,
                    **dependency_context_kwargs,
                )
                for trial, task, selection_reason in trial_tasks
            ],
            return_exceptions=True,
        )
        diagnostics_by_trial_id = dict(missing_task_diagnostics)
        for (trial, _, _), result in zip(trial_tasks, diagnoses_list, strict=True):
            if isinstance(result, asyncio.CancelledError):
                raise result
            if isinstance(result, BaseException):
                logger.warning(
                    f"TraceAnalyzer failed for {agent_id}/{trial.task_id}: {type(result).__name__}: {result}",
                    exc_info=(type(result), result, result.__traceback__),
                )
                diagnostics_by_trial_id[trial.id] = self._analysis_error_diagnostic(trial, result)
                continue
            diagnostics_by_trial_id[trial.id] = result

        trial_analyses = [
            TrialAnalysis(
                task_id=trial.task_id,
                trial_id=trial.id,
                selection_reason=selection_reason,
                metrics={name: float(metric.value) for name, metric in trial.metrics.items()},
                diagnostic=diagnostics_by_trial_id[trial.id],
            )
            for trial, selection_reason in selected_trials
            if trial.id in diagnostics_by_trial_id
        ]
        diagnoses = [analysis.diagnostic for analysis in trial_analyses]
        failed_trial_ids = {
            analysis.trial_id for analysis in trial_analyses if analysis.diagnostic.outcome == "FAILURE"
        }
        failed_diagnostics = {
            analysis.trial_id: analysis.diagnostic
            for analysis in trial_analyses
            if analysis.trial_id in failed_trial_ids
        }
        failed_trials = {trial.id: trial for trial, _ in selected_trials if trial.id in failed_trial_ids}
        comparison_call = self.compare_with_peers(
            agent_id,
            evaluation,
            diagnoses,
            peer_evaluations,
            objectives,
            regressions,
        )
        if failed_diagnostics:
            classification, comparison = await asyncio.gather(
                self.classify_failures(
                    agent_id,
                    failed_diagnostics,
                    failed_trials,
                    objectives,
                    regressions,
                ),
                comparison_call,
            )
        else:
            classification = FailureClassification(clusters=[], mechanical=[])
            comparison = await comparison_call

        analysis_out = CandidateAnalysis(
            agent_id=agent_id,
            aggregate_metrics={name: float(value) for name, value in evaluation.aggregate_metrics.items()},
            trial_analyses=trial_analyses,
            failure_classification=classification,
            peer_comparison=comparison,
        )
        cache.store(self._workspace_path, cache_key, analysis_out)
        return analysis_out

    def _analysis_error_diagnostic(self, trial: TrialResult, error: BaseException) -> Diagnostic:
        """Keep an analyzer failure separate from the already-measured trial outcome.

        Trace analysis runs after evaluation. Treating its own timeout as a failed
        trial conflates analysis infrastructure with the measured evaluator outcome.
        """
        evaluation_succeeded = self._trial_meets_configured_targets(trial)
        if evaluation_succeeded:
            return Diagnostic(
                outcome="SUCCESS",
                summary=(
                    "Trial met every configured metric target; trace analysis failed after "
                    f"evaluation: {error}. This analysis failure does not change the measured trial outcome."
                ),
                failure_point=None,
                root_cause="analysis_unavailable_after_success",
            )
        return Diagnostic(
            outcome="FAILURE",
            summary=f"Trace analysis failed: {type(error).__name__}: {error}",
            failure_point=None,
            root_cause="analysis_error",
        )

    def _trial_meets_configured_targets(self, trial: TrialResult) -> bool:
        """Return whether a clean trial satisfies every configured numeric target."""
        metrics = {name: float(metric.value) for name, metric in trial.metrics.items()}
        targeted_objectives = [target for target in self._objective_metrics if target.target is not None]
        targeted_regressions = [target for target in self._regression_metrics if target.target is not None]
        return (
            trial.status == "completed"
            and trial.error is None
            and bool(targeted_objectives)
            and all(target.is_satisfied_by(metrics.get(target.name)) for target in targeted_objectives)
            and all(target.is_satisfied_by(metrics.get(target.name)) for target in targeted_regressions)
        )
