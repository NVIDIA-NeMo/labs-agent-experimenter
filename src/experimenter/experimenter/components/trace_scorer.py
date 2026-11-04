# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from nooa import hidden

from experimenter.entities import Dataset, TrialResult
from experimenter.experimenter.components.trace_explorer import TraceExplorer  # noqa: F401

from .goal_tree import GoalNode

# Group scoring works only with the supplied goal node, trials, dataset, and trace
# explorer. Goal-tree persistence and run reward bookkeeping belong to ``run``.
with hidden:
    import asyncio
    import logging
    from collections import defaultdict
    from math import isfinite
    from pathlib import Path
    from typing import Any

    from nooa import Agent, CodeActStrategy, Context, InvariantError, strategy
    from nooa.agentdoc import doc, spec
    from nooa.config import CodeActConfig
    from nooa.strategies.current_call import CurrentCall
    from pydantic import BaseModel, Field

    from experimenter.entities import Candidate, MetricTarget, RewardRecord
    from experimenter.experimenter import roles
    from experimenter.experimenter.components.models import pareto_objectives
    from experimenter.experimenter.seam import PRIMARY_SPLIT, StrategyContext, TraceLoader
    from experimenter.model_clients import get_component_model

    from .goal_tree import GoalTree, GoalTreeConfig, GoalTreeGenerator, leaf_weights_by_id, traverse_tree

    logger = logging.getLogger(__name__)

#: Concurrent scoring calls. `max_trajectory_tasks` caps tasks, not the nodes each is
#: scored against, so the product is what needs bounding.
with hidden:
    _MAX_CONCURRENT_SCORING = 8


@hidden
def _trajectory_detail_from_reward(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        reward_val = value.get("reward", value.get("score", 0.0))
        explanation = value.get("reason") or value.get("explanation") or ""
    else:
        reward_val = getattr(value, "reward", getattr(value, "score", value))
        explanation = getattr(value, "reason", "") or getattr(value, "explanation", "")
    detail: dict[str, Any] = {"reward": float(reward_val)}
    if explanation:
        detail["explanation"] = str(explanation)
    return detail


@hidden
def _complete_trace_groups(
    traces_by_task: dict[str, dict[str, TrialResult]], agent_ids: list[str]
) -> dict[str, dict[str, TrialResult]]:
    required_agents = set(agent_ids)
    return {
        task_id: by_agent
        for task_id, by_agent in traces_by_task.items()
        if set(by_agent) == required_agents and all(by_agent[aid] for aid in required_agents)
    }


@hidden
def _trace_group_priority(
    task_id: str, trials: dict[str, TrialResult], objectives: list[MetricTarget]
) -> tuple[int, tuple[float, ...], str]:
    """Prioritize objective ties, worst first in configured order, then by task ID."""
    scores = []
    for trial in trials.values():
        projected = pareto_objectives({name: float(metric.value) for name, metric in trial.metrics.items()}, objectives)
        if not projected or not all(isfinite(value) for value in projected.values()):
            return (1, (), task_id)
        scores.append(tuple(projected.values()))
    if len(set(scores)) == 1:
        return (0, scores[0], task_id)
    return (1, (), task_id)


class GroupLeafScore(BaseModel):
    """A numeric score and qualitative reason for a single agent on a goal-tree leaf."""

    score: float = Field(ge=0.0, le=1.0)
    reason: str


class AgentLeafScore(GroupLeafScore):
    """A labeled leaf score that remains explicit in strict tool schemas."""

    agent_id: str


@hidden
def _validate_group_scores(agent: Agent, scores: list[AgentLeafScore], call: CurrentCall) -> None:
    expected = set(call.bound_parameters()["trials"])
    labels = [score.agent_id for score in scores]
    if len(labels) != len(set(labels)) or set(labels) != expected:
        raise InvariantError(f"Return exactly one score for each supplied agent: {sorted(expected)}")


class GoalTreeTrajectoryScorer(Agent, roles.TrajectoryScorer):
    """Score a group of agent traces against a goal-tree leaf node."""

    config_type = GoalTreeConfig

    name = "goal-tree"

    def __init__(
        self,
        workspace: Path,
        load_trace: TraceLoader,
        llm: Any | None = None,
        config: GoalTreeConfig | None = None,
        max_trajectory_tasks: int | None = None,
        framework_skills_dirs: list[Path] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the scorer for the given workspace.

        Args:
            workspace: Path to the workspace directory.
            llm: Language model instance; defaults to the agent override or shared default model.
            load_trace: Resolves a trace reference to a TraceExplorer. Supplied by the
                context at construction.
            framework_skills_dirs: Optional list of directories containing framework skills to load.
            **kwargs: Additional arguments passed to parent Agent class.

        Raises:
            ValueError: if workspace does not exist or is invalid.

        """
        super().__init__(llm=llm or get_component_model("goal_tree_trajectory_scorer"), **kwargs)
        self.workspace = workspace
        self._load_trace = load_trace
        self.context["trace_explorer_documentation"] = Context(doc(TraceExplorer), prefix=True)
        self._goal_config = config or GoalTreeConfig()
        self._max_trajectory_tasks = max_trajectory_tasks
        self._framework_skills_dirs = framework_skills_dirs or []
        for field_name in ("role", "name", "config_type", "workspace"):
            spec(type(self), field_name, hidden=True)

    @hidden
    @strategy(
        CodeActStrategy(
            config=CodeActConfig(max_iterations=15, cell_timeout=120.0, postconditions=[_validate_group_scores])
        )
    )
    async def score_group(
        self,
        node: GoalNode,
        trials: dict[str, TrialResult],
        dataset: Dataset,
    ) -> list[AgentLeafScore]:  # pyright: ignore[reportReturnType]  # ty: ignore[invalid-return-type]
        """Compute the relative group advantage score for a group of traces coming from different agents for a given node.
        All scores must be strictly ordered: score_a < score_b < ... < score_n (no ties).

        Args:
            node: The node to score. Contains the goal description and the expected output.
            trials: Trials to score.  Each TrialResult carries a ``trace`` reference and a
                ``metrics`` dict populated by the task evaluator (e.g. ``{"score": 0.82}``).
                Metrics reflect overall task success — do NOT use them for scoring.
            dataset: The dataset to score.

        ## Loading traces

        Load each trace with
        `await self._load_trace(trial.trace)`.
        If a trace is not available, report the unavailable evidence rather than inventing observations.

        Use TraceExplorer to inspect the full span hierarchy: sessions, turns, LLM messages, tool
        calls, code execution outputs, sub-agent spans, errors, and observations.
        All TraceExplorer query methods are async — await them.
        Descend into sub-agent spans; key evidence is often buried inside nested agents, not in the root span.

        ## Scoring against the goal node

        Score each agent *exclusively* on how well its trace satisfies `node.goal`.
        Do NOT use `trial.metrics` to determine or adjust scores — `TrialResult.metrics`
        are task-level outcome signals, not node-level evidence.  Never mention metric values
        in reasoning as justification for a score.

        Apply proportional partial credit:
        - Agent performs all required steps correctly → 0.8–1.0
        - Agent performs most steps correctly but fails or skips one key requirement → 0.5–0.7
        - Agent attempts the right approach but with significant errors that undermine the goal → 0.2–0.4
        - Agent does not address the goal or uses a fundamentally wrong approach → 0.0–0.2

        ## Writing evidence-grounded reasons

        Each reason must cite specific evidence observed in the trace — exact function names, tool outputs,
        quoted values, or code snippets that directly relate to `node.goal`.  Generic descriptions
        ("the agent tried X") are not sufficient.  Good examples:
        - "trace shows readUInt32BE at offset 24 → 0x400520, matching ELF e_entry"
        - "grepped /workspace/agents/agent-3/morpheus for ImageMath imports, found zero matches in source files"
        - "WritingAgent output lists five domains: daily life, workplace, marriage, parenting, emotional well-being"

        Bad (insufficient):
        - "the agent verified the package version"
        - "trace shows the agent covered the required domains"

        A trace with no turns is expected, not a failure. For a deterministic agent,
        ground the reason in the call graph: name the methods that ran, their order,
        status, outputs, and errors. Do not retry turn lookups when there are no turns.

        Returns:
            list[AgentLeafScore]: exactly one entry per supplied agent, with its agent_id,
            numeric score and reason citing specific trace evidence. Do not omit agents,
            repeat labels, or include agents outside the supplied trials.
        """
        explorers: dict[str, TraceExplorer] = {}
        for agent_id, trial in trials.items():
            if not trial.trace:
                continue
            explorer = await self._load_trace(trial.trace)
            explorers[agent_id] = explorer
            print(f"Agent {agent_id} trace overview:")
            print(await explorer.get_overview())
            print(await explorer.get_errors())
        ...

    @hidden
    async def run(
        self,
        ctx: StrategyContext,
        *,
        candidates: list[Candidate],
        round_num: int = 0,
        analysis: str | None = None,
    ) -> dict[str, RewardRecord]:
        """Score how each candidate got to its result, as one reward record each.

        The goal tree this scorer ranks against is its own: built on first use from the
        train split, refined from each round's analysis, and persisted under the run's
        analysis directory.
        """
        await self._ensure_goal_tree(ctx.datasets["train"], ctx.ethos)
        if analysis is not None:
            await self._update_goal_tree(
                round_num=round_num, analysis=analysis, dataset=ctx.datasets["train"], ethos=ctx.ethos
            )
        results = await self._reward_trajectories(
            dataset=ctx.datasets[PRIMARY_SPLIT], candidates=candidates, objective_metrics=ctx.objective_metrics
        )
        by_label = {c.label: c for c in candidates}
        scored: dict[str, RewardRecord] = {}
        for label, payload in results.items():
            candidate = by_label.get(label)
            if candidate is None:
                continue
            candidate.trajectory_detail = payload["details"]
            scored[candidate.label] = RewardRecord(metrics=payload["reward"])
        return scored

    def _goal_tree_path(self, round_num: int) -> Path:
        return self.workspace / "eval-and-optimize" / "analysis" / f"round-{round_num}-goal.json"

    def _latest_goal_tree_path(self) -> Path | None:
        analysis_dir = self.workspace / "eval-and-optimize" / "analysis"
        best: tuple[int, Path] | None = None
        for p in analysis_dir.glob("round-*-goal.json"):
            try:
                n = int(p.stem.split("-")[1])
            except (IndexError, ValueError):
                continue
            if best is None or n > best[0]:
                best = (n, p)
        return best[1] if best else None

    def _load_goal_tree(
        self,
        path: Path,
        goal_config: GoalTreeConfig,
        context: str,
    ) -> GoalTree | None:
        try:
            return GoalTree.from_path(path, config=goal_config)
        except (OSError, ValueError) as exc:
            logger.warning(f"[TRAJ] Failed to load {context} goal tree {path}: {exc}")
            return None

    async def _ensure_goal_tree(self, dataset: Dataset, ethos: Path | None) -> None:
        """Generate and persist the round-0 goal tree if it does not already exist."""
        tree_path = self._goal_tree_path(0)
        if tree_path.exists():
            return
        try:
            tree = await GoalTreeGenerator(
                workspace=self.workspace,
                config=self._goal_config,
                framework_skills_dirs=self._framework_skills_dirs,
            ).generate(dataset, ethos=ethos)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[TRAJ] Failed to generate initial goal tree; continuing without trajectory scoring: {exc}")
            return
        tree_path.parent.mkdir(parents=True, exist_ok=True)
        tree_path.write_text(tree.to_json())

    async def _update_goal_tree(
        self, *, round_num: int, analysis: str, dataset: Dataset, ethos: Path | None = None
    ) -> None:
        """Refine and persist the goal tree for round *round_num* + 1."""
        next_goal_path = self._goal_tree_path(round_num + 1)
        if next_goal_path.exists():
            return
        goal_tree_path = self._latest_goal_tree_path()
        if goal_tree_path is None:
            return
        goal_config = self._goal_config
        goal_tree = self._load_goal_tree(goal_tree_path, goal_config, context="analysis")
        if goal_tree is None:
            return
        generator = GoalTreeGenerator(
            workspace=self.workspace,
            config=goal_config,
            framework_skills_dirs=self._framework_skills_dirs,
        )
        updated_tree = await generator.update(goal_tree, analysis, round_num, dataset, ethos=ethos)
        next_goal_path.parent.mkdir(parents=True, exist_ok=True)
        next_goal_path.write_text(updated_tree.to_json())

    async def _reward_trajectories(
        self, *, dataset: Dataset, candidates: list[Candidate], objective_metrics: list[MetricTarget]
    ) -> dict[str, dict[str, Any]]:
        """Score candidates against the goal tree; return trajectory results keyed by candidate label."""
        tree_path = self._latest_goal_tree_path()
        if tree_path is None:
            logger.info("[TRAJ] No goal tree found, skipping trajectory scoring")
            return {}

        goal_tree = self._load_goal_tree(tree_path, self._goal_config, context="trajectory scoring")
        if goal_tree is None:
            logger.info("[TRAJ] Invalid goal tree, skipping trajectory scoring")
            return {}

        pending = [c.label for c in candidates]
        if len(pending) == 1:
            logger.info("[TRAJ] Only one agent to score, skipping GRA")
            return {}

        logger.info(f"[TRAJ] Scoring {len(pending)} agents using GRA")

        nodes = traverse_tree(goal_tree.root)
        node_weights = leaf_weights_by_id(goal_tree.root)
        traces_by_task: dict[str, dict[str, TrialResult]] = {}
        for candidate in candidates:
            if "validation" not in candidate.rewards:
                continue
            for trial in candidate.rewards["validation"].trials or []:
                if trial.trace is None:
                    continue
                traces_by_task.setdefault(trial.task_id, {}).setdefault(candidate.label, trial)

        # Only require agents that actually contributed traces; a candidate with no
        # traces at all (e.g. its validation run failed entirely) must not cause every
        # task to be dropped from scoring.
        agents_with_traces = {label for task_traces in traces_by_task.values() for label in task_traces}
        if len(agents_with_traces) < 2:
            logger.info("[TRAJ] Fewer than two agents have traces, skipping trajectory scoring")
            return {}
        complete_traces = _complete_trace_groups(traces_by_task, list(agents_with_traces))
        dropped = len(traces_by_task) - len(complete_traces)
        if dropped:
            logger.info(f"[TRAJ] Skipping {dropped} tasks missing traces for one or more agents")
        traces_by_task = complete_traces

        task_names = sorted(traces_by_task)
        total_tasks = len(task_names)
        max_tasks = self._max_trajectory_tasks
        if max_tasks and total_tasks > max_tasks:
            # Process evidence is most useful when outcomes cannot distinguish agents,
            # especially shared failures where partial progress can guide improvement.
            task_names.sort(
                key=lambda task_id: _trace_group_priority(task_id, traces_by_task[task_id], objective_metrics)
            )
            task_names = task_names[:max_tasks]
            traces_by_task = {t: traces_by_task[t] for t in task_names}
            logger.info(f"[TRAJ] Selected {max_tasks}/{total_tasks} complete tasks, prioritizing worst objective ties")

        if not traces_by_task:
            logger.info("[TRAJ] No complete trace groups found, skipping")
            return {}
        if self._goal_config is None:
            return {}

        scores_by_node_trial_agent: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        keys = [(node.id, task_id) for node in nodes for task_id in traces_by_task]
        logger.info(f"[TRAJ] Starting {len(keys)} GRA scoring tasks...")

        # Bounded, and tolerant of one call failing. The fan-out is nodes x tasks and every
        # element is an LLM call, so a wide goal tree would otherwise issue them all at
        # once; and this whole channel is optional, so one unreadable trace must not end a
        # run that has already spent hours.
        limit = asyncio.Semaphore(_MAX_CONCURRENT_SCORING)

        async def _score(node: GoalNode, task_id: str) -> dict[str, GroupLeafScore]:
            async with limit:
                scores = await self.score_group(node, traces_by_task[task_id], dataset)
                return {score.agent_id: GroupLeafScore(score=score.score, reason=score.reason) for score in scores}

        scoring_results = await asyncio.gather(
            *[_score(node, task_id) for node in nodes for task_id in traces_by_task],
            return_exceptions=True,
        )
        logger.info("[TRAJ] Scoring completed")
        for (node_id, task_id), group_scores in zip(keys, scoring_results, strict=True):
            if isinstance(group_scores, BaseException):
                logger.warning("[TRAJ] scoring %s on %s failed; skipping: %s", node_id, task_id, group_scores)
                continue
            for aid, gs in group_scores.items():
                scores_by_node_trial_agent[node_id][task_id][aid] = _trajectory_detail_from_reward(gs)

        trajectory_results: dict[str, dict[str, Any]] = {}
        for aid in pending:
            details: dict[str, dict[str, dict[str, Any]]] = {}
            for node in nodes:
                details[node.id] = {
                    tid: by_agent[aid]
                    for tid, by_agent in scores_by_node_trial_agent[node.id].items()
                    if aid in by_agent
                }
            node_means = {
                node.id: sum(item["reward"] for item in details[node.id].values()) / len(details[node.id])
                for node in nodes
                if details[node.id]
            }
            if not node_means:
                continue
            trajectory_reward = sum(node_weights[node.id] * node_means.get(node.id, 0.0) for node in nodes)
            trajectory_results[aid] = {
                "details": details,
                "reward": {
                    "aggregate": trajectory_reward,
                    **node_means,
                },
            }
            logger.info(f"[TRAJ] {aid}: trajectory_reward={trajectory_reward:.3f}")

        return trajectory_results
