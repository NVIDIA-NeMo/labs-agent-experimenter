# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The default strategy: a Pareto evolutionary loop over candidate agents.

Orchestrates baseline → [stop? → select → train-eval → analyze → propose → build →
record → validation-eval] across rounds, delegating every step to a resolved component.
"""

from __future__ import annotations

from nooa import hidden

# The generated methods inspect candidates through the passed ``evolution_tree``. The evolutionary
# loop, component registry, evaluator, and run configuration are host orchestration and
# must not become an alternate control plane inside those methods.
with hidden:
    import asyncio
    import json
    import logging
    import random
    import shutil
    from pathlib import Path
    from typing import Annotated, Any, ClassVar, Literal, cast
    from uuid import uuid4

    from nooa import Agent, CodeActStrategy, Context, strategy
    from nooa.agentdoc import doc, spec
    from nooa.agents import TokenBudgetSummarizer
    from nooa.config import CodeActConfig
    from nooa.config.summarizer_config import TokenBudgetConfig
    from nooa.skill import Skill
    from nooa.tools import Match
    from nooa.tracing import flush_traces
    from pydantic import BaseModel

    from experimenter.config import EvolutionaryOptimizerConfig
    from experimenter.entities import Candidate, Dataset, EvaluationResult, Proposal, TokenObservation
    from experimenter.experimenter import roles
    from experimenter.experimenter.components.evaluator.base import (
        TaskDependencyContext,
        empty_dependency_context,
    )
    from experimenter.experimenter.components.holdout_utils import (
        ensure_heldout_hidden,
        restore_heldout_splits,
    )
    from experimenter.experimenter.components.importer import IMPORT, import_proposal
    from experimenter.experimenter.components.models import (
        BuildRejection,
        EvolutionTree,
        missing_objective_reason,
    )
    from experimenter.experimenter.registry import get_component, resolve
    from experimenter.experimenter.seam import StrategyContext, TraceLoader
    from experimenter.model_clients import get_component_model

    logger = logging.getLogger(__name__)

annotations: Annotated[object, hidden]


@hidden
def _usage_count(value: Any) -> int | None:
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


@hidden
def trace_usage(paths: list[Path]) -> tuple[list[dict[str, Any]], int]:
    """Read unique Nooa LLM spans, tolerating incomplete journal lines."""
    spans: dict[tuple[str, str], dict[str, Any]] = {}
    failures = 0
    for path in sorted(paths):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    payload = json.loads(line)
                except (ValueError, UnicodeError):
                    failures += 1
                    continue
                if not isinstance(payload, dict):
                    failures += 1
                    continue
                resources = payload.get("resourceSpans")
                if not isinstance(resources, list):
                    failures += 1
                    continue
                for resource in resources:
                    scopes = resource.get("scopeSpans") if isinstance(resource, dict) else None
                    if not isinstance(scopes, list):
                        failures += 1
                        continue
                    for scope in scopes:
                        entries = scope.get("spans") if isinstance(scope, dict) else None
                        if not isinstance(entries, list):
                            failures += 1
                            continue
                        for span in entries:
                            attributes = span.get("attributes") if isinstance(span, dict) else None
                            if not isinstance(attributes, list):
                                failures += 1
                                continue
                            attrs = {}
                            for item in attributes:
                                if not isinstance(item, dict) or not isinstance(item.get("key"), str):
                                    failures += 1
                                    continue
                                value = item.get("value")
                                attrs[item["key"]] = (
                                    next(iter(value.values()), None) if isinstance(value, dict) else None
                                )
                            if attrs.get("openinference.span.kind") != "LLM" and span.get("name") != "acompletion":
                                continue
                            identity = (span.get("traceId"), span.get("spanId"))
                            if not all(isinstance(part, str) and part for part in identity):
                                failures += 1
                                continue
                            row = {
                                "id": f"nooa:{identity[0]}:{identity[1]}",
                                "model": str(attrs.get("llm.model_name") or "Unknown model"),
                                "input_tokens": _usage_count(attrs.get("llm.token_count.prompt")),
                                "output_tokens": _usage_count(attrs.get("llm.token_count.completion")),
                                "cache_tokens": _usage_count(attrs.get("llm.token_count.prompt_details.cache_read")),
                            }
                            previous = spans.get(identity)
                            if previous and previous != row:
                                failures += 1
                            else:
                                spans[identity] = row
    return list(spans.values()), failures


@hidden
def optimizer_trace_usage(trace_dir: Path) -> list[TokenObservation]:
    """Return stable, per-call usage records for Evolutionary's Nooa journal."""
    rows, _ = trace_usage(list(trace_dir.glob("*.jsonl")))
    records = []
    for row in rows:
        cache_tokens = row["cache_tokens"]
        if cache_tokens is not None and row["input_tokens"] is not None and cache_tokens > row["input_tokens"]:
            cache_tokens = None
        records.append(
            TokenObservation(
                id=row["id"],
                model=row["model"],
                input_tokens=row["input_tokens"],
                output_tokens=row["output_tokens"],
                cache_tokens=cache_tokens,
                source="Nooa trace",
            )
        )
    return records


@hidden
class AnalysisSkill(Skill):
    """Standard format for the per-round analysis file the optimizer writes each round.

    The round analysis merges every agent's per-agent analysis into one markdown file
    (``eval-and-optimize/analysis/round-N.md``). It is the record a human or the next
    round reads to understand what happened: which agents lead on which reward
    dimensions, where they diverge, and which failures are agent-logic vs mechanical.
    Follow this format exactly and fill every section with real data from the per-agent
    analyses and metadata — no placeholders.
    Keep descriptions as precise as possible: name the relevant task, observed agent
    behavior or output, and supporting trace or evaluation evidence rather than using
    broad summaries.

    ---

    ```markdown
    # Round N Analysis

    ## Rewards

    **Show every dimension as its own column** so agents with different strengths are visible
    and easier to reason about for merging. An agent may have lower values on some dimensions
    but higher on others — that's a candidate to merge with a complementary agent.

    Train Reward:
    | Agent | <dim1> | <dim2> | <dim3> | ... | Ancestor | vs. Ancestor |
    | ----- | ------ | ------ | ------ | --- | -------- | ------------ |
    | agent-3 | 0.61 | 0.72 | 0.51 | ... | agent-0 | +0.16 |
    | agent-1 | 0.58 | 0.68 | 0.48 | ... | agent-0 | +0.13 |
    | agent-0 | 0.45 | 0.55 | 0.40 | ... | --- | baseline |

    Validation Reward:
    | Agent | <dim1> | <dim2> | <dim3> | ... | Ancestor | vs. Ancestor |
    | ----- | ------ | ------ | ------ | --- | -------- | ------------ |
    | agent-3 | 0.51 | 0.62 | 0.44 | ... | agent-0 | -0.10 |
    | agent-1 | 0.48 | 0.58 | 0.41 | ... | agent-0 | -0.10 |
    | agent-0 | 0.45 | 0.55 | 0.40 | ... | --- | baseline |

    ## Trajectory Rewards

    Trajectory rewards measure intermediate step quality (goal-tree subgoal rollup).
    Read from metadata:

    ```python
    candidate = evolution_tree.nodes[agent_id].candidate
    traj = candidate.rewards["validation-trajectory"].metrics or {}
    # e.g. {"aggregate": 0.74, "parse-cli-input": 0.31, "search-web-sources": 0.78}
    details = candidate.trajectory_detail or {}
    # details[node_id][task_id] = {"reward": 0.7, "explanation": "..."}
    ```

    | Agent | <step1> | <step2> | ... | aggregate |
    | ----- | ------- | ------- | --- | --------- |
    | agent-3 | 0.45 | 0.85 | ... | 0.78 |
    | agent-1 | 0.32 | 0.90 | ... | 0.75 |
    | agent-0 | 0.31 | 0.78 | ... | 0.74 |

    [Omit if the `validation-trajectory` channel is absent or empty. Show the `aggregate` key as
    the overall column and each node_id entry as its node column.
    When a trajectory reward explains a selection tradeoff or outcome-reward disagreement,
    quote/paraphrase the relevant `trajectory_detail` explanation.]

    ## Divergent Trial Analysis

    For each agent pair with divergent results:

    ### agent-A vs agent-B

    | Task | agent-A | agent-B | Winner's Key Insight |
    |------|---------|---------|----------------------|
    | task-003 | ✓ 1.0 | ✗ 0.0 | Checked container type before classifying |
    | task-007 | ✗ 0.0 | ✓ 1.0 | Verified code reachability not just presence |

    **Divergence Pattern**: agent-A excels at X, agent-B excels at Y.
    **Transferable Insight**: agent-B's reachability check could be added to agent-A.

    ## Complementary Failures

    Agent pairs with complementary strengths (each passes tasks the other fails):

    - **agent-A + agent-B**: 5 complementary tasks (ensemble would score 0.85 vs 0.65/0.70 individual)
    - **agent-C + agent-D**: 2 complementary tasks

    ## Failure Clusters
    Include every agent-logic failure cluster, including a cluster that affects one
    task. Order clusters by descending number of affected tasks, so broadly useful
    fixes appear first. Do not merge failures merely because they concern
    the same broad domain or feature: cluster them only when one targeted change
    would address every listed task. Differences in requested objective, analysis
    population, units, predicate dimensions, or output contract are evidence for
    separate clusters unless the traces show they are irrelevant to the same causal
    mechanism and correction. A cluster must not require task-specific branching in
    the proposed fix.

    For each failure cluster, describe:
    - Root cause description (in your own words, as specific as the evidence allows)
    - How many tasks affected (e.g. "5/8 tasks")
    - Concrete example: task name, what agent did, what it should have done
    - Trace evidence: session + turn + direct quote from the trace
    - An evidence-backed repair contract that addresses this cluster

    Single-cluster example:
    - **Agent interprets "net revenue" as "gross revenue"** (4/7 tasks): In task `q3-analysis`,
      turn 3: agent wrote "I'll use total_sales which represents net revenue" — but total_sales
      is pre-discount. Root cause confirmed via trace.search("net revenue") returning 0 matches
      before the wrong computation.
      **agent-2 passes this task** by explicitly checking the column metadata for "net" vs "gross".

    Bad (clustered by domain):
    - **Agent mishandles structured-data calculations** (`task-ranking`,
      `task-time-window`): one task ranks numerator counts instead of rates while the
      other calculates a monthly total from one day's records.

    Good (clustered by causal mechanism):
    - **Missing denominators turn a requested rate into a count** (`task-ranking`):
      the trace groups positive rows but never aggregates the total population.
    - **Early filtering corrupts the monthly aggregation population**
      (`task-time-window`):
      the trace filters to the target day before calculating the calendar-month total.

    Conversely, keep multiple tasks in one cluster when they exhibit the same mechanism:
    - **Missing denominators turn a requested rate into a count** (`task-country-rate`,
      `task-product-rate`): both traces aggregate positive rows by group but never
      aggregate the total rows required by the documented ratio.

    ## Root Causes
    Preserve the causal granularity of the Failure Clusters above. Give each
    independently falsifiable causal mechanism its own numbered root cause. Combine
    clusters only when trace evidence shows that the same specific upstream behavior
    directly caused every listed failure. A shared domain, symptom, architectural
    weakness, or possible remediation is not evidence of a shared root cause. Every
    Failure Cluster must be represented in this section.

    For each root cause, answer these three questions explicitly:
    1. **What** specifically did the agent do wrong? (concrete action or output)
    2. **Why** did it do that? (missing knowledge, wrong assumption, context issue, code bug)
    3. **Which agents don't have this root cause?** — and what's different about them

    Bad (over-broad):
    1. **What:** The agent simplified documented calculations across `task-ranking`,
       `task-optional-field`, and `task-time-window`.

    Good (separate causal mechanisms):
    1. **What:** In `task-ranking`, the agent ranked groups by positive-row count
       instead of the requested positive-row rate. **Why:** it never extracted the
       documented denominator before coding the aggregation.
    2. **What:** In `task-optional-field`, the agent excluded records whose optional
       category was null. **Why:** it translated the requested category into strict
       equality despite the documentation defining null as unrestricted.
    3. **What:** In `task-time-window`, the agent calculated a monthly statistic from
       the target-day subset. **Why:** it filtered the data before preserving the full
       calendar-month population.

    Do NOT write vague statements like "the agent misunderstood the task" without
    specifying what it misunderstood and why. Do NOT write "improve the prompt" without
    specifying what information is missing and where in the agent's reasoning it would help.

    ## Mechanical/Infrastructure Errors

    Errors that are NOT agent logic problems — fix these on the infrastructure side:

    | Task | Error Type | Issue | Suggested Fix |
    |------|------------|-------|---------------|
    | task-005 | environment | `ModuleNotFoundError: cryptography` | Add to container requirements |
    | task-012 | timeout | Agent hit 5min limit mid-analysis | Increase task timeout to 10min |
    | task-018 | dataset | Ground truth expects format X but instruction says Y | Fix instruction.md |
    | task-023 | api | CVE server returned 503 | Add retry logic to cve-server |
    | task-001 | config | `max_iterations` set to 100 | Increase `max_iterations` to 1000 |

    **Do NOT optimize agents to work around these issues.** Report them for infra fixes.

    Common mechanical error categories:
    - **config**: wrong config parameters, missing config, config limits exceeded
    - **environment**: missing packages, wrong versions, container config
    - **timeout**: legitimate work cut short by time limits
    - **dataset**: incorrect ground truth, ambiguous instructions, missing fixtures
    - **api/service**: external service failures, rate limits, network issues
    - **scorer**: evaluation bug, wrong expected format, edge case not handled

    **What qualifies as a mechanical error:**
    - Crashes or `sys.exit` on recoverable errors (e.g., scraping fails → exit instead of fallback)
    - Wrong output path, missing required fields, schema violations
    - Unhandled exceptions that silently discard valid data
    - Missing error handling where failure is expected (network calls, file I/O)
    - Misconfigured agent, llms, config, etc.

    **What is NOT a mechanical error** (use root cause analysis + improvements instead):
    - Shallow reasoning, poor query strategy, suboptimal architecture
    - The code works but produces low-quality output
    ```

    Fill in every section with real data from the per-agent analyses. No placeholders.
    Return the complete markdown content as a string — the caller writes it to disk.
    """


class EvolutionaryStrategy(Agent, roles.Strategy):
    """Merge each round's per-agent analyses, and write the run's optimization report."""

    #: This strategy's settings are the run config itself, not a slice of it.
    config_type = EvolutionaryOptimizerConfig

    name = "evolutionary"

    #: This loop resumes from its own round-analysis files plus ``ctx.candidates()``,
    #: so the runner may re-open an existing run and hand it back.
    supports_resume: ClassVar[bool] = True

    def __init__(
        self,
        working_dir: Path,
        candidate_root: Path | None = None,
        config: EvolutionaryOptimizerConfig | None = None,
        framework_skills_dirs: list[Path] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(llm=kwargs.pop("llm", None) or get_component_model("evolutionary_strategy"), **kwargs)
        self.working_dir = working_dir.resolve()
        self._candidate_root = (candidate_root or self.working_dir / "eval-and-optimize" / "agents").resolve()
        self.config = config or EvolutionaryOptimizerConfig()
        self._config = self.config
        self._workspace_path = self.working_dir
        self._framework_skills_dirs: list[Path] = framework_skills_dirs or []

        self.context["file_match"] = Context(doc(Match), prefix=True)
        self.context["analysis_skill"] = Context(doc(AnalysisSkill), prefix=True)
        for field_name in (
            "role",
            "name",
            "config_type",
            "supports_resume",
            "working_dir",
            "config",
        ):
            spec(type(self), field_name, hidden=True)
        TokenBudgetSummarizer.install(
            self,
            config=TokenBudgetConfig(max_tokens=self.config.max_summary_tokens),
        )

    @staticmethod
    def _coder_config(config: EvolutionaryOptimizerConfig) -> dict[str, Any]:
        """The builder's settings, with the run's model catalog filled in if it named one.

        A mapping, not a model: the builder validates it against its own `config_type`, so
        a builder from another package is configured the same way. The run-level
        `model_catalog_path` is a default the builder's own setting overrides.
        """
        settings = dict(config.builder_config)
        if config.model_catalog_path is not None and settings.get("model_catalog_path") is None:
            settings["model_catalog_path"] = config.model_catalog_path
        return settings

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    @hidden
    async def run(self, ctx: StrategyContext) -> Candidate | None:
        """Run the optimization loop."""
        try:
            return await self._run(ctx)
        finally:
            await self._record_trace_usage(ctx)

    async def _record_trace_usage(self, ctx: StrategyContext) -> None:
        flush_traces()
        await ctx.record_usage(optimizer_trace_usage(self.working_dir / "experimenter-traces"))

    async def _run(self, ctx: StrategyContext) -> Candidate | None:
        """Run the Pareto evolutionary optimization loop.

        Args:
            ctx: The run's context — its datasets, its candidates, and the verbs for
                measuring and recording them. Nothing else is reachable from here.

        Returns:
            The winning Candidate, or None when no candidate was ever scored. The
            runner turns that into the run's terminal result.
        """
        # Take the effective metric contract from the context rather than the
        # config captured at construction, so every component
        # resolved below ranks on what the run is actually being scored against.
        config = self.config.model_copy(
            update={
                "objective_function": ctx.objective_metrics,
                "regression_metrics": ctx.regression_metrics,
            }
        )
        progress_total = config.max_candidates if config.max_candidates is not None else config.max_rounds
        progress_unit = "candidate" if config.max_candidates is not None else "round"
        self._check_proposer_builder_pairing(config)
        agents_dir, analysis_dir, _ = self._init_structure()
        train_eval_dataset = ctx.datasets["train"]
        ethos_path = ctx.ethos

        # ---- Resume or fresh start ---------------------------------------
        # Round analysis files are this strategy's own private state, so detecting the
        # last round is its own business; ``ctx.resuming`` only tells it that the runner
        # re-opened an existing run.
        resuming_round = (round_num := self._detect_last_round()) is not None
        if resuming_round:
            logger.info(f"[RESUME] round {round_num}")
            await self._roll_back_to(ctx=ctx, from_round=round_num)
        else:
            round_num = 0
            logger.info("phase=baseline round=0")
            await ctx.report_progress(completed=0, total=progress_total, unit=progress_unit, note="preparing baseline")

            # ---- Fetch + build baseline agent (agent-0) ------------------
            await self._ensure_baseline(ctx=ctx, config=config)

        evolution_tree = EvolutionTree.from_candidates(
            await ctx.candidates(),
            analyses=self._load_candidate_analyses(analysis_dir=analysis_dir),
            rejections=self._load_build_rejections(round_num=round_num),
        )
        candidates: list[Candidate] = list(evolution_tree.survivors(round_num))
        if not resuming_round:
            # ---- Baseline validation evaluation (round 0) ----------------
            await ctx.report_progress(completed=0, total=progress_total, unit=progress_unit, note="baseline")
            validation_candidate_results = await self._evaluate_validation_candidates(
                ctx=ctx,
                candidates=candidates,
            )
            await self._record_trace_usage(ctx)
            await self._record_baseline_validation(
                ctx=ctx, baseline=candidates[0], results=validation_candidate_results
            )

        phase: Literal["exploration", "exploitation"] = "exploration" if round_num % 2 == 0 else "exploitation"

        # ---- Pareto optimization loop (shared by fresh start and resume) --
        # Hard limits belong to the loop, independently of the optional terminator.
        # Count the whole retained history, including killed candidates, after rollback.
        built_count = sum(not node.candidate.is_baseline for node in evolution_tree.nodes.values())
        while config.max_rounds is None or round_num < config.max_rounds:
            max_proposals = config.max_proposals
            if config.max_candidates is not None:
                remaining = config.max_candidates - built_count
                if remaining <= 0:
                    logger.info("phase=terminate reason=candidate limit reached")
                    break
                max_proposals = min(max_proposals, remaining)
            prior_analysis = (
                await self._load_round_analysis(analysis_dir=analysis_dir, round_num=round_num - 1)
                if round_num > 0
                else None
            )
            if config.terminator is not None:
                terminator = self._terminator(ctx, config)
                # The whole history, not this round's working set: convergence counts distinct
                # generations and compares an older Pareto front against the current one.
                # `candidates` holds only survivors plus the previous round's builds, so
                # eliminated candidates would be invisible and the generation window could
                # never fill -- a converged run would then pay for every remaining round.
                decision = await terminator.run(
                    round_num=round_num,
                    candidates=[node.candidate for node in evolution_tree.nodes.values()],
                    prior_analysis=prior_analysis,
                )
                if decision.stop:
                    logger.info(f"phase=terminate reason={decision.reason}")
                    break

            # The selector ranks slim copies but can query full records and lineage
            # through the tree. The population must keep the full records: a later
            # record_reward persists the whole candidate, so carrying a slim copy
            # forward would erase every other channel's trials in the store.
            # Matched on label, not id: `survivors` is a generated method, so its return
            # value can come back either as the objects themselves or re-specified as
            # JSON. A candidate's id is a computed property over a private attribute and
            # is not a model field, so the JSON route cannot carry it and validation
            # mints a fresh one. The label is an ordinary field and survives both routes,
            # and is unique within a run.
            by_label = {c.label: c for c in candidates}
            await ctx.report_progress(
                completed=round_num,
                total=config.max_rounds,
                unit="round",
                note=f"round {round_num + 1}: selecting survivors",
            )
            chosen = (
                await self._selector(config).survivors(
                    [c.slim() for c in candidates], k=config.max_survivors, evolution_tree=evolution_tree
                )
                if len(candidates) > 1
                else list(candidates)
            )
            survivors = [by_label[s.label] for s in chosen if s.label in by_label]
            if len(survivors) != len(chosen):
                logger.warning(
                    "Selector returned %d candidates this round but only %d are in the population; "
                    "the rest are dropped and their originals killed.",
                    len(chosen),
                    len(survivors),
                )
            if chosen and not survivors:
                # Nothing the selector named exists here, so this says nothing about which
                # candidates are worth keeping. Killing is durable and kills everything:
                # the run would spend its remaining rounds with an empty population and
                # could not recover, on resume either. Keep them and let the next round
                # ask again.
                logger.warning("No returned survivor resolved; keeping the population for this round.")
                survivors = list(candidates)
            survived = {s.label for s in survivors}
            for candidate in [c for c in candidates if c.label not in survived]:
                await ctx.update_candidate(candidate, killed_generation=round_num)

            # Only the analyzer consumes these, so a diagnosis-blind run does not pay for
            # them — which is what makes `analyzer: null` cheaper and not merely quieter.
            await ctx.report_progress(
                completed=round_num,
                total=config.max_rounds,
                unit="round",
                note=f"round {round_num + 1}: evaluating training tasks",
            )
            train_candidate_results = (
                {}
                if config.analyzer is None
                else await self._evaluate_train_candidates(
                    ctx=ctx,
                    survivors=survivors,
                    round_num=round_num,
                    max_train_batch_tasks=config.max_train_batch_tasks,
                    train_batch_seed=config.train_batch_seed,
                )
            )
            for survivor in survivors:
                if survivor.label in train_candidate_results:
                    await ctx.record_reward(
                        survivor,
                        channel="train",
                        result=train_candidate_results[survivor.label],
                    )
            await ctx.report_progress(
                completed=round_num,
                total=config.max_rounds,
                unit="round",
                note=f"round {round_num + 1}: analyzing results",
            )
            analysis = await self._analyze_round(
                load_trace=ctx.load_trace,
                analysis_dir=analysis_dir,
                dataset=train_eval_dataset,
                evaluations=train_candidate_results,
                survivors=survivors,
                round_num=round_num,
                config=config,
                ethos_path=ethos_path,
                dependency_context=ctx.outcome_evaluator.dependency_context_for(train_eval_dataset),
                evolution_tree=evolution_tree,
            )
            await ctx.report_progress(
                completed=round_num,
                total=config.max_rounds,
                unit="round",
                note=f"round {round_num + 1}: proposing improvements",
            )
            proposals = await self._propose_improvements(
                ctx=ctx,
                candidates=survivors,
                evolution_tree=evolution_tree,
                round_num=round_num,
                phase=phase,
                config=config,
                max_proposals=max_proposals,
                dataset=train_eval_dataset,
                dependency_context=ctx.outcome_evaluator.dependency_context_for(train_eval_dataset),
                ethos_path=ethos_path,
            )
            # Enforce the cap even when a replacement proposer ignores its requested limit.
            proposals = proposals[:max_proposals]
            if not proposals:
                # Nothing to build, so another round would re-analyze the same population
                # and pay for it. Finalize on what has been evaluated instead.
                logger.info("phase=terminate reason=no proposals")
                break
            await ctx.report_progress(
                completed=round_num,
                total=config.max_rounds,
                unit="round",
                note=f"round {round_num + 1}: building candidates",
            )
            new_candidates = await self._build_candidates(
                ctx=ctx,
                dataset=train_eval_dataset,
                proposals=proposals,
                generation=round_num + 1,
                config=config,
                evolution_tree=evolution_tree,
            )
            built_count += len(new_candidates)
            for c in new_candidates:
                evolution_tree.add(c)

            candidates = survivors + new_candidates
            round_num += 1
            phase = "exploration" if round_num % 2 == 0 else "exploitation"
            await ctx.report_progress(
                completed=built_count if config.max_candidates is not None else round_num,
                total=progress_total,
                unit=progress_unit,
                note="evaluating candidates",
            )
            # Announce candidates before the (batched) validation eval, so the narration
            # reports work beginning, not completed. Mirror
            # _evaluate_validation_candidates' own filter so we only announce candidates
            # that will actually be evaluated (cached survivors already carry one).
            pending_validation = [c for c in candidates if "validation" not in c.rewards]
            for i, candidate in enumerate(pending_validation, start=1):
                ctx.note(f"{candidate.label} ({i}/{len(pending_validation)}): {candidate.description}")

            validation_candidate_results = await self._evaluate_validation_candidates(
                ctx=ctx,
                candidates=candidates,
            )
            await self._record_trace_usage(ctx)
            for candidate in candidates:
                if candidate.label in validation_candidate_results:
                    await ctx.record_reward(
                        candidate,
                        channel="validation",
                        result=validation_candidate_results[candidate.label],
                    )
            if config.trajectory_scorer is not None:
                scorer = self._trajectory_scorer(ctx, config)
                # round_num - 1: the counter has already advanced past the round this
                # analysis describes, and the scorer names its state after that round.
                scored = await scorer.run(ctx, candidates=candidates, round_num=round_num - 1, analysis=analysis)
                for candidate in candidates:
                    if (record := scored.get(candidate.label)) is not None:
                        await ctx.record_reward(candidate, channel="validation-trajectory", result=record)

            await self._record_trace_usage(ctx)

        return await self._finalize(evolution_tree=evolution_tree, selector=self._selector(config))

    @hidden
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=100, cell_timeout=3600.0)))
    async def merge_analysis(
        self,
        evolution_tree: EvolutionTree,
        survivor_labels: list[str],
        round_num: int,
    ) -> str:  # pyright: ignore[reportReturnType]
        """Merge per-agent analyses, compare agents, and write the round analysis file.

        The analyzed cohort is ``survivor_labels``. Each corresponding tree node
        already contains its candidate metadata and structured ``analysis``.

        ## Step 1: Compare agents at reward level

        Read each agent's per-dimension train rewards from metadata:

        ```python
        rewards = {
            label: evolution_tree.nodes[label].candidate.rewards["train"].metrics or {}
            for label in survivor_labels
        }
        analyses = {label: evolution_tree.nodes[label].analysis for label in survivor_labels}
        all_candidates = [node.candidate.slim() for node in evolution_tree.nodes.values()]
        baseline = next((candidate for candidate in all_candidates if candidate.is_baseline), None)
        ```

        - Compare siblings: which optimization strategy worked better this round?
        - Compare to ancestors: did the change actually fix the targeted root cause?

        ## Step 2: Analyze divergent and complementary patterns

        Using the per-dimension rewards above, identify where agents diverge (one
        leads, another trails on a dimension) and where their strengths are
        complementary. Ground observations in the tree nodes' analyses.

        ## Step 3: Build the round analysis markdown

        First, discover reward dimensions from metadata:
        ```python
        candidate = evolution_tree.nodes[survivor_labels[0]].candidate.slim()
        train_reward = candidate.rewards["train"].metrics or {}
        dim_keys = sorted(train_reward.keys())
        ```

        Follow the `<analysis_skill>` format exactly for every section (Rewards tables;
        Trajectory Rewards; Divergent
        Trial Analysis; Complementary Failures; Failure Clusters; Root Causes;
        Mechanical/Infrastructure Errors).

        ## Failure-cluster scope discipline

        Keep diagnoses precise; split clusters with different failure mechanisms,
        calculations, populations, predicates, rounding, or counterfactuals.
        Prefer an independently evaluable correction with clear causal attribution.
        Choose the intervention mechanism only when the evidence supports it; frequency
        alone does not determine whether the correction belongs in guidance, a tool, or
        code. Related clusters may share a complete reusable repair contract with
        supporting methods, data loading, tests, wiring, and agent-facing text. Preserve
        each demonstrated mechanism when recommending that contract; do not require a
        narrower symptom patch first. Cross-pollination requires two evaluated,
        compatible changes.

        Preserve those boundaries in `Root Causes`: do not collapse distinct clusters
        into a broader tendency such as "the agent simplified the rules" or "the agent
        did not validate its answer." Use the good-vs-bad example in `<analysis_skill>`
        as the required level of causal granularity.

        Fill in every included section with real data. No placeholders.
        Return the complete markdown content as a string.
        """
        ...

    @hidden
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=100, cell_timeout=3600.0)))
    async def write_final_report(self, evolution_tree: EvolutionTree) -> str:  # pyright: ignore[reportReturnType]
        """Compose the final optimization report from the evolution tree.

        Use only ``evolution_tree`` for candidate history, rewards, analyses, and
        lineage. The node marked ``is_best`` is the winner. Each node's
        ``analysis`` contains its structured diagnosis; do not read round
        analysis files or candidate records separately.

        ```python
        nodes = evolution_tree.nodes
        best = next(node for node in nodes.values() if node.is_best)
        candidate = nodes[best.label].candidate.slim()
        analysis = nodes[best.label].analysis
        ```

        ## Steps
        1. Compare every node's candidate metadata, rewards, and available analysis.
        2. Build the lineage tree by following ancestor chains.
        3. Return the complete report as markdown with format:
           - Summary (baseline vs best rewards, rounds completed, total agents)
           - Reward Breakdown table (one row per agent, per-dimension columns)
           - Lineage Tree (ASCII tree with rewards and optimization type)
           - Round-by-Round Analysis (synthesize from per-agent analyses by generation)
           - Optimization Insights

        Fill in every section with real data. Every agent must appear in the lineage tree.
        Mark the best agent with * BEST.
        Return only the markdown content; the host writes it to the run directory.
        """
        ...

    # ------------------------------------------------------------------
    # Private helpers — concrete (no LLM, no evaluator)
    # ------------------------------------------------------------------

    def _init_structure(self) -> tuple[Path, Path, Path]:
        """Create the eval-and-optimize workspace directories; return (agents_dir, analysis_dir, results_dir)."""
        agents_dir = self._candidate_root
        analysis_dir = self.working_dir / "eval-and-optimize" / "analysis"
        results_dir = self.working_dir / "eval-and-optimize" / "results"
        agents_dir.mkdir(parents=True, exist_ok=True)
        analysis_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)
        return agents_dir, analysis_dir, results_dir

    def _detect_last_round(self) -> int | None:
        """Return the last completed round by scanning analysis files, or None if starting fresh."""
        analysis_dir = self.working_dir / "eval-and-optimize" / "analysis"
        if not analysis_dir.exists():
            return None
        rounds = []
        for f in analysis_dir.glob("round-*.md"):
            try:
                rounds.append(int(f.stem.split("-")[1]))
            except (IndexError, ValueError):
                continue
        return max(rounds) if rounds else None

    async def _roll_back_to(self, *, ctx: StrategyContext, from_round: int) -> None:
        """Roll back everything produced after *from_round* so the loop can re-enter cleanly.

        Which candidates those are comes from the stored records rather than a directory
        walk, so the rollback follows the entity contract rather than our own layout.
        Candidates are discarded, not deleted: the record and artifact both survive, and
        ``ctx.candidates()`` stops returning them. Evaluator scratch *is* removed, since
        it is keyed by label and the re-run would otherwise read a previous round's
        results. Build-rejection feedback is also removed for rolled-back rounds so it
        cannot steer a resumed proposer with stale evidence. Stale ``killed_generation``
        markers whose killing round was itself rolled back are cleared, or those survivors
        stay dead.
        """
        eo = self.working_dir / "eval-and-optimize"
        results_dir, analysis_dir = eo / "results", eo / "analysis"
        smoke_dataset_dir, smoke_results_dir = eo / "smoke-dataset", eo / "smoke-results"
        for candidate in await ctx.candidates():
            if candidate.generation > from_round:
                await ctx.discard_candidate(candidate)
                for scratch in (
                    *results_dir.glob(f"{candidate.label}-*"),
                    smoke_results_dir / candidate.label,
                    smoke_dataset_dir / candidate.label,
                ):
                    if scratch.is_dir():
                        shutil.rmtree(scratch)
            elif candidate.killed_generation is not None and candidate.killed_generation >= from_round:
                await ctx.update_candidate(candidate, killed_generation=None)

        for pattern in ("round-*.md", "round-*-goal.json"):
            for f in analysis_dir.glob(pattern):
                try:
                    n = int(f.stem.split("-")[1])
                except (IndexError, ValueError):
                    continue
                if n > from_round:
                    f.unlink()

        rejections_dir = eo / "rejections"
        for rejection_path in rejections_dir.glob("round-*.json"):
            try:
                n = int(rejection_path.stem.split("-")[1])
            except (IndexError, ValueError):
                continue
            if n > from_round:
                rejection_path.unlink()

    @staticmethod
    async def _record_baseline_validation(
        *, ctx: StrategyContext, baseline: Candidate, results: dict[str, EvaluationResult]
    ) -> None:
        """Record the baseline's validation reward, if this round actually measured one.

        Absent whenever the baseline was already scored before the crash that sent us
        here: `_ensure_baseline` keeps the existing baseline rather than minting a second,
        and `_evaluate_validation_candidates` only returns candidates it actually ran. A
        round-0 resume therefore has nothing to record, and indexing the map raised
        KeyError on a round-0 resume.

        Raises:
            ValueError: if the baseline measured here carries no objective metric.
                Every later comparison is against this one measurement, and no later
                gate notices its absence -- unmeasured candidates are mutually
                incomparable, so ranking becomes a no-op and the run pays for every
                round before reporting no winner.
        """
        measured = results.get(baseline.label)
        if measured is None:
            return
        reason = missing_objective_reason(measured.trials, measured.aggregate_metrics, ctx.objective_metrics)
        if reason is not None:
            raise ValueError(
                f"Baseline {baseline.label} produced no objective metric: {reason}. The run is scored against "
                "this measurement, so fix the evaluation before running again."
            )
        await ctx.record_reward(baseline, channel="validation", result=measured)

    async def _ensure_baseline(self, *, ctx: StrategyContext, config: EvolutionaryOptimizerConfig) -> None:
        """Create the baseline candidate unless this run already has one.

        A crash during round 0 leaves ``run.json`` behind but no round analysis, so the
        runner resumes and this branch runs again. Candidate ids are run-scoped handles, so a
        second commit mints a duplicate baseline that is re-evaluated, offered to the
        Proposer, and saved as a new local candidate.
        """
        if any(candidate.is_baseline for candidate in await ctx.candidates()):
            logger.info("[RESUME] baseline already committed; not creating a second one")
            return
        await self._create_baseline_agent(ctx=ctx, config=config)

    async def _create_baseline_agent(
        self,
        *,
        ctx: StrategyContext,
        config: EvolutionaryOptimizerConfig,
    ) -> Candidate:
        """Build the run's baseline: the agent under test, committed unchanged.

        An ordinary build of an ordinary Proposal — it is the baseline only because
        nothing precedes it. The architecture doc is generated afterwards, into the
        artifact the Candidate already addresses.
        """
        proposal = import_proposal("baseline: the agent under test, unchanged")
        builder = cast("type[roles.Builder]", resolve("builder", IMPORT))()
        baseline = await builder.build(ctx, proposal, generation=0)
        await self._generate_architecture_doc(ctx=ctx, agent_dir=ctx.candidate_dir(baseline), config=config)
        return baseline

    async def _load_round_analysis(
        self,
        *,
        analysis_dir: Path,
        round_num: int,
    ) -> str | None:
        """Return the cached analysis markdown for *round_num*, or None if absent."""
        path = analysis_dir / f"round-{round_num}.md"
        return path.read_text() if path.exists() else None

    def _format_evolution_table(self, evolution_tree: EvolutionTree) -> str:
        if not evolution_tree.nodes:
            return "(none yet — this is the first round)"
        return evolution_tree.to_markdown_table()

    async def _evaluate_agent(
        self,
        ctx: StrategyContext,
        candidate: Candidate,
        split: str,
        task_ids: list[str] | None = None,
        minimum_attempts: int | None = None,
    ) -> tuple[Candidate, EvaluationResult]:
        """Evaluate one candidate without letting an exhausted transport retry kill a round."""
        try:
            result = await ctx.evaluate(
                candidate,
                split=split,
                task_ids=task_ids,
                minimum_attempts=minimum_attempts,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if candidate.is_baseline:
                raise RuntimeError(
                    "Baseline evaluation failed after evaluator retries; rerun the same experiment directory to resume"
                ) from exc
            logger.exception(
                "Giving up evaluation for %s on %s after evaluator retries; retaining the optimization run",
                candidate.label,
                split,
            )
            result = EvaluationResult(
                id=f"{candidate.label}-{split}-evaluation-unavailable",
                metadata={"infrastructure_error": type(exc).__name__},
            )
        return (candidate, result)

    # ------------------------------------------------------------------
    # Private step methods — implementations
    # ------------------------------------------------------------------

    async def _generate_architecture_doc(
        self,
        *,
        ctx: StrategyContext,
        agent_dir: Path,
        config: EvolutionaryOptimizerConfig,
    ) -> None:
        """Ask the run's Builder to document *agent_dir*, unless it already is.

        The configured Builder, not the CodeEditBuilder: a Builder that writes no architecture doc
        must not have one written for it by a component the config did not name.
        """
        if (agent_dir / "architecture.md").exists():
            return
        await self._new_builder(ctx=ctx, dataset=ctx.datasets["train"], config=config).describe(agent_dir)

    async def _evaluate_validation_candidates(
        self,
        *,
        ctx: StrategyContext,
        candidates: list[Candidate],
    ) -> dict[str, EvaluationResult]:
        """Evaluate candidates on the validation split; skip any that already have a reward."""
        pending = [c for c in candidates if "validation" not in c.rewards]
        if not pending:
            return {}
        splits = frozenset({"validation"})
        restore_heldout_splits(self.working_dir, splits=splits)
        try:
            candidate_results = await asyncio.gather(*[self._evaluate_agent(ctx, c, "validation") for c in pending])
        finally:
            ensure_heldout_hidden(self.working_dir, splits=splits)
        return {candidate.label: result for candidate, result in candidate_results}

    def _check_proposer_builder_pairing(self, config: EvolutionaryOptimizerConfig) -> None:
        """Fail before the run spends anything if no proposal could ever be built.

        A Proposer emitting only kinds the Builder rejects produces empty rounds that
        look like a run doing work. Only checked when the Proposer declares what it
        emits; an undeclared one is still caught per proposal, a round at a time.
        """
        produces = cast("type[roles.Proposer]", resolve("proposer", config.proposer)).produces
        accepts = cast("type[roles.Builder]", resolve("builder", config.builder)).accepts
        if produces and not produces & accepts:
            raise ValueError(
                f"proposer {config.proposer!r} emits {sorted(produces)} but builder "
                f"{config.builder!r} accepts {sorted(accepts) or 'nothing'}; no proposal could be built"
            )

    async def _evaluate_train_candidates(
        self,
        *,
        ctx: StrategyContext,
        max_train_batch_tasks: int | None,
        train_batch_seed: int,
        survivors: list[Candidate],
        round_num: int,
    ) -> dict[str, EvaluationResult]:
        """Evaluate survivors on the train split.

        In full-dataset mode (``max_train_batch_tasks is None``) the eval set is
        identical every round, so a survivor's cached ``train_reward`` is reused and
        only survivors without one are evaluated. In batch mode the sampled batch
        changes per round, so cached rewards are not comparable within a round: every
        survivor is re-evaluated on the same freshly sampled batch.
        """
        dataset = ctx.datasets["train"]
        if max_train_batch_tasks is None:
            # Full-dataset mode: the eval set is identical every round, so evaluate only
            # survivors that lack a reward and reuse each survivor's cached train reward.
            pending = [s for s in survivors if "train" not in s.rewards]
            evaluated: list[tuple[Candidate, EvaluationResult]] = []
            if pending:
                evaluated = await asyncio.gather(*[self._evaluate_agent(ctx, c, "train") for c in pending])
            results = {candidate.label: result for candidate, result in evaluated}
            for survivor in survivors:
                if survivor.label in results:
                    continue
                if "train" not in survivor.rewards:
                    continue
                results[survivor.label] = EvaluationResult(
                    id=f"{survivor.label}-train",
                    aggregate_metrics=survivor.rewards["train"].metrics or {},
                    trials=list(survivor.rewards["train"].trials or []),
                )
            return results

        # Batch mode: the sampled batch changes per round, so a cached reward computed on
        # a different task set is not comparable within a round. Re-evaluate every survivor
        # on the same freshly sampled batch instead of reusing cached rewards.
        if max_train_batch_tasks <= 0:
            raise ValueError("max_train_batch_tasks must be positive or None")
        all_task_ids = sorted(task.id for task in dataset.list_tasks())
        if not all_task_ids:
            raise ValueError(f"No train tasks found in dataset {dataset.id!r}")
        rng = random.Random(train_batch_seed + round_num)
        batch_size = min(max_train_batch_tasks, len(all_task_ids))
        task_ids = sorted(rng.sample(all_task_ids, batch_size))
        evaluated = await asyncio.gather(*[self._evaluate_agent(ctx, c, "train", task_ids=task_ids) for c in survivors])
        return {candidate.label: result for candidate, result in evaluated}

    async def _analyze_round(
        self,
        *,
        analysis_dir: Path,
        dataset: Dataset,
        evaluations: dict[str, EvaluationResult],
        survivors: list[Candidate],
        round_num: int,
        config: EvolutionaryOptimizerConfig,
        evolution_tree: EvolutionTree,
        load_trace: TraceLoader,
        ethos_path: Path | None = None,
        dependency_context: TaskDependencyContext = empty_dependency_context,
    ) -> str:
        """Attach each survivor's analysis to its node and persist the merged report."""
        analysis_path = analysis_dir / f"round-{round_num}.md"
        if config.analyzer is None:
            # Still written, empty. This file is the strategy's resume marker as much as
            # its analysis: `_detect_last_round` globs for it, so skipping the write on a
            # diagnosis-blind run leaves a restart unable to tell which rounds finished —
            # it starts from zero and every earlier cohort stays alive in the store.
            analysis_path.parent.mkdir(parents=True, exist_ok=True)
            analysis_path.write_text("")
            return ""

        candidate_analyses = await asyncio.gather(
            *[
                get_component(
                    "root-cause-analyzer",
                    config.analyzer,
                    workspace=self.working_dir,
                    config=config.analyzer_config,
                    framework_skills_dirs=self._framework_skills_dirs,
                    load_trace=load_trace,
                    objective_metrics=config.objective_function,
                    regression_metrics=config.regression_metrics,
                ).run(
                    candidate=s,
                    dataset=dataset,
                    evaluation=evaluations[s.label],
                    peer_evaluations={k: v for k, v in evaluations.items() if k != s.label},
                    round_num=round_num,
                    ethos=ethos_path,
                    dependency_context=dependency_context,
                )
                for s in survivors
            ]
        )
        for survivor, candidate_analysis in zip(survivors, candidate_analyses, strict=True):
            evolution_tree.nodes[survivor.label].analysis = (
                candidate_analysis.model_dump(mode="json")
                if isinstance(candidate_analysis, BaseModel)
                else {"rendered": str(candidate_analysis)}
            )
        self._save_node_analyses(analysis_dir=analysis_dir, evolution_tree=evolution_tree)
        if analysis_path.exists():
            return analysis_path.read_text()

        analysis = await self.merge_analysis(evolution_tree, [survivor.label for survivor in survivors], round_num)
        analysis_path.parent.mkdir(parents=True, exist_ok=True)
        analysis_path.write_text(analysis)
        return analysis

    @staticmethod
    def _load_candidate_analyses(*, analysis_dir: Path) -> dict[str, Any]:
        """Load structured candidate analyses for tree construction."""
        path = analysis_dir / "candidate-analyses.json"
        if not path.exists():
            return {}
        analyses = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(analyses, dict):
            raise ValueError(f"Candidate analyses at {path} are not a mapping")
        return analyses

    @staticmethod
    def _save_node_analyses(*, analysis_dir: Path, evolution_tree: EvolutionTree) -> None:
        """Atomically checkpoint analyses so an interrupted write preserves the prior file."""
        analyses = {label: node.analysis for label, node in evolution_tree.nodes.items() if node.analysis is not None}
        path = analysis_dir / "candidate-analyses.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(analyses, indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    async def _propose_improvements(
        self,
        *,
        ctx: StrategyContext,
        candidates: list[Candidate],
        evolution_tree: EvolutionTree,
        round_num: int,
        phase: Literal["exploration", "exploitation"],
        config: EvolutionaryOptimizerConfig,
        max_proposals: int,
        dataset: Dataset | None = None,
        dependency_context: TaskDependencyContext | None = None,
        ethos_path: Path | None = None,
    ) -> list[Proposal]:
        """Run Proposer; return up to ``max_proposals`` build requests."""
        proposer = cast(
            roles.Proposer,
            ctx.component(
                "proposer",
                config.proposer,
                config=config.proposer_config,
                objective_metrics=config.objective_function,
                regression_metrics=config.regression_metrics,
                dataset=dataset,
                dependency_context=dependency_context,
                ethos=ethos_path,
            ),
        )
        return await proposer.run(
            candidates=candidates,
            evolution_tree=evolution_tree,
            round_num=round_num,
            max_proposals=max_proposals,
            hint=phase,
        )

    def _load_build_rejections(self, *, round_num: int) -> list[BuildRejection]:
        """Load build rejections through the current round for tree construction."""
        loaded: list[BuildRejection] = []
        rejections_dir = self.working_dir / "eval-and-optimize" / "rejections"
        for generation in range(1, round_num + 1):
            rejection_path = rejections_dir / f"round-{generation}.json"
            if not rejection_path.is_file():
                continue
            try:
                records = json.loads(rejection_path.read_text(encoding="utf-8"))
                rejections = [BuildRejection.model_validate(record) for record in records]
            except (OSError, TypeError, ValueError):
                logger.warning("Ignoring unreadable build-rejection feedback at %s", rejection_path)
                continue
            loaded.extend(rejections)
        return loaded

    async def _build_candidates(
        self,
        *,
        ctx: StrategyContext,
        dataset: Dataset,
        proposals: list[Proposal],
        generation: int,
        config: EvolutionaryOptimizerConfig,
        evolution_tree: EvolutionTree,
    ) -> list[Candidate]:
        """Build each proposal with the CodeEditBuilder and commit the ones that succeed.

        A failed build produces no Candidate at all: its forked directory is left behind
        as scratch, while a compact rejection record is retained for the next Proposer
        round. Committing only after the build validates still ensures there is no
        half-finished Candidate to resurrect on resume and no killed marker to write.

        The Builder owns the whole span, forking included, so every way a build can fail
        — an ancestor whose artifact has gone, a smoke eval that will not pass — arrives
        here the same way: the Builder raised. One bad proposal is not a reason to end a
        run that has already spent hours, so it is logged and dropped.
        """
        builder_cls = cast("type[roles.Builder]", resolve("builder", config.builder))
        buildable = [proposal for proposal in proposals if proposal.kind in builder_cls.accepts]
        for proposal in proposals:
            if proposal.kind not in builder_cls.accepts:
                logger.warning(
                    "No builder for a %r proposal: %r accepts %s. Dropping %r.",
                    proposal.kind,
                    config.builder,
                    sorted(builder_cls.accepts) or "nothing",
                    proposal.description,
                )

        outcomes = await asyncio.gather(
            *[
                self._new_builder(ctx=ctx, dataset=dataset, config=config).build(ctx, proposal, generation=generation)
                for proposal in buildable
            ],
            return_exceptions=True,
        )

        # Cancellation is not a build failure and must not be swallowed as one:
        # `CancelledError` derives from BaseException, so the filter below would let a
        # cancelled candidate through as if it had built, and it would go on to be
        # evaluated and ranked. Re-raise so the whole round unwinds instead.
        for outcome in outcomes:
            if isinstance(outcome, asyncio.CancelledError):
                raise outcome

        built: list[Candidate] = []
        rejections: list[BuildRejection] = []
        for proposal, outcome in zip(buildable, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                # `return_exceptions=True` means a failure arrives as a value, not a
                # raise. A build that never became a candidate is the one thing a run
                # cannot cheaply reproduce, so log the traceback and persist a compact
                # reason for the next Proposer round.
                logger.warning(
                    "Build failed for proposal %r — %s: %s",
                    proposal.description,
                    type(outcome).__name__,
                    outcome,
                    exc_info=outcome,
                )
                rejections.append(
                    BuildRejection(
                        generation=generation,
                        description=proposal.description,
                        error_type=type(outcome).__name__,
                        reason=str(outcome),
                        ancestor=proposal.ancestor,
                    )
                )
                continue
            built.append(outcome)
        if rejections:
            rejections_dir = self.working_dir / "eval-and-optimize" / "rejections"
            rejections_dir.mkdir(parents=True, exist_ok=True)
            rejection_path = rejections_dir / f"round-{generation}.json"
            rejection_path.write_text(
                json.dumps([rejection.model_dump(mode="json") for rejection in rejections], indent=2) + "\n",
                encoding="utf-8",
            )
            evolution_tree.add_rejections(rejections)
        return built

    def _terminator(self, ctx: StrategyContext, config: EvolutionaryOptimizerConfig) -> roles.Terminator:
        """Resolve this run's terminator, with the run's own convergence window."""
        assert config.terminator is not None
        return cast(
            "roles.Terminator",
            ctx.component(
                "terminator",
                config.terminator,
                config=config.terminator_config,
                min_rounds_before_stopping=config.min_rounds_before_stopping,
                objective_metrics=config.objective_function,
                regression_metrics=config.regression_metrics,
            ),
        )

    def _trajectory_scorer(self, ctx: StrategyContext, config: EvolutionaryOptimizerConfig) -> roles.TrajectoryScorer:
        """Resolve this run's trajectory scorer, with the run's own per-round task cap."""
        assert config.trajectory_scorer is not None
        return cast(
            "roles.TrajectoryScorer",
            ctx.component(
                "trajectory-scorer",
                config.trajectory_scorer,
                config=config.trajectory_scorer_config,
                max_trajectory_tasks=config.max_trajectory_tasks,
                framework_skills_dirs=self._framework_skills_dirs,
            ),
        )

    def _selector(self, config: EvolutionaryOptimizerConfig) -> roles.Selector:
        """Resolve this run's selector."""
        return get_component(
            "selector",
            config.selector,
            config=config.selector_config,
            objective_metrics=config.objective_function,
            regression_metrics=config.regression_metrics,
        )

    def _new_builder(
        self, *, ctx: StrategyContext, dataset: Dataset, config: EvolutionaryOptimizerConfig
    ) -> roles.Builder:
        """Resolve and construct this run's Builder, one per build.

        One instance per build because a Builder is stateful — the CodeEditBuilder holds a shell
        session and a todo list — and builds run concurrently.

        """
        return get_component(
            "builder",
            config.builder,
            workspace=self.working_dir,
            config=self._coder_config(config),
            framework_skills_dirs=self._framework_skills_dirs,
            evaluator=ctx.outcome_evaluator,
            dataset=dataset,
            ethos=ctx.ethos,
            source_path=config.source.source_path,
            entrypoint=config.source.entrypoint,
        )

    async def _finalize(self, *, evolution_tree: EvolutionTree, selector: roles.Selector) -> Candidate | None:
        """Pick the winner and write this strategy's own report; return the winner.

        Restoring held-out splits, copying the winner out, and closing the run entity
        are the runner's.
        """
        best = selector.winner([n.candidate for n in evolution_tree.nodes.values()], evolution_tree=evolution_tree)
        if best is None:
            logger.warning("[FINAL] no candidates to finalize")
            return None

        evolution_tree.mark_best(best.label)
        try:
            report = await self.write_final_report(evolution_tree)
            if not report or not report.strip():
                raise ValueError("Final report is empty")
            report_path = self.working_dir / "eval-and-optimize" / "OPTIMIZATION.md"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(report, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - the runner falls back to a compact summary
            logger.warning(f"[FINAL] Failed to write final report: {exc}")
        return best
