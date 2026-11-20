# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from nooa import hidden

# The proposal models are the only module-level interfaces generated code needs. The
# workspace is prepared by ``run`` before CodeAct starts, and the optimization cards are
# exposed through ``self.optimize``.
with hidden:
    import logging
    from pathlib import Path
    from typing import Any, ClassVar, get_args

    from nooa import Agent, CodeActStrategy, Context, strategy
    from nooa.agentdoc import doc, spec
    from nooa.agents import TokenBudgetSummarizer
    from nooa.config import CodeActConfig
    from nooa.config.summarizer_config import TokenBudgetConfig
    from pydantic import BaseModel, Field, field_validator

    from experimenter.entities import Candidate, Dataset, MetricTarget, Proposal
    from experimenter.experimenter import roles
    from experimenter.experimenter.components.evaluator.base import (
        TaskDependencyContext,
        empty_dependency_context,
    )
    from experimenter.experimenter.components.models import EvolutionTree, OptimizationType
    from experimenter.model_clients import get_component_model

    from .cards import Optimize
    from .task_shell import RemoteShellTools, task_shell_context_documentation

    logger = logging.getLogger(__name__)


#: What this Proposer produces and the built-in CodeEditBuilder accepts. An opaque
#: discriminator, not a global enumeration — it only has to match a Builder.
with hidden:
    CODE_CHANGE = "code-change"


class CodeChange(BaseModel):
    """The ``code-change`` payload schema, owned by this Proposer and the CodeEditBuilder.

    Nothing here belongs on ``Candidate``: it is what the Builder was *asked* to
    produce, which the committed Candidate keeps as ``generated_from`` provenance
    alongside the artifact it actually produced.
    """

    root_cause: str = Field(
        min_length=1,
        description=(
            "The diagnosed cause of poor performance from the analysis — WHY the agent fails, "
            "not what would fix it. Must complete: 'The agent underperforms because...' "
            "Do not mention the proposed change or any remedy here."
        ),
    )
    supporting_root_causes: list[str] = Field(
        default_factory=list,
        description="Atomic demonstrated mechanisms covered by the same reusable repair boundary.",
    )
    shared_contract: str | None = Field(
        default=None,
        description=(
            "Stable task-independent input/output contract for a reusable-component or consolidation change; "
            "None for a local repair."
        ),
    )
    expected_architecture: str | None = Field(
        default=None,
        description="Complete expected Mermaid architecture graph, with the proposed node and edge changes shown.",
    )
    optimization_type: OptimizationType
    task_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Distinct task ids from the analysis that most directly exercise this root cause — "
            "the concrete tasks the agent fails (or barely passes) for this reason. "
            "The coder uses these to validate the fix, so pick tasks whose failure "
            "evidence in the analysis is caused by `root_cause`. Repeated attempts do not "
            "establish generality; 2-3 distinct tasks is typical for a reusable change."
        ),
    )


class Improvement(BaseModel):
    """One proposed change, as the LLM returns it, before it becomes a Proposal."""

    ancestor: str = Field(description="Short Candidate handle from `survivors` to branch from, e.g. `agent-0`.")
    optimization: str = Field(
        min_length=1,
        description=(
            "Graph-level description of the change in terms of the architecture diagram: "
            "which node is added, removed, or modified; which edge changes; which prompt is rewritten. "
            "Must NOT reference source file paths, line numbers, or implementation details."
        ),
    )
    root_cause: str = Field(
        min_length=1,
        description=(
            "The diagnosed cause of poor performance from the analysis — WHY the agent fails, "
            "not what would fix it. Must complete: 'The agent underperforms because...' "
            "Do not mention the proposed change or any remedy here."
        ),
    )
    supporting_root_causes: list[str] = Field(
        default_factory=list,
        description="Atomic failure mechanisms grouped under this reusable repair boundary.",
    )
    shared_contract: str | None = Field(
        default=None,
        description="Task-independent component contract shared by the grouped mechanisms.",
    )
    expected_architecture: str = Field(
        min_length=1,
        description=(
            "Complete Mermaid flowchart expected after this change, based on the ancestor architecture. "
            "Show the proposed node and exact input/output edges. A mandatory stage must have no bypass edge."
        ),
    )
    optimization_type: OptimizationType
    task_ids: list[str] = Field(
        default_factory=list,
        description="Task ids whose failure evidence is caused by `root_cause`.",
    )

    @field_validator("expected_architecture")
    @classmethod
    def validate_expected_architecture(cls, value: str) -> str:
        """Require Mermaid source rather than prose or a fenced code block."""
        if not value.startswith("flowchart "):
            raise ValueError("expected_architecture must start with a Mermaid flowchart declaration")
        return value

    def as_proposal(self) -> Proposal:
        """The Layer A message a Builder receives, with this pair's payload inside it."""
        return Proposal(
            ancestor=self.ancestor,
            description=self.optimization,
            kind=CODE_CHANGE,
            payload=CodeChange(
                root_cause=self.root_cause,
                supporting_root_causes=self.supporting_root_causes,
                shared_contract=self.shared_contract,
                expected_architecture=self.expected_architecture,
                optimization_type=self.optimization_type,
                task_ids=self.task_ids,
            ).model_dump(),
        )


@hidden
class ProposerConfig(BaseModel):
    """Configuration for Proposer tuning parameters."""

    max_summary_tokens: int = Field(
        default=80_000,
        description="Max tokens the token-budget summarizer may use.",
    )


class CodeChangeProposer(Agent, roles.Proposer):
    """Propose the next round's isolated optimization candidates."""

    config_type = ProposerConfig

    name = "code-change"
    produces: ClassVar[frozenset[str]] = frozenset({CODE_CHANGE})
    remote_shell: RemoteShellTools | None

    def __init__(
        self,
        workspace: Path,
        config: ProposerConfig | None = None,
        objective_metrics: list[MetricTarget] | None = None,
        regression_metrics: list[MetricTarget] | None = None,
        dataset: Dataset | None = None,
        dependency_context: TaskDependencyContext | None = None,
        ethos: Path | None = None,
        **kwargs: Any,
    ):
        super().__init__(llm=kwargs.pop("llm", None) or get_component_model("code_change_proposer"), **kwargs)
        self._config = config or ProposerConfig()
        self._objective_metrics = objective_metrics or []
        self._regression_metrics = regression_metrics or []
        self._ethos = ethos.read_text(encoding="utf-8") if ethos is not None else None
        self._workspace_path = workspace.resolve()
        self.remote_shell = (
            RemoteShellTools(
                dataset=dataset,
                dependency_context=dependency_context or empty_dependency_context,
            )
            if dataset is not None
            else None
        )

        for field_name in ("role", "name", "config_type", "produces"):
            spec(type(self), field_name, hidden=True)

        self.optimize = Optimize()
        if self.remote_shell is not None:
            self.context["task_shell_tools"] = Context(task_shell_context_documentation(), prefix=True)
        TokenBudgetSummarizer.install(
            self,
            config=TokenBudgetConfig(max_tokens=self._config.max_summary_tokens),
        )

    @hidden
    async def run(
        self,
        *,
        candidates: list[Candidate],
        evolution_tree: EvolutionTree,
        round_num: int,
        max_proposals: int,
        hint: str | None = None,
    ) -> list[Proposal]:
        """Return up to max_proposals targeted improvement proposals.

        Args:
            candidates: current scored candidates eligible to be proposal ancestors.
            evolution_tree: complete history, lineage, and per-node analyses.
            round_num: the round these Proposals are for.
            max_proposals: maximum number of Proposals to return.
            hint: retained for the Proposer interface; stagnation is inferred from history.

        Returns:
            list[Proposal]: up to max_proposals build requests, each routed to a
            Builder by its ``kind``.

        """
        all_types = set(get_args(OptimizationType))
        proposal_survivors = [evolution_tree.nodes[candidate.label].candidate for candidate in candidates]
        survivor_context: list[dict[str, Any]] = []
        for candidate in proposal_survivors:
            arch_text = f"(architecture.md missing for {candidate.label})"
            meta = self._model_facing_metadata(candidate)
            try:
                arch_text = evolution_tree.read_candidate_file(candidate.label, "architecture.md") or arch_text
            except (OSError, ValueError):
                pass
            survivor_context.append(
                {
                    "handle": candidate.label,
                    "reward": candidate.rewards["validation"].metrics or {},
                    "trajectory_reward": candidate.rewards["validation-trajectory"].metrics or {},
                    "metadata": meta,
                    "architecture": arch_text,
                }
            )

        try:
            improvements = await self._run_with_context(
                evolution_tree=evolution_tree,
                optimization_types=sorted(all_types),
                survivors=survivor_context,
                cards_index=doc(self.optimize),
                max_proposals=max_proposals,
                objective_metrics=[t.model_dump() for t in self._objective_metrics],
                regression_metrics=[t.model_dump() for t in self._regression_metrics],
                ethos=self._ethos,
            )
            usable = self._usable_improvements(
                improvements,
                known_ancestors={c.label for c in proposal_survivors},
                allowed_types=all_types,
            )
            kept = self._validate_improvements(improvements=usable, max_proposals=max_proposals)
            return [improvement.as_proposal() for improvement in kept]
        finally:
            if self.remote_shell is not None:
                await self.remote_shell.close()

    @staticmethod
    def _model_facing_metadata(candidate: Candidate) -> dict[str, Any]:
        """Represent Candidate metadata using its run-scoped agent-N identity."""
        metadata = candidate.slim().model_dump(exclude={"run_id"})
        return metadata

    @staticmethod
    def _usable_improvements(
        improvements: list[Improvement], *, known_ancestors: set[str], allowed_types: set[str]
    ) -> list[Improvement]:
        """Keep the improvements a Builder could actually build, dropping the rest.

        Candidate ids are the model-facing agent-N handles. An unknown handle is rejected
        here rather than silently branching from a different candidate. ``optimization_type`` has
        twenty-one valid values, so a near-miss like "edit_method" for
        "edit_concrete_method" is equally possible.

        Both checks run *after* the CodeAct loop, so raising buys no retry: it unwinds
        through the strategy and ends a run that has already spent hours. Same policy as
        the Builder — one bad proposal is not a bad round.
        """
        usable: list[Improvement] = []
        for improvement in improvements:
            if improvement.ancestor not in known_ancestors:
                logger.warning(
                    "Dropping a proposal whose ancestor %r is not a survivor handle (%s): %s",
                    improvement.ancestor,
                    sorted(known_ancestors),
                    improvement.optimization,
                )
            elif improvement.optimization_type not in allowed_types:
                logger.warning(
                    "Dropping a proposal with unusable optimization_type %r (allowed: %s): %s",
                    improvement.optimization_type,
                    sorted(allowed_types),
                    improvement.optimization,
                )
            else:
                usable.append(improvement)
        if improvements and not usable:
            raise ValueError(
                f"None of the Proposer's {len(improvements)} improvements were usable: every one named "
                f"an ancestor outside {sorted(known_ancestors)} or a type outside {sorted(allowed_types)}"
            )
        return usable

    @staticmethod
    def _validate_improvements(*, improvements: list[Improvement], max_proposals: int) -> list[Improvement]:
        """Reject a malformed non-empty batch, and return the changes worth building.

        Deduplicates by optimization text and truncates to the round's budget — the cut
        falls on the kept list, since a surplus improvement past it may be the only
        usable one.

        A repeated ``optimization_type`` is fine (#1163): there are twenty-one of them and
        two genuinely different changes to the same method share one, so it is not
        evidence of a malformed batch. Duplicate *text* is, and is dropped below.
        """
        # An empty batch is a deliberate fixed point, not malformed output.  The
        # evolutionary strategy already treats it as a termination signal; rejecting
        # it here made that branch unreachable and forced the model to invent another
        # change after its evidence-backed root causes were exhausted.
        if not improvements:
            return []

        kept: list[Improvement] = []
        seen_descriptions: set[str] = set()
        for improvement in improvements:
            description = improvement.optimization.strip()
            if description in seen_descriptions:
                logger.warning("dropping improvement with duplicate optimization text: %r", description)
                continue
            seen_descriptions.add(description)
            kept.append(improvement)

        if not kept:
            raise ValueError(
                f"Proposer returned {len(improvements)} improvements, none of them usable; "
                "see the warnings above for why each was dropped"
            )

        # Truncate last: a surplus improvement past the cut may be the only usable
        # one, so the cut has to fall on the kept list rather than the raw one.
        if len(kept) > max_proposals:
            logger.warning(
                "Proposer returned %d usable improvements; keeping the first %d",
                len(kept),
                max_proposals,
            )
            kept = kept[:max_proposals]
        return kept

    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=20, cell_timeout=3600.0)))
    async def _run_with_context(
        self,
        evolution_tree: EvolutionTree,
        optimization_types: list[str],
        survivors: list[dict[str, Any]],
        cards_index: str,
        max_proposals: int,
        objective_metrics: list[dict[str, Any]],
        regression_metrics: list[dict[str, Any]],
        ethos: str | None,
    ) -> list[Improvement]:
        """Pick up to `max_proposals` targeted improvements grounded in root causes.

        Args:
        - evolution_tree (EvolutionTree): the complete, queryable lineage. Inspect
          `evolution_tree.nodes[handle]`. Each node has `candidate` with proposal
          provenance and every reward channel, plus `analysis` with structured train
          trial diagnoses, failure clusters, and peer comparisons when analyzed. Its
          `rejection_feedback` lists builds attempted from that candidate that failed
          before creating a child node. `unattributed_rejections` holds legacy records
          whose ancestor was not stored.
          Use `survivors()` for live branches.
        - optimization_types (list[str]): valid optimization types
        - survivors (list[dict]): each {handle, reward, trajectory_reward, metadata,
          architecture}; these are your branching candidates with their architecture.md
          already loaded
        - cards_index (str): pre-rendered `doc(self.optimize)` showing the card index.
          Load a specific card on demand via `print(doc(self.optimize.<name>))`.
        - max_proposals (int): max number of Improvements to return (typically 3)
        - objective_metrics (list[dict]): evaluator dimensions to improve
        - regression_metrics (list[dict]): evaluator dimensions to preserve
        - ethos (str | None): authoritative description of the agent's purpose, interface,
          tools, and intended boundaries
        Returns:
        - list[Improvement]: the prioritized portfolio of up to `max_proposals` Improvements

        ## Working level
        You are a graph-level architect. Ground architectural proposals in `ethos`, when present, the diagrams in
        `survivors[*].architecture`, and the ancestor's implementation. Inspect relevant
        source with `evolution_tree.list_candidate_files(handle)` and
        `evolution_tree.read_candidate_file(handle, relative_path)`. Read existing tools,
        methods, and skills to confirm the failure mechanism and capabilities to preserve.
        If a relevant file is truncated, request a larger `limit` or `limit=None`.
        Source inspection is read-only; the Builder implements the proposed change.
        Do not edit candidate files or ETHOS while proposing, or use ETHOS to encode the repair.

        ## Evidence use
        Each analyzed survivor's `evolution_tree.nodes[handle].analysis` contains its
        complete, lossless diagnosis. Work from each candidate's failure-classification
        root causes directly. Use affected tasks and matching per-trial analyses to understand the observed failure, trace
        evidence, and source-level explanation. Use peer comparisons and successful trials
        to identify counterexamples and capabilities worth preserving.

        Work from analysis toward history, then back to a better proposal. Make these
        steps visible in executable CodeAct code rather than relying on a tree printout:
        After inspecting survivor analyses, execute a CodeAct cell that stores the
        provisional hypotheses before iterating over historical nodes or reading
        their proposals. Do not mix the initial hypothesis step with the history audit.
        1. Start with each survivor's `evolution_tree.nodes[handle].analysis`. Read
           failure clusters, affected task ids, matching `trial_analyses`, and any
           `candidate.rewards['train'].trials`. Identify the still-observed mechanisms.
        2. For the most promising mechanisms, record provisional repair hypotheses
           in CodeAct as Python values:
           name the observed cause, task ids, intended behavioral contract, and a
           possible graph change. These are hypotheses, not final Improvements.
        3. Only then search `evolution_tree.nodes.items()` for prior attempts at each
           hypothesis. Compare intended behavior and tasks with
           `candidate.generated_from.payload`, including `shared_contract`, across
           every branch and optimization type. Inspect each parent's
           `rejection_feedback` for proposals that never produced a child. Inspect
           `evolution_tree.unattributed_rejections` for legacy failures. Use
           `lineage(handle)` and `children(parent_handle)` to find parents, siblings,
           and descendants.
        4. For a matching attempt, compare its validation, train, and available
           trajectory rewards with its parent. Inspect matching train trials and node
           analysis to see whether the original bug persisted, was partly corrected,
           or was replaced by a different bug. A failed final answer or killed node
           does not by itself show that the root-cause repair had no effect. Do not
           invent a causal explanation when trajectory or trial evidence is missing.
           If an attempted behavior helped on another branch, consider that ancestor.
        5. Revise the hypothesis using that evidence. The same rule may work better
           as a method, tool, prompt, or mandatory graph stage because these differ
           in when they run and whether the solver uses their result. If a prior tool
           was never called or its output was bypassed, an enforced handoff can be a
           meaningful new attempt even with the same applicability rule. Explain the
           changed execution path and why it should improve the observed trajectory.
           If the original bug persists despite correct execution, examine the rule's
           coverage or choose another mechanism. State uncertainty when the evidence
           does not distinguish those cases. Inspect the relevant train task environment
           before selecting the final ancestor, lever, and Improvement.
        6. Before returning, audit every final Improvement against the historical
           contracts and task ids once more. Return only changes with a concrete
           reason to improve on the prior attempt or a distinct unresolved cause.

        Do not first rewrite the inputs into one merged round analysis. Do not replace a
        root cause with its downstream wrong answer, a broad task-domain label, a list of
        different ways agents failed, or a proposed repair. Causes attached to the same task
        or symptom remain separate unless their analyses establish the same specific causal
        mechanism. Preserve the exact source causes in `supporting_root_causes`, preferably
        verbatim; the shorter `root_cause` may summarize them only without losing the
        behavior that makes the claim falsifiable.

        Before selecting a lever, inspect relevant task environments when
        `self.remote_shell` is available. Attach with
        `task_shell = await self.remote_shell.attach(task_id)`, inspect with
        `await task_shell.run(...)`, reuse that shell for the complete inspection, and call
        `await task_shell.close()` once the inspection is complete. Starting a replacement
        shell is expensive and time-consuming; do so only when the next check deliberately
        requires an untouched snapshot. Read the
        task-visible documentation and data directly relevant to the candidate repair;
        listing filenames alone is not inspection. Ground the choice in the contents that
        are actually present and whether the missing behavior is codable. For every prospective
        repair whose evidence concerns computation over structured inputs, inspect representative
        schema and rows from that task as well as the documentation that defines their meaning.
        Do not return such a repair until you have performed that inspection for the repair's
        own evidence; inspecting data for a different prospective repair does not satisfy this
        requirement. Do not hardcode task-specific evidence.

        Group related repairs around a cohesive task-independent capability with explicit
        contracts for its public methods. Shared data loading, schema normalization,
        rule matching, and aggregations may support several demonstrated mechanisms.
        A reusable class or module may expose multiple related operations; those operations
        need not be one function or share an identical failure mechanism. Preserve the
        distinct diagnoses in `supporting_root_causes` rather than claiming they are one cause.
        Count the causes that this capability completely addresses as covered in the portfolio;
        do not spend another slot restating them. Rejected builds may refine a change but
        are not new agent root causes.

        Bad: Three agents answer the same fee task incorrectly for three different reasons,
        so describe "incomplete fee handling" as one cause and propose a generic fee tool.

        Good: Keep "ignored a required applicability procedure", "semantic handoff omitted
        non-rate predicates", and "assumed the highest band was sufficient" as distinct
        causes. Inspect their task evidence, then define the public methods and integration
        of a reusable capability that addresses the supported mechanisms.

        ## Per-improvement requirements
        For each Improvement you propose:
        1. Identify a root cause or related causes from a survivor node's `analysis`
           that limit an active objective:
           the specific reason the agent underperforms, stated as a diagnosis ("The agent
           fails because X is absent / misconfigured / too vague"). Do NOT include the
           proposed remedy here — that belongs in `optimization`. If you cannot articulate
           the failure cause independently of the fix, drop the hypothesis.
        2. Pick the ancestor from `survivors` most affected by that root cause and set
           `ancestor` to its exact short `handle` (for example, `agent-0`).
        3. Choose a cohesive capability or behavior repair that completely addresses the
           diagnosed failure. Supporting methods, modules, shared data loading, caching,
           focused tests, wiring, and aligned agent-facing text belong to that repair.
           Prefer complete reusable calculations with semantic inputs over leaving the
           model to reconstruct data preparation or intermediate calculations on every call.
           Load the matching card with
           `doc(self.optimize.<name>)` and pick ONE optimization_type that the card covers,
           from `optimization_types`. The cards are authoritative for lever semantics.
           `add_tool` may introduce a cohesive collection of tools; one optimization type
           does not mean one callable. Specify each operation's contract and registration.
        4. Read the ancestor's architecture diagram and relevant tool, method, or skill
           source to confirm the current behavior and where the proposed change fits.
        5. Write `root_cause` as a pure diagnosis and `optimization` as the graph-level
           change. Preserve the evidence in `supporting_root_causes`; set `shared_contract`
           when one cohesive capability and its public method contracts own the related repairs.
           No file paths, line numbers, or code snippets.
        6. Set `expected_architecture` to the complete Mermaid flowchart you expect after
           this change. Start from the chosen ancestor's diagram in `survivors`, preserve
           the existing nodes and edges, and draw the proposed node and its required
           input/output edges. Make the new execution path and handoff unambiguous in
           node labels or Mermaid comments. Return only Mermaid source beginning with
           `flowchart`, without Markdown fences. For an edit, show the modified node
           and connections. If a new stage is mandatory, remove any edge that lets its
           downstream consumer bypass that stage; route non-applicable cases through
           the stage with an explicit no-op result. The graph must match `optimization`
           and `shared_contract`.
        7. Set `task_ids` to the tasks whose evidence supports this root cause. Pick 1-3 tasks
           the ancestor actually fails or barely passes; do not pad with unrelated passing tasks.

        ## Generalization and quality
        Visible tasks are evidence, not the full specification. The fix will be tested on
        hidden tasks with different inputs and edge cases. Do not hardcode task IDs, example
        values, keywords, or expected answers. Based on ETHOS, task-visible documentation,
        architecture, and evidence, cover all supported use cases that reasonably fall under
        the same root cause without bundling unrelated behavior.

        Focused does not mean a quick patch. Propose a complete, well-written,
        production-level agent change with a clear contract, reliable wiring, typed inputs
        and outputs where appropriate, and useful behavior under recoverable failures.

        ## Root-cause isolation
        Preserve distinct causal mechanisms as separate experiments. Root causes from
        separate analysis entries may share one Improvement only when their evidence
        establishes the same stable, executable repair contract. Preserve each source
        diagnosis in `supporting_root_causes` and its evidence in `task_ids`. After selecting
        that shared repair, do not propose another intervention for a task-specific
        restatement of the same contract.

        ## Metric contract
        - Optimize these objective metrics: `objective_metrics`. Every proposed change must
          have a concrete, evidence-based path to improving at least one of these dimensions.
        - Preserve these regression metrics: `regression_metrics`. They are guardrails, not
          proposal targets; ensure the objective improvement does not sacrifice them.
        - Evaluator metric values are authoritative. Do not invent an aggregate,
          scalarization, weighting, or threshold.

        ## Root-cause priority
        Rank the distinct addressable Root Cause sections before choosing the round's
        portfolio. Their order in node analyses is presentation, not priority: do not select
        a cause merely because it appears earlier. First group causes that share one stable
        repair contract and rank higher the group that affects more distinct tasks in the
        node analyses. For equal affected-task counts, address the easiest reliable fix first:
        prefer the lowest-complexity intervention with the shortest direct verification
        path. Return Improvements in this priority order so budget truncation retains the
        highest-impact, easiest changes.

        ## Scope discipline
        - Prefer an independently evaluable change with clear causal
          attribution; do not bundle unrelated behaviors.
        - Let the root cause and trace evidence choose both the scope and intervention.
          Frequency alone does not determine whether a correction belongs in guidance,
          a tool, or code.
        - Choose the repair boundary from the evidence. A complete reusable capability may
          cover related failures through supporting methods and aligned agent-facing text;
          do not require a narrower symptom patch as a prerequisite for proposing it.

        ## Branching rules
        - Branch from any survivor — usually the top scorer, but a lower-scoring
          ancestor is the right base when it uniquely passes tasks the top scorer fails.
        - If two survivors have complementary failures (each passes what the other
          fails), cross-pollinate only the already validated, compatible minimal
          changes. Do not merge unrelated fixes into a larger framework.

        ## Stagnation
        Use `evolution_tree.nodes` to determine whether recent generations have stopped making
        meaningful progress on the objective metrics. Normally choose the highest-priority
        actionable repair contracts. If progress has stagnated, broaden the hypotheses you
        consider while keeping every proposal grounded in an unresolved analyzed root cause.

        ## No-change decision
        Return `[]` when the survivor analyses identify no unresolved, evidence-backed root cause
        affecting an active objective for any survivor. Otherwise count the distinct unresolved,
        addressable repair groups before drafting Improvements. If that count is at least
        `max_proposals`, return exactly `max_proposals` Improvements. Return fewer only when the
        count itself is below the budget, and then return one Improvement for every addressable
        repair group. This is a budget-saturation rule, not survivor coverage: do not force
        one Improvement per survivor, and remain free to branch multiple Improvements from the
        ancestor best suited to their respective root causes. Return the resulting portfolio when
        at least one qualifying root cause exists; otherwise return `[]`.

        ## MANDATORY
        - Return exactly `max_proposals` Improvements when at least that many distinct,
          qualifying unresolved repair groups exist. Return one per qualifying repair group when fewer
          exist, and return `[]` only when none exist.
        - Each Improvement.ancestor MUST exactly equal one of `survivors[*].handle`.
        - Each Improvement.optimization_type MUST be in `optimization_types`.
        - Each Improvement must address a coherent diagnosed behavior. Combine implementation
          approaches and agent-facing text when required for that capability to work;
          `optimization_type` identifies the primary lever. Do not bundle unrelated fixes.
        - Do not propose exceptions, non-zero process exits, or withheld answers as normal
          agent behavior. The agent must complete and return its best available result.
        - `optimization` MUST be a graph-level description. Reject any draft that names a
          source file, line number, or code construct.
        """
        ...
