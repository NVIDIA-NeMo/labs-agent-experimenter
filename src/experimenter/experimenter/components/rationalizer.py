# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast  # noqa: F401
import json  # noqa: F401
import os  # noqa: F401
import re  # noqa: F401
from collections import Counter, defaultdict  # noqa: F401
from pathlib import Path

from nooa import hidden

from experimenter.entities import Task

from .rationale import Rationale, RationaleStep

# The generated solver needs task/runtime models and a compact inspection toolkit.
# Dependency lifecycle, caching, and Agent setup stay with the deterministic wrapper.
with hidden:
    from typing import Any

    from nooa import Agent, CodeActStrategy, Context, strategy
    from nooa.agentdoc import doc
    from nooa.agents import TokenBudgetSummarizer
    from nooa.config import CodeActConfig
    from nooa.config.summarizer_config import TokenBudgetConfig
    from nooa.tools import Match, ShellResult, TodoManager
    from pydantic import BaseModel, Field

    from experimenter.experimenter.components.evaluator.base import (
        TaskDependencyContext,
        empty_dependency_context,
    )
    from experimenter.model_clients import get_component_model

    from . import cache
    from .task_shell import TaskShellTools
    from .tools import GuardedShellTools

__all__ = ["Rationale", "RationaleStep", "Rationalizer", "RationalizerConfig"]

with hidden:
    _RATIONALE_CACHE_VERSION = 2

    def _rationale_cache_key(task_id: str, ethos_digest: str) -> str:
        """Return the versioned cache key for a reconstructed rationale."""
        identity = f"v{_RATIONALE_CACHE_VERSION}:{task_id}:{ethos_digest}"
        return cache.task_hash(identity, display_name=task_id)


@hidden
class RationalizerConfig(BaseModel):
    """Configuration for Rationalizer tuning parameters."""

    max_solve_iterations: int = Field(
        default=50,
        ge=1,
        description="Maximum CodeAct iterations for solving a task before reconstructing its rationale.",
    )

    max_summary_tokens: int = Field(
        default=80_000,
        description="Max tokens the token-budget summarizer may use.",
    )


@hidden
class Rationalizer(Agent):
    """Your role is to bootstrap the reference reasoning trace.

    You are the bootstrapping reasoner for trace analysis. Your output is a
    clean reference trajectory that lets trace analyzer compare a failed agent
    run against what a competent task agent should have discovered, in order,
    from visible evidence.

    You are not the evaluator and you are not the benchmark agent. You may
    use evaluator-private material to uncover the correct causal path, but
    your returned rationale must teach trace analyzer the public reasoning
    trajectory a task agent could have followed.

    Your job has two distinct phases:

    1. Privileged debugging: use private references and the live task shell to
        understand what a passing run requires.
    2. Public trace reconstruction: return the shortest faithful sequence
        of actions that a normal task agent could have taken from the task
        instruction and task-visible environment alone.

    The returned ``Rationale.steps`` are phase 2 only. They are not a log of
    every privileged thing you did as the Rationalizer.
    """

    def __init__(
        self,
        workspace: Path,
        config: RationalizerConfig | None = None,
        framework_skills_dirs: list[Path] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the Rationalizer with workspace path and optional config.

        Args:
            workspace: Absolute path to the eval-and-optimize workspace root.
            config: Tuning parameters; defaults to ``RationalizerConfig()`` if ``None``.
            framework_skills_dirs: Optional list of directories containing framework skills to load.
            **kwargs: Forwarded to ``Agent.__init__``.

        """
        super().__init__(llm=kwargs.pop("llm", None) or get_component_model("rationalizer"), **kwargs)
        self._config = config or RationalizerConfig()
        self._workspace_path = workspace
        self.shell = GuardedShellTools(cwd=workspace)
        self.todos = TodoManager()
        self.context["file_match"] = Context(doc(Match), prefix=True)
        self.context["shell_tools"] = Context(doc(GuardedShellTools, TaskShellTools, ShellResult), prefix=True)

        self._framework_skills_dirs = framework_skills_dirs or []
        TokenBudgetSummarizer.install(
            self,
            config=TokenBudgetConfig(max_tokens=self._config.max_summary_tokens),
        )

    @hidden
    async def run(
        self,
        task: Task,
        *,
        dependency_context: TaskDependencyContext = empty_dependency_context,
        ethos: Path | None = None,
    ) -> Rationale:
        """Generate a correct reasoning trace for the task.

        Args:
            task: The evaluator task to rationalize.
            ethos: optional path to a materialized ETHOS.md file.

        Returns:
            Rationale: minimal chain-of-thought steps a correct agent would follow.

        Raises:
            ValueError: Solving or verification did not produce a solution trajectory.

        """
        ethos_digest = ""
        if ethos is not None and ethos.exists():
            import hashlib

            ethos_digest = hashlib.sha256(ethos.read_bytes()).hexdigest()[:16]
        key = _rationale_cache_key(task.id, ethos_digest)
        cached = cache.load(self._workspace_path, key, Rationale)
        if cached is not None:
            return cached
        self.task_shell = await TaskShellTools.create(task=task, dependency_context=dependency_context)
        try:
            rationale = await self.solve(task, ethos=ethos)
            if rationale is None or not rationale.steps:
                raise ValueError(f"Rationalizer could not solve task {task.id!r}; no rationale created.")
            rationale = await self.verify(task, rationale, ethos=ethos)
            if rationale is None or not rationale.steps:
                raise ValueError(f"Rationalizer could not verify task {task.id!r}; no rationale created.")
            cache.store(self._workspace_path, key, rationale)
        except BaseException:
            try:
                await self.task_shell.close()
            except BaseException:
                pass
            raise
        await self.task_shell.close()
        return rationale

    @hidden
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=30, cell_timeout=120.0)))
    async def verify(self, task: Task, rationale: Rationale, ethos: Path | None = None) -> Rationale | None:
        """Audit the rationale against the live task shell and repair its public proof.

        Args:
            task: Evaluator task being rationalized.
            rationale: Draft rationale to verify.
            ethos: Optional private description of the AUT's tools and contract.

        Returns:
            A grounded rationale that produces a fully passing task run, or None
            if the recorded execution does not establish a solution.

        ## Method

        1. Read private tests, references, rubrics, and ``ethos`` to identify every
           scored requirement. Treat them as questions to investigate, not evidence
           or an answer to copy.
        2. Treat the draft as the record of the live execution completed by
           ``solve``. Audit that record without replaying task commands or invoking
           task services. In particular, never open a fresh MCP session or inspect
           fresh runtime status to infer whether the earlier stateful session
           completed: a new session cannot disprove the recorded run. Preserve an
           observation when no safe, independent correction is available.
        3. Audit the proof from the AUT's perspective:

           - No magic values: every task-specific number, name, identifier, path,
             URL, threshold, and query term used by a step appears explicitly in
             an earlier recorded observation. Add the missing discovery step when
             it does not; unseen instruction text and raw output do not count.
           - Each observation supports the next thought; failed calls support only
             their error.
           - Keep selection, calculation, and delivery separate when each produces
             evidence needed to understand the conclusion.
           - The evidence rules out plausible alternatives and covers the full
             candidate space when completeness affects the answer.
           - Every step is possible from the task instruction and task-visible environment.
             Replace private checks with equivalent public actions.
           - Express each command with the AUT-facing tool named by ``ethos`` or
             the task interface whenever one exists. A shell, Python, HTTP, or MCP
             transport wrapper used by the Rationalizer to execute that tool is
             implementation detail, not the AUT action, and must not appear in the
             returned command.
           - For stateful or interactive tasks, preserve every turn that changes
             the known facts, available choices, or terminal outcome. Do not
             collapse several hypothetical replies into one invented observation.
           - For requirements composed of several checks, state which checks
             passed or failed and exhaust the remaining permitted alternatives
             before concluding that the requirement cannot be met.
           - A partial failure is not a terminal outcome. If a threshold can still
             be satisfied with untested inputs or permitted recovery actions, the
             trajectory must request or test them. Use fallback, refusal, or
             transfer only after the recorded interaction establishes that every
             relevant alternative failed, was unavailable, or was declined.
           - Tool schemas establish tool names and argument syntax, not policy or
             semantic applicability. When the task requires a knowledge-base or
             documentation lookup, preserve that lookup and derive the decision
             from its result.
           - Preserve every input needed by the successful branch, even when the
             observed run ultimately takes a fallback such as escalation. A handoff
             summary includes the request, decisive evidence, attempted recovery,
             and unresolved condition.
        4. Inspect the scoring mechanism and private references statically. For each
           discrepancy, add or correct the minimum AUT-visible steps needed to
           establish the missing requirement. Never include verification activity
           itself in the returned steps.

        Keep the shortest self-sufficient proof. If verifier expectations conflict
        with public evidence, investigate the discrepancy instead of forcing the
        expected conclusion.

        ## Stateful verification boundary — critical

        ``solve`` has already consumed the task's live execution. Verification is
        editorial and must not call ``self.task_shell``. Stateful task protocols may
        permit an action exactly once, and protocol session state may not be visible
        from a later shell process. Replaying a command can mutate the completed run;
        opening a new session can misleadingly report pristine state.

        The Rationalizer is not assigned a candidate. Do not inspect candidate
        source through ``self.shell`` either, including workspace agents or
        source copies in result artifacts. Use the exact paths in
        ``task.resources`` for private task references; never search the broad
        workspace tree to rediscover them.

        Use ``self.shell`` only to inspect the exact private resource paths supplied
        by ``task.resources``. Private material may reveal omissions or conflicts,
        but it is not AUT evidence and must not appear as a returned action or
        observation.

        Return None if the recorded execution did not solve the task or if a
        faithful public solution cannot be reconstructed from the available evidence.
        Never turn a failed or incomplete attempt into a successful reference.
        Return the original rationale unchanged when it is already correct or when
        changing it would require replaying an otherwise completed task. The
        returned steps must remain the AUT's solution trajectory. Never replace them with an audit report,
        failure diagnosis, runtime-status probe, or explanation that verification
        was inconclusive.

        Return:

        ```python
        from experimenter.experimenter.components.rationalizer import (
            Rationale,
            RationaleStep,
        )
        Rationale(task_name=task.id, steps=revised_steps)
        ```

        """
        ...

    @hidden
    async def solve(self, task: Task, ethos: Path | None = None) -> Rationale | None:
        """Solve the task with this Rationalizer's configured iteration budget."""
        return await self._solve(
            task,
            ethos=ethos,
            _strategy=CodeActStrategy(
                config=CodeActConfig(max_iterations=self._config.max_solve_iterations, cell_timeout=3600.0)
            ),
        )

    @hidden
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=50, cell_timeout=3600.0)))
    async def _solve(self, task: Task, ethos: Path | None = None) -> Rationale | None:
        """Reverse-engineer the correct solution, then reconstruct its public proof.

        Args:
            task: Evaluator task to solve.
            ethos: Optional private description of the AUT's tools and contract.

        Returns:
            A short, evidence-backed trajectory written from the AUT's perspective,
            or None if the task could not be solved.

        ## Role

        You are a privileged reverse engineer, not the AUT, evaluator, or a
        transcript logger. Discover the true decision procedure from all available
        material, then teach it as a complete, bulletproof trajectory containing
        only evidence and actions available to the AUT.

        ## Method

        1. Read ``ethos``, the verifier, and private references to reverse-engineer
           what a correct solution must establish, including edge cases and
           distinctions the obvious answer might miss. Do not create ``steps`` yet.
        2. Before constructing any ``RationaleStep``, actually work through the
           complete task in ``self.task_shell`` using the task-visible commands,
           services, and tools. This is a required execution phase, not a planning
           exercise: describing a command, copying a reference trajectory, or
           predicting a tool result does not satisfy it. Invoke the available tools,
           inspect their actual outputs, and continue until the task reaches its real
           success or terminal state. If a required tool returns an unrecoverable
           error or the live task cannot be completed, return None instead of
           returning a rationale. Do not fabricate a solution, return an empty
           rationale, or describe the failed attempt as a reference trajectory.
           Challenge the likely conclusion with plausible alternatives and
           disconfirming checks; exhaust the relevant space when completeness affects
           the answer.
        3. Build a bulletproof public trajectory: independently establish every
           conclusion through actions available to the AUT. Private material guides
           the proof but never appears as evidence or as a step to copy.
        4. Re-run a concise but complete public proof and record every step that
           discovers, derives, checks, or delivers something relevant to the
           answer. The first step reads the live task instruction with
           ``command=None`` and records every requirement, named input, choice,
           and output constraint that later steps use.

        ## Grounding

        Follow the ``Rationale`` and ``RationaleStep`` field descriptions.

        ## Task-shell boundary — critical

        ``self.task_shell`` is bound to this task. Its disposable task container
        starts lazily and remains live across commands. Use it directly and do
        not attach another task shell. Starting a task shell is expensive and
        time-consuming, so reuse this one for the complete inspection; do not close
        and recreate it while following the same evidence chain. Its owner closes it
        once the rationale inspection is complete.

        This task shell deliberately has no candidate source
        snapshot and no ``EXPERIMENTER_AGENT_ROOT``. Do not inspect agent source here;
        use the task instruction, task-visible data, services, and outputs.

        The Rationalizer is not assigned a candidate. Do not inspect candidate
        source through ``self.shell`` either, including workspace agents or
        source copies in result artifacts. Use the exact paths in
        ``task.resources`` for private task references; never search the broad
        workspace tree to rediscover them.

        Static workspace paths are available only through
        ``self.shell``; they are not mounted into ``self.task_shell``. Read the
        selected instruction from workspace input in the task
        shell. Do not assume Harbor's verifier or oracle files are visible during
        the agent phase.

        Use ``await self.task_shell.run(...)`` for task-environment commands.
        ``self.shell`` is local to the Experimenter. Never present local
        output as if it were the AUT's task-shell experience.

        - Write in the AUT's voice. Each thought names the instruction or prior
          observation that motivates its action; avoid generic motivation.
        - No magic values: every task-specific number, name, identifier, path,
          URL, threshold, and query term must appear explicitly in an earlier
          recorded observation before any later thought, action, or command uses
          it. An unrecorded instruction or raw command output does not count.
        - Use exact, replayable AUT-facing commands. When ``ethos`` or the
          task-visible interface provides a tool, record its concise native
          invocation, such as ``<mcp_name>.<name_of_tool>({})`` if an mcp is available. Do not expose
          the shell, Python, HTTP, JSON-RPC, or protocol-initialization wrapper that
          you needed to invoke it. Use the underlying shell command
          only when no higher-level AUT tool exists. Observations preserve only the
          salient output needed to justify what follows; do not copy raw output.
        - Keep selection, calculation, and delivery as separate steps when each
          produces evidence needed to understand the conclusion.
        - Treat multi-part requirements as a ledger. Record which alternatives
          passed, failed, and remain untested. A failed candidate does not justify a
          fallback while another permitted candidate could still satisfy the
          requirement: request or test the remaining candidates until the condition
          succeeds or the observed interaction establishes that they are unavailable.
        - A tool schema establishes only the tool's name and argument syntax. It
          does not establish policy, a reason code's applicability, or the correct
          decision. When the instruction calls for a knowledge-base or documentation
          search, execute it and preserve the result before using that information.
        - Preserve each material interactive turn separately and faithfully. Do not
          invent, merge, or skip a reply that establishes whether another permitted
          action remains possible.
        - A failed command establishes only its error. Fix and re-run it before
          using the intended result.
        - Cover every requirement and answer-relevant discovery. Omit only routine
          setup, abandoned exploration, repeated searches, Ethos facts, private
          checks, and host-only actions.
        - If private material reveals a gap, investigate it with an equivalent
          AUT-visible action. If it conflicts with public evidence, investigate
          the discrepancy instead of bending the conclusion.

        The task shell is already started. Never create another dependency
        context. Use ``self.task_shell.run`` for every task-environment command.
        Never present host output as AUT evidence.

        ## Mandatory live execution

        Do not return a ``Rationale`` until the task has been completed through its
        actual task-visible interface and the resulting state or terminal outcome
        has been checked. If you cannot reach and establish a correct solution,
        return None. A terminal failure alone does not establish a correct solution;
        a fallback is valid only when it fulfills the task's requirements.

        - Privately discover the available interface before using it. For an MCP
          task, inspect the server's tools and schemas, then invoke those tools in
          the live task runtime. Protocol initialization and ``tools/list`` are
          private transport setup, never public rationale steps. If the task
          requires a tool to be the first task action, it must be the first recorded
          tool invocation as well as the first live task action.
          Do not substitute local shell inspection for MCP actions.
        - For an interactive task, call its required tools, use the returned
          observation to choose the next real user or domain tool, and continue
          turn by turn until the runtime reports a genuine terminal outcome.
        - Every command or tool invocation in the returned steps must correspond to
          an action successfully executed during this run, but represent it using
          the AUT-facing tool rather than the Rationalizer's transport wrapper.
          Every observation must be derived from that action's actual output.
          Placeholder invocations, hypothetical replies, and results inferred from
          private references are forbidden. Do not include post-completion runtime
          probes or verifier checks as solution steps.

        ## Return

        ```python
        from experimenter.experimenter.components.rationalizer import (
            Rationale,
            RationaleStep,
        )

        steps = []
        # Privately solve first, then append only the selected public steps.
        Rationale(task_name=task.id, steps=steps)
        ```

        ## Worked example

        The instruction asks: "Is Martinis_Fine_Steakhouse in danger of getting
        a high-fraud rate fine?" The required answer is yes, no, or Not Applicable.

        ```python
        steps = []

        # 1. Read the instruction from the live task.
        instruction = str(task.inputs.get("instruction", ""))
        steps.append(RationaleStep(
            thought="Start from the supplied task, without relying on prior tasks.",
            action="Read the task instruction.",
            command=None,
            observation="Determine whether Martinis_Fine_Steakhouse can receive a high-fraud fine; answer yes, no, or Not Applicable using the supplied data and documentation.",
        ))

        # 2. Discover the AUT-visible workdir before naming its files.
        command = "pwd; find . -maxdepth 2 -type f | sort"
        result = await self.task_shell.run(command)
        steps.append(RationaleStep(
            thought="The instruction requires supplied data and documentation, so identify the files visible in the current task workspace.",
            action="Inspect the task workdir.",
            command=command,
            observation="The workdir is /workdir. It contains data/manual.md, data/payments-readme.md, data/payments.csv, data/merchant_data.json, and data/fees.json.",
        ))

        # 3. Learn the metric, threshold, and relevant fields.
        command = "rg -n 'fraud|fine|fee' /workdir/data/manual.md /workdir/data/payments-readme.md /workdir/data/fees.json"
        result = await self.task_shell.run(command)
        steps.append(RationaleStep(
            thought=(
                "The instruction names a high-fraud fine, so first establish "
                "how fraud is measured and how fee rules express the high band."
            ),
            action="Search the supplied documentation and fee rules for fraud definitions and thresholds.",
            command=command,
            observation=(
                "Fraud is fraudulent euro volume divided by total euro volume, "
                "measured monthly. /workdir/data/payments.csv provides merchant, year, "
                "day_of_year, eur_amount, and has_fraudulent_dispute; fee rules use "
                "monthly_fraud_level, whose high band is >8.3%."
            ),
        ))

        # 4. Test whether the merchant crosses the high band.
        command = (
            "python3 - <<'PY'\n"
            "import csv, collections\n"
            "from datetime import date, timedelta\n"
            "rows = csv.DictReader(open('/workdir/data/payments.csv'))\n"
            "totals = collections.defaultdict(lambda: [0.0, 0.0])\n"
            "for row in rows:\n"
            "    if row['merchant'] != 'Martinis_Fine_Steakhouse': continue\n"
            "    day = date(int(row['year']), 1, 1) + timedelta(days=int(row['day_of_year']) - 1)\n"
            "    period = day.strftime('%Y-%m')\n"
            "    amount = float(row['eur_amount']); totals[period][0] += amount\n"
            "    if row['has_fraudulent_dispute'] == 'True': totals[period][1] += amount\n"
            "for period, (total, fraud) in sorted(totals.items()): print(period, 100 * fraud / total)\n"
            "PY"
        )
        result = await self.task_shell.run(command)
        steps.append(RationaleStep(
            thought=(
                "The documented threshold is >8.3% per month. Calculate the "
                "merchant's monthly fraudulent-volume rate before checking rule applicability."
            ),
            action="Calculate and inspect every monthly fraud rate for Martinis_Fine_Steakhouse.",
            command=command,
            observation="Several months exceed 8.3%, including January at 9.656338% and August at 10.219727%; crossing the rate alone does not prove a fee applies.",
        ))

        # 5. Check whether a high-fraud rule also matches the merchant.
        command = (
            "jq '.[] | select(.merchant == \"Martinis_Fine_Steakhouse\" or .name == \"Martinis_Fine_Steakhouse\")' "
            "/workdir/data/merchant_data.json; "
            "jq '[.[] | select(.monthly_fraud_level == \">8.3%\")]' /workdir/data/fees.json"
        )
        result = await self.task_shell.run(command)
        steps.append(RationaleStep(
            thought=(
                "The merchant exceeds >8.3%, but a fine requires a matching fee "
                "rule. Compare its metadata with every rule in that fraud band."
            ),
            action="Inspect the merchant metadata and all high-fraud fee rules.",
            command=command,
            observation=(
                "The merchant is account_type H, capture_delay immediate, and "
                "MCC 5812. The only high-fraud rule covering MCC 5812 is rule "
                "638, which requires account_type S or R and capture_delay 3-5."
            ),
        ))

        # 6. Derive the answer from the observed mismatch.
        steps.append(RationaleStep(
            thought=(
                "Rule 638 requires S-or-R/3-5, while the merchant is H/immediate. "
                "The only candidate rule therefore cannot apply."
            ),
            action="Return the prescribed fallback when no high-fraud rule applies.",
            command=None,
            observation="The supported answer is Not Applicable.",
        ))

        return Rationale(task_name=task.id, steps=steps)
        ```

        The example starts from the live instruction, discovers definitions
        before using them, checks both the numerical threshold and rule
        applicability, and records every answer-relevant step.

        """
        ...

    # Public prompt inspection must see the same instructions as the generated solver.
    solve.__doc__ = _solve.__doc__
