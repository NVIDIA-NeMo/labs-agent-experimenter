# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The experiment runner — the composition root.

It does three things: **prepare inputs → run one strategy → persist the result.**
Inputs are an agent directory, an optional Ethos, and the eval datasets.
The runner persists the configured strategy's result.

The runner is the only code that holds an
:class:`~experimenter.experimenter.experimenter_backend.ExperimenterBackend`.
Everything a strategy is allowed to reach goes through the
:class:`~experimenter.experimenter.context.ExperimentContext` it builds.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import (
    Candidate,
    Dataset,
    DatasetRef,
    ExperimentRun,
)
from experimenter.experimenter.components.evaluator.factory import (
    DatasetFactory,
    EvaluatorFactory,
)
from experimenter.experimenter.components.holdout_utils import (
    restore_heldout_splits,
)
from experimenter.experimenter.context import RUN_LAYOUT, ExperimentContext
from experimenter.experimenter.experimenter_backend import (
    ExperimenterBackend,
    load_candidate,
)
from experimenter.experimenter.reporting import RunReporter
from experimenter.experimenter.result import ExperimenterResult
from experimenter.experimenter.roles import Strategy

logger = logging.getLogger(__name__)

#: Names the winner's artifact must not carry into the user's workspace, named by the
#: owner that generates them rather than as one flat list — a third-party strategy's
#: real output has to survive this, and it cannot if the reason for each entry is lost.
_STRATEGY_ARTIFACTS = frozenset({"architecture.md"})
_EVALUATOR_ARTIFACTS = frozenset({"harbor_wrapper.py", "dind_environment.py"})


@dataclass(frozen=True)
class PreparedInputs:
    """Everything the strategy runs against, after the runner has materialized it."""

    agent_dir: Path
    agent_name: str
    ethos: Path | None
    datasets: dict[str, Dataset]


def load_run_checkpoint(root: Path) -> ExperimentRun | None:
    """Read and validate current records without changing lifecycle or artifacts."""
    run_path = root / "eval-and-optimize" / "run.json"
    if not run_path.exists():
        if any((run_path.parent / "candidates").glob("*.json")):
            raise ValueError(
                f"{run_path} is missing, but candidate records still exist; restore it or use a fresh directory."
            )
        return None
    try:
        existing = ExperimentRun.model_validate_json(run_path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'record'}: {error['msg']}"
            for error in exc.errors(include_url=False, include_input=False)
        )
        raise ValueError(
            f"Existing run checkpoint {run_path} is invalid or incompatible with this version. "
            "Complete the run with the version that created it, restore a valid checkpoint, "
            f"or use a fresh experiment directory. Validation errors: {details}"
        ) from exc
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Existing run checkpoint {run_path} is unreadable or invalid; restore it or use a fresh directory."
        ) from exc
    for path in sorted((run_path.parent / "candidates").glob("*.json")):
        candidate = load_candidate(path)
        if candidate.run_id != existing.id:
            raise ValueError(f"Candidate {candidate.label!r} belongs to run {candidate.run_id!r}, not {existing.id!r}.")
    return existing


def validate_existing_run(*, root: Path, strategy_name: str, supports_resume: bool) -> ExperimentRun | None:
    """Reject incompatible state before creating traces or preparing inputs."""
    existing = load_run_checkpoint(root)
    if existing is None:
        return None
    if existing.status == "completed":
        raise ValueError(f"Run {existing.id!r} already completed; use a fresh experiment directory.")
    if existing.strategy != strategy_name:
        raise ValueError(f"Run {existing.id!r} uses strategy {existing.strategy!r}, not {strategy_name!r}.")
    if not supports_resume:
        raise ValueError(f"Strategy {strategy_name!r} does not support resume; use a fresh experiment directory.")
    return existing


class ExperimentRunner:
    """Wires one run up and calls it in order.

    Args:
        backend: The run's data-access backend. Not shared with the strategy.
        strategy: The optimization strategy to run.
        config: Resolved run configuration.
        root: Working directory for run artifacts.
        agent: Baseline agent — a local directory or a git ``url@ref``.
        ethos: Optional URI of a markdown description of the agent under test.
        train_dataset: Dataset reference the strategy develops against.
        validation_dataset: Dataset reference the winner is selected on.
        reporter: Optional human narration sink.
    """

    def __init__(
        self,
        *,
        backend: ExperimenterBackend,
        strategy: Strategy,
        config: EvolutionaryOptimizerConfig,
        root: Path,
        agent: str | Path | None,
        ethos: str | None = None,
        train_dataset: DatasetRef,
        validation_dataset: DatasetRef,
        candidate_root: Path | None = None,
        reporter: RunReporter | None = None,
    ) -> None:
        if agent is None:
            raise ValueError("Agent source is required.")
        self._backend = backend
        self._strategy = strategy
        self._config = config
        self._root = root.resolve()
        self._candidate_root = (candidate_root or self._root / "eval-and-optimize" / "agents").resolve()
        self._agent = agent
        self._ethos = ethos
        self._train_dataset = train_dataset
        self._validation_dataset = validation_dataset
        self._reporter = reporter
        # One object for the whole run, so every component runs on the tiers the run
        # record reports and not on whatever the environment says at each construction.
        self._eo = self._root / "eval-and-optimize"

    async def run(self) -> ExperimenterResult:
        """Prepare inputs, run the strategy, then persist the outcome."""
        existing = self._validate_existing_run()
        self._candidate_root.mkdir(parents=True, exist_ok=True)
        for subdir in ("analysis", "results"):
            (self._eo / subdir).mkdir(parents=True, exist_ok=True)
        evaluator = EvaluatorFactory().build_evaluator(
            "remote-harbor", self._config.outcome_evaluator_config, experiment_dir=self._root
        )
        inputs = await self._prepare_inputs()
        run, resuming = await self._open_run(inputs, existing)
        ctx = ExperimentContext(
            backend=self._backend,
            run=run,
            root=self._root,
            candidate_root=self._candidate_root,
            agent_dir=inputs.agent_dir,
            ethos=inputs.ethos,
            datasets=inputs.datasets,
            evaluator=evaluator,
            resuming=resuming,
            reporter=self._reporter,
            objective_metrics=self._config.objective_function,
            regression_metrics=self._config.regression_metrics,
        )
        if resuming:
            await self._seed_narration_baseline(ctx)

        # Finalizing is inside the handler, not after it. It resolves the winner's
        # artifact, copies it out and persists the result — any of which can fail — and
        # if it did, the run entity stayed `running` forever with no result written,
        # while the work had actually finished.
        try:
            winner = await self._strategy.run(ctx)
            return await self._finalize(ctx, run, inputs, winner)
        except Exception:
            run.status = "failed"
            await self._backend.update_run(run=run)
            raise

    # -- Prepare -------------------------------------------------------------

    async def _prepare_inputs(self) -> PreparedInputs:
        """Materialize the supplied agent and nonempty train/validation datasets."""
        dataset_factory = DatasetFactory()
        train_ref, validation_ref = self._train_dataset, self._validation_dataset

        datasets: dict[str, Dataset] = {
            "train": dataset_factory.build_dataset(
                "remote-harbor",
                train_ref,
                allow_empty=False,
            ),
            "validation": dataset_factory.build_dataset(
                "remote-harbor",
                validation_ref,
                allow_empty=False,
            ),
        }

        agent_ref = self._agent
        if agent_ref is None:
            raise ValueError("Agent source is required")
        agent_dir = self._eo / "source-agent"
        await self._backend.get_agent_code(
            agent=agent_ref,
            dest=agent_dir,
            clone_depth=self._config.source.clone_depth,
        )

        ethos: Path | None = None
        if self._ethos is not None:
            ethos = await self._backend.get_ethos(
                ethos=self._ethos,
                dest=self._root / "ETHOS.md",
            )

        return PreparedInputs(
            agent_dir=agent_dir,
            agent_name=str(agent_ref),
            ethos=ethos,
            datasets=datasets,
        )

    def _validate_existing_run(self) -> ExperimentRun | None:
        return validate_existing_run(
            root=self._root,
            strategy_name=self._strategy.name,
            supports_resume=self._strategy.supports_resume,
        )

    async def _open_run(self, inputs: PreparedInputs, existing: ExperimentRun | None) -> tuple[ExperimentRun, bool]:
        if existing is not None:
            logger.info(f"[RESUME] re-opening run {existing.id}")
            existing.status = "running"
            await self._backend.update_run(run=existing)
            return existing, True
        run = ExperimentRun(
            id=str(uuid4()),
            agent=inputs.agent_name,
            strategy=self._strategy.name,
            config_snapshot=self._config.model_dump(mode="json"),
            status="running",
        )
        return await self._backend.create_run(run=run), False

    async def _seed_narration_baseline(self, ctx: ExperimentContext) -> None:
        """Point the reporter's delta at the baseline it will not see re-evaluated.

        On resume the baseline is not scored again, so without this the first newly
        evaluated candidate becomes the delta reference and every later delta is
        measured against the wrong thing. Narration only; never fails a run.
        """
        if self._reporter is None:
            return
        try:
            baseline = next((c for c in await ctx.candidates() if c.ancestor is None), None)
        except Exception as exc:  # noqa: BLE001 - narration must never fail the run
            logger.debug(f"[RESUME] could not seed the narration baseline: {exc}")
            return
        if baseline is not None and baseline.rewards["validation"].metrics:
            self._reporter.seed_baseline(baseline.rewards["validation"].metrics or {})

    # -- Persist results -------------------------------------------------

    async def _finalize(
        self,
        ctx: ExperimentContext,
        run: ExperimentRun,
        inputs: PreparedInputs,
        winner: Candidate | None,
    ) -> ExperimenterResult:
        """Close the run out: report, workspace copy, and terminal result."""
        restore_heldout_splits(self._root)
        report_path = self._eo / "OPTIMIZATION.md"
        candidates = await ctx.candidates()
        baseline = next((c for c in candidates if c.ancestor is None), None)
        summary = _render_summary(run.progress_completed, run.progress_unit, baseline, winner)

        # The strategy writes the real report. When it produced nothing usable, leave a
        # compact one behind for the final run summary.
        if not report_path.exists() or not report_path.read_text().strip():
            report_path.write_text(f"# Optimization Report\n\n## Compact Run Summary\n\n{summary}\n")

        if winner is not None:
            self._copy_winner_to_workspace(ctx.candidate_dir(winner))

        result = ExperimenterResult(
            summary=summary,
            run_id=run.id,
            progress_completed=run.progress_completed,
            winner=winner,
        )
        run.status = "completed"
        run.summary = summary
        run.winner_agent = winner.label if winner is not None else None
        await self._backend.update_run(run=run)
        await self._backend.persist_result(result=result)

        return result

    def _copy_winner_to_workspace(self, winner_dir: Path) -> None:
        """Copy the winner's artifact to the workspace root, minus every owner's scaffolding."""
        # The run's own layout is never copied over. `fork` already strips these on the way
        # in, but `commit_candidate` accepts any artifact under the candidate root, so a
        # strategy that builds without forking -- the documented extension point -- can
        # commit one containing `eval-and-optimize`, and the rmtree below would delete the
        # run it is finalizing.
        skip = _STRATEGY_ARTIFACTS | _EVALUATOR_ARTIFACTS | RUN_LAYOUT
        if not winner_dir.is_dir():
            logger.warning(f"[FINAL] winner artifact {winner_dir} is not a directory; skipping workspace copy")
            return
        for entry in winner_dir.iterdir():
            if entry.name in skip:
                continue
            dst = self._root / entry.name
            if entry.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(entry, dst)
            else:
                shutil.copy2(entry, dst)


def _render_summary(completed: int, unit: str, baseline: Candidate | None, winner: Candidate | None) -> str:
    """One-line outcome summary, used when the strategy's own report is missing."""
    details: list[str] = []
    if winner is not None:
        if winner.rewards["validation"].metrics:
            details.append(f"validation_reward={winner.rewards['validation'].metrics}")
    suffix = f", {', '.join(details)}" if details else ""
    winner_str = winner.label if winner is not None else "none"
    return f"Optimization complete: {completed} {unit}(s) completed, winner={winner_str}{suffix}"


__all__ = ["ExperimentRunner", "PreparedInputs", "Strategy"]
