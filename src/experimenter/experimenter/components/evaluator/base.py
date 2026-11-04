# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluator interfaces."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from functools import partial
from pathlib import Path
from typing import Protocol, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

from experimenter.entities import (
    Dataset,
    DependencyContext,
    DependencyRuntime,
    EvaluationResult,
    Task,
    TrialResult,
)

logger = logging.getLogger(__name__)

#: Name of a registered `outcome-evaluator` component. A plain string rather than a
#: Literal: the set is open, and a package can add to it without editing this module.
#: `harbor-native` and `remote-harbor` are entries in it, not the whole of it.
EvaluatorType: TypeAlias = str


class TaskDependencyContext(Protocol):
    """Construct one evaluator-owned task runtime with an optional candidate snapshot."""

    def __call__(
        self,
        task: Task,
        *,
        candidate: Path | None = None,
    ) -> AbstractAsyncContextManager[DependencyRuntime | None]: ...


def empty_dependency_context(
    task: Task,
    *,
    candidate: Path | None = None,
) -> AbstractAsyncContextManager[DependencyRuntime | None]:
    """Return an empty context for evaluators without task dependencies."""
    del task, candidate
    return DependencyContext(None)


class EvaluatorConfig(BaseModel):
    """Configuration for evaluator run."""

    model_config = ConfigDict(extra="allow")
    force_rerun: bool = Field(
        default=False,
        description="Force the evaluator to run even if there is already a result for this agent and dataset.",
    )


class Evaluator(ABC):
    """Abstract base class for concrete evaluators."""

    evaluator_type: EvaluatorType

    def __init__(self, options: EvaluatorConfig, experiment_dir: Path | None = None) -> None:
        self.options = options
        self.experiment_dir = experiment_dir

    def dependency_context(
        self,
        dataset: Dataset,
        task: Task,
        *,
        candidate: Path | None = None,
    ) -> AbstractAsyncContextManager[DependencyRuntime | None]:
        """Start task dependencies using this evaluator's execution backend.

        Evaluators that need task dependencies override this to start them with
        their execution backend. The base evaluator has no dependencies.
        """
        del dataset, candidate
        return empty_dependency_context(task)

    def dependency_context_for(self, dataset: Dataset) -> TaskDependencyContext:
        """Bind this evaluator to a dataset for task-scoped dependency access."""
        return partial(self.dependency_context, dataset)

    async def aggregate_results(self, results: Sequence[TrialResult]) -> dict[str, float | int]:
        """
        Aggregate evaluation results from multiple runs.

        Averages each metric over all attempted trials, preserving measured
        metrics even when a trial failed. Failed trials without metrics
        contribute zero, so errors cannot shrink the denominator. A round with
        no measured metrics aggregates to ``{}``.

        Trials with metrics and completed trials must report the same metric
        keys; a mismatch raises rather than silently averaging over different
        denominators per metric.

        Args:
            results(Sequence[TrialResult]): List of trial results to aggregate.

        Returns:
            dict[str, float | int]: Aggregated metric values keyed by metric name.
        """
        if not results:
            return {}

        measured = [r for r in results if r.status == "completed" or r.metrics]
        if not measured:
            return {}

        expected_metrics = set(measured[0].metrics.keys())
        for result in measured[1:]:
            if set(result.metrics.keys()) != expected_metrics:
                missing = expected_metrics - set(result.metrics.keys())
                extra = set(result.metrics.keys()) - expected_metrics
                raise ValueError(f"Inconsistent metrics across trials. Missing: {missing}, extra: {extra}")

        aggregate_metrics: dict[str, float | int] = {}
        for result in measured:
            for metric_name, metric_result in result.metrics.items():
                if metric_name not in aggregate_metrics:
                    aggregate_metrics[metric_name] = metric_result.value
                else:
                    aggregate_metrics[metric_name] += metric_result.value

        for metric_name in aggregate_metrics:
            aggregate_metrics[metric_name] = aggregate_metrics[metric_name] / len(results)
        return aggregate_metrics

    async def run(
        self,
        agent: Path,
        dataset: Dataset,
        options: EvaluatorConfig | dict | None = None,
    ) -> EvaluationResult:
        """
        Run an evaluation and return a domain result.

        Args:
            agent(Path): Path to the agent directory.
            dataset(Dataset): Dataset to evaluate.
            options(EvaluatorConfig | dict | None): Additional options to pass to the evaluator.
                Overrides the evaluator's default options. Dicts are coerced via
                model_validate against the evaluator's default options type.

        Returns:
            EvaluationResult: Evaluation result.
        """
        if options is None:
            options = self.options
        elif isinstance(options, dict):
            options = type(self.options).model_validate({**self.options.model_dump(), **options})
        outcome = await self._run(agent, dataset, options)
        trials = outcome.trials if isinstance(outcome, EvaluationResult) else outcome
        aggregate_metrics = await self.aggregate_results(trials)
        completed = [trial for trial in trials if trial.status == "completed"]
        completed_reward = [trial.metrics["reward"].value for trial in completed if "reward" in trial.metrics]
        return EvaluationResult(
            id=f"{agent.name}-{dataset.id}",
            trials=trials,
            aggregate_metrics=aggregate_metrics,
            metadata={
                **(outcome.metadata if isinstance(outcome, EvaluationResult) else {}),
                "trial_counts": {
                    "total": len(trials),
                    "completed": len(completed),
                    "errors": len(trials) - len(completed),
                },
                "reward_metrics": {
                    "including_errors": aggregate_metrics.get("reward"),
                    "excluding_errors": (sum(completed_reward) / len(completed_reward) if completed_reward else None),
                },
            },
        )

    @abstractmethod
    async def _run(
        self, agent: Path, dataset: Dataset, options: EvaluatorConfig
    ) -> Sequence[TrialResult] | EvaluationResult:
        """Run the evaluator and return trials or a result carrying evaluation metadata.

        Args:
            agent(Path): Path to the agent directory.
            dataset(Dataset): Dataset to evaluate.
            options(EvaluatorConfig): Options to pass to the evaluator.

        Returns:
            Trial results, optionally wrapped in an EvaluationResult with metadata.

        Raises:
            ValueError: If the agent or dataset is not provided.
        """
        ...
