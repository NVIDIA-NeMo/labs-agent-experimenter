# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trusted server-side Harbor evaluation runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from experimenter.entities import (
    DatasetRef,
    EvaluationResult,
)
from experimenter.experimenter.components.evaluator.harbor import (
    HarborDataset,
)
from experimenter.experimenter.components.evaluator.harbor_native import (
    HarborEvaluatorConfig,
    HarborNativeOutcomeEvaluator,
)
from experimenter.harbor_bridge.baseline_reuse import reuse_baseline_evaluation
from experimenter.harbor_bridge.contracts import EvaluationSubmission, RunProfile
from experimenter.harbor_bridge.trusted_agent import candidate_agent_import
from experimenter.runtime_layout import TRACES_ROOT


@dataclass(slots=True)
class HarborBridgeRunner:
    """Run one fixed trusted adapter over catalog-materialized tasks."""

    agent_env: dict[str, str] = field(default_factory=dict)
    setup_cache: Path | None = None
    baseline_reuse_root: Path | None = None
    max_concurrent_agent_setups: int | None = None

    async def run(
        self,
        *,
        submission: EvaluationSubmission,
        profile: RunProfile,
        candidate_dir: Path,
        dataset_dir: Path,
        work_dir: Path,
    ) -> EvaluationResult:
        """Run the configured operation and return its normalized result."""
        dataset = HarborDataset.from_ref(
            DatasetRef(
                uri=dataset_dir.resolve().as_uri(),
                metadata={
                    "id": submission.request_id,
                    "task_ids": [task.task_id for task in submission.envelope.tasks],
                },
            )
        )
        await dataset.validate()
        reused = await reuse_baseline_evaluation(
            self.baseline_reuse_root,
            submission=submission,
            profile=profile,
            candidate_dir=candidate_dir,
            dataset=dataset,
            work_dir=work_dir,
        )
        if reused is not None:
            return reused

        # The bridge retains its pre-existing fixed adapter until trusted,
        # dataset-specific wrappers have their own transport contract. Direct
        # Harbor continues to use the wrapper configured by the dataset.
        with candidate_agent_import(
            candidate_dir,
            candidate_label=submission.candidate_label,
            cache_key=submission.request_id,
        ) as trusted_import_path:
            evaluator = HarborNativeOutcomeEvaluator(
                HarborEvaluatorConfig(
                    job_name=submission.request_id,
                    jobs_dir=Path("results"),
                    n_attempts=profile.attempts,
                    n_concurrent_trials=profile.concurrency,
                    retry=profile.retry,
                    quiet=profile.quiet,
                    force_build=profile.force_build,
                    trace_format=profile.trace_format,
                    artifacts=list(profile.artifacts),
                    verifier_timeout_multiplier=profile.verifier_timeout_multiplier,
                    agent_timeout_multiplier=profile.agent_timeout_multiplier,
                    agent_setup_timeout_multiplier=profile.setup_timeout_multiplier,
                    environment_build_timeout_multiplier=profile.build_timeout_multiplier,
                    import_path=trusted_import_path,
                    scope_import_path=False,
                    trace_dir=TRACES_ROOT.as_posix(),
                    allowed_hosts=list(profile.allowed_hosts),
                    agent_env=dict(self.agent_env),
                    setup_cache=self.setup_cache,
                    max_concurrent_agent_setups=self.max_concurrent_agent_setups,
                ),
                experiment_dir=work_dir,
            )
            return await evaluator.run(candidate_dir, dataset)
