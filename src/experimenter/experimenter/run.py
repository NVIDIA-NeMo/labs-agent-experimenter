# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable optimizer Experimenter run orchestration."""

import logging
from pathlib import Path
from typing import TextIO

from experimenter.entities import DatasetRef, local_path_from_uri
from experimenter.experimenter.agent import build_experimenter_agent, resolve_strategy_metadata
from experimenter.experimenter.components.evaluator.remote_harbor import RemoteHarborDataset
from experimenter.experimenter.components.repository import looks_like_git
from experimenter.experimenter.experimenter_backend import (
    make_experimenter_backend,
)
from experimenter.experimenter.observability import setup_experimenter_observability
from experimenter.experimenter.reporting import RunReporter, Verbosity
from experimenter.experimenter.runner import ExperimentRunner, validate_existing_run
from experimenter.experimenter.strategies.evolutionary import EvolutionaryOptimizerConfig
from experimenter.model_clients import (
    ConfiguredModelClients,
    ConfiguredModelRefs,
    activate_model_clients,
    configured_model_refs,
    resolve_model_clients,
)

logger = logging.getLogger(__name__)


def _validate_run_inputs(
    agent: str | Path | None,
    train_dataset: DatasetRef,
    validation_dataset: DatasetRef,
    refs: ConfiguredModelRefs | None,
) -> ConfiguredModelRefs:
    """Reject missing source, datasets, or model transport before writing artifacts."""
    if not agent:
        raise ValueError("An explicit agent source is required")
    if not looks_like_git(str(agent)) and not Path(agent).expanduser().is_dir():
        raise ValueError(f"Agent source must be an existing directory or git source: {agent}")
    for name, dataset in (("train", train_dataset), ("validation", validation_dataset)):
        if dataset.metadata.get("remote_harbor_binding") is True:
            RemoteHarborDataset.from_ref(dataset)
            continue
        path = local_path_from_uri(dataset.uri, context=f"{name} dataset")
        if not path.is_dir():
            raise ValueError(f"{name} dataset must be an existing directory: {path}")
    refs = refs or configured_model_refs()
    for connection in refs.connections().values():
        connection.validate()
    return refs


def build_run_reporter(
    *,
    run_dir: Path,
    agent: str,
    strategy: str = "evolutionary",
    sink: TextIO | None = None,
    verbosity: Verbosity = Verbosity.NORMAL,
) -> RunReporter:
    """Construct a reporter and announce the run start."""
    reporter = RunReporter(sink=sink, verbosity=verbosity)
    reporter.run_started(run_dir=run_dir, agent=agent, strategy=strategy)
    return reporter


async def _run_experimenter(
    *,
    agent: str | Path | None = None,
    ethos: str | None = None,
    train_dataset: DatasetRef,
    validation_dataset: DatasetRef,
    experiment_dir: Path,
    model_refs: ConfiguredModelRefs | None = None,
    config: EvolutionaryOptimizerConfig,
    framework_skills_dirs: list[Path] | None = None,
    candidate_root: Path | None = None,
) -> str:
    """Build and run the Experimenter against an agent and dataset.

    Args:
        agent: Explicit baseline agent source. A local directory path or a git ``url@ref``; a git
            source is fetched by the backend and enables opening a draft PR/MR for
            the winner against that ref.
        ethos: Optional URI of a markdown file describing the agent under test.
            Materialized by the backend and threaded to components that use it.
        train_dataset: Evaluator dataset reference for training.
        validation_dataset: Evaluator dataset reference for validation.
        experiment_dir: Working directory for optimization artifacts.
        model_refs: Optional explicit default connection and agent-class overrides.
            Unset uses EXPERIMENTER_<ROLE>_* environment settings.
        config: Evolutionary optimizer configuration.

    Returns:
        Terminal optimization summary.
    """
    # Logging belongs to the entry-point boundary; this library function leaves
    # root logging untouched.
    experiment_dir = experiment_dir.resolve()
    candidate_root = (candidate_root or experiment_dir / "eval-and-optimize" / "agents").resolve()
    # Leave ``agent`` unresolved: it may be a git ``url@ref`` (not a filesystem path).
    # The backend's get_agent_code handles both local dirs and git sources.

    reporter = build_run_reporter(
        run_dir=experiment_dir,
        agent=str(agent),
        strategy=config.strategy,
    )

    backend = make_experimenter_backend(
        experiments_output=str(experiment_dir),
    )
    # Components share the resolved clients for the whole run, including construction.
    model_clients: ConfiguredModelClients | None = None
    try:
        model_clients = await resolve_model_clients(model_refs)
        with activate_model_clients(model_clients):
            result = await ExperimentRunner(
                backend=backend,
                strategy=build_experimenter_agent(
                    working_dir=experiment_dir,
                    candidate_root=candidate_root,
                    config=config,
                    framework_skills_dirs=framework_skills_dirs,
                ),
                config=config,
                root=experiment_dir,
                candidate_root=candidate_root,
                agent=agent,
                ethos=ethos,
                train_dataset=train_dataset,
                validation_dataset=validation_dataset,
                reporter=reporter,
            ).run()
    finally:
        if model_clients is not None:
            await model_clients.aclose()

    winner = result.winner
    reporter.run_finished(
        winner=winner.label if winner is not None else None,
        scores=dict(winner.rewards["validation"].metrics) if winner and winner.rewards["validation"].metrics else {},
        report_path=(experiment_dir / "eval-and-optimize" / "OPTIMIZATION.md") if winner is not None else None,
    )
    return result.summary


async def run_experimenter(
    *,
    agent: str | Path | None = None,
    ethos: str | None = None,
    train_dataset: DatasetRef,
    validation_dataset: DatasetRef,
    experiment_dir: Path,
    model_refs: ConfiguredModelRefs | None = None,
    config: EvolutionaryOptimizerConfig,
    framework_skills_dirs: list[Path] | None = None,
    candidate_root: Path | None = None,
) -> str:
    """Run the Experimenter with compact, durable tracing in every execution mode."""
    model_refs = _validate_run_inputs(agent, train_dataset, validation_dataset, model_refs)
    resolved_experiment_dir = experiment_dir.resolve()
    strategy_name, supports_resume = resolve_strategy_metadata(config.strategy)
    validate_existing_run(
        root=resolved_experiment_dir,
        strategy_name=strategy_name,
        supports_resume=supports_resume,
    )
    observability = setup_experimenter_observability(output_dir=resolved_experiment_dir)
    try:
        return await _run_experimenter(
            agent=agent,
            ethos=ethos,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            experiment_dir=resolved_experiment_dir,
            model_refs=model_refs,
            config=config,
            framework_skills_dirs=framework_skills_dirs,
            candidate_root=candidate_root,
        )
    finally:
        observability.shutdown()
