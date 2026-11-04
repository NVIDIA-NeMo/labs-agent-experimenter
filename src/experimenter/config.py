# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run-config tree for one Experimenter run.

:class:`EvolutionaryOptimizerConfig` holds *run* parameters -- what one experiment does.
There is one per invocation, named explicitly with ``--config``, and nothing overrides it:
a stale ``EXPERIMENTER_MAX_ROUNDS`` silently truncating a run whose config file
says otherwise would be a bad failure, and it would make ``config_snapshot`` a dishonest
record of what ran. It is therefore a plain ``BaseModel`` with no environment binding.

The optimizer's default and per-agent model connections are configured through direct
endpoint environment settings.

Component-owned slices (``CodeEditBuilderConfig``, ``AnalyzerConfig``, ...) are imported from the
components that consume them rather than redeclared here.
"""

from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from experimenter.entities import MetricTarget
from experimenter.experimenter.components.models import (  # noqa: F401 - re-exported
    has_metric_dimensions,
    pareto_objectives,
)


class AgentSourceConfig(BaseModel):
    """Git/source modifiers for an experiment."""

    clone_depth: int | None = None
    source_path: str | None = None
    entrypoint: str | None = None


class EvolutionaryOptimizerConfig(BaseModel):
    """Parameters for one optimizer run, read from ``--config`` and nothing else.

    These values describe a single experiment, are named explicitly on the command
    line, and are recorded in ``config_snapshot``. Ambient environment variables
    do not override them. Model settings use separate direct connection settings.

    Unknown top-level keys are rejected. Component tuning remains in the
    corresponding settings dictionaries.
    """

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_component_config(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        # A step is turned off by choosing no implementation of its role.
        for removed, replacement in (
            ("disable_convergence_check", "terminator"),
            ("disable_trajectory_scoring", "trajectory_scorer"),
        ):
            if removed in data:
                raise ValueError(
                    f"{removed!r} is no longer a run-config key; write '{replacement}: null' instead. "
                    "Turning a step off is how you choose no implementation of its role."
                )

        # The role key now names a component, so its tuning moved under '<role>_config'.
        # A string is a component name and stays valid; only a config block is legacy.
        for removed, replacement in (("analyzer", "analyzer_config"), ("proposer", "proposer_config")):
            if isinstance(data.get(removed), dict):
                raise ValueError(
                    f"{removed!r} now names the component to run, so its settings moved to {replacement!r}."
                )

        # Renamed outright. These are not fields at all, so any value here is legacy and
        # would otherwise be dropped in silence — changing what the run does.
        for removed, role, config_key in (
            ("coder", "builder", "builder_config"),
            ("goal_config", "trajectory_scorer", "trajectory_scorer_config"),
        ):
            if removed in data:
                raise ValueError(
                    f"{removed!r} is no longer a run-config key; the role is {role!r} and its settings "
                    f"belong under {config_key!r}."
                )
        if "models" in data:
            raise ValueError(
                "'models' is no longer a run-config key. Set EXPERIMENTER_DEFAULT_MODEL and "
                "per-agent model overrides with their direct endpoints."
            )

        return data

    strategy: str = Field(
        default="evolutionary",
        description=(
            "Registered 'strategy' component the runner runs. Ours is resolved by name "
            "like any other, so a strategy shipped by another package is selected here "
            "with no code change."
        ),
    )
    strategy_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Settings owned and validated by the selected strategy.",
    )
    # Every step the strategy delegates to is named here, so swapping one is configuration.
    # A null means "no such step": turning a step off is the degenerate case of choosing a
    # different implementation, which is why there are no disable_* booleans.
    analyzer: str | None = Field(
        default="trace",
        description="Registered 'root-cause-analyzer'. Null skips diagnosis and the train eval feeding it.",
    )
    proposer: str = Field(default="code-change", description="Registered 'proposer' emitting each round's Proposals.")
    terminator: str | None = Field(
        default="convergence",
        description="Registered 'terminator'. Null stops only on hard search limits or no proposals.",
    )
    trajectory_scorer: str | None = Field(
        default="goal-tree",
        description="Registered 'trajectory-scorer'. Null skips step scoring and the goal tree it needs.",
    )
    selector: str = Field(
        default="pareto-diversity",
        description="Registered 'selector' component choosing survivors and the winner.",
    )
    selector_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Settings for the selector named above, validated against *that component's* `config_type` when it is built — so a component from another package is configurable without this schema knowing its fields.",
    )
    terminator_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Settings for the selected early-stopping component, validated against its config_type.",
    )
    builder: str = Field(
        default="code-edit",
        description=(
            "Registered 'builder' component that turns a Proposal into a Candidate. "
            "Swap it for one shipped by another package to change how candidates are "
            "built without touching the loop."
        ),
    )
    max_rounds: int | None = Field(
        default=15,
        ge=0,
        description="Hard ceiling on optimization rounds; null disables it.",
    )
    max_candidates: int | None = Field(
        default=None,
        ge=0,
        description="Hard ceiling on successfully built candidates, excluding the baseline and failed builds; requires max_rounds: null.",
    )
    min_rounds_before_stopping: int = Field(
        default=3, description="Rounds that must complete before the convergence check may stop the run."
    )
    max_survivors: int = Field(default=3, description="Candidates carried into the next round as parents.")
    max_proposals: int = Field(
        default=3,
        gt=0,
        description="Maximum proposals sent to the builder in each evolutionary round.",
    )
    max_trajectory_tasks: int = Field(default=8, description="Tasks scored per round by the trajectory scorer.")
    max_train_batch_tasks: int | None = Field(
        default=None, description="Train tasks sampled per round; None evaluates the full split."
    )
    train_batch_seed: int = Field(default=0, description="Seed for the per-round train batch sample.")
    max_summary_tokens: int = Field(default=80_000, description="Token budget for context summarization.")
    model_catalog_path: Path | None = Field(
        default=None, description="Model catalog overriding the packaged assets/models.yaml."
    )

    objective_function: list[MetricTarget] = Field(
        default_factory=lambda: [MetricTarget(name="reward", direction="maximize")],
        min_length=1,
        description="Ordered evaluator metric targets this run should improve.",
    )
    regression_metrics: list[MetricTarget] = Field(
        default_factory=list,
        description="Metric target(s) that must not regress while the objective improves.",
    )
    source: AgentSourceConfig = Field(default_factory=AgentSourceConfig)
    trajectory_scorer_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Settings for the trajectory-scorer named above, validated against *that component's* `config_type` when it is built — so a component from another package is configurable without this schema knowing its fields.",
    )
    builder_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Settings for the builder named above, validated against *that component's* `config_type` when it is built — so a component from another package is configurable without this schema knowing its fields.",
    )
    analyzer_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Settings for the root-cause-analyzer named above, validated against *that component's* `config_type` when it is built — so a component from another package is configurable without this schema knowing its fields.",
    )
    proposer_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Settings for the proposer named above, validated against *that component's* `config_type` when it is built — so a component from another package is configurable without this schema knowing its fields.",
    )
    outcome_evaluator_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Harbor bridge evaluation settings; validated by the remote evaluator.",
    )

    @model_validator(mode="after")
    def validate_search_limits(self) -> Self:
        """Require mutually exclusive round and candidate limits."""
        if self.max_rounds is not None and self.max_candidates is not None:
            raise ValueError(
                "max_rounds and max_candidates cannot both be set. Set max_rounds to null to use max_candidates."
            )
        return self

    @model_validator(mode="after")
    def validate_metric_contract(self) -> Self:
        objective_names = [target.name for target in self.objective_function]
        if len(objective_names) != len(set(objective_names)):
            raise ValueError("objective_function target names must be unique")
        regression_names = [target.name for target in self.regression_metrics]
        if len(regression_names) != len(set(regression_names)):
            raise ValueError("regression_metrics target names must be unique")
        overlap = set(objective_names).intersection(regression_names)
        if overlap:
            raise ValueError(
                "A metric cannot be both an objective and a regression target: " + ", ".join(sorted(overlap))
            )
        return self

    def optimization_policy(self) -> str:
        """Render the declared metric contract for optimizer-facing reasoning prompts."""

        def render(target: MetricTarget) -> str:
            return f"{target.name} ({target.direction})"

        objectives = ", ".join(render(target) for target in self.objective_function)
        regressions = ", ".join(render(target) for target in self.regression_metrics) or "none"
        return (
            f"Optimize these objective metric(s): {objectives}. "
            f"Do not regress these metric(s): {regressions}. "
            "Metric values, including aggregates, are produced by the evaluator; do not invent formulas or weights."
        )
