# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Codex loop's settings, read from the run config the NOOA-based loop uses.

A Codex run and a NOOA run on the same profile read the same ``experiment_config``
(or ``--config``) with the same names, meanings and defaults. A setting that would
change what the loop does but that the Codex loop cannot honour is refused, so it is
never silently ignored; a setting that only tunes the NOOA loop's own model calls is
reported as unused.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict

from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import MetricTarget

STRATEGY = "evolutionary"
# The step implementations the skill reproduces, by the run config's role names.
COMPONENTS = {
    "analyzer": "trace",
    "proposer": "code-change",
    "builder": "code-edit",
    "selector": "pareto-diversity",
}
# A null terminator or trajectory scorer is NOOA's way of skipping that step.
TERMINATORS = ("convergence", None)
TRAJECTORY_SCORERS = ("goal-tree", None)
# Settings of the NOOA loop's own model calls, which Codex makes in their place.
UNUSED_FIELDS = ("max_summary_tokens",)
UNUSED_COMPONENT_CONFIGS = ("proposer_config", "terminator_config")
# The builder and analyzer settings the skill follows, as (default, minimum); their other
# settings tune NOOA's model calls. The defaults are CodeEditBuilderConfig's and
# AnalyzerConfig's, copied because those modules load NOOA; tests/codex/test_loop.py keeps
# them equal.
BUILDER_FIELDS = {"max_fix_attempts": (2, 0), "max_primary_change_units": (None, 1)}
ANALYZER_FIELDS = {"max_trials": (5, 1), "max_divergent_pairs": (3, 0)}
# GoalTreeConfig's defaults, which goal_tree.py and the goal-tree role follow.
GOAL_TREE_DEFAULTS = {
    "max_depth": 3,
    "max_initial_depth": 2,
    "min_initial_nodes": 3,
    "max_initial_nodes": 4,
    "validation_attempts": 2,
}


class LoopSettingsError(ValueError):
    """The run config asks for something the Codex loop does not do."""


class LoopSettings(BaseModel):
    """What the ``experimenter-codex`` skill reads from ``loop-inputs.md``, by NOOA's names."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_rounds: int | None
    max_candidates: int | None
    max_survivors: int
    max_proposals: int
    min_rounds_before_stopping: int
    terminator: Literal["convergence"] | None
    max_train_batch_tasks: int | None
    train_batch_seed: int
    max_fix_attempts: int
    max_primary_change_units: int | None
    max_trials: int
    max_divergent_pairs: int
    source_path: str | None
    entrypoint: str | None
    trajectory_scorer: Literal["goal-tree"] | None
    max_trajectory_tasks: int
    objective_function: list[MetricTarget]
    regression_metrics: list[MetricTarget]


def loop_settings(config: EvolutionaryOptimizerConfig) -> tuple[LoopSettings, list[str]]:
    """The loop's settings from ``config``, and the configured settings the Codex loop does not use.

    Raises ``LoopSettingsError`` naming every setting the Codex loop cannot honour.
    """
    problems: list[str] = []
    if config.strategy != STRATEGY:
        problems.append(f"strategy {config.strategy!r}: the Codex loop runs {STRATEGY!r}")
    for role, name in COMPONENTS.items():
        chosen = getattr(config, role)
        if chosen != name:
            problems.append(f"{role} {chosen!r}: the Codex loop runs {name!r}")
    if config.terminator not in TERMINATORS:
        problems.append(f"terminator {config.terminator!r}: the Codex loop runs 'convergence' or none")
    if config.trajectory_scorer not in TRAJECTORY_SCORERS:
        problems.append(f"trajectory_scorer {config.trajectory_scorer!r}: the Codex loop runs 'goal-tree' or none")
    if config.max_rounds is None and config.max_candidates is None:
        # NOOA would loop until its terminator or an empty proposal round; a Codex session needs a hard limit.
        problems.append("max_rounds and max_candidates are both null: the Codex loop needs one of them")
    if config.max_rounds is not None and config.max_rounds < 1:
        problems.append("max_rounds must be at least 1")
    if config.max_candidates is not None and config.max_candidates < 1:
        problems.append("max_candidates must be at least 1")
    if config.max_train_batch_tasks is not None and config.max_train_batch_tasks < 1:
        problems.append("max_train_batch_tasks must be positive or null")
    objectives = config.selector_config.get("objectives", ["validation"])
    if objectives != ["validation"]:
        problems.append(f"selector_config.objectives {objectives!r}: the Codex loop ranks on validation")
    if config.strategy_config:
        problems.append(f"strategy_config {sorted(config.strategy_config)}: the Codex loop has no strategy settings")
    builder = _integers("builder_config", config.builder_config, BUILDER_FIELDS, problems)
    analyzer = _integers("analyzer_config", config.analyzer_config, ANALYZER_FIELDS, problems)
    # The builds use the packaged levers/models.yaml, and goal_tree.py and the goal-tree role
    # the GoalTreeConfig defaults; neither can follow another catalog or tree shape.
    if config.model_catalog_path is not None or config.builder_config.get("model_catalog_path") is not None:
        problems.append("model_catalog_path: the Codex loop's builds use the packaged model catalog")
    changed = sorted(
        key
        for key, default in GOAL_TREE_DEFAULTS.items()
        if key in config.trajectory_scorer_config and config.trajectory_scorer_config[key] != default
    )
    if changed:
        problems.append(
            f"trajectory_scorer_config {changed}: the Codex loop's goal tree uses the GoalTreeConfig defaults"
        )
    if problems:
        raise LoopSettingsError("The run config asks for what the Codex loop does not do:\n- " + "\n- ".join(problems))

    unused = [name for name in UNUSED_FIELDS if name in config.model_fields_set]
    if "train_batch_seed" in config.model_fields_set and config.max_train_batch_tasks is None:
        unused.append("train_batch_seed (no max_train_batch_tasks)")
    unused += [name for name in UNUSED_COMPONENT_CONFIGS if getattr(config, name)]
    unused += [f"builder_config.{key}" for key in sorted(config.builder_config) if key not in BUILDER_FIELDS]
    unused += [f"analyzer_config.{key}" for key in sorted(config.analyzer_config) if key not in ANALYZER_FIELDS]
    unused += [
        f"trajectory_scorer_config.{key}"
        for key in sorted(config.trajectory_scorer_config)
        if key not in GOAL_TREE_DEFAULTS
    ]
    unused += [f"selector_config.{key}" for key in sorted(config.selector_config) if key != "objectives"]
    warnings = [f"Not used by the Codex loop: {', '.join(unused)}"] if unused else []
    settings = LoopSettings(
        max_rounds=config.max_rounds,
        max_candidates=config.max_candidates,
        max_survivors=config.max_survivors,
        max_proposals=config.max_proposals,
        min_rounds_before_stopping=config.min_rounds_before_stopping,
        terminator=config.terminator,  # ty: ignore[invalid-argument-type]
        max_train_batch_tasks=config.max_train_batch_tasks,
        train_batch_seed=config.train_batch_seed,
        max_fix_attempts=cast(int, builder["max_fix_attempts"]),
        max_primary_change_units=builder["max_primary_change_units"],
        max_trials=cast(int, analyzer["max_trials"]),
        max_divergent_pairs=cast(int, analyzer["max_divergent_pairs"]),
        source_path=config.source.source_path,
        entrypoint=config.source.entrypoint,
        trajectory_scorer=config.trajectory_scorer,  # ty: ignore[invalid-argument-type]
        max_trajectory_tasks=config.max_trajectory_tasks,
        objective_function=list(config.objective_function),
        regression_metrics=list(config.regression_metrics),
    )
    return settings, warnings


def _integers(
    name: str, settings: Mapping[str, object], fields: Mapping[str, tuple[int | None, int]], problems: list[str]
) -> dict[str, int | None]:
    """The ``fields`` of a component config, each its default when unset; a bad value is a problem."""
    values: dict[str, int | None] = {}
    for key, (default, minimum) in fields.items():
        value = settings.get(key, default)
        if value is None and default is None:
            values[key] = None
            continue
        if type(value) is not int or value < minimum:
            problems.append(f"{name}.{key} must be an integer of at least {minimum}")
            value = default
        values[key] = value
    return values
