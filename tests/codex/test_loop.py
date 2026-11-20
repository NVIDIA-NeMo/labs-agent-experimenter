# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Codex loop reads the NOOA loop's run config, and refuses what it cannot honour."""

from __future__ import annotations

import pytest

from experimenter.codex.loop import (
    ANALYZER_FIELDS,
    BUILDER_FIELDS,
    GOAL_TREE_DEFAULTS,
    LoopSettingsError,
    loop_settings,
)
from experimenter.config import AgentSourceConfig, EvolutionaryOptimizerConfig
from experimenter.experimenter.components.analyzer import AnalyzerConfig
from experimenter.experimenter.components.coder import CodeEditBuilderConfig
from experimenter.experimenter.components.goal_tree import GoalTreeConfig


def test_an_empty_run_config_gives_the_nooa_loops_defaults() -> None:
    nooa = EvolutionaryOptimizerConfig()

    settings, warnings = loop_settings(nooa)

    assert (settings.max_rounds, settings.max_survivors, settings.max_proposals) == (
        nooa.max_rounds,
        nooa.max_survivors,
        nooa.max_proposals,
    )
    assert settings.min_rounds_before_stopping == nooa.min_rounds_before_stopping
    assert (settings.trajectory_scorer, settings.max_trajectory_tasks) == ("goal-tree", nooa.max_trajectory_tasks)
    builder, analyzer = CodeEditBuilderConfig(), AnalyzerConfig()
    assert (settings.max_fix_attempts, settings.max_primary_change_units) == (
        builder.max_fix_attempts,
        builder.max_primary_change_units,
    )
    assert (settings.max_trials, settings.max_divergent_pairs) == (analyzer.max_trials, analyzer.max_divergent_pairs)
    assert (settings.max_fix_attempts, settings.max_trials) == (2, 5)
    assert (settings.source_path, settings.entrypoint) == (None, None)
    assert warnings == []


@pytest.mark.parametrize(
    ("fields", "model"), [(BUILDER_FIELDS, CodeEditBuilderConfig), (ANALYZER_FIELDS, AnalyzerConfig)]
)
def test_the_copied_defaults_and_minimums_are_nooas(fields: dict[str, tuple[int | None, int]], model: type) -> None:
    for key, (default, minimum) in fields.items():
        assert getattr(model(), key) == default
        assert getattr(model(**{key: minimum}), key) == minimum
        if key == "max_divergent_pairs":
            continue  # AnalyzerConfig leaves it unbounded; a negative top-k is meaningless, so Codex refuses it
        with pytest.raises(ValueError):
            model(**{key: minimum - 1})


def test_the_goal_tree_defaults_are_nooas() -> None:
    assert GoalTreeConfig().model_dump() == GOAL_TREE_DEFAULTS


def test_the_builder_and_analyzer_limits_come_from_their_configs() -> None:
    settings, warnings = loop_settings(
        EvolutionaryOptimizerConfig(
            builder_config={"max_fix_attempts": 1, "max_primary_change_units": 2},
            analyzer_config={"max_trials": 7, "max_divergent_pairs": 0},
        )
    )

    assert (settings.max_fix_attempts, settings.max_primary_change_units) == (1, 2)
    assert (settings.max_trials, settings.max_divergent_pairs) == (7, 0)
    assert warnings == []


def test_the_source_path_and_entrypoint_reach_the_settings() -> None:
    settings, _ = loop_settings(
        EvolutionaryOptimizerConfig(source=AgentSourceConfig(source_path="agent", entrypoint="agent/main.py"))
    )

    assert (settings.source_path, settings.entrypoint) == ("agent", "agent/main.py")


def test_min_rounds_before_stopping_zero_is_kept() -> None:
    settings, _ = loop_settings(EvolutionaryOptimizerConfig(min_rounds_before_stopping=0))

    assert settings.min_rounds_before_stopping == 0


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"strategy": "autosaddler"}, "strategy"),
        ({"selector": "other"}, "selector"),
        ({"terminator": "other"}, "terminator"),
        ({"trajectory_scorer": "other"}, "trajectory_scorer"),
        ({"max_rounds": None}, "max_rounds and max_candidates are both null"),
        ({"selector_config": {"objectives": ["train"]}}, "selector_config.objectives"),
        ({"strategy_config": {"x": 1}}, "strategy_config"),
        ({"builder_config": {"max_fix_attempts": -1}}, "max_fix_attempts"),
        ({"builder_config": {"max_primary_change_units": 0}}, "max_primary_change_units"),
        ({"analyzer_config": {"max_trials": 0}}, "max_trials"),
        ({"analyzer_config": {"max_divergent_pairs": -1}}, "max_divergent_pairs"),
        ({"model_catalog_path": "models.yaml"}, "model_catalog_path"),
        ({"builder_config": {"model_catalog_path": "models.yaml"}}, "model_catalog_path"),
        ({"trajectory_scorer_config": {"max_depth": 4}}, "trajectory_scorer_config"),
        ({"trajectory_scorer_config": {"validation_attempts": 0}}, "trajectory_scorer_config"),
    ],
)
def test_a_setting_the_codex_loop_cannot_honour_is_refused(changes: dict, named: str) -> None:
    with pytest.raises(LoopSettingsError, match=named):
        loop_settings(EvolutionaryOptimizerConfig(**changes))


def test_settings_of_the_nooa_loops_own_model_calls_are_reported_as_unused() -> None:
    config = EvolutionaryOptimizerConfig(
        max_summary_tokens=1000,
        analyzer_config={"max_trials": 4, "max_summary_tokens": 9},
        proposer_config={"x": 1},
        builder_config={"max_fix_attempts": 2, "max_summary_tokens": 9},
    )

    settings, warnings = loop_settings(config)

    assert (settings.max_fix_attempts, settings.max_trials) == (2, 4)
    assert len(warnings) == 1
    for name in (
        "max_summary_tokens",
        "proposer_config",
        "analyzer_config.max_summary_tokens",
        "builder_config.max_summary_tokens",
    ):
        assert name in warnings[0]
    assert "analyzer_config.max_trials" not in warnings[0]


def test_the_default_goal_tree_config_is_accepted() -> None:
    settings, warnings = loop_settings(EvolutionaryOptimizerConfig(trajectory_scorer_config={"max_depth": 3}))

    assert settings.trajectory_scorer == "goal-tree" and warnings == []


def test_nooas_candidate_limit_terminator_and_train_batch_reach_the_settings() -> None:
    settings, warnings = loop_settings(
        EvolutionaryOptimizerConfig(
            max_rounds=None, max_candidates=30, terminator=None, max_train_batch_tasks=10, train_batch_seed=7
        )
    )

    assert (settings.max_rounds, settings.max_candidates, settings.terminator) == (None, 30, None)
    assert (settings.max_train_batch_tasks, settings.train_batch_seed) == (10, 7)
    assert warnings == []


def test_a_train_batch_seed_without_a_batch_is_reported_as_unused() -> None:
    _, warnings = loop_settings(EvolutionaryOptimizerConfig(train_batch_seed=3))

    assert warnings and "train_batch_seed" in warnings[0]
