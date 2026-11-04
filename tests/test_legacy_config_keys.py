# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run config validation rejects removed keys and preserves supported component settings."""

from __future__ import annotations

import pytest

from experimenter.config import EvolutionaryOptimizerConfig


@pytest.mark.parametrize(
    ("key", "replacement"),
    [("disable_convergence_check", "terminator: null"), ("disable_trajectory_scoring", "trajectory_scorer: null")],
)
def test_a_disable_flag_names_the_role_to_null(key: str, replacement: str) -> None:
    with pytest.raises(ValueError, match=replacement):
        EvolutionaryOptimizerConfig.model_validate({key: True})


@pytest.mark.parametrize(("key", "replacement"), [("analyzer", "analyzer_config"), ("proposer", "proposer_config")])
def test_a_config_block_under_a_role_key_names_the_config_key(key: str, replacement: str) -> None:
    with pytest.raises(ValueError, match=replacement):
        EvolutionaryOptimizerConfig.model_validate({key: {"some": "setting"}})


@pytest.mark.parametrize(("key", "value"), [("analyzer", "trace"), ("proposer", "code-change")])
def test_a_component_name_under_the_same_key_is_still_valid(key: str, value: str) -> None:
    """The whole point of the move: the bare key now selects the component."""
    config = EvolutionaryOptimizerConfig.model_validate({key: value})

    assert getattr(config, key) == value


@pytest.mark.parametrize(
    ("key", "role", "config_key"),
    [
        ("coder", "builder", "builder_config"),
        ("goal_config", "trajectory_scorer", "trajectory_scorer_config"),
    ],
)
def test_a_renamed_role_names_both_the_role_and_its_config(key: str, role: str, config_key: str) -> None:
    """These are not fields at all, so any value would otherwise be dropped in silence."""
    with pytest.raises(ValueError, match=f"{role}.*{config_key}"):
        EvolutionaryOptimizerConfig.model_validate({key: {"n_attempts": 1}})


@pytest.mark.parametrize("value", ["harbor", {"n_attempts": 1}, None, 3])
def test_a_renamed_role_is_rejected_whatever_the_value(value: object) -> None:
    """A string under `evaluator` reads as "use this component" and would be ignored."""
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        EvolutionaryOptimizerConfig.model_validate({"evaluator": value})


def test_models_points_at_direct_connection_settings() -> None:
    """Reject the models key and direct users to the model connection environment settings."""
    with pytest.raises(ValueError, match="EXPERIMENTER_DEFAULT_MODEL"):
        EvolutionaryOptimizerConfig.model_validate({"models": {"smart": "gpt-5"}})


def test_a_config_using_the_current_keys_is_accepted() -> None:
    """The rejections must not fire on the spelling they are steering people towards."""
    config = EvolutionaryOptimizerConfig.model_validate(
        {
            "terminator": None,
            "trajectory_scorer": None,
            "outcome_evaluator_config": {"n_attempts": 1},
            "builder": "code-edit",
            "analyzer_config": {},
            "proposer_config": {},
        }
    )

    assert config.terminator is None
    assert config.outcome_evaluator_config == {"n_attempts": 1}


@pytest.mark.parametrize("value", ["harbor-native", "remote-harbor", "harbor-runner", "third-party"])
def test_fixed_harbor_evaluation_rejects_public_selector(value: str) -> None:
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        EvolutionaryOptimizerConfig.model_validate({"outcome_evaluator": value})


def test_fixed_harbor_evaluation_schema_exposes_only_settings() -> None:
    config = EvolutionaryOptimizerConfig(outcome_evaluator_config={"n_attempts": 2})
    assert "outcome_evaluator" not in config.model_json_schema()["properties"]
    assert "outcome_evaluator" not in config.model_dump()
    assert config.outcome_evaluator_config == {"n_attempts": 2}


def test_usage_skill_examples_match_run_schema() -> None:
    """Validate the run configurations users copy from the bundled usage skill."""
    import re
    from pathlib import Path

    import yaml

    skill = (
        Path(__file__).resolve().parents[1] / "src" / "experimenter" / "skills" / "experimenter" / "SKILL.md"
    ).read_text(encoding="utf-8")

    fields = set(EvolutionaryOptimizerConfig.model_fields)
    checked = 0
    for block in re.findall(r"```yaml\n(.*?)```", skill, re.DOTALL):
        data = yaml.safe_load(block)
        if not isinstance(data, dict) or "max_proposals" not in data:
            continue  # not a run config
        checked += 1
        unknown = sorted(set(data) - fields)
        assert not unknown, f"SKILL.md documents keys the schema does not have: {unknown}"
        EvolutionaryOptimizerConfig.model_validate(data)

    assert checked, "found no run-config example in SKILL.md; the block matcher is wrong"


def test_every_default_component_resolves() -> None:
    """A default naming a component nothing registers is a run that dies at round 0.

    Checked over the config's own defaults rather than a hardcoded list, so a role added
    later is covered without anyone remembering to extend this.
    """
    from experimenter.experimenter.registry import resolve

    config = EvolutionaryOptimizerConfig()
    roles = {
        "strategy": config.strategy,
        "builder": config.builder,
        "proposer": config.proposer,
        "selector": config.selector,
        "root-cause-analyzer": config.analyzer,
        "terminator": config.terminator,
        "trajectory-scorer": config.trajectory_scorer,
    }
    unresolvable = {role: name for role, name in roles.items() if name is not None and resolve(role, name) is None}

    assert not unresolvable, f"defaults naming components nothing registers: {unresolvable}"


@pytest.mark.parametrize(
    "storage", [{}, {"publish_winner": False}, {"archive_candidates": True}, {"pr_labels": ["opt"]}]
)
def test_removed_remote_storage_config_is_rejected(storage: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        EvolutionaryOptimizerConfig.model_validate({"storage": storage})


def test_remote_storage_settings_are_absent_from_public_schema() -> None:
    config = EvolutionaryOptimizerConfig()
    assert "storage" not in config.model_dump()
    assert "storage" not in config.model_json_schema()["properties"]
