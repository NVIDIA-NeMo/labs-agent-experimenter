# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Total candidate and per-round proposal limits are independent settings."""

import warnings

import pytest
from pydantic import ValidationError

from experimenter.config import EvolutionaryOptimizerConfig


def test_search_limits_snapshot_round_trip() -> None:
    config = EvolutionaryOptimizerConfig(max_candidates=20, max_rounds=None, max_proposals=3)
    snapshot = config.model_dump(mode="json")
    assert snapshot["max_candidates"] == 20
    assert snapshot["max_rounds"] is None
    assert snapshot["max_proposals"] == 3
    assert snapshot["terminator_config"] == {}
    assert EvolutionaryOptimizerConfig.model_validate(snapshot) == config


def test_round_limits_remain_supported() -> None:
    config = EvolutionaryOptimizerConfig(max_rounds=2, max_proposals=4)
    assert config.max_rounds == 2
    assert config.max_candidates is None
    assert config.max_proposals == 4
    assert not EvolutionaryOptimizerConfig.model_json_schema()["properties"]["max_rounds"].get("deprecated", False)


def test_supported_search_limit_configs_do_not_warn() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        EvolutionaryOptimizerConfig(max_rounds=2)
        EvolutionaryOptimizerConfig(max_candidates=5, max_rounds=None)
        EvolutionaryOptimizerConfig()
    assert not caught


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({"max_candidates": -1}, id="negative-candidate-limit"),
        pytest.param({"max_rounds": -1}, id="negative-round-limit"),
        pytest.param({"max_proposals": 0}, id="empty-batch"),
        pytest.param({"max_proposal": 3}, id="removed-singular-proposal-name"),
        pytest.param({"candidates_per_round": 3}, id="removed-proposal-alias"),
        pytest.param({"max_total_candidates": 5}, id="removed-total-alias"),
    ],
)
def test_invalid_search_settings(settings: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        EvolutionaryOptimizerConfig.model_validate(settings)


def test_custom_early_stopping_settings_remain_open() -> None:
    config = EvolutionaryOptimizerConfig(max_candidates=5, max_rounds=None, terminator_config={"patience": 2})
    assert config.terminator_config == {"patience": 2}
    assert config.model_dump()["terminator_config"] == {"patience": 2}


@pytest.mark.parametrize(
    ("rounds", "candidates"),
    [
        pytest.param(2, 5, id="both-positive"),
        pytest.param(0, 5, id="zero-rounds"),
        pytest.param(2, 0, id="zero-candidates"),
        pytest.param(0, 0, id="both-zero"),
    ],
)
def test_conflicting_search_limits_are_rejected(rounds: int, candidates: int) -> None:
    with pytest.raises(ValidationError, match="max_rounds and max_candidates cannot both be set"):
        EvolutionaryOptimizerConfig(max_rounds=rounds, max_candidates=candidates)
