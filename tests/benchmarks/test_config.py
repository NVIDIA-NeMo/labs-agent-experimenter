# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark contract policy for shared baseline reuse."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from benchmarks.config import ExperimentConfig, load_experiment_config

CONTRACT = Path(__file__).resolve().parents[2] / "experiments/digbench-experimenter.yaml"


def test_shared_baseline_is_optional_by_default() -> None:
    payload = load_experiment_config(CONTRACT).model_dump()
    payload.pop("require_shared_baseline")
    assert ExperimentConfig.model_validate(payload).require_shared_baseline is False


@pytest.mark.parametrize("required", [True, False], ids=["required", "optional"])
def test_shared_baseline_policy_round_trip(required: bool) -> None:
    payload = load_experiment_config(CONTRACT).model_dump()
    payload["require_shared_baseline"] = required
    config = ExperimentConfig.model_validate(payload)
    assert ExperimentConfig.model_validate_json(config.model_dump_json()).require_shared_baseline is required


@pytest.mark.parametrize(
    "value",
    ["true", "false", 1, 0, None],
    ids=[
        "string-true",
        "string-false",
        "integer-one",
        "integer-zero",
        "null",
    ],
)
def test_shared_baseline_policy_requires_boolean(value: str | int | None) -> None:
    payload = load_experiment_config(CONTRACT).model_dump()
    payload["require_shared_baseline"] = value
    with pytest.raises(ValidationError, match="require_shared_baseline"):
        ExperimentConfig.model_validate(payload)


def test_contract_endpoints_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_BASE_URL", "http://models.internal.test:8000/v1")

    config = load_experiment_config(CONTRACT)

    assert config.allowed_hosts[0] == "models.internal.test"
    assert config.environment["INFERENCE_BASE_URL"] == "http://models.internal.test:8000/v1"
    assert {connection.endpoint for connection in config.model_connections.values()} == {
        "http://models.internal.test:8000/v1"
    }


def test_contract_without_its_endpoint_variable_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INFERENCE_BASE_URL")

    with pytest.raises(ValueError, match=r"INFERENCE_BASE_URL is required: .*digbench-experimenter\.yaml"):
        load_experiment_config(CONTRACT)


@pytest.mark.parametrize("name", ["INFERENCE_API_KEY", "GITHUB_TOKEN", "BASE_URL_SECRET"])
def test_contract_cannot_reference_non_endpoint_variables(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(name, "sk-not-recorded")
    contract = tmp_path / "contract.yaml"
    contract.write_text(CONTRACT.read_text().replace("${INFERENCE_BASE_URL}", f"${{{name}}}", 1))

    with pytest.raises(ValueError, match=rf"references \$\{{{name}\}}; only endpoint variables") as error:
        load_experiment_config(contract)
    assert "sk-not-recorded" not in str(error.value)


def test_contract_endpoint_must_not_carry_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_BASE_URL", "https://user:sk-not-recorded@models.internal.test/v1")

    with pytest.raises(ValueError, match="INFERENCE_BASE_URL must not contain credentials") as error:
        load_experiment_config(CONTRACT)
    assert "sk-not-recorded" not in str(error.value)
