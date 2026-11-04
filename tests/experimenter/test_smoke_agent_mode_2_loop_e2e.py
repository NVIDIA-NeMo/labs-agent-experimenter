# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in scenario wrappers around the public foreground benchmark workflow."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from smoke_benchmark_support import (
    FIXTURE,
    ROOT,
    SCENARIOS,
    Scenario,
    assert_analysis_named_problem,
    assert_g4_rejected_narrow_fix,
    assert_repair_group,
    assert_test_results,
    assert_trajectory_scoring,
    run_benchmark,
)

from benchmarks.config import load_experiment_config
from benchmarks.environment import load_environment_file

pytestmark = [pytest.mark.e2e, pytest.mark.openshell_e2e, pytest.mark.timeout(14400)]


@dataclass(frozen=True)
class Experiment:
    """One completed benchmark, reused by its scenario assertions."""

    case: Scenario
    path: Path


@pytest.fixture(scope="session")
def _e2e_environment(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Fail missing live prerequisites; build the shared image and both task layouts."""
    assert not os.environ.get("SANDBOX_VM_ID"), (
        "Run benchmark smoke tests on the trusted OpenShell host, without SANDBOX_VM_ID"
    )
    load_environment_file(ROOT / ".env")
    refs = load_experiment_config(SCENARIOS[0].contract).model_refs()
    assert refs is not None
    for connection in refs.connections().values():
        connection.validate()
    # Direct-run compatibility uses the same explicit model settings as the contracts.
    for role, connection in refs.connections().items():
        for field in ("model", "endpoint", "client", "api_key_env", "backend_format", "reasoning_effort"):
            key = f"EXPERIMENTER_{role.upper()}_{field.upper()}"
            value = getattr(connection, field)
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    for command in (["docker", "info"], ["openshell", "status"]):
        result = subprocess.run(command, capture_output=True, check=False, timeout=30)
        assert result.returncode == 0, f"Required prerequisite failed: {' '.join(command)}"
    log = tmp_path_factory.mktemp("smoke-preparation") / "build.log"
    command = ["uv", "run", "--no-project", str(FIXTURE / "scripts/build_image.py")]
    if os.environ.get("SMOKE_AGENT_IMAGE_BUILT") == "1":
        command.append("--skip-build")
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    assert result.returncode == 0, f"Task image preparation failed; see {log}"


@pytest.fixture(scope="session")
def experiment(
    request: pytest.FixtureRequest, _e2e_environment: None, tmp_path_factory: pytest.TempPathFactory
) -> Experiment:
    """Wait for one foreground benchmark before checking its saved artifacts."""
    case = request.param
    assert isinstance(case, Scenario)
    output = tmp_path_factory.mktemp(f"smoke-benchmark-{case.name}")
    return Experiment(case, run_benchmark(case, output))


@pytest.mark.parametrize("experiment", [pytest.param(case, id=case.name) for case in SCENARIOS], indirect=True)
def test_scenario_outcome(experiment: Experiment) -> None:
    """Completion is insufficient: verify repair, rejection, diagnosis, and test evidence."""
    dataset = FIXTURE / "dataset"
    if experiment.case.name == "g4":
        assert_g4_rejected_narrow_fix(experiment.path, dataset)
    else:
        for group in experiment.case.groups:
            assert_repair_group(experiment.path, group, dataset)
            assert_analysis_named_problem(experiment.path, group)
    if experiment.case.trajectory_scoring:
        assert_trajectory_scoring(experiment.path)
    assert_test_results(experiment.path, experiment.case)


@pytest.mark.timeout(3600)
def test_direct_run(_e2e_environment: None, tmp_path: Path) -> None:
    """Retain explicit direct-run coverage independently of the benchmark suite."""
    experiment = tmp_path / "experiment"
    log = tmp_path / "direct-run.log"
    optimizer = load_experiment_config(SCENARIOS[0].contract).profile.optimizer
    assert optimizer is not None
    config_path = tmp_path / "optimizer-config.yaml"
    config_path.write_text(yaml.safe_dump(optimizer.model_dump(mode="json", exclude_unset=True)))
    command = [
        "uv",
        "run",
        "--frozen",
        "experimenter",
        "run",
        "--profile",
        str(FIXTURE / "optimizer.yaml"),
        "--config",
        str(config_path),
        "--experiment-dir",
        str(experiment),
    ]
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    assert result.returncode == 0, f"Direct run failed; see {log}"
    assert_repair_group(experiment, "g1-aggregation", FIXTURE / "dataset")
    assert_analysis_named_problem(experiment, "g1-aggregation")
