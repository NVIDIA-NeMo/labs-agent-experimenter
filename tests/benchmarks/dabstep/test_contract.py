# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The standalone contract preserves the existing DABstep workload."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from benchmarks.config import load_experiment_config

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "path",
    [ROOT / "experiments/dabstep-experimenter.yaml", *sorted((ROOT / "experiments/blog").glob("dabstep-*.yaml"))],
    ids=lambda path: path.stem,
)
def test_contracts_replace_incorrect_task_without_validation_duplicates(path: Path) -> None:
    """Exclude task 2697 while retaining task 2729 exactly once in each selected split."""
    tasks = load_experiment_config(path).profile.tasks
    assert [len(getattr(tasks, split)) for split in ("train", "validation", "test")] == [10, 59, 394]
    assert tasks.train.count("dabstep-2729") == tasks.validation.count("dabstep-2729") == 1
    assert "dabstep-2697" not in tasks.train + tasks.validation + tasks.test
    assert hashlib.sha256(json.dumps(tasks.test, separators=(",", ":")).encode()).hexdigest() == (
        "3b2339022a01d1a397a6ebf5cea95375f68bd489f490b731fb6a348a325e449f"
    )


def test_standalone_contract_has_explicit_workload_and_generation_settings() -> None:
    path = ROOT / "experiments/dabstep-experimenter.yaml"
    raw = yaml.safe_load(path.read_text())
    config = load_experiment_config(path)
    assert config.benchmark_path == ROOT / "benchmarks/dabstep"
    assert config.baselines == ["dabstep-nooa"]
    expected_splits = [
        ("train", (10, "d9f982d27b9dca36a277bdf904dc225e38df4466eff526e44bb6ba4aa41109dc")),
        ("validation", (59, "6f09329352da729235d337c3b5134511b9e45823d2bb418a59f2df73bf27bce4")),
        ("test", (394, "3b2339022a01d1a397a6ebf5cea95375f68bd489f490b731fb6a348a325e449f")),
    ]
    for role, (count, digest) in expected_splits:
        tasks = getattr(config.profile.tasks, role)
        assert len(tasks) == count
        assert hashlib.sha256(json.dumps(tasks, separators=(",", ":")).encode()).hexdigest() == digest
    assert config.profile.tasks.allow_task_overlap is True
    assert config.profile.evaluation_attempts == 1
    assert config.profile.evaluation_concurrency == 50
    assert config.profile.agent_timeout_multiplier == 1.0
    assert config.environment == {
        "AUT_MODEL_NAME": "openai/nvidia/deepseek-ai/deepseek-v4-flash",
        "AUT_REASONING_EFFORT": "high",
        "INFERENCE_BASE_URL": "https://inference.example.test/v1",
        "OPENAI_BASE_URL": "https://inference.example.test/v1",
    }
    assert config.envs_from_host == ["PATH", "INFERENCE_API_KEY"]
    assert config.allowed_hosts == ["inference.example.test"]
    for role, model, effort in (
        ("default", "gpt-5.6-terra", "medium"),
        ("convergence_terminator", "gpt-5.6-luna", "low"),
    ):
        assert config.model_connections[role].model == f"openai/openai/{model}"
        assert config.model_connections[role].reasoning_effort == effort
        assert config.model_connections[role].client == "responses"
    optimizer = config.profile.optimizer
    assert optimizer is not None
    assert optimizer.strategy == "evolutionary"
    assert optimizer.max_rounds == 15
    assert optimizer.min_rounds_before_stopping == 5
    assert optimizer.max_proposals == 3
    assert optimizer.max_survivors == 3
    assert optimizer.max_train_batch_tasks == 10
    assert optimizer.max_trajectory_tasks == 5
    assert optimizer.train_batch_seed == 0
    assert optimizer.outcome_evaluator_config["n_concurrent_trials"] == 30
    assert optimizer.outcome_evaluator_config["trace_format"] == "otlp"
    assert not {"registry_url", "registry_sha", "experimenter_repository", "workspace"} & raw.keys()
    for relative in ("baselines/nooa/uv.lock", "baselines/nooa/ETHOS.md"):
        assert (config.benchmark_path / relative).is_file()


def test_downloaded_dataset_is_ignored_and_excluded_from_distributions() -> None:
    import tomllib

    result = subprocess.run(
        ["git", "check-ignore", "benchmarks/dabstep/datasets/"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "benchmarks/dabstep/datasets/" in result.stdout
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
    for target in ("sdist", "wheel"):
        assert "benchmarks/*/datasets/**" in metadata["tool"]["hatch"]["build"]["targets"][target]["exclude"]
