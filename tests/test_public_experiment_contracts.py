# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public comparison workloads and optimizer budgets are explicit and stable."""

import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.config import load_experiment_config
from experimenter.experimenter.components.evaluator.harbor_native import HarborEvaluatorConfig

_ROOT = Path(__file__).resolve().parents[1]
_CONTRACTS = (
    "dataspace-experimenter",
    "digbench-baseline",
    "digbench-experimenter",
    "digbench-astra-rationalizer-experimenter",
    "digbench-autosaddler",
    "gaia2-experimenter",
    "tau-banking-baseline",
    "tau-banking-experimenter",
    "tau-banking-autosaddler",
    "tau-banking-codex",
)
# Hash compact JSON arrays to guard both task membership and ordering without
# duplicating the full authored split lists as another runnable configuration.
_SPLITS = {
    "dataspace": {
        "train": (27, "a0cc66124d3722306707373dd7697ef8428ac25c198a582f4f4712eabbfbb5ac"),
        "validation": (17, "4dcc36313cf99ba198e77a49e6fdfc29bd43716bd7ee2111b2bfe81ab817185b"),
        "test": (16, "386532db2245a7574e46253cb53d6383db82ef9d12a8278f13fcf8a72ef2ac36"),
    },
    "digbench": {
        "train": (9, "976defbee943c03955592b515fa3733ba56074a027a2f251dc3c631d50c86c73"),
        "validation": (6, "0752cdefc927c8390a84caa2d42d87cb1786b22f9c31bf96f4d61179780d834b"),
        "test": (6, "09bca11893e34f1396405e7bb5c26679ac7cfd6737d0f180715882a9faec09c8"),
    },
    "gaia2": {
        "train": (75, "df37b084c69bb6539789fa7285915b8946251a2da0016baf50c18febdca475f6"),
        "validation": (65, "2bc1e82e09653c8fd2ec1917b402403654755f28e7e92108f5e8912d104d2bbe"),
        "test": (300, "ced3dce6238ff5e69d90ab1a4476d4a5060431539e34b36c3bd3186cb2cb03b4"),
    },
    "tau-banking": {
        "train": (41, "5647e9b7219d2f1b50532c97a22488e797516cc200cfd4f60a7f05afc1ef2ed7"),
        "validation": (28, "448cf903d46e0b351e6221906f548e97723896f866d17b115a3fa420ae8866bb"),
        "test": (28, "434070a828576a76f080bf865d9f3a2631f901e6fded7cd2d92d874055ce7826"),
    },
}


@pytest.mark.parametrize("name", _CONTRACTS)
def test_public_contract_uses_local_source_and_exact_ordered_splits(name: str) -> None:
    config = load_experiment_config(_ROOT / "experiments" / f"{name}.yaml")
    benchmark = next(candidate for candidate in _SPLITS if name == candidate or name.startswith(f"{candidate}-"))
    assert config.benchmark_path == _ROOT / "benchmarks" / benchmark
    assert config.benchmark_name == benchmark
    assert config.baselines == [f"{benchmark}-nooa"]
    for role, (count, digest) in _SPLITS[benchmark].items():
        task_ids = getattr(config.profile.tasks, role)
        assert len(task_ids) == count
        assert hashlib.sha256(json.dumps(task_ids, separators=(",", ":")).encode()).hexdigest() == digest
    assert config.profile.tasks.allow_task_overlap is False
    assert config.profile.evaluation_attempts == 1
    assert config.profile.agent_timeout_multiplier == (3.0 if benchmark == "dataspace" else 1.0)
    assert config.profile.evaluation_concurrency == (
        30
        if benchmark == "dataspace"
        else 6
        if benchmark == "digbench"
        else 50
        if benchmark == "gaia2"
        else 140
        if name.endswith("-codex")
        else 50
        if name.endswith("-autosaddler")
        else 30
    )
    expected_agent_model = (
        "openai/nvidia/qwen/qwen3-5-397b-a17b"
        if benchmark == "dataspace"
        else "openai/nvidia/deepseek-ai/deepseek-v4-flash"
    )
    assert config.environment["AUT_MODEL_NAME"] == expected_agent_model
    assert config.environment.get("AUT_REASONING_EFFORT") == (None if benchmark == "dataspace" else "high")
    assert config.environment["INFERENCE_BASE_URL"] == "https://inference.example.test/v1"
    expected_host_env = {
        "dataspace": {"PATH", "INFERENCE_API_KEY"},
        "digbench": {"INFERENCE_API_KEY", "DIGBENCH_API_TOKEN"},
        "gaia2": {"PATH", "INFERENCE_API_KEY"},
        "tau-banking": {"INFERENCE_API_KEY", "TAU_VERIFIER_TOKEN"},
    }
    assert set(config.envs_from_host) == expected_host_env[benchmark]
    assert not any(key.startswith("NEMO_") for key in config.environment)
    if benchmark == "tau-banking":
        assert config.environment["TAU2_USER_MODEL"] == "openai/openai/gpt-5.2"
        assert config.environment["TAU2_NL_ASSERTIONS_MODEL"] == "openai/openai/gpt-5.2"
        assert config.environment["TAU2_USER_REASONING_EFFORT"] == "low"
    assert config.baseline_only is name.endswith("-baseline")
    assert config.validate_only is False


@pytest.mark.parametrize("benchmark", ["dataspace", "gaia2"])
def test_recreated_public_optimizer_preserves_dashboard_run_settings(benchmark: str) -> None:
    expected = {
        "dataspace": {
            "concurrency": 30,
            "agent_timeout_multiplier": 3.0,
            "agent_model": "openai/nvidia/qwen/qwen3-5-397b-a17b",
            "agent_env": {},
            "max_rounds": 30,
            "min_rounds": 7,
            "max_proposals": 5,
            "max_survivors": 3,
            "analyzer_trials": 10,
            "train_batch": 30,
            "default_model": "openai/openai/gpt-5.6-terra",
            "default_effort": "medium",
            "fast_effort": "low",
        },
        "gaia2": {
            "concurrency": 16,
            "agent_timeout_multiplier": 1.0,
            "agent_model": "openai/nvidia/deepseek-ai/deepseek-v4-flash",
            "agent_env": {"AUT_REASONING_EFFORT": "high"},
            "max_rounds": 15,
            "min_rounds": 5,
            "max_proposals": 5,
            "max_survivors": 3,
            "analyzer_trials": 10,
            "train_batch": 15,
            "default_model": "openai/openai/gpt-5.6-terra",
            "default_effort": None,
            "fast_effort": None,
        },
    }[benchmark]
    config = load_experiment_config(_ROOT / "experiments" / f"{benchmark}-experimenter.yaml")
    optimizer = config.profile.optimizer
    assert optimizer is not None
    evaluation = HarborEvaluatorConfig.model_validate(optimizer.outcome_evaluator_config).model_dump()
    assert evaluation["n_attempts"] == 1
    assert evaluation["n_concurrent_trials"] == expected["concurrency"]
    assert optimizer.outcome_evaluator_config["evaluation_timeout_sec"] == 57600
    assert evaluation["agent_timeout_multiplier"] == expected["agent_timeout_multiplier"]
    assert evaluation["trace_format"] == "otlp"
    assert evaluation["trace_dir"] == "/workspace/traces"
    assert evaluation["agent_env"] == expected["agent_env"]
    assert evaluation["agent_model_name"] == expected["agent_model"]
    assert optimizer.max_rounds == expected["max_rounds"]
    assert optimizer.min_rounds_before_stopping == expected["min_rounds"]
    assert optimizer.max_proposals == expected["max_proposals"]
    assert optimizer.max_candidates is None
    assert optimizer.max_survivors == expected["max_survivors"]
    assert optimizer.analyzer_config["max_trials"] == expected["analyzer_trials"]
    assert optimizer.max_train_batch_tasks == expected["train_batch"]
    fast_roles = ("convergence_terminator", "goal_tree_generator", "goal_tree_trajectory_scorer")
    assert set(config.model_connections) == {"default", *fast_roles}
    for role in ("default", *fast_roles):
        model, effort = (
            (expected["default_model"], expected["default_effort"])
            if role == "default"
            else ("openai/openai/gpt-5.6-luna", expected["fast_effort"])
        )
        assert config.model_connections[role].model == model
        assert config.model_connections[role].client == "responses"
        assert config.model_connections[role].endpoint == "https://inference.example.test/v1"
        assert config.model_connections[role].api_key_env == "INFERENCE_API_KEY"
        assert config.model_connections[role].reasoning_effort == effort


@pytest.mark.parametrize("benchmark", ["digbench", "tau-banking"])
@pytest.mark.parametrize("approach", ["experimenter", "autosaddler"])
def test_public_optimizer_models_and_evaluation_contract(benchmark: str, approach: str) -> None:
    config = load_experiment_config(_ROOT / "experiments" / f"{benchmark}-{approach}.yaml")
    optimizer = config.profile.optimizer
    assert optimizer is not None
    assert [(metric.name, metric.direction) for metric in optimizer.objective_function] == [
        ("progress" if benchmark == "digbench" else "reward", "maximize")
    ]
    evaluation = HarborEvaluatorConfig.model_validate(optimizer.outcome_evaluator_config).model_dump()
    assert evaluation["n_attempts"] == 1
    assert evaluation["n_concurrent_trials"] == (
        6 if benchmark == "digbench" else 50 if approach == "autosaddler" else 10
    )
    assert optimizer.outcome_evaluator_config.get("evaluation_timeout_sec") == (
        None if benchmark == "digbench" and approach == "autosaddler" else 57600
    )
    assert evaluation["agent_timeout_multiplier"] == 1.0
    assert evaluation["trace_format"] == "otlp"
    assert evaluation["trace_dir"] == "/workspace/traces"
    assert evaluation["agent_env"] == {"AUT_REASONING_EFFORT": "high"}
    assert evaluation["agent_model_name"] == "openai/nvidia/deepseek-ai/deepseek-v4-flash"
    for role, model, effort in (
        ("default", "gpt-5.6-terra", "medium"),
        ("convergence_terminator", "gpt-5.6-luna", "low"),
    ):
        assert config.model_connections[role].model == f"openai/openai/{model}"
        assert config.model_connections[role].client == "responses"
        assert config.model_connections[role].endpoint == "https://inference.example.test/v1"
        assert config.model_connections[role].api_key_env == "INFERENCE_API_KEY"
        assert config.model_connections[role].reasoning_effort == (effort if approach == "autosaddler" else None)
    if approach == "experimenter":
        assert optimizer.strategy == "evolutionary"
        assert optimizer.max_rounds == 15
        assert optimizer.min_rounds_before_stopping == 8
        assert optimizer.max_proposals == 5
        assert optimizer.max_survivors == 3
        assert optimizer.max_trajectory_tasks == 3
        assert optimizer.max_train_batch_tasks == (9 if benchmark == "digbench" else 10)
        assert optimizer.train_batch_seed == 0
        assert optimizer.analyzer_config["max_trials"] == 10
        assert optimizer.analyzer_config["max_divergent_pairs"] == 5
    else:
        assert optimizer.strategy == "autosaddler"
        settings = optimizer.strategy_config
        assert settings["max_metric_calls"] == (271 if benchmark == "digbench" else 1010)
        assert settings["max_candidate"] == (22 if benchmark == "digbench" else 23)
        assert settings["train_minibatch_size"] == (9 if benchmark == "digbench" else 10)
        assert settings["seed"] == 0
        assert settings["frontier_type"] == "instance"
        assert settings["skip_session0"] is False
        assert settings["sdk_backend"] == "codex"
        assert settings["sdk_model"] == "openai/openai/gpt-5.6-terra"
        assert settings["sdk_effort"] == "medium"
        assert settings["diagnosis_patch_timeout"] == 18000.0
        assert settings["reflection_timeout"] == 3600.0
        assert settings["candidate_selection_timeout"] == 1800.0


def test_tau_codex_has_explicit_control_budget() -> None:
    config = load_experiment_config(_ROOT / "experiments/tau-banking-codex.yaml")
    assert config.improver == "coding-agent"
    assert config.profile.optimizer is None
    assert config.coding_agent is not None
    assert config.coding_agent.model_dump(
        include={
            "adapter",
            "model",
            "reasoning_effort",
            "inference_base_url",
            "max_runtime_seconds",
            "evaluation_timeout_sec",
            "max_evaluations",
            "supports_parallel_tool_calls",
        }
    ) == {
        "adapter": "codex",
        "model": "openai/openai/gpt-5.6-terra",
        "reasoning_effort": "medium",
        "inference_base_url": "https://inference.example.test/v1",
        "max_runtime_seconds": 28800,
        "evaluation_timeout_sec": 57600,
        "max_evaluations": 100,
        "supports_parallel_tool_calls": False,
    }
    assert not (_ROOT / "experiments/digbench-codex.yaml").exists()


@pytest.mark.parametrize("benchmark", ["digbench", "tau-banking"])
def test_public_baseline_matches_experimenter_evaluation(benchmark: str) -> None:
    baseline = load_experiment_config(_ROOT / "experiments" / f"{benchmark}-baseline.yaml")
    experiment = load_experiment_config(_ROOT / "experiments" / f"{benchmark}-experimenter.yaml")
    assert baseline.profile.model_dump(exclude={"optimizer"}) == experiment.profile.model_dump(exclude={"optimizer"})
    assert baseline.environment == experiment.environment
    assert baseline.allowed_hosts == experiment.allowed_hosts
    assert baseline.envs_from_host == experiment.envs_from_host
    assert baseline.profile.optimizer is None
