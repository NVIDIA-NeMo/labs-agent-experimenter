# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime schema validation and comparison invariants for the blog suite."""

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import TypeAdapter

from benchmarks import runner
from benchmarks.config import ExperimentConfig, load_experiment_config
from experimenter.experimenter.components.evaluator.harbor_native import HarborEvaluatorConfig
from experimenter.experimenter.strategies.autosaddler import AutoSaddlerStrategyConfig
from experimenter.model_clients import ConfiguredModelRefs

_ROOT = Path(__file__).resolve().parents[1] / "experiments" / "blog"


def _read(name: str) -> dict[str, Any]:
    return yaml.safe_load((_ROOT / name).read_text())


def _contract(name: str) -> ExperimentConfig:
    payload = _read(name)
    repository = _ROOT.parents[1]
    # Supply the pins injected by the local-contract CLI without needing prepared datasets.
    payload.update(
        experimenter_repository=str(repository),
        experimenter_sha="a" * 40,
        registry_url=str(repository),
        registry_sha="a" * 40,
    )
    return ExperimentConfig.model_validate(payload)


# GAIA2 gives every method 45 built candidates; the other benchmarks keep 30.
_CANDIDATE_BUDGETS = {"gaia2": 45}


def _candidate_budget(config: dict[str, Any]) -> int:
    return _CANDIDATE_BUDGETS.get(config["benchmark_name"], 30)


# GAIA2 runs its baseline and held-out test evaluations at 50 parallel trials and
# every method's search evaluations at 16. Other benchmarks use one value for both.
_SEARCH_CONCURRENCY = {"gaia2": 16}


def _search_concurrency(config: dict[str, Any]) -> int:
    return _SEARCH_CONCURRENCY.get(config["benchmark_name"], config["profile"]["evaluation_concurrency"])


_EXPERIMENTS = [
    {"id": path.stem, "benchmark": _read(path.name)["baselines"][0], "configs": [path.name]}
    for path in sorted(_ROOT.glob("*.yaml"))
    if not path.stem.endswith("-baseline")
]


def test_plan_coverage_and_one_config_per_method() -> None:
    expected = {
        "dabstep-langchain": {"experimenter", "autosaddler", "codex"},
        "gaia2-langchain": {"experimenter", "experimenter-v2", "autosaddler", "codex", "experimenter-codex"},
        "tau-banking-nooa": {"experimenter", "autosaddler"},
        "digbench-nooa": {"experimenter", "autosaddler", "astra-rationalizer-experimenter"},
        "terminal-bench-2-1-nooa": {"experimenter", "autosaddler"},
        "dataspace-nooa": {"experimenter"},
    }
    assert {entry["id"] for entry in _EXPERIMENTS} == {
        f"{benchmark}-{method}" for benchmark, methods in expected.items() for method in methods
    }
    filenames = set()
    profiles = set()
    for entry in _EXPERIMENTS:
        assert len(entry["configs"]) == 1
        for filename in entry["configs"]:
            config = _read(filename)
            assert filename not in filenames
            assert config["profile_name"] not in profiles
            filenames.add(filename)
            profiles.add(config["profile_name"])
    baselines = {f"{benchmark}-baseline.yaml" for benchmark in expected}
    assert {path.name for path in _ROOT.glob("*.yaml")} == filenames | baselines
    for filename in filenames | baselines:
        config = _read(filename)
        stem = Path(filename).stem
        assert stem.startswith(f"{config['baselines'][0]}-")
        assert config["profile_name"] == f"blog-{stem}"


@pytest.mark.parametrize("path", sorted(_ROOT.glob("*.yaml")), ids=lambda path: path.stem)
def test_contract_uses_current_runtime_schemas(path: Path) -> None:
    config = _contract(path.name)
    config.model_refs()
    optimizer = config.profile.optimizer
    if optimizer is not None:
        HarborEvaluatorConfig.model_validate(optimizer.outcome_evaluator_config)
        if optimizer.strategy == "autosaddler":
            settings = AutoSaddlerStrategyConfig.model_validate(optimizer.strategy_config)
            assert settings.max_candidate == _candidate_budget(_read(path.name))


@pytest.mark.parametrize("path", sorted(_ROOT.glob("*.yaml")), ids=lambda path: path.stem)
def test_model_connections_use_current_schema_and_preserve_assignments(path: Path) -> None:
    config = _read(path.name)
    assert not any(key.startswith(("experimenter_default_", "experimenter_fast_")) for key in config)
    if config["baseline_only"] or config.get("improver") == "coding-agent":
        assert "model_connections" not in config
        return
    if config.get("improver") == "experimenter-codex":
        # Codex runs every optimizer role on the quality model of the comparison's Experimenter run.
        assert "model_connections" not in config
        experimenter = _read(f"{config['baselines'][0]}-experimenter.yaml")
        # The two loops differ only in who runs them, so they read the same run config.
        assert config["profile"]["optimizer"] == experimenter["profile"]["optimizer"]
        quality = experimenter["model_connections"]["default"]
        codex = config["codex"]["codex"]
        assert codex["model"] == quality["model"]
        assert codex["reasoning_effort"] == quality["reasoning_effort"]
        assert codex["approval_policy"] == "never"
        assert codex["provider"] == {"base_url": quality["endpoint"], "api_key_env": quality["api_key_env"]}
        return

    # Preserve the explicit component assignments as well as their schema validity.
    connections = config["model_connections"]
    refs = TypeAdapter(ConfiguredModelRefs).validate_python(
        {
            "default": connections["default"],
            "overrides": {role: connection for role, connection in connections.items() if role != "default"},
        }
    )
    expected_roles = {
        "default",
        "convergence_terminator",
        "goal_tree_generator",
        "goal_tree_trajectory_scorer",
    }
    astra_rationalizer = path.stem == "digbench-nooa-astra-rationalizer-experimenter"
    if astra_rationalizer:
        expected_roles.add("rationalizer")
    assert set(refs.connections()) == expected_roles
    for role, connection in refs.connections().items():
        model = "sol" if role == "rationalizer" else "terra" if role == "default" else "luna"
        expected_model = (
            "openai/openai/gpt-6-astra"
            if role == "rationalizer" and astra_rationalizer
            else f"openai/openai/gpt-5.6-{model}"
        )
        assert connection.model == expected_model
        assert connection.reasoning_effort == ("medium" if role in {"default", "rationalizer"} else "low")
        assert connections[role]["client"] == connection.client == "responses"
        assert connection.endpoint == "${INFERENCE_BASE_URL}"
        assert connection.api_key_env == "INFERENCE_API_KEY"


@pytest.mark.parametrize("entry", _EXPERIMENTS, ids=lambda entry: entry["id"])
def test_methods_share_workload_and_evaluation_contract(entry: dict[str, Any]) -> None:
    benchmark = entry["benchmark"]
    baseline = _read(f"{benchmark}-baseline.yaml")
    reference = baseline["profile"]
    tasks = reference["tasks"]
    assert set(tasks["test"]).isdisjoint(tasks["train"] + tasks["validation"])
    overlap = set(tasks["train"]) & set(tasks["validation"])
    assert overlap == (set(tasks["train"]) if benchmark == "dabstep-langchain" else set())
    for split in ("train", "validation", "test"):
        assert len(tasks[split]) == len(set(tasks[split]))
    for filename in entry["configs"]:
        config = _read(filename)
        assert not {"registry_url", "registry_sha", "experimenter_sha", "experimenter_repository"} & config.keys()
        assert config["benchmark_path"].startswith("../../benchmarks/")
        profile = config["profile"]
        for key in (
            "benchmark_path",
            "benchmark_name",
            "baselines",
            "registry_sha",
            "environment",
            "allowed_hosts",
            "envs_from_host",
            "bridge_max_concurrent_evaluations",
        ):
            assert config.get(key) == baseline.get(key)
        for key in ("tasks", "evaluation_attempts", "evaluation_concurrency", "agent_timeout_multiplier"):
            assert profile[key] == reference[key]
        assert profile.get("force_build", True) == reference.get("force_build", True)
        assert profile["evaluation_attempts"] == 3

        contract = _contract(filename)
        resolved = runner._resolved_optimizer_config(
            profile=contract.profile,
            coding_agent=contract.coding_agent,
            allowed_hosts=contract.allowed_hosts,
            agent_env=contract.environment,
        )
        evaluator = HarborEvaluatorConfig.model_validate(resolved.outcome_evaluator_config)
        assert config["bridge_max_concurrent_evaluations"] == resolved.max_proposals
        assert evaluator.n_attempts == 1
        assert evaluator.n_concurrent_trials == _search_concurrency(config)
        assert evaluator.agent_timeout_multiplier == profile["agent_timeout_multiplier"]
        assert evaluator.verifier_timeout_multiplier == (2.0 if benchmark == "terminal-bench-2-1-nooa" else 1.0)
        assert evaluator.agent_setup_timeout_multiplier == evaluator.environment_build_timeout_multiplier == 1.0
        assert evaluator.force_build == contract.profile.force_build
        assert evaluator.agent_env == contract.environment
        assert evaluator.allowed_hosts == contract.allowed_hosts
        assert (evaluator.agent_model_name or evaluator.agent_env["AUT_MODEL_NAME"]) == config["environment"][
            "AUT_MODEL_NAME"
        ]
        assert evaluator.retry.max_retries == 2
        assert "AgentTimeoutError" not in (evaluator.retry.exclude_exceptions or ())
        assert evaluator.trace_dir == "/workspace/traces"
        assert evaluator.trace_format == "otlp"
        assert resolved.outcome_evaluator_config["evaluation_timeout_sec"] == 57600
        quality = _read(f"{benchmark}-experimenter.yaml")["model_connections"]["default"]
        if contract.coding_agent is not None:
            assert contract.coding_agent.evaluation_attempts == 1
            assert contract.coding_agent.model == quality["model"]
            assert contract.coding_agent.reasoning_effort == quality["reasoning_effort"]
            assert contract.coding_agent.inference_base_url == quality["endpoint"]
            continue
        optimizer = profile["optimizer"]
        batch_size = min(15, len(tasks["train"]))
        assert optimizer["max_train_batch_tasks"] == batch_size
        assert optimizer.get("train_batch_seed", 0) == 0
        if optimizer["strategy"] == "autosaddler":
            settings = optimizer["strategy_config"]
            assert settings["train_minibatch_size"] == batch_size
            assert settings["seed"] == 0
            assert settings["sdk_model"] == quality["model"]
            assert settings["sdk_effort"] == quality["reasoning_effort"]
            assert settings["sdk_backend"] == "codex"
            assert contract.environment["INFERENCE_BASE_URL"] == quality["endpoint"]
        else:
            assert optimizer["max_trajectory_tasks"] == 8
            assert optimizer["max_survivors"] == 3
            assert optimizer["analyzer_config"]["max_trials"] == batch_size
            assert optimizer["analyzer_config"]["max_divergent_pairs"] == 5
        expected_metric = {"digbench": "progress"}.get(config["benchmark_name"], "reward")
        assert [metric["name"] for metric in optimizer["objective_function"]] == [expected_metric]


@pytest.mark.parametrize("entry", _EXPERIMENTS, ids=lambda entry: entry["id"])
def test_candidate_budget_is_global_and_has_no_competing_ceiling(entry: dict[str, Any]) -> None:
    for filename in entry["configs"]:
        config = _read(filename)
        budget = _candidate_budget(config)
        if config.get("improver") == "coding-agent":
            assert config["coding_agent"]["candidate_count"] == budget
            assert config["coding_agent"]["max_runtime_seconds"] is None
            assert "optimizer" not in config["profile"]
            continue
        optimizer = config["profile"]["optimizer"]
        assert optimizer["max_candidates"] == budget
        assert optimizer["max_rounds"] is None
        assert optimizer["max_proposals"] == 3
        assert optimizer["terminator"] is None
        assert "min_rounds_before_stopping" not in optimizer
        if optimizer["strategy"] == "autosaddler":
            settings = optimizer["strategy_config"]
            assert settings["max_candidate"] == budget
            assert settings["max_metric_calls"] is None
            assert "max_candidate_proposals" not in settings


def test_digbench_astra_changes_only_the_rationalizer_connection() -> None:
    terra = _read("digbench-nooa-experimenter.yaml")
    astra = _read("digbench-nooa-astra-rationalizer-experimenter.yaml")
    assert astra.pop("profile_name") == "blog-digbench-nooa-astra-rationalizer-experimenter"
    terra.pop("profile_name")
    rationalizer = astra["model_connections"].pop("rationalizer")
    assert astra == terra
    assert rationalizer == {**terra["model_connections"]["default"], "model": "openai/openai/gpt-6-astra"}

    config = load_experiment_config(_ROOT / "digbench-nooa-astra-rationalizer-experimenter.yaml")
    refs = config.model_refs()
    assert refs is not None
    assert refs.connections()["rationalizer"].model == "openai/openai/gpt-6-astra"
    assert refs.default.model == "openai/openai/gpt-5.6-terra"
