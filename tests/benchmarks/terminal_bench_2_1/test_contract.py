# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preserve benchmark selection and model settings in the standalone contract."""

import ast
import hashlib
import json
import random
import subprocess
import sys
import tomllib
from pathlib import Path

import yaml

from benchmarks.config import load_experiment_config

ROOT = Path(__file__).resolve().parents[3]


def test_nemotron_development_split_preserves_the_broader_evaluation_contract() -> None:
    config = load_experiment_config(ROOT / "experiments/terminal-bench-2-1-nemotron-3-5-super-vl-experimenter.yaml")
    tasks = config.profile.tasks
    assert tasks.train == ["build-cython-ext", "large-scale-text-editing", "polyglot-rust-c"]
    assert tasks.validation == ["fix-git", "build-pmars", *tasks.train]
    full = load_experiment_config(ROOT / "experiments/terminal-bench-2-1-experimenter.yaml").profile.tasks
    corpus = set(full.train) | set(full.validation) | set(full.test)
    assert len(corpus) == 89
    eligible = sorted(corpus - set(tasks.validation))
    assert len(eligible) == 84
    assert tasks.test == ["raman-fitting", "portfolio-optimization", "sanitize-git-repo", "password-recovery"]
    broader = load_experiment_config(ROOT / "experiments/terminal-bench-2-1-nemotron-3-5-super-vl-generalization.yaml")
    assert broader.profile.tasks.train == tasks.train
    assert broader.profile.tasks.validation == tasks.validation
    assert broader.profile.tasks.test == random.Random(20261016).sample(eligible, 10)
    assert set(tasks.test) < set(broader.profile.tasks.test)
    assert config.profile_name != broader.profile_name
    assert len(tasks.test) * config.profile.evaluation_attempts == config.profile.evaluation_concurrency == 20
    assert not set(tasks.test) & (set(tasks.train) | set(tasks.validation))
    assert config.profile.evaluation_attempts == 5
    assert config.profile.force_build is False


def test_baseline_preserves_registry_source_except_model_and_instruction_prefill() -> None:
    baseline = ROOT / "benchmarks/terminal-bench-2-1/baselines/nooa"
    # AST hashes permit copyright headers and formatting without changing prompts or behavior.
    for name, expected in {
        "agent.py": "d3468eeaca75b54a2f283e85de8b22dc0172908f10e31e6cb5e018c3df22becb",
        "main.py": "042b2ab7b4b745094509ada663f362723c8974cad6dcd0f389512688efc45988",
    }.items():
        # Python 3.13 began omitting empty fields by default; retain the 3.12 representation.
        options = {"show_empty": True} if sys.version_info >= (3, 13) else {}
        tree = ast.parse((baseline / name).read_text())
        if name == "agent.py":
            # Restore the required model, required endpoint, and unlimited instruction
            # prefill changes before comparing the original registry fingerprint.
            tree.body = [
                node for node in tree.body if not (isinstance(node, ast.ImportFrom) and node.module == "typing")
            ]
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.module == "nooa":
                    assert [alias.name for alias in node.names] == ["Agent", "spec"]
                    node.names = [ast.alias(name="Agent")]
            [agent_class] = [node for node in tree.body if isinstance(node, ast.ClassDef)]
            [solve] = [node for node in agent_class.body if isinstance(node, ast.AsyncFunctionDef)]
            instruction = solve.args.args[1]
            assert ast.dump(instruction.annotation) == ast.dump(
                ast.parse("Annotated[str, spec(max_string=None)]", mode="eval").body
            )
            instruction.annotation = ast.Name(id="str", ctx=ast.Load())
            assert (
                len(solve.body) == 1 and isinstance(solve.body[0], ast.Expr) and solve.body[0].value.value is Ellipsis
            )
            solve.body.insert(0, ast.parse('self.context["instruction"] = instruction').body[0])
            [model] = [
                node
                for node in tree.body
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "model" for target in node.targets)
            ]
            assert ast.dump(model.value) == ast.dump(ast.parse('os.environ["AUT_MODEL_NAME"]', mode="eval").body)
            model.value = ast.parse(
                'os.environ.get("AUT_MODEL_NAME", "openai/nvidia/nvidia/nemotron-3-ultra")', mode="eval"
            ).body
            [client] = [
                node
                for node in tree.body
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "llm" for target in node.targets)
            ]
            [api_base] = [keyword for keyword in client.value.keywords if keyword.arg == "api_base"]
            endpoint = api_base.value.values[1]
            assert ast.dump(endpoint) == ast.dump(ast.parse('os.environ["INFERENCE_BASE_URL"]', mode="eval").body)
            api_base.value.values[1] = ast.parse(
                'os.environ.get("INFERENCE_BASE_URL", "https://inference-api.nvidia.com/v1")', mode="eval"
            ).body
        serialized = ast.dump(tree, **options)
        assert hashlib.sha256(serialized.encode()).hexdigest() == expected
    assert hashlib.sha256((baseline / "uv.lock").read_bytes()).hexdigest() == (
        "de46b783f84b80b456e814af050a9a95dda562c86d2ecd6a8eef886e124125cf"
    )
    project = tomllib.loads((baseline / "pyproject.toml").read_text())
    assert project["tool"]["uv"]["sources"]["nooa"]["url"] == (
        "https://github.com/NVIDIA-NeMo/labs-OO-Agents/archive/54fe49c1d2360643439c287e9a25d9bf3178df2e.tar.gz"
    )


def test_standalone_contract_has_explicit_workload_and_generation_settings() -> None:
    path = ROOT / "experiments/terminal-bench-2-1-experimenter.yaml"
    raw = yaml.safe_load(path.read_text())
    config = load_experiment_config(path)
    assert config.benchmark_path == ROOT / "benchmarks/terminal-bench-2-1"
    assert config.baselines == ["terminal-bench-2-1-nooa"]
    expected_splits = [
        ("train", (30, "a7d9f4b73fc416307ccfef3a999e55c41ade447182f0c3cecc4ad2a7ff1e6bc9")),
        ("validation", (19, "6ddb5dde8c7d006c65a7ca88a28af675d701340af5a1ed1f9a4407677d0049e0")),
        ("test", (40, "4c61c3e01d34d8eae8370b67fc0faab9cadf9ae3d170c4ca6b13475ed35b7d9c")),
    ]
    for role, (count, digest) in expected_splits:
        tasks = getattr(config.profile.tasks, role)
        assert len(tasks) == count
        assert hashlib.sha256(json.dumps(tasks, separators=(",", ":")).encode()).hexdigest() == digest
    assert config.profile.tasks.allow_task_overlap is False
    assert config.profile.evaluation_attempts == 1
    assert config.profile.evaluation_concurrency == 30
    assert config.profile.agent_timeout_multiplier == 3.0
    assert config.profile.force_build is False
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
    assert optimizer.min_rounds_before_stopping == 10
    assert optimizer.max_proposals == 3
    assert optimizer.max_survivors == 3
    assert optimizer.max_train_batch_tasks == 20
    assert optimizer.max_trajectory_tasks == 3
    assert optimizer.train_batch_seed == 0
    assert optimizer.outcome_evaluator_config["n_concurrent_trials"] == 15
    assert optimizer.outcome_evaluator_config["trace_format"] == "otlp"
    assert not {"registry_url", "registry_sha", "experimenter_repository", "workspace"} & raw.keys()
    for relative in ("baselines/nooa/uv.lock", "baselines/nooa/ETHOS.md"):
        assert (config.benchmark_path / relative).is_file()


def test_downloaded_content_is_ignored_and_excluded_from_distributions() -> None:
    result = subprocess.run(
        ["git", "check-ignore", "benchmarks/terminal-bench-2-1/datasets/task/instruction.md"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "benchmarks/terminal-bench-2-1/datasets/" in result.stdout
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
    for target in ("wheel", "sdist"):
        assert "benchmarks/*/datasets/**" in metadata["tool"]["hatch"]["build"]["targets"][target]["exclude"]
