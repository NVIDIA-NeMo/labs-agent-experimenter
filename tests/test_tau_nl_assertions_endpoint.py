# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tau2 NL-assertion judge never falls back to LiteLLM's default endpoint."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
COPIES = [
    ROOT / "benchmarks/tau-banking/task-template/environment/runtime-server/evaluate.py",
    ROOT / "benchmarks/tau-banking/task-template/tests/evaluate.py",
    *sorted(
        (ROOT / "tests/experimenter/fixtures/rationalizer_e2e/tasks").glob("tau2-banking-knowledge-*/**/evaluate.py")
    ),
]


def _override(path: Path, default_args: dict[str, Any]) -> dict[str, Any]:
    # Run only _override_tau2_nl_assertions_model; the module imports tau2 at load time.
    tree = ast.parse(path.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_override_tau2_nl_assertions_model"
    )
    tau2_config = SimpleNamespace(DEFAULT_LLM_NL_ASSERTIONS_ARGS=default_args)
    namespace: dict[str, Any] = {
        "importlib": SimpleNamespace(import_module=lambda name: tau2_config),
        "os": __import__("os"),
        "sys": SimpleNamespace(modules={}),
        "_to_litellm_model": lambda model: model,
        "DEFAULT_TAU2_NL_ASSERTIONS_MODEL": "judge",
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    namespace["_override_tau2_nl_assertions_model"]()
    return tau2_config.DEFAULT_LLM_NL_ASSERTIONS_ARGS


@pytest.mark.parametrize("path", COPIES, ids=lambda path: str(path.relative_to(ROOT)))
def test_judge_requires_an_endpoint(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INFERENCE_BASE_URL", raising=False)
    monkeypatch.setenv("INFERENCE_API_KEY", "test-key")
    with pytest.raises(RuntimeError, match="INFERENCE_BASE_URL is required for the NL-assertion judge"):
        _override(path, {"temperature": 0.0})


@pytest.mark.parametrize("path", COPIES, ids=lambda path: str(path.relative_to(ROOT)))
def test_judge_uses_environment_endpoint_or_explicit_override(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_BASE_URL", "https://inference.example.test/v1")
    assert _override(path, {"temperature": 0.0})["api_base"] == "https://inference.example.test/v1"
    monkeypatch.delenv("INFERENCE_BASE_URL")
    explicit = _override(path, {"api_base": "https://judge.example.test/v1"})
    assert explicit["api_base"] == "https://judge.example.test/v1"
