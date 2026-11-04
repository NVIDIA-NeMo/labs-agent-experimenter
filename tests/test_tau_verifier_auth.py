# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import shlex
import tomllib
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

TEMPLATE = Path(__file__).resolve().parents[1] / "benchmarks/tau-banking/task-template"


def load_endpoint() -> ModuleType:
    source = TEMPLATE / "environment/runtime-server/exec_endpoint.py"
    spec = importlib.util.spec_from_file_location("tau_exec_endpoint", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("authorization", [None, "Bearer wrong-token", "test-token", "Bearer test-token-extra"])
def test_exec_rejects_unauthorized_commands(authorization: str | None, tmp_path: Path) -> None:
    endpoint = load_endpoint()
    app = Starlette(routes=[Route("/exec", endpoint.make_exec_handler("test-token"), methods=["POST"])])
    sentinel = tmp_path / "executed"
    headers = {"Authorization": authorization} if authorization is not None else {}
    with TestClient(app) as client:
        response = client.post("/exec", json={"command": f"touch {shlex.quote(str(sentinel))}"}, headers=headers)
        assert response.status_code == 401
        # Authentication precedes even parsing the request body.
        assert client.post("/exec", content="invalid-json", headers=headers).status_code == 401
    assert not sentinel.exists()
    assert "test-token" not in response.text


def test_exec_allows_authenticated_verifier_command(tmp_path: Path) -> None:
    endpoint = load_endpoint()
    app = Starlette(routes=[Route("/exec", endpoint.make_exec_handler("test-token"), methods=["POST"])])
    with TestClient(app) as client:
        response = client.post(
            "/exec",
            json={"command": "printf verifier-ok", "cwd": str(tmp_path)},
            headers={"Authorization": "Bearer test-token"},
        )
    assert response.status_code == 200
    assert response.json() == {"returncode": 0, "stdout": "verifier-ok", "stderr": ""}


def test_runtime_requires_token_at_startup() -> None:
    with pytest.raises(RuntimeError, match="TAU_VERIFIER_TOKEN must be set"):
        load_endpoint().make_exec_handler("")


def test_token_is_scoped_to_sidecar_and_verifier() -> None:
    task = tomllib.loads((TEMPLATE / "task.toml.template").read_text())
    compose = yaml.safe_load((TEMPLATE / "environment/docker-compose.yaml").read_text())
    token = "TAU_VERIFIER_TOKEN"
    assert task["verifier"]["env"][token] == "${TAU_VERIFIER_TOKEN}"
    assert task["solution"]["env"][token] == "${TAU_VERIFIER_TOKEN}"
    assert token not in task["agent"].get("env", {})
    assert token not in task["environment"]["env"]
    assert not any(token in entry for entry in compose["services"]["main"]["environment"])
    assert any(entry.startswith(token + "=${") for entry in compose["services"]["tau3-runtime"]["environment"])
