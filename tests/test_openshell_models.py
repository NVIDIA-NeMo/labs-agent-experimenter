# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct model connections retain their protocol across the sandbox boundary."""

import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import yaml

from experimenter import model_clients as models
from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import DatasetRef
from experimenter.model_clients import ConfiguredModelRefs, ModelClient, ModelConnection
from experimenter.openshell import launcher
from experimenter.openshell.preparation import (
    PreparedOpenShellRun,
    SandboxRunManifest,
    prepare_openshell_run,
)
from experimenter.resolve import ResolvedExperimentInputs


def prepared_run(tmp_path: Path, connection: ModelConnection) -> PreparedOpenShellRun:
    inputs = tmp_path / "input"
    inputs.mkdir()
    manifest = inputs / "run.json"
    manifest.write_text(
        SandboxRunManifest(
            agent="agent",
            train_dataset="datasets/train",
            validation_dataset="datasets/validation.binding.json",
            config=EvolutionaryOptimizerConfig(),
            framework_skills_dirs=[],
            model_refs=ConfiguredModelRefs(default=connection),
        ).model_dump_json(),
        encoding="utf-8",
    )
    return PreparedOpenShellRun(tmp_path, tmp_path / "catalog", inputs, manifest)


@pytest.mark.parametrize(("client", "path"), [("completions", "/v1/chat/completions"), ("responses", "/v1/responses")])
def test_model_provider_allows_only_the_selected_protocol(
    client: ModelClient, path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODEL_TEST_TOKEN", "host-only-secret")
    connection = ModelConnection(
        model="served-model", endpoint="https://models.example/v1", client=client, api_key_env="MODEL_TEST_TOKEN"
    )

    profile = launcher._model_provider_profile(launcher._sandbox_model_connection(connection), "model-test")

    endpoint = profile["endpoints"][0]
    assert endpoint["host"] == "models.example"
    assert endpoint["port"] == 443
    assert endpoint["tls"] == "terminate"
    assert endpoint["rules"] == [
        {"allow": {"method": "GET", "path": "/v1/models"}},
        {"allow": {"method": "POST", "path": path}},
    ]
    assert profile["credentials"][0]["env_vars"] == ["MODEL_TEST_TOKEN"]
    assert "host-only-secret" not in yaml.safe_dump(profile)
    assert all(binary.startswith(("/app/.venv/bin/python", "/usr/local/bin/python")) for binary in profile["binaries"])


def test_local_model_translation_preserves_role_settings() -> None:
    connection = ModelConnection(
        model="served-model", endpoint="http://localhost:9000/v1", client="responses", reasoning_effort="high"
    )

    translated = launcher._sandbox_model_connection(connection)

    assert translated.endpoint == "http://host.openshell.internal:9000/v1"
    assert translated.model == connection.model
    assert translated.client == connection.client
    assert translated.reasoning_effort == connection.reasoning_effort
    assert connection.endpoint == "http://localhost:9000/v1"


@pytest.mark.parametrize(
    "connection",
    [
        ModelConnection(model="served", endpoint="https://models.example/api"),
        ModelConnection(model="served", endpoint="https://models.example/v1", backend_format="ANTHROPIC_MESSAGES"),
    ],
)
async def test_unsupported_model_fails_before_preparation_or_image_build(
    tmp_path: Path, connection: ModelConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs = ConfiguredModelRefs(default=connection)
    inputs = ResolvedExperimentInputs(
        agent="unused-agent",
        ethos=None,
        train_dataset=DatasetRef(uri="unused-train"),
        validation_dataset=DatasetRef(uri="unused-validation"),
        config=EvolutionaryOptimizerConfig(),
        framework_skills_dirs=[],
    )
    experiment = tmp_path / "experiment"
    with pytest.raises(ValueError, match="OpenShell model"):
        await prepare_openshell_run(inputs, experiment_dir=experiment, model_refs=refs)
    assert not experiment.exists()

    prepared = prepared_run(tmp_path, connection)
    monkeypatch.setattr(launcher.shutil, "which", lambda *_args, **_kwargs: pytest.fail("tool lookup started"))
    with pytest.raises(launcher.OpenShellLaunchError, match="OpenShell model"):
        launcher.launch_openshell_run(prepared, experiment_dir=experiment, env={})
    assert not experiment.exists()


def test_provider_setup_limits_credentials_to_the_selected_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection = ModelConnection(model="served", endpoint="https://models.example/v1", api_key_env="MODEL_TEST_TOKEN")
    prepared = prepared_run(tmp_path, connection)
    calls: list[dict[str, Any]] = []

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(kwargs["env"])
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    runtime_env = {
        launcher.BRIDGE_TOKEN_ENV: "bridge-test-token",
        launcher.BRIDGE_URL_ENV: "http://host.openshell.internal:8765",
        launcher.BRIDGE_PROVIDER_ENV: "bridge-test",
        launcher.BRIDGE_PROVIDER_TYPE_ENV: "bridge-test",
        "MODEL_TEST_TOKEN": "host-only-secret",
        "OTHER_SECRET": "unrelated-secret",
    }

    launcher._configure_providers(prepared, runtime_env)

    assert calls[0]["MODEL_TEST_TOKEN"] == "host-only-secret"
    assert "OTHER_SECRET" not in calls[0]
    for role in ("DEFAULT",):
        provider = calls[0][f"EXPERIMENTER_{role}_PROVIDER"]
        profile = Path(calls[0]["EXPERIMENTER_PROVIDER_PROFILE_DIR"]) / f"{provider}.yaml"
        assert "host-only-secret" not in profile.read_text(encoding="utf-8")
    assert "host-only-secret" not in prepared.manifest_path.read_text(encoding="utf-8")

    old_directory = Path(calls[0]["EXPERIMENTER_PROVIDER_PROFILE_DIR"])
    (old_directory / "stale-provider.yaml").write_text("id: stale-provider\n")
    launcher._configure_providers(prepared, runtime_env)
    new_directory = Path(calls[1]["EXPERIMENTER_PROVIDER_PROFILE_DIR"])
    assert new_directory != old_directory
    assert not (new_directory / "stale-provider.yaml").exists()

    calls.clear()
    assert launcher._delete_bridge_provider("openshell", runtime_env)
    assert len(calls) == 4


@pytest.mark.parametrize("difference", [None, "model", "client", "reasoning_effort", "api_key_env"])
async def test_launch_preserves_full_connection_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, difference: str | None
) -> None:
    monkeypatch.setenv("MODEL_TEST_TOKEN", "host-only-secret")
    connection = ModelConnection(model="served", endpoint="https://models.example/v1", api_key_env="MODEL_TEST_TOKEN")
    monkeypatch.setenv("OTHER_MODEL_TOKEN", "host-only-secret")
    changes = {"model": "astra", "client": "responses", "reasoning_effort": "high", "api_key_env": "OTHER_MODEL_TOKEN"}
    rationalizer = replace(connection, **{difference: changes[difference]}) if difference else connection
    prepared = prepared_run(tmp_path, connection)
    input_manifest = SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text())
    input_manifest.model_refs = ConfiguredModelRefs(connection, {"rationalizer": rationalizer})
    prepared.manifest_path.write_text(input_manifest.model_dump_json())
    environments: list[dict[str, str]] = []
    manifests: list[SandboxRunManifest] = []
    monkeypatch.setattr(launcher.shutil, "which", lambda *_args, **_kwargs: "/bin/tool")
    configure_providers = launcher._configure_providers

    def configure(prepared_run: PreparedOpenShellRun, env: dict[str, str]) -> None:
        configure_providers(prepared_run, env)
        environments.append(env.copy())

    monkeypatch.setattr(launcher, "_configure_providers", configure)
    monkeypatch.setattr(launcher.subprocess, "run", lambda argv, **_kwargs: subprocess.CompletedProcess(argv, 0))
    monkeypatch.setattr(launcher, "_delete_bridge_provider", lambda *_args: True)

    original = prepared.manifest_path.read_bytes()

    def run_sandbox(*_args: Any) -> str:
        assert prepared.manifest_path.read_bytes() == original
        manifests.append(SandboxRunManifest.model_validate_json((_args[1] / "run.json").read_text()))
        return "done"

    monkeypatch.setattr(launcher, "_run_sandbox_script", run_sandbox)
    monkeypatch.setattr(launcher.HarborBridge, "start", lambda **_kwargs: launcher.HarborBridge("http://bridge"))

    launcher.launch_openshell_run(
        prepared,
        experiment_dir=tmp_path / "output",
        env={
            launcher.IMAGE_ENV: "custom-image",
            launcher.BRIDGE_URL_ENV: "http://host.openshell.internal:8765",
            launcher.BRIDGE_TOKEN_ENV: "bridge-token",
            "MODEL_TEST_TOKEN": "host-only-secret",
            "OTHER_MODEL_TOKEN": "host-only-secret",
        },
    )

    manifest = manifests[0]
    assert manifest.model_refs is not None
    default_key = manifest.model_refs.default.api_key_env
    assert default_key is not None
    assert manifest.model_refs.overrides["rationalizer"] is not None
    rationalizer_key = manifest.model_refs.overrides["rationalizer"].api_key_env
    assert rationalizer_key is not None
    expected = 2 if difference else 1
    assert len({default_key, rationalizer_key}) == expected
    assert len(environments[0]["EXPERIMENTER_MODEL_ROLES"].split()) == expected
    assert environments[0][rationalizer_key] == "host-only-secret"
    assert environments[0][default_key] == "host-only-secret"
    assert "host-only-secret" not in prepared.manifest_path.read_text()
    restored = SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text())
    assert restored.model_refs is not None
    assert restored.model_refs == input_manifest.model_refs
    created: list[AsyncMock] = []

    def construct(_connection: ModelConnection) -> AsyncMock:
        client = AsyncMock()
        created.append(client)
        return client

    for key in {default_key, rationalizer_key}:
        monkeypatch.setenv(key, environments[0][key])
    monkeypatch.setattr(models, "_model_client", construct)
    clients = await models.resolve_model_clients(manifest.model_refs)
    assert (clients.default is clients.overrides["rationalizer"]) is (difference is None)
    assert len(created) == expected
    await clients.aclose()
    for client in created:
        client.aclose.assert_awaited_once()


@pytest.mark.parametrize("role", ["rationalizer", "code_change_proposer", "trace_root_cause_analyzer"])
def test_component_manifest_and_provider_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str) -> None:
    default = ModelConnection(model="default", endpoint="https://models.example/v1")
    rationalizer = ModelConnection(
        model="astra",
        endpoint="https://astra.example/v1",
        client="responses",
        reasoning_effort="high",
        api_key_env="ASTRA_TEST_KEY",
    )
    prepared = prepared_run(tmp_path, default)
    manifest = SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text())
    manifest.model_refs = ConfiguredModelRefs(default, {role: rationalizer})
    prepared.manifest_path.write_text(manifest.model_dump_json())
    calls: list[dict[str, Any]] = []

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(kwargs["env"])
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    runtime_env = {
        launcher.BRIDGE_TOKEN_ENV: "bridge-token",
        launcher.BRIDGE_URL_ENV: "http://host.openshell.internal:8765",
        launcher.BRIDGE_PROVIDER_ENV: "bridge-test",
        launcher.BRIDGE_PROVIDER_TYPE_ENV: "bridge-test",
        "ASTRA_TEST_KEY": "host-only-secret",
    }
    launcher._configure_providers(prepared, runtime_env)
    provider = calls[0][f"EXPERIMENTER_{role.upper()}_PROVIDER"]
    profile = yaml.safe_load((Path(calls[0]["EXPERIMENTER_PROVIDER_PROFILE_DIR"]) / f"{provider}.yaml").read_text())
    assert profile["endpoints"][0]["host"] == "astra.example"
    assert profile["endpoints"][0]["rules"][-1]["allow"]["path"] == "/v1/responses"
    assert calls[0]["ASTRA_TEST_KEY"] == "host-only-secret"
    restored = SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text())
    assert restored.model_refs is not None
    assert restored.model_refs.overrides[role] == rationalizer
    assert "host-only-secret" not in prepared.manifest_path.read_text()
    assert role.upper() in calls[0]["EXPERIMENTER_MODEL_ROLES"].split()
    calls.clear()
    assert launcher._delete_bridge_provider("openshell", runtime_env)
    # Bridge plus the sole authenticated component: delete provider and profile.
    assert len(calls) == 4


@pytest.mark.parametrize("as_json", [False, True])
def test_old_manifest_fast_key_is_rejected(tmp_path: Path, as_json: bool) -> None:
    import json

    prepared = prepared_run(tmp_path, ModelConnection(model="default", endpoint="https://models.example/v1"))
    payload = json.loads(prepared.manifest_path.read_text())
    payload["model_refs"]["fast"] = {**payload["model_refs"]["default"], "model": "old-fast"}
    with pytest.raises(ValueError, match="fast"):
        if as_json:
            SandboxRunManifest.model_validate_json(json.dumps(payload))
        else:
            SandboxRunManifest.model_validate(payload)


def test_identical_connections_share_one_sandbox_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    connection = ModelConnection(model="shared", endpoint="https://models.example/v1", api_key_env="MODEL_TEST_TOKEN")
    prepared = prepared_run(tmp_path, connection)
    manifest = SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text())
    manifest.model_refs = ConfiguredModelRefs(
        connection, {"rationalizer": connection, "code_change_proposer": connection}
    )
    prepared.manifest_path.write_text(manifest.model_dump_json())
    calls: list[dict[str, Any]] = []

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(kwargs["env"])
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    runtime_env = {
        launcher.BRIDGE_TOKEN_ENV: "bridge-token",
        launcher.BRIDGE_URL_ENV: "http://host.openshell.internal:8765",
        launcher.BRIDGE_PROVIDER_ENV: "bridge-test",
        launcher.BRIDGE_PROVIDER_TYPE_ENV: "bridge-test",
        "MODEL_TEST_TOKEN": "host-only-secret",
    }
    launcher._configure_providers(prepared, runtime_env)
    assert calls[0]["EXPERIMENTER_MODEL_ROLES"].split() == ["DEFAULT"]
    assert "EXPERIMENTER_RATIONALIZER_PROVIDER" not in calls[0]
    calls.clear()
    assert launcher._delete_bridge_provider("openshell", runtime_env)
    assert len(calls) == 4
