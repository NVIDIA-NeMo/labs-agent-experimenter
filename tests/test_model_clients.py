# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct model requests, role assignment, and run-scoped ownership."""

from unittest.mock import AsyncMock

import pytest

from experimenter import model_clients as models


def test_default_connection_needs_no_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXPERIMENTER_DEFAULT_MODEL", "served-model")
    monkeypatch.setenv("EXPERIMENTER_DEFAULT_ENDPOINT", "https://models.example/v1")
    for suffix in ("MODEL", "ENDPOINT", "CLIENT", "REASONING_EFFORT", "BACKEND_FORMAT", "API_KEY_ENV"):
        monkeypatch.delenv(f"EXPERIMENTER_FAST_{suffix}", raising=False)
    refs = models.configured_model_refs()
    assert refs.default.model == "served-model"
    assert not refs.overrides


@pytest.mark.parametrize("client", ["completions", "responses"])
def test_openai_request_contract_and_credential_reference(
    monkeypatch: pytest.MonkeyPatch, client: models.ModelClient
) -> None:
    calls: list[tuple[str, dict]] = []
    monkeypatch.setenv("TEST_MODEL_KEY", "test-only-credential")
    connection = models.ModelConnection(
        model="served-model",
        endpoint="https://models.example/v1",
        client=client,
        reasoning_effort="high",
        api_key_env="TEST_MODEL_KEY",
    )

    def constructor(model, **kwargs):
        calls.append((model, kwargs))

    monkeypatch.setattr(models, "CompletionClient", constructor)
    monkeypatch.setattr(models, "ResponsesClient", constructor)
    models._model_client(connection)
    model, kwargs = calls[0]
    assert model == kwargs["base_model"] == "openai/served-model"
    assert kwargs["api_base"] == connection.endpoint
    assert kwargs["api_key"] == "test-only-credential"
    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["extra_headers"] == {"accept-encoding": "identity"}
    assert kwargs["drop_params"] is True
    assert kwargs.get("_skip_responses_api_bridge") == (True if client == "completions" else None)
    assert "test-only-credential" not in repr(connection)


@pytest.mark.asyncio
async def test_identical_connections_share_one_owned_client(monkeypatch: pytest.MonkeyPatch) -> None:
    connection = models.ModelConnection(model="served-model", endpoint="https://models.example/v1")
    client = AsyncMock()
    created: list[models.ModelConnection] = []

    def construct(connection: models.ModelConnection):
        created.append(connection)
        return client

    monkeypatch.setattr(models, "_model_client", construct)
    refs = models.ConfiguredModelRefs(connection, {"rationalizer": connection})
    clients = await models.resolve_model_clients(refs)
    assert clients.default is clients.overrides["rationalizer"] is client
    outer = models.ConfiguredModelClients(default=AsyncMock())
    with models.activate_model_clients(outer):
        with models.activate_model_clients(clients):
            assert models.get_configured_model_refs() is refs
            assert models.get_default_model() is models.get_component_model("rationalizer") is client
        assert models.get_default_model() is outer.default
    await clients.aclose()
    assert created == [connection]
    client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_partial_construction_closes_the_created_client(monkeypatch: pytest.MonkeyPatch) -> None:
    default = models.ModelConnection(model="default", endpoint="https://models.example/v1")
    override = models.ModelConnection(model="other", endpoint="https://models.example/v1")
    client = AsyncMock()

    def construct(connection: models.ModelConnection):
        if connection == override:
            raise RuntimeError("construction failed")
        return client

    monkeypatch.setattr(models, "_model_client", construct)
    with pytest.raises(RuntimeError, match="construction failed"):
        await models.resolve_model_clients(models.ConfiguredModelRefs(default, {"rationalizer": override}))
    client.aclose.assert_awaited_once()


def test_missing_credentials_fail_before_client_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_MISSING_MODEL_KEY", raising=False)
    connection = models.ModelConnection(
        model="served-model", endpoint="https://models.example/v1", api_key_env="TEST_MISSING_MODEL_KEY"
    )
    with pytest.raises(ValueError, match="credential environment variable is missing"):
        connection.validate()


@pytest.mark.parametrize("credential_reference", ["nvapi-private-secret", "private_secret_value", "bad name"])
def test_credential_reference_errors_do_not_echo_values(monkeypatch, credential_reference: str) -> None:
    monkeypatch.delenv(credential_reference, raising=False)
    connection = models.ModelConnection(
        model="served-model", endpoint="https://models.example/v1", api_key_env=credential_reference
    )
    with pytest.raises(ValueError) as error:
        connection.validate()
    assert credential_reference not in str(error.value)
    assert credential_reference not in repr(connection)


def test_responses_requires_openai_wire_format() -> None:
    connection = models.ModelConnection(
        model="served-model",
        endpoint="https://models.example/v1",
        client="responses",
        backend_format="ANTHROPIC_MESSAGES",
    )
    with pytest.raises(ValueError, match="OpenAI-compatible"):
        connection.validate()


@pytest.mark.parametrize("role", ["CODE_CHANGE_PROPOSER", "RATIONALIZER"])
def test_partial_role_override_is_rejected(monkeypatch: pytest.MonkeyPatch, role: str) -> None:
    for name in list(models.os.environ):
        if name.startswith(f"EXPERIMENTER_{role}_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv(f"EXPERIMENTER_{role}_CLIENT", "responses")
    with pytest.raises(ValueError, match=f"{role}_MODEL is required"):
        models.configured_model_refs()


def test_rationalizer_environment_preserves_complete_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXPERIMENTER_RATIONALIZER_MODEL", "astra")
    monkeypatch.setenv("EXPERIMENTER_RATIONALIZER_ENDPOINT", "https://astra.example/v1")
    monkeypatch.setenv("EXPERIMENTER_RATIONALIZER_CLIENT", "responses")
    monkeypatch.setenv("EXPERIMENTER_RATIONALIZER_REASONING_EFFORT", "high")
    refs = models.configured_model_refs()
    assert refs.overrides["rationalizer"] == models.ModelConnection(
        model="astra", endpoint="https://astra.example/v1", client="responses", reasoning_effort="high"
    )
    assert refs.overrides["rationalizer"] != refs.default


@pytest.mark.asyncio
async def test_rationalizer_routing_and_owned_client_lifetime(monkeypatch: pytest.MonkeyPatch) -> None:
    default = models.ModelConnection(model="default", endpoint="https://models.example/v1")
    rationalizer = models.ModelConnection(model="astra", endpoint="https://astra.example/v1", client="responses")
    default_client, rationalizer_client = AsyncMock(), AsyncMock()
    monkeypatch.setattr(
        models, "_model_client", lambda ref: rationalizer_client if ref == rationalizer else default_client
    )
    clients = await models.resolve_model_clients(models.ConfiguredModelRefs(default, {"rationalizer": rationalizer}))
    with models.activate_model_clients(clients):
        assert models.get_default_model() is default_client
        assert models.get_component_model("rationalizer") is rationalizer_client
        from experimenter.experimenter.components.rationalizer import Rationalizer

        assert Rationalizer(workspace=models.os.getcwd()).llm is rationalizer_client
        assert Rationalizer(workspace=models.os.getcwd(), llm=default_client).llm is default_client
    await clients.aclose()
    default_client.aclose.assert_awaited_once()
    rationalizer_client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_rationalizer_construction_failure_closes_other_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    default = models.ModelConnection(model="default", endpoint="https://models.example/v1")
    rationalizer = models.ModelConnection(model="astra", endpoint="https://astra.example/v1")
    client = AsyncMock()

    def construct(connection: models.ModelConnection):
        if connection == rationalizer:
            raise RuntimeError("rationalizer construction failed")
        return client

    monkeypatch.setattr(models, "_model_client", construct)
    with pytest.raises(RuntimeError, match="rationalizer construction failed"):
        await models.resolve_model_clients(models.ConfiguredModelRefs(default, {"rationalizer": rationalizer}))
    client.aclose.assert_awaited_once()


def test_removed_fast_environment_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXPERIMENTER_FAST_MODEL", "old-model")
    with pytest.raises(ValueError, match=r"EXPERIMENTER_FAST_.*no longer supported"):
        models.configured_model_refs()


@pytest.mark.parametrize(
    "name",
    [
        "EXPERIMENTER_RATIONALIZR_MODEL",
        "EXPERIMENTER_DEFAUT_ENDPOINT",
        "EXPERIMENTER_CODE_CHANGE_PROPOSER_ENDPONT",
        "EXPERIMENTER_RATIONALIZER_MODLE",
    ],
)
def test_misspelled_connection_environment_fails_closed(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, "test-only-value")
    with pytest.raises(ValueError, match="Unknown model connection environment setting"):
        models.configured_model_refs()


def test_connection_environment_leaves_runtime_and_test_settings_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "EXPERIMENTER_CLI_FORMAT",
        "EXPERIMENTER_CODING_AGENT_MODEL",
        "EXPERIMENTER_RATIONALIZER_E2E_MODEL",
        "EXPERIMENTER_DEFAULT_PROVIDER",
    ):
        monkeypatch.setenv(name, "test-only-value")
    assert not models.configured_model_refs().overrides
