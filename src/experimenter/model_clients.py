# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run-scoped NOOA clients connected directly to configured model endpoints."""

import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, cast, get_args
from urllib.parse import urlsplit

from nooa.unifiedllm import CompletionClient, ResponsesClient, UnifiedLLM
from pydantic import ConfigDict, with_config

ModelClient = Literal["completions", "responses"]
BackendFormat = Literal["OPENAI_CHAT", "ANTHROPIC_MESSAGES"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]
MODEL_CONNECTION_SETTINGS = ("MODEL", "ENDPOINT", "CLIENT", "REASONING_EFFORT", "BACKEND_FORMAT", "API_KEY_ENV")

ComponentModelRole = Literal[
    "evolutionary_strategy",
    "trace_root_cause_analyzer",
    "trace_analyzer",
    "rationalizer",
    "code_change_proposer",
    "code_edit_builder",
    "pareto_diversity_selector",
    "convergence_terminator",
    "goal_tree_generator",
    "goal_tree_trajectory_scorer",
]
COMPONENT_MODEL_ROLES: tuple[ComponentModelRole, ...] = get_args(ComponentModelRole)
ModelRole = Literal["default", ComponentModelRole]


@with_config(ConfigDict(extra="forbid"))
@dataclass(frozen=True)
class ModelConnection:
    """A served model and wire contract; credentials are referenced by environment name."""

    model: str
    endpoint: str
    client: ModelClient = "completions"
    reasoning_effort: ReasoningEffort | None = None
    backend_format: BackendFormat = "OPENAI_CHAT"
    api_key_env: str | None = field(default=None, repr=False)

    def validate(self) -> None:
        parsed = urlsplit(self.endpoint)
        if not self.model or parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("A served model name and an HTTP(S) endpoint are required")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Model endpoints must not contain credentials, query parameters, or fragments")
        if self.client not in {"completions", "responses"}:
            raise ValueError("Model client must be completions or responses")
        if self.reasoning_effort is not None and self.reasoning_effort not in get_args(ReasoningEffort):
            raise ValueError("Unsupported reasoning effort")
        if self.backend_format not in {"OPENAI_CHAT", "ANTHROPIC_MESSAGES"}:
            raise ValueError("Unsupported model wire format")
        if self.client == "responses" and self.backend_format != "OPENAI_CHAT":
            raise ValueError("Responses requires an OpenAI-compatible endpoint")
        if self.api_key_env is not None:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env):
                raise ValueError("API_KEY_ENV must name a credential environment variable")
            if not os.environ.get(self.api_key_env):
                raise ValueError("The configured model credential environment variable is missing or empty")


@dataclass(frozen=True)
class ConfiguredModelRefs:
    """One default connection and explicit agent-class overrides."""

    default: ModelConnection
    overrides: dict[ComponentModelRole, ModelConnection] = field(default_factory=dict)

    def connections(self) -> dict[str, ModelConnection]:
        """Return every explicit connection for validation and sandbox transport."""
        if self.overrides.keys() - set(COMPONENT_MODEL_ROLES):
            raise ValueError("Unknown component model role")
        return {"default": self.default, **self.overrides}

    def snapshot(self) -> dict[str, Any]:
        """Record the default connection and explicit agent assignments."""
        return {role: asdict(connection) for role, connection in self.connections().items()}


@dataclass(frozen=True)
class ConfiguredModelClients:
    """Resolved clients shared by all components within one experiment."""

    default: UnifiedLLM
    refs: ConfiguredModelRefs | None = None
    overrides: dict[ComponentModelRole, UnifiedLLM] = field(default_factory=dict)

    async def aclose(self) -> None:
        close_error: Exception | None = None
        clients = {id(client): client for client in (self.default, *self.overrides.values())}.values()
        for client in clients:
            try:
                await client.aclose()
            except Exception as exc:
                if close_error is None:
                    close_error = exc
                else:
                    close_error.add_note(f"Another model client also failed to close: {exc!r}")
        if close_error is not None:
            raise close_error


_ACTIVE_MODEL_CLIENTS: ContextVar[ConfiguredModelClients | None] = ContextVar(
    "experimenter_active_model_clients", default=None
)


def configured_model_refs() -> ConfiguredModelRefs:
    """Read explicit connections, with optional roles falling back to the default role."""

    if any(key.startswith("EXPERIMENTER_FAST_") for key in os.environ):
        raise ValueError("EXPERIMENTER_FAST_* is no longer supported; configure an explicit agent-class override")

    prefixes = tuple(f"EXPERIMENTER_{role.upper()}_" for role in ("default", *COMPONENT_MODEL_ROLES))
    known_names = {prefix + setting for prefix in prefixes for setting in MODEL_CONNECTION_SETTINGS}
    for name in os.environ:
        if not name.startswith("EXPERIMENTER_") or name in known_names:
            continue
        # The coding-agent SDK and opt-in test harness have separate settings.
        if name.startswith("EXPERIMENTER_CODING_AGENT_") or "_E2E_" in name:
            continue
        # Provider selection and credential aliases are internal transport settings.
        if name.endswith(("_PROVIDER", "_CREDENTIAL_ENV", "_MODEL_TOKEN")):
            continue
        if name.startswith(prefixes) or name.endswith(tuple("_" + setting for setting in MODEL_CONNECTION_SETTINGS)):
            raise ValueError(f"Unknown model connection environment setting: {name}")

    def read(role: str) -> ModelConnection:
        prefix = f"EXPERIMENTER_{role}_"
        model = os.environ.get(prefix + "MODEL")
        if model is None:
            raise ValueError(f"{prefix}MODEL is required when connection settings are supplied")
        connection = ModelConnection(
            model=model,
            endpoint=os.environ.get(prefix + "ENDPOINT", ""),
            client=cast(ModelClient, os.environ.get(prefix + "CLIENT", "completions")),
            reasoning_effort=cast(ReasoningEffort | None, os.environ.get(prefix + "REASONING_EFFORT")),
            backend_format=cast(BackendFormat, os.environ.get(prefix + "BACKEND_FORMAT", "OPENAI_CHAT")),
            api_key_env=os.environ.get(prefix + "API_KEY_ENV"),
        )
        connection.validate()
        return connection

    default = read("DEFAULT")
    overrides = {
        role: read(role.upper())
        for role in COMPONENT_MODEL_ROLES
        if any(f"EXPERIMENTER_{role.upper()}_{suffix}" in os.environ for suffix in MODEL_CONNECTION_SETTINGS)
    }
    return ConfiguredModelRefs(default=default, overrides=overrides)


def _model_client(connection: ModelConnection) -> UnifiedLLM:
    connection.validate()
    api_key = os.environ[connection.api_key_env] if connection.api_key_env else "not-needed"
    provider = "openai" if connection.backend_format == "OPENAI_CHAT" else "anthropic"
    model = f"{provider}/{connection.model}"
    kwargs: dict[str, Any] = {
        "api_base": connection.endpoint if provider == "openai" else connection.endpoint.removesuffix("/v1"),
        "api_key": api_key,
        "base_model": model,
        "extra_headers": {"accept-encoding": "identity"},
        "drop_params": True,
    }
    if provider == "openai":
        if connection.reasoning_effort is not None:
            kwargs["reasoning_effort"] = connection.reasoning_effort
        if connection.client == "responses":
            return ResponsesClient(model, **kwargs)
        return CompletionClient(model, _skip_responses_api_bridge=True, **kwargs)
    return CompletionClient(model, **kwargs)


async def resolve_model_clients(refs: ConfiguredModelRefs | None = None) -> ConfiguredModelClients:
    """Construct each distinct connection once, cleaning up partial construction failures."""
    selected = refs or configured_model_refs()
    for connection in selected.connections().values():
        connection.validate()
    resolved: dict[ModelConnection, UnifiedLLM] = {}
    try:
        for connection in selected.connections().values():
            if connection not in resolved:
                resolved[connection] = _model_client(connection)
    except Exception as resolution_error:
        for client in resolved.values():
            try:
                await client.aclose()
            except Exception as cleanup_error:
                resolution_error.add_note(f"A constructed model client also failed to close: {cleanup_error!r}")
        raise
    return ConfiguredModelClients(
        default=resolved[selected.default],
        refs=selected,
        overrides={role: resolved[connection] for role, connection in selected.overrides.items()},
    )


@contextmanager
def activate_model_clients(model_clients: ConfiguredModelClients) -> Iterator[None]:
    """Activate model clients until the experiment leaves this context."""
    token = _ACTIVE_MODEL_CLIENTS.set(model_clients)
    try:
        yield
    finally:
        _ACTIVE_MODEL_CLIENTS.reset(token)


def _active_model_clients() -> ConfiguredModelClients:
    clients = _ACTIVE_MODEL_CLIENTS.get()
    if clients is None:
        raise RuntimeError("Configured model clients were not activated for this agent run")
    return clients


def get_default_model() -> UnifiedLLM:
    return _active_model_clients().default


def get_component_model(component: ComponentModelRole) -> UnifiedLLM:
    """Return one model for the agent class, falling back to the shared default."""
    clients = _active_model_clients()
    return clients.overrides.get(component, clients.default)


def get_configured_model_refs() -> ConfiguredModelRefs:
    refs = _active_model_clients().refs
    if refs is None:
        raise RuntimeError("Configured model references are unavailable for this agent run")
    return refs
