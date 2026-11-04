# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve ``${NAME}`` environment references in loaded configuration values."""

import os
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
# Resolved values are recorded in snapshots, fingerprints and published results, so
# only endpoint variables may be referenced; credentials stay host environment names.
_ENDPOINT_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*_(URL|ENDPOINT|HOST)")


def resolve_env_references(value: Any, *, source: str, environ: Mapping[str, str] | None = None) -> Any:
    """Return *value* with every ``${NAME}`` in its strings replaced by that environment variable.

    Mappings and lists are resolved recursively; other values are returned unchanged.
    There is no default syntax: a missing or empty variable is an error naming the
    variable and *source*, so no configuration silently falls back to another endpoint.
    Only names ending in ``_URL``, ``_ENDPOINT`` or ``_HOST`` may be referenced, and a
    URL value must not carry credentials, because resolved values are recorded.
    """
    environ = os.environ if environ is None else environ
    if isinstance(value, str):

        def substitute(match: re.Match[str]) -> str:
            name = match.group(1)
            if not _ENDPOINT_NAME.fullmatch(name):
                raise ValueError(
                    f"{source} references ${{{name}}}; only endpoint variables ending in _URL, _ENDPOINT or "
                    "_HOST may be referenced, because resolved values are recorded"
                )
            resolved = environ.get(name, "").strip()
            if not resolved:
                raise ValueError(f"{name} is required: {source} references ${{{name}}}; set it in the environment")
            if "://" in resolved:
                parsed = urlsplit(resolved)
                if parsed.username is not None or parsed.password is not None:
                    raise ValueError(f"{name} must not contain credentials: {source} records its value")
            return resolved

        return _REFERENCE.sub(substitute, value)
    if isinstance(value, Mapping):
        return {key: resolve_env_references(item, source=source, environ=environ) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_env_references(item, source=source, environ=environ) for item in value]
    return value
