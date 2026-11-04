# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Raise the egress-control sidecar's HTTP read timeout for Harbor Docker runs.

Harbor injects an egress-control sidecar in front of every trial container whose
network policy is not ``PUBLIC`` -- which is any task with an allowlist. The
sidecar runs gost as a transparent proxy with HTTP sniffing enabled, so sniffed
**plain-HTTP** connections are served by gost's HTTP handler, which applies a
15s ``readTimeout``. A non-streaming model request sends no bytes until
generation finishes, so any generation slower than 15s has its connection closed
with no response.

That is invisible at the call site. The OpenAI SDK retries twice (~46s) and nooa
retries four times (~194s), so the failure surfaces as a slow, generic
``APIConnectionError`` rather than a proxy timeout. TLS upstreams are tunnelled
opaquely, never reach the HTTP handler, and are unaffected -- which is why only
contracts with an ``http://`` model endpoint are exposed.

The fix is one key: ``readTimeout`` in the ``red`` handler's metadata. Rather
than vendor the sidecar's build context, this module copies the context Harbor
installed, applies that single key to the copy, and points
``DockerEnvironment._EGRESS_CONTROL_SIDECAR_CONTEXT_PATH`` at it. Four of the
five files in that context are left byte-identical, so they keep tracking
upstream -- including ``bin/network-policy``, which is what actually writes the
nftables ruleset that enforces the allowlist. A frozen copy of *that* file would
silently outlive any upstream fix to it.

The sidecar image is content-addressed over its build context, so the copy makes
Harbor rebuild the sidecar once and then reuse it.

This is a workaround for a Harbor default. It disappears on its own: once
upstream raises the timeout or exposes it as configuration,
:func:`build_patched_sidecar_context` sees the key already present and installs
no override at all. If upstream instead restructures ``gost.yaml`` past
recognition, every entry point here raises :class:`EgressSidecarLayoutError`
rather than quietly running with the 15s ceiling back in place.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import cast

import yaml
from harbor.environments.docker import EGRESS_CONTROL_SIDECAR_CONTEXT_PATH
from harbor.environments.docker.docker import DockerEnvironment

logger = logging.getLogger(__name__)

READ_TIMEOUT = "900s"
"""Read timeout applied to the sidecar's HTTP handler.

Generous on purpose: it exists to stop the proxy from ruling on model latency at
all. Harbor's own per-agent timeouts are what bound a trial.
"""

GOST_CONFIG_NAME = "gost.yaml"
_TIMEOUT_KEY = "readTimeout"
_HANDLER_TYPE = "red"

# Any key already in the handler's metadata block works as an insertion anchor;
# taking the indent from a sibling avoids assuming a fixed nesting depth.
_ANCHOR_KEYS = ("sniffing.fallback", "sniffing.timeout", "sniffing")

_REPORT = (
    "Re-check the Harbor egress read-timeout override before running benchmarks: "
    "plain-HTTP model calls slower than 15s are dropped without it."
)

_installed: bool = False
_override_context: Path | None = None
_context_root: tempfile.TemporaryDirectory[str] | None = None


class EgressSidecarLayoutError(RuntimeError):
    """Harbor's egress sidecar config no longer has the shape this override needs."""


def _red_handler_metadata(document: object) -> dict[str, object]:
    """Return the transparent-egress redirect handler's metadata mapping."""
    if not isinstance(document, dict):
        raise EgressSidecarLayoutError(f"harbor {GOST_CONFIG_NAME} is not a mapping. {_REPORT}")
    services = document.get("services") or []
    if not isinstance(services, list):
        raise EgressSidecarLayoutError(f"harbor {GOST_CONFIG_NAME} has no services list. {_REPORT}")
    for service in services:
        if not isinstance(service, dict):
            continue
        handler = service.get("handler") or {}
        if isinstance(handler, dict) and handler.get("type") == _HANDLER_TYPE:
            metadata = handler.get("metadata") or {}
            if not isinstance(metadata, dict):
                raise EgressSidecarLayoutError(
                    f"harbor {GOST_CONFIG_NAME} {_HANDLER_TYPE!r} handler metadata is not a mapping. {_REPORT}"
                )
            # safe_load types a mapping as dict[Any, Any]; the keys here are
            # gost's own metadata names.
            return cast(dict[str, object], metadata)
    raise EgressSidecarLayoutError(
        f"harbor {GOST_CONFIG_NAME} has no {_HANDLER_TYPE!r} handler; upstream layout changed. {_REPORT}"
    )


def has_read_timeout(config_text: str) -> bool:
    """Report whether the gost config already bounds the HTTP handler's read timeout."""
    return _TIMEOUT_KEY in _red_handler_metadata(yaml.safe_load(config_text))


def patch_gost_config(config_text: str) -> str | None:
    """Insert the read timeout into the red handler's metadata.

    Returns the patched document, or ``None`` when the installed Harbor already
    sets a read timeout and needs no override.
    """
    metadata = _red_handler_metadata(yaml.safe_load(config_text))
    if _TIMEOUT_KEY in metadata:
        return None

    anchor = next((key for key in _ANCHOR_KEYS if key in metadata), None)
    if anchor is None:
        raise EgressSidecarLayoutError(
            f"harbor {GOST_CONFIG_NAME} {_HANDLER_TYPE!r} handler has no sniffing metadata "
            f"to anchor on; upstream layout changed. {_REPORT}"
        )

    lines = config_text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(f"{anchor}:"):
            indent = line[: len(line) - len(stripped)]
            lines.insert(index + 1, f"{indent}{_TIMEOUT_KEY}: {READ_TIMEOUT}\n")
            break
    else:
        raise EgressSidecarLayoutError(f"could not locate '{anchor}:' line in harbor {GOST_CONFIG_NAME}. {_REPORT}")

    patched = "".join(lines)
    # Anchoring on text can land the key in the wrong mapping if the block is
    # laid out unusually, so confirm against the parsed document.
    if _red_handler_metadata(yaml.safe_load(patched)).get(_TIMEOUT_KEY) != READ_TIMEOUT:
        raise EgressSidecarLayoutError(
            f"{_TIMEOUT_KEY} did not land in the {_HANDLER_TYPE!r} handler metadata. {_REPORT}"
        )
    return patched


def build_patched_sidecar_context(source: Path, dest_root: Path) -> Path | None:
    """Materialize a copy of ``source`` whose gost config bounds the read timeout.

    Returns the copy's path, or ``None`` when ``source`` already sets a read
    timeout and no override is warranted.
    """
    config_path = source / GOST_CONFIG_NAME
    if not config_path.is_file():
        raise EgressSidecarLayoutError(f"harbor egress sidecar config not found at {config_path}. {_REPORT}")

    patched = patch_gost_config(config_path.read_text())
    if patched is None:
        return None

    dest = dest_root / source.name
    if not dest.exists():
        # symlinks=True keeps the copy faithful: Harbor's context hash reads a
        # link's target rather than following it, so the copy must not follow it
        # either or the two contexts would describe different images.
        shutil.copytree(source, dest, symlinks=True)
        (dest / GOST_CONFIG_NAME).write_text(patched)
    return dest


def install_egress_sidecar_override() -> Path | None:
    """Point Harbor's Docker environment at a sidecar context with a raised read timeout.

    Idempotent and safe to call from any Harbor entry point. Returns the
    overridden build-context path, or ``None`` when the installed Harbor already
    bounds the read timeout and no override was installed.

    The copy is held in a temporary directory for the life of the process. It
    does not need to outlive it: the sidecar image Harbor builds from it is
    content-addressed, so the built image is what persists between runs and the
    context is cheap to recreate.
    """
    global _installed, _override_context, _context_root

    if _installed:
        return _override_context

    root = tempfile.TemporaryDirectory(prefix="experimenter-harbor-egress-")
    try:
        context = build_patched_sidecar_context(EGRESS_CONTROL_SIDECAR_CONTEXT_PATH, Path(root.name))
    except BaseException:
        root.cleanup()
        raise

    if context is None:
        root.cleanup()
        logger.debug("harbor egress sidecar already bounds %s; no override installed", _TIMEOUT_KEY)
    else:
        _context_root = root
        DockerEnvironment._EGRESS_CONTROL_SIDECAR_CONTEXT_PATH = context
        logger.debug("harbor egress sidecar %s=%s via %s", _TIMEOUT_KEY, READ_TIMEOUT, context)

    _installed = True
    _override_context = context
    return context


def verify_egress_sidecar_override() -> Path:
    """Install the override and confirm the sidecar Harbor would build is bounded.

    A preflight guard for callers that are about to spend real time on trials:
    it reads back the config from the context Harbor will actually build, so it
    catches an override that silently stopped applying as well as one that was
    never installed.

    Returns the resolved build-context path.

    Raises:
        EgressSidecarLayoutError: If the resolved sidecar would still apply
            gost's default 15s read timeout to plain-HTTP model calls.
    """
    install_egress_sidecar_override()

    context = DockerEnvironment._EGRESS_CONTROL_SIDECAR_CONTEXT_PATH
    config_path = context / GOST_CONFIG_NAME
    if not config_path.is_file():
        raise EgressSidecarLayoutError(f"harbor egress sidecar config not found at {config_path}. {_REPORT}")
    if not has_read_timeout(config_path.read_text()):
        raise EgressSidecarLayoutError(f"harbor egress sidecar at {context} does not bound {_TIMEOUT_KEY}. {_REPORT}")
    return context
