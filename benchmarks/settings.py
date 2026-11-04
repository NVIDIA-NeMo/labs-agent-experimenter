# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-user locations shared by Experimenter benchmark commands."""

import os
from pathlib import Path

import yaml


class SettingsError(ValueError):
    """The per-user benchmark settings are invalid."""


def config_path() -> Path:
    """Return the per-user Experimenter settings file."""
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "experimenter" / "settings.yaml"


def _load() -> dict[str, str]:
    path = config_path()
    if not path.exists():
        return {}
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or any(
        key not in {"output_root", "cache_root"} or not isinstance(value, str) for key, value in payload.items()
    ):
        raise SettingsError(f"Invalid Experimenter configuration: {path}")
    return payload


def output_root() -> Path:
    """Resolve the per-user root for durable benchmark submissions."""
    override = os.environ.get("EXPERIMENTER_EXPERIMENTS_DIR")
    configured = _load().get("output_root")
    default = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "experimenter" / "experiments"
    return Path(override or configured or default).expanduser().resolve()


def cache_root() -> Path:
    """Resolve the shared cache outside any individual experiment output."""
    override = os.environ.get("EXPERIMENTER_BENCHMARK_CACHE_DIR")
    configured = _load().get("cache_root")
    default = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "experimenter" / "benchmarks"
    return Path(override or configured or default).expanduser().resolve()


def configure(*, output: Path, cache: Path) -> tuple[Path, Path]:
    """Persist writable, non-overlapping output and cache roots."""
    resolved_output = output.expanduser().resolve()
    resolved_cache = cache.expanduser().resolve()
    if (
        resolved_cache == resolved_output
        or resolved_cache.is_relative_to(resolved_output)
        or resolved_output.is_relative_to(resolved_cache)
    ):
        raise SettingsError("Benchmark output and cache roots must not overlap")
    for label, target in (("Output", resolved_output), ("Cache", resolved_cache)):
        target.mkdir(parents=True, exist_ok=True)
        if not target.is_dir() or not os.access(target, os.W_OK):
            raise SettingsError(f"{label} root is not writable: {target}")
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        yaml.safe_dump({"output_root": str(resolved_output), "cache_root": str(resolved_cache)}),
        encoding="utf-8",
    )
    temporary.chmod(0o600)
    temporary.replace(path)
    return resolved_output, resolved_cache
