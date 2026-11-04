# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Repository or explicit environment files, without shell execution or persisted values."""

import os
from collections.abc import Sequence
from pathlib import Path

from experimenter.profile import load_env_file, repository_env_path

ENVIRONMENT_PREPARED = "EXPERIMENTER_ENVIRONMENT_PREPARED"


def load_environment_file(path: Path | None) -> None:
    """Load the selected file before validation; file assignments override the shell."""
    # Workers and pinned re-executions inherit the launching process's selected
    # values. Never replace them with a different checkout's .env.
    if path is None and os.environ.get(ENVIRONMENT_PREPARED) == "1":
        return
    resolved = path.expanduser().resolve() if path is not None else repository_env_path()
    if path is not None and not resolved.is_file():
        raise FileNotFoundError(f"Environment file does not exist: {resolved}")
    load_env_file(resolved, override=True)


def require_host_environment(names: Sequence[str]) -> None:
    missing = [name for name in names if not os.environ.get(name, "").strip()]
    if missing:
        raise ValueError(f"Missing required environment variables (unset or empty): {', '.join(missing)}")
