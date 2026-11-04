# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expose the standalone package's bundled reasoning and usage skills."""

from __future__ import annotations

from pathlib import Path


def skills_dir() -> Path:
    """Return the directory containing this package's skills."""
    return Path(__file__).parent / "skills"
