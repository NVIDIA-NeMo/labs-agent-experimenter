# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical Linux paths shared by Experimenter and Harbor execution."""

import re
from pathlib import PurePosixPath

CANDIDATE_LABEL_PATTERN = r"^agent-[0-9]+$"
REQUIRED_CANDIDATE_FILES = ("main.py", "pyproject.toml", "uv.lock")

WORKSPACE_ROOT = PurePosixPath("/workspace")  # Shared root exported from isolated runtimes.
AGENTS_ROOT = WORKSPACE_ROOT / "agents"  # Candidate source trees, one directory per agent-N label.
TASKS_ROOT = WORKSPACE_ROOT / "tasks"  # Static task definitions exposed to the optimizer.
TRAIN_TASKS_ROOT = TASKS_ROOT / "train"  # Training task definitions; validation stays optimizer-private.
INPUT_ROOT = WORKSPACE_ROOT / "input"  # Trusted task inputs exposed to the candidate.
ARTIFACTS_ROOT = WORKSPACE_ROOT / "artifacts"  # Candidate outputs collected by Harbor.
TRACES_ROOT = WORKSPACE_ROOT / "traces"  # Candidate traces collected by Harbor.
EXPERIMENTER_ROOT = WORKSPACE_ROOT / "experimenter"  # Optimizer-private files.
EXPERIMENTER_INPUT_ROOT = EXPERIMENTER_ROOT / "input"  # Prepared immutable run inputs.
EXPERIMENTER_RUN_ROOT = EXPERIMENTER_ROOT / "run"  # Checkpoints, analysis, and results.


def candidate_source_path(label: str) -> PurePosixPath:
    """Return the canonical source directory for a validated candidate label."""
    validate_candidate_label(label)
    return AGENTS_ROOT / label


def validate_candidate_label(label: str) -> str:
    """Validate and return an opaque candidate display label."""
    if re.fullmatch(CANDIDATE_LABEL_PATTERN, label) is None:
        raise ValueError(f"Candidate label must match {CANDIDATE_LABEL_PATTERN!r}, got {label!r}")
    return label
