# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Copy an agent source and selected Harbor tasks onto the trusted host.

Shared by every execution path that prepares a run on the host: OpenShell's
preparation and the Codex-sandbox path both start from these copies.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from uuid import uuid4

from experimenter.entities import DatasetRef, local_path_from_uri
from experimenter.experimenter.components.evaluator.harbor import HarborDataset
from experimenter.experimenter.components.repository import clone_agent_repo, looks_like_git
from experimenter.harbor_bridge.archives import create_directory_archive, extract_directory_archive


def safe_copy_directory(source: Path, destination: Path, *, scratch_root: Path) -> None:
    """Copy a directory through an archive, which refuses links leaving the source."""
    archive = scratch_root / f"copy-{uuid4().hex}.tar.gz"
    try:
        create_directory_archive(source, archive)
        extract_directory_archive(archive, destination)
    finally:
        archive.unlink(missing_ok=True)


def copy_file(source: Path, destination: Path) -> None:
    """Copy one regular, unlinked file."""
    if not source.is_file():
        raise FileNotFoundError(f"Prepared input file not found: {source}")
    if source.is_symlink() or source.stat().st_nlink > 1:
        raise ValueError(f"Prepared input file must not be linked: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


async def materialize_agent(
    source: str,
    *,
    destination: Path,
    host_work: Path,
    scratch_root: Path,
    clone_depth: int | None,
) -> None:
    """Copy a local agent directory, or the agent path of a cloned Git source, to ``destination``."""
    if looks_like_git(source):
        checkout = host_work / "agent-checkout"
        provenance = await asyncio.to_thread(clone_agent_repo, source, checkout, clone_depth=clone_depth)
        resolved = checkout if provenance.agent_path == "." else checkout / provenance.agent_path
    else:
        resolved = Path(source).expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Resolved agent directory not found: {resolved}")
    safe_copy_directory(resolved, destination, scratch_root=scratch_root)


def materialize_dataset_selection(
    reference: DatasetRef,
    *,
    destination: Path,
    scratch_root: Path,
) -> Path:
    """Copy exactly the tasks selected by a dataset reference."""
    dataset = HarborDataset.from_ref(reference)
    destination.mkdir(parents=True, exist_ok=False)
    for task in dataset.tasks:
        source = local_path_from_uri(task.uri, context=f"selected Harbor task {task.id}").resolve()
        target = destination / source.name
        if target.exists():
            raise ValueError(f"Selected Harbor tasks have a duplicate directory name: {source.name}")
        safe_copy_directory(
            source,
            target,
            scratch_root=scratch_root,
        )
    return destination
