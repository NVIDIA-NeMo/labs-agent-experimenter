# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Content-addressed, host-owned Harbor task envelopes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from experimenter.entities import local_path_from_uri
from experimenter.experimenter.components.evaluator.harbor import HarborDataset
from experimenter.harbor_bridge.contracts import EnvelopeTask, Sha256Digest

ENVELOPE_DESCRIPTOR_FILENAME = ".experimenter-trusted-harbor-envelope.json"
ENVELOPE_MANIFEST_FILENAME = "manifest.json"
ENVELOPE_SCHEMA_VERSION = 1
_TRANSPORT_IGNORED_PARTS = frozenset({".git", ".venv", "__pycache__"})
RelativePath = Annotated[str, Field(min_length=1, max_length=1024)]


def local_dataset_digest(dataset: Path, task_ids: Sequence[str] | None = None) -> str:
    """Hash prepared task contents and their dataset-relative paths."""
    digest = hashlib.sha256()
    selected = set(task_ids) if task_ids is not None else None
    for task in sorted(dataset.iterdir()):
        if selected is not None and task.name not in selected:
            continue
        if not task.is_dir() or not (task / "task.toml").is_file():
            continue
        for file in sorted(task.rglob("*")):
            if file.is_file() and "__pycache__" not in file.parts:
                digest.update(file.relative_to(dataset).as_posix().encode())
                digest.update(b"\0")
                digest.update(file.read_bytes())
                digest.update(b"\0")
    return digest.hexdigest()


def _validated_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError(f"path must be a safe relative POSIX path: {value!r}")
    return path.as_posix()


class TrustedTaskManifest(BaseModel):
    """One immutable task in an envelope."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    path: Literal["."] | RelativePath
    content_digest: Sha256Digest

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        """Validate path for this Trusted Task Manifest."""
        return value if value == "." else _validated_relative_path(value)


class TrustedEnvelopeManifest(BaseModel):
    """Host-only catalog manifest."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = ENVELOPE_SCHEMA_VERSION
    envelope_id: str = Field(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    envelope_digest: Sha256Digest
    source: str
    restricted: bool = Field(
        default=True,
        strict=True,
        description="Export only per-trial result.json and collected candidate traces.",
    )
    dependency_access: bool = Field(
        default=False,
        description="Whether sandbox components may start task runtimes from this envelope.",
    )
    tasks: list[TrustedTaskManifest] = Field(min_length=1)


class TrustedEnvelopeDescriptor(BaseModel):
    """Non-secret descriptor copied into the OpenShell workspace."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = ENVELOPE_SCHEMA_VERSION
    envelope_id: str
    envelope_digest: Sha256Digest
    dependency_access: bool = Field(
        default=False,
        description="Whether sandbox components may start task runtimes from this envelope.",
    )
    tasks: list[TrustedTaskManifest]


class RegisteredEnvelope(BaseModel):
    """Registration result."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    manifest: TrustedEnvelopeManifest
    dataset_path: Path


class ResolvedEnvelopeTask(BaseModel):
    """Sandbox-side binding for one task working copy."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    envelope_id: str
    envelope_digest: Sha256Digest
    task_id: str


def _sha256_bytes(value: bytes) -> str:
    return f"sha256:{hashlib.sha256(value).hexdigest()}"


def _canonical_digest(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    return _sha256_bytes(payload)


def _tree_entries(
    root: Path,
    *,
    exclude: set[str] | None = None,
    ignored_parts: frozenset[str] = frozenset(),
    mode_mask: int | None = None,
) -> list[dict[str, str]]:
    excluded = exclude or set()
    entries: list[dict[str, str]] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if relative in excluded or any(part in ignored_parts for part in PurePosixPath(relative).parts):
            continue
        info = path.lstat()
        mode = info.st_mode
        permissions = stat.S_IMODE(mode)
        if mode_mask is not None:
            permissions &= mode_mask
        if stat.S_ISLNK(mode):
            raise ValueError(f"Envelope tree contains a symbolic link: {relative}")
        if stat.S_ISDIR(mode):
            entries.append({"path": relative, "type": "directory", "mode": oct(permissions)})
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"Envelope tree contains a special file: {relative}")
        if info.st_nlink > 1:
            raise ValueError(f"Envelope tree contains a hard-linked file: {relative}")
        entries.append(
            {
                "path": relative,
                "type": "file",
                "digest": _sha256_bytes(path.read_bytes()),
                "mode": oct(permissions),
            }
        )
    return entries


def tree_digest(root: Path, *, exclude: set[str] | None = None) -> str:
    """Hash paths, contents, types, and modes without following links."""
    source = root.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Envelope tree not found: {source}")
    return _canonical_digest(_tree_entries(source, exclude=exclude))


def transport_tree_digest(root: Path) -> str:
    """Hash exactly the files eligible for archive transport."""
    source = root.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Transport tree not found: {source}")
    return _canonical_digest(
        _tree_entries(
            source,
            ignored_parts=_TRANSPORT_IGNORED_PARTS,
            mode_mask=0o777,
        )
    )


def _safe_copy_tree(source: Path, destination: Path) -> None:
    _tree_entries(source)
    shutil.copytree(source, destination, copy_function=shutil.copy2)


def _slug(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("._-")
    return normalized[:72] or "dataset"


def register_dataset_envelope(
    source: Path,
    *,
    catalog_root: Path,
    name: str,
    provenance: str | None = None,
    dependency_access: bool = False,
    restricted: bool = True,
) -> RegisteredEnvelope:
    """Copy a resolved dataset into a content-addressed host catalog."""
    source_path = source.expanduser().resolve()
    if not source_path.is_dir():
        raise FileNotFoundError(f"Trusted Harbor dataset not found: {source_path}")
    _tree_entries(source_path)
    # A task template is itself one Harbor task, while train/validation inputs are
    # collections. ``single_task=True`` accepts both shapes: it selects the root only
    # when it is a task and otherwise discovers tasks beneath the collection root.
    dataset = HarborDataset.from_path(source_path, dataset_id=name, single_task=True)

    task_sources: list[tuple[str, Path, str]] = []
    for task in dataset.tasks:
        task_path = local_path_from_uri(task.uri, context="Trusted Harbor task").resolve()
        relative = task_path.relative_to(source_path).as_posix() or "."
        task_sources.append((task.id, task_path, relative))

    source_digest = tree_digest(source_path, exclude={ENVELOPE_DESCRIPTOR_FILENAME})
    envelope_id = f"{_slug(name)}-{source_digest.removeprefix('sha256:')[:16]}"
    root = catalog_root.expanduser().resolve() / "envelopes" / envelope_id
    dataset_path = root / "dataset"
    manifest_path = root / ENVELOPE_MANIFEST_FILENAME
    if root.exists():
        manifest = TrustedEnvelopeManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        if manifest.envelope_digest != source_digest:
            raise ValueError(f"Trusted envelope id collision: {envelope_id}")
        if manifest.dependency_access is not dependency_access:
            raise ValueError(f"Trusted envelope dependency-access mismatch: {envelope_id}")
        if manifest.restricted is not restricted:
            raise ValueError(f"Trusted envelope export-policy mismatch: {envelope_id}")
        return RegisteredEnvelope(manifest=manifest, dataset_path=dataset_path)

    root.parent.mkdir(parents=True, exist_ok=True)
    partial = root.with_name(f".{root.name}.{os.getpid()}.partial")
    if partial.exists():
        shutil.rmtree(partial)
    try:
        _safe_copy_tree(source_path, partial / "dataset")
        tasks = [
            TrustedTaskManifest(
                task_id=task_id,
                path=relative,
                content_digest=tree_digest(
                    partial / "dataset" if relative == "." else partial / "dataset" / relative,
                    exclude={ENVELOPE_DESCRIPTOR_FILENAME},
                ),
            )
            for task_id, _task_path, relative in task_sources
        ]
        manifest = TrustedEnvelopeManifest(
            envelope_id=envelope_id,
            envelope_digest=source_digest,
            source=provenance or str(source_path),
            restricted=restricted,
            dependency_access=dependency_access,
            tasks=tasks,
        )
        descriptor = TrustedEnvelopeDescriptor(
            envelope_id=envelope_id,
            envelope_digest=source_digest,
            dependency_access=dependency_access,
            tasks=tasks,
        )
        (partial / ENVELOPE_MANIFEST_FILENAME).write_text(
            manifest.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        (partial / "dataset" / ENVELOPE_DESCRIPTOR_FILENAME).write_text(
            descriptor.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(partial, root)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return RegisteredEnvelope(manifest=manifest, dataset_path=dataset_path)


def _descriptor_at(dataset_path: Path, task_path: Path) -> tuple[TrustedEnvelopeDescriptor, Path]:
    """Find a descriptor on a dataset or a copied one-task template."""
    for descriptor_path in (
        task_path / ENVELOPE_DESCRIPTOR_FILENAME,
        dataset_path / ENVELOPE_DESCRIPTOR_FILENAME,
    ):
        if not descriptor_path.is_file():
            continue
        try:
            descriptor = TrustedEnvelopeDescriptor.model_validate_json(descriptor_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError(f"Invalid trusted envelope descriptor {descriptor_path}: {exc}") from exc
        return descriptor, descriptor_path.parent
    raise ValueError(
        f"Harbor task is not bound to a trusted host envelope: {task_path}. "
        "Run it through the Experimenter host launcher."
    )


def resolve_envelope_task(dataset_path: Path, task_path: Path, *, task_id: str) -> ResolvedEnvelopeTask:
    """Bind a sandbox task to its host-generated descriptor."""
    descriptor, descriptor_root = _descriptor_at(dataset_path.resolve(), task_path.resolve())
    relative = task_path.resolve().relative_to(descriptor_root.resolve()).as_posix() or "."
    matches = [task for task in descriptor.tasks if task.path == relative]
    if len(matches) != 1:
        raise ValueError(f"Trusted envelope descriptor does not bind task path {task_path}")
    base = matches[0]
    if task_id != base.task_id:
        raise ValueError(f"Trusted task id does not match its registered path: {task_id!r}")
    return ResolvedEnvelopeTask(
        envelope_id=descriptor.envelope_id,
        envelope_digest=descriptor.envelope_digest,
        task_id=task_id,
    )


class TrustedEnvelopeCatalog:
    """Read-only catalog used only by the host bridge."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Trusted Harbor envelope catalog not found: {self.root}")

    def load(self, envelope_id: str, envelope_digest: str) -> tuple[TrustedEnvelopeManifest, Path]:
        """Load for this Trusted Envelope Catalog."""
        envelope_root = self.root / "envelopes" / envelope_id
        try:
            envelope_root.resolve().relative_to((self.root / "envelopes").resolve())
        except ValueError as exc:
            raise ValueError(f"Trusted envelope id escapes the catalog: {envelope_id!r}") from exc
        manifest_path = envelope_root / ENVELOPE_MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise KeyError(envelope_id)
        manifest = TrustedEnvelopeManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        if manifest.envelope_id != envelope_id or manifest.envelope_digest != envelope_digest:
            raise ValueError(f"Trusted envelope identity mismatch: {envelope_id}")
        dataset_root = envelope_root / "dataset"
        if tree_digest(dataset_root, exclude={ENVELOPE_DESCRIPTOR_FILENAME}) != manifest.envelope_digest:
            raise ValueError(f"Trusted envelope content changed after registration: {envelope_id}")
        return manifest, dataset_root

    def materialize(
        self,
        *,
        envelope_id: str,
        envelope_digest: str,
        selections: list[EnvelopeTask],
        destination: Path,
        require_dependency_access: bool = False,
    ) -> Path:
        """Copy selected immutable tasks from the trusted host catalog."""
        manifest, dataset_root = self.load(envelope_id, envelope_digest)
        if require_dependency_access and not manifest.dependency_access:
            raise PermissionError(f"Trusted envelope does not allow dependency access: {envelope_id}")
        tasks = {task.task_id: task for task in manifest.tasks}
        destination.mkdir(parents=True, exist_ok=False)
        selected_ids = {selection.task_id for selection in selections}
        if len(selected_ids) != len(selections):
            raise ValueError("Materialized task ids must be unique")
        for selection in selections:
            base = tasks.get(selection.task_id)
            if base is None:
                raise ValueError(f"Trusted envelope has no task {selection.task_id!r}")
            source = dataset_root if base.path == "." else dataset_root / base.path
            if tree_digest(source, exclude={ENVELOPE_DESCRIPTOR_FILENAME}) != base.content_digest:
                raise ValueError(f"Trusted task content changed after registration: {base.task_id}")
            target = destination / selection.task_id
            _safe_copy_tree(source, target)
            (target / ENVELOPE_DESCRIPTOR_FILENAME).unlink(missing_ok=True)

        return destination
