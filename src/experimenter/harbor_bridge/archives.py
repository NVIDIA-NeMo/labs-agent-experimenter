# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safe directory-archive transport for the OpenShell Harbor bridge.

Candidate source and result artifacts cross the sandbox/host
boundary as gzip-compressed tar archives. This module deliberately accepts only
ordinary directories and regular files. It rejects links, special files,
duplicate paths, traversal paths, and archives above the configured file or
uncompressed-byte limits, so neither direction can use archive extraction to
read or write outside its explicitly selected directory.
"""

from __future__ import annotations

import shutil
import stat
import tarfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

_IGNORED_PARTS = frozenset({".git", ".venv", "__pycache__"})


def _archive_paths(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in _IGNORED_PARTS for part in relative.parts):
            continue
        yield path


def _validate_source_path(path: Path, relative: Path) -> None:
    mode = path.lstat().st_mode
    if stat.S_ISLNK(mode):
        raise ValueError(f"Archive source contains a symbolic link: {relative}")
    if stat.S_ISREG(mode) and path.stat().st_nlink > 1:
        raise ValueError(f"Archive source contains a hard-linked file: {relative}")
    if not stat.S_ISDIR(mode) and not stat.S_ISREG(mode):
        raise ValueError(f"Archive source contains a special file: {relative}")


def create_directory_archive(
    root: Path,
    destination: Path,
    *,
    max_bytes: int | None = None,
    max_files: int | None = None,
    compress: bool = True,
) -> None:
    """Archive one directory without following links or including special files.

    The archive has paths relative to ``root`` and excludes implementation
    directories such as ``.git`` and ``.venv``.

    Args:
        root: Source directory for the archive.
        destination: Tar file to create, gzip-compressed unless ``compress`` is false.
        max_bytes: Maximum total size of regular source files before compression,
            or ``None`` for no byte limit.
        max_files: Maximum number of source entries, or ``None`` for no file limit.
        compress: Whether to gzip the archive. Pass ``False`` for an archive that
            never leaves the host: gzip then costs far more CPU time than the
            bytes it saves on a local transfer.

    Raises:
        FileNotFoundError: If ``root`` is not a directory.
        ValueError: If a source entry is unsafe or a configured limit is exceeded.
    """
    source = root.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Archive source directory not found: {source}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    entry_count = 0
    with tarfile.open(destination, mode="w:gz" if compress else "w", dereference=False) as archive:
        for path in _archive_paths(source):
            relative = path.relative_to(source)
            _validate_source_path(path, relative)
            entry_count += 1
            if max_files is not None and entry_count > max_files:
                raise ValueError(f"Archive source exceeds {max_files} entries")
            if path.is_file():
                total_bytes += path.stat().st_size
                if max_bytes is not None and total_bytes > max_bytes:
                    raise ValueError(f"Archive source exceeds {max_bytes} uncompressed bytes")
            archive.add(path, arcname=relative.as_posix(), recursive=False)


def _validated_member_path(member: tarfile.TarInfo) -> PurePosixPath:
    path = PurePosixPath(member.name)
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError(f"Unsafe archive member path: {member.name!r}")
    if member.issym() or member.islnk() or member.isdev():
        raise ValueError(f"Unsupported archive member type: {member.name!r}")
    if not member.isdir() and not member.isfile():
        raise ValueError(f"Unsupported archive member type: {member.name!r}")
    return path


def extract_directory_archive(
    archive_path: Path,
    destination: Path,
    *,
    max_bytes: int | None = None,
    max_files: int | None = None,
) -> None:
    """Extract one bridge archive only after validating every member.

    Args:
        archive_path: Tar archive to validate and extract, compressed or not.
        destination: New directory that receives the extracted tree.
        max_bytes: Maximum total uncompressed regular-file bytes, or ``None``
            for no byte limit.
        max_files: Maximum number of archive entries, or ``None`` for no file limit.

    Raises:
        FileExistsError: If ``destination`` already exists.
        ValueError: If an archive member is unsafe or a configured limit is exceeded.

    """
    if destination.exists():
        raise FileExistsError(f"Archive destination already exists: {destination}")
    destination.mkdir(parents=True)
    try:
        with tarfile.open(archive_path, mode="r:*") as archive:
            members = archive.getmembers()
            if max_files is not None and len(members) > max_files:
                raise ValueError(f"Archive exceeds {max_files} entries")
            normalized_names = [_validated_member_path(member).as_posix() for member in members]
            if len(set(normalized_names)) != len(normalized_names):
                raise ValueError("Archive contains duplicate member paths")
            total_bytes = sum(member.size for member in members if member.isfile())
            if max_bytes is not None and total_bytes > max_bytes:
                raise ValueError(f"Archive exceeds {max_bytes} uncompressed bytes")

            for member in members:
                relative = _validated_member_path(member)
                target = destination.joinpath(*relative.parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    target.chmod(member.mode & 0o777)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Archive file has no readable content: {member.name!r}")
                with source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                target.chmod(member.mode & 0o777)
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise
