# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Security contract tests that do not require Docker or OpenShell."""

from __future__ import annotations

import io
import json
import os
import shutil
import tarfile
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

import experimenter.harbor_bridge.envelopes as envelope_module
from experimenter.harbor_bridge.archives import (
    create_directory_archive,
    extract_directory_archive,
)
from experimenter.harbor_bridge.contracts import (
    BridgeRuntimeConfig,
    EnvelopeTask,
    EvaluationSubmission,
)
from experimenter.harbor_bridge.envelopes import (
    ENVELOPE_DESCRIPTOR_FILENAME,
    TrustedEnvelopeCatalog,
    register_dataset_envelope,
    resolve_envelope_task,
    tree_digest,
)

_DIGEST = f"sha256:{'0' * 64}"


@pytest.mark.parametrize("attempts", [1, 3, 5, 10])
def test_bridge_runtime_accepts_host_selected_attempts(attempts: int) -> None:
    config = BridgeRuntimeConfig(standard_attempts=attempts)
    assert BridgeRuntimeConfig.model_validate_json(config.model_dump_json()).standard_attempts == attempts


@pytest.mark.parametrize("attempts", [0, -1, True, 1.5, "5"])
def test_bridge_runtime_rejects_invalid_attempts(attempts: object) -> None:
    with pytest.raises(ValidationError, match="standard_attempts"):
        BridgeRuntimeConfig.model_validate({"standard_attempts": attempts})


def test_bridge_runtime_accepts_only_otlp_trace_format() -> None:
    assert BridgeRuntimeConfig().standard_trace_format == "otlp"
    with pytest.raises(ValidationError, match="standard_trace_format"):
        BridgeRuntimeConfig.model_validate({"standard_trace_format": "atif"})


def _metadata() -> dict[str, object]:
    return {
        "schema_version": 1,
        "request_id": "candidate-004-validation",
        "candidate_label": "agent-4",
        "envelope": {
            "id": "fixture-0123456789abcdef",
            "digest": _DIGEST,
            "tasks": [{"task_id": "base-task"}],
        },
        "candidate": {"digest": _DIGEST},
        "run_profile": "smoke",
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("image", "attacker/image:latest"),
        ("mounts", ["/Users/ryan:/host"]),
        ("env", {"NVIDIA_API_KEY": "something-else"}),
        ("agent_import_path", "candidate.module:Agent"),
        ("verifier_mode", "shared"),
        ("restricted", False),
        ("docker", {"privileged": True}),
    ],
)
def test_submission_rejects_unknown_authority(field: str, value: object) -> None:
    """Verify submission rejects unknown authority."""
    payload = _metadata()
    payload[field] = value
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        EvaluationSubmission.model_validate(payload)


def test_submission_rejects_nested_unknown_fields() -> None:
    """Verify submission rejects nested unknown fields."""
    payload = _metadata()
    envelope = cast(dict[str, object], payload["envelope"])
    envelope["image"] = "attacker/image:latest"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        EvaluationSubmission.model_validate(payload)


def _write_tar(path: Path, members: list[tarfile.TarInfo]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for member in members:
            content = io.BytesIO(b"x")
            if member.isfile():
                member.size = 1
                archive.addfile(member, content)
            else:
                archive.addfile(member)


@pytest.mark.parametrize(
    "member",
    [
        tarfile.TarInfo("../escape"),
        tarfile.TarInfo("/absolute"),
        tarfile.TarInfo("safe/../escape"),
        tarfile.TarInfo("safe-link"),
        tarfile.TarInfo("hard-link"),
    ],
)
def test_archive_rejects_traversal_and_links(tmp_path: Path, member: tarfile.TarInfo) -> None:
    """Verify archive rejects traversal and links."""
    if member.name == "safe-link":
        member.type = tarfile.SYMTYPE
        member.linkname = "target"
    elif member.name == "hard-link":
        member.type = tarfile.LNKTYPE
        member.linkname = "target"
    archive = tmp_path / "input.tar.gz"
    _write_tar(archive, [member])
    with pytest.raises(ValueError, match="Unsafe archive|Unsupported archive"):
        extract_directory_archive(archive, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_archive_rejects_duplicate_paths(tmp_path: Path) -> None:
    """Verify archive rejects duplicate paths."""
    archive = tmp_path / "input.tar.gz"
    _write_tar(archive, [tarfile.TarInfo("same"), tarfile.TarInfo("same")])
    with pytest.raises(ValueError, match="duplicate"):
        extract_directory_archive(archive, tmp_path / "output")


def test_archive_source_rejects_hard_links(tmp_path: Path) -> None:
    """Verify archive source rejects hard links."""
    source = tmp_path / "source"
    source.mkdir()
    first = source / "first"
    first.write_text("content", encoding="utf-8")
    os.link(first, source / "second")
    with pytest.raises(ValueError, match="hard-linked"):
        create_directory_archive(source, tmp_path / "output.tar.gz")


def test_uncompressed_archive_round_trips(tmp_path: Path) -> None:
    """An uncompressed archive stays readable and skips the gzip container."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "first").write_text("one", encoding="utf-8")
    archive = tmp_path / "output.tar"

    create_directory_archive(source, archive, compress=False)
    extract_directory_archive(archive, tmp_path / "extracted")

    assert (tmp_path / "extracted" / "first").read_text(encoding="utf-8") == "one"
    # 0x1f 0x8b is the gzip magic; its absence proves the payload is a plain tar.
    assert archive.read_bytes()[:2] != b"\x1f\x8b"


def test_extract_reads_compressed_and_uncompressed_archives(tmp_path: Path) -> None:
    """Extraction auto-detects the container, so either writer stays readable."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "first").write_text("one", encoding="utf-8")

    for index, compress in enumerate((True, False)):
        archive = tmp_path / f"output-{index}.tar"
        create_directory_archive(source, archive, compress=compress)
        extract_directory_archive(archive, tmp_path / f"extracted-{index}")
        assert (tmp_path / f"extracted-{index}" / "first").read_text(encoding="utf-8") == "one"


def test_archive_allows_an_unlimited_file_count(tmp_path: Path) -> None:
    """A caller may opt out of the entry-count cap in both transport directions."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "first").write_text("one", encoding="utf-8")
    (source / "second").write_text("two", encoding="utf-8")
    archive = tmp_path / "output.tar.gz"

    create_directory_archive(source, archive, max_files=None)
    extract_directory_archive(archive, tmp_path / "extracted", max_files=None)

    assert (tmp_path / "extracted" / "first").read_text(encoding="utf-8") == "one"
    assert (tmp_path / "extracted" / "second").read_text(encoding="utf-8") == "two"


def _task_dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "source"
    task = dataset / "base-task"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text(
        """
[task]
name = "fixture/base-task"

[environment]
type = "docker"

[verifier]
""".lstrip(),
        encoding="utf-8",
    )
    (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
    (task / "instruction.md").write_text("trusted instruction\n", encoding="utf-8")
    (task / "data.json").write_text("{}\n", encoding="utf-8")
    (task / "tests" / "test.sh").write_text("#!/bin/sh\n", encoding="utf-8")

    return dataset


@pytest.mark.parametrize("path", ["instruction.md", "tests/test.sh", "task.toml", "environment/Dockerfile"])
def test_catalog_uses_trusted_tasks_despite_sandbox_edits(tmp_path: Path, path: str) -> None:
    source = _task_dataset(tmp_path)
    registered = register_dataset_envelope(source, catalog_root=tmp_path / "catalog", name="fixture")
    working = tmp_path / "working"
    shutil.copytree(registered.dataset_path, working)
    task = working / "base-task"
    original = (task / path).read_bytes()
    (task / path).write_text("attacker-controlled\n", encoding="utf-8")
    binding = resolve_envelope_task(working, task, task_id="base-task")

    materialized = TrustedEnvelopeCatalog(tmp_path / "catalog").materialize(
        envelope_id=binding.envelope_id,
        envelope_digest=binding.envelope_digest,
        selections=[EnvelopeTask(task_id=binding.task_id)],
        destination=tmp_path / "materialized",
    )
    assert (materialized / "base-task" / path).read_bytes() == original
    assert not (materialized / "base-task" / ENVELOPE_DESCRIPTOR_FILENAME).exists()


def test_descriptor_rejects_task_id_alias(tmp_path: Path) -> None:
    registered = register_dataset_envelope(_task_dataset(tmp_path), catalog_root=tmp_path / "catalog", name="fixture")
    with pytest.raises(ValueError, match="id does not match"):
        resolve_envelope_task(registered.dataset_path, registered.dataset_path / "base-task", task_id="alias")


def test_catalog_rejects_unknown_task_id(tmp_path: Path) -> None:
    registered = register_dataset_envelope(_task_dataset(tmp_path), catalog_root=tmp_path / "catalog", name="fixture")
    with pytest.raises(ValueError, match="has no task"):
        TrustedEnvelopeCatalog(tmp_path / "catalog").materialize(
            envelope_id=registered.manifest.envelope_id,
            envelope_digest=registered.manifest.envelope_digest,
            selections=[EnvelopeTask(task_id="unknown")],
            destination=tmp_path / "materialized",
        )


def test_catalog_copies_tasks_in_request_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _task_dataset(tmp_path)
    shutil.copytree(source / "base-task", source / "other-task")
    registered = register_dataset_envelope(source, catalog_root=tmp_path / "catalog", name="fixture")
    copied: list[str] = []
    copy_tree = envelope_module._safe_copy_tree

    def record_copy(source: Path, destination: Path) -> None:
        copied.append(destination.name)
        copy_tree(source, destination)

    monkeypatch.setattr(envelope_module, "_safe_copy_tree", record_copy)
    TrustedEnvelopeCatalog(tmp_path / "catalog").materialize(
        envelope_id=registered.manifest.envelope_id,
        envelope_digest=registered.manifest.envelope_digest,
        selections=[EnvelopeTask(task_id="other-task"), EnvelopeTask(task_id="base-task")],
        destination=tmp_path / "materialized",
    )
    assert copied == ["other-task", "base-task"]


def test_submission_fixture_is_valid() -> None:
    assert EvaluationSubmission.model_validate(_metadata()).envelope.tasks[0].task_id == "base-task"


def test_catalog_detects_tampering_before_materialization(tmp_path: Path) -> None:
    """Verify catalog detects tampering before materialization."""
    source = _task_dataset(tmp_path)
    registered = register_dataset_envelope(source, catalog_root=tmp_path / "catalog", name="fixture")
    (registered.dataset_path / "base-task" / "task.toml").write_text("[task]\nname='tampered/task'\n")
    with pytest.raises(ValueError, match="changed after registration"):
        TrustedEnvelopeCatalog(tmp_path / "catalog").load(
            registered.manifest.envelope_id,
            registered.manifest.envelope_digest,
        )


def test_digest_covers_file_modes(tmp_path: Path) -> None:
    """Verify digest covers file modes."""
    root = tmp_path / "root"
    root.mkdir()
    path = root / "script"
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o644)
    before = tree_digest(root)
    path.chmod(0o755)
    assert tree_digest(root) != before


def test_catalog_export_policy_is_host_owned_and_defaults_to_restricted(tmp_path: Path) -> None:
    source = _task_dataset(tmp_path)
    registered = register_dataset_envelope(source, catalog_root=tmp_path / "catalog", name="validation")
    assert registered.manifest.restricted is True
    descriptor = registered.dataset_path / ENVELOPE_DESCRIPTOR_FILENAME
    assert "restricted" not in json.loads(descriptor.read_text())
    with pytest.raises(ValueError, match="export-policy mismatch"):
        register_dataset_envelope(source, catalog_root=tmp_path / "catalog", name="validation", restricted=False)
    # Old manifests fail closed even if their names look like training datasets.
    manifest_path = registered.dataset_path.parent / "manifest.json"
    payload = json.loads(manifest_path.read_text())
    payload.pop("restricted")
    manifest_path.write_text(json.dumps(payload))
    manifest, _ = TrustedEnvelopeCatalog(tmp_path / "catalog").load(
        registered.manifest.envelope_id, registered.manifest.envelope_digest
    )
    assert manifest.restricted is True
    payload["restricted"] = "false"
    manifest_path.write_text(json.dumps(payload))
    with pytest.raises(ValidationError, match="restricted"):
        TrustedEnvelopeCatalog(tmp_path / "catalog").load(
            registered.manifest.envelope_id, registered.manifest.envelope_digest
        )
