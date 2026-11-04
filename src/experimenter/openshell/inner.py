# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Internal OpenShell entrypoint; never used by the host CLI directly."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from pydantic import ValidationError

from experimenter.entities import DatasetRef
from experimenter.openshell.preparation import SANDBOX_MANIFEST_SCHEMA_VERSION, SandboxRunManifest
from experimenter.runtime_layout import AGENTS_ROOT, TRAIN_TASKS_ROOT

_RUNTIME_MARKER_ENV = "EXPERIMENTER_OPEN_SHELL_RUNTIME"
_BRIDGE_URL_ENV = "EXPERIMENTER_HARBOR_BRIDGE_URL"


def _contained_path(root: Path, relative: str) -> Path:
    value = (root / relative).resolve()
    try:
        value.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Prepared sandbox path escapes its input root: {relative!r}") from exc
    return value


async def run_prepared_manifest(manifest_path: Path, *, output_dir: Path) -> str:
    """Execute only a host-prepared, credential-free manifest."""
    if os.environ.get(_RUNTIME_MARKER_ENV) != "1":
        raise RuntimeError("The Experimenter inner runner requires an OpenShell runtime")
    if not os.environ.get(_BRIDGE_URL_ENV):
        raise RuntimeError(f"{_BRIDGE_URL_ENV} is required in the OpenShell runtime")
    manifest_file = manifest_path.expanduser().resolve()
    raw_manifest = manifest_file.read_text(encoding="utf-8")
    try:
        manifest = SandboxRunManifest.model_validate_json(raw_manifest)
    except ValidationError as exc:
        try:
            received_schema = json.loads(raw_manifest).get("schema_version")
        except Exception:  # noqa: BLE001
            received_schema = "unknown"
        raise RuntimeError(
            "OpenShell sandbox manifest schema is incompatible with this runtime image: "
            f"host produced v{received_schema}, image supports v{SANDBOX_MANIFEST_SCHEMA_VERSION}. "
            "Rebuild the default local image or configure an image built from the matching Experimenter revision."
        ) from exc
    root = manifest_file.parent
    agent = _contained_path(root, manifest.agent)
    train = Path(TRAIN_TASKS_ROOT)
    if not train.is_dir():
        raise FileNotFoundError(f"Prepared training tasks not found: {train}")
    validation = _contained_path(root, manifest.validation_dataset)
    ethos = _contained_path(root, manifest.ethos) if manifest.ethos is not None else None
    skills = [_contained_path(root, value) for value in manifest.framework_skills_dirs]
    config = manifest.config.model_copy(
        update={
            "outcome_evaluator_config": {
                **manifest.config.outcome_evaluator_config,
                "bridge_url": os.environ[_BRIDGE_URL_ENV],
            },
        }
    )

    # Strategy SDK subprocesses must use the runtime virtual environment too.
    os.environ["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), os.environ.get("PATH", os.defpath)))

    from experimenter.experimenter.run import run_experimenter  # noqa: PLC0415

    return await run_experimenter(
        agent=str(agent),
        ethos=str(ethos) if ethos is not None else None,
        train_dataset=DatasetRef(uri=train.as_uri(), metadata={"id": "train"}),
        validation_dataset=DatasetRef(
            uri=validation.as_uri(), metadata={"id": "validation", "remote_harbor_binding": True}
        ),
        experiment_dir=output_dir,
        candidate_root=Path(AGENTS_ROOT),
        model_refs=manifest.model_refs,
        config=config,
        framework_skills_dirs=skills,
    )


def main() -> None:
    """Start the configured command-line service."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(asyncio.run(run_prepared_manifest(args.manifest, output_dir=args.output)))


if __name__ == "__main__":
    main()
