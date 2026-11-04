# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only preflight for prepared local benchmark contracts."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import yaml

from benchmarks import runner, source
from benchmarks.config import load_experiment_config
from benchmarks.environment import load_environment_file, require_host_environment
from benchmarks.run import _clean_environment
from experimenter.entities import DatasetRef, local_path_from_uri
from experimenter.experimenter.components.evaluator.harbor import HarborDataset

_REQUIRED_VARIABLE = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)(?:\}|:\?)")


def _environment_values(value: object) -> list[str]:
    if isinstance(value, dict):
        return [text for item in value.values() for text in _environment_values(item)]
    if isinstance(value, list):
        return [text for item in value for text in _environment_values(item)]
    return [value] if isinstance(value, str) else []


async def check_contract(config_path: Path, *, env_file: Path | None = None) -> dict[str, object]:
    """Validate prepared inputs and probe prerequisites without running tasks."""
    load_environment_file(env_file)
    config = load_experiment_config(config_path)
    if config.benchmark_path is None:
        raise ValueError(
            "Benchmark check requires a prepared local benchmark_path contract; it does not download registries"
        )
    require_host_environment(config.envs_from_host)
    source.verify_experimenter_checkout(config.experimenter_sha, allow_dirty=False)
    loaded, _ = source.load_contract_sources(config)
    runner.validate_registry_links(loaded)
    benchmark = runner.select_benchmarks(loaded, config.benchmark_name, False)[0]
    runner.validate_required_images(benchmark, config.required_benchmark_images)
    baselines = runner.select_baselines(loaded, benchmark, config.baselines)
    for baseline in baselines:
        agent = Path(config.experimenter_repository) / baseline.source.path
        for name in ("main.py", "pyproject.toml"):
            if not (agent / name).is_file():
                raise FileNotFoundError(f"Supplied baseline is missing {agent / name}")
        specification = Path(config.experimenter_repository) / baseline.agent_spec_path
        if not specification.is_file():
            raise FileNotFoundError(f"Supplied baseline is missing {specification}")
    metadata = await runner._dataset_metadata(loaded, benchmark)
    selected = runner._selected_tasks(config.profile, metadata)
    assert loaded.local_dataset is not None
    dataset = HarborDataset.from_ref(DatasetRef(uri=loaded.local_dataset.as_uri()))
    dataset = dataset.subset(runner._combined_task_ids(selected))
    await dataset.validate()
    with _clean_environment(config):
        refs = config.model_refs()
        if refs is not None:
            for connection in refs.connections().values():
                connection.validate()
        for task in dataset.tasks:
            task_dir = local_path_from_uri(task.uri, context="Prepared task")
            raw = task.inputs.get("config")
            task_config = raw if isinstance(raw, dict) else {}
            task_environment = task_config.get("environment", {})
            declared = task_environment.get("env", {}) if isinstance(task_environment, dict) else {}
            required = {name for text in _environment_values(task_config) for name in _REQUIRED_VARIABLE.findall(text)}
            compose = task_dir / "environment" / "docker-compose.yaml"
            if compose.is_file():
                document = yaml.safe_load(compose.read_text(encoding="utf-8"))
                services = document.get("services", {}) if isinstance(document, dict) else {}
                if isinstance(services, dict):
                    for service in services.values():
                        environment = service.get("environment", {}) if isinstance(service, dict) else {}
                        required.update(
                            name
                            for text in _environment_values(environment)
                            for name in _REQUIRED_VARIABLE.findall(text)
                        )
            supplied = dict(os.environ)
            if isinstance(declared, dict):
                supplied.update(
                    {name: value for name, value in declared.items() if not isinstance(value, str) or "${" not in value}
                )
            missing = sorted(name for name in required if not str(supplied.get(name, "")).strip())
            if missing:
                raise ValueError(f"Task {task.id!r} requires environment variables: {', '.join(missing)}")
        docker = shutil.which("docker")
        if docker is None:
            raise ValueError("Docker is unavailable; install Docker before running this contract")
        try:
            docker_status = subprocess.run([docker, "info"], capture_output=True, check=False, timeout=15).returncode
        except subprocess.TimeoutExpired:
            raise ValueError(
                "Docker did not respond within 15 seconds; check Docker before running this contract"
            ) from None
        if docker_status != 0:
            raise ValueError("Docker is unavailable; start Docker before running this contract")
        if shutil.which("uv") is None:
            raise ValueError("uv is unavailable; install uv before running this contract")
        if config.codex is not None:
            runner._validate_codex_runtime(config.codex)
        elif not config.baseline_only and not config.validate_only:
            runner._validate_openshell_gateway()
    return {"benchmark": config.benchmark_name, "profile": config.profile_name, "tasks": selected, "status": "ready"}
