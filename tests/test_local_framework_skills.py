# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supplied baseline skills must survive local contract resolution and staging."""

import shutil
from pathlib import Path

import pytest

from benchmarks import runner, source
from benchmarks.config import ExperimentConfig, load_experiment_config
from benchmarks.registry import LocalBaselineMetadata, load_yaml_model

ROOT = Path(__file__).resolve().parents[1]
SKILLS = [
    "context-blocks",
    "nooa-agent-authoring",
    "nooa-agentdoc",
    "nooa-capturing-traces",
    "nooa-channels",
    "nooa-codeact-advanced",
    "nooa-context-and-state",
    "nooa-media",
    "nooa-middleware-hooks",
    "nooa-model-configuration",
    "nooa-self-extending",
    "nooa-tools-and-skills",
    "nooa-trace-explorer",
    "nooa-trace-viewer",
    "refine-agent-prompt",
]


def local_config(tmp_path: Path, benchmark: str = "terminal-bench-2-1") -> ExperimentConfig:
    config = load_experiment_config(ROOT / "experiments" / f"{benchmark}-experimenter.yaml")
    repository = tmp_path / "repository"
    folder = repository / "benchmarks" / benchmark
    folder.mkdir(parents=True)
    metadata = ROOT / "benchmarks" / benchmark / "baseline.yaml"
    definition = load_yaml_model(metadata, LocalBaselineMetadata)
    variant = definition.variants.get(config.baselines[0])
    source_path = variant.source_path if variant else "agent"
    shutil.copytree(
        ROOT / "benchmarks" / benchmark / source_path,
        folder / source_path,
        ignore=shutil.ignore_patterns(".venv", "__pycache__"),
    )
    if variant is None:
        shutil.copyfile(ROOT / "benchmarks" / benchmark / "ETHOS.md", folder / "ETHOS.md")
    if metadata.exists():
        shutil.copyfile(metadata, folder / metadata.name)
    task = folder / "datasets" / "fixture"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text('schema_version = "1.1"\n')
    (task / "instruction.md").write_text("Complete the fixture.\n")
    (task / "environment/Dockerfile").write_text("FROM python:3.13-slim\n")
    (task / "tests/test.sh").write_text("#!/bin/sh\n")
    return config.model_copy(update={"benchmark_path": folder, "experimenter_repository": str(repository)})


@pytest.mark.parametrize(
    "benchmark", ["dabstep", "dataspace", "digbench", "gaia2", "tau-banking", "terminal-bench-2-1", "smoke"]
)
def test_supplied_local_baseline_retains_framework_skills(tmp_path: Path, benchmark: str) -> None:
    config = local_config(tmp_path, benchmark)
    loaded, _ = source.load_contract_sources(config)
    baseline = loaded.baseline_registry.baselines[0]
    skills = [
        name for name in SKILLS if benchmark != "dataspace" or name not in {"nooa-media", "nooa-model-configuration"}
    ]
    assert baseline.framework_skills == [f"framework-skills/{name}" for name in skills]
    source_path = "agent" if benchmark == "gaia2" else "baselines/nooa"
    spec_path = "ETHOS.md" if benchmark == "gaia2" else "baselines/nooa/ETHOS.md"
    assert baseline.source.path == f"benchmarks/{benchmark}/{source_path}"
    assert baseline.agent_spec_path == f"benchmarks/{benchmark}/{spec_path}"


def test_custom_baseline_without_metadata_does_not_acquire_nooa_skills(tmp_path: Path) -> None:
    config = local_config(tmp_path)
    assert config.benchmark_path is not None
    (config.benchmark_path / "baseline.yaml").unlink()
    loaded, _ = source.load_contract_sources(config)
    assert loaded.baseline_registry.baselines[0].framework_skills == []


@pytest.mark.parametrize(
    "document",
    [
        "framework_skill: []\n",
        "framework_skills: not-a-list\n",
        "framework_skills: [../outside]\n",
        "framework_skills: [/absolute]\n",
        "- not-a-mapping\n",
    ],
)
def test_invalid_local_baseline_metadata_is_rejected(tmp_path: Path, document: str) -> None:
    config = local_config(tmp_path)
    assert config.benchmark_path is not None
    (config.benchmark_path / "baseline.yaml").write_text(document)
    with pytest.raises(ValueError):
        source.load_contract_sources(config)


def test_local_skill_preflight_requires_present_contained_skills(tmp_path: Path) -> None:
    config = local_config(tmp_path)
    loaded, _ = source.load_contract_sources(config)
    with pytest.raises(FileNotFoundError, match="missing SKILL.md"):
        runner.validate_registry_links(loaded)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "SKILL.md").write_text("# Outside\n")
    skill = loaded.root / "framework-skills" / SKILLS[0]
    skill.parent.mkdir()
    skill.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        runner.validate_registry_links(loaded)


@pytest.mark.asyncio
async def test_local_contract_skills_reach_sandbox_manifest_and_native_installer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from experimenter.coding_agent.config import CodingAgentConfig
    from experimenter.coding_agent.control import _install_framework_skills
    from experimenter.config import EvolutionaryOptimizerConfig
    from experimenter.entities import DatasetRef
    from experimenter.openshell.preparation import SandboxRunManifest, prepare_openshell_run
    from experimenter.resolve import ResolvedExperimentInputs

    config = local_config(tmp_path)
    loaded, _ = source.load_contract_sources(config)
    for name in SKILLS:
        shutil.copytree(ROOT / "framework-skills" / name, loaded.root / "framework-skills" / name)
    runner.validate_registry_links(loaded)
    baseline = loaded.baseline_registry.baselines[0]
    assert config.benchmark_path is not None
    dataset = DatasetRef(uri=str(config.benchmark_path / "datasets"))
    prepared = await prepare_openshell_run(
        ResolvedExperimentInputs(
            agent=str(config.benchmark_path / "baselines/nooa"),
            ethos=str(config.benchmark_path / "baselines/nooa/ETHOS.md"),
            train_dataset=dataset,
            validation_dataset=dataset,
            config=EvolutionaryOptimizerConfig(),
            framework_skills_dirs=[loaded.root / relative for relative in baseline.framework_skills],
        ),
        experiment_dir=tmp_path / "experiment",
        coding_agent=CodingAgentConfig(
            inference_base_url="https://inference.example.test/v1", model="offline-test", evaluation_timeout_sec=60
        ),
    )
    manifest = SandboxRunManifest.model_validate_json(prepared.manifest_path.read_text())
    assert len(manifest.framework_skills_dirs) == len(SKILLS)
    home = tmp_path / "isolated-home"
    with monkeypatch.context() as patch:
        patch.setattr(Path, "home", lambda: home)
        _install_framework_skills(prepared.manifest_path, manifest)
    installed = home / ".agents/skills"
    assert sorted(path.name for path in installed.iterdir()) == SKILLS
    for name in SKILLS:
        assert (installed / name / "SKILL.md").read_bytes() == (
            ROOT / "framework-skills" / name / "SKILL.md"
        ).read_bytes()
    authoring = (installed / "nooa-agent-authoring/SKILL.md").read_text()
    assert "Docstring = prompt" in authoring
    assert "..." in authoring


def test_standalone_smoke_profile_declares_same_skills() -> None:
    import yaml

    profile = ROOT / "benchmarks/smoke/optimizer.yaml"
    payload = yaml.safe_load(profile.read_text())
    assert [(profile.parent / relative).resolve() for relative in payload["framework_skills"]] == [
        ROOT / "framework-skills" / name for name in SKILLS
    ]
