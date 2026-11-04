# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local agent variants share benchmark inputs without sharing agent source or guidance."""

import subprocess
from pathlib import Path

import pytest
import yaml
from test_local_benchmark_contracts import prepare_benchmark_path

from benchmarks import runner, source
from benchmarks.config import load_experiment_config


def test_variant_selects_its_source_specification_and_skills_on_shared_tasks(tmp_path: Path) -> None:
    config = load_experiment_config(prepare_benchmark_path(tmp_path / "repo"))
    folder = config.benchmark_path
    assert folder is not None
    alternate = folder / "baselines/langchain"
    alternate.mkdir(parents=True)
    (alternate / "main.py").write_text('print("langchain")\n')
    (alternate / "pyproject.toml").write_text('[project]\nname = "langchain-fixture"\nversion = "0.1.0"\n')
    (alternate / "ETHOS.md").write_text("LangChain task contract.\n")
    (folder / "baseline.yaml").write_text(
        yaml.safe_dump(
            {
                "framework_skills": ["framework-skills/nooa"],
                "variants": {
                    "example-langchain": {
                        "source_path": "baselines/langchain",
                        "agent_spec_path": "baselines/langchain/ETHOS.md",
                        "framework_skills": ["framework-skills/langchain-framework"],
                    }
                },
            }
        )
    )
    repository = tmp_path / "repo"
    subprocess.run(
        ["git", "-C", str(repository), "add", "benchmarks/example/baselines", "benchmarks/example/baseline.yaml"],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-s",
            "-m",
            "Add variant",
        ],
        check=True,
        capture_output=True,
    )
    config = load_experiment_config(folder / "experiment.yaml")
    default, _ = source.load_contract_sources(config)
    selected, repository = source.load_contract_sources(config.model_copy(update={"baselines": ["example-langchain"]}))
    baseline = selected.baseline_registry.baselines[0]
    assert baseline.source.path == "benchmarks/example/baselines/langchain"
    assert baseline.agent_spec_path == "benchmarks/example/baselines/langchain/ETHOS.md"
    assert baseline.framework_skills == ["framework-skills/langchain-framework"]
    assert selected.local_dataset == default.local_dataset
    assert selected.registry_digests == default.registry_digests
    assert default.baseline_registry.baselines[0].source.path == "benchmarks/example/agent"
    assert default.baseline_registry.baselines[0].framework_skills == ["framework-skills/nooa"]
    staged = runner._materialize_baseline(baseline, repository, tmp_path / "staged")
    assert (staged.agent_dir / "main.py").read_text() == 'print("langchain")\n'
    assert staged.agent_spec_path.read_text() == "LangChain task contract.\n"


@pytest.mark.parametrize("field", ["source_path", "agent_spec_path"])
@pytest.mark.parametrize("path", ["../outside", "/outside", "escape"])
def test_variant_paths_cannot_escape_benchmark(tmp_path: Path, field: str, path: str) -> None:
    config = load_experiment_config(prepare_benchmark_path(tmp_path / "repo"))
    folder = config.benchmark_path
    assert folder is not None
    outside = tmp_path / "outside"
    outside.mkdir()
    (folder / "escape").symlink_to(outside, target_is_directory=True)
    variant = {"source_path": "agent", "agent_spec_path": "ETHOS.md", field: path}
    (folder / "baseline.yaml").write_text(yaml.safe_dump({"variants": {"alternate": variant}}))
    with pytest.raises(ValueError, match="benchmark"):
        source.load_contract_sources(config.model_copy(update={"baselines": ["alternate"]}))
