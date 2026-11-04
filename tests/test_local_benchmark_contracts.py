# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
from pathlib import Path

import pytest
import yaml

from benchmarks import runner, source, submissions
from benchmarks.config import load_experiment_config

ROOT = Path(__file__).resolve().parents[1]


def prepare_benchmark_path(repository: Path) -> Path:
    folder = repository / "benchmarks/example"
    (folder / "agent").mkdir(parents=True)
    (folder / "agent/main.py").write_text('print("baseline")\n')
    (folder / "agent/pyproject.toml").write_text('[project]\nname = "baseline"\nversion = "0.1.0"\n')
    (folder / "ETHOS.md").write_text("Solve the task.\n")
    payload = yaml.safe_load((ROOT / "experiments/digbench-experimenter.yaml").read_text())
    payload["benchmark_path"] = "."
    payload["profile"]["tasks"] = {"train": ["task-1"], "validation": ["task-2"], "test": ["task-3"]}
    contract = folder / "experiment.yaml"
    contract.write_text(yaml.safe_dump(payload))
    subprocess.run(["git", "init", str(repository)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repository), "add", "."], check=True)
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
            "fixture",
        ],
        check=True,
        capture_output=True,
    )
    # Dataset preparation creates every task independently of the run selection.
    for number in range(1, 5):
        task = folder / "datasets" / f"task-{number}"
        task.mkdir(parents=True)
        (task / "task.toml").write_text('schema_version = "1.1"\n')
        (task / "instruction.md").write_text(f"Task {number}\n")
    return contract


@pytest.mark.asyncio
async def test_contract_selects_and_isolates_tasks_from_flat_local_dataset(tmp_path: Path) -> None:
    config = load_experiment_config(prepare_benchmark_path(tmp_path / "repo"))
    loaded, repository = source.load_contract_sources(config)
    benchmark = loaded.benchmark_registry.benchmarks[0]
    metadata = await runner._dataset_metadata(loaded, benchmark)
    assert {task.get_name() for task in metadata.task_ids} == {f"task-{n}" for n in range(1, 5)}
    selected = runner._selected_tasks(config.profile, metadata)
    corpus = await runner._materialize_dataset(loaded, benchmark, tmp_path / "cache")
    roles = runner._materialize_role_datasets(corpus, selected, tmp_path / "cache")
    for role, ids in selected.items():
        assert {path.name for path in roles[role].iterdir()} == set(ids)
    baseline = runner._materialize_baseline(loaded.baseline_registry.baselines[0], repository, tmp_path / "cache")
    assert (baseline.agent_dir / "main.py").read_text() == 'print("baseline")\n'
    assert baseline.agent_spec_path.read_text() == "Solve the task.\n"
    with pytest.raises(ValueError, match="unknown train task IDs"):
        runner._selected_tasks(
            config.profile.model_copy(update={"tasks": config.profile.tasks.model_copy(update={"train": ["missing"]})}),
            metadata,
        )
    (corpus / "task-1/instruction.md").write_text("Changed task input\n")
    changed, _ = source.load_contract_sources(config)
    assert changed.registry_digests != loaded.registry_digests


@pytest.mark.asyncio
async def test_runner_forwards_settings_without_host_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_experiment_config(prepare_benchmark_path(tmp_path / "repo"))
    loaded, repository = source.load_contract_sources(config)
    monkeypatch.setenv("TAU_VERIFIER_TOKEN", "private-verifier-token")
    monkeypatch.setenv("INFERENCE_API_KEY", "test-inference-key")
    monkeypatch.setenv("OTHER_VERIFIER_SECRET", "another-private-token")
    monkeypatch.setattr(runner, "verify_experimenter_checkout", lambda *_, **__: {"commit": config.experimenter_sha})

    async def validate(*_: object) -> None:
        pass

    async def baseline(**kwargs: object) -> tuple[Path, dict]:
        agent_env = kwargs["agent_env"]
        assert isinstance(agent_env, dict)
        assert agent_env == {"AUT_REASONING_EFFORT": "high"}
        return tmp_path / "summary.json", {}

    monkeypatch.setattr(runner, "_validate_datasets", validate)
    monkeypatch.setattr(runner, "_ensure_baseline", baseline)
    await runner.run_pairing(
        loaded=loaded,
        git_repository=repository,
        benchmark=loaded.benchmark_registry.benchmarks[0],
        baseline=loaded.baseline_registry.baselines[0],
        profile_name=config.profile_name,
        profile=config.profile,
        output_root=tmp_path / "output",
        cache_dir=tmp_path / "cache",
        iteration=1,
        allowed_hosts=[],
        model_refs=None,
        experimenter_sha=config.experimenter_sha,
        host_environment=["TAU_VERIFIER_TOKEN", "INFERENCE_API_KEY", "OTHER_VERIFIER_SECRET"],
        explicit_environment={"AUT_REASONING_EFFORT": "high"},
        baseline_only=True,
    )


def test_submission_preserves_local_path_and_source_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    contract = prepare_benchmark_path(tmp_path / "repo")
    expected = load_experiment_config(contract)
    monkeypatch.setenv("INFERENCE_API_KEY", "test-key")
    monkeypatch.setenv("DIGBENCH_API_TOKEN", "test-game-token")
    monkeypatch.setattr(submissions, "output_root", lambda: tmp_path / "runs")
    monkeypatch.setattr(submissions, "cache_root", lambda: tmp_path / "cache")
    monkeypatch.setattr(submissions, "_launch", lambda *_: None)
    run_id = submissions.submit(contract)
    snapshot = tmp_path / "runs/experimenter/submissions" / run_id / "benchmark.yaml"
    loaded = load_experiment_config(snapshot)
    assert loaded.benchmark_path == expected.benchmark_path
    assert loaded.experimenter_sha == expected.experimenter_sha
    assert "test-key" not in snapshot.read_text()
    assert "test-game-token" not in snapshot.read_text()
