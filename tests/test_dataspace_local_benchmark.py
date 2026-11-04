# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline contracts for public-source Dataspace preparation."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType

import pytest
from harbor.models.task.config import TaskConfig

from benchmarks.config import load_experiment_config

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks/dataspace"


@pytest.fixture(scope="module")
def prepare() -> ModuleType:
    spec = importlib.util.spec_from_file_location("dataspace_prepare", BENCHMARK / "prepare.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def record(task_id: str = "task_10", *, reference: bool = True) -> dict[str, object]:
    return {
        "task_id": task_id,
        "question": "Compute the complete result.",
        "reference_available": reference,
        "modalities": ["csv", "video"],
        "context_bytes": 9_000_000,
    }


def source_archive(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("DataSpace-Benchmark/input/task_10/context/data.csv", "name,value\na,1\n")
        archive.writestr("DataSpace-Benchmark/output/task_10/gold.csv", "answer\n1\n")
        archive.writestr("DataSpace-Benchmark/evaluation/configs/task_10.json", "{}\n")


def test_sources_are_immutable_and_match_registry_reference(prepare: ModuleType) -> None:
    assert prepare.HF_REVISION == "96be19257d7aa251dbce4771d46a26fc36f6dc52"
    assert prepare.UPSTREAM_COMMIT == "6491caa4c70cc06cacb6103ba73cefb00746abfe"
    for digest in (prepare.ARCHIVE_SHA256, prepare.TASKS_SHA256, prepare.EVALUATOR_SHA256):
        assert len(digest) == 64
        int(digest, 16)
    assert (prepare.EXPECTED_TASKS, prepare.EXPECTED_PUBLIC_REFERENCES) == (410, 60)


def test_source_metadata_requires_exact_counts_and_unique_ids(prepare: ModuleType, tmp_path: Path) -> None:
    rows = [record(f"task_{number}", reference=number <= 60) for number in range(1, 411)]
    metadata = tmp_path / "tasks.jsonl"
    metadata.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    loaded = prepare.load_records(metadata)
    assert len(loaded) == 410
    assert len(prepare.selected_ids(loaded, None)) == 60
    selection = tmp_path / "selection.json"
    selection.write_text('["task_10"]\n', encoding="utf-8")
    assert prepare.selected_ids(loaded, selection) == ["task_10"]
    selection.write_text('["task_100"]\n', encoding="utf-8")
    with pytest.raises(prepare.PreparationError, match="no public reference"):
        prepare.selected_ids(loaded, selection)
    metadata.write_text("".join(json.dumps(row) + "\n" for row in rows[:-1]), encoding="utf-8")
    with pytest.raises(prepare.PreparationError, match="Expected 410"):
        prepare.load_records(metadata)


def test_canonical_workspace_bundle_is_repeatable_across_umasks(prepare: ModuleType, tmp_path: Path) -> None:
    def bundle(mask: int, name: str) -> tuple[str, Path]:
        previous = os.umask(mask)
        try:
            workspace = tmp_path / f"workspace-{name}"
            workspace.mkdir()
            (workspace / "data.csv").write_text("value\n1\n", encoding="utf-8")
            destination = tmp_path / f"{name}.tar.gz"
            return prepare.canonical_bundle(workspace, destination), destination
        finally:
            os.umask(previous)

    first_digest, first = bundle(0o022, "first")
    second_digest, second = bundle(0o077, "second")
    assert first_digest == second_digest
    assert first_digest == "65b48eb0c824440e5c2a19db076c07100189bfa4948ea660f5626756f9777324"
    assert first.read_bytes() == second.read_bytes()
    with tarfile.open(first, "r:gz") as archive:
        assert archive.getmember("data.csv").mode == 0o664
        assert archive.extractfile("data.csv").read() == b"value\n1\n"  # type: ignore[union-attr]


def test_generated_task_is_valid_and_keeps_gold_private(
    prepare: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_path = tmp_path / "source.zip"
    source_archive(archive_path)
    evaluator = tmp_path / "evaluate.py"
    evaluator.write_text("# official evaluator fixture\n", encoding="utf-8")
    destination = tmp_path / "task_10"
    with zipfile.ZipFile(archive_path) as archive:
        digest = prepare.write_task(
            archive,
            prepare.archive_root(archive),
            "task_10",
            record(),
            evaluator,
            destination,
            prepare.DEFAULT_BASE_IMAGE,
        )
    monkeypatch.setenv("INFERENCE_API_KEY", "test-key")
    monkeypatch.setenv("AUT_MODEL_NAME", "openai/test-model")
    config = TaskConfig.model_validate_toml((destination / "task.toml").read_text(encoding="utf-8"))
    assert config.task.name == "dataspace/task_10"
    assert config.agent.network_mode.value == "allowlist"
    assert config.verifier.network_mode.value == "no-network"
    assert config.environment.env["INFERENCE_API_KEY"] == "${INFERENCE_API_KEY}"
    assert prepare.sha256(destination / "environment/workspace.tar.gz") == digest
    assert (destination / "tests/gold.csv").is_file()
    assert not list((destination / "environment").rglob("gold.csv"))
    dockerfile = (destination / "environment/Dockerfile").read_text(encoding="utf-8")
    assert digest in dockerfile
    assert prepare.HF_REVISION in (destination / "task.toml").read_text(encoding="utf-8")


def test_path_and_overwrite_failures(prepare: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(prepare.PreparationError, match="Unsafe archive member"):
        prepare.safe_member("DataSpace-Benchmark/../secret", Path("DataSpace-Benchmark"))
    records = {"task_10": record()}
    selection = tmp_path / "selection.json"
    selection.write_text('["missing"]\n', encoding="utf-8")
    with pytest.raises(prepare.PreparationError, match="Unknown task ID"):
        prepare.selected_ids(records, selection)


@pytest.mark.parametrize("method", ["baseline", "experimenter"])
def test_local_contract_preserves_registry_roles(method: str) -> None:
    config = load_experiment_config(ROOT / f"experiments/blog/dataspace-nooa-{method}.yaml")
    assert config.benchmark_path == BENCHMARK
    assert config.benchmark_name == "dataspace"
    assert config.baselines == ["dataspace-nooa"]
    assert config.profile_name == f"blog-dataspace-nooa-{method}"
    assert config.profile.tasks is not None
    roles = [config.profile.tasks.train, config.profile.tasks.validation, config.profile.tasks.test]
    assert [len(role) for role in roles] == [27, 17, 16]
    assert not set(roles[0]) & set(roles[1])
    assert not set(roles[0]) & set(roles[2])
    assert not set(roles[1]) & set(roles[2])
    manifest = json.loads((BENCHMARK / "source-manifest.json").read_text())
    assert set().union(*map(set, roles)) == set(manifest["task_ids"])
    assert set(manifest["task_ids"]) == set(manifest["payload_sha256"])


def test_downloaded_and_generated_content_stays_ignored() -> None:
    for relative in ("benchmarks/dataspace/datasets/task_10", "benchmarks/dataspace/.cache/source"):
        completed = subprocess.run(["git", "check-ignore", "--quiet", relative], cwd=ROOT, check=False)
        assert completed.returncode == 0, f"not ignored: {relative}"
    assert not (BENCHMARK / "datasets").exists()
    assert not (BENCHMARK / ".cache").exists()
    assert not list(BENCHMARK.rglob("workspace.tar.gz"))
    assert not list(BENCHMARK.rglob("gold.csv"))


def test_baseline_source_matches_recorded_provenance() -> None:
    manifest = json.loads((BENCHMARK / "source-manifest.json").read_text())
    baseline = BENCHMARK / "baselines/nooa"
    hashes = manifest["baseline"]["sha256"] | manifest["baseline"]["local_sha256"]
    for name, digest in hashes.items():
        assert hashlib.sha256((baseline / name).read_bytes()).hexdigest() == digest
    specification = (baseline / "ETHOS.md").read_text().split("\n\n", 1)[1]
    assert hashlib.sha256(specification.encode()).hexdigest() == manifest["baseline"]["specification_sha256"]


def test_runtime_build_context_excludes_downloads(
    prepare: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(prepare, "run", lambda args, **kwargs: calls.append(args))
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    monkeypatch.setattr(prepare, "checkout_upstream", lambda cache: upstream)
    prepare.build_images(tmp_path)
    assert calls[-1][-1] == str(BENCHMARK / "baselines/nooa")
    assert calls[-1][-2] == str(BENCHMARK / "Dockerfile.runtime")


@pytest.mark.parametrize("passed", [0, 1])
def test_verifier_runs_evaluator_with_isolated_inputs(tmp_path: Path, passed: int) -> None:
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "gold.csv").write_text("answer\n1\n")
    (tests / "task_10.json").write_text("{}")
    (tests / "evaluate.py").write_text(
        "import argparse, json\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "for key in ('prediction-root', 'gold-root', 'config-root', 'output'): p.add_argument('--' + key)\n"
        "a = p.parse_args()\n"
        "assert (Path(a.prediction_root) / 'task_10/prediction.csv').read_text() == 'answer\\n2\\n'\n"
        "assert (Path(a.gold_root) / 'task_10/gold.csv').read_text() == 'answer\\n1\\n'\n"
        "assert (Path(a.config_root) / 'task_10.json').is_file()\n"
        f"Path(a.output).write_text(json.dumps({{'task_count': 1, 'passed_task_count': {passed}}}))\n"
    )
    prediction = tmp_path / "prediction.csv"
    prediction.write_text("answer\n2\n")
    reward, summary = tmp_path / "reward.txt", tmp_path / "summary.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(BENCHMARK / "verifier.py"),
            "--task-id",
            "task_10",
            "--tests-dir",
            str(tests),
            "--prediction",
            str(prediction),
            "--reward-path",
            str(reward),
            "--summary-path",
            str(summary),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert reward.read_text() == f"{passed}\n"
    assert json.loads(summary.read_text())["passed_task_count"] == passed
