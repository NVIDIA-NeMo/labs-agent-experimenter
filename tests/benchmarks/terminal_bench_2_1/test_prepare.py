# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep canonical task payloads unchanged and publish only complete datasets."""

import importlib
import runpy
from pathlib import Path

import pytest

prepare = importlib.import_module("benchmarks.terminal-bench-2-1.prepare")


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    source = tmp_path / "source"
    for number in range(89):
        task = source / "tasks" / f"task-{number:02d}"
        for folder in ("environment", "tests", "solution"):
            (task / folder).mkdir(parents=True)
        for relative in ("task.toml", "instruction.md", "environment/Dockerfile", "tests/test.sh", "solution/solve.sh"):
            path = task / relative
            path.write_text(f"Synthetic fixture {number}: {relative}\n")
        (task / "tests/input.bin").write_bytes(b"\x00\x01\x02")
        (task / "tests/test.sh").chmod(0o755)
        (task / "solution/solve.sh").chmod(0o755)
    (source / "LICENSE").write_text("Synthetic license\n")
    (source / "tasks/README.md").write_text("Synthetic attribution\n")
    monkeypatch.setattr(prepare, "apply_registry_fixes", lambda dataset: None)
    monkeypatch.setattr(prepare, "EXPECTED_TASK_DIGEST", prepare.task_digest(source / "tasks"))
    return source, tmp_path / "datasets"


def test_task_files_and_permissions_match_upstream(inputs: tuple[Path, Path]) -> None:
    source, destination = inputs
    prepare.prepare(*inputs)
    tasks = sorted(path for path in destination.iterdir() if path.is_dir())
    assert len(tasks) == 89
    for task in tasks:
        original = source / "tasks" / task.name
        source_files = {path.relative_to(original) for path in original.rglob("*") if path.is_file()}
        assert {path.relative_to(task) for path in task.rglob("*") if path.is_file()} == source_files
        for relative in source_files:
            assert (task / relative).read_bytes() == (original / relative).read_bytes()
            assert (task / relative).stat().st_mode == (original / relative).stat().st_mode
    assert (destination / "UPSTREAM-LICENSE.txt").read_bytes() == (source / "LICENSE").read_bytes()
    assert (destination / "UPSTREAM-README.md").read_bytes() == (source / "tasks/README.md").read_bytes()
    with pytest.raises(FileExistsError, match="already exists"):
        prepare.prepare(*inputs)


def test_wrong_task_count_is_rejected(inputs: tuple[Path, Path]) -> None:
    (inputs[0] / "tasks/task-00/task.toml").unlink()
    with pytest.raises(ValueError, match="found 88"):
        prepare.prepare(*inputs)
    assert not inputs[1].exists()


@pytest.mark.parametrize(
    "missing", ["instruction.md", "tests/test.sh", "solution/solve.sh"], ids=["instruction", "verifier", "oracle"]
)
def test_partial_tasks_are_not_published(inputs: tuple[Path, Path], missing: str) -> None:
    (inputs[0] / "tasks/task-88" / missing).unlink()
    with pytest.raises(FileNotFoundError, match="Incomplete task"):
        prepare.prepare(*inputs)
    assert not inputs[1].exists()
    assert not list(inputs[1].parent.glob("tmp*"))


def test_command_checks_out_the_pinned_public_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], bool]] = []
    published: list[tuple[Path, Path]] = []
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    monkeypatch.setattr(prepare.subprocess, "run", lambda command, check: calls.append((command, check)))
    monkeypatch.setattr(prepare, "prepare", lambda *args: published.append(args))
    prepare.main()
    [(source, destination)] = published
    assert destination == tmp_path / "datasets"
    assert calls == [
        (["git", "clone", "--quiet", "--no-checkout", prepare.REPOSITORY, str(source)], True),
        (["git", "-C", str(source), "checkout", "--quiet", prepare.REVISION], True),
    ]
    assert not source.parent.exists()


def test_digest_mismatch_is_not_published(inputs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prepare, "EXPECTED_TASK_DIGEST", "wrong digest")
    with pytest.raises(ValueError, match="frozen registry dataset digest"):
        prepare.prepare(*inputs)
    assert not inputs[1].exists()
    assert not list(inputs[1].parent.glob("tmp*"))


def test_upstream_ignore_files_are_removed(inputs: tuple[Path, Path]) -> None:
    (inputs[0] / "tasks/task-00/.gitignore").write_text("synthetic ignore rule\n")
    prepare.prepare(*inputs)
    assert not (inputs[1] / "task-00/.gitignore").exists()


def test_digest_uses_paths_and_binary_payloads(tmp_path: Path) -> None:
    for root, names in ((tmp_path / "first", ["b", "a"]), (tmp_path / "second", ["a", "b"])):
        (root / "task").mkdir(parents=True)
        for name in names:
            (root / "task" / name).write_bytes(b"\x00\xff")
        (root / "README").write_text("Attribution does not affect tasks")
    expected = prepare.task_digest(tmp_path / "first")
    assert expected == prepare.task_digest(tmp_path / "second")
    (tmp_path / "second/task/a").rename(tmp_path / "second/task/c")
    assert expected != prepare.task_digest(tmp_path / "second")
    (tmp_path / "second/task/c").rename(tmp_path / "second/task/a")
    (tmp_path / "second/task/a").write_bytes(b"changed")
    assert expected != prepare.task_digest(tmp_path / "second")


def test_replacement_rejects_unexpected_source(tmp_path: Path) -> None:
    path = tmp_path / "source"
    path.write_text("unexpected")
    with pytest.raises(ValueError, match="Pinned source"):
        prepare._replace(path, "missing", "corrected")
    assert path.read_text() == "unexpected"


@pytest.fixture
def compatibility_dataset(tmp_path: Path) -> Path:
    snippets = {
        "build-cython-ext/tests/test_outputs.py": '            "-v",',
        "compile-compcert/tests/test_outputs.py": 'Path("/tests/positive_probe")\nPath("/tests/negative_probe")',
        "filter-js-from-html/tests/test_outputs.py": '            print(f"  Failed to load URL: {e}")\n            return False',
        "schemelike-metacircular-eval/tests/test_outputs.py": "    except Exception:\n        return None",
        "schemelike-metacircular-eval/environment/tests/test_outputs.py": (
            'def detect_input_requirements(test_file):\n    """Read test inputs."""\n'
            "    try:\n        if test_file:\n            return test_file\n"
            "\n            else:\n                raise\n    except Exception:\n        return None\n"
        ),
        "install-windows-3.11/solution/solve.sh": "    make -j$(nproc)",
        "mcmc-sampling-stan/environment/Dockerfile": "        build-essential \\\n",
        "mcmc-sampling-stan/solution/solve.sh": "    libblas-dev &&",
        "train-fasttext/tests/test_outputs.py": '    result = subprocess.run(\n        ["/tests/private_test.txt"]\n    )',
        "sanitize-git-repo/tests/test_outputs.py": "\n".join(f'FAKE_VALUE_{i} = "synthetic" + "{i}"' for i in range(5)),
        "build-pov-ray/solution/solve.sh": "prefix\n# Download POV-Ray 2.2 source archives\nold download\n# Extract the archives\nsuffix\n",
    }
    for relative, text in snippets.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for relative in prepare.NON_EXECUTABLE_FILES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text("Synthetic task file")
        path.chmod(0o755)
    return tmp_path


def test_registry_corrections_are_reconstructed(compatibility_dataset: Path) -> None:
    prepare.apply_registry_fixes(compatibility_dataset)

    def read(relative: str) -> str:
        return (compatibility_dataset / relative).read_text()

    assert 'os.path.join(tests_dir, "test_spacecurve.py")' in read("build-cython-ext/tests/test_outputs.py")
    assert read("compile-compcert/tests/test_outputs.py") == 'Path("/tmp/positive_probe")\nPath("/tmp/negative_probe")'
    assert "raise RuntimeError" in read("filter-js-from-html/tests/test_outputs.py")
    assert read("schemelike-metacircular-eval/tests/test_outputs.py") == "    except Exception:\n        raise"
    assert read("schemelike-metacircular-eval/environment/tests/test_outputs.py") == (
        'def detect_input_requirements(test_file):\n    """Read test inputs."""\n'
        "    if test_file:\n        return test_file\n\n"
    )
    assert "make -j2" in read("install-windows-3.11/solution/solve.sh")
    assert "cmake" in read("mcmc-sampling-stan/environment/Dockerfile")
    assert "cmake" in read("mcmc-sampling-stan/solution/solve.sh")
    fasttext = read("train-fasttext/tests/test_outputs.py")
    assert '["tar", "-xOf", "/tests/private_test.tar.gz"]' in fasttext
    assert 'private_test = "/tmp/private_test.txt"' in fasttext
    assert "check=True" in fasttext
    assert "[private_test]" in fasttext
    assert read("sanitize-git-repo/tests/test_outputs.py") == "\n".join(
        f'FAKE_VALUE_{i} = "synthetic{i}"' for i in range(5)
    )
    povray = read("build-pov-ray/solution/solve.sh")
    assert povray.startswith("prefix\n") and povray.endswith("# Extract the archives\nsuffix\n")
    assert "web.archive.org" in povray and "--fail" in povray
    assert "download_pov_archive POVSRC.TAR.Z" in povray
    for relative in prepare.NON_EXECUTABLE_FILES:
        assert (compatibility_dataset / relative).stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize("broken", ["scheme", "credentials"], ids=["unexpected-reader", "unexpected-fixtures"])
def test_registry_corrections_reject_unexpected_inputs(compatibility_dataset: Path, broken: str) -> None:
    relative = (
        "schemelike-metacircular-eval/environment/tests/test_outputs.py"
        if broken == "scheme"
        else "sanitize-git-repo/tests/test_outputs.py"
    )
    (compatibility_dataset / relative).write_text("Unexpected source")
    with pytest.raises(ValueError, match="Pinned source"):
        prepare.apply_registry_fixes(compatibility_dataset)


def test_script_entrypoint_reports_download_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def stop(*args: object, **kwargs: object) -> None:
        raise RuntimeError("download failed")

    monkeypatch.setattr(prepare.subprocess, "run", stop)
    with pytest.raises(RuntimeError, match="download failed"):
        runpy.run_path(prepare.__file__, run_name="__main__")
