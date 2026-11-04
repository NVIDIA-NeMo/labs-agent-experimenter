# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare canonical Terminal-Bench 2.1 tasks from a pinned public revision."""

import hashlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPOSITORY = "https://github.com/harbor-framework/terminal-bench-2-1.git"
REVISION = "7131e4375048a0e408a8fb404b5f499d726b695b"
ROOT = Path(__file__).resolve().parent
EXPECTED_TASK_DIGEST = "565c39eb5bb356aced0c4116eb92329ee89b6fc5d49eb8c3cdd28a900192017d"
NON_EXECUTABLE_FILES = (
    "constraints-scheduling/environment/Dockerfile",
    "custom-memory-heap-crash/solution/solve.sh",
    "distribution-search/environment/Dockerfile",
    "fix-ocaml-gc/environment/Dockerfile",
    "fix-ocaml-gc/solution/solve.sh",
    "git-multibranch/solution/solve.sh",
    "mcmc-sampling-stan/solution/solve.sh",
    "modernize-scientific-stack/solution/solve.sh",
    "multi-source-data-merger/environment/Dockerfile",
    "multi-source-data-merger/solution/solve.sh",
    "overfull-hbox/solution/solve.sh",
    "portfolio-optimization/solution/solve.sh",
)


def task_digest(dataset: Path) -> str:
    """Hash task paths and payloads independently of download location."""
    digest = hashlib.sha256()
    for task in sorted(path for path in dataset.iterdir() if path.is_dir()):
        for path in sorted(task.rglob("*")):
            if path.is_file():
                digest.update(path.relative_to(dataset).as_posix().encode())
                digest.update(b"\0")
                digest.update(path.read_bytes())
                digest.update(b"\0")
    return digest.hexdigest()


def _replace(path: Path, before: str, after: str) -> None:
    """Apply one registry fix only to the expected pinned source."""
    text = path.read_text(encoding="utf-8")
    if text.count(before) != 1:
        raise ValueError(f"Pinned source does not match registry fix: {path}")
    path.write_text(text.replace(before, after), encoding="utf-8")


def apply_registry_fixes(dataset: Path) -> None:
    """Reproduce the existing registry's corrections without vendoring tasks."""
    _replace(
        dataset / "build-cython-ext/tests/test_outputs.py",
        '            "-v",',
        "            # test_reconstructed_space_curve compares two independently\n"
        "            # random projections for exact equality.  It is nondeterministic\n"
        "            # under NumPy 2.x and does not test the requested Cython build.\n"
        '            "--ignore",\n'
        '            os.path.join(tests_dir, "test_spacecurve.py"),\n'
        '            "-v",',
    )
    for name in ("positive_probe", "negative_probe"):
        _replace(dataset / "compile-compcert/tests/test_outputs.py", f'Path("/tests/{name}")', f'Path("/tmp/{name}")')
    _replace(
        dataset / "filter-js-from-html/tests/test_outputs.py",
        '            print(f"  Failed to load URL: {e}")\n            return False',
        '            raise RuntimeError(f"Failed to load URL: {e}") from e',
    )
    _replace(
        dataset / "schemelike-metacircular-eval/tests/test_outputs.py",
        "    except Exception:\n        return None",
        "    except Exception:\n        raise",
    )
    path = dataset / "schemelike-metacircular-eval/environment/tests/test_outputs.py"

    def unwrap_reader(match: re.Match[str]) -> str:
        body = "".join(line[4:] if line.startswith("    ") else line for line in match[2].splitlines(keepends=True))
        return match[1] + body.replace("        else:\n            raise\n", "")

    text, count = re.subn(
        r"(def detect_input_requirements\(test_file\):\n[^\n]*\n)    try:\n(.*?)    except Exception:\n        return None\n",
        unwrap_reader,
        path.read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )
    if count != 1:
        raise ValueError("Pinned source does not match the registry's Scheme input reader")
    path.write_text(text, encoding="utf-8")
    _replace(
        dataset / "install-windows-3.11/solution/solve.sh",
        "    make -j$(nproc)",
        "    # QEMU's full build has many memory-hungry translation units.  Using all\n    # visible CPUs in a memory-capped runner causes the kernel to OOM-kill\n    # cc1, leaving no emulator to start.  Two jobs keeps peak memory bounded.\n    make -j2",
    )
    _replace(
        dataset / "mcmc-sampling-stan/environment/Dockerfile",
        "        build-essential \\\n",
        "        build-essential \\\n        cmake \\\n",
    )
    _replace(dataset / "mcmc-sampling-stan/solution/solve.sh", "    libblas-dev &&", "    libblas-dev \\\n    cmake &&")
    _replace(
        dataset / "train-fasttext/tests/test_outputs.py",
        "    result = subprocess.run(",
        '    private_test = "/tmp/private_test.txt"\n'
        '    with open(private_test, "wb") as output:\n'
        "        subprocess.run(\n"
        '            ["tar", "-xOf", "/tests/private_test.tar.gz"],\n'
        "            check=True,\n"
        "            stdout=output,\n"
        "        )\n"
        "    result = subprocess.run(",
    )
    _replace(dataset / "train-fasttext/tests/test_outputs.py", '"/tests/private_test.txt"', "private_test")
    path = dataset / "sanitize-git-repo/tests/test_outputs.py"
    text, count = re.subn(
        r'^(FAKE_\w+ = )"([^"]*)" \+ "([^"]*)"$',
        lambda match: f'{match[1]}"{match[2]}{match[3]}"',
        path.read_text(encoding="utf-8"),
        flags=re.MULTILINE,
    )
    if count != 5:
        raise ValueError("Pinned source does not match registry's synthetic credential fixtures")
    path.write_text(text, encoding="utf-8")
    path = dataset / "build-pov-ray/solution/solve.sh"
    text = path.read_text(encoding="utf-8")
    start = text.index("# Download POV-Ray 2.2 source archives")
    end = text.index("# Extract the archives", start)
    replacement = """# Download POV-Ray 2.2 source archives.  The live archive is now protected by
# Cloudflare and returns 403 from benchmark containers.  Use the Wayback
# identity snapshot of the same official bytes instead of a live WAF endpoint.
download_pov_archive() {
    local archive="$1"
    local source_url="https://www.povray.org/ftp/pub/povray/Old-Versions/Official-2.2/${archive}"
    local url="https://web.archive.org/web/20200101000000id_/${source_url}"
    curl --fail --location --retry 5 --retry-all-errors --connect-timeout 30 \\
        --output "${archive}.part" "$url"
    mv "${archive}.part" "$archive"
}

download_pov_archive POVDOC.TAR.Z
download_pov_archive POVSCN.TAR.Z
download_pov_archive POVSRC.TAR.Z

"""
    path.write_text(text[:start] + replacement + text[end:], encoding="utf-8")
    for relative in NON_EXECUTABLE_FILES:
        path = dataset / relative
        path.chmod(path.stat().st_mode & ~0o111)


def prepare(source: Path, destination: Path) -> None:
    """Reconstruct and verify the registry task corpus from public sources.

    Args:
        source: Checkout of the pinned official repository.
        destination: New local dataset directory.
    """
    if destination.exists():
        raise FileExistsError(f"Dataset already exists: {destination}")
    tasks = sorted(path for path in (source / "tasks").iterdir() if (path / "task.toml").is_file())
    if len(tasks) != 89:
        raise ValueError(f"Expected 89 Terminal-Bench 2.1 tasks, found {len(tasks)}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        dataset = Path(temporary) / "datasets"
        dataset.mkdir()
        for task in tasks:
            for relative in ("instruction.md", "solution/solve.sh", "tests/test.sh"):
                if not (task / relative).is_file():
                    raise FileNotFoundError(f"Incomplete task: {task.name}/{relative}")
            shutil.copytree(task, dataset / task.name)
            (dataset / task.name / ".gitignore").unlink(missing_ok=True)
        apply_registry_fixes(dataset)
        if task_digest(dataset) != EXPECTED_TASK_DIGEST:
            raise ValueError("Prepared tasks do not match the frozen registry dataset digest")
        shutil.copyfile(source / "LICENSE", dataset / "UPSTREAM-LICENSE.txt")
        shutil.copyfile(source / "tasks/README.md", dataset / "UPSTREAM-README.md")
        dataset.rename(destination)


def main() -> None:
    """Fetch the official release and create the Git-ignored local corpus."""
    with tempfile.TemporaryDirectory() as temporary:
        source = Path(temporary) / "source"
        subprocess.run(["git", "clone", "--quiet", "--no-checkout", REPOSITORY, str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "checkout", "--quiet", REVISION], check=True)
        prepare(source, ROOT / "datasets")


if __name__ == "__main__":
    main()
