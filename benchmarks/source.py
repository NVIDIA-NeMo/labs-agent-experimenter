# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve immutable benchmark-registry and baseline Git snapshots."""

import fcntl
import hashlib
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

import yaml

from experimenter.harbor_bridge.envelopes import local_dataset_digest

from .config import ExperimentConfig
from .registry import (
    BaselineRegistry,
    BaselineSource,
    BaselineSpec,
    BenchmarkRegistry,
    BenchmarkSpec,
    LoadedRegistries,
    LocalBaselineMetadata,
    load_yaml_model,
)


def load_contract_sources(config: ExperimentConfig) -> tuple[LoadedRegistries, Path]:
    """Resolve either a prepared local benchmark or a pinned registry contract."""
    if getattr(config, "benchmark_path", None) is None:
        return load_registries(config.registry_url, config.registry_sha, config.cache_dir.resolve())
    folder = config.benchmark_path
    assert folder is not None
    repository = Path(config.experimenter_repository).resolve()
    dataset = folder / "datasets"
    if not dataset.is_dir():
        raise FileNotFoundError(f"Prepare Harbor tasks in {dataset} using {folder / 'README.md'}")
    if len(config.baselines) != 1:
        raise ValueError("Local benchmark contracts select exactly one supplied baseline")
    metadata_path = folder / "baseline.yaml"
    metadata = (
        load_yaml_model(metadata_path, LocalBaselineMetadata) if metadata_path.exists() else LocalBaselineMetadata()
    )
    variant = metadata.variants.get(config.baselines[0])
    agent = folder / (variant.source_path if variant else "agent")
    specification = folder / (variant.agent_spec_path if variant else "ETHOS.md")
    # Keep variant sources inside their owning benchmark, including symlinks.
    for path in (agent, specification):
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Local baseline source and specification must stay inside the benchmark")
    baseline = BaselineSpec(
        id=config.baselines[0],
        version="local",
        description="Supplied benchmark agent",
        framework_skills=variant.framework_skills if variant else metadata.framework_skills,
        source=BaselineSource(commit=config.experimenter_sha, path=agent.relative_to(repository).as_posix()),
        agent_spec_path=specification.relative_to(repository).as_posix(),
    )
    benchmark = BenchmarkSpec(
        id=config.benchmark_name,
        version="local",
        description="Prepared Harbor tasks",
        dataset=str(dataset),
        baselines=[baseline.reference],
    )
    loaded = LoadedRegistries(
        root=repository,
        local_dataset=dataset,
        harbor_registry_path=folder / "registry.json",  # Unused for local sources.
        repository=str(repository),
        requested_ref=config.experimenter_sha,
        resolved_commit=config.experimenter_sha,
        benchmark_registry=BenchmarkRegistry(
            schema_version=1, default_benchmark=benchmark.reference, benchmarks=[benchmark]
        ),
        baseline_registry=BaselineRegistry(schema_version=1, baselines=[baseline]),
        registry_digests={"local_dataset": local_dataset_digest(dataset)},
    )
    return loaded, repository


BENCHMARK_REGISTRY_PATH = Path("benchmark-registry.yaml")
BASELINE_REGISTRY_PATH = Path("baseline-registry.yaml")
HARBOR_REGISTRY_PATH = Path("registry.json")
_LFS_POINTER = re.compile(rb"\Aversion https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize [0-9]+\n\Z")
_LFS_POINTER_MAX_BYTES = 256
_UV_BOOTSTRAP_ENVIRONMENT_NAMES = frozenset({"UV_CACHE_DIR", "UV_MANAGED_PYTHON", "UV_PYTHON_INSTALL_DIR"})
EXPERIMENTER_DISTRIBUTION_NAME = "agent-experimenter"
# Pinned revisions before the PyPI rename still declare the original distribution name.
LEGACY_EXPERIMENTER_DISTRIBUTION_NAME = "experimenter"
_EXPERIMENTER_DISTRIBUTION_NAMES = frozenset({EXPERIMENTER_DISTRIBUTION_NAME, LEGACY_EXPERIMENTER_DISTRIBUTION_NAME})
# Bump when the set of paths exported into a registry snapshot changes.
_REGISTRY_SNAPSHOT_CACHE_VERSION = 2


def _git(repository: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"git {' '.join(args)} failed in {repository}: {detail}")
    return completed.stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_path(value: str) -> Path | None:
    path = Path(value).expanduser()
    return path.resolve() if path.exists() else None


@contextmanager
def _lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _repository_cache(repository: str, cache_dir: Path) -> Path:
    source = _source_path(repository)
    if source is not None:
        _git(source, "rev-parse", "--git-dir")
        return source
    digest = hashlib.sha256(repository.encode("utf-8")).hexdigest()[:16]
    target = cache_dir / "repositories" / digest
    with _lock(target.with_suffix(".lock")):
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "--mirror", repository, str(target)], check=True)
        else:
            _git(target, "fetch", "--prune", "origin")
    return target


def _resolve_commit(repository: Path, requested_ref: str) -> str:
    candidates = (requested_ref, f"origin/{requested_ref}")
    for attempt in range(2):
        for candidate in candidates:
            completed = subprocess.run(
                ["git", "-C", str(repository), "rev-parse", "--verify", f"{candidate}^{{commit}}"],
                check=False,
                capture_output=True,
                text=True,
            )
            if completed.returncode == 0:
                return completed.stdout.strip()
        if attempt == 0:
            try:
                _git(repository, "fetch", "--prune", "origin")
            except RuntimeError:
                break
    # A pinned commit can outlive the branch that once contained it. GitLab
    # still serves these objects by exact SHA, even when a fresh mirror clone
    # does not include them in any advertised ref.
    if re.fullmatch(r"[0-9a-f]{40}", requested_ref):
        try:
            _git(repository, "fetch", "origin", requested_ref)
            return _git(repository, "rev-parse", "--verify", f"{requested_ref}^{{commit}}")
        except RuntimeError:
            pass
    raise ValueError(f"Registry ref {requested_ref!r} does not resolve in {repository}")


def _safe_extract(archive_path: Path, destination: Path) -> None:
    with tarfile.open(archive_path) as archive:
        archive.extractall(destination, filter="data")


def _lfs_pointer(path: Path) -> re.Match[bytes] | None:
    """Read only the bounded Git LFS pointer header, never a task asset."""
    with path.open("rb") as handle:
        return _LFS_POINTER.fullmatch(handle.read(_LFS_POINTER_MAX_BYTES))


def _hydrate_lfs_objects(repository: Path, commit: str, root: Path) -> None:
    """Replace Git LFS pointers in an exported tree with their immutable objects.

    ``git archive`` deliberately emits LFS pointer files.  Harbor exports Git
    datasets through that mechanism, so task environments with binary inputs
    would otherwise receive the pointer text instead of the required payload.
    """
    pointers: list[tuple[Path, str]] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        match = _lfs_pointer(path)
        if match is not None:
            pointers.append((path, match.group(1).decode("ascii")))
    if not pointers:
        return

    # Git LFS knows about bare mirrors, linked worktrees, and lfs.storage
    # overrides. Its store need not exist until the first fetch on a new host.
    media_dir = next(
        (
            line.removeprefix("LocalMediaDir=")
            for line in _git(repository, "lfs", "env").splitlines()
            if line.startswith("LocalMediaDir=")
        ),
        "",
    )
    if not media_dir:
        raise RuntimeError(f"Git LFS did not report its object-store location for {repository}")
    lfs_objects = Path(media_dir)
    for pointer, oid in pointers:
        relative_path = pointer.relative_to(root).as_posix()
        object_path = lfs_objects / oid[:2] / oid[2:4] / oid
        # A local registry checkout may deliberately have no remote. Reuse a
        # verified object already in its LFS store; only a missing object needs
        # network access through the conventional origin remote.
        if not object_path.is_file():
            try:
                subprocess.run(
                    ["git", "-C", str(repository), "lfs", "fetch", "origin", commit, f"--include={relative_path}"],
                    check=True,
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                raise RuntimeError(
                    f"Unable to fetch Git LFS object for {relative_path} at {commit}. "
                    "Ensure Git LFS and repository access are available."
                ) from exc
        try:
            payload = object_path.read_bytes()
        except OSError as exc:
            raise RuntimeError(f"Git LFS fetch did not materialize object {oid} for {relative_path}") from exc
        if hashlib.sha256(payload).hexdigest() != oid:
            raise RuntimeError(f"Git LFS object digest mismatch for {relative_path}")
        pointer.write_bytes(payload)


def export_git_tree(
    repository: Path,
    commit: str,
    destination: Path,
    *,
    source_path: str | None = None,
    source_paths: Sequence[str] | None = None,
) -> Path:
    """Export one immutable Git tree or subdirectory using atomic publication."""
    if source_path is not None and source_paths is not None:
        raise ValueError("source_path and source_paths are mutually exclusive")
    selected_paths = [source_path] if source_path is not None else list(source_paths or [])
    for value in selected_paths:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Git source paths must be repository-relative and may not contain '..'")
    if destination.is_dir():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _lock(destination.with_suffix(".lock")):
        if destination.is_dir():
            return destination
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}.") as temporary:
            temporary_path = Path(temporary)
            archive_path = temporary_path / "snapshot.tar"
            command = ["git", "-C", str(repository), "archive", "--format=tar", "-o", str(archive_path), commit]
            if selected_paths:
                command.extend(("--", *selected_paths))
            subprocess.run(command, check=True)
            extracted = temporary_path / "extracted"
            extracted.mkdir()
            _safe_extract(archive_path, extracted)
            _hydrate_lfs_objects(repository, commit, extracted)
            published = extracted / source_path if source_path is not None else extracted
            if not published.is_dir():
                raise FileNotFoundError(f"Git snapshot does not contain directory {source_path!r} at {commit}")
            shutil.move(str(published), destination)
    return destination


def read_git_file(repository: Path, commit: str, source_path: str) -> str:
    """Read one repository-relative text file from an immutable Git revision."""
    path = Path(source_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Git file path must be repository-relative and may not contain '..'")
    completed = subprocess.run(
        ["git", "-C", str(repository), "show", f"{commit}:{path.as_posix()}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise FileNotFoundError(f"Git snapshot does not contain file {source_path!r} at {commit}: {detail}")
    return completed.stdout


def _load_git_yaml_model[T: BenchmarkRegistry | BaselineRegistry](
    repository: Path,
    commit: str,
    source_path: str,
    model: type[T],
) -> T:
    payload = yaml.safe_load(read_git_file(repository, commit, source_path))
    if not isinstance(payload, dict):
        raise ValueError(f"{source_path} must contain a YAML mapping")
    return model.model_validate(payload)


def load_registries(
    repository: str,
    requested_ref: str,
    cache_dir: Path,
) -> tuple[LoadedRegistries, Path]:
    """Resolve the registry repository and load its immutable catalog snapshot."""
    git_repository = _repository_cache(repository, cache_dir)
    local_source = _source_path(repository)
    if local_source is not None:
        dirty = _git(local_source, "status", "--porcelain")
        if dirty:
            raise RuntimeError(f"Registry repository has uncommitted changes: {local_source}")
    commit = _resolve_commit(git_repository, requested_ref)
    required = (BENCHMARK_REGISTRY_PATH, BASELINE_REGISTRY_PATH)
    baseline_registry = _load_git_yaml_model(
        git_repository,
        commit,
        BASELINE_REGISTRY_PATH.as_posix(),
        BaselineRegistry,
    )
    benchmark_registry = _load_git_yaml_model(
        git_repository,
        commit,
        BENCHMARK_REGISTRY_PATH.as_posix(),
        BenchmarkRegistry,
    )
    snapshot_paths = {
        *(path.as_posix() for path in required),
        *(path for baseline in baseline_registry.baselines for path in baseline.framework_skills),
        *(
            path
            for benchmark in benchmark_registry.benchmarks
            for image in benchmark.required_images
            for path in (image.dockerfile, image.context)
        ),
    }
    snapshot_paths.add(HARBOR_REGISTRY_PATH.as_posix())
    snapshot = export_git_tree(
        git_repository,
        commit,
        cache_dir / "registry-snapshots" / f"v{_REGISTRY_SNAPSHOT_CACHE_VERSION}" / commit,
        source_paths=sorted(snapshot_paths),
    )
    missing = [str(path) for path in required if not (snapshot / path).is_file()]
    if missing:
        raise FileNotFoundError(f"Registry snapshot {commit} is missing: {', '.join(missing)}")
    registry_path = (snapshot / HARBOR_REGISTRY_PATH).resolve()
    if not registry_path.is_file():
        raise FileNotFoundError(f"Harbor registry configuration not found: {registry_path}")
    digest_paths = (*required, HARBOR_REGISTRY_PATH)
    loaded = LoadedRegistries(
        root=snapshot,
        harbor_registry_path=registry_path,
        repository=repository,
        requested_ref=requested_ref,
        resolved_commit=commit,
        benchmark_registry=benchmark_registry,
        baseline_registry=load_yaml_model(snapshot / BASELINE_REGISTRY_PATH, BaselineRegistry),
        registry_digests={path.as_posix(): _sha256(snapshot / path) for path in digest_paths},
    )
    return loaded, git_repository


def baseline_registry_provenance(source: Path, cache_dir: Path) -> dict[str, object] | None:
    """Verify a shared baseline's pinned registry for a direct optimization run."""
    config = yaml.safe_load((source / "resolved-config.yaml").read_text())
    if not isinstance(config, dict) or not isinstance(config.get("registry"), dict):
        raise ValueError("Shared baseline lacks pinned registry provenance")
    registry = config.get("registry", {})
    digests = registry.get("digests", {})
    if not isinstance(digests, dict):
        raise ValueError("Shared baseline lacks pinned registry provenance")
    if "local_dataset" in digests:
        return None
    repository, commit = registry.get("repository"), registry.get("resolved_commit")
    dataset = config.get("benchmark", {}).get("dataset")
    if (
        not isinstance(repository, str)
        or not repository
        or not isinstance(commit, str)
        or re.fullmatch(r"[0-9a-f]{40}", commit) is None
        or not isinstance(dataset, str)
    ):
        raise ValueError("Shared baseline lacks pinned registry provenance")
    loaded, _ = load_registries(repository, commit, cache_dir)
    if (
        loaded.resolved_commit != commit
        or loaded.registry_digests != digests
        or dataset not in {benchmark.dataset for benchmark in loaded.benchmark_registry.benchmarks}
    ):
        raise ValueError("Shared baseline registry provenance differs from the pinned registry")
    return {"dataset": dataset, "resolved_commit": loaded.resolved_commit, "digests": loaded.registry_digests}


def materialize_experimenter_checkout(
    repository: str,
    expected_commit: str,
    cache_dir: Path,
) -> Path:
    """Create or reuse a clean detached Experimenter worktree at one exact commit."""
    git_repository = _repository_cache(repository, cache_dir)
    resolved_commit = _resolve_commit(git_repository, expected_commit)
    if resolved_commit != expected_commit:
        raise ValueError(
            "Experimenter ref resolved to a different commit: "
            f"config requires {expected_commit}, repository resolved {resolved_commit}"
        )
    checkout = cache_dir / "experimenter-checkouts" / expected_commit
    with _lock(checkout.with_suffix(".lock")):
        if checkout.exists():
            if not checkout.is_dir():
                raise RuntimeError(f"Experimenter checkout path is not a directory: {checkout}")
            actual_commit = _git(checkout, "rev-parse", "HEAD")
            if actual_commit != expected_commit:
                raise RuntimeError(
                    f"Cached Experimenter checkout {checkout} is {actual_commit}, expected {expected_commit}"
                )
        else:
            checkout.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "-C", str(git_repository), "worktree", "add", "--detach", str(checkout), expected_commit],
                check=True,
            )
        dirty = _git(checkout, "status", "--porcelain")
        if dirty:
            raise RuntimeError(f"Cached Experimenter checkout has uncommitted changes: {checkout}")
    return checkout.resolve()


def verify_experimenter_checkout(expected_commit: str, *, allow_dirty: bool = False) -> dict[str, str]:
    """Verify the pinned source revision; dirty source needs an explicit override."""
    root = Path(__file__).resolve().parents[1]
    actual = _git(root, "rev-parse", "HEAD")
    if actual != expected_commit:
        raise RuntimeError(
            f"Experimenter commit mismatch: benchmark requires {expected_commit}, current HEAD is {actual}"
        )
    status = _git(
        root,
        "status",
        "--porcelain",
        "--",
        ".",
        ":(exclude)experiments/results",
    )
    if status and not allow_dirty:
        raise RuntimeError("Experimenter source is dirty; commit or discard its source changes before running")
    return {"root": str(root), "commit": actual}


def experimenter_project(checkout: Path, project_path: str) -> Path:
    """Resolve the explicitly declared project inside a pinned repository."""
    root = checkout.resolve()
    project = (root / project_path).resolve()
    if not project.is_relative_to(root) or not project.is_dir():
        raise ValueError(f"Experimenter project path is not a directory inside its checkout: {project_path}")
    return project


def pinned_environment(checkout: Path) -> tuple[Path, dict[str, str]]:
    """Synchronize and return an environment isolated to the pinned checkout."""
    metadata = tomllib.loads((checkout / "pyproject.toml").read_text(encoding="utf-8"))
    if metadata.get("project", {}).get("name") not in _EXPERIMENTER_DISTRIBUTION_NAMES:
        raise RuntimeError(
            "Pinned source is not a standalone Experimenter project; "
            "choose an extracted source revision and its explicit experimenter_project_path"
        )
    environment = {
        name: value
        for name, value in os.environ.items()
        if (not name.startswith("UV_") or name in _UV_BOOTSTRAP_ENVIRONMENT_NAMES)
        and not name.startswith("PYTHON")
        and name != "VIRTUAL_ENV"
    }
    environment["UV_PROJECT_ENVIRONMENT"] = str(checkout / ".venv")
    environment["PYTHONNOUSERSITE"] = "1"
    python = checkout / ".venv" / "bin" / "python"
    with _lock(checkout.with_suffix(".lock")):
        subprocess.run(
            [
                "uv",
                "sync",
                "--frozen",
                "--python",
                "3.13",
            ],
            cwd=checkout,
            env=environment,
            check=True,
        )
    environment["PATH"] = str(python.parent) + os.pathsep + environment.get("PATH", os.defpath)
    environment["PYTHONPATH"] = str(checkout)
    return python, environment
