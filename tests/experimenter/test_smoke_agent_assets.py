# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the smoke agent's task image, its NOOA pin, and its verifier honest.

No Docker here on purpose: the image tag is a content hash, so a forgotten
rebuild is a string comparison rather than something only a container run can
reveal.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import re
import shutil
import sys
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

from benchmarks.config import load_experiment_config

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXAMPLE_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "smoke"
_SHARED = _EXAMPLE_DIR / "dataset" / "_shared"
_HASHED = ("Dockerfile", "records.json")
_RENDERED_TASK_TREE_SHA256 = "33524794355e72b605d172f0029f11486f5168f190e99514c15f98cfd38cffe5"


def _nooa_requirement(candidates: Iterable[str]) -> Requirement:
    """Return the nooa requirement among *candidates*, skipping anything unparseable."""
    for candidate in candidates:
        try:
            requirement = Requirement(candidate)
        except InvalidRequirement:
            continue
        if canonicalize_name(requirement.name) == "nooa":
            return requirement
    raise AssertionError("no nooa requirement found")


def _expected_tag() -> str:
    digest = hashlib.sha256()
    for name in _HASHED:
        digest.update((_SHARED / name).read_bytes())
    return f"smoke-agent-env:sha-{digest.hexdigest()[:12]}"


def _template_toml() -> Path:
    """Return the canonical task shape."""
    return _EXAMPLE_DIR / "dataset" / "task-template" / "task.toml"


def test_agent_writes_journal_traces_to_harbors_collection_directory() -> None:
    """Keep the compact exporter and Harbor's trace collection contract aligned."""
    agent_source = (_EXAMPLE_DIR / "baselines/nooa" / "agent.py").read_text(encoding="utf-8")
    main_source = (_EXAMPLE_DIR / "baselines/nooa" / "main.py").read_text(encoding="utf-8")

    assert "exporters.journal_file" in agent_source
    assert 'os.environ.get("TRACE_DIR", "/workspace/traces/")' in agent_source
    assert 'Path("/workspace/traces/trace.jsonl")' in main_source


@functools.cache
def _renderer() -> Any:
    """Import the renderer by path; scripts is not a package."""
    path = _EXAMPLE_DIR / "scripts" / "render_tasks.py"
    spec = importlib.util.spec_from_file_location("_smoke_render_tasks", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _tree_sha256(root: Path) -> str:
    """Hash a task tree's paths and bytes."""
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item.name != ".gitignore"):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


_EXPECTED_METRIC_KEYS = ("reward", "shape_ok")


def test_verifier_emits_exactly_the_two_metric_keys() -> None:
    """Check that the verifier emits exactly the two expected metric keys.

    Asserting only that both names appear somewhere would also accept a third
    key, or a second write, either of which changes the metric set every trial
    reports. Parse what is actually emitted instead.
    """
    code = _verifier_code()
    writes = [line.strip() for line in code.splitlines() if "reward.json" in line and "printf" in line]
    assert len(writes) == 1, f"expected exactly one line writing reward.json, found {len(writes)}: {writes}"
    keys = tuple(re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)"\s*:', writes[0]))
    assert keys == _EXPECTED_METRIC_KEYS, f"verifier emits {keys}, expected exactly {_EXPECTED_METRIC_KEYS}"


def _verifier_code() -> str:
    """Return test.sh with comment lines dropped.

    Every guard below is a substring check, and the script documents each choice
    in a comment that names the rejected alternative. Checking raw text would
    match those comments rather than the code.
    """
    lines = (_SHARED / "test.sh").read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def _shell_options(code: str) -> tuple[set[str], set[str]]:
    """Return (short flags, `-o` long options) enabled across every `set` line.

    Parsed rather than string-matched so the contract holds however it is spelled:
    ``set -uo pipefail``, ``set -u -o pipefail`` and ``set -euo pipefail`` all
    resolve to the same options.
    """
    short: set[str] = set()
    long: set[str] = set()
    for raw in code.splitlines():
        line = raw.strip()
        if not line.startswith("set "):
            continue
        tokens = line.split()[1:]
        index = 0
        while index < len(tokens):
            token = tokens[index]
            index += 1
            if not token.startswith("-") or token.startswith("--"):
                continue
            for flag in token[1:]:
                if flag == "o" and index < len(tokens):
                    long.add(tokens[index])
                    index += 1
                else:
                    short.add(flag)
    return short, long


def test_verifier_sets_exactly_the_intended_shell_options() -> None:
    """Check that the verifier enables only the intended shell options.

    Checking only that errexit is absent would also pass a verifier with no
    `set` options at all. Both of the others earn their place: without nounset an
    unset variable expands to empty and a comparison can succeed against nothing,
    and without pipefail a failing stage of a pipeline is invisible.
    """
    short, long = _shell_options(_verifier_code())
    assert "u" in short, "nounset is off; an unset variable expands to empty and can score a wrong answer"
    assert "pipefail" in long, "pipefail is off; a failing stage of a pipeline would go unnoticed"
    assert "e" not in short, (
        "errexit is on; aborting before reward.json is written turns a legitimate 0 into a missing metric"
    )


def test_verifier_keeps_its_reward_hacking_guards() -> None:
    """Check that the verifier keeps its safeguards against reward hacking."""
    code = _verifier_code()

    assert "tr -d" not in code, "tr -d '\\r' deletes every CR, collapsing sum=4<CR>2 into a passing sum=42"
    assert "cmp -s" in code, "whole-file compare; command substitution strips trailing newlines"
    assert "refusing to score" in code, "must fail closed when the expected fixture is unreadable"
    assert '[ -L "$OUTPUT" ]' in code, (
        "the agent owns /workspace/artifacts, so without a -L check it can point output.txt at "
        "the expected fixture and have the answer key compared against itself"
    )


def test_verifier_rejects_a_symlinked_output_before_reading_it() -> None:
    """Check that the verifier rejects a symlink before reading the output.

    A `-L` test placed after `-f` never runs: `-f` follows the link, finds a regular
    file at the other end, and scores it.
    """
    code = _verifier_code()
    branches = [line for line in code.splitlines() if line.lstrip().startswith(("if ", "elif "))]
    symlink_at = next((i for i, line in enumerate(branches) if '-L "$OUTPUT"' in line), None)
    regular_at = next((i for i, line in enumerate(branches) if '-f "$OUTPUT"' in line), None)
    assert symlink_at is not None, "verifier must test for a symlinked output"
    assert regular_at is not None, "verifier must still test for a regular output file"
    assert symlink_at < regular_at, (
        "the -L branch must precede the -f branch, or it is dead code and the symlink-to-answer-key hack scores 1.0"
    )


def test_verifier_does_not_echo_answers() -> None:
    """Check that the verifier does not print answer values in its log."""
    code = _verifier_code()
    for forbidden in ('cat "$EXPECTED_NORM"', 'cat "$ACTUAL_NORM"'):
        assert forbidden not in code, f"{forbidden} publishes ground truth to the trial log"


def test_smoke_project_and_task_image_use_the_same_pinned_nooa_as_experimenter() -> None:
    """The installed agent, task image, and framework guides must agree on NOOA."""
    lock = tomllib.loads((_REPO_ROOT / "uv.lock").read_text())
    package = next(package for package in lock["package"] if package["name"] == "nooa")
    expected_url = package["source"]["url"]
    expected_hash = package["sdist"]["hash"]
    project = tomllib.loads((_EXAMPLE_DIR / "baselines/nooa/pyproject.toml").read_text())
    requirement = _nooa_requirement(project["project"]["dependencies"])
    assert requirement.url == f"{expected_url}#sha256={expected_hash.removeprefix('sha256:')}"
    quoted = (_SHARED / "Dockerfile").read_text().split('"')[1::2]
    assert _nooa_requirement(quoted).url == requirement.url
    agent_lock = tomllib.loads((_EXAMPLE_DIR / "baselines/nooa/uv.lock").read_text())
    locked = next(package for package in agent_lock["package"] if package["name"] == "nooa")
    assert locked["source"]["url"] == expected_url
    assert locked["sdist"]["hash"] == expected_hash


def test_task_image_runs_as_a_non_root_user() -> None:
    """Check that model-written task code does not run as root."""
    dockerfile = (_SHARED / "Dockerfile").read_text(encoding="utf-8")
    assert "USER smoke-agent" in dockerfile
    assert "useradd --uid 10001" in dockerfile
    assert "COPY --chown=smoke-agent:smoke-agent records.json" in dockerfile


def test_task_template_references_the_current_image() -> None:
    """Check that the template uses the current task image."""
    expected = _expected_tag()
    actual = tomllib.loads(_template_toml().read_text(encoding="utf-8"))["environment"]["docker_image"]
    assert actual == expected, (
        f"task template references {actual}, current content is {expected}. "
        "Run scripts/build_image.py after changing the Dockerfile or records.json."
    )


def test_task_template_carries_the_current_verifier() -> None:
    """Check that the template uses the canonical verifier."""
    canonical = (_SHARED / "test.sh").read_bytes()
    actual = (_template_toml().parent / "tests" / "test.sh").read_bytes()
    assert actual == canonical, "task template verifier is stale; copy dataset/_shared/test.sh into the template"


def test_the_task_template_carries_the_current_records() -> None:
    """Check that the task template uses the current records file.

    A trace holds the question and the agent's wrong answer, never the right one, so
    Eval Author cannot infer `<EXPECTED>` from it -- and an unfilled expectation scores
    0 for every agent, making a healthy run read as a failed repair. The records make
    the answer derivable.

    A second copy, so it needs a second guard: a drifted one would have Eval Author
    compute answers from records the container does not have.
    """
    template_records = _EXAMPLE_DIR / "dataset" / "task-template" / "records.json"
    if not template_records.is_file():
        return  # optional; only insight mode needs it
    assert template_records.read_bytes() == (_SHARED / "records.json").read_bytes(), (
        f"{template_records} has drifted from the canonical records; copy dataset/_shared/records.json into the template"
    )


def test_task_template_has_an_empty_environment_dir() -> None:
    """Check that the template has the Harbor-required environment directory.

    ``TaskModel.is_valid_dir`` returns False when environment/ is absent, and a
    dataset whose tasks all fail that check loads with *zero tasks* rather than
    raising -- so a missing directory looks like an empty dataset, not an error.
    ``[environment].docker_image`` only makes the Dockerfile inside it optional.

    A Dockerfile there would shadow the prebuilt image and reintroduce the
    per-task build the content-hash tag exists to avoid.
    """
    environment = _template_toml().parent / "environment"
    assert environment.is_dir(), "task template has no environment/; Harbor will not see rendered tasks"
    contents = {p.name for p in environment.iterdir()} - {".gitkeep"}
    assert not contents, f"task template environment must stay empty, found {sorted(contents)}"


def test_renderer_reproduces_the_curated_task_tree(tmp_path: Path) -> None:
    """Check that the compact manifest renders the exact checked-in fixture.

    The hash covers every rendered path and its bytes, so it moves whenever
    ``tasks.json`` or ``task-template/`` changes. That is intended -- an edit to
    either should be a deliberate, reviewed act -- but it means the digest has to
    be updated by hand, and a stale digest says nothing about *what* differs.
    """
    dataset = tmp_path / "dataset"
    shutil.copytree(_EXAMPLE_DIR / "dataset", dataset)
    rendered = _renderer().render(dataset)
    assert len(rendered) == 45
    actual = _tree_sha256(dataset / "groups")
    assert actual == _RENDERED_TASK_TREE_SHA256, (
        f"rendered task tree changed: expected {_RENDERED_TASK_TREE_SHA256}, got {actual}. "
        "If the manifest or template edit was intended, set _RENDERED_TASK_TREE_SHA256 to the "
        "value above after confirming the rendered tasks are correct."
    )


def test_benchmark_contract_matches_prepared_tasks_and_short_settings(tmp_path: Path) -> None:
    """The benchmark must preserve the scenario and isolate its held-out tasks."""
    dataset = tmp_path / "dataset"
    shutil.copytree(_EXAMPLE_DIR / "dataset", dataset)
    renderer = _renderer()
    renderer.render(dataset)
    output = tmp_path / "datasets"
    renderer.render_benchmark(dataset, output)
    stale = output / "obsolete"
    stale.mkdir()
    renderer.render_benchmark(dataset, output)
    assert not stale.exists()
    config = load_experiment_config(_REPO_ROOT / "experiments/smoke-experimenter.yaml")
    selections = config.profile.tasks
    all_ids = selections.train + selections.validation + selections.test
    assert len(all_ids) == len(set(all_ids)) == 9
    assert len(list(output.iterdir())) == 45
    assert set(all_ids) <= {path.name for path in output.iterdir()}
    for split in ("train", "validation", "test"):
        tasks = [
            task for task in renderer.load_tasks(dataset) if task.group == "g1-aggregation" and task.split == split
        ]
        assert getattr(selections, split) == [task.name.replace("/", "-", 1) for task in tasks]
        for task in tasks:
            prepared = output / task.name.replace("/", "-", 1)
            original = dataset / "groups" / task.group / split / task.id
            assert _tree_sha256(prepared) == _tree_sha256(original)
            assert (prepared / "environment").is_dir()
            assert tomllib.loads((prepared / "task.toml").read_text())["environment"]["docker_image"] == _expected_tag()
    assert config.profile.force_build is False
    assert config.allowed_hosts == []
    assert config.environment == {}


@functools.cache
def _builder() -> Any:
    """Import scripts/build_all_group.py by path; scripts/ is not a package.

    The exclusion list lives there, so the test reads it rather than repeating
    it -- a second copy would drift the moment a group is added or removed.
    """
    path = _EXAMPLE_DIR / "scripts" / "build_all_group.py"
    spec = importlib.util.spec_from_file_location("_smoke_build_all_group", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_excluded_groups_stay_out_of_the_combined_set(tmp_path: Path) -> None:
    """Check that excluded groups are not part of the combined scenario.

    Combining them leaves the full scenario with no reachable pass criterion, so
    an accidental re-inclusion has to fail loudly rather than just lower the score.
    """
    dataset = tmp_path / "dataset"
    shutil.copytree(_EXAMPLE_DIR / "dataset", dataset)
    _renderer().render(dataset)
    _builder().assemble(dataset)
    combined = dataset / "groups" / "_all"

    excluded_keys = {name.split("-")[0] for name in _builder().EXCLUDED_GROUPS}
    assert excluded_keys, "the exclusion list should not be empty; see build_all_group.py"
    present = {task.parent.name.split("-")[0] for task in combined.rglob("task.toml")}
    assert not (present & excluded_keys), (
        f"combined group contains excluded group(s) {sorted(present & excluded_keys)}; run scripts/build_all_group.py"
    )


def test_combined_group_matches_its_sources(tmp_path: Path) -> None:
    """Check that the combined scenario matches its source task groups.

    Rebuild with scripts/build_all_group.py after changing any group.
    """
    dataset = tmp_path / "dataset"
    shutil.copytree(_EXAMPLE_DIR / "dataset", dataset)
    _renderer().render(dataset)
    _builder().assemble(dataset)
    groups = dataset / "groups"
    combined = groups / "_all"

    builder = _builder()
    expected: dict[str, Path] = {}
    for group_name in builder.source_groups(dataset):
        group = groups / group_name
        key = builder.group_key(group_name)
        for split in ("train", "validation"):
            for task in sorted((group / split).iterdir()):
                if (task / "task.toml").is_file():
                    expected[f"{split}/{key}-{task.name}"] = task

    actual = {f"{t.parent.parent.name}/{t.parent.name}": t.parent for t in combined.rglob("task.toml")}
    assert set(actual) == set(expected), (
        "combined group is stale; run scripts/build_all_group.py. "
        f"missing={sorted(set(expected) - set(actual))} unexpected={sorted(set(actual) - set(expected))}"
    )
    for rel, src in expected.items():
        for name in ("instruction.md", "task.toml", "tests/expected.txt"):
            assert (actual[rel] / name).read_bytes() == (src / name).read_bytes(), (
                f"combined {rel}/{name} differs from its source; run scripts/build_all_group.py"
            )


def test_every_source_file_opens_with_its_licence_header() -> None:
    """The header must be the first thing in the file, not merely present somewhere.

    `script/copyright_fixer.py` checks presence, so a header that drifts into the middle
    of a file passes every local hook. One did: an import rewrite detached it from the
    import block and isort reordered around it, leaving it stranded at line 3 between two
    imports, green the whole way.
    """
    package = _REPO_ROOT
    sources = [
        path
        for path in package.rglob("*.py")
        if not {"tmp", "__pycache__", ".venv", ".cache", "dist", "build", ".codex", ".agents", "datasets"}.intersection(
            path.relative_to(package).parts
        )
    ]
    assert sources, "found no python files; the glob is wrong"

    misplaced = [
        str(path.relative_to(package))
        for path in sources
        if "SPDX-FileCopyrightText" not in "".join(path.read_text(encoding="utf-8").splitlines(keepends=True)[:2])
    ]

    assert not misplaced, f"licence header is not in the first two lines of: {misplaced}"
