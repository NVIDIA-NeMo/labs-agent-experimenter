# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The installed package and its owned contracts must be independent of Platform."""

import ast
import tomllib
from pathlib import Path

from benchmarks.source import EXPERIMENTER_DISTRIBUTION_NAME

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_MODULES = (
    "nemo_platform",
    "nemo_platform_plugin",
    "nemo_platform_ext",
    "nemo_insights_plugin",
    "nemo_evaluator_sdk",
    "nmp_common",
)
FORBIDDEN_DISTRIBUTIONS = ("nemo-platform", "nemo-insights", "nemo-evaluator", "nmp-", "nemo-eval-author")


def test_runtime_and_test_imports_are_owned() -> None:
    for directory in ("src", "benchmarks", "experiments", "tests"):
        for path in (PLUGIN_ROOT / directory).rglob("*.py"):
            parts = path.relative_to(PLUGIN_ROOT / directory).parts
            if ".venv" in parts or (directory == "benchmarks" and "datasets" in parts):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                modules = []
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules = [node.module]
                assert not any(module.startswith(FORBIDDEN_MODULES) for module in modules), path


def test_locked_dependency_closure_has_no_platform_distributions() -> None:
    project = tomllib.loads((PLUGIN_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["name"] == EXPERIMENTER_DISTRIBUTION_NAME
    assert project["project"]["scripts"]["experimenter"].endswith(".cli:main")
    dependencies = project["project"]["dependencies"]
    assert not any(dependency.startswith(FORBIDDEN_DISTRIBUTIONS) for dependency in dependencies)
    lock = tomllib.loads((PLUGIN_ROOT / "uv.lock").read_text(encoding="utf-8"))
    packages = {package["name"]: package for package in lock["package"]}
    assert not any(name.startswith(FORBIDDEN_DISTRIBUTIONS) for name in packages)
    assert packages["harbor"]["version"] == "0.20.0"
    assert packages["openai-codex"]["version"] == "0.144.4"
    assert "30e20ce004486c58e7ee97c66182a8d0d41ec90e" in packages["autosaddler"]["source"]["git"]
    assert "54fe49c1d2360643439c287e9a25d9bf3178df2e" in packages["nooa"]["source"]["url"]


def test_owned_contract_modules_are_importable(tmp_path: Path) -> None:
    from experimenter.preflight import CheckResult, format_report
    from experimenter.profile import discover_profile

    result = CheckResult(name="profile", group="profile", status="pass", severity="required", message="ready")
    assert format_report([result]) == "Profile\n  ✓ ready"
    assert discover_profile(tmp_path) is None
