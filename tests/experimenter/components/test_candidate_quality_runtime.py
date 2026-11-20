# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in regression check for quality checks in the shipped runtime image.

Run with EXPERIMENTER_QUALITY_RUNTIME_IMAGE set to a locally built image and
``uv run --frozen pytest -m integration tests/experimenter/components/test_candidate_quality_runtime.py``.
Docker, an OpenShell gateway, and package-index access are required; no models or
credentials are used.
"""

from __future__ import annotations

import os
import subprocess
import textwrap
from pathlib import Path
from uuid import uuid4

import pytest


@pytest.mark.integration
@pytest.mark.parametrize("transport", ["docker", "openshell"], ids=["runtime-image", "strict-openshell-policy"])
def test_candidate_quality_in_runtime_image(transport: str) -> None:
    """The sandbox user can run passing and failing candidate tests through the real shell."""
    image = os.environ.get("EXPERIMENTER_QUALITY_RUNTIME_IMAGE")
    if not image:
        pytest.skip("Set EXPERIMENTER_QUALITY_RUNTIME_IMAGE to a built runtime image")
    script = textwrap.dedent(
        r"""
        import asyncio
        import os
        import tempfile
        from pathlib import Path

        from experimenter.experimenter.components.candidate_quality import check_candidate_quality
        from experimenter.experimenter.components.tools import GuardedShellTools

        async def main():
            assert os.getuid() != 0, "The check must run as the sandbox user"
            with tempfile.TemporaryDirectory(prefix="candidate-quality-") as directory:
                root = Path(directory)
                (root / "pyproject.toml").write_text(
                    '[project]\nname = "quality-fixture"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n'
                )
                (root / "uv.lock").write_text(
                    'version = 1\nrevision = 3\nrequires-python = ">=3.12"\n\n'
                    '[[package]]\nname = "quality-fixture"\nversion = "0.1.0"\nsource = { virtual = "." }\n'
                )
                (root / "agent.py").write_text("value = 1\n")
                tests = root / "candidate_tests"
                tests.mkdir()
                test = tests / "test_agent.py"
                test.write_text("from agent import value\n\n\ndef test_value():\n    assert value == 1\n")
                shell = GuardedShellTools(cwd=root)
                try:
                    async def run(command):
                        return await shell.run(command, timeout=180)

                    version = await run("uv --version")
                    assert version.success, version.stderr
                    result = await check_candidate_quality(root, {}, run=run)
                    assert result is None, result
                    test.write_text("from agent import value\n\n\ndef test_value():\n    assert value == 2\n")
                    result = await check_candidate_quality(root, {}, run=run)
                    assert result is not None and "1 failed" in result, result
                finally:
                    await shell.close()
            print("Runtime quality gate: passing tests accepted; failing tests rejected")

        asyncio.run(main())
        """
    )
    sandbox_name = f"quality-{uuid4().hex[:8]}"
    if transport == "docker":
        command = ["docker", "run", "--rm", "-i", "--entrypoint", "/app/.venv/bin/python", image, "-"]
    else:
        policy = Path(__file__).parents[3] / "src/experimenter/openshell/policy.yaml"
        command = [
            "openshell",
            "sandbox",
            "create",
            "--name",
            sandbox_name,
            "--from",
            image,
            "--policy",
            str(policy),
            "--no-auto-providers",
            "--no-tty",
            "--no-keep",
            "--",
            "/app/.venv/bin/python",
            "-",
        ]
    try:
        result = subprocess.run(
            command,
            input=script,
            text=True,
            capture_output=True,
            timeout=300,
            check=False,
        )
    finally:
        if transport == "openshell":
            subprocess.run(
                ["openshell", "sandbox", "delete", sandbox_name], capture_output=True, check=False, timeout=30
            )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "passing tests accepted; failing tests rejected" in result.stdout
