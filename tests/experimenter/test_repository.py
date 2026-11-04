# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Git source parsing, safe cloning, and credential-free provenance."""

import os
import sys
from pathlib import Path

import pytest

from experimenter.experimenter.components import repository as repo
from experimenter.experimenter.components.repository import (
    AgentCloneError,
    AgentSource,
    clone_agent_repo,
    looks_like_git,
    split_agent_source_uri,
    split_git_ref,
)

# ---------------------------------------------------------------------------
# git-ref parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "url", "ref"),
    [
        (
            "ssh://git@gitlab.example.com:12051/org/agents-under-test.git@main",
            "ssh://git@gitlab.example.com:12051/org/agents-under-test.git",
            "main",
        ),
        # No ref: the git@ user in the ssh URL must NOT be treated as a ref.
        (
            "ssh://git@gitlab.example.com:12051/org/agents-under-test.git",
            "ssh://git@gitlab.example.com:12051/org/agents-under-test.git",
            None,
        ),
        ("git@github.com:org/repo.git", "git@github.com:org/repo.git", None),
        ("git@github.com:org/repo.git@feature/x", "git@github.com:org/repo.git", "feature/x"),
        ("https://github.com/org/repo.git@v1.2", "https://github.com/org/repo.git", "v1.2"),
        (
            "https://token.git@github.com/org/repo.git",
            "https://token.git@github.com/org/repo.git",
            None,
        ),
        (
            "https://token.git@github.com/org/repo.git@main",
            "https://token.git@github.com/org/repo.git",
            "main",
        ),
        ("token.git@github.com:org/repo.git", "token.git@github.com:org/repo.git", None),
        ("token.git@github.com:org/repo.git@main", "token.git@github.com:org/repo.git", "main"),
        (
            "https://token.git@github.com/org/repo.git@feature/x.git@debug?access_token=secret",
            "https://token.git@github.com/org/repo.git?access_token=secret",
            "feature/x.git@debug",
        ),
        ("../repo.git@feature/x", "../repo.git", "feature/x"),
    ],
)
def test_split_git_ref(spec: str, url: str, ref: str | None) -> None:
    assert split_git_ref(spec) == (url, ref)


def test_looks_like_git() -> None:
    assert looks_like_git("ssh://git@host:1/grp/repo.git@main")
    assert looks_like_git("git@github.com:org/repo.git")
    assert looks_like_git("https://github.com/org/repo.git")
    assert not looks_like_git("benchmarks/smoke")
    assert not looks_like_git("/abs/local/dir")


def test_redact_url_masks_userinfo() -> None:
    assert (
        repo._redact_url("https://oauth2:secret-token@gitlab.example.com/g/r.git")  # trufflehog:ignore
        == "https://***@gitlab.example.com/g/r.git"
    )
    assert repo._redact_url("https://github.com/org/repo.git") == "https://github.com/org/repo.git"


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def test_agent_source_model() -> None:
    s = AgentSource(repo_url="ssh://git@h/g/r.git", ref="main")
    assert s.repo_url.endswith("r.git") and s.ref == "main"
    assert s.agent_path == "."  # whole-repo agent by default


# ---------------------------------------------------------------------------
# candidate-storage helpers: source URI fragment and agent-path validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "core", "agent_path"),
    [
        ("ssh://git@h/g/r.git@main", "ssh://git@h/g/r.git@main", "."),
        ("ssh://git@h/g/r.git@main#pkg/agent", "ssh://git@h/g/r.git@main", "pkg/agent"),
        ("https://h/g/r.git#sub", "https://h/g/r.git", "sub"),
        # Benign fragment forms are normalized rather than rejected.
        ("https://h/g/r.git#pkg/agent/", "https://h/g/r.git", "pkg/agent"),
        ("https://h/g/r.git#./pkg/agent", "https://h/g/r.git", "pkg/agent"),
        ("https://h/g/r.git#./", "https://h/g/r.git", "."),
    ],
)
def test_split_agent_source_uri(spec: str, core: str, agent_path: str) -> None:
    assert split_agent_source_uri(spec) == (core, agent_path)


@pytest.mark.parametrize(
    "agent_path",
    [
        ":(top,glob)**",
        ".git",
        ".GIT/hooks",
        "pkg/.GiT/hooks",
        "..",
        "../outside",
        "pkg/../outside",
        "/absolute",
        "pkg\\agent",
        "pkg//agent",
        "pkg/./agent",
        "",
        "pkg/\x00agent",
    ],
)
def test_split_agent_source_uri_rejects_unsafe_agent_path_without_echo(agent_path: str) -> None:
    with pytest.raises(ValueError) as exc_info:
        split_agent_source_uri(f"https://github.com/org/repo.git#{agent_path}")

    assert str(exc_info.value) == "agent path must be a normalized relative POSIX path"
    if agent_path:
        assert agent_path not in str(exc_info.value)


def test_clone_agent_repo_parses_fragment_and_depth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(cmd, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        calls.append((cmd, kwargs))

        class _R:
            stdout = "main\n"

        return _R()

    monkeypatch.setattr(repo.subprocess, "run", fake_run)
    src = clone_agent_repo("ssh://git@h/g/r.git@main#pkg/agent", tmp_path / "dest", clone_depth=2)
    assert src == AgentSource(repo_url="https://h/g/r.git", ref="main", agent_path="pkg/agent")
    clone, clone_kwargs = next(call for call in calls if call[0][:2] == ["git", "clone"])
    assert "--depth" in clone and clone[clone.index("--depth") + 1] == "2"
    # the #fragment is stripped from the clone URL (only repo+ref reach git clone)
    assert "ssh://git@h/g/r.git" in clone and "pkg/agent" not in " ".join(clone)
    assert clone_kwargs["capture_output"] is True
    assert clone_kwargs["text"] is True
    assert clone_kwargs["stdin"] is repo.subprocess.DEVNULL


def test_clone_failure_includes_git_stderr_with_redacted_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_git = fake_bin / "git"
    fake_git.write_text(
        f"#!{sys.executable}\nimport os\nos.write(2, b'fatal: repository not found')\nraise SystemExit(128)\n",
        encoding="utf-8",
    )
    fake_git.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    source = "https://token-user:secret-token@gitlab.com/org/repo.git"  # trufflehog:ignore

    with pytest.raises(AgentCloneError) as exc_info:
        clone_agent_repo(source, tmp_path / "dest")

    message = str(exc_info.value)
    assert "git clone failed" in message
    assert "exit status 128" in message
    assert "https://***@gitlab.com/org/repo.git" in message
    assert "fatal: repository not found" in message
    assert "secret-token" not in message


def test_clone_timeout_redacts_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote = "ssh://deploy-token@github.com/org/repo.git"

    def _timeout(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202
        raise repo.subprocess.TimeoutExpired(["git", "clone", remote], repo._COMMAND_TIMEOUT)

    monkeypatch.setattr(repo.subprocess, "run", _timeout)

    with pytest.raises(AgentCloneError) as exc_info:
        clone_agent_repo(remote, tmp_path / "dest")

    message = str(exc_info.value)
    assert "git clone timed out after 120s for ssh://***@github.com/org/repo.git" in message
    assert "deploy-token" not in message


def test_clone_agent_repo_redacts_credentials_in_repo_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        repo.subprocess,
        "run",
        lambda *_args, **_kwargs: repo.subprocess.CompletedProcess(args=[], returncode=0, stdout="main\n"),
    )

    source = clone_agent_repo("https://gitlab.com/org/repo.git", tmp_path / "dest")
    assert source.repo_url == "https://gitlab.com/org/repo.git"

    source = clone_agent_repo("https://oauth2:token@gitlab.com/org/repo.git", tmp_path / "dest")  # trufflehog:ignore
    assert source.repo_url == "https://***@gitlab.com/org/repo.git"


def test_clone_agent_repo_converts_scp_style_provenance_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        repo.subprocess,
        "run",
        lambda *_args, **_kwargs: repo.subprocess.CompletedProcess(args=[], returncode=0, stdout="main\n"),
    )

    source = clone_agent_repo("git@github.com:org/repo.git@main", tmp_path / "dest")

    assert source.repo_url == "https://github.com/org/repo.git"


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
