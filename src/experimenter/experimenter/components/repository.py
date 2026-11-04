# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load agent source from Git and record its repository, revision, and subtree."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Upper bound for Git source loading to avoid hangs on network stalls.
_COMMAND_TIMEOUT = 120

# Matches the ``userinfo@`` of a URL (e.g. ``https://oauth2:<token>@host``). Git clone URLs
# can embed credentials there, so we strip them before logging a URL.
_CREDENTIAL_RE = re.compile(r"://[^/@]+@")

_AGENT_PATH_ERROR = "agent path must be a normalized relative POSIX path"
_AGENT_PATH_CHECKOUT_ERROR = "agent path must stay within the checkout without symlinks"


def _redact_url(url: str) -> str:
    """Return *url* with any embedded ``userinfo@`` credentials masked, safe for logging."""
    return _CREDENTIAL_RE.sub("://***@", url)


def _provenance_url(url: str) -> str:
    """Return an HTTP(S) URL suitable for an Experiment ``source_link``."""
    if url.startswith("git@"):
        host, separator, path = url.removeprefix("git@").partition(":")
        if host and separator and path:
            return f"https://{host}/{path}"
    parsed = urlsplit(url)
    if parsed.scheme in {"ssh", "git"} and parsed.hostname:
        port = f":{parsed.port}" if parsed.port is not None else ""
        return f"https://{parsed.hostname}{port}/{parsed.path.lstrip('/')}"
    return _redact_url(url)


def _validated_agent_path(agent_path: str) -> str:
    """Return a safe relative POSIX agent path or raise a controlled error."""
    agent_path = agent_path.removesuffix("/").removeprefix("./")
    if agent_path == ".":
        return agent_path
    components = agent_path.split("/")
    if (
        not agent_path
        or agent_path.startswith(("/", ":"))
        or "\\" in agent_path
        or any(ord(char) < 32 or ord(char) == 127 for char in agent_path)
        or any(component in {"", ".", ".."} for component in components)
        or any(component.casefold() == ".git" for component in components)
    ):
        raise ValueError(_AGENT_PATH_ERROR)
    return agent_path


def split_agent_source_uri(source_uri: str) -> tuple[str, str]:
    """Split ``<url@ref>#<agent_path>`` into the source URI and agent path.

    The ``#<agent_path>`` fragment carries the agent's location within the repo (monorepo
    support), so repo, rev, and sub-path all travel together on the one ``--agent`` value.
    A URI with no fragment has agent_path ``"."`` (whole-repo agent).
    """
    core, separator, fragment = source_uri.partition("#")
    agent_path = fragment if separator else "."
    return core, _validated_agent_path(agent_path)


class AgentSource(BaseModel):
    """Git provenance of the agent under test.

    Set when ``--agent`` is given as ``<git-url>@<ref>[#<agent_path>]``. ``repo_url`` is the
    repository URL, ``ref`` is the base branch/tag/commit the agent was
    checked out from, and ``agent_path`` is the agent's location within the repo (``"."`` for
    a whole-repo agent).
    """

    repo_url: str
    ref: str
    agent_path: str = "."


class AgentCloneError(ValueError):
    """A git source could not be materialized."""


def split_git_ref(spec: str) -> tuple[str, str | None]:
    """Split a ``<git-url>.git@<ref>`` spec into ``(url, ref)``.

    Locates the first ``.git@`` marker in the repository path, excluding URL
    authority/userinfo. A spec without a path marker has no ref.
    """
    marker = ".git@"
    if "://" in spec:
        try:
            parsed = urlsplit(spec)
        except (ValueError, UnicodeError):
            return spec, None
        idx = parsed.path.find(marker)
        if idx == -1:
            return spec, None
        repo_path = parsed.path[: idx + len(".git")]
        ref = parsed.path[idx + len(marker) :]
        return parsed._replace(path=repo_path).geturl(), ref

    user_end = spec.find("@")
    path_start = spec.find(":", user_end + 1) if user_end >= 0 else -1
    search_start = path_start + 1 if path_start >= 0 else 0
    idx = spec.find(marker, search_start)
    if idx == -1:
        return spec, None
    return spec[: idx + len(".git")], spec[idx + len(marker) :]


def looks_like_git(spec: str) -> bool:
    """Return True if *spec* looks like a git URL (vs a local path)."""
    url, _ = split_git_ref(spec)
    return "://" in url or url.startswith("git@") or url.endswith(".git")


def clone_agent_repo(spec: str, dest: Path, *, clone_depth: int | None = None) -> AgentSource:
    """Clone ``<git-url>[@<ref>][#<agent_path>]`` into *dest* (retaining ``.git``) and return provenance.

    The whole repo is cloned; ``agent_path`` (the ``#`` fragment, ``"."`` when omitted) records the agent's
    sub-path within it. When no ``@ref`` is given, the checked-out
    default branch is resolved and recorded. ``clone_depth`` optionally requests a shallow clone.
    Raises on Git failure.
    """
    core, agent_path = split_agent_source_uri(spec)
    url, ref = split_git_ref(core)
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    safe_url = _redact_url(url)
    logger.info(f"[AGENT] cloning {safe_url} -> {dest}")
    clone_cmd = ["git", "clone", "--quiet"]
    if clone_depth is not None:
        clone_cmd += ["--depth", str(clone_depth)]
    clone_cmd += [url, str(dest)]

    def run_git(command: list[str], operation: str) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(  # noqa: S603, S607
                command,
                capture_output=True,
                text=True,
                check=True,
                stdin=subprocess.DEVNULL,
                timeout=_COMMAND_TIMEOUT,
            )
        except subprocess.CalledProcessError as exc:
            details = _redact_url((exc.stderr or exc.stdout or "").strip())
            suffix = f": {details}" if details else ""
            raise AgentCloneError(f"{operation} failed for {safe_url} (exit status {exc.returncode}){suffix}") from None
        except subprocess.TimeoutExpired:
            raise AgentCloneError(f"{operation} timed out after {_COMMAND_TIMEOUT}s for {safe_url}") from None
        except OSError as exc:
            raise AgentCloneError(f"could not run 'git' during {operation} for {safe_url}: {exc}") from None

    run_git(clone_cmd, "git clone")
    if ref:
        run_git(["git", "-C", str(dest), "checkout", "--quiet", ref], "git checkout")
    else:
        ref = run_git(
            ["git", "-C", str(dest), "rev-parse", "--abbrev-ref", "HEAD"],
            "git rev-parse",
        ).stdout.strip()
    # repo_url becomes an Experiment source_link, which accepts HTTP(S) URLs only.
    repo_url = _provenance_url(url)
    return AgentSource(repo_url=repo_url, ref=ref, agent_path=agent_path)
