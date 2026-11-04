# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Directories of one Experimenter Codex run.

Codex's permission profile names these paths: the workspace is writable, the train
tasks, inputs and skills are readable, and the held-out tasks, the harness's files
and ``CODEX_HOME`` are not. Everything else on the host is unreadable too.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunLayout:
    """One run's directories. Every path is canonical: bubblewrap cannot mount through symlinks."""

    root: Path

    @classmethod
    def at(cls, root: Path) -> RunLayout:
        return cls(root.expanduser().resolve())

    @property
    def prepared(self) -> Path:
        """What ``prepare`` recorded about the run; outside every readable path."""
        return self.root / "prepared.json"

    @property
    def workspace(self) -> Path:
        return self.root / "workspace"

    @property
    def agents_root(self) -> Path:
        return self.workspace / "agents"

    @property
    def output(self) -> Path:
        """Codex's working directory; the loop keeps its state in ``eval-and-optimize/`` here."""
        return self.workspace / "run"

    @property
    def run_dir(self) -> Path:
        return self.output / "eval-and-optimize"

    @property
    def train_tasks(self) -> Path:
        return self.root / "tasks" / "train"

    @property
    def held_out(self) -> Path:
        return self.root / "heldout"

    @property
    def validation_tasks(self) -> Path:
        return self.held_out / "validation"

    @property
    def evaluator(self) -> Path:
        """The harness's configuration, secrets and Harbor jobs."""
        return self.root / "evaluator"

    @property
    def harness_config(self) -> Path:
        return self.evaluator / "harness.json"

    @property
    def harness_token(self) -> Path:
        return self.evaluator / "harness-token"

    @property
    def harness_log(self) -> Path:
        return self.evaluator / "harness.log"

    @property
    def agent_secrets(self) -> Path:
        return self.evaluator / "agent-secrets.json"

    @property
    def codex_token(self) -> Path:
        """The key of an optional inference endpoint; Codex reads it outside the sandbox."""
        return self.evaluator / "codex-token"

    @property
    def codex_home(self) -> Path:
        return self.root / "codex-home"

    @property
    def codex_config(self) -> Path:
        return self.codex_home / "config.toml"

    @property
    def inputs(self) -> Path:
        """ETHOS and the loop inputs; readable, not writable."""
        return self.root / "input"

    @property
    def loop_inputs(self) -> Path:
        return self.inputs / "loop-inputs.md"

    @property
    def home(self) -> Path:
        """Codex's and the shells' HOME: the user's own skills, caches and credentials stay out of reach."""
        return self.root / "home"

    @property
    def skills(self) -> Path:
        """Where Codex discovers the run's skills; readable inside the otherwise writable HOME."""
        return self.home / ".agents" / "skills"

    @property
    def scratch(self) -> Path:
        """TMPDIR. The host's /tmp is shared with every other run and user, so it is not writable."""
        return self.root / "tmp"

    @property
    def tools(self) -> Path:
        """Readable copies of host tools the agent runs (uv usually lives in a home directory)."""
        return self.root / "tools"

    @property
    def uv_cache(self) -> Path:
        return self.home / ".cache" / "uv"

    def create(self) -> None:
        # The task directories are created by the copies that fill them.
        for path in (
            self.agents_root,
            self.output,
            self.held_out,
            self.evaluator / "work",
            self.codex_home,
            self.inputs,
            self.skills,
            self.scratch,
            self.tools,
        ):
            path.mkdir(parents=True, exist_ok=True)
        for private in (self.evaluator, self.codex_home):
            private.chmod(0o700)
