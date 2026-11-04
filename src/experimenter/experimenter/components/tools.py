# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import inspect
import logging
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

from nooa.tools import Match, ShellResult, ShellTools
from nooa.tools._results import StreamDone, StreamEvent
from nooa.tools.shell_tools import FileWrite

from .holdout_utils import (
    BLOCKED_MESSAGE,
    DEFAULT_BLOCKED_PATHS,
)

logger = logging.getLogger(__name__)

_COMMAND_REJECTION_NOTE = (
    "Availability: ``run()`` rejects restricted commands and returns an unsuccessful ``ShellResult``."
)


class GuardedShellTools(ShellTools):
    # CodeAct agents have a raw shell rooted at the workspace, so direct shell access
    # must not expose the held-out split while it is restored for scoring. This guard
    # intentionally intercepts ShellTools.run at the command boundary and logs attempts.
    #
    # The token check is a tripwire, not an access-control boundary: indirect path
    # construction (for example with globs, shell variables, or find) can bypass it.
    # It prevents casual and accidental access and records every attempt. The held-out
    # data is also relocated when agents run, and DatasetTool separately guards its direct
    # file-reading path. Keep this rationale out of the class docstring because that
    # docstring is rendered directly into agent prompts.

    def __init__(
        self,
        cwd: str | Path = ".",
        *,
        blocked_paths: Sequence[str] = DEFAULT_BLOCKED_PATHS,
        init_command: str | None = None,
    ) -> None:
        """Initialize with a working directory and an optional set of blocked path tokens."""
        super().__init__(cwd=str(cwd), init_command=init_command)
        self._workspace_root = Path(cwd).resolve()
        self._blocked_paths = tuple(blocked_paths)
        self._blocked_roots = tuple((self._workspace_root / path).resolve() for path in self._blocked_paths)

    def is_blocked(self, command: str) -> bool:
        """Return True if the command references a restricted path token.

        Args:
            command: shell command string to inspect.

        Returns:
            bool: True if any blocked path token appears in the command.

        """
        return any(token in command for token in self._blocked_paths)

    def _is_blocked_path(self, path: str | Path) -> bool:
        """Return True if a file-operation path resolves below a restricted root."""
        resolved = self._resolve_path(str(path))
        return any(resolved == root or root in resolved.parents for root in self._blocked_roots) or any(
            token in resolved.as_posix() for token in self._blocked_paths
        )

    @staticmethod
    def _missing_path_error() -> FileNotFoundError:
        """Return the generic error exposed for unavailable paths."""
        return FileNotFoundError(BLOCKED_MESSAGE)

    async def run(
        self,
        command: str,
        *,
        stdin: str | None = None,
        timeout: float | None = 30.0,
        cwd: str | Path | None = None,
    ) -> ShellResult:
        if self.is_blocked(command) or (cwd is not None and self._is_blocked_path(cwd)):
            logger.warning("GuardedShellTools returned a missing-path error")
            return ShellResult(stdout="", stderr=BLOCKED_MESSAGE, returncode=1)
        return await super().run(command, stdin=stdin, timeout=timeout, cwd=cwd)

    async def run_stream(
        self,
        command: str,
        timeout: float | None = 30.0,
        *,
        stdin: str | None = None,
        cwd: str | Path | None = None,
    ) -> AsyncIterator[StreamEvent | StreamDone]:
        """Run a command and yield its output incrementally."""
        if self.is_blocked(command) or (cwd is not None and self._is_blocked_path(cwd)):
            logger.warning("GuardedShellTools returned a missing-path error")
            yield StreamEvent(kind="stderr", text=BLOCKED_MESSAGE)
            yield StreamDone(kind="done", returncode=1, timed_out=False)
            return
        async for event in super().run_stream(command, stdin=stdin, timeout=timeout, cwd=cwd):
            yield event

    async def read(self, path: str, lines: tuple[int, int] | None = None) -> Match:
        """Read a file or line range."""
        if self._is_blocked_path(path):
            raise self._missing_path_error()
        return await super().read(path, lines=lines)

    async def replace(
        self,
        target: Match | str,
        old_or_new: str = "",
        new: str | None = None,
    ) -> FileWrite:
        """Edit a file at a Match anchor or by a unique string."""
        path = target.path if isinstance(target, Match) else target
        if self._is_blocked_path(path):
            raise self._missing_path_error()
        return await super().replace(target, old_or_new, new)

    async def write_file(self, path: str, content: str) -> FileWrite:
        """Create or overwrite a file."""
        if self._is_blocked_path(path):
            raise self._missing_path_error()
        return await super().write_file(path, content)


# Reuse Nooa's operational contract so prompt documentation stays current with the
# inherited interface. These assignments intentionally replace the maintainer-facing
# implementation docstrings above before agentdoc renders the class.
GuardedShellTools.__doc__ = f"{inspect.cleandoc(ShellTools.__doc__ or '')}\n\n{_COMMAND_REJECTION_NOTE}"
GuardedShellTools.run.__doc__ = f"{inspect.cleandoc(ShellTools.run.__doc__ or '')}\n\n{_COMMAND_REJECTION_NOTE}"
GuardedShellTools.run_stream.__doc__ = ShellTools.run_stream.__doc__
GuardedShellTools.read.__doc__ = ShellTools.read.__doc__
GuardedShellTools.replace.__doc__ = ShellTools.replace.__doc__
GuardedShellTools.write_file.__doc__ = ShellTools.write_file.__doc__
