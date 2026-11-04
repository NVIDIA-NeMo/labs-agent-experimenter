# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data-access backend abstractions for the Experimenter.

One :class:`ExperimenterBackend` is built per run and shared through
:class:`ExperimenterDeps`. The backend interface covers local run and candidate
records, agent-code materialization, evaluator context, and terminal results.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import uuid
from abc import ABC, abstractmethod
from pathlib import Path

from experimenter.entities import (
    Candidate,
    EvaluationResult,
    ExperimentRun,
)
from experimenter.experimenter.components.repository import (
    AgentSource,
    _redact_url,
    clone_agent_repo,
    looks_like_git,
    split_agent_source_uri,
    split_git_ref,
)
from experimenter.experimenter.result import ExperimenterResult

logger = logging.getLogger(__name__)
_AGENT_COPY_EXCLUDE_NAMES = {
    "__pycache__",
    ".git",
    ".claude",
    ".uv",
    ".venv",
    "artifacts",
    "dataset",
    "eval-and-optimize",
    "scratch",
}


def _ignore_agent_copy(directory: str, contents: list[str]) -> set[str]:
    del directory
    return {name for name in contents if name in _AGENT_COPY_EXCLUDE_NAMES}


class ExperimenterBackend(ABC):
    """Pluggable data-access interface for the Experimenter."""

    def __init__(
        self,
        path: Path | None = None,
    ) -> None:
        self.path = path

    # -- ExperimentRun CRUD --------------------------------------------------

    @abstractmethod
    async def create_run(self, *, run: ExperimentRun) -> ExperimentRun:
        """Persist a new ExperimentRun and return it with its durable id."""
        ...

    @abstractmethod
    async def update_run(self, *, run: ExperimentRun) -> ExperimentRun:
        """Persist changes to an existing ExperimentRun."""
        ...

    # -- Candidate CRUD ------------------------------------------------------

    @abstractmethod
    async def create_candidate(self, *, run_id: str, candidate: Candidate) -> Candidate:
        """Persist a new Candidate in *run_id* and return it with its run-scoped identity."""
        ...

    @abstractmethod
    async def update_candidate(self, *, run_id: str, candidate: Candidate) -> Candidate:
        """Persist changes to an existing Candidate in *run_id*."""
        ...

    @abstractmethod
    async def get_candidate(self, *, run_id: str, candidate_label: str) -> Candidate:
        """Fetch a single Candidate by its run-scoped label."""
        ...

    @abstractmethod
    async def list_candidates(self, *, run_id: str, include_discarded: bool = False) -> list[Candidate]:
        """Return the Candidates belonging to an ExperimentRun.

        Discarded candidates are excluded unless asked for: a rolled-back candidate is
        still on disk, and a consumer that got one back would evaluate or rank
        work the run has already abandoned.
        """
        ...

    # -- Result persistence --------------------------------------------------

    @abstractmethod
    async def persist_result(self, *, result: ExperimenterResult) -> None:
        """Persist the terminal result for an Experimenter run.

        The result identifies the run and carries the terminal summary,
        completed round count, and optional winning Candidate.
        """
        ...

    @abstractmethod
    async def persist_evaluation(
        self,
        *,
        result: EvaluationResult,
        candidate: Candidate,
        split: str,
    ) -> None:
        """Persist traces and metrics for a completed evaluation.

        Keep local trace references and their evaluator context available to analysis.
        """
        ...

    # -- Agent code access ---------------------------------------------------

    @abstractmethod
    async def get_agent_code(
        self, *, agent: str | Path, dest: Path, clone_depth: int | None = None
    ) -> AgentSource | None:
        """Materialize the agent's code files into *dest*.

        Returns the git :class:`AgentSource` provenance when *agent* is a git
        ``url@ref[#agent_path]``; returns ``None`` for a local path or non-git source. *clone_depth* optionally
        makes a shallow clone.
        """
        ...

    async def _clone_git_agent(self, agent: str, dest: Path, *, clone_depth: int | None = None) -> AgentSource:
        """Clone a git ``url@ref`` agent into *dest*, surfacing failures as ``ValueError``.

        Shared by every backend: git-sourced agents fetch identically regardless of
        backend. Safe :class:`AgentCloneError` details pass through; a legacy raw
        ``CalledProcessError`` is replaced so both reach the CLI's clean error path.
        """
        try:
            return await asyncio.to_thread(clone_agent_repo, agent, dest, clone_depth=clone_depth)
        except subprocess.CalledProcessError:
            remote, _ = split_git_ref(split_agent_source_uri(agent)[0])
            raise ValueError(f"failed to fetch --agent {_redact_url(remote)!r}") from None

    # -- Agent reads ---------------------------------------------------------

    @abstractmethod
    async def get_ethos(self, *, ethos: str, dest: Path) -> Path:
        """Materialize the Ethos URI into *dest* and return *dest*."""
        ...


def load_candidate(path: Path) -> Candidate:
    """Deserialize one stored candidate record into a :class:`Candidate`.

    Read-only callers use this without constructing a backend.
    """
    candidate = Candidate.model_validate_json(path.read_text(encoding="utf-8"))
    if path.stem != candidate.label:
        raise ValueError(f"Candidate filename and label must match: {path}")
    return candidate


def _atomic_write(path: Path, text: str) -> None:
    """Write *text* to *path* so a reader never sees a partial file.

    ``os.replace`` is atomic within a filesystem, so a crash leaves either the previous
    contents or the new ones — never a truncated file.
    """
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _atomic_create(path: Path, text: str) -> None:
    """Publish a complete record only if its path is still unclaimed."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(text, encoding="utf-8")
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_winner(run_dir: Path) -> Candidate:
    """The winning Candidate of a finished run, read from its stored record.

    Here so consumers do not rebuild the run layout themselves. ``run.json`` names the
    winner by its run-scoped **label** — 'agent-3', the form every artifact path and
    candidate record in the run is built from. The winner's location then comes from
    its own artifact reference, which stays true even if candidates move off local disk.

    Args:
        run_dir: The run's directory — the one holding ``run.json`` and ``candidates/``.

    Raises:
        FileNotFoundError: if the run or the record it names is missing.
        ValueError: if the run completed without selecting a winner.
    """
    document = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    winner_label = document.get("winner_agent")
    if not isinstance(winner_label, str) or not winner_label:
        raise ValueError(f"Run at {run_dir} completed without a selected winner")
    if re.fullmatch(r"agent-[0-9]+", winner_label) is None:
        raise ValueError(f"Run at {run_dir} has an invalid winner candidate handle {winner_label!r}")
    return load_candidate(run_dir / "candidates" / f"{winner_label}.json")


class LocalExperimenterBackend(ExperimenterBackend):
    """Persist entities under the optimizer's working directory (offline mode).

    Entity CRUD and result persistence land in local files under the same
    ``eval-and-optimize/`` tree that AAD created::

        {path}/
          eval-and-optimize/
            run.json              ← ExperimentRun state
            candidates/
              agent-N.json        ← Candidate metadata and measurements
              ...
            agents/
              agent-0/            ← the candidates' artifacts
              agent-1/
              ...
            analysis/
              round-0.md
              round-0-goal.json
              ...
            results/
            OPTIMIZATION.md       ← final report (same as AAD)

    Trace and dataset references are local paths. Agent source may also be a git URL.
    """

    def __init__(
        self,
        *,
        path: Path,
    ) -> None:
        super().__init__(path)
        self.path = path
        self._eo = path / "eval-and-optimize"

    # -- Agent code access ---------------------------------------------------

    async def get_agent_code(
        self, *, agent: str | Path, dest: Path, clone_depth: int | None = None
    ) -> AgentSource | None:
        # Git source: clone and return provenance.
        if looks_like_git(str(agent)):
            return await self._clone_git_agent(str(agent), dest, clone_depth=clone_depth)
        # Local path: copy the agent into dest, replacing it (mirror clone_agent_repo)
        # so files removed from the local agent don't linger and get optimized
        # as stale code.
        src = Path(agent)
        if not src.exists():
            raise FileNotFoundError(f"Local agent path not found: {src}")
        if dest.resolve() != src.resolve():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest, ignore=_ignore_agent_copy)
        return None

    # -- Agent reads ---------------------------------------------------------

    async def get_ethos(self, *, ethos: str, dest: Path) -> Path:
        src = Path(ethos)
        if not src.is_file():
            raise FileNotFoundError(f"Ethos not found: {src}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        return dest

    # ------------------------------------------------------------------
    # ExperimentRun CRUD  (eval-and-optimize/run.json)
    # ------------------------------------------------------------------

    async def create_run(self, *, run: ExperimentRun) -> ExperimentRun:
        if (self._eo / "run.json").exists():
            raise FileExistsError(f"Run record already exists: {self._eo / 'run.json'}")
        self._eo.mkdir(parents=True, exist_ok=True)
        _atomic_create(self._eo / "run.json", run.model_dump_json(indent=2))
        return run

    async def update_run(self, *, run: ExperimentRun) -> ExperimentRun:
        # Written through a temp file and renamed, because this is rewritten on every
        # progress report and it is the only record of which run owns the candidates on
        # disk. A plain write_text truncates first, so killing the process mid-round leaves
        # a half-written file that resume cannot parse.
        path = self._eo / "run.json"
        stored = ExperimentRun.model_validate_json(path.read_text(encoding="utf-8"))
        if stored.id != run.id:
            raise ValueError(f"Run record belongs to {stored.id!r}, not {run.id!r}")
        _atomic_write(path, run.model_dump_json(indent=2))
        return run

    # ------------------------------------------------------------------
    # Candidate CRUD  (eval-and-optimize/candidates/{agent-N}.json)
    #
    # Metadata lives in a store the runner owns, keyed by the candidate's run-scoped
    # label — never inside the artifact it describes. Listing therefore reads the
    # store rather than walking a directory layout, so a strategy that does not
    # produce one directory per candidate can still store, list and resume.
    # ------------------------------------------------------------------

    def _candidate_path(self, candidate_label: str) -> Path:
        """Where *candidate_label*'s record lives, refusing non-handle path input.

        The label is interpolated into a path, so one containing a separator escapes the
        candidates directory: ``../run`` lands on ``eval-and-optimize/run.json`` and a
        candidate write would overwrite the run. Candidate labels are immutable ``agent-N``
        handles, so the validation belongs at this storage boundary as well as at the
        context that reserves artifact directories.
        """
        if not candidate_label:
            raise ValueError("Candidate label is required")
        if candidate_label != Path(candidate_label).name or re.fullmatch(r"agent-[0-9]+", candidate_label) is None:
            raise ValueError(f"Candidate label must be an agent-N path component, got {candidate_label!r}")
        return self._eo / "candidates" / f"{candidate_label}.json"

    @staticmethod
    def _validate_candidate_identity(*, run_id: str, candidate: Candidate) -> None:
        if candidate.run_id != run_id:
            raise ValueError(f"Candidate belongs to run {candidate.run_id!r}, not requested run {run_id!r}")

    @staticmethod
    def _validate_candidate_update(stored: Candidate, candidate: Candidate) -> None:
        for name, field in Candidate.model_fields.items():
            if field.frozen and getattr(candidate, name) != getattr(stored, name):
                raise ValueError(f"Candidate {candidate.label!r} cannot replace immutable field {name!r}")
        for channel, previous in stored.rewards.items():
            incoming = candidate.rewards.get(channel)
            if previous.trials and (incoming is None or not incoming.trials):
                raise ValueError(f"Candidate {candidate.label!r} cannot discard stored trial evidence for {channel!r}")
        if stored.trajectory_detail is not None and candidate.trajectory_detail is None:
            raise ValueError(f"Candidate {candidate.label!r} cannot discard stored trajectory evidence")

    def _write_candidate(self, candidate: Candidate, *, create: bool) -> None:
        path = self._candidate_path(candidate.label)
        # Atomic for the same reason as run.json: this runs on every record_reward, and a
        # truncated candidates/<label>.json makes list_candidates raise, which leaves the whole
        # run unresumable rather than losing one record.
        payload = candidate.model_dump_json(indent=2)
        if not create:
            if not path.is_file():
                raise FileNotFoundError(f"Candidate record does not exist: {candidate.label!r}")
            stored = load_candidate(path)
            self._validate_candidate_identity(run_id=candidate.run_id, candidate=stored)
            self._validate_candidate_update(stored, candidate)
            _atomic_write(path, payload)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            _atomic_create(path, payload)
        except FileExistsError as exc:
            raise ValueError(f"Candidate {candidate.label!r} already exists in this run") from exc

    async def create_candidate(self, *, run_id: str, candidate: Candidate) -> Candidate:
        self._validate_candidate_identity(run_id=run_id, candidate=candidate)
        self._write_candidate(candidate, create=True)
        return candidate

    async def update_candidate(self, *, run_id: str, candidate: Candidate) -> Candidate:
        self._validate_candidate_identity(run_id=run_id, candidate=candidate)
        self._write_candidate(candidate, create=False)
        return candidate

    async def get_candidate(self, *, run_id: str, candidate_label: str) -> Candidate:
        candidate = load_candidate(self._candidate_path(candidate_label))
        self._validate_candidate_identity(run_id=run_id, candidate=candidate)
        return candidate

    async def list_candidates(self, *, run_id: str, include_discarded: bool = False) -> list[Candidate]:
        store = self._eo / "candidates"
        if not store.is_dir():
            return []
        candidates = [load_candidate(path) for path in sorted(store.glob("*.json"))]
        for candidate in candidates:
            self._validate_candidate_identity(run_id=run_id, candidate=candidate)
        live = (c for c in candidates if include_discarded or not c.discarded)
        return sorted(live, key=lambda c: (c.generation, c.label))

    # ------------------------------------------------------------------
    # Result persistence  (eval-and-optimize/OPTIMIZATION.md)
    # ------------------------------------------------------------------

    async def persist_evaluation(self, *, result: EvaluationResult, candidate: Candidate, split: str) -> None:
        """Keep evaluator trace artifacts local; rewards persist with the candidate."""
        for trial in result.trials:
            if trial.trace is None:
                continue
            trial.trace = trial.trace.model_copy(
                update={
                    "metadata": {
                        **trial.trace.metadata,
                        "evaluation_contexts": [
                            {
                                "name": name,
                                "value": float(metric.value),
                                "test_id": trial.task_id,
                            }
                            for name, metric in trial.metrics.items()
                        ],
                    }
                }
            )

    async def persist_result(self, *, result: ExperimenterResult) -> None:
        report_path = self._eo / "OPTIMIZATION.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        # The optimizer's report writer creates the full document before this call.
        # Use the compact result summary only as a fallback when no report was produced.
        if not report_path.exists() or not report_path.read_text().strip():
            report_path.write_text(result.summary)


def make_experimenter_backend(
    *,
    experiments_output: str,
) -> ExperimenterBackend:
    """Build the Experimenter backend.

    Run and candidate records are written under *experiments_output* using the
    ``eval-and-optimize/`` tree layout. Evaluator context stays with local trace references.

    Args:
        experiments_output(str): Local output directory.
    Returns:
        ExperimenterBackend: The experimenter backend.
    """
    return LocalExperimenterBackend(path=Path(experiments_output))
