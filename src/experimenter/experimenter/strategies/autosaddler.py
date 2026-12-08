# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AutoSaddler as an Experimenter optimization strategy.

The optimization loop is deliberately not reimplemented here. This module adapts the
Experimenter strategy seam to the pinned upstream ``autosaddler.v1.optimize`` entry
point, so candidate ordering, train gates, validation, Pareto tracking, budgets, and
checkpoint semantics remain owned by AutoSaddler.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any, ClassVar, Literal
from uuid import uuid4

import git
import tomlkit
from autosaddler.v1 import optimize
from autosaddler.v1.adapters.meta_are_adapter.meta_are_adapter import WorktreePool
from autosaddler.v1.adapters.meta_are_adapter.optimize import _build_autosaddler_proposer
from autosaddler.v1.core.adapter import EvaluationBatch
from autosaddler.v1.core.callbacks import (
    CandidateAcceptedEvent,
    CandidateRejectedEvent,
    CompositeCallback,
    IterationEndEvent,
)
from autosaddler.v1.core.state import GEPAState
from autosaddler.v1.proposer.autosaddler.proposer import AutoSaddlerProposer
from autosaddler.v1.sdk_session import SdkConfig
from codex_cli_bin import bundled_codex_path
from pydantic import BaseModel, ConfigDict, Field, model_validator

from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import (
    Candidate,
    EvaluationResult,
    Proposal,
    RewardRecord,
    TokenObservation,
    TrialResult,
    local_path_from_uri,
)
from experimenter.experimenter.roles import Strategy
from experimenter.experimenter.seam import StrategyContext

_WORKTREE_KEY = "__autosaddler_worktree__"
_AUTOSADDLER_DIR = "autosaddler"
_PROPOSER_CHECKPOINT_KEY = "_experimenter_autosaddler_proposer"


def autosaddler_session_usage(run_dir: Path, default_model: str | None = None) -> list[TokenObservation]:
    """Normalize saved AutoSaddler SDK sessions, including historical runs."""
    return [
        record
        for path in sorted((run_dir / "cycles").glob("*/*.json"))
        if (record := autosaddler_session_record(path, run_dir, default_model)) is not None
    ]


def autosaddler_session_record(path: Path, run_dir: Path, default_model: str | None = None) -> TokenObservation | None:
    """Normalize one completed AutoSaddler SDK session."""

    def total(entries: list[dict], *keys: str) -> int | None:
        values = [next((entry[key] for key in keys if key in entry), None) for entry in entries]
        if not values or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
            return None
        return sum(values)

    try:
        session = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        return None
    if not isinstance(session, dict) or "session_type" not in session:
        return None
    usage = session.get("usage")
    entries = usage if isinstance(usage, list) and all(isinstance(item, dict) for item in usage) else []
    input_tokens = total(entries, "input_tokens", "promptTokens", "prompt_tokens")
    cache_tokens = total(entries, "cached_input_tokens", "cache_read_input_tokens", "cache_read_tokens")
    if (
        input_tokens is not None
        and not any("cached_input_tokens" in entry for entry in entries)
        and any("cache_read_input_tokens" in entry or "cache_creation_input_tokens" in entry for entry in entries)
    ):
        cache_read = total([{"tokens": entry.get("cache_read_input_tokens", 0)} for entry in entries], "tokens")
        cache_creation = total([{"tokens": entry.get("cache_creation_input_tokens", 0)} for entry in entries], "tokens")
        input_tokens = (
            input_tokens + cache_read + cache_creation
            if cache_read is not None and cache_creation is not None
            else None
        )
    return TokenObservation(
        id=f"autosaddler:{path.relative_to(run_dir).as_posix()}",
        model=str(session.get("model") or default_model or "Unknown model"),
        input_tokens=input_tokens,
        cache_tokens=cache_tokens,
        output_tokens=total(entries, "output_tokens", "completionTokens", "completion_tokens"),
        reasoning_tokens=total(entries, "reasoning_output_tokens"),
        source="AutoSaddler session",
    )


def _with_autosaddler_project_instructions(worktree_path: Path, prompt: str) -> str:
    """Prepend the project instructions installed by AutoSaddler's proposer.

    Reference: https://github.com/microsoft/AutoSaddler/blob/30e20ce004486c58e7ee97c66182a8d0d41ec90e/src/autosaddler/v1/proposer/autosaddler/prompt_builder.py#L388-L414
    """
    instructions_path = worktree_path / "CLAUDE.md"
    if not instructions_path.is_file():
        raise RuntimeError(f"AutoSaddler project instructions not found: {instructions_path}")
    instructions = instructions_path.read_text(encoding="utf-8").strip()
    return f"{instructions}\n\n{prompt}"


@contextmanager
def _stage_codex_framework_skills(worktree_path: Path, framework_skills_dirs: Sequence[Path]) -> Iterator[None]:
    """Expose configured framework skills through Codex's native project-skill discovery.

    AutoSaddler worktrees are candidate source trees, so optimizer-only guidance must
    not become part of a proposed patch. Copy each skill immediately before ``codex
    exec`` starts and remove only those copies when that session ends. Existing
    project skills remain untouched, and a name collision fails instead of silently
    replacing candidate-owned instructions.
    """
    if not framework_skills_dirs:
        yield
        return

    agents_dir = worktree_path / ".agents"
    skills_dir = agents_dir / "skills"
    staged: list[Path] = []
    try:
        for source in framework_skills_dirs:
            resolved_source = source.resolve()
            skill_file = resolved_source / "SKILL.md"
            if not skill_file.is_file():
                raise FileNotFoundError(f"Codex framework skill is missing SKILL.md: {resolved_source}")
            destination = skills_dir / resolved_source.name
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(
                    f"Codex framework skill conflicts with a project skill named {resolved_source.name!r}: "
                    f"{destination}"
                )
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(resolved_source, destination)
            staged.append(destination)
        yield
    finally:
        for destination in reversed(staged):
            shutil.rmtree(destination, ignore_errors=True)
        if skills_dir.is_dir() and not any(skills_dir.iterdir()):
            skills_dir.rmdir()
        if agents_dir.is_dir() and not any(agents_dir.iterdir()):
            agents_dir.rmdir()


def _attach_codex_backend(
    proposer: Any,
    adapter: "ExperimenterAutoSaddlerAdapter",
    executable: str,
    model_name: str,
    reasoning_effort: str,
    framework_skills_dirs: Sequence[Path],
) -> None:
    async def run(
        proposer_instance: Any,
        worktree_path: Path,
        prompt: str,
        model: str,
        timeout: float,
        extra_env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        del proposer_instance, model
        environment = dict(os.environ)
        environment.update(extra_env or {})
        command = [
            str(bundled_codex_path()) if executable == "codex" else executable,
            "exec",
            "--model",
            model_name,
            "--config",
            f'model_reasoning_effort="{reasoning_effort}"',
        ]
        if environment.get("EXPERIMENTER_OPEN_SHELL_RUNTIME") == "1":
            # OpenShell already enforces filesystem and network isolation. Codex's
            # nested bubblewrap sandbox cannot create namespaces inside it, just
            # as in the coding-agent control runner.
            command.append("--dangerously-bypass-approvals-and-sandbox")
        else:
            command.extend(("--sandbox", "workspace-write"))
        command.extend(("--cd", str(worktree_path)))
        for evidence_dir in adapter.optimizer_evidence_dirs:
            command.extend(("--add-dir", str(evidence_dir)))
        command.extend(("--ephemeral", "--json", "-"))
        inference_base = environment.get("EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL")
        if inference_base:
            codex_home = adapter._session_root / "codex-home"
            codex_home.mkdir(parents=True, exist_ok=True)
            document = tomlkit.document()
            document["model"] = model_name
            document["model_provider"] = "nvidia"
            document["model_reasoning_effort"] = reasoning_effort
            provider = tomlkit.table()
            provider["name"] = "NVIDIA Inference API"
            provider["base_url"] = inference_base.rstrip("/")
            provider["env_key"] = "INFERENCE_API_KEY"
            provider["wire_api"] = "responses"
            providers = tomlkit.table()
            providers["nvidia"] = provider
            document["model_providers"] = providers
            (codex_home / "config.toml").write_text(tomlkit.dumps(document), encoding="utf-8")
            environment["CODEX_HOME"] = str(codex_home)
        elif environment.get("EXPERIMENTER_OPEN_SHELL_RUNTIME") == "1":
            raise RuntimeError("AutoSaddler Codex is missing its OpenShell inference provider URL")
        with _stage_codex_framework_skills(worktree_path, framework_skills_dirs):
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=environment,
            )
            try:
                session_prompt = _with_autosaddler_project_instructions(worktree_path, prompt)
                stdout, stderr = await asyncio.wait_for(process.communicate(session_prompt.encode()), timeout=timeout)
            except TimeoutError:
                process.kill()
                await process.wait()
                return {
                    "raw_response": f"Codex session timed out after {timeout:.0f}s",
                    "tool_calls": [],
                    "turns": 0,
                    "usage": None,
                }
        if process.returncode != 0:
            error = stderr.decode(errors="replace")
            raise RuntimeError(f"Codex optimizer exited with {process.returncode}: {error[-4000:]}")
        return _parse_codex_events(stdout.decode(errors="replace"))

    proposer._async_sdk_session = MethodType(run, proposer)


def _parse_codex_events(output: str) -> dict[str, Any]:
    response = ""
    turns = 0
    tool_calls: list[dict[str, Any]] = []
    usage: list[dict[str, Any]] = []
    for raw_line in output.splitlines():
        try:
            event = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        event_type = event.get("type", "")
        item = event.get("item") or {}
        item_type = item.get("type", "")
        if item_type == "command_execution" and "No permissions to create a new namespace" in item.get(
            "aggregated_output", ""
        ):
            raise RuntimeError("Codex optimizer sandbox cannot create a namespace; no usable patch was produced")
        if event_type == "item.completed" and item_type == "agent_message":
            response = item.get("text", response)
            turns += 1
        elif event_type == "item.completed" and item_type in {
            "command_execution",
            "file_change",
            "mcp_tool_call",
        }:
            tool_calls.append({"tool": item_type, "arguments": item})
        elif event_type == "turn.completed" and event.get("usage"):
            usage_entry = dict(event["usage"])
            if "cache_read_input_tokens" not in usage_entry and "cached_input_tokens" in usage_entry:
                usage_entry["cache_read_input_tokens"] = usage_entry["cached_input_tokens"]
            usage.append(usage_entry)
    return {
        "raw_response": response,
        "tool_calls": tool_calls,
        "turns": turns,
        "usage": usage or None,
    }


class AutoSaddlerStrategyConfig(BaseModel):
    """Settings passed to the pinned AutoSaddler v1 engine and proposer.

    Reference: https://github.com/microsoft/AutoSaddler/blob/30e20ce004486c58e7ee97c66182a8d0d41ec90e/configs/v1/meta_are.yaml
    """

    model_config = ConfigDict(extra="forbid")

    max_metric_calls: int | None = Field(default=3_000, gt=0)
    max_candidate: int | None = Field(
        default=200, ge=0, description="Successfully built candidates, excluding the baseline and failed builds."
    )
    frontier_type: Literal["instance", "objective"] = "instance"
    perfect_score: float = 1.0
    seed: int = 42
    display_progress_bar: bool = True
    train_minibatch_size: int = Field(default=3, gt=0)
    capability_phase_iterations: int = Field(default=0, ge=0)
    capability_phase_epochs: int = Field(default=1, gt=0)
    skip_session0: bool = False
    diagnosis_patch_timeout: float = Field(default=18_000.0, gt=0)
    reflection_timeout: float = Field(default=3_600.0, gt=0)
    candidate_selection_timeout: float = Field(default=1_800.0, gt=0)
    sdk_backend: Literal["claude", "copilot", "codex"] = "claude"
    sdk_executable: str = "codex"
    sdk_model: str | None = None
    sdk_effort: str | None = "max"
    sdk_allowed_tools: list[str] | None = None
    activate_command: str = ""
    import_check_statement: str = "pass"

    @model_validator(mode="after")
    def require_budget(self) -> AutoSaddlerStrategyConfig:
        if self.max_metric_calls is None and self.max_candidate is None:
            raise ValueError("AutoSaddler requires max_metric_calls or max_candidate")
        if self.sdk_backend == "codex" and not self.sdk_model:
            raise ValueError("AutoSaddler requires sdk_model when sdk_backend is codex")
        return self


@dataclass(frozen=True, slots=True)
class AutoSaddlerDataInst:
    """One Experimenter task passed through AutoSaddler without interpretation.

    Reference: https://github.com/microsoft/AutoSaddler/blob/30e20ce004486c58e7ee97c66182a8d0d41ec90e/src/autosaddler/v1/adapters/meta_are_adapter/meta_are_adapter.py#L46-L49
    """

    task_id: str
    split: Literal["train", "validation"]


class ExperimenterAutoSaddlerAdapter:
    """Map AutoSaddler's synchronous adapter protocol onto one async Experimenter run.

    Reference: https://github.com/microsoft/AutoSaddler/blob/30e20ce004486c58e7ee97c66182a8d0d41ec90e/src/autosaddler/v1/adapters/meta_are_adapter/meta_are_adapter.py#L297-L581
    """

    propose_new_texts = None

    def __init__(
        self,
        *,
        ctx: StrategyContext,
        event_loop: asyncio.AbstractEventLoop,
        run_dir: Path,
        seed_repo: Path,
        config: AutoSaddlerStrategyConfig,
    ) -> None:
        self._ctx = ctx
        self._event_loop = event_loop
        self._session_root = run_dir
        self._repo_path = seed_repo
        self._worktree_dir = run_dir / "worktrees"
        base_commit = git.Repo(seed_repo).head.commit.hexsha
        self._worktree_pool = WorktreePool(
            repo_path=seed_repo,
            worktree_dir=self._worktree_dir,
            base_branch=base_commit,
            session_id=run_dir.name,
        )
        self.cfg = SimpleNamespace(
            base_branch=base_commit,
            activate_command=config.activate_command,
            import_check_statement=config.import_check_statement,
        )
        self.last_cycle_dir: Path | None = None
        self._evaluation_count = 0
        self._phase = "init"
        self._iteration = 0
        self._forced_phase: str | None = None
        self._evaluations: dict[tuple[str, str, tuple[str, ...]], EvaluationResult] = {}
        self._optimizer_evidence_dirs: list[Path] = []
        self._remote_candidate_labels = {seed_repo.resolve(): "agent-0"}
        self._next_remote_candidate_index = 1

    @property
    def optimizer_evidence_dirs(self) -> tuple[Path, ...]:
        return tuple(self._optimizer_evidence_dirs)

    def set_eval_phase(self, phase: str, iteration: int | None = None) -> None:
        self._forced_phase = phase
        if iteration is not None:
            self._iteration = iteration

    def evaluate(
        self,
        batch: list[AutoSaddlerDataInst],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[dict[str, Any], dict[str, Any]]:
        future = asyncio.run_coroutine_threadsafe(
            self._evaluate(batch, candidate, capture_traces=capture_traces),
            self._event_loop,
        )
        return future.result()

    async def _evaluate(
        self,
        batch: list[AutoSaddlerDataInst],
        candidate: dict[str, str],
        *,
        capture_traces: bool,
    ) -> EvaluationBatch[dict[str, Any], dict[str, Any]]:
        if not batch:
            raise ValueError("AutoSaddler cannot evaluate an empty batch")
        splits = {item.split for item in batch}
        if len(splits) != 1:
            raise ValueError(f"AutoSaddler evaluation batch spans multiple splits: {sorted(splits)}")
        worktree = self._candidate_worktree(candidate)
        split = batch[0].split
        task_ids = [item.task_id for item in batch]
        cycle_dir = self._session_root / "cycles" / self._resolve_evaluation_id(capture_traces)
        jobs_dir = cycle_dir / "run" / "harbor-jobs"
        jobs_dir.mkdir(parents=True, exist_ok=False)
        (cycle_dir / "candidate.json").write_text(
            json.dumps(dict(candidate), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        dataset = self._ctx.datasets[split].subset(task_ids)
        options = self._ctx.outcome_evaluator.options.model_dump()
        options["jobs_dir"] = jobs_dir
        options["job_name"] = cycle_dir.name
        with self._evaluation_agent(worktree) as evaluation_agent:
            result = await self._ctx.outcome_evaluator.run(agent=evaluation_agent, dataset=dataset, options=options)
        evaluation_batch = self._to_batch(batch, result, capture_traces=capture_traces)
        self._write_normalized_output(cycle_dir, evaluation_batch)
        if capture_traces:
            self._optimizer_evidence_dirs.append(cycle_dir)
        self.last_cycle_dir = cycle_dir
        self._evaluations[(str(worktree), split, tuple(task_ids))] = result
        return evaluation_batch

    @contextmanager
    def _evaluation_agent(self, worktree: Path) -> Iterator[Path]:
        """Give remote Harbor a stable canonical label without renaming Git worktrees."""
        if self._ctx.outcome_evaluator.evaluator_type != "remote-harbor":
            yield worktree
            return

        resolved = worktree.resolve()
        label = self._remote_candidate_labels.get(resolved)
        if label is None:
            label = f"agent-{self._next_remote_candidate_index}"
            self._next_remote_candidate_index += 1
            self._remote_candidate_labels[resolved] = label

        staging_root = self._session_root / "remote-candidates" / uuid4().hex
        evaluation_agent = staging_root / label
        try:
            shutil.copytree(worktree, evaluation_agent, ignore=shutil.ignore_patterns(".git"))
            yield evaluation_agent
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)

    def evaluation_for(
        self,
        candidate: dict[str, str],
        split: str,
        task_ids: Sequence[str],
    ) -> EvaluationResult | None:
        worktree = self._candidate_worktree(candidate)
        return self._evaluations.get((str(worktree), split, tuple(task_ids)))

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[dict[str, Any], dict[str, Any]],
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        del candidate
        records = [
            {
                "Inputs": {"task_id": output["task_id"]},
                "Generated Outputs": output,
                "Feedback": f"score={score}",
            }
            for output, score in zip(eval_batch.outputs, eval_batch.scores, strict=True)
        ]
        return {component: records for component in components_to_update}

    def _to_batch(
        self,
        batch: Sequence[AutoSaddlerDataInst],
        result: EvaluationResult,
        *,
        capture_traces: bool,
    ) -> EvaluationBatch[dict[str, Any], dict[str, Any]]:
        trials_by_task: dict[str, list[TrialResult]] = defaultdict(list)
        for trial in result.trials:
            trials_by_task[trial.task_id].append(trial)

        objective_names = [target.name for target in self._ctx.objective_metrics]
        primary_metric = objective_names[0]
        outputs: list[dict[str, Any]] = []
        scores: list[float] = []
        objective_scores: list[dict[str, float]] = []
        trajectories: list[dict[str, Any]] = []
        for item in batch:
            trials = trials_by_task[item.task_id]
            rationales = [rationale for trial in trials if (rationale := self._trial_rationale(trial))]
            outputs.append(
                {
                    "task_id": item.task_id,
                    "trials": [trial.model_dump(mode="json") for trial in trials],
                    "trial_dirs": self._trial_directories(trials),
                    "rationale": "\n\n".join(rationales) or None,
                    "has_exception": any(trial.status != "completed" or trial.error is not None for trial in trials),
                }
            )
            metrics = self._task_metrics(trials, objective_names)
            scores.append(metrics.get(primary_metric, 0.0))
            objective_scores.append(metrics)
            if capture_traces:
                trajectories.append(
                    {
                        "task_id": item.task_id,
                        "traces": [
                            trial.trace.model_dump(mode="json") if trial.trace is not None else None for trial in trials
                        ],
                    }
                )
        return EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories if capture_traces else None,
            objective_scores=objective_scores,
        )

    @staticmethod
    def _task_metrics(trials: Sequence[TrialResult], names: Sequence[str]) -> dict[str, float]:
        completed = [trial for trial in trials if trial.status == "completed"]
        if not completed:
            return {name: 0.0 for name in names}

        expected_metrics = set(completed[0].metrics)
        for trial in completed[1:]:
            actual_metrics = set(trial.metrics)
            if actual_metrics != expected_metrics:
                missing = expected_metrics - actual_metrics
                extra = actual_metrics - expected_metrics
                raise ValueError(f"Inconsistent metrics across trials. Missing: {missing}, extra: {extra}")

        attempt_count = len(trials)
        return {
            name: sum(float(trial.metrics[name].value) for trial in completed) / attempt_count
            if name in expected_metrics
            else 0.0
            for name in names
        }

    @staticmethod
    def _trial_directories(trials: Sequence[TrialResult]) -> list[str]:
        directories: list[str] = []
        for trial in trials:
            reference = trial.resources.get("trial_dir")
            if reference is not None:
                directories.append(str(local_path_from_uri(reference.uri, context="Harbor trial directory")))
        return directories

    @staticmethod
    def _trial_rationale(trial: TrialResult) -> str | None:
        """Return the benchmark-authored rationale expected by AutoSaddler v1.

        Reference: https://github.com/microsoft/AutoSaddler/blob/30e20ce004486c58e7ee97c66182a8d0d41ec90e/src/autosaddler/v1/proposer/autosaddler/evaluator.py#L99-L159
        """
        for container in (trial.metadata, trial.outputs):
            rationale = container.get("rationale")
            if isinstance(rationale, str) and rationale.strip():
                return rationale.strip()

        trial_directory = trial.resources.get("trial_dir")
        if trial_directory is not None:
            trial_path = local_path_from_uri(trial_directory.uri, context="Harbor trial directory")
            verifier_path = trial_path / "verifier" / "gaia2_cli_result.json"
            if verifier_path.is_file():
                try:
                    verifier_result = json.loads(verifier_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    verifier_result = None
                if isinstance(verifier_result, dict):
                    rationale = ExperimenterAutoSaddlerAdapter._gaia2_validation_rationale(verifier_result)
                    if rationale:
                        return rationale

        if trial.error:
            message = trial.error.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()
            return json.dumps(trial.error, sort_keys=True)
        return None

    @staticmethod
    def _gaia2_validation_rationale(verifier_result: Mapping[str, Any]) -> str | None:
        """Normalize Harbor's GAIA2 verifier evidence to Meta-ARE's rationale field.

        Reference: https://github.com/microsoft/AutoSaddler/blob/30e20ce004486c58e7ee97c66182a8d0d41ec90e/tests/v2/plugins/meta_are/fixtures/baseline_failed/output.jsonl#L1
        """
        for key in ("rationale", "validation_rationale", "judge_reason", "error"):
            value = verifier_result.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        result_type = verifier_result.get("result_type")
        if result_type == "no_answer":
            return "Failure: Agent produced no answer."
        if result_type == "tool_call_count_mismatch":
            details = verifier_result.get("count_details")
            if isinstance(details, dict):
                oracle = details.get("oracle_counter")
                agent = details.get("agent_counter")
                if isinstance(oracle, dict) and isinstance(agent, dict):
                    mismatches = [
                        f"- Tool '{tool}': Agent count {agent.get(tool, 0)}, Oracle count {oracle.get(tool, 0)}"
                        for tool in sorted(set(oracle) | set(agent))
                        if agent.get(tool, 0) != oracle.get(tool, 0)
                    ]
                    if mismatches:
                        return (
                            "Failure: \nAgent and oracle counters do not match for the following tools:\n"
                            + "\n".join(mismatches)
                        )

        unmatched = verifier_result.get("unmatched_details")
        if isinstance(unmatched, list):
            details = [str(item).strip() for item in unmatched if str(item).strip()]
            if details:
                return "Failure: \n" + "\n".join(details)
        return None

    def _resolve_evaluation_id(self, capture_traces: bool) -> str:
        self._evaluation_count += 1
        suffix = f"{self._evaluation_count:04d}_{uuid4().hex[:6]}"
        if self._forced_phase:
            phase, self._forced_phase = self._forced_phase, None
            return f"{phase}_{suffix}"
        if self._phase == "init":
            self._phase = "seed_validation"
            return f"seed_validation_{suffix}"
        if capture_traces:
            self._iteration += 1
            self._phase = "train_before"
            return f"iteration_{self._iteration:02d}_train_before_{suffix}"
        if self._phase == "train_before":
            self._phase = "train_after"
            return f"iteration_{self._iteration:02d}_train_after_{suffix}"
        self._phase = "validation"
        return f"iteration_{self._iteration:02d}_validation_{suffix}"

    @staticmethod
    def _write_normalized_output(
        cycle_dir: Path,
        evaluation: EvaluationBatch[dict[str, Any], dict[str, Any]],
    ) -> None:
        output_path = cycle_dir / "run" / "output.jsonl"
        with output_path.open("w", encoding="utf-8") as stream:
            for output, score in zip(evaluation.outputs, evaluation.scores, strict=True):
                status = "successful" if score >= 1.0 else ("partial" if score > 0.0 else "failed")
                trial_dirs = output["trial_dirs"]
                record = {
                    "scenario_id": output["task_id"],
                    "task_id": output["task_id"],
                    "score": score,
                    "status": status,
                    "metadata": {
                        "status": status,
                        "rationale": output["rationale"],
                        "has_exception": output["has_exception"],
                        "trial_dir": trial_dirs[0] if trial_dirs else None,
                        "trial_dirs": trial_dirs,
                        "trials": output["trials"],
                    },
                }
                stream.write(json.dumps(record, sort_keys=True) + "\n")

    @staticmethod
    def _candidate_worktree(candidate: Mapping[str, str]) -> Path:
        value = candidate.get(_WORKTREE_KEY)
        if not value:
            raise ValueError(f"AutoSaddler candidate is missing {_WORKTREE_KEY!r}")
        worktree = Path(value).resolve()
        if not worktree.is_dir():
            raise FileNotFoundError(f"AutoSaddler candidate worktree does not exist: {worktree}")
        return worktree


class _BuiltCandidateLimit(CompositeCallback):
    """Count completed builds, including candidates rejected by the training gate."""

    def __init__(self, limit: int, checkpoint: Path) -> None:
        super().__init__()
        self.limit = limit
        self.checkpoint = checkpoint
        if checkpoint.exists():
            self.count = int(checkpoint.read_text(encoding="utf-8"))
            if self.count < 0:
                raise ValueError("AutoSaddler built-candidate count cannot be negative")
        else:
            if (checkpoint.parent / "state.bin").exists():
                raise ValueError("AutoSaddler candidate-count checkpoint is missing; cannot safely resume the budget")
            self.count = 0
            self._save()

    def _save(self) -> None:
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.checkpoint.with_suffix(".tmp")
        temporary.write_text(f"{self.count}\n", encoding="utf-8")
        temporary.replace(self.checkpoint)

    def on_candidate_accepted(self, event: CandidateAcceptedEvent) -> None:
        self.count += 1
        self._save()

    def on_candidate_rejected(self, event: CandidateRejectedEvent) -> None:
        self.count += 1
        self._save()

    def __call__(self, gepa_state: GEPAState) -> bool:
        return self.count >= self.limit


class _CandidateCheckpoint(CompositeCallback):
    """Bridge AutoSaddler's synchronous iteration event to context persistence."""

    def __init__(
        self,
        strategy: AutosaddlerStrategy,
        ctx: StrategyContext,
        baseline: Candidate,
        adapter: ExperimenterAutoSaddlerAdapter,
        valset: Sequence[AutoSaddlerDataInst],
        event_loop: asyncio.AbstractEventLoop,
        candidate_budget: _BuiltCandidateLimit | None = None,
        proposer: AutoSaddlerProposer | None = None,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.ctx = ctx
        self.baseline = baseline
        self.adapter = adapter
        self.valset = valset
        self.event_loop = event_loop
        self.candidate_budget = candidate_budget
        self.proposer = proposer

    def on_iteration_end(self, event: IterationEndEvent) -> None:
        future = asyncio.run_coroutine_threadsafe(
            self._checkpoint(event["state"], accepted=event["proposal_accepted"]), self.event_loop
        )
        future.result()

    async def _checkpoint(self, state: Any, *, accepted: bool) -> None:
        if self.proposer is not None:
            setattr(
                state,
                _PROPOSER_CHECKPOINT_KEY,
                {
                    "version": 1,
                    "seed": self.strategy.settings.seed,
                    "minibatch_size": self.strategy.settings.train_minibatch_size,
                    "train_task_ids": [item.task_id for item in self.proposer.trainset],
                    "batch_sampler": deepcopy(self.proposer._batch_sampler),
                },
            )
        await self.ctx.record_usage(self.strategy._observed_usage())
        if accepted:
            snapshot = SimpleNamespace(
                candidates=list(state.program_candidates),
                parents=list(state.parent_program_for_candidate),
                val_aggregate_scores=list(state.program_full_scores_val_set),
            )
            await self.strategy._persist_result(self.ctx, self.baseline, self.adapter, snapshot, self.valset)
        candidates = await self.ctx.candidates()
        await self.ctx.report_progress(
            completed=self.candidate_budget.count if self.candidate_budget is not None else max(len(candidates) - 1, 0),
            total=self.candidate_budget.limit if self.candidate_budget is not None else None,
            unit="candidate",
            note="AutoSaddler search",
        )

    async def finish(self, result: Any) -> list[Candidate]:
        """Flush the last sessions and checkpoint the final candidate population."""
        await self.ctx.record_usage(self.strategy._observed_usage())
        candidates = await self.strategy._persist_result(self.ctx, self.baseline, self.adapter, result, self.valset)
        await self.ctx.report_progress(
            completed=self.candidate_budget.count if self.candidate_budget is not None else len(candidates),
            total=self.candidate_budget.limit if self.candidate_budget is not None else len(candidates),
            unit="candidate",
            note="AutoSaddler complete",
        )
        return candidates


class AutosaddlerStrategy(Strategy):
    """Run the pinned upstream AutoSaddler optimizer through Experimenter."""

    name = "autosaddler"
    config_type = EvolutionaryOptimizerConfig
    supports_resume: ClassVar[bool] = True

    def __init__(
        self,
        working_dir: Path,
        candidate_root: Path | None = None,
        config: EvolutionaryOptimizerConfig | None = None,
        framework_skills_dirs: list[Path] | None = None,
    ) -> None:
        self.working_dir = working_dir.resolve()
        self.candidate_root = (candidate_root or self.working_dir / "eval-and-optimize" / "agents").resolve()
        self.config = config or EvolutionaryOptimizerConfig(strategy="autosaddler")
        self.settings = AutoSaddlerStrategyConfig.model_validate(self.config.strategy_config)
        self.run_dir = self.working_dir / "eval-and-optimize" / _AUTOSADDLER_DIR
        self._framework_skills_dirs = [path.resolve() for path in framework_skills_dirs or []]

    def _observed_usage(self) -> list[TokenObservation]:
        return autosaddler_session_usage(self.run_dir, self.settings.sdk_model)

    async def run(self, ctx: StrategyContext) -> Candidate | None:
        evaluator_type = ctx.outcome_evaluator.evaluator_type
        if evaluator_type not in {"harbor-native", "remote-harbor"}:
            raise ValueError(
                "AutoSaddler requires a Harbor evaluator because its diagnosis "
                f"sessions consume Harbor job artifacts; got {evaluator_type!r}"
            )
        self._require_maximization(ctx)
        baseline, seed_repo = await self._prepare_seed(ctx)
        trainset = self._dataset(ctx, "train")
        valset = self._dataset(ctx, "validation")
        adapter = ExperimenterAutoSaddlerAdapter(
            ctx=ctx,
            event_loop=asyncio.get_running_loop(),
            run_dir=self.run_dir,
            seed_repo=seed_repo,
            config=self.settings,
        )
        proposer = self._build_proposer(adapter, trainset)
        budget = (
            _BuiltCandidateLimit(self.settings.max_candidate, self.run_dir / "built-candidate-count")
            if self.settings.max_candidate is not None
            else None
        )
        checkpoint = _CandidateCheckpoint(
            self,
            ctx,
            baseline,
            adapter,
            valset,
            asyncio.get_running_loop(),
            budget,
            proposer=proposer if isinstance(proposer, AutoSaddlerProposer) else None,
        )
        await ctx.report_progress(
            completed=budget.count if budget is not None else 0,
            total=self.settings.max_candidate,
            unit="candidate",
            note="AutoSaddler search",
        )
        try:
            result = await asyncio.to_thread(
                optimize,
                seed_candidate={_WORKTREE_KEY: str(seed_repo)},
                trainset=trainset,
                valset=valset,
                adapter=adapter,
                reflective_proposer_override=proposer,
                frontier_type=self.settings.frontier_type,
                perfect_score=self.settings.perfect_score,
                max_metric_calls=self.settings.max_metric_calls,
                stop_callbacks=[budget] if budget is not None else None,
                callbacks=[checkpoint, budget] if budget is not None else [checkpoint],
                seed=self.settings.seed,
                run_dir=str(self.run_dir),
                display_progress_bar=self.settings.display_progress_bar,
            )
        except Exception:
            await ctx.record_usage(self._observed_usage())
            raise
        candidates = await checkpoint.finish(result)
        self._write_report(result, candidates)
        return candidates[result.best_idx]

    def _build_proposer(
        self,
        adapter: ExperimenterAutoSaddlerAdapter,
        trainset: list[AutoSaddlerDataInst],
    ) -> Any:
        sdk_config = SdkConfig(
            backend=self.settings.sdk_backend,
            claude_base_url=os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
            claude_api_key=os.environ.get("ANTHROPIC_API_KEY", "") or "EMPTY",
            claude_model=self.settings.sdk_model if self.settings.sdk_backend == "claude" else None,
            claude_effort=self.settings.sdk_effort,
            claude_allowed_tools=self.settings.sdk_allowed_tools,
            copilot_model=self.settings.sdk_model if self.settings.sdk_backend == "copilot" else None,
            copilot_effort=self.settings.sdk_effort,
            copilot_allowed_tools=self.settings.sdk_allowed_tools,
        )
        adapter.cfg.sdk_config = sdk_config
        config = {
            "autosaddler": {
                "claude_agent_sdk_model": self.settings.sdk_model or "Claude Opus 4.6",
                "copilot_model": self.settings.sdk_model or "claude-opus-4.6",
                "diagnosis_patch_timeout": self.settings.diagnosis_patch_timeout,
                "reflection_timeout": self.settings.reflection_timeout,
                "candidate_selection_timeout": self.settings.candidate_selection_timeout,
                "train_minibatch_size": self.settings.train_minibatch_size,
                "capability_phase_iterations": self.settings.capability_phase_iterations,
                "capability_phase_epochs": self.settings.capability_phase_epochs,
                "skip_session0": self.settings.skip_session0,
            }
        }
        proposer = _build_autosaddler_proposer(
            cfg=config,
            opt_cfg={"seed": self.settings.seed},
            trainset=trainset,
            adapter=adapter,
            run_dir=str(self.run_dir),
            sdk_config=sdk_config,
        )
        if self.settings.sdk_backend == "codex":
            _attach_codex_backend(
                proposer,
                adapter,
                self.settings.sdk_executable,
                self.settings.sdk_model or "",
                self.settings.sdk_effort or "medium",
                self._framework_skills_dirs,
            )
        self._restore_proposer(proposer, trainset)
        return proposer

    def _restore_proposer(self, proposer: AutoSaddlerProposer, trainset: list[AutoSaddlerDataInst]) -> None:
        """Restore the committed sampler and next proposer iteration."""
        if not (self.run_dir / "state.bin").is_file():
            return
        state = GEPAState.load(str(self.run_dir))
        saved = getattr(state, _PROPOSER_CHECKPOINT_KEY, None)
        if saved is not None:
            expected = {
                "version": 1,
                "seed": self.settings.seed,
                "minibatch_size": self.settings.train_minibatch_size,
                "train_task_ids": [item.task_id for item in trainset],
            }
            if not isinstance(saved, dict) or any(saved.get(key) != value for key, value in expected.items()):
                raise ValueError("AutoSaddler proposer checkpoint does not match the training configuration")
            sampler = saved["batch_sampler"]
            if type(sampler) is not type(proposer._batch_sampler):
                raise ValueError("AutoSaddler proposer checkpoint has a different sampler type")
            proposer._batch_sampler = deepcopy(sampler)
        elif proposer._batch_sampler is not None:
            batches_per_epoch = (
                len(trainset) + self.settings.train_minibatch_size - 1
            ) // self.settings.train_minibatch_size
            if state.i >= batches_per_epoch:
                raise ValueError("Legacy AutoSaddler checkpoint lacks sampler state beyond its first training epoch")
            # The first epoch uses one seeded shuffle, so replaying its indices is exact.
            historical = copy(state)
            for iteration in range(state.i + 1):
                historical.i = iteration
                proposer._sample_mini_batch(historical)
        dag = proposer._ensure_dag(state)
        if max(node.iteration for node in dag.nodes.values()) > state.i + 1:
            raise ValueError("AutoSaddler DAG is ahead of its committed checkpoint; wait for an iteration boundary")
        proposer._meta_iteration = state.i + 1

    @staticmethod
    def _dataset(ctx: StrategyContext, split: Literal["train", "validation"]) -> list[AutoSaddlerDataInst]:
        dataset = ctx.datasets.get(split)
        if dataset is None:
            raise ValueError(f"AutoSaddler requires a {split!r} dataset")
        return [AutoSaddlerDataInst(task.id, split) for task in dataset.list_tasks()]

    @staticmethod
    def _require_maximization(ctx: StrategyContext) -> None:
        """Reject objectives that violate AutoSaddler v1's higher-is-better score contract.

        Reference: https://github.com/microsoft/AutoSaddler/blob/30e20ce004486c58e7ee97c66182a8d0d41ec90e/src/autosaddler/v1/core/adapter.py#L89
        """
        minimized = [target.name for target in ctx.objective_metrics if target.direction != "maximize"]
        if minimized:
            names = ", ".join(sorted(minimized))
            raise ValueError(f"AutoSaddler requires higher-is-better objective scores; minimized objectives: {names}")

    async def _prepare_seed(self, ctx: StrategyContext) -> tuple[Candidate, Path]:
        existing = await ctx.candidates()
        baseline = next((candidate for candidate in existing if candidate.ancestor is None), None)
        if baseline is None:
            proposal = Proposal(
                ancestor=None,
                description="AutoSaddler seed imported unchanged",
                kind="autosaddler-worktree",
                payload={},
            )
            fork = await ctx.fork(proposal)
            baseline = await ctx.commit_candidate(proposal=proposal, artifact=fork.workdir, generation=0)
        seed_repo = self.run_dir / "seed"
        if not seed_repo.exists():
            seed_repo.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(ctx.candidate_dir(baseline), seed_repo, ignore=shutil.ignore_patterns(".git"))
            repo = git.Repo.init(seed_repo)
            exclude_path = Path(repo.git_dir) / "info" / "exclude"
            exclude_path.write_text(
                exclude_path.read_text(encoding="utf-8") + "\n__pycache__/\n*.py[cod]\n",
                encoding="utf-8",
            )
            with repo.config_writer() as writer:
                writer.set_value("user", "name", "Experimenter")
                writer.set_value("user", "email", "experimenter@nvidia.com")
            repo.git.add("-A")
            repo.index.commit("AutoSaddler seed")
        return baseline, seed_repo

    async def _persist_result(
        self,
        ctx: StrategyContext,
        baseline: Candidate,
        adapter: ExperimenterAutoSaddlerAdapter,
        result: Any,
        valset: Sequence[AutoSaddlerDataInst],
    ) -> list[Candidate]:
        existing = await ctx.candidates()
        by_worktree = {
            str(candidate.generated_from.payload.get("autosaddler_worktree")): candidate
            for candidate in existing
            if candidate.generated_from.payload.get("autosaddler_worktree")
        }
        candidates: list[Candidate] = [baseline]
        validation_ids = [item.task_id for item in valset]
        for index, program in enumerate(result.candidates):
            worktree = str(ExperimenterAutoSaddlerAdapter._candidate_worktree(program))
            if index == 0:
                candidate = baseline
            elif worktree in by_worktree:
                candidate = by_worktree[worktree]
            else:
                parent_index = next((parent for parent in result.parents[index] if parent is not None), 0)
                parent = candidates[int(parent_index)]
                proposal = Proposal(
                    ancestor=parent.label,
                    description=f"AutoSaddler candidate {index}",
                    kind="autosaddler-worktree",
                    payload={"autosaddler_worktree": worktree, "autosaddler_index": index},
                )
                fork = await ctx.fork(proposal)
                self._replace_tree(Path(worktree), fork.workdir)
                candidate = await ctx.commit_candidate(proposal=proposal, artifact=fork.workdir, generation=index)
            evaluation = adapter.evaluation_for(program, "validation", validation_ids)
            if evaluation is not None and "validation" not in candidate.rewards:
                await ctx.record_reward(candidate, channel="validation", result=evaluation)
            elif "validation" not in candidate.rewards:
                await ctx.record_reward(
                    candidate,
                    channel="validation",
                    result=RewardRecord(
                        metrics={ctx.objective_metrics[0].name: float(result.val_aggregate_scores[index])},
                        summary=float(result.val_aggregate_scores[index]),
                        metadata={"source": "autosaddler-checkpoint"},
                    ),
                )
            if index > 0:
                candidates.append(candidate)
        return candidates

    @staticmethod
    def _replace_tree(source: Path, destination: Path) -> None:
        for child in destination.iterdir():
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        shutil.copytree(source, destination, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git"))

    def _write_report(self, result: Any, candidates: Sequence[Candidate]) -> None:
        report = self.working_dir / "eval-and-optimize" / "OPTIMIZATION.md"
        lines = [
            "# AutoSaddler Optimization Report",
            "",
            f"Pinned upstream candidates: {len(result.candidates)}",
            f"Best candidate: {candidates[result.best_idx].label}",
            f"Best validation score: {result.val_aggregate_scores[result.best_idx]:.6f}",
            "",
            "## Validation scores",
            "",
        ]
        lines.extend(
            f"- {candidate.label}: {score:.6f}"
            for candidate, score in zip(candidates, result.val_aggregate_scores, strict=True)
        )
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
