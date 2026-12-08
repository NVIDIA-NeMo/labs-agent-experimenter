# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parity checks for the Experimenter bridge to the pinned AutoSaddler loop."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import git
import pytest
from autosaddler.v1 import optimize
from autosaddler.v1.adapters.meta_are_adapter.meta_are_adapter import WorktreePool
from autosaddler.v1.core.adapter import EvaluationBatch
from autosaddler.v1.core.callbacks import CompositeCallback, IterationEndEvent
from autosaddler.v1.core.state import GEPAState, ValsetEvaluation
from autosaddler.v1.proposer.autosaddler.dag import EvolutionDAG
from autosaddler.v1.proposer.autosaddler.evaluator import parse_evaluation_results
from autosaddler.v1.proposer.autosaddler.proposer import AutoSaddlerProposer, EvolutionDAGConfig
from autosaddler.v1.proposer.base import CandidateProposal
from autosaddler.v1.utils.stop_condition import MaxCandidateProposalsStopper
from codex_cli_bin import bundled_codex_path
from doubles import FakeBackend, make_context
from pydantic import ValidationError

from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import Dataset, ExperimentRun, MetricResult, ResourceRef, Task, TrialResult
from experimenter.experimenter.components.evaluator.base import Evaluator, EvaluatorConfig
from experimenter.experimenter.strategies.autosaddler import (
    _PROPOSER_CHECKPOINT_KEY,
    AutoSaddlerDataInst,
    AutosaddlerStrategy,
    AutoSaddlerStrategyConfig,
    ExperimenterAutoSaddlerAdapter,
    _BuiltCandidateLimit,
    _CandidateCheckpoint,
    _parse_codex_events,
    _stage_codex_framework_skills,
    _with_autosaddler_project_instructions,
)

_WORKTREE_KEY = "__autosaddler_worktree__"


class _ReferenceAdapter:
    propose_new_texts = None

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], str]] = []

    def evaluate(
        self,
        batch: list[str],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[dict[str, str], dict[str, str]]:
        del capture_traces
        quality = candidate["quality"]
        self.calls.append((tuple(batch), quality))
        score = 1.0 if quality == "improved" else 0.0
        return EvaluationBatch(
            outputs=[{"task_id": task_id, "quality": quality} for task_id in batch],
            scores=[score] * len(batch),
            trajectories=None,
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[dict[str, str], dict[str, str]],
        components_to_update: list[str],
    ) -> dict[str, list[dict[str, Any]]]:
        del candidate, eval_batch
        return {component: [] for component in components_to_update}


class _ReferenceProposer:
    def __init__(self, adapter: _ReferenceAdapter) -> None:
        self.adapter = adapter
        self.trainset = ["train-a", "train-b"]

    def propose(self, state: Any) -> CandidateProposal[int]:
        parent = state.program_candidates[0]
        child = {"quality": "improved"}
        before = self.adapter.evaluate(self.trainset, parent).scores
        after = self.adapter.evaluate(self.trainset, child).scores
        state.increment_evals(len(self.trainset) * 2)
        return CandidateProposal(
            candidate=child,
            parent_program_ids=[0],
            subsample_indices=[0, 1],
            subsample_scores_before=before,
            subsample_scores_after=after,
        )


class _ScoringEvaluator(Evaluator):
    evaluator_type = "harbor-native"

    def __init__(self, experiment_dir: Path, *, evaluator_type: str = "harbor-native") -> None:
        super().__init__(EvaluatorConfig(), experiment_dir)
        self.evaluator_type = evaluator_type
        self.calls: list[tuple[tuple[str, ...], str]] = []
        self.job_names: list[str] = []
        self.agent_names: list[str] = []

    async def _run(
        self,
        agent: Path,
        dataset: Dataset,
        options: EvaluatorConfig,
    ) -> Sequence[TrialResult]:
        self.agent_names.append(agent.name)
        if self.evaluator_type == "remote-harbor":
            assert re.fullmatch(r"agent-[0-9]+", agent.name)
        self.job_names.append(str((options.model_extra or {})["job_name"]))
        quality = (agent / "quality.txt").read_text(encoding="utf-8").strip()
        task_ids = tuple(task.id for task in dataset.list_tasks())
        self.calls.append((task_ids, quality))
        score = 1.0 if quality == "improved" else 0.0
        trials = []
        for task_id in task_ids:
            trial_dir = (
                Path((options.model_extra or {})["jobs_dir"])
                / str((options.model_extra or {})["job_name"])
                / f"{quality}-{task_id}"
            )
            trial_dir.mkdir(parents=True)
            verifier_dir = trial_dir / "verifier"
            verifier_dir.mkdir()
            (verifier_dir / "gaia2_cli_result.json").write_text(
                json.dumps(
                    {
                        "result_type": "exact_normalized" if score else "no_answer",
                        "reward": score,
                    }
                ),
                encoding="utf-8",
            )
            trials.append(
                TrialResult(
                    id=f"{quality}-{task_id}",
                    task_id=task_id,
                    status="completed",
                    resources={"trial_dir": ResourceRef(uri=trial_dir.resolve().as_uri())},
                    metrics={"reward": MetricResult(name="reward", value=score)},
                )
            )
        return trials


class _WorktreeProposer:
    def __init__(
        self,
        adapter: ExperimenterAutoSaddlerAdapter,
        trainset: list[AutoSaddlerDataInst],
        child: Path,
        quality: str = "improved",
    ) -> None:
        self.adapter = adapter
        self.trainset = trainset
        self.child = child
        self.quality = quality

    def propose(self, state: Any) -> CandidateProposal[int]:
        parent = state.program_candidates[0]
        shutil.copytree(Path(parent[_WORKTREE_KEY]), self.child)
        (self.child / "quality.txt").write_text(f"{self.quality}\n", encoding="utf-8")
        child = {_WORKTREE_KEY: str(self.child)}
        self.adapter.set_eval_phase("iter00_train_before", iteration=0)
        before = self.adapter.evaluate(self.trainset, parent).scores
        self.adapter.set_eval_phase("iter00_train_after", iteration=0)
        after = self.adapter.evaluate(self.trainset, child).scores
        state.increment_evals(len(self.trainset) * 2)
        return CandidateProposal(
            candidate=child,
            parent_program_ids=[0],
            subsample_indices=[0, 1],
            subsample_scores_before=before,
            subsample_scores_after=after,
        )


def _dataset(split: str) -> Dataset:
    return Dataset(
        id=split,
        tasks=[Task(id=f"{split}-a"), Task(id=f"{split}-b")],
    )


def test_strategy_config_rejects_unknown_settings_and_requires_a_budget() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        AutoSaddlerStrategyConfig.model_validate({"unknown": True})
    with pytest.raises(ValidationError, match="requires max_metric_calls or max_candidate"):
        AutoSaddlerStrategyConfig(max_metric_calls=None, max_candidate=None)
    with pytest.raises(ValidationError, match="requires sdk_model when sdk_backend is codex"):
        AutoSaddlerStrategyConfig(sdk_backend="codex", sdk_model=None)


def test_strategy_config_defaults() -> None:
    config = AutoSaddlerStrategyConfig()

    assert config.max_metric_calls == 3_000
    assert config.max_candidate == 200
    assert config.seed == 42
    assert config.train_minibatch_size == 3


@pytest.mark.parametrize("output", ["bwrap: No permissions to create a new namespace", "ordinary command error"])
def test_codex_event_parser_distinguishes_sandbox_failure_from_command_failure(output: str) -> None:
    event = json.dumps(
        {
            "type": "item.completed",
            "item": {
                "type": "command_execution",
                "status": "failed",
                "exit_code": 1,
                "aggregated_output": output,
            },
        }
    )
    if output.startswith("bwrap:"):
        with pytest.raises(RuntimeError, match="sandbox cannot create a namespace"):
            _parse_codex_events(event)
    else:
        assert _parse_codex_events(event)["tool_calls"][0]["arguments"]["exit_code"] == 1


def test_codex_event_parser_returns_the_optimizer_response_and_usage() -> None:
    output = "\n".join(
        [
            json.dumps({"type": "item.completed", "item": {"type": "command_execution", "command": "ls"}}),
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "done"}}),
            json.dumps(
                {
                    "type": "turn.completed",
                    "usage": {"input_tokens": 3, "cached_input_tokens": 2, "output_tokens": 1},
                }
            ),
        ]
    )

    result = _parse_codex_events(output)

    assert result["raw_response"] == "done"
    assert result["turns"] == 1
    assert result["tool_calls"][0]["tool"] == "command_execution"
    assert result["usage"] == [
        {
            "input_tokens": 3,
            "cached_input_tokens": 2,
            "cache_read_input_tokens": 2,
            "output_tokens": 1,
        }
    ]


def test_codex_prompt_includes_the_project_instructions(tmp_path: Path) -> None:
    (tmp_path / "CLAUDE.md").write_text("# AutoSaddler instructions\n", encoding="utf-8")

    prompt = _with_autosaddler_project_instructions(tmp_path, "Diagnose the failing scenarios.")

    assert prompt == "# AutoSaddler instructions\n\nDiagnose the failing scenarios."


def test_codex_prompt_requires_the_project_instructions(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="AutoSaddler project instructions not found"):
        _with_autosaddler_project_instructions(tmp_path, "Diagnose the failing scenarios.")


def test_codex_framework_skills_are_staged_for_discovery_and_removed_afterward(tmp_path: Path) -> None:
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    project_skill = worktree / ".agents" / "skills" / "project-skill"
    project_skill.mkdir(parents=True)
    (project_skill / "SKILL.md").write_text("---\nname: project-skill\n---\n", encoding="utf-8")
    framework_skill = tmp_path / "nooa-agent-authoring"
    framework_skill.mkdir()
    (framework_skill / "SKILL.md").write_text(
        "---\nname: nooa-agent-authoring\ndescription: Author NOOA agents.\n---\n",
        encoding="utf-8",
    )

    with _stage_codex_framework_skills(worktree, [framework_skill]):
        staged = worktree / ".agents" / "skills" / "nooa-agent-authoring" / "SKILL.md"
        assert staged.read_text(encoding="utf-8") == (framework_skill / "SKILL.md").read_text(encoding="utf-8")
        assert (project_skill / "SKILL.md").is_file()

    assert not (worktree / ".agents" / "skills" / "nooa-agent-authoring").exists()
    assert (project_skill / "SKILL.md").is_file()


def test_codex_framework_skill_collision_preserves_the_project_skill(tmp_path: Path) -> None:
    worktree = tmp_path / "worktree"
    project_skill = worktree / ".agents" / "skills" / "nooa-agent-authoring"
    project_skill.mkdir(parents=True)
    project_contents = "---\nname: nooa-agent-authoring\ndescription: Project-owned.\n---\n"
    (project_skill / "SKILL.md").write_text(project_contents, encoding="utf-8")
    framework_skill = tmp_path / "nooa-agent-authoring"
    framework_skill.mkdir()
    (framework_skill / "SKILL.md").write_text(
        "---\nname: nooa-agent-authoring\ndescription: Injected.\n---\n",
        encoding="utf-8",
    )

    with pytest.raises(FileExistsError, match="conflicts with a project skill"):
        with _stage_codex_framework_skills(worktree, [framework_skill]):
            pass

    assert (project_skill / "SKILL.md").read_text(encoding="utf-8") == project_contents


def test_task_metrics_count_failed_attempts_as_zero() -> None:
    trials = [
        TrialResult(
            id="completed",
            task_id="task",
            status="completed",
            metrics={"reward": MetricResult(name="reward", value=1.0)},
        ),
        TrialResult(id="failed", task_id="task", status="failed"),
    ]

    metrics = ExperimenterAutoSaddlerAdapter._task_metrics(trials, ["reward"])

    assert metrics == {"reward": 0.5}


def test_task_metrics_reject_inconsistent_completed_metrics() -> None:
    trials = [
        TrialResult(
            id="first",
            task_id="task",
            status="completed",
            metrics={"reward": MetricResult(name="reward", value=1.0)},
        ),
        TrialResult(
            id="second",
            task_id="task",
            status="completed",
            metrics={
                "reward": MetricResult(name="reward", value=1.0),
                "format": MetricResult(name="format", value=1.0),
            },
        ),
    ]

    with pytest.raises(ValueError, match="Inconsistent metrics across trials"):
        ExperimenterAutoSaddlerAdapter._task_metrics(trials, ["reward"])


@pytest.mark.asyncio
async def test_strategy_builds_the_pinned_paper_proposer_without_reimplementing_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://inference.example.test")
    evaluator = _ScoringEvaluator(tmp_path / "harbor")
    context = make_context(
        root=tmp_path,
        evaluator=evaluator,
        datasets={"train": _dataset("train"), "validation": _dataset("validation")},
    )
    (context.agent_dir / "quality.txt").write_text("seed\n", encoding="utf-8")
    config = EvolutionaryOptimizerConfig(
        strategy="autosaddler",
        strategy_config={
            "max_candidate": 1,
            "train_minibatch_size": 6,
            "capability_phase_iterations": 0,
            "capability_phase_epochs": 1,
            "sdk_backend": "claude",
            "sdk_model": None,
            "seed": 42,
        },
    )
    strategy = AutosaddlerStrategy(tmp_path, config=config)
    _, seed_repo = await strategy._prepare_seed(context)
    runtime_cache = seed_repo / "__pycache__"
    runtime_cache.mkdir()
    (runtime_cache / "agent.cpython-313.pyc").write_bytes(b"generated")
    assert git.Repo(seed_repo).untracked_files == []
    adapter = ExperimenterAutoSaddlerAdapter(
        ctx=context,
        event_loop=asyncio.get_running_loop(),
        run_dir=strategy.run_dir,
        seed_repo=seed_repo,
        config=strategy.settings,
    )

    proposer = strategy._build_proposer(adapter, strategy._dataset(context, "train"))

    assert isinstance(proposer, AutoSaddlerProposer)
    assert isinstance(adapter._worktree_pool, WorktreePool)
    assert proposer._adapter is adapter
    assert proposer._config.train_minibatch_size == 6
    assert proposer._config.capability_phase_iterations == 0
    assert proposer._config.capability_phase_epochs == 1
    assert proposer._config.skip_session0 is False
    assert proposer._config.seed == 42
    assert proposer._config.sdk_config is adapter.cfg.sdk_config
    assert proposer._config.sdk_config.backend == "claude"
    assert proposer._config.sdk_config.claude_base_url == "https://inference.example.test"
    assert proposer._config.active_model == "Claude Opus 4.6"


@pytest.mark.asyncio
@pytest.mark.parametrize("openshell_runtime", [False, True])
async def test_strategy_attaches_codex_transport_and_native_framework_skills(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    openshell_runtime: bool,
) -> None:
    if openshell_runtime:
        monkeypatch.setenv("EXPERIMENTER_OPEN_SHELL_RUNTIME", "1")
    else:
        monkeypatch.delenv("EXPERIMENTER_OPEN_SHELL_RUNTIME", raising=False)
    evaluator = _ScoringEvaluator(tmp_path / "harbor")
    context = make_context(
        root=tmp_path,
        evaluator=evaluator,
        datasets={"train": _dataset("train"), "validation": _dataset("validation")},
    )
    (context.agent_dir / "quality.txt").write_text("seed\n", encoding="utf-8")
    config = EvolutionaryOptimizerConfig(
        strategy="autosaddler",
        strategy_config={
            "max_candidate": 1,
            "sdk_backend": "codex",
            "sdk_model": "gpt-5.6-luna",
            "sdk_effort": "low",
        },
    )
    framework_skill = tmp_path / "framework-skills" / "nooa-agent-authoring"
    framework_skill.mkdir(parents=True)
    (framework_skill / "SKILL.md").write_text(
        "---\nname: nooa-agent-authoring\ndescription: Author NOOA agents.\n---\n",
        encoding="utf-8",
    )
    strategy = AutosaddlerStrategy(tmp_path, config=config, framework_skills_dirs=[framework_skill])
    _, seed_repo = await strategy._prepare_seed(context)
    adapter = ExperimenterAutoSaddlerAdapter(
        ctx=context,
        event_loop=asyncio.get_running_loop(),
        run_dir=strategy.run_dir,
        seed_repo=seed_repo,
        config=strategy.settings,
    )

    proposer = strategy._build_proposer(adapter, strategy._dataset(context, "train"))

    assert isinstance(proposer, AutoSaddlerProposer)
    assert proposer._config.sdk_config.backend == "codex"
    assert proposer._config.active_model == "gpt-5.6-luna"
    assert proposer._async_sdk_session.__self__ is proposer
    assert proposer._async_sdk_session.__func__.__name__ == "run"

    (seed_repo / "CLAUDE.md").write_text("# AutoSaddler instructions\n", encoding="utf-8")
    staged_skill = seed_repo / ".agents" / "skills" / "nooa-agent-authoring" / "SKILL.md"
    monkeypatch.setenv("EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL", "https://inference.example.test/v1")

    class FakeProcess:
        returncode = 0

        async def communicate(self, prompt: bytes) -> tuple[bytes, bytes]:
            assert staged_skill.is_file()
            assert prompt.startswith(b"# AutoSaddler instructions")
            event = {"type": "item.completed", "item": {"type": "agent_message", "text": "done"}}
            return (json.dumps(event).encode() + b"\n", b"")

    async def fake_create_subprocess_exec(*args: str, **kwargs: Any) -> FakeProcess:
        assert args[0] == str(bundled_codex_path())
        if openshell_runtime:
            assert "--dangerously-bypass-approvals-and-sandbox" in args
            assert "--sandbox" not in args
        else:
            assert "--dangerously-bypass-approvals-and-sandbox" not in args
            assert args[args.index("--sandbox") + 1] == "workspace-write"
        assert staged_skill.is_file()
        codex_home = Path(kwargs["env"]["CODEX_HOME"])
        assert 'model_provider = "nvidia"' in (codex_home / "config.toml").read_text(encoding="utf-8")
        assert 'env_key = "INFERENCE_API_KEY"' in (codex_home / "config.toml").read_text(encoding="utf-8")
        return FakeProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    response = await proposer._async_sdk_session(seed_repo, "Diagnose failures.", "ignored", 30.0)

    assert response["raw_response"] == "done"
    assert not staged_skill.exists()
    assert not (seed_repo / ".agents").exists()
    cycle = strategy.run_dir / "cycles" / "cycle-1"
    session = proposer._extract_session_info(
        {
            "raw_response": "done",
            "tool_calls": [],
            "turns": 1,
            "usage": [
                {"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 10},
            ],
        },
        "gpt-5.6-luna",
        30.0,
        str(cycle),
        "patch",
        1,
        1,
    )
    assert session is not None
    assert Path(session.session_json_path).is_file()


@pytest.mark.asyncio
async def test_accepted_candidate_is_committed_before_optimization_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluator = _ScoringEvaluator(tmp_path / "harbor")
    backend = FakeBackend()
    run = ExperimentRun(id="run-1", strategy="evolutionary", agent="agent")
    context = make_context(
        root=tmp_path,
        backend=backend,
        run=run,
        evaluator=evaluator,
        datasets={"train": _dataset("train"), "validation": _dataset("validation")},
    )
    (context.agent_dir / "quality.txt").write_text("seed\n", encoding="utf-8")
    strategy = AutosaddlerStrategy(
        tmp_path,
        config=EvolutionaryOptimizerConfig(
            strategy="autosaddler",
            strategy_config={"max_candidate": 1},
        ),
    )
    child = strategy.run_dir / "accepted-child"
    child.mkdir(parents=True)
    (child / "quality.txt").write_text("improved\n", encoding="utf-8")
    monkeypatch.setattr(strategy, "_build_proposer", lambda adapter, trainset: object())
    result = SimpleNamespace(
        candidates=[{_WORKTREE_KEY: str(strategy.run_dir / "seed")}, {_WORKTREE_KEY: str(child)}],
        parents=[[None], [0]],
        val_aggregate_scores=[0.0, 1.0],
        best_idx=1,
    )

    def fake_optimize(**kwargs: Any) -> Any:
        session_dir = strategy.run_dir / "cycles" / "cycle-1"
        session_dir.mkdir(parents=True)
        (session_dir / "candidate_patch.json").write_text(
            json.dumps(
                {
                    "session_type": "patch",
                    "model": "model",
                    "usage": [{"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 10}],
                }
            )
        )
        state = SimpleNamespace(
            program_candidates=result.candidates,
            parent_program_for_candidate=result.parents,
            program_full_scores_val_set=result.val_aggregate_scores,
        )
        for callback in kwargs["callbacks"]:
            callback.on_candidate_accepted({})
        kwargs["callbacks"][0].on_iteration_end({"proposal_accepted": True, "state": state})
        assert "agent-1" in backend.by_label
        assert run.usage.input_tokens == 100
        assert run.progress_completed == 1
        return result

    monkeypatch.setattr("experimenter.experimenter.strategies.autosaddler.optimize", fake_optimize)

    winner = await strategy.run(context)

    assert winner is not None
    assert winner.label == "agent-1"


@pytest.mark.asyncio
async def test_failed_optimization_flushes_saved_session_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeBackend()
    run = ExperimentRun(id="run-1", strategy="evolutionary", agent="agent")
    context = make_context(
        root=tmp_path,
        backend=backend,
        run=run,
        evaluator=_ScoringEvaluator(tmp_path / "harbor"),
        datasets={"train": _dataset("train"), "validation": _dataset("validation")},
    )
    (context.agent_dir / "quality.txt").write_text("seed\n", encoding="utf-8")
    strategy = AutosaddlerStrategy(
        tmp_path,
        config=EvolutionaryOptimizerConfig(strategy="autosaddler", strategy_config={"max_candidate": 1}),
    )
    monkeypatch.setattr(strategy, "_build_proposer", lambda adapter, trainset: object())

    def fail_optimize(**kwargs: Any) -> None:
        session = strategy.run_dir / "cycles" / "cycle-1" / "failed_patch.json"
        session.parent.mkdir(parents=True)
        session.write_text(json.dumps({"session_type": "patch", "usage": [{"input_tokens": 7, "output_tokens": 2}]}))
        raise RuntimeError("optimizer failed")

    monkeypatch.setattr("experimenter.experimenter.strategies.autosaddler.optimize", fail_optimize)

    with pytest.raises(RuntimeError, match="optimizer failed"):
        await strategy.run(context)

    assert run.usage.input_tokens == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("evaluator_type", ["harbor-native", "remote-harbor"])
async def test_strategy_matches_pinned_autosaddler_evaluation_order_and_winner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evaluator_type: str,
) -> None:
    reference_adapter = _ReferenceAdapter()
    reference = optimize(
        seed_candidate={"quality": "seed"},
        trainset=["train-a", "train-b"],
        valset=["validation-a", "validation-b"],
        adapter=reference_adapter,
        reflective_proposer_override=_ReferenceProposer(reference_adapter),
        stop_callbacks=[MaxCandidateProposalsStopper(1)],
        display_progress_bar=False,
        seed=7,
    )

    evaluator = _ScoringEvaluator(tmp_path / "harbor", evaluator_type=evaluator_type)
    backend = FakeBackend()
    context = make_context(
        root=tmp_path,
        backend=backend,
        evaluator=evaluator,
        datasets={"train": _dataset("train"), "validation": _dataset("validation")},
    )
    (context.agent_dir / "quality.txt").write_text("seed\n", encoding="utf-8")
    config = EvolutionaryOptimizerConfig(
        strategy="autosaddler",
        strategy_config={"max_candidate": 1, "display_progress_bar": False, "seed": 7},
    )
    strategy = AutosaddlerStrategy(tmp_path, config=config)
    child = strategy.run_dir / "synthetic-improved"
    monkeypatch.setattr(
        strategy,
        "_build_proposer",
        lambda adapter, trainset: _WorktreeProposer(adapter, trainset, child),
    )

    winner = await strategy.run(context)

    assert evaluator.calls == reference_adapter.calls
    assert evaluator.calls == [
        (("validation-a", "validation-b"), "seed"),
        (("train-a", "train-b"), "seed"),
        (("train-a", "train-b"), "improved"),
        (("validation-a", "validation-b"), "improved"),
    ]
    if evaluator_type == "remote-harbor":
        assert evaluator.agent_names == ["agent-0", "agent-0", "agent-1", "agent-1"]
        remote_candidates = strategy.run_dir / "remote-candidates"
        assert not remote_candidates.exists() or not any(remote_candidates.iterdir())
    assert len(set(evaluator.job_names)) == len(evaluator.job_names) == 4
    cycles = sorted((strategy.run_dir / "cycles").iterdir())
    assert len(cycles) == 4
    assert cycles[0].name.startswith("iter00_train_after_")
    assert cycles[1].name.startswith("iter00_train_before_")
    assert cycles[2].name.startswith("iteration_00_validation_")
    assert cycles[3].name.startswith("seed_validation_")
    assert parse_evaluation_results(cycles[1])["train-a"]["score"] == 0.0
    assert parse_evaluation_results(cycles[0])["train-a"]["score"] == 1.0
    normalized = [
        json.loads(line) for line in (cycles[1] / "run" / "output.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert normalized[0]["scenario_id"] == "train-a"
    assert normalized[0]["metadata"]["trial_dir"].endswith("seed-train-a")
    assert normalized[0]["metadata"]["rationale"] == "Failure: Agent produced no answer."
    assert normalized[0]["metadata"]["has_exception"] is False
    assert parse_evaluation_results(cycles[1])["train-a"]["rationale"] == "Failure: Agent produced no answer."
    assert (cycles[1] / "candidate.json").is_file()
    assert reference.total_metric_calls == 8
    assert reference.best_idx == 1
    assert winner is not None
    assert winner.label == "agent-1"
    assert winner.ancestor == "agent-0"
    assert winner.rewards["validation"].metrics == {"reward": 1.0}
    assert [candidate.label for candidate in await context.candidates()] == ["agent-0", "agent-1"]
    assert backend.evaluations[-1]["candidate"].label == winner.label
    assert (tmp_path / "eval-and-optimize" / "OPTIMIZATION.md").is_file()


@pytest.mark.parametrize("limit", [pytest.param(-1, id="negative-candidate-limit")])
def test_built_candidate_budget_rejects_invalid_limit(limit: int) -> None:
    with pytest.raises(ValidationError):
        AutoSaddlerStrategyConfig(max_candidate=limit)


@pytest.mark.parametrize(
    ("candidate_limit", "metric_limit", "outcomes", "expected_completed"),
    [
        pytest.param(0, None, [], 0, id="baseline-only"),
        pytest.param(1, None, ["accepted"], 1, id="accepted-build"),
        pytest.param(1, None, ["rejected"], 1, id="rejected-build-still-counts"),
        pytest.param(2, None, ["failed", "rejected", "accepted"], 2, id="failed-attempt-does-not-count"),
        pytest.param(2, None, ["accepted", "accepted"], 2, id="multiple-builds"),
        pytest.param(None, 1, [], 1, id="existing-metric-budget"),
        pytest.param(2, 1, [], 0, id="metric-budget-stops-first"),
        pytest.param(1, 100, ["rejected"], 1, id="candidate-budget-stops-first"),
    ],
)
async def test_candidate_budget_uses_built_candidates_in_the_pinned_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    candidate_limit: int | None,
    metric_limit: int | None,
    outcomes: list[str],
    expected_completed: int,
) -> None:
    evaluator = _ScoringEvaluator(tmp_path / "harbor")
    run = ExperimentRun(id="run-1", strategy="autosaddler", agent="agent")
    context = make_context(
        root=tmp_path,
        backend=FakeBackend(),
        run=run,
        evaluator=evaluator,
        datasets={"train": _dataset("train"), "validation": _dataset("validation")},
    )
    (context.agent_dir / "quality.txt").write_text("seed\n", encoding="utf-8")
    strategy = AutosaddlerStrategy(
        tmp_path,
        config=EvolutionaryOptimizerConfig(
            strategy="autosaddler",
            strategy_config={
                "max_candidate": candidate_limit,
                "max_metric_calls": metric_limit,
                "display_progress_bar": False,
            },
        ),
    )
    attempts: list[str] = []

    def build_proposer(adapter: ExperimenterAutoSaddlerAdapter, trainset: list[AutoSaddlerDataInst]) -> Any:
        def propose(state: Any) -> CandidateProposal[int] | None:
            assert len(attempts) < len(outcomes), "optimizer exceeded its configured budget"
            outcome = outcomes[len(attempts)]
            attempts.append(outcome)
            if outcome == "failed":
                return None
            proposer = _WorktreeProposer(
                adapter,
                trainset,
                strategy.run_dir / f"built-{len(attempts)}",
                quality="improved" if outcome == "accepted" else "rejected",
            )
            return proposer.propose(state)

        return SimpleNamespace(trainset=trainset, propose=propose)

    monkeypatch.setattr(strategy, "_build_proposer", build_proposer)

    winner = await strategy.run(context)

    assert winner is not None
    assert attempts == outcomes
    assert len(await context.candidates()) == 1 + outcomes.count("accepted")
    assert run.progress_completed == expected_completed
    assert run.progress_total == (candidate_limit if candidate_limit is not None else expected_completed)
    assert run.progress_unit == "candidate"
    assert evaluator.calls[0] == (("validation-a", "validation-b"), "seed")


@pytest.mark.parametrize(
    ("outcomes", "interruptions"),
    [
        pytest.param(["accepted"], [1], id="accepted-exhausted-before-resume"),
        pytest.param(["rejected"], [1], id="rejected-exhausted-before-resume"),
        pytest.param(["accepted", "rejected"], [1], id="accepted-leaves-one-build"),
        pytest.param(["rejected", "accepted"], [1], id="rejected-leaves-one-build"),
        pytest.param(["rejected", "accepted", "rejected"], [1, 2], id="repeated-interruptions"),
        pytest.param(["failed", "rejected"], [1], id="failed-attempt-before-resume"),
        pytest.param(["accepted", "failed", "rejected"], [1, 2], id="failed-attempt-between-builds"),
    ],
)
async def test_candidate_budget_survives_interrupted_pinned_engine_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[str],
    interruptions: list[int],
) -> None:
    evaluator = _ScoringEvaluator(tmp_path / "harbor")
    backend = FakeBackend()
    datasets = {"train": _dataset("train"), "validation": _dataset("validation")}
    candidate_limit = sum(outcome != "failed" for outcome in outcomes)
    config = EvolutionaryOptimizerConfig(
        strategy="autosaddler",
        strategy_config={"max_candidate": candidate_limit, "max_metric_calls": None, "display_progress_bar": False},
    )
    attempts: list[str] = []
    pending_interruptions = set(interruptions)

    class InterruptedRun(BaseException):
        """Simulate termination rather than a callback error the engine suppresses."""

    class InterruptAfterEngineCheckpoint(CompositeCallback):
        def on_iteration_end(self, event: IterationEndEvent) -> None:
            if len(attempts) in pending_interruptions:
                pending_interruptions.remove(len(attempts))
                event["state"].save(str(tmp_path / "eval-and-optimize" / "autosaddler"))
                raise InterruptedRun("interrupted before progress checkpoint")

    def interruptible_optimize(**kwargs: Any) -> Any:
        kwargs["callbacks"].insert(0, InterruptAfterEngineCheckpoint())
        return optimize(**kwargs)

    def build_proposer(
        strategy: AutosaddlerStrategy, adapter: ExperimenterAutoSaddlerAdapter, trainset: list[AutoSaddlerDataInst]
    ) -> Any:
        def propose(state: Any) -> CandidateProposal[int] | None:
            assert len(attempts) < len(outcomes), "resume granted an extra candidate budget"
            outcome = outcomes[len(attempts)]
            attempts.append(outcome)
            if outcome == "failed":
                return None
            return _WorktreeProposer(
                adapter,
                trainset,
                strategy.run_dir / f"built-{len(attempts)}",
                quality="improved" if outcome == "accepted" else "rejected",
            ).propose(state)

        return SimpleNamespace(trainset=trainset, propose=propose)

    monkeypatch.setattr("experimenter.experimenter.strategies.autosaddler.optimize", interruptible_optimize)
    monkeypatch.setattr(AutosaddlerStrategy, "_build_proposer", build_proposer)
    run = ExperimentRun(id="run-1", strategy="autosaddler", agent="agent")
    context = make_context(root=tmp_path, backend=backend, run=run, evaluator=evaluator, datasets=datasets)
    (context.agent_dir / "quality.txt").write_text("seed\n", encoding="utf-8")
    previous_count = 0
    for interrupted_count in interruptions:
        strategy = AutosaddlerStrategy(tmp_path, config=config)
        with pytest.raises(InterruptedRun, match="interrupted before progress checkpoint"):
            await strategy.run(context)
        assert len(attempts) == interrupted_count
        # Interrupt before application progress is saved, so it cannot restore the budget.
        assert run.progress_completed == previous_count
        previous_count = sum(outcome != "failed" for outcome in attempts)
        run = ExperimentRun(id="run-1", strategy="autosaddler", agent="agent")
        context = make_context(
            root=tmp_path, backend=backend, run=run, evaluator=evaluator, datasets=datasets, resuming=True
        )

    winner = await AutosaddlerStrategy(tmp_path, config=config).run(context)

    assert winner is not None
    assert attempts == outcomes
    assert run.progress_completed == candidate_limit
    assert run.progress_total == candidate_limit
    assert len(await context.candidates()) == 1 + outcomes.count("accepted")


@pytest.mark.parametrize(
    "contents",
    [pytest.param("-1", id="negative-count"), pytest.param("invalid", id="non-integer-count")],
)
def test_candidate_budget_rejects_invalid_checkpoint(tmp_path: Path, contents: str) -> None:
    checkpoint = tmp_path / "built-candidate-count"
    checkpoint.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError):
        _BuiltCandidateLimit(2, checkpoint)


def test_candidate_budget_requires_its_checkpoint_for_existing_engine_state(tmp_path: Path) -> None:
    (tmp_path / "state.bin").touch()

    with pytest.raises(ValueError, match="candidate-count checkpoint is missing"):
        _BuiltCandidateLimit(2, tmp_path / "built-candidate-count")


class _IterationProbeProposer(AutoSaddlerProposer):
    """Observe the next public proposal without calling a model backend."""

    observed_iteration: int | None = None

    def _run_iteration(self, state: Any) -> None:
        self.observed_iteration = self._meta_iteration


def _paper_resume_proposer(
    strategy: AutosaddlerStrategy, trainset: list[AutoSaddlerDataInst]
) -> _IterationProbeProposer:
    return _IterationProbeProposer(
        logger=SimpleNamespace(log=lambda _: None),
        trainset=trainset,
        adapter=SimpleNamespace(_session_root=strategy.run_dir),
        config=EvolutionDAGConfig(
            train_minibatch_size=strategy.settings.train_minibatch_size, seed=strategy.settings.seed
        ),
    )


def _paper_resume_fixture(
    tmp_path: Path, completed: int, minibatch: int = 15
) -> tuple[AutosaddlerStrategy, _IterationProbeProposer, list[AutoSaddlerDataInst], Any]:
    strategy = AutosaddlerStrategy(
        tmp_path,
        config=EvolutionaryOptimizerConfig(
            strategy="autosaddler", strategy_config={"seed": 0, "train_minibatch_size": minibatch}
        ),
    )
    strategy.run_dir.mkdir(parents=True)
    seed = strategy.run_dir / "fixture-seed"
    seed.mkdir()
    trainset = [AutoSaddlerDataInst(f"train-{index}", "train") for index in range(75)]
    proposer = _paper_resume_proposer(strategy, trainset)
    state = GEPAState(
        {_WORKTREE_KEY: str(seed)}, ValsetEvaluation(outputs_by_val_id={0: {}}, scores_by_val_id={0: 0.1})
    )
    state.total_num_evals = 1
    state.num_full_ds_evals = 1
    dag = EvolutionDAG(str(strategy.run_dir))
    dag.add_seed_node(str(seed), 0.1)
    for iteration in range(completed):
        state.i = iteration
        ids, _ = proposer._sample_mini_batch(state)
        dag.add_node(iteration=iteration + 1, worktree_path=str(seed), base_parent_idx=0, mini_batch_ids=ids)
    dag.save()
    state.save(str(strategy.run_dir))
    return strategy, proposer, trainset, state


@pytest.mark.parametrize(
    ("completed", "minibatch"),
    [
        pytest.param(0, 15, id="seed-only"),
        pytest.param(3, 15, id="third-candidate"),
        pytest.param(5, 15, id="epoch-boundary"),
        pytest.param(0, 75, id="full-training-set"),
    ],
)
def test_legacy_resume_preserves_next_batch_and_proposal(tmp_path: Path, completed: int, minibatch: int) -> None:
    strategy, uninterrupted, trainset, state = _paper_resume_fixture(tmp_path, completed, minibatch)
    expected = []
    for iteration in range(completed, completed + 7):
        state.i = iteration
        expected.append(uninterrupted._sample_mini_batch(state)[0])
    resumed = _paper_resume_proposer(strategy, trainset)
    strategy._restore_proposer(resumed, trainset)
    actual = []
    for iteration in range(completed, completed + 7):
        state.i = iteration
        actual.append(resumed._sample_mini_batch(state)[0])
    assert actual == expected
    assert resumed.propose(state) is None
    assert resumed.observed_iteration == completed + 1


def test_legacy_resume_rejects_missing_sampler_state_after_first_epoch(tmp_path: Path) -> None:
    strategy, _, trainset, _ = _paper_resume_fixture(tmp_path, 6)
    with pytest.raises(ValueError, match="lacks sampler state"):
        strategy._restore_proposer(_paper_resume_proposer(strategy, trainset), trainset)


@pytest.mark.parametrize("minibatch", [15, 75], ids=["shuffled-training", "full-training"])
async def test_checkpoint_preserves_sampling_across_multiple_epochs(tmp_path: Path, minibatch: int) -> None:
    strategy, uninterrupted, trainset, state = _paper_resume_fixture(tmp_path, 8, minibatch)
    context = make_context(
        root=tmp_path,
        evaluator=_ScoringEvaluator(tmp_path / "harbor"),
        datasets={"train": _dataset("train"), "validation": _dataset("validation")},
    )
    (context.agent_dir / "quality.txt").write_text("seed\n")
    baseline, seed_repo = await strategy._prepare_seed(context)
    adapter = ExperimenterAutoSaddlerAdapter(
        ctx=context,
        event_loop=asyncio.get_running_loop(),
        run_dir=strategy.run_dir,
        seed_repo=seed_repo,
        config=strategy.settings,
    )
    checkpoint = _CandidateCheckpoint(
        strategy,
        context,
        baseline,
        adapter,
        strategy._dataset(context, "validation"),
        asyncio.get_running_loop(),
        proposer=uninterrupted,
    )
    await checkpoint._checkpoint(state, accepted=False)
    expected = []
    for iteration in range(8, 16):
        state.i = iteration
        expected.append(uninterrupted._sample_mini_batch(state)[0])
    state.i = 7
    state.save(str(strategy.run_dir))
    resumed = _paper_resume_proposer(strategy, trainset)
    strategy._restore_proposer(resumed, trainset)
    actual = []
    for iteration in range(8, 16):
        state.i = iteration
        actual.append(resumed._sample_mini_batch(state)[0])
    assert actual == expected
    assert resumed.propose(state) is None
    assert resumed.observed_iteration == 9


@pytest.mark.parametrize(
    "change", ["version", "seed", "minibatch_size", "train_task_ids", "not-a-mapping", "sampler"], ids=str
)
def test_resume_rejects_changed_training_checkpoint(tmp_path: Path, change: str) -> None:
    strategy, proposer, trainset, state = _paper_resume_fixture(tmp_path, 3)
    saved = {
        "version": 1,
        "seed": 0,
        "minibatch_size": 15,
        "train_task_ids": [item.task_id for item in trainset],
        "batch_sampler": proposer._batch_sampler,
    }
    if change == "sampler":
        saved["batch_sampler"] = None
    elif change == "not-a-mapping":
        saved = "invalid"
    elif change == "train_task_ids":
        saved[change] = list(reversed(saved[change]))
    else:
        saved[change] = 99
    setattr(state, _PROPOSER_CHECKPOINT_KEY, saved)
    state.save(str(strategy.run_dir))
    with pytest.raises(ValueError, match="checkpoint"):
        strategy._restore_proposer(_paper_resume_proposer(strategy, trainset), trainset)


def test_resume_rejects_uncommitted_dag_candidate(tmp_path: Path) -> None:
    strategy, _, trainset, state = _paper_resume_fixture(tmp_path, 3)
    dag = EvolutionDAG(str(strategy.run_dir))
    dag.load()
    dag.add_node(iteration=4, worktree_path=state.program_candidates[0][_WORKTREE_KEY], base_parent_idx=0)
    dag.save()
    with pytest.raises(ValueError, match="DAG is ahead"):
        strategy._restore_proposer(_paper_resume_proposer(strategy, trainset), trainset)
