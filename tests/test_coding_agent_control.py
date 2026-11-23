# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import io
import json
import signal
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import tomlkit

from benchmarks import runner
from benchmarks.config import RunProfile, TaskSelection
from experimenter.coding_agent import control, models
from experimenter.coding_agent.config import CodingAgentConfig
from experimenter.config import EvolutionaryOptimizerConfig
from experimenter.entities import Dataset, EvaluationResult, MetricResult, Task, TokenObservation, TrialResult
from experimenter.experimenter.components.evaluator import remote_harbor
from experimenter.experimenter.components.evaluator.remote_harbor import RemoteHarborEvaluatorConfig
from experimenter.harbor_bridge.contracts import EvaluationSubmission
from experimenter.openshell.preparation import SandboxRunManifest


@pytest.fixture(autouse=True)
def _bridge_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(control._BRIDGE_URL_ENV, "http://bridge.test")


def _manifest(root: Path) -> Path:
    source = root / "input" / "agent"
    source.mkdir(parents=True)
    (source / "main.py").write_text("print('baseline')\n", encoding="utf-8")
    binding = root / "input" / "datasets" / "validation.binding.json"
    binding.parent.mkdir(parents=True)
    binding.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_id": "validation",
                "envelope_id": "validation-envelope",
                "envelope_digest": "sha256:" + "a" * 64,
                "tasks": [{"task_id": "validation-1"}],
            }
        ),
        encoding="utf-8",
    )
    path = root / "input" / "run.json"
    path.write_text(
        SandboxRunManifest(
            improver="coding-agent",
            coding_agent=CodingAgentConfig(
                inference_base_url="https://inference.example.test/v1",
                model="openai/openai/gpt-5.6-terra",
                evaluation_timeout_sec=7200,
                max_evaluations=11,
            ),
            agent="agent",
            train_dataset="datasets/train",
            validation_dataset="datasets/validation.binding.json",
            config=EvolutionaryOptimizerConfig(),
            framework_skills_dirs=[],
        ).model_dump_json(),
        encoding="utf-8",
    )
    return path


def _complete_evaluation() -> EvaluationResult:
    return EvaluationResult(
        id="evaluation",
        aggregate_metrics={"reward": 0.5},
        trials=[
            TrialResult(
                id="validation-1-attempt-1",
                task_id="validation-1",
                status="completed",
                metrics={"reward": MetricResult(name="reward", value=0.5)},
            )
        ],
    )


async def test_pending_baseline_rejects_modified_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest_path = _manifest(tmp_path)
    manifest = control._load_manifest(manifest_path)
    output = tmp_path / "output"
    output.mkdir()
    control._initialize_baseline(manifest_path, manifest, output, manifest_path.parent / "agent")
    agents = tmp_path / "agents"
    candidate = agents / "agent-1"
    candidate.mkdir(parents=True)
    (candidate / "main.py").write_text("print('changed')\n")
    monkeypatch.setattr(control, "AGENTS_ROOT", agents)

    with pytest.raises(RuntimeError, match="before editing agent-1"):
        await control.evaluate("validation", manifest_path=manifest_path, output=output, name="initial")

    assert control.evaluation_status(output)["status"] == "failed"


def test_evaluation_budget_is_bounded(tmp_path: Path) -> None:
    assert control._consume_evaluation_budget(tmp_path, 2) == 1
    assert control._consume_evaluation_budget(tmp_path, 2) == 2
    with pytest.raises(RuntimeError, match="budget exhausted"):
        control._consume_evaluation_budget(tmp_path, 2)


def test_coding_agent_config_requires_enough_evaluations_for_required_cycles() -> None:
    with pytest.raises(ValueError, match="initial validation baseline"):
        CodingAgentConfig(
            inference_base_url="https://inference.example.test/v1",
            model="openai/openai/gpt-5.6-terra",
            evaluation_timeout_sec=7200,
            max_evaluations=3,
            min_optimization_cycles=3,
        )


@pytest.mark.parametrize("attempts", [0, -1, True, "1"])
def test_search_attempts_must_be_a_positive_integer(attempts: object) -> None:
    with pytest.raises(ValueError):
        CodingAgentConfig.model_validate(
            {
                "model": "model",
                "inference_base_url": "https://inference.example.test/v1",
                "evaluation_timeout_sec": 60,
                "evaluation_attempts": attempts,
            }
        )


@pytest.mark.parametrize("concurrency", [0, -1, True, "1"])
def test_search_concurrency_must_be_a_positive_integer(concurrency: object) -> None:
    with pytest.raises(ValueError):
        CodingAgentConfig.model_validate(
            {
                "model": "model",
                "inference_base_url": "https://inference.example.test/v1",
                "evaluation_timeout_sec": 60,
                "evaluation_concurrency": concurrency,
            }
        )


@pytest.mark.parametrize("search_concurrency", [None, 2])
@pytest.mark.parametrize("search_attempts", [None, 1, 2])
def test_search_attempts_reach_control_without_changing_final_attempts(
    tmp_path: Path, search_attempts: int | None, search_concurrency: int | None
) -> None:
    profile = RunProfile(
        schema_version=1,
        tasks=TaskSelection(train=["train-1"], validation=["validation-1"], test=["test-1"]),
        evaluation_attempts=3,
        evaluation_concurrency=7,
    )
    manifest_path = _manifest(tmp_path)
    manifest = control._load_manifest(manifest_path)
    config = CodingAgentConfig(
        inference_base_url="https://inference.example.test/v1",
        model="model",
        evaluation_timeout_sec=60,
        evaluation_attempts=search_attempts,
        evaluation_concurrency=search_concurrency,
    )
    manifest.coding_agent = config
    manifest.config = runner._resolved_optimizer_config(
        profile=profile, coding_agent=config, allowed_hosts=[], agent_env={}
    )
    manifest_path.write_text(manifest.model_dump_json())
    restored = control._load_manifest(manifest_path)
    for split in ("train", "validation"):
        options = control._evaluator_options(restored, output=tmp_path, split=split, invocation=1)
        assert options.n_attempts == (3 if search_attempts is None else search_attempts)
        assert options.n_concurrent_trials == (7 if search_concurrency is None else search_concurrency)
    assert profile.evaluation_attempts == 3
    assert profile.evaluation_concurrency == 7


@pytest.mark.parametrize("maximum", [-1])
def test_candidate_budget_must_be_nonnegative(maximum: int) -> None:
    with pytest.raises(ValueError):
        CodingAgentConfig(
            inference_base_url="https://inference.example.test/v1",
            model="model",
            evaluation_timeout_sec=60,
            candidate_count=maximum,
            max_runtime_seconds=None,
        )


def test_candidate_budget_replaces_legacy_stopping_conditions() -> None:
    config = CodingAgentConfig(
        inference_base_url="https://inference.example.test/v1",
        model="model",
        evaluation_timeout_sec=60,
        candidate_count=2,
        max_evaluations=2,
        max_runtime_seconds=None,
    )
    prompt = control._initial_prompt(config)
    assert "try exactly 2 built candidates" in prompt
    assert "no overall wall-clock" in prompt
    assert "regardless of measured gain" in prompt
    assert "even if evaluation fails" in prompt


def test_coding_agent_endpoint_has_no_default() -> None:
    with pytest.raises(ValueError, match="inference_base_url"):
        CodingAgentConfig.model_validate({"model": "model", "evaluation_timeout_sec": 60})


def test_budget_modes_preserve_the_same_workspace_and_evaluation_instructions() -> None:
    config = CodingAgentConfig(
        inference_base_url="https://inference.example.test/v1", model="model", evaluation_timeout_sec=60
    )
    legacy = control._initial_prompt(config)
    candidate = control._initial_prompt(config.model_copy(update={"candidate_count": 4, "max_runtime_seconds": None}))

    def workflow(prompt: str) -> str:
        return prompt.split("Experiment workspace contract:\n", 1)[1].split("\nBudget and stopping:", 1)[0]

    # Only candidate addressing, failed-call accounting and the old cycle
    # minimum differ; the optimization/workspace guidance must stay identical.
    candidate_workflow = workflow(candidate).replace(" --candidate <candidate-id>", "")
    candidate_workflow = candidate_workflow.replace(
        "candidate accounting is described below.", "failed calls still consume the evaluation budget."
    )
    legacy_workflow = "\n".join(
        line for line in workflow(legacy).split("\n") if not line.startswith("- A cycle counts only")
    )
    assert candidate_workflow == legacy_workflow
    assert "minimum cycle count" not in candidate
    assert "--candidate baseline" in candidate
    assert "restore" in candidate.lower()


def test_candidate_and_runtime_budgets_are_exclusive() -> None:
    with pytest.raises(ValueError, match="cannot both be set"):
        CodingAgentConfig(
            inference_base_url="https://inference.example.test/v1",
            model="model",
            evaluation_timeout_sec=60,
            candidate_count=4,
        )
    with pytest.raises(ValueError, match="Set candidate_count or"):
        CodingAgentConfig(
            inference_base_url="https://inference.example.test/v1",
            model="model",
            evaluation_timeout_sec=60,
            max_runtime_seconds=None,
        )
    config = CodingAgentConfig(
        inference_base_url="https://inference.example.test/v1",
        model="model",
        evaluation_timeout_sec=60,
        max_runtime_seconds=None,
        candidate_count=0,
    )
    assert config.candidate_count == 0


@pytest.mark.parametrize("staged_name", ["nooa-agent-authoring", "001-nooa-agent-authoring"])
def test_framework_skill_installation_preserves_names_for_current_and_legacy_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, staged_name: str
) -> None:
    manifest_path = _manifest(tmp_path)
    manifest = control._load_manifest(manifest_path)
    source = manifest_path.parent / "framework-skills" / staged_name
    source.mkdir(parents=True)
    (source / "SKILL.md").write_text("# Agent authoring\n")
    manifest.framework_skills_dirs = [source.relative_to(manifest_path.parent).as_posix()]
    home = tmp_path / "isolated-home"
    monkeypatch.setattr(Path, "home", lambda: home)

    control._install_framework_skills(manifest_path, manifest)

    assert (home / ".agents/skills/nooa-agent-authoring/SKILL.md").read_text() == "# Agent authoring\n"


def test_named_candidates_count_builds_not_measurements_or_source_hashes(tmp_path: Path) -> None:
    manifest_path = _manifest(tmp_path)
    manifest = control._load_manifest(manifest_path)
    source = manifest_path.parent / manifest.agent
    output = tmp_path / "output"
    output.mkdir()
    control._initialize_baseline(manifest_path, manifest, output, source)
    baseline = control._BaselineRecord.model_validate_json((output / control._BASELINE_FILE).read_text())
    baseline.status = "completed"
    control._write_baseline(output, baseline)
    assert control._register_candidate(output, source, 0, name="baseline") == source
    with pytest.raises(RuntimeError, match="budget exhausted"):
        control._register_candidate(output, source, 0, name="c1")
    (source / "main.py").write_text("invalid Python !")
    with pytest.raises(ValueError, match="build failed"):
        control._register_candidate(output, source, 2, name="c1")
    assert not control._candidate_snapshots(output)
    (source / "main.py").write_text("print('candidate')")
    first = control._register_candidate(output, source, 2, name="c1")
    assert control._register_candidate(output, source, 2, name="c1") == first
    second = control._register_candidate(output, source, 2, name="c2")
    assert first != second
    assert len(control._candidate_snapshots(output)) == 2
    (source / "main.py").write_text("print('changed')")
    with pytest.raises(ValueError, match="different source"):
        control._register_candidate(output, source, 2, name="c1")
    with pytest.raises(ValueError, match="reserved"):
        control._register_candidate(output, source, 2, name="baseline")
    assert len(control._candidate_snapshots(output)) == 2


@pytest.mark.asyncio
async def test_candidate_budget_counts_distinct_source_across_splits_and_failed_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = _manifest(tmp_path)
    manifest = control._load_manifest(manifest_path)
    assert manifest.coding_agent is not None
    manifest.coding_agent = manifest.coding_agent.model_copy(
        update={"candidate_count": 2, "max_evaluations": 2, "max_runtime_seconds": None}
    )
    manifest_path.write_text(manifest.model_dump_json())
    source = manifest_path.parent / manifest.agent
    output = tmp_path / "output"
    output.mkdir()
    control._initialize_baseline(manifest_path, manifest, output, source)
    baseline = control._BaselineRecord.model_validate_json((output / control._BASELINE_FILE).read_text())
    assert control._register_candidate(output, source, 2) == source
    (source / "main.py").write_text("# first candidate")
    with pytest.raises(RuntimeError, match="initial validation baseline"):
        control._register_candidate(output, source, 2)
    baseline.status = "completed"
    control._write_baseline(output, baseline)

    agents = tmp_path / "agents"
    agents.mkdir()
    candidate = agents / "agent-1"
    control.shutil.copytree(source, candidate)
    evaluator = Mock()
    evaluator._result_dir.return_value = output
    # Provenance means local validation succeeded and an evaluation request
    # could be attempted; a subsequent remote failure still consumes the slot.
    (output / "metadata.json").write_text("{}")
    evaluator.run = AsyncMock(
        side_effect=[RuntimeError("remote failure"), _complete_evaluation(), _complete_evaluation()]
    )
    monkeypatch.setattr(control, "AGENTS_ROOT", agents)
    monkeypatch.setattr(control, "_dataset", Mock(return_value=Dataset(id="validation", tasks=[Task(id="task-a")])))
    monkeypatch.setattr(control, "RemoteHarborOutcomeEvaluator", Mock(return_value=evaluator))
    with pytest.raises(RuntimeError, match="remote failure"):
        await control.evaluate("train", manifest_path=manifest_path, output=output)
    snapshots = control._candidate_snapshots(output)
    assert len(snapshots) == 1
    assert (snapshots[0] / "main.py").read_text() == "# first candidate"
    await control.evaluate("validation", manifest_path=manifest_path, output=output)
    assert len(control._candidate_snapshots(output)) == 1
    (candidate / "main.py").write_text("# second candidate")
    # The third evaluation is permitted despite the legacy two-call ceiling.
    await control.evaluate("train", manifest_path=manifest_path, output=output)
    assert len(control._candidate_snapshots(output)) == 2
    assert (snapshots[0] / "main.py").read_text() == "# first candidate"
    (candidate / "main.py").write_text("# third candidate")
    with pytest.raises(RuntimeError, match="candidate budget exhausted"):
        await control.evaluate("validation", manifest_path=manifest_path, output=output)
    assert evaluator.run.await_count == 3
    assert evaluator.run.call_args.args[0] == control._candidate_snapshots(output)[1]
    (candidate / "main.py").write_text("# first candidate")
    assert control._register_candidate(output, candidate, 2) == snapshots[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["archive", "submission"])
async def test_candidate_snapshot_uses_real_submission_contract_and_releases_local_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    manifest_path = _manifest(tmp_path)
    manifest = control._load_manifest(manifest_path)
    assert manifest.coding_agent is not None
    manifest.coding_agent = manifest.coding_agent.model_copy(update={"candidate_count": 1, "max_runtime_seconds": None})
    manifest_path.write_text(manifest.model_dump_json())
    source = manifest_path.parent / manifest.agent
    output = tmp_path / "output"
    output.mkdir()
    control._initialize_baseline(manifest_path, manifest, output, source)
    record = control._BaselineRecord.model_validate_json((output / control._BASELINE_FILE).read_text())
    record.status = "completed"
    control._write_baseline(output, record)
    agents = tmp_path / "agents"
    control.shutil.copytree(source, agents / "agent-1")
    (agents / "agent-1/main.py").write_text("# changed candidate")
    monkeypatch.setattr(control, "AGENTS_ROOT", agents)
    monkeypatch.setenv(remote_harbor.BRIDGE_TOKEN_ENV, "test-bridge-token-long-enough")
    requests: list[httpx.Request] = []

    def reject(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(503)

    def evaluator(
        options: RemoteHarborEvaluatorConfig, *, experiment_dir: Path
    ) -> remote_harbor.RemoteHarborOutcomeEvaluator:
        return remote_harbor.RemoteHarborOutcomeEvaluator(
            options, experiment_dir=experiment_dir, transport=httpx.MockTransport(reject)
        )

    monkeypatch.setattr(control, "RemoteHarborOutcomeEvaluator", evaluator)
    with monkeypatch.context() as local:
        local.setattr(
            remote_harbor,
            "create_directory_archive" if failure == "archive" else "EvaluationSubmission",
            Mock(side_effect=ValueError("local preflight failure")),
        )
        with pytest.raises(ValueError, match="local preflight failure"):
            await control.evaluate("validation", manifest_path=manifest_path, output=output)
    assert not requests
    assert not control._candidate_snapshots(output)
    state = control.evaluation_status(output)
    assert state["candidates_tried"] == 0
    assert state["candidate_slot_released"] is True

    # Retry through the actual archive builder and EvaluationSubmission schema.
    # An HTTP failure after validation is an attempted evaluation, so it counts.
    with pytest.raises(RuntimeError, match="HTTP 503"):
        await control.evaluate("validation", manifest_path=manifest_path, output=output)
    assert len(requests) == 1
    snapshot = control._candidate_snapshots(output)[0]
    assert snapshot == output / "coding-agent-candidates/candidate-0001/agent-1"
    metadata_path = next(output.glob("eval-and-optimize/results/*/agent-1-validation/metadata.json"))
    submission = EvaluationSubmission.model_validate_json(metadata_path.read_text())
    assert submission.candidate_label == "agent-1"
    assert submission.candidate.digest == control.transport_tree_digest(snapshot)
    assert control.evaluation_status(output)["candidates_tried"] == 1


def test_evaluator_options_use_manifest_settings_and_unique_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = control._load_manifest(_manifest(tmp_path))
    manifest.config.outcome_evaluator_config = {
        "n_attempts": 2,
        "n_concurrent_trials": 7,
        "agent_timeout_multiplier": 3.0,
        "evaluation_timeout_sec": 7200,
    }
    monkeypatch.setenv(control._BRIDGE_URL_ENV, "http://bridge.test")

    options = control._evaluator_options(manifest, output=tmp_path, split="train", invocation=3)

    assert options.n_attempts == 2
    assert options.n_concurrent_trials == 7
    assert options.agent_timeout_multiplier == 3.0
    assert options.evaluation_timeout_sec == 7200
    assert options.jobs_dir == tmp_path / "eval-and-optimize/results/agent-1-train-control-0003"
    assert options.job_name is None
    assert control._evaluator_options(
        manifest, output=tmp_path, split="train", invocation=3, name="revision-1"
    ).job_name == ("agent-1-train-candidate-revision-1")
    assert control._evaluator_options(manifest, output=tmp_path, split="train", invocation=None).job_name == (
        "agent-1-train-control-final"
    )


@pytest.mark.parametrize("name", ["", "../escape", "bad name", "x" * 256], ids=["empty", "path", "space", "long"])
def test_evaluation_name_rejects_invalid_values(name: str) -> None:
    with pytest.raises(ValueError, match="Evaluation name"):
        control._candidate_job_name("train", name)


def test_cli_passes_named_evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = EvaluationResult(id="named", aggregate_metrics={"reward": 0.5}, trials=[])
    evaluate = AsyncMock(return_value=result)
    monkeypatch.setattr(control, "_runtime_paths", lambda: (tmp_path / "manifest.json", tmp_path / "output"))
    monkeypatch.setattr(control, "_run_cli_evaluation", evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        ["experimenter-coding-agent-control", "evaluate", "train", "--name", "revision-1", "--candidate", "c1"],
    )

    control.main()

    assert evaluate.call_args.kwargs == {
        "manifest_path": tmp_path / "manifest.json",
        "output": tmp_path / "output",
        "name": "revision-1",
        "candidate_name": "c1",
    }
    assert evaluate.call_args.args == ("train",)


@pytest.mark.asyncio
async def test_cli_evaluation_forwards_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = EvaluationResult(id="named", aggregate_metrics={}, trials=[])
    evaluate = AsyncMock(return_value=result)
    monkeypatch.setattr(control, "evaluate", evaluate)

    assert (
        await control._run_cli_evaluation(
            "validation",
            manifest_path=tmp_path / "manifest.json",
            output=tmp_path,
            name="revision-1",
            candidate_name="c1",
        )
        == result
    )
    evaluate.assert_awaited_once_with(
        "validation", manifest_path=tmp_path / "manifest.json", output=tmp_path, name="revision-1", candidate_name="c1"
    )


def test_evaluation_lock_rejects_overlapping_evaluations(tmp_path: Path) -> None:
    with control._evaluation_lock(tmp_path, "train"):
        with pytest.raises(RuntimeError, match="experimenter-coding-agent-control status"):
            with control._evaluation_lock(tmp_path, "validation"):
                pytest.fail("overlapping evaluation unexpectedly acquired the lock")


def test_final_evaluation_waits_for_existing_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(control.fcntl, "flock", lambda _lock, flags: calls.append(flags))

    with control._evaluation_lock(tmp_path, "train", wait=True):
        pass

    assert calls == [control.fcntl.LOCK_EX, control.fcntl.LOCK_UN]


def test_routed_model_catalog_uses_bundled_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundled = {
        "models": [
            {
                "slug": "gpt-5.6-terra",
                "base_instructions": "pinned instructions",
                "context_window": 372_000,
                "supports_reasoning_summaries": True,
            }
        ]
    }
    monkeypatch.setattr(models, "bundled_model_catalog", lambda _: bundled)

    path = models.write_routed_model_catalog(
        tmp_path, "openai/openai/gpt-5.6-terra", supports_parallel_tool_calls=False
    )

    routed = json.loads(path.read_text())["models"]
    assert routed == [
        {
            **bundled["models"][0],
            "slug": "openai/openai/gpt-5.6-terra",
            "supports_parallel_tool_calls": False,
        }
    ]


def test_codex_config_uses_routed_model_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = control._load_manifest(_manifest(tmp_path))
    catalog = tmp_path / "model-catalog.json"
    catalog.write_text('{"models": []}\n', encoding="utf-8")
    monkeypatch.setattr(control, "write_routed_model_catalog", lambda *_args, **_kwargs: catalog)

    path = control._write_codex_config(tmp_path / "codex-home", manifest)

    config = tomlkit.parse(path.read_text())
    assert config["model"] == "openai/openai/gpt-5.6-terra"
    assert config["model_reasoning_effort"] == "high"
    assert config["model_catalog_json"] == str(catalog)
    assert config["features"]["goals"] is True
    assert config["allow_login_shell"] is False
    assert config["features"]["shell_snapshot"] is False


def test_initial_prompt_explains_iterative_workspace_and_budgets() -> None:
    config = CodingAgentConfig(
        inference_base_url="https://inference.example.test/v1",
        model="openai/openai/gpt-5.6-terra",
        max_runtime_seconds=28_800,
        evaluation_timeout_sec=7200,
        max_evaluations=100,
        min_optimization_cycles=4,
        target_validation_gain=0.15,
    )

    prompt = control._initial_prompt(config)

    assert "/workspace/agents/agent-1" in prompt
    assert "/workspace/agents/agent-0" in prompt
    assert "/workspace/tasks/train" in prompt
    assert "host Harbor Bridge" in prompt
    assert "experimenter-coding-agent-control status" in prompt
    assert "reward_metrics.including_errors" in prompt
    assert "trial_counts.errors" in prompt
    assert "command remains `in_progress`" in prompt
    assert "never finish your turn before its status" in prompt
    assert "call `create_goal`" in prompt
    assert "Do not set a token budget" in prompt
    assert "Keep that goal active across turns" in prompt
    assert "at least 4 distinct evidence-driven change-and-validation cycles" in prompt
    assert "A cycle counts only" in prompt
    assert "Re-running an unchanged candidate" in prompt
    assert "8 hours" in prompt
    assert "100 interactive evaluation calls" in prompt
    assert "Final automatic train and validation verification do not consume it" in prompt
    assert "initial measurement" in prompt
    assert "+0.15 absolute" in prompt
    assert "15 percentage points" in prompt
    assert "stopping conditions are conjunctive" in prompt
    assert "harness enforces the wall-clock deadline" in prompt


def test_initial_validation_result_rejects_unproven_legacy_history(tmp_path: Path) -> None:
    history = tmp_path / "coding-agent-evaluations"
    history.mkdir()
    (history / "0001-validation.json").write_text(_complete_evaluation().model_dump_json(), encoding="utf-8")

    with pytest.raises(RuntimeError, match="baseline"):
        control._initial_validation_result(tmp_path)


@pytest.mark.asyncio
async def test_interactive_evaluation_publishes_queryable_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    agents = tmp_path / "workspace" / "agents"
    (agents / "agent-1").mkdir(parents=True)
    output = tmp_path / "output"
    result = EvaluationResult(id="evaluation", aggregate_metrics={"reward": 0.5}, trials=[])
    observed: list[dict[str, object]] = []

    class Evaluator:
        async def run(self, *_args: object) -> EvaluationResult:
            observed.append(control.evaluation_status(output))
            return result

    monkeypatch.setattr(control, "AGENTS_ROOT", agents)
    monkeypatch.setattr(control, "_dataset", Mock(return_value=Dataset(id="train", tasks=[Task(id="task-a")])))
    options = Mock(return_value=RemoteHarborEvaluatorConfig(bridge_url="http://bridge.test"))
    monkeypatch.setattr(control, "_evaluator_options", options)
    monkeypatch.setattr(control, "RemoteHarborOutcomeEvaluator", Mock(return_value=Evaluator()))

    assert control.evaluation_status(output)["status"] == "idle"
    assert await control.evaluate("train", manifest_path=manifest, output=output) == result
    assert options.call_args.kwargs["invocation"] == 1

    assert observed == [{"status": "running", "split": "train", "invocation": 1}]
    assert control.evaluation_status(output) == {
        "status": "completed",
        "split": "train",
        "invocation": 1,
        "result": {
            "evaluation": "evaluation",
            "aggregate_metrics": {"reward": 0.5},
            "reward_metrics": {"including_errors": 0.5, "excluding_errors": 0.5},
            "trial_counts": {"total": 0, "completed": 0, "errors": 0},
            "trials": [],
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("run_profile", "attempts"), [("standard", 5), ("smoke", 1)])
async def test_named_evaluation_uses_candidate_key_and_rejects_invalid_names_before_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_profile: str, attempts: int
) -> None:
    manifest = _manifest(tmp_path)
    document = json.loads(manifest.read_text())
    document["config"]["outcome_evaluator_config"].update({"n_attempts": 5, "run_profile": run_profile})
    manifest.write_text(json.dumps(document))
    agents = tmp_path / "workspace" / "agents"
    (agents / "agent-1").mkdir(parents=True)
    output = tmp_path / "output"
    result = EvaluationResult(id="evaluation", aggregate_metrics={}, trials=[])

    class Evaluator:
        def __init__(self, options: RemoteHarborEvaluatorConfig, *, experiment_dir: Path) -> None:
            assert options.job_name == "agent-1-train-candidate-revision-1"
            assert experiment_dir == output

        async def run(self, *_args: object) -> EvaluationResult:
            return result

    monkeypatch.setattr(control, "AGENTS_ROOT", agents)
    monkeypatch.setattr(control, "_dataset", Mock(return_value=Dataset(id="train", tasks=[Task(id="task-a")])))
    monkeypatch.setattr(control, "RemoteHarborOutcomeEvaluator", Evaluator)
    monkeypatch.setenv(control._BRIDGE_URL_ENV, "http://bridge.test")

    with pytest.raises(ValueError, match="Evaluation name"):
        await control.evaluate("train", manifest_path=manifest, output=output, name="bad/name")
    assert not (output / ".coding-agent-evaluation-count").exists()
    assert await control.evaluate("train", manifest_path=manifest, output=output, name="revision-1") == result
    saved = EvaluationResult.model_validate_json((output / "coding-agent-evaluations/0001-train.json").read_text())
    assert saved.metadata["coding_agent"] == {
        "candidate": "agent-1",
        "revision": "revision-1",
        "task_ids": ["task-a"],
        "attempts": attempts,
    }
    assert saved.trials == result.trials
    assert saved.aggregate_metrics == result.aggregate_metrics
    assert result.metadata == {}  # Publication does not mutate evaluator/cache results.


@pytest.mark.asyncio
async def test_interactive_evaluation_publishes_cancellation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = _manifest(tmp_path)
    agents = tmp_path / "workspace" / "agents"
    (agents / "agent-1").mkdir(parents=True)
    output = tmp_path / "output"

    class Evaluator:
        async def run(self, *_args: object) -> EvaluationResult:
            raise asyncio.CancelledError

    monkeypatch.setattr(control, "AGENTS_ROOT", agents)
    monkeypatch.setattr(control, "_dataset", Mock(return_value=object()))
    monkeypatch.setattr(control, "_evaluator_options", Mock(return_value=object()))
    monkeypatch.setattr(control, "RemoteHarborOutcomeEvaluator", Mock(return_value=Evaluator()))

    with pytest.raises(asyncio.CancelledError):
        await control.evaluate("validation", manifest_path=manifest, output=output)

    assert control.evaluation_status(output) == {
        "status": "cancelled",
        "split": "validation",
        "invocation": 1,
        "error": None,
    }


@pytest.mark.asyncio
async def test_cli_evaluation_cancels_on_termination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def evaluate(*args: object, **kwargs: object) -> EvaluationResult:
        del args, kwargs
        started.set()
        try:
            await asyncio.Future()
            raise AssertionError("the pending evaluation unexpectedly completed")
        except asyncio.CancelledError:
            cancelled.set()
            raise

    loop = asyncio.get_running_loop()
    handlers: dict[signal.Signals, Callable[[], None]] = {}
    monkeypatch.setattr(control, "evaluate", evaluate)
    monkeypatch.setattr(loop, "add_signal_handler", lambda signum, callback: handlers.setdefault(signum, callback))
    monkeypatch.setattr(loop, "remove_signal_handler", lambda signum: handlers.pop(signum, None) is not None)
    task = asyncio.create_task(
        control._run_cli_evaluation("train", manifest_path=tmp_path / "run.json", output=tmp_path)
    )
    await started.wait()

    callback = handlers[signal.SIGTERM]
    assert callable(callback)
    callback()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("candidate_budget, prefer_baseline", [(None, False), (2, False), (2, True)])
@pytest.mark.parametrize("ethos", [None, "agent requirements/ETHOS.md"], ids=["no-ethos", "declared-ethos"])
async def test_control_runs_codex_and_writes_optimizer_compatible_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    candidate_budget: int | None,
    prefer_baseline: bool,
    ethos: str | None,
) -> None:
    manifest = _manifest(tmp_path)
    prepared = control._load_manifest(manifest)
    prepared.ethos = ethos
    ethos_contents = "ETHOS sentinel: preserve the agent's declared behavior."
    if ethos is not None:
        ethos_path = manifest.parent / ethos
        ethos_path.parent.mkdir(parents=True)
        ethos_path.write_text(ethos_contents, encoding="utf-8")
    assert prepared.coding_agent is not None
    prepared.coding_agent = prepared.coding_agent.model_copy(
        update={
            "candidate_count": candidate_budget,
            "max_runtime_seconds": None if candidate_budget is not None else 28800,
        }
    )
    manifest.write_text(prepared.model_dump_json())
    agents = tmp_path / "workspace" / "agents"
    output = tmp_path / "output"
    evaluation = _complete_evaluation()
    evaluate = AsyncMock(return_value=evaluation)
    executable = tmp_path / "runtime/bin/python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(sys.executable)
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    def run_codex(*args: object, **kwargs: object) -> tuple[str, str]:
        environment = cast(dict[str, str], kwargs["environment"])
        assert environment["PATH"] == f"{executable.parent}:/usr/bin:/bin"
        prompt = cast(str, kwargs["initial_prompt"])
        assert ethos_contents not in prompt
        if ethos is not None:
            assert f"read its ETHOS file at `{(manifest.parent / ethos).resolve()}`" in prompt
            assert "Before editing the agent" in prompt
            assert "preserve its requirements" in prompt
            assert "If you cannot read it, report the failure before proceeding." in prompt
        else:
            assert "ETHOS" not in prompt
        baseline_during_run = json.loads((output / "eval-and-optimize/candidates/agent-0.json").read_text())
        assert baseline_during_run["label"] == "agent-0"
        assert baseline_during_run["rewards"] == {}
        on_usage = cast(Callable[[TokenObservation], None], kwargs["on_usage"])
        on_usage(
            TokenObservation(
                id="codex:thread-1", model="model", input_tokens=10, output_tokens=2, source="Codex app-server"
            )
        )
        run_during_codex = json.loads((output / "eval-and-optimize/run.json").read_text())
        assert run_during_codex["usage"]["input_tokens"] == 10
        if candidate_budget is not None:
            assert kwargs["timeout"] is None
            record = control._BaselineRecord.model_validate_json((output / control._BASELINE_FILE).read_text())
            record.status = "completed"
            control._write_baseline(output, record)
            working = agents / "agent-1"
            for content in ("# preferred candidate", "# weaker candidate"):
                (working / "main.py").write_text(content)
                control._register_candidate(output, working, candidate_budget)
            (working / "main.py").write_text("print('baseline')\n" if prefer_baseline else "# preferred candidate")
        return "complete", "thread-1"

    run = Mock(side_effect=run_codex)
    monkeypatch.setattr(control, "AGENTS_ROOT", agents)
    monkeypatch.setattr(control, "evaluate", evaluate)
    monkeypatch.setattr(control, "bundled_codex_path", lambda: Path("/app/codex"))
    monkeypatch.setattr(control, "_run_codex_app_server", run)
    monkeypatch.setattr(control, "_initial_validation_result", Mock(return_value=evaluation))
    monkeypatch.setattr(
        control, "write_routed_model_catalog", lambda home, *_args, **_kwargs: home / "model-catalog.json"
    )

    summary = await control.run_control(manifest, output=output)

    assert ("Goal status complete" if candidate_budget is None else "tried 2 candidates") in summary
    command = run.call_args.args[0]
    assert command == ["/app/codex", "app-server", "--listen", "stdio://"]
    assert "/workspace/agents/agent-1" in run.call_args.kwargs["initial_prompt"]
    assert run.call_args.kwargs["cwd"] == agents / "agent-1"
    assert run.call_args.kwargs["log_path"] == output / "coding-agent" / "codex.jsonl"
    assert evaluate.await_count == 2
    winner = json.loads((output / "eval-and-optimize" / "candidates" / "agent-1.json").read_text())
    baseline = json.loads((output / "eval-and-optimize" / "candidates" / "agent-0.json").read_text())
    experiment = json.loads((output / "eval-and-optimize" / "run.json").read_text())
    assert experiment["id"] == baseline["run_id"] == winner["run_id"]
    assert experiment["status"] == "completed"
    assert experiment["summary"]
    assert experiment["progress_completed"] == experiment["progress_total"] == 1
    assert "workspace" not in experiment
    assert "id" not in baseline and "id" not in winner
    assert baseline["rewards"]["validation"]["metrics"]["reward"] == 0.5
    assert winner["rewards"]["validation"]["metrics"]["reward"] == 0.5
    assert experiment["winner_agent"] == "agent-1"
    assert experiment["runtime_metadata"]["codex_thread_id"] == "thread-1"
    assert experiment["runtime_metadata"]["codex_goal_status"] == "complete"
    if candidate_budget is not None:
        assert experiment["runtime_metadata"]["candidates_tried"] == 2
        assert (agents / "agent-1/main.py").read_text() == (
            "print('baseline')\n" if prefer_baseline else "# preferred candidate"
        )
    assert (agents / "agent-0" / "main.py").read_text() == "print('baseline')\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["incomplete", "blocked", "untried"])
async def test_candidate_budget_rejects_incomplete_runs_and_untried_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    manifest_path = _manifest(tmp_path)
    manifest = control._load_manifest(manifest_path)
    assert manifest.coding_agent is not None
    manifest.coding_agent = manifest.coding_agent.model_copy(update={"candidate_count": 1, "max_runtime_seconds": None})
    manifest_path.write_text(manifest.model_dump_json())
    output = tmp_path / "output"
    agents = tmp_path / "agents"

    def run_codex(*_args: object, **_kwargs: object) -> tuple[str, str]:
        record = control._BaselineRecord.model_validate_json((output / control._BASELINE_FILE).read_text())
        record.status = "completed"
        control._write_baseline(output, record)
        if failure != "incomplete":
            (agents / "agent-1/main.py").write_text("tried")
            control._register_candidate(output, agents / "agent-1", 1)
        if failure == "untried":
            (agents / "agent-1/main.py").write_text("untried")
        return ("blocked" if failure == "blocked" else "complete"), "thread-1"

    evaluate = AsyncMock(return_value=_complete_evaluation())
    monkeypatch.setattr(control, "AGENTS_ROOT", agents)
    monkeypatch.setattr(control, "evaluate", evaluate)
    monkeypatch.setattr(control, "_write_codex_config", Mock())
    monkeypatch.setattr(control, "_run_codex_app_server", run_codex)
    monkeypatch.setattr(control, "_initial_validation_result", Mock(return_value=_complete_evaluation()))
    with pytest.raises(RuntimeError, match="untried source" if failure == "untried" else "candidate budget"):
        await control.run_control(manifest_path, output=output)
    evaluate.assert_not_called()
    run = json.loads((output / "eval-and-optimize/run.json").read_text())
    assert run["status"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["orphan", "corrupt", "completed", "interrupted"])
async def test_control_rejects_existing_state_without_artifact_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"
    checkpoint = output / "eval-and-optimize"
    checkpoint.mkdir(parents=True)
    if state == "orphan":
        (checkpoint / "candidates").mkdir()
        (checkpoint / "candidates" / "agent-0.json").write_text("{}", encoding="utf-8")
    elif state == "corrupt":
        (checkpoint / "run.json").write_text("{", encoding="utf-8")
    else:
        (checkpoint / "run.json").write_text(
            json.dumps(
                {
                    "id": "saved-run",
                    "agent": "source",
                    "strategy": "coding-agent-control",
                    "status": "completed" if state == "completed" else "running",
                }
            ),
            encoding="utf-8",
        )
    (checkpoint / "OPTIMIZATION.md").write_text("preserve report", encoding="utf-8")
    agents = tmp_path / "agents"
    agents.mkdir()
    (agents / "source.py").write_text("preserve source", encoding="utf-8")
    monkeypatch.setattr(control, "AGENTS_ROOT", agents)
    codex = Mock()
    monkeypatch.setattr(control, "_run_codex_app_server", codex)

    def snapshot() -> dict[str, bytes | None]:
        return {
            str(path.relative_to(tmp_path)): path.read_bytes() if path.is_file() else None
            for path in tmp_path.rglob("*")
        }

    before = snapshot()
    with pytest.raises(ValueError):
        await control.run_control(manifest, output=output)
    assert snapshot() == before
    codex.assert_not_called()


@pytest.mark.asyncio
async def test_control_reconciles_usage_and_marks_failed_run_on_codex_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"
    monkeypatch.setattr(control, "AGENTS_ROOT", tmp_path / "workspace" / "agents")
    monkeypatch.setattr(control, "bundled_codex_path", lambda: Path("/app/codex"))
    monkeypatch.setattr(
        control, "write_routed_model_catalog", lambda home, *_args, **_kwargs: home / "model-catalog.json"
    )

    def fail_codex(*args: object, **kwargs: object) -> None:
        log_path = kwargs["log_path"]
        assert isinstance(log_path, Path)
        log_path.write_text(
            json.dumps(
                {
                    "method": "thread/tokenUsage/updated",
                    "params": {
                        "threadId": "thread-1",
                        "tokenUsage": {"total": {"inputTokens": 10, "cachedInputTokens": 3, "outputTokens": 2}},
                    },
                }
            )
            + "\n"
        )
        raise RuntimeError("Codex exited")

    monkeypatch.setattr(control, "_run_codex_app_server", fail_codex)

    with pytest.raises(RuntimeError, match="Codex exited"):
        await control.run_control(manifest, output=output)

    run = json.loads((output / "eval-and-optimize" / "run.json").read_text())
    assert run["status"] == "failed"
    assert run["usage"]["input_tokens"] == 10
    assert (output / "eval-and-optimize/candidates/agent-0.json").is_file()
    assert (output / "eval-and-optimize/candidates/agent-1.json").is_file()


@pytest.mark.asyncio
async def test_control_evaluates_current_candidate_when_time_budget_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    agents = tmp_path / "workspace" / "agents"
    output = tmp_path / "output"
    evaluation = _complete_evaluation()
    evaluate = AsyncMock(return_value=evaluation)
    monkeypatch.setattr(control, "AGENTS_ROOT", agents)
    monkeypatch.setattr(control, "evaluate", evaluate)
    monkeypatch.setattr(control, "bundled_codex_path", lambda: Path("/app/codex"))
    monkeypatch.setattr(control, "_initial_validation_result", Mock(return_value=evaluation))
    monkeypatch.setattr(control, "_run_codex_app_server", Mock(return_value=("timeLimit", "thread-1")))
    monkeypatch.setattr(
        control, "write_routed_model_catalog", lambda home, *_args, **_kwargs: home / "model-catalog.json"
    )

    summary = await control.run_control(manifest, output=output)

    assert "reached its time budget" in summary
    assert evaluate.await_count == 2
    experiment = json.loads((output / "eval-and-optimize" / "run.json").read_text())
    assert experiment["status"] == "completed"
    assert experiment["winner_agent"] == "agent-1"


@pytest.mark.asyncio
async def test_control_marks_failed_run_when_post_codex_evaluation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"
    agents = tmp_path / "workspace" / "agents"
    evaluation = _complete_evaluation()
    monkeypatch.setattr(control, "AGENTS_ROOT", agents)
    monkeypatch.setattr(control, "bundled_codex_path", lambda: Path("/app/codex"))
    monkeypatch.setattr(
        control, "write_routed_model_catalog", lambda home, *_args, **_kwargs: home / "model-catalog.json"
    )
    monkeypatch.setattr(control, "_initial_validation_result", Mock(return_value=evaluation))
    monkeypatch.setattr(control, "_run_codex_app_server", Mock(return_value=("complete", "thread-1")))
    monkeypatch.setattr(control, "evaluate", AsyncMock(side_effect=RuntimeError("evaluation failed")))

    with pytest.raises(RuntimeError, match="evaluation failed"):
        await control.run_control(manifest, output=output)

    run = json.loads((output / "eval-and-optimize" / "run.json").read_text())
    assert run["status"] == "failed"
    assert (output / "eval-and-optimize/candidates/agent-0.json").is_file()
    assert (output / "eval-and-optimize/candidates/agent-1.json").is_file()


@pytest.mark.parametrize("candidate_budget", [None, 1])
def test_app_server_keeps_one_thread_open_for_native_goal_continuations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, candidate_budget: int | None
) -> None:
    thread_id = "01a0a09b-aede-7a21-888a-7ef32079cd59"
    messages = [
        {"id": 1, "result": {}},
        {"id": 2, "result": {"thread": {"id": thread_id}}},
        {"id": 3, "result": {"turn": {"id": "turn-1"}}},
        {
            "method": "thread/tokenUsage/updated",
            "params": {
                "threadId": thread_id,
                "tokenUsage": {"total": {"inputTokens": 100, "cachedInputTokens": 40, "outputTokens": 10}},
            },
        },
        {
            "method": "thread/goal/updated",
            "params": {"threadId": thread_id, "goal": {"status": "active" if candidate_budget is None else "complete"}},
        },
        {
            "method": "turn/completed",
            "params": {"threadId": thread_id, "turn": {"id": "turn-1", "status": "completed"}},
        },
        {
            "method": "turn/started",
            "params": {"threadId": thread_id, "turn": {"id": "turn-2", "status": "inProgress"}},
        },
        {
            "method": "thread/goal/updated",
            "params": {"threadId": thread_id, "goal": {"status": "complete"}},
        },
        {
            "method": "turn/completed",
            "params": {"threadId": thread_id, "turn": {"id": "turn-2", "status": "completed"}},
        },
    ]

    class FakeProcess:
        pid = 123

        def __init__(self) -> None:
            self.stdin = io.StringIO()
            self.stdout = io.StringIO("".join(json.dumps(message) + "\n" for message in messages))
            self.stderr = io.StringIO()

        def poll(self) -> None:
            return None

        def wait(self, timeout: int | None = None) -> int:
            del timeout
            return 0

    process = FakeProcess()
    monkeypatch.setattr(control.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(control, "_terminate_process", Mock())
    snapshots = Mock(side_effect=[[], [tmp_path / "snapshot"]])
    monkeypatch.setattr(control, "_candidate_snapshots", snapshots)

    observed_usage = []
    status, actual_thread_id = control._run_codex_app_server(
        ["/app/codex", "app-server", "--listen", "stdio://"],
        cwd=tmp_path,
        environment={},
        initial_prompt="Improve this agent.",
        timeout=60 if candidate_budget is None else None,
        log_path=tmp_path / "codex.jsonl",
        on_usage=observed_usage.append,
        usage_model="test-model",
        candidate_budget=candidate_budget,
        candidate_output=tmp_path,
    )

    assert (status, actual_thread_id) == ("complete", thread_id)
    assert observed_usage[0].input_tokens == 100
    requests = [json.loads(line) for line in process.stdin.getvalue().splitlines()]
    expected = [
        "initialize",
        "initialized",
        "thread/start",
        "turn/start",
    ]
    if candidate_budget is not None:
        expected.append("turn/start")
        assert "Only 0/1 candidate slots" in requests[-1]["params"]["input"][0]["text"]
        assert snapshots.call_count == 2
    assert [request.get("method") for request in requests] == expected
