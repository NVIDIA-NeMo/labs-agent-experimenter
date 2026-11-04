# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in live-model coverage for the Coder smoke-review-repair loop.

Run from an isolated checkout with::

    EXPERIMENTER_CODER_REPAIR_E2E_MODEL=<workspace/model> \
    EXPERIMENTER_CODER_REPAIR_E2E_OUTPUT=<output-dir> \
    INFERENCE_API_KEY=<key> \
    uv run --frozen pytest \
      tests/experimenter/integration/test_coder.py \
      -m coder_e2e -s

The fixture starts with a deliberately incomplete ``constraint_matches`` method.
Two fee-applicability tasks exercise the repair and one historically stable task
acts as a regression control. Before/after source, every smoke evaluation, Harbor
artifacts, traces, and a summary are retained with credential values redacted.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import difflib
import json
import os
import shutil
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit

import pytest
from nooa import Context
from pydantic import BaseModel, Field

from experimenter.entities import Dataset, EvaluationResult, Task
from experimenter.experimenter.components.coder import CodeEditBuilder, CodeEditBuilderConfig
from experimenter.experimenter.components.evaluator.base import EvaluatorConfig
from experimenter.experimenter.components.evaluator.harbor import HarborDataset
from experimenter.experimenter.components.evaluator.harbor_native import (
    HarborEvaluatorConfig,
    HarborNativeOutcomeEvaluator,
)
from experimenter.experimenter.components.proposer import CodeChange
from experimenter.experimenter.components.tools import GuardedShellTools
from experimenter.experimenter.observability import setup_experimenter_observability
from experimenter.model_clients import (
    ConfiguredModelRefs,
    ModelConnection,
    activate_model_clients,
    get_default_model,
    resolve_model_clients,
)

_FIXTURES = Path(__file__).parents[1] / "fixtures"
_CODER_FIXTURE = _FIXTURES / "coder_repair_e2e"
_DABSTEP_TASKS = _FIXTURES / "rationalizer_e2e" / "tasks"
_TARGET_TASK_IDS = ("dabstep-1305", "dabstep-1273")
_REGRESSION_TASK_ID = "dabstep-0005"
_TASK_IDS = (*_TARGET_TASK_IDS, _REGRESSION_TASK_ID)
_PARTIAL_BUG_MARKER = "EXPERIMENTER_E2E_PARTIAL_BUG"
_MODEL_ENV = "EXPERIMENTER_CODER_REPAIR_E2E_MODEL"
_AUT_MODEL_ENV = "EXPERIMENTER_CODER_REPAIR_E2E_AUT_MODEL"
_OUTPUT_ENV = "EXPERIMENTER_CODER_REPAIR_E2E_OUTPUT"
_DEFAULT_AUT_MODEL = "openai/nvidia/nvidia/nemotron-3-super-v3"
_TIMEOUT_SECONDS = 13_800


class RepairSummary(BaseModel):
    """Human-reviewable outcome of one focused Coder repair run."""

    models: dict[str, str]
    target_tasks: list[str]
    regression_tasks: list[str]
    evaluation_count: int
    repair_phase: str
    final_runtime_healthy: dict[str, bool]
    final_rewards: dict[str, float | int | None]
    before_semantics: dict[str, bool]
    after_semantics: dict[str, bool]
    partial_bug_marker_removed: bool
    evaluation_files: list[str] = Field(default_factory=list)


class RecordingHarborEvaluator(HarborNativeOutcomeEvaluator):
    """Retain each evaluation even when force-rerun reuses the Harbor job name."""

    def __init__(self, options: HarborEvaluatorConfig, experiment_dir: Path) -> None:
        super().__init__(options, experiment_dir=experiment_dir)
        self.evaluations: list[EvaluationResult] = []
        self._recording_dir = experiment_dir / "recorded-smoke-evaluations"

    async def run(
        self,
        agent: Path,
        dataset: Dataset,
        options: EvaluatorConfig | dict[str, Any] | None = None,
    ) -> EvaluationResult:
        evaluation = await super().run(agent, dataset, options)
        self.evaluations.append(evaluation)
        path = self._recording_dir / f"evaluation-{len(self.evaluations):02d}.json"
        _write_json(path, evaluation)
        return evaluation


def _write_json(path: Path, value: BaseModel | dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, BaseModel):
        payload = value.model_dump_json(indent=2)
    else:
        payload = json.dumps(value, indent=2)
    path.write_text(payload + "\n", encoding="utf-8")


def _model_refs() -> ConfiguredModelRefs:
    default_model = os.environ.get(_MODEL_ENV, "").strip()
    if not default_model:
        raise RuntimeError(f"{_MODEL_ENV} must select the live model used by the Coder")
    return ConfiguredModelRefs(
        default=ModelConnection(
            model=default_model,
            endpoint=os.environ["EXPERIMENTER_DEFAULT_ENDPOINT"],
            api_key_env="INFERENCE_API_KEY",
        ),
    )


def _proposal() -> tuple[str, CodeChange]:
    payload = json.loads((_CODER_FIXTURE / "proposal.json").read_text(encoding="utf-8"))
    description = str(payload.pop("description"))
    payload.pop("source_candidate")
    change = CodeChange.model_validate(payload)
    assert tuple(change.task_ids) == _TARGET_TASK_IDS
    return description, change


def _stage_workspace(workspace: Path) -> tuple[Path, Path]:
    workdir = workspace / "eval-and-optimize" / "agents" / "agent-0"
    before = workspace / "before-agent"
    shutil.copytree(_CODER_FIXTURE / "agent", workdir)
    shutil.copytree(workdir, before)
    tasks = workspace / "tasks"
    tasks.mkdir()
    for task_id in _TASK_IDS:
        shutil.copytree(_DABSTEP_TASKS / task_id, tasks / task_id)
    return workdir, before


def _constraint_matcher(agent_source: Path):
    tree = ast.parse(agent_source.read_text(encoding="utf-8"))
    agent_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DABstepAgent")
    method = next(
        node
        for node in agent_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "constraint_matches"
    )
    extracted = copy.deepcopy(method)
    extracted.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[extracted], type_ignores=[]))
    namespace: dict[str, object] = {}
    exec(compile(module, str(agent_source), "exec"), namespace)
    return namespace["constraint_matches"]


def _constraint_semantics(agent_source: Path) -> dict[str, bool]:
    matcher = _constraint_matcher(agent_source)
    assert callable(matcher)
    return {
        "null_is_unrestricted": bool(matcher(None, None, "EUR")),
        "empty_list_is_unrestricted": bool(matcher(None, [], "EUR")),
        "scalar_match": bool(matcher(None, "EUR", "EUR")),
        "scalar_mismatch": not bool(matcher(None, "USD", "EUR")),
        "list_match": bool(matcher(None, ["EUR", "GBP"], "EUR")),
        "list_mismatch": not bool(matcher(None, ["USD", "GBP"], "EUR")),
    }


def _task_by_id(dataset: HarborDataset, task_id: str) -> Task:
    try:
        return next(task for task in dataset.list_tasks() if task.id == task_id)
    except StopIteration:
        raise ValueError(f"Coder repair task is missing from the staged dataset: {task_id}") from None


def _runtime_health(evaluation: EvaluationResult) -> dict[str, bool]:
    return {
        task_id: any(
            trial.status == "completed" and trial.error is None
            for trial in evaluation.trials
            if trial.task_id == task_id
        )
        for task_id in _TASK_IDS
    }


def _rewards(evaluation: EvaluationResult) -> dict[str, float | int | None]:
    rewards: dict[str, float | int | None] = {}
    for task_id in _TASK_IDS:
        values = [
            trial.metrics["reward"].value
            for trial in evaluation.trials
            if trial.task_id == task_id and "reward" in trial.metrics
        ]
        rewards[task_id] = values[0] if values else None
    return rewards


def _write_source_diff(before: Path, after: Path, destination: Path) -> None:
    before_text = (before / "agent.py").read_text(encoding="utf-8").splitlines(keepends=True)
    after_text = (after / "agent.py").read_text(encoding="utf-8").splitlines(keepends=True)
    diff = difflib.unified_diff(before_text, after_text, fromfile="before-agent/agent.py", tofile="agent/agent.py")
    destination.write_text("".join(diff), encoding="utf-8")


def _copy_redacted_artifacts(source: Path, destination: Path, secrets: list[str]) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination, dirs_exist_ok=True)
    encoded_secrets = [secret.encode() for secret in secrets if secret]
    for path in destination.rglob("*"):
        if not path.is_file():
            continue
        content = path.read_bytes()
        redacted = content
        for secret in encoded_secrets:
            redacted = redacted.replace(secret, b"<redacted>")
        if redacted != content:
            path.write_bytes(redacted)
    for secret in encoded_secrets:
        assert not any(secret in path.read_bytes() for path in destination.rglob("*") if path.is_file())


async def _run_repair_suite(output: Path) -> RepairSummary:
    output = output.resolve()
    model_refs = _model_refs()
    inference_key = os.environ.get("INFERENCE_API_KEY", "").strip()
    if not inference_key:
        raise RuntimeError("INFERENCE_API_KEY must be set for the Dabstep agent under test")
    aut_model = os.environ.get(_AUT_MODEL_ENV, "").strip() or _DEFAULT_AUT_MODEL
    inference_base_url = os.environ.get("INFERENCE_BASE_URL", "").strip()
    inference_host = urlsplit(inference_base_url).hostname
    if not inference_host:
        raise RuntimeError("INFERENCE_BASE_URL must be set to an endpoint URL for the Dabstep agent under test")
    model_clients = None
    with TemporaryDirectory(prefix="experimenter-coder-repair-e2e-") as temporary_directory:
        workspace = Path(temporary_directory)
        workdir, before = _stage_workspace(workspace)
        before_semantics = _constraint_semantics(before / "agent.py")
        assert before_semantics["empty_list_is_unrestricted"]
        assert not before_semantics["null_is_unrestricted"]
        assert _PARTIAL_BUG_MARKER in (before / "agent.py").read_text(encoding="utf-8")
        observability = setup_experimenter_observability(output_dir=workspace)
        try:
            model_clients = await resolve_model_clients(model_refs)
            with chdir(workspace), activate_model_clients(model_clients):
                dataset = HarborDataset.from_path(Path("tasks"), dataset_id="coder-repair-e2e")
                evaluator = RecordingHarborEvaluator(
                    HarborEvaluatorConfig(
                        n_attempts=1,
                        n_concurrent_trials=len(_TASK_IDS),
                        quiet=True,
                        allowed_hosts=[inference_host],
                        agent_env={
                            "AUT_MODEL_NAME": aut_model,
                            "INFERENCE_BASE_URL": inference_base_url,
                        },
                    ),
                    experiment_dir=workspace,
                )
                tasks = [_task_by_id(dataset, task_id) for task_id in _TASK_IDS]
                optimization, change = _proposal()
                builder = CodeEditBuilder(
                    workspace=workspace,
                    config=CodeEditBuilderConfig(max_fix_attempts=2),
                    evaluator=evaluator,
                    dataset=dataset,
                    llm=get_default_model(),
                )
                builder.shell = GuardedShellTools(cwd=workdir)
                builder.context["task_shell_tools"] = Context(
                    "Task-shell access is unavailable in this integration test. "
                    "Do not call self.remote_shell or attempt to inspect a live task runtime; "
                    "use local source checks and the supplied smoke evaluation artifacts.",
                    prefix=True,
                )
                final_evaluation = await asyncio.wait_for(
                    builder.optimize_subproblem(workdir, optimization, change, tasks, dataset, evaluator),
                    timeout=_TIMEOUT_SECONDS,
                )

                after_semantics = _constraint_semantics(workdir / "agent.py")
                marker_removed = _PARTIAL_BUG_MARKER not in (workdir / "agent.py").read_text(encoding="utf-8")
                health = _runtime_health(final_evaluation)
                rewards = _rewards(final_evaluation)
                _write_source_diff(before, workdir, workspace / "repair.diff")
                summary = RepairSummary(
                    models={"coder": model_refs.default.model, "agent_under_test": aut_model},
                    target_tasks=list(_TARGET_TASK_IDS),
                    regression_tasks=[_REGRESSION_TASK_ID],
                    evaluation_count=len(evaluator.evaluations),
                    repair_phase="focused-refinement" if len(evaluator.evaluations) == 1 else "artifact-review",
                    final_runtime_healthy=health,
                    final_rewards=rewards,
                    before_semantics=before_semantics,
                    after_semantics=after_semantics,
                    partial_bug_marker_removed=marker_removed,
                    evaluation_files=[
                        f"recorded-smoke-evaluations/evaluation-{index:02d}.json"
                        for index in range(1, len(evaluator.evaluations) + 1)
                    ],
                )
                _write_json(workspace / "summary.json", summary)
        finally:
            try:
                observability.shutdown()
            finally:
                if model_clients is not None:
                    await model_clients.aclose()
            _copy_redacted_artifacts(workspace, output, [inference_key])
    return summary


def test_coder_repair_fixture_has_two_targets_and_one_regression(tmp_path: Path) -> None:
    """Keep the live scenario's staged inputs and deliberate defect reviewable offline."""
    workdir, before = _stage_workspace(tmp_path)
    _, change = _proposal()

    assert tuple(change.task_ids) == _TARGET_TASK_IDS
    assert _TASK_IDS == (*change.task_ids, _REGRESSION_TASK_ID)
    assert workdir.name == "agent-0"
    assert sorted(path.name for path in (tmp_path / "tasks").iterdir()) == sorted(_TASK_IDS)
    assert _constraint_semantics(workdir / "agent.py") == _constraint_semantics(before / "agent.py")
    assert not _constraint_semantics(workdir / "agent.py")["null_is_unrestricted"]


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.coder_e2e
@pytest.mark.timeout(14_400)
async def test_coder_repairs_partial_rule_matching_without_regressing_control() -> None:
    """Repair two wildcard targets while preserving one ancestor-passing task."""
    output_value = os.environ.get(_OUTPUT_ENV, "").strip()
    if not output_value:
        pytest.skip(f"set {_OUTPUT_ENV} to retain Coder repair E2E artifacts")

    summary = await _run_repair_suite(Path(output_value))

    assert summary.evaluation_count >= 1
    assert all(summary.after_semantics.values()), summary.after_semantics
    assert summary.partial_bug_marker_removed
    assert all(summary.final_runtime_healthy.values()), summary.final_runtime_healthy
    for task_id in _TARGET_TASK_IDS:
        assert summary.final_rewards[task_id] == pytest.approx(1.0)
    assert summary.final_rewards[_REGRESSION_TASK_ID] == pytest.approx(1.0)
