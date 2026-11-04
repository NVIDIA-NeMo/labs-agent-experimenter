# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in, live-model end-to-end quality coverage for the Rationalizer.

Run with::

    EXPERIMENTER_RATIONALIZER_E2E_MODEL=<workspace/model> \
    EXPERIMENTER_RATIONALIZER_E2E_OUTPUT=<artifact-directory> \
    uv run --frozen pytest \
      tests/experimenter/integration/test_rationalizer.py \
      -m rationalizer_e2e

The test retains generated rationales, reviews, the staged workspace, and JSONL
traces in a separate artifact subdirectory for each task.
"""

import asyncio
import os
import shutil
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import pytest
from nooa import Agent, PredictStrategy, strategy
from nooa.config import PredictConfig
from pydantic import BaseModel, Field, computed_field

from experimenter.entities import ResourceRef, Task, local_path_from_uri
from experimenter.experimenter.components.evaluator.harbor import HarborDataset
from experimenter.experimenter.components.evaluator.harbor_native import (
    HarborEvaluatorConfig,
    HarborNativeOutcomeEvaluator,
)
from experimenter.experimenter.components.rationale import Rationale
from experimenter.experimenter.components.rationalizer import Rationalizer
from experimenter.experimenter.observability import setup_experimenter_observability
from experimenter.model_clients import (
    ConfiguredModelRefs,
    ModelConnection,
    activate_model_clients,
    get_default_model,
    resolve_model_clients,
)

_FIXTURES = Path(__file__).parents[1] / "fixtures" / "rationalizer_e2e"
_TAU2_ETHOS = _FIXTURES / "tau2-ethos.md"
_MODEL_ENV = "EXPERIMENTER_RATIONALIZER_E2E_MODEL"
_TASK_IDS_ENV = "EXPERIMENTER_RATIONALIZER_E2E_TASK_IDS"
_OUTPUT_ENV = "EXPERIMENTER_RATIONALIZER_E2E_OUTPUT"
_TASK_TIMEOUT_SECONDS = 7_200
_PASSING_SCORE = 80
_MINIMUM_DIMENSION_SCORE = 60


class RationaleQuality(BaseModel):
    """Semantic comparison between a generated and human-authored rationale."""

    correctness: int = Field(ge=0, le=100, description="Correctness score from 0 to 100.")
    completeness: int = Field(ge=0, le=100, description="Completeness score from 0 to 100.")
    readability: int = Field(ge=0, le=100, description="Readability score from 0 to 100.")
    findings: list[str] = Field(
        default_factory=list,
        description="Concrete discrepancies supporting deductions from a perfect score.",
    )

    @computed_field
    @property
    def score(self) -> int:
        """Return the rounded, equally weighted quality score."""
        return round((self.correctness + self.completeness + self.readability) / 3)

    @computed_field
    @property
    def passed(self) -> bool:
        """Whether the rationale meets the E2E quality bar."""
        dimensions = (self.correctness, self.completeness, self.readability)
        return self.score >= _PASSING_SCORE and min(dimensions) >= _MINIMUM_DIMENSION_SCORE


class RunSummary(BaseModel):
    """Models and per-task quality outcomes for one E2E run."""

    models: dict[str, str]
    tasks: dict[str, RationaleQuality] = Field(default_factory=dict)


class RationaleReviewer(Agent):
    """Judge a generated rationale against an expert-authored reference."""

    @strategy(PredictStrategy(config=PredictConfig(max_retries=4, temperature=0.0)))
    async def review(
        self,
        task_instruction: str,
        expected_rationale: str,
        actual_rationale: str,
    ) -> RationaleQuality:  # ty: ignore[empty-body]
        """Judge correctness, completeness, and readability independently.

        Treat the expert rationale as a semantic reference, not an exact-text
        snapshot. Accept different commands, wording, and step counts only when
        the generated rationale contains every salient point from the reference
        and reaches the same conclusion through equivalent reasoning.

        Score each dimension independently from 0 to 100. Correctness measures
        whether the result and causal reasoning are valid. Completeness measures
        whether all material requirements and distinctions needed to support the
        result are present. Readability measures whether the trajectory is ordered,
        concise, and easy to follow, with motivated actions and useful observations.
        Reserve 90-100 for excellent rationales, 80-89 for good rationales with only
        minor issues, 60-79 for material but repairable issues, and 0-59 for major
        errors or omissions. Add concrete, actionable discrepancies to findings for
        every deduction, or return an empty list for three perfect scores.
        """
        ...


def _model_refs() -> ConfiguredModelRefs:
    default_model = os.environ.get(_MODEL_ENV, "").strip()
    if not default_model:
        raise RuntimeError(f"{_MODEL_ENV} must select the model used by the Rationalizer")
    return ConfiguredModelRefs(
        default=ModelConnection(
            model=default_model,
            endpoint=os.environ["EXPERIMENTER_DEFAULT_ENDPOINT"],
            api_key_env="INFERENCE_API_KEY",
        ),
    )


def _fixture_task_ids() -> tuple[str, ...]:
    task_ids = tuple(sorted(path.name for path in (_FIXTURES / "tasks").iterdir() if path.is_dir()))
    configured = os.environ.get(_TASK_IDS_ENV, "").strip()
    if not configured:
        return task_ids
    selected = tuple(item.strip() for item in configured.split(",") if item.strip())
    unknown = sorted(set(selected) - set(task_ids))
    if unknown:
        raise ValueError(f"Unknown Rationalizer E2E task IDs: {unknown}")
    return selected


def _task_by_id(dataset: HarborDataset, task_id: str) -> Task:
    try:
        return next(task for task in dataset.list_tasks() if task.id == task_id)
    except StopIteration:
        raise ValueError(f"Rationalizer E2E task is missing from the staged dataset: {task_id}") from None


def _stage_ethos(workspace: Path, task_id: str) -> Path | None:
    """Stage the matching agent contract when the fixture has one."""
    if not task_id.startswith("tau2-"):
        return None
    ethos = workspace / "ETHOS.md"
    shutil.copy2(_TAU2_ETHOS, ethos)
    return ethos


def _task_allowed_hosts(task_id: str) -> list[str]:
    """Allow Tau containers to reach their configured inference endpoint."""
    if not task_id.startswith("tau2-"):
        return []
    host = urlparse(os.environ.get("INFERENCE_BASE_URL", "")).hostname
    if not host:
        raise RuntimeError("INFERENCE_BASE_URL must be set to an endpoint URL for the Tau rationalizer task")
    return [host]


def _relative_resource(resource: ResourceRef, base: Path) -> ResourceRef:
    """Replace a local resource URI with a path relative to the test process."""
    if urlparse(resource.uri).scheme not in ("", "file"):
        return resource
    relative_uri = os.path.relpath(local_path_from_uri(resource.uri).resolve(), start=base)
    return resource.model_copy(update={"uri": relative_uri})


def _task_with_relative_paths(task: Task, base: Path) -> Task:
    """Keep task paths portable and avoid exposing host paths to the agent."""
    task_uri = os.path.relpath(local_path_from_uri(task.uri).resolve(), start=base)
    resources = {name: _relative_resource(resource, base) for name, resource in task.resources.items()}
    metric_specs = {
        name: spec.model_copy(update={"ref": _relative_resource(spec.ref, base)}) if spec.ref else spec
        for name, spec in task.metric_specs.items()
    }
    return task.model_copy(update={"uri": task_uri, "resources": resources, "metric_specs": metric_specs})


def _write_json(path: Path, value: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _quality_failures(summary: RunSummary) -> dict[str, dict[str, object]]:
    return {
        task_id: quality.model_dump(mode="json") for task_id, quality in summary.tasks.items() if not quality.passed
    }


async def _run_quality_suite(fixtures: Path, output: Path, task_id: str) -> RunSummary:
    fixtures = fixtures.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    observability = setup_experimenter_observability(output_dir=output)
    model_refs = _model_refs()
    model_clients = None
    summary = RunSummary(models={"rationalizer": model_refs.default.model})
    _write_json(output / "summary.json", summary)
    with TemporaryDirectory(prefix="experimenter-rationalizer-e2e-") as temporary_directory:
        workspace = Path(temporary_directory)
        shutil.copytree(fixtures / "tasks", workspace / "tasks")
        shutil.copytree(fixtures / "expected", workspace / "expected")
        ethos = _stage_ethos(workspace, task_id)
        try:
            model_clients = await resolve_model_clients(model_refs)
            with chdir(workspace):
                dataset = HarborDataset.from_path(Path("tasks"), dataset_id="rationalizer-e2e")
                evaluator = HarborNativeOutcomeEvaluator(
                    HarborEvaluatorConfig(
                        n_concurrent_trials=1,
                        quiet=True,
                        allowed_hosts=_task_allowed_hosts(task_id),
                    ),
                    experiment_dir=output,
                )
                dependency_context = evaluator.dependency_context_for(dataset)
                with activate_model_clients(model_clients):
                    reviewer = RationaleReviewer(llm=get_default_model())
                    task = _task_with_relative_paths(_task_by_id(dataset, task_id), workspace)
                    expected_path = Path("expected") / f"{task.id}.json"
                    expected = Rationale.model_validate_json(expected_path.read_text(encoding="utf-8"))
                    actual = await asyncio.wait_for(
                        Rationalizer(workspace=workspace, llm=get_default_model()).run(
                            task,
                            dependency_context=dependency_context,
                            ethos=ethos,
                        ),
                        timeout=_TASK_TIMEOUT_SECONDS,
                    )
                    _write_json(output / "rationales" / f"{task.id}.json", actual)
                    quality = await reviewer.review(
                        task_instruction=str(task.inputs.get("instruction", "")),
                        expected_rationale=expected.model_dump_json(indent=2),
                        actual_rationale=actual.model_dump_json(indent=2),
                    )
                    _write_json(output / "quality" / f"{task.id}.json", quality)
                    summary.tasks[task.id] = quality
                    _write_json(output / "summary.json", summary)
        finally:
            try:
                observability.shutdown()
            finally:
                try:
                    if model_clients is not None:
                        await model_clients.aclose()
                finally:
                    shutil.copytree(workspace, output / "staging", dirs_exist_ok=True)
    return summary


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.rationalizer_e2e
@pytest.mark.timeout(28_800)
@pytest.mark.parametrize("task_id", _fixture_task_ids())
async def test_rationalizer_quality_against_human_rationales(task_id: str) -> None:
    """Generate rationales and assess their correctness, completeness, and readability."""
    output_value = os.environ.get(_OUTPUT_ENV)
    if not output_value:
        pytest.skip(f"set {_OUTPUT_ENV} to retain Rationalizer E2E artifacts")

    summary = await _run_quality_suite(_FIXTURES, Path(output_value) / task_id, task_id)
    assert summary.tasks, "No Rationalizer fixture tasks ran"
    assert not (failures := _quality_failures(summary)), f"Rationalizer quality failures: {failures}"
