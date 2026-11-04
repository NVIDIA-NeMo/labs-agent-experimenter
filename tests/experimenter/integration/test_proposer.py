# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration coverage for Proposer tree traversal in a real DABStep run.

Run the opt-in live-model canary with::

    EXPERIMENTER_PROPOSER_E2E_MODEL=<workspace/model> \
    EXPERIMENTER_PROPOSER_E2E_DATASET=<dabstep-train-directory> \
    EXPERIMENTER_PROPOSER_E2E_OUTPUT=<output-dir> \
    uv run --frozen pytest \
      tests/experimenter/integration/test_proposer.py \
      -m proposer_e2e -s

The checked-in fixture is the full agent-0 ``CandidateAnalysis`` and baseline
architecture from the DABStep NeMoA Super run started at 2026-09-13T17:00:36Z.
The analysis had seven reported root causes. The live test verifies that the
Proposer explores the tree and relevant train tasks before creating proposals.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from contextlib import AbstractAsyncContextManager, chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import pytest
from nooa.config import CaptureConfig, TruncationConfig
from nooa.tools import ShellResult
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall
from pydantic import BaseModel, Field

from experimenter.entities import (
    Candidate,
    DependencyRuntime,
    MetricTarget,
    Proposal,
    ResourceRef,
    RewardMap,
    RewardRecord,
    Task,
    TrialResult,
)
from experimenter.experimenter.components.analyzer import CandidateAnalysis
from experimenter.experimenter.components.evaluator.harbor import HarborDataset
from experimenter.experimenter.components.evaluator.harbor_native import (
    HarborEvaluatorConfig,
    HarborNativeOutcomeEvaluator,
)
from experimenter.experimenter.components.models import (
    BuildRejection,
    EvolutionTree,
    OptimizationType,
)
from experimenter.experimenter.components.proposer import (
    CodeChange,
    CodeChangeProposer,
)
from experimenter.experimenter.components.task_shell import TaskShellTools
from experimenter.experimenter.observability import setup_experimenter_observability
from experimenter.model_clients import (
    ConfiguredModelRefs,
    ModelConnection,
    activate_model_clients,
    get_default_model,
    resolve_model_clients,
)

_MODEL_ENV = "EXPERIMENTER_PROPOSER_E2E_MODEL"
_SOURCE_ENV = "EXPERIMENTER_PROPOSER_E2E_SOURCE"
_DATASET_ENV = "EXPERIMENTER_PROPOSER_E2E_DATASET"
_OUTPUT_ENV = "EXPERIMENTER_PROPOSER_E2E_OUTPUT"
_TIMEOUT_SECONDS = 3_600
_FIXTURE_SOURCE = Path(__file__).parents[1] / "fixtures" / "proposer_dabstep_e2e"
_ANALYZED_FAILURE_TASKS = frozenset(
    {
        "dabstep-0049",
        "dabstep-1273",
        "dabstep-1305",
        "dabstep-1464",
        "dabstep-1681",
        "dabstep-1753",
        "dabstep-1871",
    }
)
_FAILED_CHANGE = "Add a reusable fee-rule applicability tool that treats null and empty restrictions as wildcards"
_FAILED_CONTRACT = "Null and empty fee-rule restrictions match every value"


class ProposalSummary(BaseModel):
    """Human-reviewable result of one live proposer invocation."""

    models: dict[str, str]
    analysis: str
    inspected_task_ids: list[str] = Field(default_factory=list)
    task_shell_commands: list[str] = Field(default_factory=list)
    proposals: list[Proposal] = Field(default_factory=list)


def _model_refs() -> ConfiguredModelRefs:
    default = os.environ.get(_MODEL_ENV, "").strip()
    if not default:
        raise RuntimeError(f"{_MODEL_ENV} must select the live model used by the Proposer")
    endpoint = os.environ["EXPERIMENTER_DEFAULT_ENDPOINT"]
    return ConfiguredModelRefs(
        default=ModelConnection(model=default, endpoint=endpoint, api_key_env="INFERENCE_API_KEY"),
    )


def _source_root() -> Path:
    value = os.environ.get(_SOURCE_ENV, "").strip()
    root = Path(value).resolve() if value else _FIXTURE_SOURCE.resolve()
    required = (
        root / "ETHOS.md",
        root / "eval-and-optimize" / "analysis" / "agent-analysis-agent-0.json",
        root / "eval-and-optimize" / "agents" / "agent-0" / "architecture.md",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Proposer E2E source is incomplete: {missing}")
    return root


def _dataset() -> HarborDataset:
    value = os.environ.get(_DATASET_ENV, "").strip()
    if not value:
        raise RuntimeError(f"{_DATASET_ENV} must point at the DABStep training dataset")
    dataset = HarborDataset.from_path(Path(value), dataset_id="dabstep-proposer-e2e")
    task_ids = {task.id for task in dataset.list_tasks()}
    missing = sorted(_ANALYZED_FAILURE_TASKS - task_ids)
    if missing:
        raise FileNotFoundError(f"DABStep Proposer E2E dataset is missing analyzed tasks: {missing}")
    return dataset


def _stage_source(source: Path, workspace: Path) -> tuple[CandidateAnalysis, Candidate]:
    source_eo = source / "eval-and-optimize"
    staged_eo = workspace / "eval-and-optimize"
    shutil.copytree(source_eo / "agents" / "agent-0", staged_eo / "agents" / "agent-0")
    shutil.copytree(source_eo / "analysis", staged_eo / "analysis")
    (staged_eo / "candidates").mkdir(parents=True)

    candidate = Candidate(
        label="agent-0",
        run_id="dabstep-proposer-e2e",
        generation=0,
        generated_from=Proposal(ancestor=None, description="baseline", kind="import"),
        description="baseline",
        artifact=ResourceRef(uri=(staged_eo / "agents" / "agent-0").as_uri()),
        rewards=RewardMap(
            {
                "validation": RewardRecord(metrics={"reward": 0.13333333333333333}),
                "validation-trajectory": RewardRecord(metrics={}),
            }
        ),
    )
    (staged_eo / "candidates" / "agent-0.json").write_text(
        candidate.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    analysis_path = staged_eo / "analysis" / "agent-analysis-agent-0.json"
    candidate_analysis = CandidateAnalysis.model_validate_json(analysis_path.read_text(encoding="utf-8"))
    return candidate_analysis, candidate


def _write_summary(path: Path, summary: ProposalSummary) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "summary.json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (path / "proposals.json").write_text(
        json.dumps([proposal.model_dump(mode="json") for proposal in summary.proposals], indent=2) + "\n",
        encoding="utf-8",
    )


def _executed_proposer_code(trace_dir: Path) -> list[str]:
    """Read the actual CodeAct cells from the durable NOOA trace journal."""
    cells: list[str] = []
    seen_execution_ids: set[str] = set()
    for path in trace_dir.glob("*.nooa.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            for resource_span in json.loads(line).get("resourceSpans", []):
                for scope_span in resource_span.get("scopeSpans", []):
                    for span in scope_span.get("spans", []):
                        if span.get("name") != "code_execution":
                            continue
                        attributes = {item["key"]: item["value"] for item in span.get("attributes", [])}
                        if attributes.get("agent.name", {}).get("stringValue") != "CodeChangeProposer":
                            continue
                        execution_id = attributes.get("execution.id", {}).get("stringValue")
                        if execution_id in seen_execution_ids:
                            continue
                        seen_execution_ids.add(execution_id)
                        arguments = attributes.get("tool_call.function.arguments", {}).get("stringValue", "{}")
                        code = json.loads(arguments).get("code")
                        if isinstance(code, str):
                            cells.append(code)
    return cells


def test_code_cells_are_read_from_the_recorded_trace(tmp_path: Path) -> None:
    trace_dir = tmp_path / "experimenter-traces"
    trace_dir.mkdir()
    span = {
        "name": "code_execution",
        "attributes": [
            {"key": "agent.name", "value": {"stringValue": "CodeChangeProposer"}},
            {"key": "execution.id", "value": {"stringValue": "cell-1"}},
            {"key": "tool_call.function.arguments", "value": {"stringValue": json.dumps({"code": "print(1)"})}},
        ],
    }
    journal_line = {"resourceSpans": [{"scopeSpans": [{"spans": [span, span]}]}]}
    (trace_dir / "trace.nooa.jsonl").write_text(json.dumps(journal_line) + "\n", encoding="utf-8")

    assert _executed_proposer_code(trace_dir) == ["print(1)"]


def _failed_candidate(baseline: Candidate) -> Candidate:
    """A prior built change that lost selection despite targeting a diagnosed failure."""
    proposal = Proposal(
        ancestor=baseline.label,
        description=_FAILED_CHANGE,
        kind="code-change",
        payload=CodeChange(
            root_cause="The agent invents restrictive membership tests for null and empty fee-rule fields.",
            shared_contract=_FAILED_CONTRACT,
            optimization_type="add_tool",
            task_ids=["dabstep-1273", "dabstep-1305", "dabstep-1464"],
        ).model_dump(),
    )
    return Candidate(
        label="agent-1",
        run_id=baseline.run_id,
        ancestor=baseline.label,
        generation=1,
        generated_from=proposal,
        description=proposal.description,
        artifact=baseline.artifact,
        rewards=RewardMap(
            {
                "validation": RewardRecord(metrics={"reward": 0.0}),
                "train": RewardRecord(
                    metrics={"reward": 0.0},
                    trials=[
                        TrialResult(id=f"agent-1-{task_id}", task_id=task_id, status="completed")
                        for task_id in cast(list[str], proposal.payload["task_ids"])
                    ],
                ),
            }
        ),
        killed_generation=2,
    )


def _historical_candidate(
    parent: Candidate,
    *,
    label: str,
    generation: int,
    description: str,
    optimization_type: OptimizationType,
    shared_contract: str | None,
    task_ids: list[str],
    reward: float,
    killed_generation: int | None = None,
) -> Candidate:
    """Build one recorded attempt with a validation outcome and train trial links."""
    proposal = Proposal(
        ancestor=parent.label,
        description=description,
        kind="code-change",
        payload=CodeChange(
            root_cause="The agent has not encoded the documented calculation or rule semantics.",
            shared_contract=shared_contract,
            optimization_type=optimization_type,
            task_ids=task_ids,
        ).model_dump(),
    )
    return Candidate(
        label=label,
        run_id=parent.run_id,
        ancestor=parent.label,
        generation=generation,
        generated_from=proposal,
        description=description,
        artifact=parent.artifact,
        rewards=RewardMap(
            {
                "validation": RewardRecord(metrics={"reward": reward}),
                "train": RewardRecord(
                    metrics={"reward": reward},
                    trials=[
                        TrialResult(id=f"{label}-{task_id}", task_id=task_id, status="completed")
                        for task_id in task_ids
                    ],
                ),
            }
        ),
        killed_generation=killed_generation,
    )


def _deep_history(baseline: Candidate, analysis: CandidateAnalysis) -> EvolutionTree:
    """Three generations with a successful branch and repeated failed fee repairs."""
    baseline_dir = Path(baseline.artifact.uri.removeprefix("file://"))
    agents_dir = baseline_dir.parent
    candidates_dir = agents_dir.parent / "candidates"
    failed_tool = _failed_candidate(baseline)
    metric_stage = _historical_candidate(
        baseline,
        label="agent-2",
        generation=1,
        description="Add a documented fraud metric-definition stage",
        optimization_type="add_method",
        shared_contract="Derive fraud numerator, denominator, and grouping from the manual",
        task_ids=["dabstep-0049"],
        reward=0.2,
    )
    metric_dir = agents_dir / metric_stage.label
    shutil.copytree(baseline_dir, metric_dir)
    metric_architecture = metric_dir / "architecture.md"
    metric_architecture.write_text(
        metric_architecture.read_text(encoding="utf-8").replace(
            "    DABstepAgent -->|instruction: str| solve",
            '    metric_definition(["metric_definition<br/>read documented numerator, denominator, grouping"])\n'
            "    DABstepAgent -->|instruction: str| metric_definition\n"
            "    metric_definition -->|metric specification| solve",
        ),
        encoding="utf-8",
    )
    metric_stage = metric_stage.model_copy(update={"artifact": ResourceRef(uri=metric_dir.as_uri())})
    failed_policy = _historical_candidate(
        metric_stage,
        label="agent-3",
        generation=2,
        description="Add a typed fee-rule applicability policy",
        optimization_type="add_method",
        shared_contract="Unrestricted null and empty fee-rule constraints match every value",
        task_ids=["dabstep-1273", "dabstep-1305", "dabstep-1464"],
        reward=0.12,
        killed_generation=3,
    )
    monetary_tool = _historical_candidate(
        metric_stage,
        label="agent-4",
        generation=2,
        description="Add a decimal monetary fee calculation tool",
        optimization_type="add_tool",
        shared_contract="Calculate per-transaction monetary fees before aggregation",
        task_ids=["dabstep-1871"],
        reward=0.25,
    )
    monetary_dir = agents_dir / monetary_tool.label
    shutil.copytree(metric_dir, monetary_dir)
    monetary_architecture = monetary_dir / "architecture.md"
    monetary_architecture.write_text(
        monetary_architecture.read_text(encoding="utf-8").replace(
            "    solve -.-> shell",
            '    monetary_fee["monetary_fee<br/>decimal fee per transaction"]\n'
            "    solve -.-> monetary_fee\n"
            "    solve -.-> shell",
        ),
        encoding="utf-8",
    )
    monetary_tool = monetary_tool.model_copy(update={"artifact": ResourceRef(uri=monetary_dir.as_uri())})
    failed_prompt = _historical_candidate(
        monetary_tool,
        label="agent-5",
        generation=3,
        description="Rewrite the solver prompt to treat empty fee restrictions as wildcards",
        optimization_type="edit_method",
        shared_contract="Null and empty fee-rule restrictions match every value",
        task_ids=["dabstep-1273", "dabstep-1305"],
        reward=0.15,
        killed_generation=4,
    )
    tree = EvolutionTree.from_candidates(
        [baseline, failed_tool, metric_stage, failed_policy, monetary_tool, failed_prompt]
    )
    for node in tree.nodes.values():
        (candidates_dir / f"{node.label}.json").write_text(
            node.candidate.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    tree.nodes[baseline.label].analysis = analysis.model_dump(mode="json")
    for candidate, relevant_tasks in (
        (metric_stage, {"dabstep-1273", "dabstep-1305", "dabstep-1681", "dabstep-1871"}),
        (monetary_tool, {"dabstep-1273", "dabstep-1305", "dabstep-1681"}),
    ):
        node_analysis = analysis.model_dump(mode="json")
        node_analysis["agent_id"] = candidate.label
        node_analysis["trial_analyses"] = [
            trial for trial in node_analysis["trial_analyses"] if trial["task_id"] in relevant_tasks
        ]
        node_analysis["failure_classification"]["clusters"] = [
            cluster
            for cluster in node_analysis["failure_classification"]["clusters"]
            if relevant_tasks.intersection(cluster["affected_tasks"])
        ]
        tree.nodes[candidate.label].analysis = node_analysis
    failed_diagnoses = {
        "agent-1": (
            "dabstep-1273",
            "The added applicability tool was not called by the solver, so its wildcard rule did not reach the answer path.",
        ),
        "agent-3": (
            "dabstep-1305",
            "The typed policy covered empty restrictions, but the solver handoff still applied its own strict membership filter.",
        ),
        "agent-5": (
            "dabstep-1273",
            "The prompt described wildcard restrictions, but the generated predicate still excluded null is_credit rules.",
        ),
    }
    for label, (task_id, reason) in failed_diagnoses.items():
        tree.nodes[label].analysis = {
            "agent_id": label,
            "aggregate_metrics": {"reward": tree.nodes[label].candidate.rewards["validation"].metrics["reward"]},
            "trial_analyses": [
                {
                    "task_id": task_id,
                    "metrics": {"reward": 0.0},
                    "diagnostic": {
                        "summary": f"Synthetic historical trial: {reason}",
                        "root_cause": reason,
                    },
                }
            ],
            "failure_classification": {
                "clusters": [
                    {
                        "affected_tasks": [task_id],
                        "root_cause": reason,
                        "pattern": "Attempted repair did not reach the answer.",
                    }
                ]
            },
        }
    return tree


def test_dabstep_fixture_stages_full_candidate_analysis(tmp_path: Path) -> None:
    analysis, candidate = _stage_source(_FIXTURE_SOURCE, tmp_path)
    failed = _failed_candidate(candidate)
    tree = EvolutionTree.from_candidates([candidate, failed])

    assert str(analysis).startswith("# Candidate Analysis: agent-0\n\n```json\n")
    payload = analysis.model_dump(mode="json")
    assert len(payload["trial_analyses"]) == 7
    assert len(payload["failure_classification"]["clusters"]) == 7
    assert candidate.label == "agent-0"
    assert Path(candidate.artifact.uri.removeprefix("file://")).is_dir()
    assert tree.nodes["agent-1"].candidate.generated_from.description == _FAILED_CHANGE
    assert tree.nodes["agent-1"].candidate.killed_generation == 2
    assert [survivor.label for survivor in tree.survivors()] == ["agent-0"]


def test_deep_history_has_repeated_failures_and_node_specific_train_evidence(tmp_path: Path) -> None:
    analysis, baseline = _stage_source(_FIXTURE_SOURCE, tmp_path)
    tree = _deep_history(baseline, analysis)

    assert [node.label for node in tree.lineage("agent-5")] == ["agent-0", "agent-2", "agent-4", "agent-5"]
    assert [node.label for node in tree.children("agent-2")] == ["agent-3", "agent-4"]
    assert {node.label for node in tree.nodes.values() if not node.is_survivor} == {
        "agent-1",
        "agent-3",
        "agent-5",
    }
    assert {tree.nodes[label].optimization_type for label in ("agent-1", "agent-3", "agent-5")} == {
        "add_tool",
        "add_method",
        "edit_method",
    }
    assert all(tree.nodes[label].analysis for label in ("agent-1", "agent-3", "agent-5"))
    assert all(tree.nodes[label].candidate.rewards["train"].trials for label in ("agent-1", "agent-3", "agent-5"))
    agent_1_analysis = tree.nodes["agent-1"].analysis
    assert agent_1_analysis is not None
    assert "not called" in agent_1_analysis["trial_analyses"][0]["diagnostic"]["root_cause"]
    agent_4_analysis = tree.nodes["agent-4"].analysis
    assert agent_4_analysis is not None
    assert agent_4_analysis["agent_id"] == "agent-4"
    assert {trial.task_id for trial in tree.nodes["agent-4"].candidate.rewards["train"].trials} == {"dabstep-1871"}
    assert "metric_definition" in (
        Path(tree.nodes["agent-2"].candidate.artifact.uri.removeprefix("file://")) / "architecture.md"
    ).read_text(encoding="utf-8")
    assert "monetary_fee" in (
        Path(tree.nodes["agent-4"].candidate.artifact.uri.removeprefix("file://")) / "architecture.md"
    ).read_text(encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.integration
async def test_codeact_can_query_the_full_evolution_tree(tmp_path: Path) -> None:
    """Run the real CodeAct tool against prior proposal, outcome, and lineage data."""
    baseline = Candidate(
        label="agent-0",
        run_id="proposer-tree-test",
        generated_from=Proposal(description="baseline", kind="import"),
        description="baseline",
        artifact=ResourceRef(uri=tmp_path.as_uri()),
    )
    prior = _failed_candidate(baseline)
    tree = EvolutionTree.from_candidates([baseline, prior])
    tree.nodes["agent-0"].analysis = {"agent_id": "agent-0", "trial_analyses": [{"task_id": "dabstep-0049"}]}
    tree.nodes["agent-0"].rejection_feedback = [
        BuildRejection(
            generation=2,
            ancestor="agent-0",
            description="add a fee lookup tool",
            error_type="IntegrationCheckFailed",
            reason="fee rule validation failed",
        )
    ]
    code = "\n".join(
        [
            'prior = evolution_tree.nodes["agent-1"].candidate',
            'assert evolution_tree.nodes["agent-0"].analysis["trial_analyses"][0]["task_id"] == "dabstep-0049"',
            'assert evolution_tree.nodes["agent-0"].rejection_feedback[0].description == "add a fee lookup tool"',
            f"assert prior.generated_from.description == {_FAILED_CHANGE!r}",
            f'assert prior.generated_from.payload["shared_contract"] == {_FAILED_CONTRACT!r}',
            'assert prior.rewards["validation"].metrics == {"reward": 0.0}',
            "assert prior.killed_generation == 2",
            'assert [c.label for c in evolution_tree.survivors()] == ["agent-0"]',
            "return_result(result=[])",
        ]
    )
    model = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                raw_response=None,
                finish_reason="tool_calls",
                parts=(ToolCall(id="query_tree", name="execute_python", arguments=json.dumps({"code": code})),),
            )
        ]
    )
    proposer = CodeChangeProposer(workspace=tmp_path, llm=model)

    assert await proposer.run(candidates=tree.survivors(), evolution_tree=tree, round_num=3, max_proposals=1) == []
    assert model.call_count == 1


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.proposer_e2e
@pytest.mark.timeout(_TIMEOUT_SECONDS + 300)
async def test_live_proposer_explores_tree_before_proposing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The live CodeAct agent inspects analysis, lineage, and train tasks."""
    output_value = os.environ.get(_OUTPUT_ENV, "").strip()
    if not output_value:
        pytest.skip(f"set {_OUTPUT_ENV} to retain Proposer E2E artifacts")

    source = _source_root()
    output = Path(output_value).resolve()
    refs = _model_refs()
    dataset = _dataset()
    model_clients = None
    summary: ProposalSummary | None = None
    inspected_task_ids: list[str] = []
    task_shell_commands: list[str] = []
    task_shell_run = TaskShellTools.run

    async def recording_task_shell_run(
        task_shell: TaskShellTools,
        command: str,
        *,
        stdin: str | None = None,
        timeout: float = 1800.0,
    ) -> ShellResult:
        task_shell_commands.append(command)
        return await task_shell_run(task_shell, command, stdin=stdin, timeout=timeout)

    monkeypatch.setattr(TaskShellTools, "run", recording_task_shell_run)
    with TemporaryDirectory(prefix="experimenter-proposer-e2e-") as temporary_directory:
        workspace = Path(temporary_directory)
        analysis, candidate = _stage_source(source, workspace)
        observability = setup_experimenter_observability(output_dir=output, full_trace=True)
        try:
            model_clients = await resolve_model_clients(refs)
            with chdir(workspace), activate_model_clients(model_clients):
                evaluator = HarborNativeOutcomeEvaluator(HarborEvaluatorConfig(quiet=True), experiment_dir=workspace)
                dependency_context = evaluator.dependency_context_for(dataset)

                def recording_dependency_context(
                    task: Task,
                    *,
                    candidate: Path | None = None,
                ) -> AbstractAsyncContextManager[DependencyRuntime | None]:
                    inspected_task_ids.append(task.id)
                    return dependency_context(task, candidate=candidate)

                proposer = CodeChangeProposer(
                    workspace=workspace / "eval-and-optimize",
                    llm=get_default_model(),
                    truncation=TruncationConfig(capture=CaptureConfig(file_backed=True)),
                    objective_metrics=[MetricTarget(name="reward", direction="maximize", target=1.0)],
                    dataset=dataset,
                    dependency_context=recording_dependency_context,
                    ethos=source / "ETHOS.md",
                )
                tree = _deep_history(candidate, analysis)
                proposals = await asyncio.wait_for(
                    proposer.run(
                        candidates=tree.survivors(),
                        evolution_tree=tree,
                        round_num=5,
                        max_proposals=3,
                        hint="exploration",
                    ),
                    timeout=_TIMEOUT_SECONDS,
                )
                summary = ProposalSummary(
                    models={"proposer": refs.default.model},
                    analysis=str(source / "eval-and-optimize" / "analysis" / "agent-analysis-agent-0.json"),
                    inspected_task_ids=inspected_task_ids,
                    task_shell_commands=task_shell_commands,
                    proposals=proposals,
                )
                _write_summary(output, summary)
        finally:
            observability.shutdown()
            if model_clients is not None:
                await model_clients.aclose()

    assert summary is not None
    code = "\n".join(_executed_proposer_code(output / "experimenter-traces"))
    assert "evolution_tree.nodes" in code
    assert ".analysis" in code
    assert "generated_from" in code
    assert "payload" in code
    assert ".lineage(" in code
    assert ".children(" in code
    hypothesis_assignment = re.search(r"\b(?:provisional_)?hypotheses\s*=\s*\[", code)
    assert hypothesis_assignment is not None
    hypothesis_start = hypothesis_assignment.start()
    assert code.index(".analysis") < hypothesis_start
    assert hypothesis_start < code.index("evolution_tree.nodes.items()")
    assert "rewards" in code
    assert "analysis" in code[code.index("evolution_tree.nodes.items()") :]
    analyzed_task_ids = {
        item["task_id"] for node in tree.nodes.values() if node.analysis for item in node.analysis["trial_analyses"]
    }
    assert analyzed_task_ids.intersection(summary.inspected_task_ids)
    inspected_commands = "\n".join(summary.task_shell_commands)
    assert "manual.md" in inspected_commands
    assert "payments.csv" in inspected_commands or "fees.json" in inspected_commands
    assert summary.proposals
    for proposal in summary.proposals:
        graph = proposal.payload.get("expected_architecture")
        assert isinstance(graph, str) and graph.startswith("flowchart")
        assert "-->" in graph
        assert all(node in graph for node in ("DABstepAgent", "solve", "write_answer", "shell"))
        if "fee_applicability" in graph:
            assert re.search(r"\bDABstepAgent\s*-->(?:\|[^|]*\|)?\s*solve\b", graph) is None
