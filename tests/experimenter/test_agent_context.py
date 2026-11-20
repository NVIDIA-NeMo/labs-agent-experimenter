# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import inspect
import json
from pathlib import Path

import pytest
from doubles import make_candidate
from nooa import Agent, CodeActStrategy, build_prompt_data, strategy
from nooa.agentdoc import doc
from nooa.agentdoc.visibility import filter_mro_module_globals
from nooa.config import CodeActConfig
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

from experimenter.entities import Dataset, EvaluationResult, MetricResult, RewardRecord, Task, TrialResult
from experimenter.experimenter.components import cache
from experimenter.experimenter.components.analyzer import TraceRootCauseAnalyzer
from experimenter.experimenter.components.coder import (
    CodeEditBuilder,
    CodeEditBuilderConfig,
)
from experimenter.experimenter.components.goal_tree import GoalTreeConfig, GoalTreeGenerator
from experimenter.experimenter.components.proposer import CodeChange, CodeChangeProposer
from experimenter.experimenter.components.rationalizer import (
    Rationale,
    Rationalizer,
    _rationale_cache_key,
)
from experimenter.experimenter.components.selector import ParetoDiversitySelector
from experimenter.experimenter.components.terminator import ConvergenceTerminator
from experimenter.experimenter.components.trace_analyzer import TraceAnalyzer
from experimenter.experimenter.components.trace_explorer import TraceExplorer
from experimenter.experimenter.components.trace_scorer import GoalTreeTrajectoryScorer
from experimenter.experimenter.strategies.evolutionary import EvolutionaryStrategy


def _documented_methods(agent: object) -> set[str]:
    contract = doc(type(agent)).split("## Referenced Types", maxsplit=1)[0]
    methods: set[str] = set()
    for line in contract.splitlines():
        if line.startswith(("    def ", "    async def ")):
            methods.add(line.split("def ", maxsplit=1)[1].split("(", maxsplit=1)[0])
    return methods


def _documented_fields(agent: object) -> set[str]:
    contract = doc(type(agent)).split("## Referenced Types", maxsplit=1)[0]
    return {
        line.strip().split(":", maxsplit=1)[0]
        for line in contract.splitlines()
        if line.startswith("    ")
        and not line.startswith("        ")
        and "def " not in line
        and ": " in line
        and " = " in line
    }


def _self_contract(system_prompt: str | None) -> str:
    assert system_prompt is not None
    opening = '<self expr="doc(type(self))">'
    start = system_prompt.index(opening) + len(opening)
    end = system_prompt.index("</self>", start)
    return system_prompt[start:end]


def test_fixed_agent_documentation_is_cacheable(tmp_path: Path) -> None:
    expected = {
        TraceRootCauseAnalyzer(workspace=tmp_path, load_trace=TraceExplorer.from_ref): {
            "file_match",
            "evaluation_contract",
        },
        CodeEditBuilder(workspace=tmp_path): {
            "file_match",
            "skills",
            "shell_tools",
            "optimization_tools",
            "task_shell_tools",
        },
        Rationalizer(workspace=tmp_path): {"file_match"},
        GoalTreeGenerator(workspace=tmp_path, config=GoalTreeConfig()): {"file_match", "shell_tools"},
        GoalTreeTrajectoryScorer(workspace=tmp_path, load_trace=TraceExplorer.from_ref): {
            "trace_explorer_documentation"
        },
        EvolutionaryStrategy(working_dir=tmp_path): {
            "file_match",
            "analysis_skill",
        },
        TraceAnalyzer(experiment_dir=tmp_path): {
            "file_match",
            "trace_documentation",
        },
    }

    for agent, keys in expected.items():
        for key in keys:
            assert agent.context_manager.is_static(key), f"{type(agent).__name__}.{key}"
        assert not agent.context_manager.is_static("state")


@pytest.mark.asyncio
async def test_trial_selection_prompt_explains_numeric_metric_values(tmp_path: Path) -> None:
    analyzer = TraceRootCauseAnalyzer(workspace=tmp_path, load_trace=TraceExplorer.from_ref)
    prompt = await build_prompt_data(
        analyzer.select_trials,
        "agent-0",
        Dataset(id="train"),
        EvaluationResult(id="baseline-train"),
        [{"name": "reward", "direction": "maximize", "target": None}],
        [],
    )

    assert prompt.system_prompt is not None
    assert "class EvaluationResult" in prompt.system_prompt
    assert "class TrialResult" in prompt.system_prompt
    assert "class MetricResult" in prompt.system_prompt
    assert "value: float | int" in prompt.system_prompt
    assert "metric.value for name, metric in trial.metrics.items()" in prompt.task_prompt


@pytest.mark.asyncio
async def test_trial_selection_retries_an_empty_return(tmp_path: Path) -> None:
    model = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                raw_response=None,
                finish_reason="tool_calls",
                parts=(ToolCall(id=f"select-{index}", name="return_result", arguments=json.dumps({"result": result})),),
            )
            for index, result in enumerate(
                [
                    [],
                    [{"trial_id": "trial-1", "reason": "Inspect the trial with reward zero."}],
                ]
            )
        ]
    )
    analyzer = TraceRootCauseAnalyzer(workspace=tmp_path, llm=model, load_trace=TraceExplorer.from_ref)
    trial = TrialResult(
        id="trial-1",
        task_id="task-1",
        status="completed",
        metrics={"reward": MetricResult(name="reward", value=0.0)},
    )

    selected = await analyzer.select_trials(
        "agent-0",
        Dataset(id="train"),
        EvaluationResult(id="baseline-train", trials=[trial]),
        [{"name": "reward", "direction": "maximize", "target": None}],
        [],
    )

    assert model.call_count == 2
    assert [selection.trial_id for selection in selected] == ["trial-1"]


@pytest.mark.asyncio
async def test_agentic_method_docstring_reaches_generated_prompt() -> None:
    class PromptExampleAgent(Agent):
        @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=1)))
        async def locate_bug(self, issue: str, test_results: dict[str, str]) -> str:
            """Judge implementation behavior separately from the test expectation."""
            return "bug location"

    prompt = await build_prompt_data(PromptExampleAgent(llm=FakeLLMClient()).locate_bug, "failing test", {})

    assert "Judge implementation behavior separately from the test expectation." in prompt.task_prompt


def test_rationalizer_cache_version_ignores_pre_command_payload(tmp_path: Path) -> None:
    """Rationalizer changes must not reuse trajectories from the old schema."""
    legacy_key = cache.task_hash("task-1:", display_name="task-1")
    cache.store(tmp_path, legacy_key, Rationale(task_name="task-1"))

    current_key = _rationale_cache_key("task-1", "")

    assert current_key != legacy_key
    assert cache.load(tmp_path, current_key, Rationale) is None


@pytest.mark.asyncio
async def test_class_visibility_reaches_real_prompts_for_two_agents(tmp_path: Path) -> None:
    framework_skill = Path(__file__).resolve().parents[2] / "framework-skills" / "nooa"
    builder = CodeEditBuilder(
        workspace=tmp_path,
        config=CodeEditBuilderConfig(max_fix_attempts=4),
        framework_skills_dirs=[framework_skill],
    )
    builder_prompt = await build_prompt_data(
        builder.apply_change,
        tmp_path,
        "Edit one method",
        CodeChange(root_cause="The method omits a required step", optimization_type="edit_method"),
    )
    builder_contract = _self_contract(builder_prompt.system_prompt)

    assert builder_prompt.system_prompt is not None
    assert "<shell_tools>" in builder_prompt.system_prompt
    assert "</shell_tools>" in builder_prompt.system_prompt
    assert "async def run(self, command: str" in builder_prompt.system_prompt
    assert "async def read(self, path: str" in builder_prompt.system_prompt
    assert "class TaskShellTools" in builder_prompt.system_prompt
    assert "class ShellResult" in builder_prompt.system_prompt
    assert "returncode: int" in builder_prompt.system_prompt
    assert "<optimization_tools expr=" in builder_prompt.system_prompt
    assert "</optimization_tools>" in builder_prompt.system_prompt
    assert "# Optimization Lever Index" in builder_prompt.system_prompt
    builder_skills = builder.context["skills"]
    assert builder_skills is not None
    assert "Active Skills (already active" in builder_skills
    for active_skill in ("self.architecture_skill", "self.nooa", "self.optimize"):
        assert active_skill in builder_skills
    assert "Available Skills" not in builder_skills
    assert "nemo.shell" not in builder_skills
    assert "self.skills.activate" not in builder_skills
    assert "nemo.shell" not in builder.skills.loaded()
    assert not any(name.startswith("cmd.") for name in builder.skills.loaded())
    assert "class CodeEditBuilder" in builder_contract
    assert "    shell:" in builder_contract
    assert "    accepts:" not in builder_contract
    assert "    skills:" not in builder_contract
    for method_name in ("optimize_subproblem", "run_pyright", "wire_up_change"):
        assert f"def {method_name}(" not in builder_contract
    assert "def run_smoke_eval(" not in builder_contract
    assert "processing_large_data" not in builder_prompt.task_prompt
    assert "First run `print(doc(self.optimize))`" not in builder_prompt.task_prompt
    assert "load_trace" not in builder_prompt.task_prompt
    assert "load_trace" not in builder_contract

    trace_analyzer = TraceAnalyzer(experiment_dir=tmp_path, framework_skills_dirs=[framework_skill])
    trace_skills = trace_analyzer.context["skills"]
    assert trace_skills is not None
    assert trace_analyzer.context_manager.is_static("skills")
    assert "self.nooa" in trace_skills
    assert "Available Skills" not in trace_skills
    assert "nemo.shell" not in trace_skills
    assert "class ShellResult" in trace_analyzer.context["shell_tools"]
    assert "class TaskShellTools" in trace_analyzer.context["shell_tools"]
    trace_prompt = inspect.getdoc(TraceAnalyzer.analyze_trajectory)
    assert trace_prompt is not None
    assert "already the loaded ``TraceExplorer``" in trace_prompt
    assert "pass a ``file://`` URI to ``self.shell``" in trace_prompt

    rationalizer = Rationalizer(workspace=tmp_path)
    rationalizer_prompt = await build_prompt_data(rationalizer.solve, Task(id="task-1"))
    assert rationalizer_prompt.system_prompt is not None
    assert "class ShellResult" in rationalizer_prompt.system_prompt
    assert "class TaskShellTools" in rationalizer_prompt.system_prompt
    normalized_rationalizer_prompt = " ".join(rationalizer_prompt.task_prompt.split())
    assert "This task shell deliberately has no candidate source" in rationalizer_prompt.task_prompt
    assert "no ``EXPERIMENTER_AGENT_ROOT``" in rationalizer_prompt.task_prompt
    assert "Do not inspect agent source here" in rationalizer_prompt.task_prompt
    assert "Do not inspect candidate" in rationalizer_prompt.task_prompt
    assert "never search the broad" in rationalizer_prompt.task_prompt
    assert "not mounted into ``self.task_shell``" in rationalizer_prompt.task_prompt
    assert "await self.task_shell.run(...)" in rationalizer_prompt.task_prompt
    assert "Before constructing any ``RationaleStep``" in normalized_rationalizer_prompt
    assert "Invoke the available tools, inspect their actual outputs" in normalized_rationalizer_prompt
    assert "return None instead of returning a rationale" in normalized_rationalizer_prompt
    assert "record its concise native invocation" in normalized_rationalizer_prompt
    assert "Do not expose the shell, Python, HTTP, JSON-RPC" in normalized_rationalizer_prompt
    assert "represent it using the AUT-facing tool" in normalized_rationalizer_prompt
    assert "Do not include post-completion runtime probes" in normalized_rationalizer_prompt
    assert "Treat multi-part requirements as a ledger" in normalized_rationalizer_prompt
    assert "A failed candidate does not justify a fallback" in normalized_rationalizer_prompt
    assert "tool schema establishes only the tool's name and argument syntax" in normalized_rationalizer_prompt
    assert "Protocol initialization and ``tools/list`` are private transport setup" in normalized_rationalizer_prompt
    assert "Preserve each material interactive turn separately" in normalized_rationalizer_prompt
    assert 'getattr(runtime, "execute", self.shell.run)' not in rationalizer_prompt.task_prompt

    verify_prompt = await build_prompt_data(
        rationalizer.verify,
        Task(id="task-1"),
        Rationale(task_name="task-1", steps=[]),
    )
    normalized_verify_prompt = " ".join(verify_prompt.task_prompt.split())
    assert "Verification is editorial and must not call ``self.task_shell``" in normalized_verify_prompt
    assert "never open a fresh MCP session" in normalized_verify_prompt
    assert "a new session cannot disprove the recorded run" in normalized_verify_prompt
    assert "Return the original rationale unchanged" in normalized_verify_prompt
    assert "Never replace them with an audit report" in normalized_verify_prompt
    assert "Express each command with the AUT-facing tool" in normalized_verify_prompt
    assert "transport wrapper used by the Rationalizer" in normalized_verify_prompt
    assert "A partial failure is not a terminal outcome" in normalized_verify_prompt
    assert "Tool schemas establish tool names and argument syntax" in normalized_verify_prompt

    goal_tree = GoalTreeGenerator(workspace=tmp_path, config=GoalTreeConfig())
    goal_tree_prompt = await build_prompt_data(goal_tree._generate, Dataset(id="test"))
    goal_tree_contract = _self_contract(goal_tree_prompt.system_prompt)

    assert goal_tree_prompt.system_prompt is not None
    assert "<shell_tools expr=" in goal_tree_prompt.system_prompt
    assert "</shell_tools>" in goal_tree_prompt.system_prompt
    assert "async def run(self, command: str" in goal_tree_prompt.system_prompt
    assert "async def read(self, path: str" in goal_tree_prompt.system_prompt
    assert "class GoalTreeGenerator" in goal_tree_contract
    assert "    shell:" in goal_tree_contract
    assert "    workspace:" not in goal_tree_contract
    assert "    skills:" not in goal_tree_contract


def test_verification_task_selection_adds_stable_regression_controls(tmp_path: Path) -> None:
    candidate_path = tmp_path / "eval-and-optimize" / "candidates" / "agent-0.json"
    candidate_path.parent.mkdir(parents=True)
    ancestor = make_candidate(
        rewards={
            "train": RewardRecord(
                trials=[
                    TrialResult(id="passing", task_id="task-3", status="completed"),
                    TrialResult(id="failed", task_id="task-4", status="failed"),
                ]
            ),
            # The builder receives the train dataset. A passing validation-only task
            # must not become a regression control for that different split.
            "validation": RewardRecord(
                trials=[TrialResult(id="validation-passing", task_id="task-0", status="completed")]
            ),
        }
    )
    candidate_path.write_text(ancestor.model_dump_json(), encoding="utf-8")

    builder = CodeEditBuilder(workspace=tmp_path)
    dataset = Dataset(id="test", tasks=[Task(id=f"task-{index}") for index in range(5)])
    change = CodeChange(
        root_cause="The agent skips a required step",
        optimization_type="edit_method",
        task_ids=["task-2", "task-1", "missing"],
    )

    selected = builder._verification_tasks_for_change(change, dataset, ancestor="agent-0")

    assert [task.id for task in selected] == ["task-2", "task-1", "task-3"]


def test_coder_contract_treats_deliberate_runtime_failure_as_a_defect() -> None:
    apply_contract = inspect.getdoc(CodeEditBuilder.apply_change)
    verification_contract = inspect.getdoc(CodeEditBuilder._refine_subproblem_with_scripts)

    assert apply_contract is not None
    assert verification_contract is not None
    assert "do not introduce exceptions, non-zero process exits" in apply_contract.lower()
    assert "non-zero exit deliberately introduced by the candidate" in verification_contract.lower()
    assert "Prefer focused scripts, existing unit tests" in verification_contract
    assert "self.remote_shell.attach(task_id)" in verification_contract


def test_coder_contract_allows_tested_cohesive_capabilities() -> None:
    apply_contract = inspect.getdoc(CodeEditBuilder.apply_change)
    verification_contract = inspect.getdoc(CodeEditBuilder._refine_subproblem_with_scripts)
    assert apply_contract is not None and verification_contract is not None

    assert "supporting" in apply_contract.lower()
    assert "candidate_tests/test_*.py" in apply_contract
    assert "semantic inputs and complete calculations" in apply_contract
    assert "blocks promotion on failure" in apply_contract
    assert "quality_feedback" in verification_contract
    assert "START SMALL" not in apply_contract + verification_contract


def test_generated_methods_only_see_callable_agent_capabilities(tmp_path: Path) -> None:
    agents = {
        "CodeEditBuilder": CodeEditBuilder(workspace=tmp_path),
        "TraceRootCauseAnalyzer": TraceRootCauseAnalyzer(workspace=tmp_path, load_trace=TraceExplorer.from_ref),
        "CodeChangeProposer": CodeChangeProposer(workspace=tmp_path),
        "TraceAnalyzer": TraceAnalyzer(experiment_dir=tmp_path),
        "Rationalizer": Rationalizer(workspace=tmp_path),
        "GoalTreeGenerator": GoalTreeGenerator(workspace=tmp_path, config=GoalTreeConfig()),
        "GoalTreeTrajectoryScorer": GoalTreeTrajectoryScorer(workspace=tmp_path, load_trace=TraceExplorer.from_ref),
        "ParetoDiversitySelector": ParetoDiversitySelector(),
        "ConvergenceTerminator": ConvergenceTerminator(),
        "EvolutionaryStrategy": EvolutionaryStrategy(working_dir=tmp_path),
    }

    for name in (
        "TraceRootCauseAnalyzer",
        "CodeChangeProposer",
        "Rationalizer",
        "GoalTreeGenerator",
        "EvolutionaryStrategy",
    ):
        assert not hasattr(agents[name], "skills"), name
    assert agents["EvolutionaryStrategy"].context["analysis_skill"]

    assert _documented_methods(agents["CodeEditBuilder"]) == {
        "apply_change",
        "list_available_models",
    }
    for name, agent in agents.items():
        if name != "CodeEditBuilder":
            assert _documented_methods(agent) == set(), name

    assert {name: _documented_fields(agent) for name, agent in agents.items()} == {
        "CodeEditBuilder": {"optimize", "shell", "todos"},
        "TraceRootCauseAnalyzer": {"todos"},
        "CodeChangeProposer": {"optimize"},
        "TraceAnalyzer": {"shell", "todos"},
        "Rationalizer": {"shell", "todos"},
        "GoalTreeGenerator": {"shell", "todos"},
        "GoalTreeTrajectoryScorer": set(),
        "ParetoDiversitySelector": set(),
        "ConvergenceTerminator": {"terminator_skill"},
        "EvolutionaryStrategy": set(),
    }


def test_generated_code_execution_globals_are_explicit_allowlists(tmp_path: Path) -> None:
    agents = {
        CodeEditBuilder: CodeEditBuilder(workspace=tmp_path),
        TraceRootCauseAnalyzer: TraceRootCauseAnalyzer(workspace=tmp_path, load_trace=TraceExplorer.from_ref),
        CodeChangeProposer: CodeChangeProposer(workspace=tmp_path),
        TraceAnalyzer: TraceAnalyzer(experiment_dir=tmp_path),
        Rationalizer: Rationalizer(workspace=tmp_path),
        GoalTreeGenerator: GoalTreeGenerator(workspace=tmp_path, config=GoalTreeConfig()),
        GoalTreeTrajectoryScorer: GoalTreeTrajectoryScorer(workspace=tmp_path, load_trace=TraceExplorer.from_ref),
        ParetoDiversitySelector: ParetoDiversitySelector(),
        ConvergenceTerminator: ConvergenceTerminator(),
        EvolutionaryStrategy: EvolutionaryStrategy(working_dir=tmp_path),
    }
    expected = {
        CodeEditBuilder: {
            "CodeChange",
            "Counter",
            "Dataset",
            "Evaluator",
            "Path",
            "Sequence",
            "Task",
            "ast",
            "json",
            "re",
        },
        TraceRootCauseAnalyzer: {
            "ComplementaryPattern",
            "Counter",
            "Dataset",
            "Diagnostic",
            "DivergentTrial",
            "EvaluationResult",
            "FailureCluster",
            "FailureClassification",
            "MechanicalError",
            "MetricResult",
            "Path",
            "PeerComparison",
            "Task",
            "TraceExplorer",
            "TrialResult",
            "TrialSelection",
            "ast",
            "defaultdict",
            "json",
            "os",
            "re",
        },
        CodeChangeProposer: {"CodeChange", "Improvement"},
        TraceAnalyzer: {
            "Counter",
            "DecisionPoint",
            "Diagnostic",
            "MetricResult",
            "Path",
            "Rationale",
            "SearchResult",
            "SessionData",
            "SessionSummary",
            "StepAnalysis",
            "Task",
            "TraceExplorer",
            "TraceOverview",
            "TrialResult",
            "TurnInfo",
            "ast",
            "defaultdict",
            "os",
            "re",
        },
        Rationalizer: {
            "Counter",
            "Path",
            "Rationale",
            "RationaleStep",
            "Task",
            "ast",
            "defaultdict",
            "json",
            "os",
            "re",
        },
        GoalTreeGenerator: {
            "Dataset",
            "GoalNode",
            "GoalTree",
            "Path",
            "find_node",
            "json",
            "leaf_weights_by_id",
            "traverse_tree",
        },
        GoalTreeTrajectoryScorer: {
            "AgentLeafScore",
            "Dataset",
            "GoalNode",
            "GroupLeafScore",
            "TraceExplorer",
            "TrialResult",
        },
        ParetoDiversitySelector: set(),
        ConvergenceTerminator: set(),
        EvolutionaryStrategy: set(),
    }

    for agent_type, agent in agents.items():
        assert set(filter_mro_module_globals(type(agent))) == expected[agent_type] | {"hidden"}, agent_type.__name__
