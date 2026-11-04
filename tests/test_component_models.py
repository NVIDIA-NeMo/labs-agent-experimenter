# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Built-in component model routing, helper calls, and explicit injection."""

import re
from pathlib import Path
from typing import Any

import pytest
from nooa.unifiedllm import FakeLLMClient

from experimenter.experimenter.components.analyzer import TraceRootCauseAnalyzer
from experimenter.experimenter.components.coder import CodeEditBuilder
from experimenter.experimenter.components.goal_tree import GoalTreeConfig, GoalTreeGenerator
from experimenter.experimenter.components.proposer import CodeChangeProposer
from experimenter.experimenter.components.rationalizer import Rationalizer
from experimenter.experimenter.components.selector import ParetoDiversitySelector
from experimenter.experimenter.components.terminator import ConvergenceTerminator
from experimenter.experimenter.components.trace_analyzer import TraceAnalyzer
from experimenter.experimenter.components.trace_scorer import GoalTreeTrajectoryScorer
from experimenter.experimenter.strategies.evolutionary import EvolutionaryStrategy
from experimenter.model_clients import COMPONENT_MODEL_ROLES, ConfiguredModelClients, activate_model_clients


def build_component(role: str, workspace: Path, **kwargs: Any) -> Any:
    if role == "evolutionary_strategy":
        return EvolutionaryStrategy(working_dir=workspace, **kwargs)
    if role == "trace_root_cause_analyzer":
        return TraceRootCauseAnalyzer(workspace=workspace, load_trace=lambda _: None, **kwargs)
    if role == "trace_analyzer":
        return TraceAnalyzer(experiment_dir=workspace, **kwargs)
    if role == "goal_tree_generator":
        return GoalTreeGenerator(workspace=workspace, config=GoalTreeConfig(), **kwargs)
    if role == "goal_tree_trajectory_scorer":
        return GoalTreeTrajectoryScorer(workspace=workspace, load_trace=lambda _: None, **kwargs)
    if role == "pareto_diversity_selector":
        return ParetoDiversitySelector(**kwargs)
    if role == "convergence_terminator":
        return ConvergenceTerminator(**kwargs)
    return {
        "rationalizer": Rationalizer,
        "code_edit_builder": CodeEditBuilder,
        "code_change_proposer": CodeChangeProposer,
    }[role](workspace=workspace, **kwargs)


@pytest.mark.parametrize("role", COMPONENT_MODEL_ROLES)
@pytest.mark.parametrize("override", [False, True])
def test_builtin_component_routes_all_its_calls(tmp_path: Path, role: str, override: bool) -> None:
    default, selected = FakeLLMClient(), FakeLLMClient()
    clients = ConfiguredModelClients(default, overrides={role: selected} if override else {})
    expected = selected if override else default
    with activate_model_clients(clients):
        component = build_component(role, tmp_path)
    assert re.sub(r"(?<!^)(?=[A-Z])", "_", type(component).__name__).lower() == role
    assert component.llm is expected
    if role == "trace_root_cause_analyzer":
        assert (
            component.select_trials._strategy_llm is None
            or component.select_trials._strategy_llm(component) is expected
        )
        assert (
            component.classify_failures._strategy_llm is None
            or component.classify_failures._strategy_llm(component) is expected
        )
    if role == "code_edit_builder":
        assert (
            component._create_architecture_doc._strategy_llm is None
            or component._create_architecture_doc._strategy_llm(component) is expected
        )
    with activate_model_clients(clients):
        injected = build_component(role, tmp_path, llm=default)
    assert injected.llm is default
    if role == "code_edit_builder":
        assert (
            injected._create_architecture_doc._strategy_llm is None
            or injected._create_architecture_doc._strategy_llm(injected) is default
        )
    if role == "trace_root_cause_analyzer":
        assert injected.select_trials._strategy_llm is None or injected.select_trials._strategy_llm(injected) is default
