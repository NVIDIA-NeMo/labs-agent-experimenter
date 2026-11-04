# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import inspect
from pathlib import Path
from typing import get_args

import pytest
from nooa.agentdoc import doc

from experimenter.experimenter.components.cards import Optimize
from experimenter.experimenter.components.coder import CodeEditBuilder
from experimenter.experimenter.components.models import OptimizationType
from experimenter.experimenter.components.proposer import CodeChangeProposer


def _proposal_contract() -> str:
    prompt = inspect.getdoc(CodeChangeProposer._run_with_context)
    assert prompt is not None
    return " ".join(prompt.lower().split())


def test_proposer_exposes_the_readme_levers() -> None:
    levers = Optimize()

    prompts = " ".join(doc(levers.prompts).lower().split())
    assert "needed behavior cannot be encoded as code" in prompts
    assert "should not run every time" in doc(levers.tools).lower()
    assert "conditional knowledge" in doc(levers.context).lower()
    assert "developer-controlled execution" in doc(levers.topology).lower()
    assert "runtime limits" in doc(levers.models_and_configs).lower()
    assert not hasattr(levers, "deterministic_code")


def test_prompt_examples_use_agentic_method_docstrings() -> None:
    card = doc(Optimize().prompts)

    assert "@strategy(CodeActStrategy" in card
    assert '"""Locate the bug in production code.' in card


def test_tool_examples_use_agentic_method_docstrings() -> None:
    card = doc(Optimize().tools)

    assert "@strategy(CodeActStrategy" in card
    assert '"""Inspect relevant schemas before constructing joins with ``self.sql``.' in card


def test_every_lever_has_a_call_to_action_and_example() -> None:
    levers = Optimize()

    for name in (
        "prompts",
        "tools",
        "context",
        "topology",
        "models_and_configs",
    ):
        card = doc(getattr(levers, name)).lower()
        assert "why pull this lever?" in card
        assert "## choose the subtype" in card
        assert "## approach" in card
        assert "### positive example" in card
        assert "### negative example" in card
        assert "## evidence of success" in card
        assert "## do not pull it when" in card


def test_lever_cards_route_every_optimization_type_exactly_once() -> None:
    optimize = Optimize()
    cards = [
        inspect.getdoc(type(card)) or ""
        for card in (
            optimize.prompts,
            optimize.tools,
            optimize.context,
            optimize.topology,
            optimize.models_and_configs,
        )
    ]

    for optimization_type in get_args(OptimizationType):
        assert sum(f"`{optimization_type}`" in card for card in cards) == 1


def test_simple_policy_separates_invocation_and_context_boundaries() -> None:
    policy = inspect.getdoc(Optimize)
    assert policy is not None
    policy = " ".join(policy.lower().split())

    assert "choose a lever, print its card" in policy
    assert "start from the trace evidence and follow this tree" in policy
    assert "is the missing behavior a rule, calculation, validation, or procedure?" in policy
    assert "can it be encoded as reliable code?" in policy
    assert "must it run at a fixed point in the workflow?" in policy
    assert "├─ yes → context" in policy
    assert "distinct reasoning stage, typed handoff, graph change" in policy
    assert "├─ yes → topology" in policy
    assert "└─ no, the llm chooses when → tools" in policy
    assert "one llm-backed method have the facts but reason poorly?" in policy
    assert "├─ yes → prompts" in policy
    assert "├─ yes → models_and_configs" in policy
    assert "recheck the root cause; do not propose a change yet" in policy


def test_models_and_configs_lever_owns_the_catalog_override(tmp_path: Path) -> None:
    catalog_path = tmp_path / "models.yaml"
    catalog_path.write_text(
        """default_endpoint: https://inference.example.test/v1
default_api_key_env: TEST_API_KEY
id_field: model_id
models:
  - model_id: test/model
    provider: test
    range: test
    notes: Test-only model
"""
    )

    catalog = Optimize(model_catalog_path=catalog_path).models_and_configs.read_model_catalog()

    assert [model.model_id for model in catalog.models] == ["test/model"]


def test_packaged_catalog_endpoint_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    lever = Optimize().models_and_configs
    monkeypatch.delenv("INFERENCE_BASE_URL", raising=False)

    with pytest.raises(ValueError, match=r"INFERENCE_BASE_URL is required: the model catalog's default_endpoint"):
        lever.read_model_catalog()
    assert lever.read_model_catalog(resolve_endpoints=False).models

    monkeypatch.setenv("INFERENCE_BASE_URL", "https://inference.example.test/v1")
    assert lever.read_model_catalog().default_endpoint == "https://inference.example.test/v1"


def test_coder_guidance_identifies_the_topology_card() -> None:
    guidance = inspect.getdoc(CodeEditBuilder.apply_change)
    assert guidance is not None

    assert "self.optimize.topology" in guidance
    assert "self.optimize.optimize_" not in guidance


def test_topology_lever_covers_deterministic_code_and_topology() -> None:
    contract = doc(Optimize().topology).lower()

    assert "developer-controlled execution" in contract
    assert "when python knows the operation applies" in contract
    assert "add_concrete_method" in contract
    assert "split_method" in contract
    assert "add_subagent" in contract


def test_tool_lever_owns_conditionally_invoked_local_calculations() -> None:
    contract = " ".join(doc(Optimize().tools).lower().split())

    assert "behavior can be encoded as code" in contract
    assert "should not run every time" in contract
    assert "local calculation" in contract
    assert "if python knows when it must run, use `topology`" in contract


def test_context_lever_excludes_executable_documented_rules() -> None:
    contract = " ".join(doc(Optimize().context).lower().split())

    assert "unconditional knowledge, a system prompt, memory policy" in contract
    assert "use skills for conditional knowledge" in contract
    assert "`edit_context`" in contract
    assert "documented formula or algorithm is still code" in contract
    assert "formula, parser, validator, aggregation, transformation" in contract
    assert "use `tools` if the model decides when it applies" in contract


def test_each_lever_keeps_its_distinct_subtype_guidance() -> None:
    optimize = Optimize()
    prompts = doc(optimize.prompts).lower()
    tools = doc(optimize.tools).lower()
    context = doc(optimize.context).lower()
    topology = doc(optimize.topology).lower()
    models_and_configs = doc(optimize.models_and_configs).lower()

    for approach in ("edit one method's judgment contract", "convert brittle code into judgment"):
        assert approach in prompts

    for approach in ("add an agent-callable capability", "repair a tool contract", "remove a harmful capability"):
        assert approach in tools

    for approach in ("add or correct reusable guidance",):
        assert approach in context

    for approach in (
        "enforce a deterministic edge",
        "change method topology",
        "isolate context with a subagent",
    ):
        assert approach in topology

    for approach in ("change a model assignment", "adjust a binding limit"):
        assert approach in models_and_configs


def test_policy_prefers_code_then_routes_by_invocation_control() -> None:
    contract = " ".join(doc(Optimize()).lower().split())

    assert "must it run at a fixed point in the workflow?" in contract
    assert "no, the llm chooses when → tools" in contract
    assert "use `models_and_configs` only after ruling out the other levers" in contract
