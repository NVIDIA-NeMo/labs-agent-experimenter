# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pin the half of type reuse that lives in the prompt rather than the validator.

`CodeChangeProposer._run_with_context` is a CodeAct prompt, so its docstring is the
instruction the model follows. `_filter_improvements` accepting a repeated
`optimization_type` only stops the run from dying on one; if the prompt still
requires every type to be untried, the model never proposes one and the
allowance is unreachable. These tests keep the two halves in agreement.
"""

from __future__ import annotations

import inspect

from experimenter.experimenter.components.cards import ToolsLever
from experimenter.experimenter.components.coder import CodeEditBuilder
from experimenter.experimenter.components.proposer import CodeChangeProposer, Improvement
from experimenter.experimenter.strategies.evolutionary import EvolutionaryStrategy


def _proposal_contract() -> str:
    """The prompt with whitespace collapsed, so assertions do not hinge on where it wraps."""
    doc = inspect.getdoc(CodeChangeProposer._run_with_context)
    assert doc is not None, "CodeChangeProposer._run_with_context must keep its docstring; it is the prompt"
    return " ".join(doc.lower().split())


def test_contract_allows_stopping_when_no_evidence_backed_change_remains() -> None:
    """The model must not invent work after all diagnosed root causes are exhausted."""
    contract = _proposal_contract()
    assert "otherwise return `[]`" in contract


def test_contract_uses_short_survivor_handles_for_ancestry() -> None:
    """The run-scoped candidate identity is the handle the LLM sees and returns."""
    contract = _proposal_contract()
    assert "each improvement.ancestor must exactly equal one of `survivors[*].handle`" in contract
    assert "each {handle, reward" in contract


def test_contract_allows_a_singleton_root_cause_to_remain_isolated() -> None:
    contract = _proposal_contract()

    assert "pick 1-3 tasks" in contract
    assert "do not pad with unrelated passing tasks" in contract


def test_contract_allows_read_only_candidate_source_inspection() -> None:
    """The proposer can inspect implementation details before choosing an intervention."""
    contract = _proposal_contract()

    assert "evolution_tree.list_candidate_files(handle)" in contract
    assert "evolution_tree.read_candidate_file(handle, relative_path)" in contract
    assert "source inspection is read-only" in contract
    assert "do not read source files" not in contract
    assert "do not open source files" not in contract


def test_contract_keeps_proposals_at_graph_level_after_source_inspection() -> None:
    """Source inspection informs architecture-level proposals without prescribing code."""
    contract = _proposal_contract()
    description = Improvement.model_fields["optimization"].description
    assert description is not None

    assert "graph-level architect" in contract
    assert "optimization` as the graph-level" in contract
    assert "reject any draft that names a" in contract
    assert "must not reference source file paths" in description.lower()


def test_builder_contract_allows_a_cohesive_tool_group() -> None:
    """Tool cards and builder prompts consistently treat a tool group as one change."""
    card = " ".join((inspect.getdoc(ToolsLever) or "").lower().split())
    apply = " ".join((inspect.getdoc(CodeEditBuilder.apply_change) or "").lower().split())
    review = " ".join((inspect.getdoc(CodeEditBuilder._refine_subproblem_with_scripts) or "").lower().split())
    assert "cohesive collection of tools" in card
    assert "cohesive collection of tools" in apply
    assert "cohesive capabilities" in review
    assert "one tool means one function" not in review


def test_contract_allows_complete_reusable_capabilities() -> None:
    """The proposal can include the code and integration needed for a complete capability."""
    contract = _proposal_contract()

    assert "supporting methods, modules" in contract
    assert "semantic inputs" in contract
    assert "primary lever" in contract
    assert "may expose multiple related operations" in contract
    assert "need not be one function or share an identical failure mechanism" in contract
    assert "mix multiple levers" not in contract
    assert "cannot replace the minimal candidate" not in contract


def test_contract_forbids_deliberate_runtime_failure_as_agent_behavior() -> None:
    contract = _proposal_contract()

    assert "do not propose exceptions, non-zero process exits" in contract
    assert "must complete and return its best available result" in contract


def test_proposer_contract_chooses_capability_boundaries_from_evidence() -> None:
    """Complete capabilities retain causal attribution without a mandatory symptom patch."""
    contract = _proposal_contract()
    assert "choose the repair boundary from the evidence" in contract
    assert "do not require a narrower symptom patch" in contract
    assert "root cause and trace evidence choose both the scope and intervention" in contract
    assert "frequency alone does not determine" in contract
    assert "clear causal attribution" in contract


def test_merge_contract_preserves_diagnoses_and_allows_shared_capabilities() -> None:
    """The merger is the upstream scope boundary for every later proposal."""
    contract = inspect.getdoc(EvolutionaryStrategy.merge_analysis)
    assert contract is not None
    contract = " ".join(contract.lower().split())
    assert "keep diagnoses precise" in contract
    assert "complete reusable repair contract" in contract
    assert "do not require a narrower symptom patch first" in contract
    assert "choose the intervention mechanism only when the evidence supports it" in contract
    assert "frequency alone does not determine" in contract
    assert "clear causal attribution" in contract
