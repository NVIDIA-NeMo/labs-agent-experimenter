# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the Proposer must resolve or reject before its output reaches a Builder."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from doubles import make_candidate
from pydantic import ValidationError

from experimenter.entities import RewardRecord
from experimenter.experimenter.components.models import EvolutionTree, OptimizationType
from experimenter.experimenter.components.proposer import CodeChangeProposer, Improvement


def _improvement(ancestor: str, optimization_type: OptimizationType = "add_method") -> Improvement:
    return Improvement(
        ancestor=ancestor,
        optimization="add a retrieval step",
        root_cause="the agent never retrieves",
        expected_architecture="flowchart TD\n    agent --> retrieval --> answer\n",
        optimization_type=optimization_type,
        task_ids=["task-1"],
    )


def test_a_survivor_handle_is_its_domain_identity() -> None:
    survivor = make_candidate(label="agent-2")
    assert survivor.label == "agent-2"
    assert survivor.run_id == "run-1"
    assert "id" not in survivor.model_dump()


def test_evolution_tree_keeps_agent_handle_lineage() -> None:
    baseline = make_candidate(label="agent-0")
    child = make_candidate(
        label="agent-1",
        ancestor="agent-0",
        description="add a nullable-rule tool | preserve existing validation",
        optimization_type="add_tool",
        killed_generation=2,
    )
    child.generated_from.payload["root_cause"] = "nullable inputs are not handled"

    tree = EvolutionTree.from_candidates([baseline, child])

    assert [node.label for node in tree.lineage("agent-1")] == ["agent-0", "agent-1"]
    assert [node.label for node in tree.children("agent-0")] == ["agent-1"]
    assert tree.nodes["agent-1"].optimization_type == "add_tool"
    assert tree.nodes["agent-1"].candidate.generated_from.payload["root_cause"] == "nullable inputs are not handled"
    assert not tree.nodes["agent-1"].is_survivor


def test_evolution_tree_exposes_siblings_and_rewards() -> None:
    baseline = make_candidate(
        label="agent-0",
        rewards={"validation": RewardRecord(metrics={"reward": 0.3})},
    )
    improvement = make_candidate(
        label="agent-1",
        ancestor="agent-0",
        rewards={"validation": RewardRecord(metrics={"reward": 0.5})},
    )
    regression = make_candidate(
        label="agent-2",
        ancestor="agent-0",
        rewards={"validation": RewardRecord(metrics={"reward": 0.1})},
    )
    pending = make_candidate(label="agent-3", ancestor="agent-1")

    tree = EvolutionTree.from_candidates([baseline, improvement, regression, pending])

    assert [node.label for node in tree.children("agent-0")] == ["agent-1", "agent-2"]
    assert [node.label for node in tree.lineage("agent-3")] == ["agent-0", "agent-1", "agent-3"]
    assert tree.nodes["agent-1"].val_reward == {"reward": 0.5}
    assert tree.nodes["agent-2"].val_reward == {"reward": 0.1}


def test_evolution_tree_lineage_rejects_missing_and_cyclic_ancestors() -> None:
    baseline = make_candidate(label="agent-0", ancestor="missing")
    tree = EvolutionTree.from_candidates([baseline])
    with pytest.raises(KeyError, match="missing"):
        tree.lineage("agent-0")

    tree.nodes["agent-0"].candidate = baseline.model_copy(update={"ancestor": "agent-0"})
    with pytest.raises(ValueError, match="Cycle"):
        tree.lineage("agent-0")


def test_model_facing_metadata_keeps_agent_handle_lineage() -> None:
    child = make_candidate(label="agent-1", ancestor="agent-0")
    metadata = CodeChangeProposer._model_facing_metadata(child)

    assert metadata["ancestor"] == "agent-0"
    assert metadata["generated_from"]["ancestor"] == "agent-0"
    assert "id" not in metadata
    assert "run_id" not in metadata


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_relative_path",
    ["eval-and-optimize/agents/agent-0", "agents/agent-0"],
    ids=["local-layout", "openshell-layout"],
)
async def test_codeact_receives_queryable_tree_with_full_candidate_records(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, agent_relative_path: str
) -> None:
    agent_dir = tmp_path / agent_relative_path
    agent_dir.mkdir(parents=True)
    architecture = "flowchart TD\n    DABstepAgent --> solve\n"
    (agent_dir / "architecture.md").write_text(architecture, encoding="utf-8")
    baseline = make_candidate(label="agent-0", artifact=agent_dir.as_uri())
    child = make_candidate(
        label="agent-1",
        ancestor="agent-0",
        rewards={"validation": RewardRecord(metrics={"reward": 0.4})},
    )
    child.generated_from.payload["root_cause"] = "the agent misses nullable values"
    tree = EvolutionTree.from_candidates([baseline, child])
    received: dict[str, Any] = {}

    async def capture_context(**kwargs: Any) -> list[Improvement]:
        received.update(kwargs)
        return []

    monkeypatch.setattr("experimenter.experimenter.components.proposer.doc", lambda _value: "cards")
    proposer = SimpleNamespace(
        remote_shell=None,
        optimize=object(),
        _objective_metrics=[],
        _regression_metrics=[],
        _ethos=None,
        _run_with_context=capture_context,
        _model_facing_metadata=CodeChangeProposer._model_facing_metadata,
        _usable_improvements=CodeChangeProposer._usable_improvements,
        _validate_improvements=CodeChangeProposer._validate_improvements,
    )
    assert (
        await CodeChangeProposer.run(proposer, candidates=[baseline], evolution_tree=tree, round_num=3, max_proposals=1)
        == []
    )

    exposed = received["evolution_tree"]
    assert exposed is tree
    assert exposed.nodes["agent-1"].candidate.generated_from.payload["root_cause"] == (
        "the agent misses nullable values"
    )
    assert exposed.nodes["agent-1"].candidate.rewards["validation"].metrics == {"reward": 0.4}
    assert [candidate.label for candidate in exposed.survivors()] == ["agent-0", "agent-1"]
    assert [survivor["handle"] for survivor in received["survivors"]] == ["agent-0"]
    assert received["survivors"][0]["architecture"] == architecture


def test_an_unknown_ancestor_handle_remains_invalid() -> None:
    """An invented handle must not silently select a different survivor."""
    make_candidate(label="agent-2")

    usable = CodeChangeProposer._usable_improvements(
        [_improvement("agent-9"), _improvement("agent-2", optimization_type="add_tool")],
        known_ancestors={"agent-2"},
        allowed_types={"add_method", "add_tool"},
    )

    assert [improvement.ancestor for improvement in usable] == ["agent-2"]


def test_edit_tool_is_a_valid_optimization_type() -> None:
    """Existing tools can encode a domain procedure that needs correction."""
    improvement = _improvement("agent-2", optimization_type="edit_tool")

    usable = CodeChangeProposer._usable_improvements(
        [improvement], known_ancestors={"agent-2"}, allowed_types={"edit_tool"}
    )

    assert usable == [improvement]


def test_a_real_survivor_id_passes() -> None:
    usable = CodeChangeProposer._usable_improvements(
        [_improvement("agent-2")], known_ancestors={"agent-2"}, allowed_types={"add_method"}
    )

    assert len(usable) == 1
    CodeChangeProposer._validate_improvements(improvements=usable, max_proposals=3)


def test_an_empty_batch_is_a_normal_termination_signal() -> None:
    """The strategy owns the no-proposals fixed point and must be able to reach it."""
    assert CodeChangeProposer._validate_improvements(improvements=[], max_proposals=3) == []


def test_proposal_limit_keeps_the_first_distinct_changes() -> None:
    """Duplicate proposals do not consume slots in the bounded portfolio."""
    first = _improvement("agent-2")
    second = first.model_copy(update={"optimization": "validate retrieved evidence"})
    third = first.model_copy(update={"optimization": "check the final answer"})
    improvements = [first, first.model_copy(), second, third]

    kept = CodeChangeProposer._validate_improvements(improvements=improvements, max_proposals=2)

    assert kept == [first, second]
    assert len(improvements) == 4


def test_a_batch_where_every_ancestor_is_unknown_still_fails_loudly() -> None:
    """Dropping them all would leave the round silently proposing nothing."""
    unresolved = [_improvement("agent-9")]

    with pytest.raises(ValueError, match="None of the Proposer's 1 improvements were usable"):
        CodeChangeProposer._usable_improvements(unresolved, known_ancestors={"agent-2"}, allowed_types={"add_method"})


def test_a_near_miss_optimization_type_is_dropped_not_fatal() -> None:
    """`edit_method` for `edit_concrete_method` ended a real run at round two.

    There are twenty-one valid types, so a near miss is as likely as a wrong ancestor, and
    this check runs after the CodeAct loop where raising buys no retry.
    """
    usable = CodeChangeProposer._usable_improvements(
        [_improvement("id-a", optimization_type="edit_method"), _improvement("id-a", optimization_type="add_method")],
        known_ancestors={"id-a"},
        allowed_types={"add_method", "edit_concrete_method"},
    )

    assert [improvement.optimization_type for improvement in usable] == ["add_method"]


def test_two_improvements_may_share_an_optimization_type() -> None:
    """#1163: a repeated type is not evidence of a malformed batch.

    There are twenty-one optimization types and two genuinely different edits to the same
    method share one, so raising here ends a paid-for round over nothing. A real
    duplicate is caught by the text check below instead. This killed a live
    generalization run, where the Proposer returned two distinct fixes both typed
    `edit_concrete_method`.
    """
    kept = CodeChangeProposer._validate_improvements(
        improvements=[
            _improvement("id-agent-0", optimization_type="edit_concrete_method"),
            Improvement(
                ancestor="id-agent-0",
                optimization="reorder the dispatch chain",
                root_cause="the list handler shadows the count handler",
                expected_architecture="flowchart TD\n    agent --> dispatch --> answer\n",
                optimization_type="edit_concrete_method",
                task_ids=["task-2"],
            ),
        ],
        max_proposals=2,
    )

    assert [improvement.optimization for improvement in kept] == [
        "add a retrieval step",
        "reorder the dispatch chain",
    ]


def test_the_same_optimization_text_twice_is_dropped_to_one() -> None:
    """Identical text is a real duplicate: building it twice buys nothing."""
    kept = CodeChangeProposer._validate_improvements(
        improvements=[_improvement("id-agent-0"), _improvement("id-agent-0", optimization_type="add_tool")],
        max_proposals=2,
    )

    assert len(kept) == 1


def test_a_type_used_in_an_earlier_round_may_be_used_again() -> None:
    """#1163: optimization-type history must never become a validator allowlist.

    A real multi-round run died after rounds 1 and 2 improved the agent with
    `edit_concrete_method` and round 3 proposed refining it with the same type.
    """
    all_types = {"add_method", "edit_concrete_method"}

    usable = CodeChangeProposer._usable_improvements(
        [_improvement("id-agent-0", optimization_type="edit_concrete_method")],
        known_ancestors={"id-agent-0"},
        allowed_types=all_types,  # the full vocabulary, not the untried remainder
    )

    assert [improvement.optimization_type for improvement in usable] == ["edit_concrete_method"]


def test_reusable_repair_context_reaches_builder_payload() -> None:
    improvement = Improvement(
        ancestor="agent-2",
        optimization="add one reusable restriction matcher",
        root_cause="the agent reconstructs one restriction invariant inconsistently",
        supporting_root_causes=["null scalar excluded", "empty list excluded"],
        shared_contract="restriction and candidate value -> applicability boolean",
        expected_architecture="flowchart TD\n    solver --> applicability --> answer\n",
        optimization_type="add_concrete_method",
        task_ids=["task-null", "task-empty"],
    )

    proposal = improvement.as_proposal()

    assert proposal.payload["supporting_root_causes"] == ["null scalar excluded", "empty list excluded"]
    assert proposal.payload["shared_contract"] == "restriction and candidate value -> applicability boolean"
    assert proposal.payload["expected_architecture"] == "flowchart TD\n    solver --> applicability --> answer\n"


def test_new_improvement_requires_expected_architecture() -> None:
    data = _improvement("agent-2").model_dump(exclude={"expected_architecture"})

    with pytest.raises(ValidationError, match="expected_architecture"):
        Improvement.model_validate(data)


@pytest.mark.parametrize(
    "architecture",
    [
        pytest.param("a prose description", id="prose"),
        pytest.param("```mermaid\nflowchart TD\n```", id="fenced-mermaid"),
    ],
)
def test_expected_architecture_requires_mermaid_source(architecture: str) -> None:
    data = _improvement("agent-2").model_dump()
    data["expected_architecture"] = architecture

    with pytest.raises(ValidationError, match="expected_architecture must start with a Mermaid flowchart"):
        Improvement.model_validate(data)
