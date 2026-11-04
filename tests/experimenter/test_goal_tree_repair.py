# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from experimenter.entities import Dataset
from experimenter.experimenter.components.goal_tree import (
    GoalNode,
    GoalTree,
    GoalTreeConfig,
    GoalTreeGenerator,
)


def _initial_tree() -> GoalTree:
    return GoalTree(
        task_id="gaia2",
        root=GoalNode(
            id="root",
            goal="Complete the task",
            weight=1.0,
            children=[
                GoalNode(
                    id="execute-and-check-operations",
                    goal="Execute and check the required operations",
                    weight=0.34,
                ),
                GoalNode(id="inspect-results", goal="Inspect the results", weight=0.33),
                GoalNode(id="report-outcome", goal="Report the outcome", weight=0.33),
            ],
        ),
    )


def _generator(config: GoalTreeConfig) -> GoalTreeGenerator:
    generator = object.__new__(GoalTreeGenerator)
    generator._config = config
    return generator


def _updated_tree(*, generation: int | None = None, added_by: str | None = None) -> GoalTree:
    tree = _initial_tree()
    tree.root.children[0].children = [
        GoalNode(
            id="execute-and-check-operations-core",
            goal="Execute and check the core operations",
            weight=1.0,
            added_at_generation=generation,
            added_by=added_by,
        )
    ]
    return tree


def _fake_update_returning(
    tree_factory: Callable[[], GoalTree], validation_errors: list[str | None]
) -> Callable[..., Awaitable[GoalTree]]:
    async def fake_update(*args: Any, validation_error: str | None = None, **kwargs: Any) -> GoalTree:
        validation_errors.append(validation_error)
        return tree_factory()

    return fake_update


@pytest.mark.asyncio
async def test_update_stamps_a_new_legal_max_depth_node(monkeypatch: pytest.MonkeyPatch) -> None:
    prior_tree = _initial_tree()
    validation_errors: list[str | None] = []
    monkeypatch.setattr(
        GoalTreeGenerator,
        "_update",
        _fake_update_returning(_updated_tree, validation_errors),
    )
    generator = _generator(GoalTreeConfig(max_initial_depth=2, max_depth=3))

    updated = await generator.update(prior_tree, "analysis", 1, Dataset(id="gaia2"))

    new_node = updated.root.children[0].children[0]
    assert new_node.id == "execute-and-check-operations-core"
    assert new_node.added_at_generation == 1
    assert new_node.added_by == "analyzer"
    assert validation_errors == [None]


@pytest.mark.asyncio
async def test_update_does_not_restamp_nodes_from_the_prior_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    prior_tree = _initial_tree()
    validation_errors: list[str | None] = []
    monkeypatch.setattr(
        GoalTreeGenerator,
        "_update",
        _fake_update_returning(lambda: prior_tree.model_copy(deep=True), validation_errors),
    )
    generator = _generator(GoalTreeConfig())

    updated = await generator.update(prior_tree, "analysis", 3, Dataset(id="gaia2"))

    assert all(node.added_at_generation is None for node in updated._iter_nodes())


@pytest.mark.asyncio
async def test_update_leaves_an_existing_generation_stamp_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    prior_tree = _initial_tree()
    validation_errors: list[str | None] = []
    monkeypatch.setattr(
        GoalTreeGenerator,
        "_update",
        _fake_update_returning(lambda: _updated_tree(generation=7), validation_errors),
    )
    generator = _generator(GoalTreeConfig())

    updated = await generator.update(prior_tree, "analysis", 3, Dataset(id="gaia2"))

    new_node = updated.root.children[0].children[0]
    assert new_node.added_at_generation == 7
    assert new_node.added_by is None


@pytest.mark.asyncio
async def test_update_retries_then_names_the_last_genuine_violation(monkeypatch: pytest.MonkeyPatch) -> None:
    prior_tree = _initial_tree()
    invalid_tree = _updated_tree()
    invalid_tree.root.children[0].children[0].children = [
        GoalNode(id="too-deep", goal="This node exceeds max_depth", weight=1.0)
    ]
    validation_errors: list[str | None] = []
    monkeypatch.setattr(
        GoalTreeGenerator,
        "_update",
        _fake_update_returning(lambda: invalid_tree.model_copy(deep=True), validation_errors),
    )
    generator = _generator(GoalTreeConfig(validation_attempts=2))

    with pytest.raises(
        ValueError,
        match="goal tree update failed validation after 2 attempts: goal tree exceeds max depth 3 at node 'too-deep'",
    ):
        await generator.update(prior_tree, "analysis", 1, Dataset(id="gaia2"))

    assert validation_errors == [None, "goal tree exceeds max depth 3 at node 'too-deep'"]


@pytest.mark.asyncio
async def test_update_passes_a_valid_tree_through_without_retry_or_restamping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prior_tree = _initial_tree()
    returned_tree = prior_tree.model_copy(deep=True)
    validation_errors: list[str | None] = []
    monkeypatch.setattr(
        GoalTreeGenerator,
        "_update",
        _fake_update_returning(lambda: returned_tree, validation_errors),
    )
    generator = _generator(GoalTreeConfig(validation_attempts=2))

    updated = await generator.update(prior_tree, "analysis", 1, Dataset(id="gaia2"))

    assert updated == returned_tree
    assert validation_errors == [None]


@pytest.mark.asyncio
async def test_generate_retries_outer_validation_with_the_last_error(monkeypatch: pytest.MonkeyPatch) -> None:
    invalid_tree = _updated_tree()
    validation_errors: list[str | None] = []

    async def fake_generate(*args: Any, validation_error: str | None = None, **kwargs: Any) -> GoalTree:
        validation_errors.append(validation_error)
        return invalid_tree.model_copy(deep=True)

    monkeypatch.setattr(GoalTreeGenerator, "_generate", fake_generate)
    generator = _generator(GoalTreeConfig(validation_attempts=2))

    with pytest.raises(
        ValueError,
        match=(
            "goal tree generation failed validation after 2 attempts: "
            "initial goal tree nodes exceed max depth 2 at node 'execute-and-check-operations-core'"
        ),
    ):
        await generator.generate(Dataset(id="gaia2"))

    assert validation_errors == [
        None,
        "initial goal tree nodes exceed max depth 2 at node 'execute-and-check-operations-core'",
    ]
