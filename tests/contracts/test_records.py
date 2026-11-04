# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Current local records carry explicit identity without Platform metadata."""

import pytest
from doubles import make_candidate
from pydantic import ValidationError

from experimenter.entities import Candidate, ExperimentRun


def test_run_identity_survives_json_and_copy() -> None:
    run = ExperimentRun(id="run-1", strategy="evolutionary", agent="agent", summary="summary")
    assert ExperimentRun.model_validate_json(run.model_dump_json()) == run
    assert run.model_copy(deep=True) == run
    assert run.id == "run-1"
    with pytest.raises(ValidationError, match="frozen"):
        run.id = "run-2"


@pytest.mark.parametrize("field", ["id", "strategy"])
@pytest.mark.parametrize("value", [None, ""])
def test_run_requires_nonempty_identity_and_strategy(field: str, value: str | None) -> None:
    payload = {"id": "run-1", "strategy": "evolutionary", "agent": "agent"}
    if value is None:
        del payload[field]
    else:
        payload[field] = value
    with pytest.raises(ValidationError):
        ExperimentRun.model_validate(payload)


@pytest.mark.parametrize("field", ["workspace", "name", "project", "created_at", "updated_by", "parent", "db_version"])
def test_removed_metadata_is_not_part_of_current_records(field: str) -> None:
    run = ExperimentRun(id="run-1", strategy="evolutionary", agent="agent")
    candidate = make_candidate()
    for record in (run, candidate):
        assert field not in record.model_dump()
        with pytest.raises(ValidationError, match="Extra inputs"):
            type(record).model_validate({**record.model_dump(), field: "obsolete"})


def test_candidate_identity_is_run_and_label() -> None:
    candidate = make_candidate(label="agent-1", run_id="run-1")
    restored = Candidate.model_validate_json(candidate.model_dump_json())
    assert (restored.run_id, restored.label) == ("run-1", "agent-1")
    assert "id" not in restored.model_dump()
    with pytest.raises(ValidationError, match="Extra inputs"):
        Candidate.model_validate({**restored.model_dump(), "id": "obsolete"})
