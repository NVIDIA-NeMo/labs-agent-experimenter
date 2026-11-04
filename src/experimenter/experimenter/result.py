# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Experimenter's terminal result — a pure, storage-agnostic summary.

:class:`ExperimenterResult` is ephemeral: its data is unpacked into
:class:`~experimenter.entities.ExperimentRun` and
:class:`~experimenter.entities.Candidate` via
``backend.persist_result()``. It is fully recoverable from entity store
queries after a completed run.
"""

from pydantic import BaseModel, Field

from experimenter.entities import Candidate


class ExperimenterResult(BaseModel):
    """Ephemeral output of one Experimenter run.

    Passed to ``backend.persist_result()`` which writes it into the entity
    store (ExperimentRun status/summary + winner Candidate id). All fields
    are recoverable from entity queries after persistence.
    """

    summary: str = Field(
        min_length=1,
        description=(
            "Brief natural-language summary of the optimization run and its "
            "outcome, for the developer reading the result."
        ),
    )
    run_id: str = Field(
        min_length=1,
        description="ExperimentRun entity id updated by persist_result.",
    )
    progress_completed: int = Field(
        ge=0,
        description="Units of work the strategy reported finished — rounds, trials, whatever it counts.",
    )
    winner: Candidate | None = Field(
        default=None,
        description=(
            "The best candidate from the run (highest validation reward). "
            "None when no candidate outperformed the baseline."
        ),
    )
