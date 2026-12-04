# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep native ARE turn transitions on the sidecar's manually advanced clock."""

from functools import partial

from are.simulation.environment import Environment
from are.simulation.scenarios.scenario_imported_from_json.benchmark_scenario import (
    BenchmarkScenarioImportedFromJson,
    build_event_id_to_turn_idx,
)
from are.simulation.scenarios.scenario_imported_from_json.utils import extract_execution_metadata
from are.simulation.scenarios.utils.turn_conditions import dummy_trigger_condition


def initialize_scenario(scenario: BenchmarkScenarioImportedFromJson) -> None:
    """Unlock follow-up turns from real deliveries and map native placeholders."""
    scenario.initialize()
    build_event_id_to_turn_idx(scenario)
    metadata = extract_execution_metadata(scenario)
    scenario.initialize_turns(trigger_condition=partial(dummy_trigger_condition, execution_metadata=metadata))


class ManualClockEnvironment(Environment):
    """Advance only through sidecar ticks, including across native turn transitions."""

    def resume(self) -> None:
        """Keep native turn callbacks from waking the background event loop."""
        self.pause()
