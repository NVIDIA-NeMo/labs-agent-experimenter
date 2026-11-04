<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GAIA2 LangChain MCP baseline

## Goal

Solve one GAIA2 simulated-assistant scenario using only the task-provided `are`
MCP server and its simulated apps.

## Tools and boundaries

- Discover and call the MCP tools exposed by `are`; begin with
  `AgentUserInterface__get_last_message_from_user`.
- Use `are_wait_for_notification` and `are_get_time` for dynamic or temporal
  scenarios.
