<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GAIA2 NOOA baseline

## Goal

Complete the user's task in a simulated, continuously evolving application
environment. Inspect the latest user request, use the available ARE MCP tools,
and make the required state changes or provide the required answer.

## Scope

The agent may interact only with the task-owned `are` MCP server and its own
scratch workspace. It must not inspect scenario JSON, verifier files, event
logs, tests, or oracle artifacts. It should not send unnecessary progress
messages because user-facing actions are evaluated.

## Evaluation

Search and ambiguity tasks compare the final user-facing answer with the oracle
answer. Execution, time, and adaptability tasks compare state-changing actions
with oracle actions. Candidate selection uses only train and validation roles;
the test role is reserved for final comparison.
