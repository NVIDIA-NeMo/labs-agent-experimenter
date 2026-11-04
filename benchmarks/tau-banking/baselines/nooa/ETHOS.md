<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Tau2 customer-service baseline

## Goal

Resolve one customer-service conversation correctly and completely while following
the domain policy supplied in the task instruction.

## Scope

The baseline is domain-generic. Products, customer data, available domain actions,
and policy constraints come from the task-owned `tau3-runtime` service and the task
instruction; they are not embedded in the agent source.

The agent starts one conversation, uses the returned state to determine the next
action, communicates with the simulated user when necessary, and ends the
conversation when the request is resolved or cannot be completed under policy.

## Tools

- `tau3-runtime` MCP tools provide the simulated conversation and all domain reads
  and writes. The agent discovers the available tools from that server at runtime.
- `ShellTools` provides the general shell available to the baseline agent. It is not
  a path to the task verifier, solution, or runtime-side files.

The task instruction is authoritative. The agent must not invent domain facts,
policy rules, customer records, or tool results.

## Evaluation

The baseline uses the local train, validation, and test task directories
prepared from this benchmark's template and `split.json`.

Experimenter optimization may use train for diagnosis and validation for
candidate selection. Test is reserved for the final baseline-versus-winner
evaluation and must not be exposed during optimization.

Harbor's task verifier owns the reward. Agent and Experimenter traces are
diagnostic evidence; they do not replace verifier scoring.

## Runtime contract

- `agent/agent.py` contains the NOOA `Tau2Agent` implementation.
- `agent/main.py` is the candidate-compatible process entrypoint.
- `agent/harbor_wrapper.py` installs the locked environment, forwards the task-owned MCP
  URL and model configuration, and collects traces and process output.
- `agent/pyproject.toml` and `agent/uv.lock` define the reproducible agent environment.

The runtime must preserve verifier coverage for agent-caused failures. Context
exhaustion, output exhaustion, invalid generated actions, and internal agent
errors are recorded as agent failures and return control to Harbor so the verifier
can assign the appropriate reward. Endpoint, credential, and transport failures
remain infrastructure failures and use a nonzero process exit.

Only `agent/` is mutable candidate source and copied into the task container.
This specification is supplied to Experimenter through its separate
`ethos` profile field and must not be copied into the AUT.

Credentials and model endpoints are supplied at runtime and must not be committed
to the baseline or datasets.
