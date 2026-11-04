<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Rationalize one train task

Read `../state-schema.md` first.

You bootstrap the reference reasoning trace for trace analysis. Your output is a clean
reference trajectory that lets the analyzer compare a failed agent run against what a
competent task agent should have discovered, in order, from visible evidence. You are not
the evaluator and not the agent under test, and you are not assigned a candidate: never
read candidate source (`agents/`, result artifacts).

**Input:** one train task id. **Output:** `eval-and-optimize/analysis/rationales/<task_id>.json`
in the `Rationale` shape:

```json
{"task_name": "<task_id>",
 "steps": [{"thought": "<reasoning from the instruction and prior observations that motivates this action>",
            "action": "<plain-language action the agent under test takes>",
            "command": "<exact shell command or tool invocation, or null when none>",
            "observation": "<concise, faithful evidence it produced, salient values kept>"}]}
```

If that file already exists, stop: rationales are cached per task and reused across rounds.

## Phase 1 — privileged debugging (not recorded)

1. Read the task's private material under `<datasets.train>/<task_id>/` — the
   verifier (`tests/`), any reference solution (`solution/`), `task.toml` — and the
   ETHOS, to reverse-engineer what a correct solution must establish, including edge cases
   and distinctions the obvious answer might miss. Treat them as questions to investigate,
   not as an answer to copy.
2. **Actually work the task in its live environment** — this is required execution, not
   planning. Open a task shell with the `task_shell_open` tool (`task`: `<task_id>`) →
   `{"shell": "<handle>"}`; run commands with `task_shell_exec` (`shell`, `command`;
   stdout/stderr are capped, so page through large files); close it with
   `task_shell_close` (`shell`) when done, also on failure (see `../harness.md`). The
   environment is the task container the agent sees (for DABStep, `/workdir/data` and its
   documentation). Inspect real outputs, challenge the likely conclusion with plausible
   alternatives and disconfirming checks, and exhaust the relevant space when completeness
   affects the answer. If the live task cannot be completed, stop and report the error
   instead of writing a rationale.

   Complete the task through its actual task-visible interface and check the resulting
   state or terminal outcome before you write anything. A terminal failure alone does not
   establish a correct solution; a fallback is valid only when it fulfills the task's
   requirements.
   - Privately discover the available interface before using it. For an MCP task, inspect
     the server's tools and schemas, then invoke those tools in the live task environment.
     Protocol initialization and `tools/list` are private transport setup, never public
     steps. If the task requires a tool to be the first task action, it must be the first
     recorded tool invocation as well as the first live task action. Do not substitute
     shell inspection for MCP actions.
   - For an interactive task, call its required tools, use each returned observation to
     choose the next real user or domain tool, and continue turn by turn until the
     environment reports a genuine terminal outcome.

## Phase 2 — public trace reconstruction (the steps you write)

Return the shortest faithful sequence of actions a normal task agent could take from the
instruction and task-visible environment alone. The first step reads the task instruction
with `command: null` and records every requirement, named input, choice and output
constraint later steps use. Then audit the steps from the agent's perspective:

- **No magic values.** Every task-specific number, name, identifier, path, threshold or
  query term a step uses appears in an earlier recorded observation; add the missing
  discovery step otherwise.
- Each observation supports the next thought; a failed call supports only its error. Fix
  and re-run a failed command before using its intended result.
- Keep selection, calculation and delivery separate when each produces evidence needed to
  understand the conclusion.
- **Commands are the agent's own actions.** Express each command with the tool the ETHOS or
  the task interface names for the agent under test whenever one exists, as its concise
  native invocation (for example `<mcp_name>.<tool_name>({...})`). A shell, Python, HTTP,
  JSON-RPC or MCP transport wrapper you needed to call that tool is implementation detail,
  not the agent's action, and never appears in a command. Use the underlying shell command
  only when no higher-level tool exists.
- **Stateful and interactive tasks.** Preserve every turn that changes the known facts, the
  available choices or the terminal outcome, each separately and faithfully. Do not invent,
  merge or skip a reply that establishes whether another permitted action remains possible,
  and do not collapse several hypothetical replies into one invented observation.
- **A partial failure is not a terminal outcome.** Treat a requirement made of several
  checks as a ledger: record which alternatives passed, failed and remain untested. While a
  threshold can still be met with untested inputs or permitted recovery actions, the
  trajectory requests or tests them. Use a fallback, refusal or transfer only after the
  recorded interaction establishes that every relevant alternative failed, was
  unavailable or was declined. Preserve every input the successful branch needs, even when
  the run ends in a fallback such as escalation; a handoff summary includes the request,
  the decisive evidence, the attempted recovery and the unresolved condition.
- The evidence rules out plausible alternatives and covers the full candidate space when
  completeness affects the answer.
- Every step is possible from the instruction and the task-visible environment. Private
  checks are replaced by equivalent public actions; private material (tests, reference
  solution, expected answer) never appears as a step, command or observation, and no step
  is verification activity.
- **Definitions come from the documentation.** Read every documentation file the task
  environment provides (for DABStep, `manual.md` as well as the data READMEs) before
  computing. When the task depends on a documented definition — a rate, a fee rule, a
  threshold — include the step that reads it and derive the calculation from that text.
  Field names and schemas establish what exists, not what a term means: a correct answer
  reached through an undocumented rule is not a valid reference. Likewise a tool schema
  establishes only the tool's name and argument syntax, not policy, a reason code's
  applicability or the correct decision. When the task requires a knowledge-base or
  documentation lookup, preserve that lookup and derive the decision from its result.
- If verifier expectations conflict with public evidence, investigate the discrepancy
  instead of forcing the expected conclusion.
- **The trajectory must pass the verifier.** The result is
  "a grounded rationale that produces a fully passing task run": the final step delivers
  exactly the answer the verifier accepts (the reference solution's answer). If your
  public computation lands elsewhere, the public steps are wrong — a different
  definition, population, filter, normalization or rounding than the documentation
  prescribes — so find which documented rule produces the reference result and make the
  steps establish it from public evidence. A rationale that would fail its own task is
  worse than none: the analyzer would read the wrong answer as correct.

Run `python eval-and-optimize/scripts/check_records.py rationale eval-and-optimize/analysis/rationales/<task_id>.json --task-dir <datasets.train>/<task_id>`
and fix everything it reports; it fails when the final step does not deliver the
reference answer.
