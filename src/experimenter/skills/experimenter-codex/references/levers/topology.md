<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- GENERATED from experimenter/components/cards.py by tests/codex_skill/test_levers.py; do not edit. -->

> Change developer-controlled execution, graph topology, or context boundaries. Covers concrete methods, LLM-backed agentic methods, and subagents.

# Lever: Topology

## Why pull this lever?

Pull this lever when Python can encode the sequence of actions and determine when they
must run. Use it for Python-controlled calls, emitting events or notices, history
handling, graph changes, and subagent boundaries.

The examples use NOOA where they show framework APIs, but the same principles apply to
equivalent mechanisms in other frameworks.

## Choose the subtype

### Enforced deterministic execution

| Situation | Optimization type |
| --- | --- |
| A codable operation is missing from a program-controlled execution point whose applicability Python can determine | `add_concrete_method` |
| Concrete logic, signature, call-site wiring, error handling, output path, or schema is wrong | `edit_concrete_method` |
| A concrete helper is unused or superseded | `remove_concrete_method` |
| An LLM-backed method performs fully specifiable mechanical work | `make_method_concrete` |

### LLM-backed graph topology in the same context

| Situation | Optimization type |
| --- | --- |
| A distinct reasoning phase with a typed handoff is missing | `add_method` |
| A reasoning node contributes no unique judgment or transformation | `remove_method` |
| One method mixes phases and loses intermediate conclusions | `split_method` |
| Adjacent methods merely paraphrase each other, repeating instructions or evidence without adding a distinct result | `merge_method` |

### Isolated context

| Situation | Optimization type |
| --- | --- |
| Work needs a separate history, instructions, tools, model, or state | `add_subagent` |
| A subagent provides no useful isolation and only adds overhead | `remove_subagent` |

## Approach: enforce a deterministic edge

When Python knows the operation applies, call it from the workflow and pass its typed
result to the LLM-backed method. A helper is not wired until a real caller invokes it.
The implementation may span related helper functions, classes, and modules.
Do not invent that caller: name it or add the routing edge. If an LLM must interpret an
open-ended request to decide relevance, the helper is a `tool`, not topology.

### Positive example: guarantee a mandatory parsing step

```python
class SWEAgent(Agent):
    def parse_failures(self, output: str) -> list[str]:
        return [
            line.removeprefix("FAILED ").strip()
            for line in output.splitlines()
            if line.startswith("FAILED ")
        ]

    async def solve(self, issue: str, repo: str) -> Patch:
        output = await self.run_tests(repo)
        failures = self.parse_failures(output)
        return await self._write_patch(issue, failures)
```

Repair recoverable failures with useful fallback results instead of process exits, and
match verifier-required output paths and schemas.

### Negative example: invent brittle routing for a model-chosen operation

```python
class DataAgent(Agent):
    async def answer(self, request: str) -> Answer:
        schema = None
        if any(word in request.lower() for word in ("table", "sql", "database")):
            schema = self.inspect_database()
        return await self.reason(request, schema=schema)
```

This keyword guard cannot reliably determine whether database inspection is relevant;
that decision requires interpreting the request. Expose inspection as a `tool` so the
LLM-backed method can choose it, instead of inventing a program-controlled edge.

### Positive example: warn before the next tool decision

If traces show the agent continuing to call tools until its deadline, add a concrete
clock check at the tool boundary. The existing dispatcher must call it after recording
the tool result, so the warning appears in recent history before the next decision.
A method the agent may choose to call does not provide the same guarantee.

```python
from time import monotonic

from nooa.events import Feedback

class ResearchAgent(Agent):
    def time_warning(self) -> str | None:
        remaining = self.deadline - monotonic()
        if remaining >= 60:
            return None
        return f"Only {max(0, remaining):.0f}s remain; finish with the evidence collected."

    async def step(self, tool_call: ToolCall) -> ToolResult:
        result = await self.execute_tool(tool_call)
        if warning := self.time_warning():
            self.event_manager.add(Feedback(content=warning))
        return result
```

`Feedback` is a model-visible user-role event. Keep the runner's hard timeout; the
reminder only helps the agent decide how to use its remaining time.

## Approach: change method topology

Add a method only for a distinct analytical concern with a typed output. Split at
natural phase boundaries such as evidence gathering versus inference. Merge adjacent
methods when one merely restates the other. Remove a method only after traces show no
unique contribution. Update the public entrypoint and every typed handoff.

### Positive example: compact history after a tool result

If earlier tool results crowd out the next decision, add a compaction step after the
tool returns. Summarize completed turns and replace them in the active history that
the model reads. Keep the originals in an archive if later inspection is needed.

```python
class ResearchAgent(Agent):
    async def compact_history(self, old_turns: list[Turn]) -> Summary:
        return await self.summary_model.summarize(old_turns)

    async def step(self, tool_call: ToolCall) -> ToolResult:
        result = await self.execute_tool(tool_call)
        if self.history.token_count() > self.context_budget:
            old_turns = self.history.completed_turns_to_compact()
            if old_turns:
                summary = await self.compact_history(old_turns)
                self.history.replace(old_turns, summary)
        return result
```

The summary call uses a separate context, so its own transcript does not refill the
active history. The typed summary is the new method's handoff; the caller must replace
the selected active history before the next model call. Keep the current tool exchange
intact.

## Approach: isolate context with a subagent

Add a subagent because work should not share the main history—not merely because it has
several steps. Give it its own relevant context and pass only typed inputs and outputs.
Remove it when isolation gives no measured benefit; retain it if collapsing contexts
causes overflow, lost conclusions, or inconsistent results.

## Do not pull it when

- The LLM-backed method must recognize whether the current task needs a capability and
  choose when to call it → `tools`, even if the capability is local and deterministic.
- One existing method judges correct facts incorrectly → `prompts`.
- Selectively relevant reusable knowledge is absent → `context`.
- The graph is sound and only capacity or a limit fails → `models_and_configs`.

## Evidence of success

Traces show the intended node and edge; enforced operations always run when
applicable; typed conclusions survive between phases; subagents have genuinely
isolated context; and redundant nodes disappear without unjustified latency.
