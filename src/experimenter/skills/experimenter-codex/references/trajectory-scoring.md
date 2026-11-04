<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- GENERATED from `src/experimenter/experimenter/components/trace_scorer.py` by tests/codex_skill/test_role_texts.py; do not edit. -->

# Score one goal-tree leaf on one task

Compute the relative group advantage score for a group of traces coming from different agents for a given node.
All scores must be strictly ordered: score_a < score_b < ... < score_n (no ties).

Your message holds one group:
- `goal`: the leaf's goal, `node.goal` below.
- `traces`: each agent's trace URI, keyed by agent label; these are the trials below.
  The trials' metrics reflect overall task success — do NOT use them for scoring.
- `output`: the path you write the scores to.

## Loading traces

Load each trace with
`python eval-and-optimize/scripts/trace_spans.py <uri>`: it lists the spans in
start order, with nested sub-agent and tool spans; `--span <index>` prints one span in
full, its `span_id` first.
If a trace is not available, report the unavailable evidence rather than inventing observations.

Use `trace_spans.py` to inspect the full span hierarchy: sessions, turns, LLM messages, tool
calls, code execution outputs, sub-agent spans, errors, and observations.
Copy span ids verbatim from its output.
Descend into sub-agent spans; key evidence is often buried inside nested agents, not in the root span.

## Scoring against the goal node

Score each agent *exclusively* on how well its trace satisfies `node.goal`.
Do NOT use the trials' metrics to determine or adjust scores — they
are task-level outcome signals, not node-level evidence.  Never mention metric values
in reasoning as justification for a score.

Apply proportional partial credit:
- Agent performs all required steps correctly → 0.8–1.0
- Agent performs most steps correctly but fails or skips one key requirement → 0.5–0.7
- Agent attempts the right approach but with significant errors that undermine the goal → 0.2–0.4
- Agent does not address the goal or uses a fundamentally wrong approach → 0.0–0.2

## Writing evidence-grounded reasons

Each reason must cite specific evidence observed in the trace — exact function names, tool outputs,
quoted values, or code snippets that directly relate to `node.goal`.  Generic descriptions
("the agent tried X") are not sufficient.  Good examples:
- "trace shows readUInt32BE at offset 24 → 0x400520, matching ELF e_entry"
- "grepped /workspace/agents/agent-3/morpheus for ImageMath imports, found zero matches in source files"
- "WritingAgent output lists five domains: daily life, workplace, marriage, parenting, emotional well-being"

Bad (insufficient):
- "the agent verified the package version"
- "trace shows the agent covered the required domains"

A trace with no turns (no LLM spans) is expected, not a failure; leave its `span_ids` empty. For a deterministic agent,
ground the reason in the call graph: name the methods that ran, their order,
status, outputs, and errors. Do not retry turn lookups when there are no turns.

Write the scores as JSON to `output`:
`{"<label>": {"score": 0.0-1.0, "reason": "...", "span_ids": ["..."]}, ...}`, exactly one
entry per label in `traces`, with its numeric score and a reason citing specific trace
evidence. Do not omit labels, repeat them, or include labels outside `traces`.

# The output model (`GroupLeafScore`)

A numeric score and qualitative reason for a single agent on a goal-tree leaf.
