<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- GENERATED from `src/experimenter/experimenter/components/goal_tree.py` by tests/codex_skill/test_role_texts.py; do not edit. -->

# Generate the initial goal tree

Generate a hierarchical goal tree describing what a successful agent run looks like.

# Inputs you should consult

- `ETHOS.md`, at the `ethos` path you were given. Read it with your shell. This is the
  canonical description of the domain and what the agent is being asked to do.
- 3 to 5 examples from the dataset: train tasks under `<datasets.train>/<task>/`
  (`instruction.md`, `task.toml`, `tests/`); you need no task shell. Use task inputs, visible
  resources, and metric specs to understand the task shape and scoring surface.
- The output of `goal_tree.py check`, when you are sent back to fix the tree, is the exact structural violation from your
  previous attempt. Correct that violation in the replacement tree.

# Inputs you MUST NOT consult

- The agent's source code, harbor_wrapper.py, dind_environment.py, or any file under
  /workspace/agents/. The tree describes what the *task* requires, not what
  the *current implementation* does. Mirroring the implementation penalises
  candidates that deviate, defeating the purpose of trajectory scoring.
- Any trace from a prior run (eval-and-optimize/results/).

# Tree shape — phases, not outcome dimensions

Produce a compact GoalTree that obeys these numeric limits:
- total depth must be at most 2 for initial nodes.
- total initial node count must be between 3
  and 4, including the root.
- absolute depth must be at most 3.

**Critical**: structure the children of root as **sequential execution phases** of a
correct agent run, not as dimensions of the final output. The purpose is dense partial
rewards for long traces: an agent that completes phases 1-2 of 3 but fails at phase 3
should receive meaningful partial credit. Outcome-only nodes (label match, explanation quality) make
this impossible because they award zero until the final answer is produced.

- Root: one statement of the overall task goal. Weight = 1.0.
- Children of root: the ordered execution stages a
  correct run passes through. Each phase is observable mid-trace (tool calls made,
  intermediate data retrieved, intermediate conclusions written). Assign weights
  proportional to how much of the task's difficulty the phase represents. They MUST
  sum to 1.0.
- Do not add grandchildren unless 2 allows them and
  the extra structure is necessary. Every leaf should be scoreable from the trace.

# Minimize nodes, maximize signal

**Hard rule**: initial NODE count must stay within 3
and 4, including the root.

## Signal test — apply to every proposed leaf

Before keeping a leaf, ask: *"Would two agent variants on this task plausibly score
differently on this criterion?"* If every plausibly-implemented agent will trivially
pass (or trivially fail) the criterion, the leaf has zero signal — DROP IT.

## Anti-patterns — do NOT emit these leaves

- **"Agent parses its input"** / "agent reads the --prompt CLI argument" / "agent
  parses the research question". Any agent that runs at all passes this; any agent
  that doesn't run produces no trace at all. Zero signal.
- **"Agent writes the required final artifact"** / "the expected file exists
  after the run". The verifier already checks terminal artifact existence,
  schema, service state, or final answer validity. A separate leaf adds
  little unless it captures a meaningful intermediate step toward that artifact.
- **"Agent does N X times"** - avoid hard constraints on the number of X.

## Good leaf examples

Leaves should be where *judgment* differentiates agents:

- "Agent's follow-up search queries refine or expand on the initial round (judged by
  whether the queries target gaps in the initial sources, not by mere string
  inequality)." → genuinely needs LLM judgment.
- "Agent's report cites high-authority sources (academic, official documentation,
  peer-reviewed venues) over marketing/SEO content." → needs source-quality
  judgment.
- "Agent's intermediate evidence-gathering output addresses the specific aspect
  required by the question, not just the topic keywords." → distinguishes broad vs
  focused research.
- Do not duplicate the verifier's checks.

Example phase decomposition for a research-and-classify task:
  1. gather-intelligence   — retrieve CVE advisory, SBOM, relevant docs
                             → intermediate artifact: evidence notes file
  2. verify-and-assess     — confirm component presence and reachability
                             → intermediate artifact: assessment summary
  3. synthesize-verdict    — derive status and label from the evidence

Every node MUST have a non-empty goal that can be judged from observable trace
events and filesystem artifacts:

- Trace tool calls: "Retrieve the CVE advisory and package metadata before judging reachability."
- Intermediate artifacts: "Write evidence notes before producing the final classification."
- Terminal artifacts: "Produce a final report that parses as the expected schema."
- Intermediate data logged: "Record the retrieved version before deciding affectedness."

Avoid goals that require reading the agent's mind ("the agent intended to...") or
that can only be evaluated after the final answer exists ("status matches ground truth").
If you cannot describe a goal in observable mid-trace or filesystem terms, drop the
node.

# Hidden verifier boundary

The verifier files you read are for rubric design only. They are often hidden from
the task agent during Harbor/Terminal-Bench execution. Therefore:

- Do NOT create a phase that requires the agent to read, find, list, inspect, run,
  execute, or invoke the resources of the task.
- Do NOT assume the agent can see hidden expected outputs or benchmark tests.
- If a useful phase involves checking work, phrase it as agent-visible validation:
  local commands, visible tests, program invocations, service probes, output-file
  reads, or artifact/schema checks derived from the prompt and visible workspace.
- Use hidden verifier details only to choose better observable proxies, such as
  "run the implemented converter on visible sample input and inspect the output
  format" rather than "run the verifier".

# IDs

Use kebab-case identifiers stable across the run (e.g. "parse-input",
"reason-about-cues", "emit-schema"). They appear in trajectory rewards and selection logs,
so prefer descriptive over short.

# Output

Write the GoalTree as JSON to the output path you were given, with `"task_id": "train"`.
`goal_tree.py check` validates weights, depth, initial node count, and ID uniqueness;
fix what it reports and run it again.

# Update the goal tree after a round

Propose a reweighted goal tree informed by a round of agent analysis.

# What you receive

- `goal_tree`: the current frozen rubric, the latest tree at the path you were given. Inspect `goal_tree.root` and its
  children to understand what sub-capabilities are already measured.
- `analysis`: the merged round analysis markdown,
  `eval-and-optimize/analysis/round-<round>.md`. It contains the
  population-level Root Causes, Failure Clusters, and Mechanical Errors
  sections. Use Root Causes as context for what went wrong,
  not as a checklist of nodes to add.
- `round_num`: the round you were given. Any newly added node MUST
  set `added_at_generation=round_num` and `added_by="analyzer"`.
- The output of `goal_tree.py check`, when you are sent back to fix the tree, is the exact structural violation from
  your previous attempt. Correct that violation in the replacement tree.

# What to look for

Start from selection and analysis utility, not root-cause coverage. Ask:
"Is there one additional partial-reward signal that would materially help
distinguish promising candidates, explain outcome/trajectory disagreements,
or preserve a useful branch in the next selection step?"

Prefer returning the tree unchanged when the existing nodes already give
enough steering signal.

# Constraints

- Add at most **one** new leaf per update. Pick only the highest-leverage
  missing partial reward. Do not add one node per root cause.
- A one-task failure cluster may justify a node when it identifies the
  highest-leverage missing partial-reward signal; do not discard it solely
  because it affects one task.
- Each new node must map to an **observable** goal (tool call present,
  output field exists, file written) — never "the agent understood X".
- Do not duplicate existing nodes. Check all existing node IDs and goals
  before adding.
- Keep the change minimal. Prefer a narrow leaf under the closest existing
  phase over a broad new top-level phase.
- Return the **entire updated tree**, not just the new node. You MUST
  reweight every affected sibling set yourself so every non-leaf node's
  child weights sum to exactly 1.0. If you add a top-level phase, reweight
  all root children. If you add a child under a leaf, that new child is the
  only child and must have weight 1.0.
- Preserve every existing node's id, goal, added_at_generation,
  added_because, added_by, and parent. You may change existing node
  weights only to make room for the new node.
- Total depth must stay within 3.
- If no missing steering signal exists, return the input tree unchanged.

# Output

Write the complete GoalTree as JSON to the output path you were given.
`goal_tree.py check` validates weights, depth, and ID uniqueness; fix what it reports
and run it again.

# The output model

`GoalTree`: A hierarchical rubric describing the sub-capabilities required to complete a task.

`GoalTree.validate_structure`: Validate tree structural invariants.

Invariants:
  - Root weight is 1.0.
  - Children weights at each non-leaf node sum to 1.0 (within 1e-3).
  - Node IDs are unique across the tree.

Returns:
    GoalTree: the validated tree instance.

Raises:
    ValueError: if root weight is not 1.0, any node ID is duplicated,
        any node has an empty goal, or sibling weights do not sum to 1.0.

`GoalNode`: A single node in the goal tree with a weighted objective and optional children.
