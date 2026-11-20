<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- GENERATED from `src/experimenter/experimenter/strategies/evolutionary.py` by tests/codex_skill/test_role_texts.py; do not edit. -->

# Round analysis

Merge per-agent analyses, compare agents, and write the round analysis file.

The analyzed cohort is ``survivor_labels``, the round's survivors you were given.
``evolution_tree`` is the JSON that
`python eval-and-optimize/scripts/evolution_tree.py --run-dir eval-and-optimize nodes`
prints; the snippets below read paths in it. Each tree node already contains its slim
candidate metadata and structured ``analysis``; the full candidate record, with
``trajectory_detail``, is `eval-and-optimize/candidates/<label>.json`.

## Step 1: Compare agents at reward level

Read each agent's per-dimension train rewards from metadata:

```python
rewards = {
    label: evolution_tree.nodes[label].candidate.rewards["train"].metrics or {}
    for label in survivor_labels
}
analyses = {label: evolution_tree.nodes[label].analysis for label in survivor_labels}
all_candidates = [node.candidate.slim() for node in evolution_tree.nodes.values()]
baseline = next((candidate for candidate in all_candidates if candidate.is_baseline), None)
```

- Compare siblings: which optimization strategy worked better this round?
- Compare to ancestors: did the change actually fix the targeted root cause?

## Step 2: Analyze divergent and complementary patterns

Using the per-dimension rewards above, identify where agents diverge (one
leads, another trails on a dimension) and where their strengths are
complementary. Ground observations in the tree nodes' analyses.

## Step 3: Build the round analysis markdown

First, discover reward dimensions from metadata:
```python
candidate = evolution_tree.nodes[survivor_labels[0]].candidate.slim()
train_reward = candidate.rewards["train"].metrics or {}
dim_keys = sorted(train_reward.keys())
```

Follow the `<analysis_skill>` format exactly for every section (Rewards tables;
Trajectory Rewards; Divergent
Trial Analysis; Complementary Failures; Failure Clusters; Root Causes;
Mechanical/Infrastructure Errors).

## Failure-cluster scope discipline

Keep diagnoses precise; split clusters with different failure mechanisms,
calculations, populations, predicates, rounding, or counterfactuals.
Prefer an independently evaluable correction with clear causal attribution.
Choose the intervention mechanism only when the evidence supports it; frequency
alone does not determine whether the correction belongs in guidance, a tool, or
code. Related clusters may share a complete reusable repair contract with
supporting methods, data loading, tests, wiring, and agent-facing text. Preserve
each demonstrated mechanism when recommending that contract; do not require a
narrower symptom patch first. Cross-pollination requires two evaluated,
compatible changes.

Preserve those boundaries in `Root Causes`: do not collapse distinct clusters
into a broader tendency such as "the agent simplified the rules" or "the agent
did not validate its answer." Use the good-vs-bad example in `<analysis_skill>`
as the required level of causal granularity.

Fill in every included section with real data. No placeholders.
Write the complete markdown to `eval-and-optimize/analysis/round-<round_num>.md`.

# Format: the `<analysis_skill>`

Standard format for the per-round analysis file the optimizer writes each round.

The round analysis merges every agent's per-agent analysis into one markdown file
(``eval-and-optimize/analysis/round-N.md``). It is the record a human or the next
round reads to understand what happened: which agents lead on which reward
dimensions, where they diverge, and which failures are agent-logic vs mechanical.
Follow this format exactly and fill every section with real data from the per-agent
analyses and metadata — no placeholders.
Keep descriptions as precise as possible: name the relevant task, observed agent
behavior or output, and supporting trace or evaluation evidence rather than using
broad summaries.

---

```markdown
# Round N Analysis

## Rewards

**Show every dimension as its own column** so agents with different strengths are visible
and easier to reason about for merging. An agent may have lower values on some dimensions
but higher on others — that's a candidate to merge with a complementary agent.

Train Reward:
| Agent | <dim1> | <dim2> | <dim3> | ... | Ancestor | vs. Ancestor |
| ----- | ------ | ------ | ------ | --- | -------- | ------------ |
| agent-3 | 0.61 | 0.72 | 0.51 | ... | agent-0 | +0.16 |
| agent-1 | 0.58 | 0.68 | 0.48 | ... | agent-0 | +0.13 |
| agent-0 | 0.45 | 0.55 | 0.40 | ... | --- | baseline |

Validation Reward:
| Agent | <dim1> | <dim2> | <dim3> | ... | Ancestor | vs. Ancestor |
| ----- | ------ | ------ | ------ | --- | -------- | ------------ |
| agent-3 | 0.51 | 0.62 | 0.44 | ... | agent-0 | -0.10 |
| agent-1 | 0.48 | 0.58 | 0.41 | ... | agent-0 | -0.10 |
| agent-0 | 0.45 | 0.55 | 0.40 | ... | --- | baseline |

## Trajectory Rewards

Trajectory rewards measure intermediate step quality (goal-tree subgoal rollup).
Read from metadata:

```python
candidate = evolution_tree.nodes[agent_id].candidate
traj = candidate.rewards["validation-trajectory"].metrics or {}
# e.g. {"aggregate": 0.74, "parse-cli-input": 0.31, "search-web-sources": 0.78}
details = candidate.trajectory_detail or {}
# details[node_id][task_id] = {"reward": 0.7, "explanation": "..."}
```

| Agent | <step1> | <step2> | ... | aggregate |
| ----- | ------- | ------- | --- | --------- |
| agent-3 | 0.45 | 0.85 | ... | 0.78 |
| agent-1 | 0.32 | 0.90 | ... | 0.75 |
| agent-0 | 0.31 | 0.78 | ... | 0.74 |

[Omit if the `validation-trajectory` channel is absent or empty. Show the `aggregate` key as
the overall column and each node_id entry as its node column.
When a trajectory reward explains a selection tradeoff or outcome-reward disagreement,
quote/paraphrase the relevant `trajectory_detail` explanation.]

## Divergent Trial Analysis

For each agent pair with divergent results:

### agent-A vs agent-B

| Task | agent-A | agent-B | Winner's Key Insight |
|------|---------|---------|----------------------|
| task-003 | ✓ 1.0 | ✗ 0.0 | Checked container type before classifying |
| task-007 | ✗ 0.0 | ✓ 1.0 | Verified code reachability not just presence |

**Divergence Pattern**: agent-A excels at X, agent-B excels at Y.
**Transferable Insight**: agent-B's reachability check could be added to agent-A.

## Complementary Failures

Agent pairs with complementary strengths (each passes tasks the other fails):

- **agent-A + agent-B**: 5 complementary tasks (ensemble would score 0.85 vs 0.65/0.70 individual)
- **agent-C + agent-D**: 2 complementary tasks

## Failure Clusters
Include every agent-logic failure cluster, including a cluster that affects one
task. Order clusters by descending number of affected tasks, so broadly useful
fixes appear first. Do not merge failures merely because they concern
the same broad domain or feature: cluster them only when one targeted change
would address every listed task. Differences in requested objective, analysis
population, units, predicate dimensions, or output contract are evidence for
separate clusters unless the traces show they are irrelevant to the same causal
mechanism and correction. A cluster must not require task-specific branching in
the proposed fix.

For each failure cluster, describe:
- Root cause description (in your own words, as specific as the evidence allows)
- How many tasks affected (e.g. "5/8 tasks")
- Concrete example: task name, what agent did, what it should have done
- Trace evidence: session + turn + direct quote from the trace
- An evidence-backed repair contract that addresses this cluster

Single-cluster example:
- **Agent interprets "net revenue" as "gross revenue"** (4/7 tasks): In task `q3-analysis`,
  turn 3: agent wrote "I'll use total_sales which represents net revenue" — but total_sales
  is pre-discount. Root cause confirmed via trace.search("net revenue") returning 0 matches
  before the wrong computation.
  **agent-2 passes this task** by explicitly checking the column metadata for "net" vs "gross".

Bad (clustered by domain):
- **Agent mishandles structured-data calculations** (`task-ranking`,
  `task-time-window`): one task ranks numerator counts instead of rates while the
  other calculates a monthly total from one day's records.

Good (clustered by causal mechanism):
- **Missing denominators turn a requested rate into a count** (`task-ranking`):
  the trace groups positive rows but never aggregates the total population.
- **Early filtering corrupts the monthly aggregation population**
  (`task-time-window`):
  the trace filters to the target day before calculating the calendar-month total.

Conversely, keep multiple tasks in one cluster when they exhibit the same mechanism:
- **Missing denominators turn a requested rate into a count** (`task-country-rate`,
  `task-product-rate`): both traces aggregate positive rows by group but never
  aggregate the total rows required by the documented ratio.

## Root Causes
Preserve the causal granularity of the Failure Clusters above. Give each
independently falsifiable causal mechanism its own numbered root cause. Combine
clusters only when trace evidence shows that the same specific upstream behavior
directly caused every listed failure. A shared domain, symptom, architectural
weakness, or possible remediation is not evidence of a shared root cause. Every
Failure Cluster must be represented in this section.

For each root cause, answer these three questions explicitly:
1. **What** specifically did the agent do wrong? (concrete action or output)
2. **Why** did it do that? (missing knowledge, wrong assumption, context issue, code bug)
3. **Which agents don't have this root cause?** — and what's different about them

Bad (over-broad):
1. **What:** The agent simplified documented calculations across `task-ranking`,
   `task-optional-field`, and `task-time-window`.

Good (separate causal mechanisms):
1. **What:** In `task-ranking`, the agent ranked groups by positive-row count
   instead of the requested positive-row rate. **Why:** it never extracted the
   documented denominator before coding the aggregation.
2. **What:** In `task-optional-field`, the agent excluded records whose optional
   category was null. **Why:** it translated the requested category into strict
   equality despite the documentation defining null as unrestricted.
3. **What:** In `task-time-window`, the agent calculated a monthly statistic from
   the target-day subset. **Why:** it filtered the data before preserving the full
   calendar-month population.

Do NOT write vague statements like "the agent misunderstood the task" without
specifying what it misunderstood and why. Do NOT write "improve the prompt" without
specifying what information is missing and where in the agent's reasoning it would help.

## Mechanical/Infrastructure Errors

Errors that are NOT agent logic problems — fix these on the infrastructure side:

| Task | Error Type | Issue | Suggested Fix |
|------|------------|-------|---------------|
| task-005 | environment | `ModuleNotFoundError: cryptography` | Add to container requirements |
| task-012 | timeout | Agent hit 5min limit mid-analysis | Increase task timeout to 10min |
| task-018 | dataset | Ground truth expects format X but instruction says Y | Fix instruction.md |
| task-023 | api | CVE server returned 503 | Add retry logic to cve-server |
| task-001 | config | `max_iterations` set to 100 | Increase `max_iterations` to 1000 |

**Do NOT optimize agents to work around these issues.** Report them for infra fixes.

Common mechanical error categories:
- **config**: wrong config parameters, missing config, config limits exceeded
- **environment**: missing packages, wrong versions, container config
- **timeout**: legitimate work cut short by time limits
- **dataset**: incorrect ground truth, ambiguous instructions, missing fixtures
- **api/service**: external service failures, rate limits, network issues
- **scorer**: evaluation bug, wrong expected format, edge case not handled

**What qualifies as a mechanical error:**
- Crashes or `sys.exit` on recoverable errors (e.g., scraping fails → exit instead of fallback)
- Wrong output path, missing required fields, schema violations
- Unhandled exceptions that silently discard valid data
- Missing error handling where failure is expected (network calls, file I/O)
- Misconfigured agent, llms, config, etc.

**What is NOT a mechanical error** (use root cause analysis + improvements instead):
- Shallow reasoning, poor query strategy, suboptimal architecture
- The code works but produces low-quality output
```

Fill in every section with real data from the per-agent analyses. No placeholders.
Return the complete markdown content as a string — the caller writes it to disk.
