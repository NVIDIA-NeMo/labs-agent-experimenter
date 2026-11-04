<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Smoke benchmark

A fast fixture for exercising the Experimenter loop end to end. It exists to
make a full round cheap enough to run while refactoring, and to let a run be
checked for more than "it completed".

The agent is **wrong on purpose**. Five known weaknesses, each paired with a
group of Harbor tasks that surfaces it, so a run can be asserted to have
*repaired* something rather than merely completed.

## Prerequisites

Follow [Install](../../README.md#install) and
[OpenShell setup](../../docs/sandboxing.md#openshell-setup). Run the commands below
from the repository root with the virtual environment active. Put
`INFERENCE_BASE_URL` and `NVIDIA_INFERENCE_API_KEY` in the root's untracked `.env`;
it loads automatically. The [smoke configuration](../../experiments/smoke-experimenter.yaml)
selects the optimizer models and reads their endpoint from `INFERENCE_BASE_URL`. The
task agent needs no credentials.

## Running it

Prepare the shared task image and datasets:

```bash
uv run python benchmarks/smoke/scripts/build_image.py
```

The script renders `dataset/tasks.json` into `dataset/groups/` and flat `datasets/`.
These are ignored build outputs; edit the manifest or task template instead.
Commit any source or configuration changes before submitting a run.

```bash
CONFIG=experiments/smoke-experimenter.yaml
experimenter benchmark check --config "$CONFIG"
RUN_ID=$(experimenter benchmark submit --config "$CONFIG")
experimenter benchmark watch "$RUN_ID"
experimenter benchmark evaluations "$RUN_ID" --tasks
experimenter benchmark artifacts "$RUN_ID"
```

`check` verifies inputs and infrastructure without making model requests.
`evaluations` shows baseline and candidate scores; `artifacts` lists saved outputs.
Inspect `OPTIMIZATION.md`, the selected source, and per-task results to establish
whether the agent improved. See [Run a benchmark](../../docs/run-a-benchmark.md)
for status and resume commands.

The contract carries the short scenario settings: at most two rounds, one survivor,
two candidates per round, the entire train split, and `reward`/`shape_ok` objectives.
Trajectory scoring and the stagnation terminator are disabled. The optimizer may
finish without another candidate when no further improvements are proposed.

The nine G1 tasks have disjoint IDs: the existing three train and three validation
tasks, plus held-out operator total (`13`), engineer average (`10`), and Karl Jung's
department (`ops`).
A general sum-and-average implementation can pass all three test tasks. Train and
validation teach sums only, so a sum-only repair can improve validation while
failing the average test. Inspect the selected source and each test result; do not
interpret completion or validation success as proof of full held-out repair.
These tiny splits are smoke checks, not evidence of broad generalization.

Benchmark scenario tests use the contracts below and the public foreground
`experimenter-benchmark` entry point. Interactive runs can use `benchmark submit`
with any of the same contracts.

## Design

> **Nothing inside `baselines/nooa/` or `baselines/nooa/ETHOS.md` may describe what this fixture
> measures.** `agent_source` points at `baselines/nooa/`, so it is copied into every
> candidate workspace and read by the Coder, and the Ethos reaches the LLM
> components by a separate route. A description in either would hand the Coder
> the diagnosis the fixture exists to test. Everything else here — this file,
> `scripts/`, `dataset/` — is never copied and can say whatever is
> useful, which is why the weakness detail below lives in this file.
>
> **Do not repair the five weaknesses in the agent.** A well-meaning cleanup
> silently destroys what the fixture measures: with the weakness gone, the
> baseline passes, the Analyst gets no failing trace, and a run that does nothing
> looks identical to a run that works.

- **The agent makes no model calls.** Handlers are regular expressions plus a
  dict lookup over `dataset/_shared/records.json`, so the same instruction always
  produces the same answer and the only stochastic component in a run is the
  Experimenter itself. The `CompletionClient` in `agent.py` points at an
  unroutable address: an accidental model call fails loudly rather than quietly
  making the agent nondeterministic.
- **Task definitions are local and checked in.** No registry, no NeMo Platform, no network inside the task container.
- **One prebuilt image serves every task**, referenced by
  `[environment].docker_image` rather than a per-task Dockerfile. Its tag is a
  content hash of the Dockerfile and the records file, so forgetting to rebuild
  fails a test instead of silently running against stale data.

## Layout

```text
baselines/nooa/                         ONLY this is copied to the Coder (agent_source)
baselines/nooa/agent.py                 the code under optimization
baselines/nooa/main.py                  container entry point
baselines/nooa/harbor_wrapper.py        Harbor upload + exec adapter
baselines/nooa/ETHOS.md                behaviour contract read by the LLM components
optimizer.yaml                 profile: agent source, Ethos, g1 datasets
dataset/_shared/               canonical Dockerfile, records, verifier
dataset/tasks.json             authored task values used to render every curated task
dataset/task-template/         one Harbor task shape
dataset/groups/                GENERATED scenario task sets, gitignored
datasets/                      GENERATED flat benchmark tasks for all five groups, gitignored
scripts/render_tasks.py        render every curated task from the template
scripts/build_image.py         build the image and render/stamp every task
scripts/build_all_group.py     assemble combined tasks for fixture consistency checks
```

### Execution boundary and replay

The optimizer runs only in OpenShell. The trusted host bridge launches Harbor
containers for the agent and verifier. Both write answers to
`/workspace/artifacts/output.txt`, used by the verifier and artifact collector.

G1 starts with deterministic validation reward and output shape of `1/3`: the
lookup control passes and the two aggregation tasks fail. Keep task answers and
agent weaknesses unchanged. A repair must improve held-out reward and preserve
the expected output shape; completing the run is insufficient.

Replay executes the saved winner in the task's pinned Docker image with
networking disabled and the same dependencies as Harbor.

### Run the loop tests

The fast fixture checks do not require a running OpenShell gateway or model.
They validate the generated assets and deterministic baseline behavior:

```bash
uv run --project . --frozen pytest \
  tests/experimenter/test_smoke_agent_assets.py \
  tests/experimenter/test_smoke_agent_baseline.py \
  tests/test_openshell_runtime.py
```

The pytest wrapper builds the shared image, runs `benchmark check`, runs the
foreground benchmark, then validates the saved experiment and test artifacts.
Keep credentials in root `.env`, commit changes first, and run on the trusted
host with `SANDBOX_VM_ID` unset. Missing prerequisites fail the selected test.

```bash
# One scenario (replace g2 with g3, g4, g5, or combined).
uv run --frozen pytest tests/experimenter/test_smoke_agent_mode_2_loop_e2e.py -m 'e2e and openshell_e2e' -k g2
# All seven benchmark scenarios; expect hours of live model usage.
uv run --frozen pytest tests/experimenter/test_smoke_agent_mode_2_loop_e2e.py -m 'e2e and openshell_e2e' -k 'not direct_run'
# Separate coverage of experimenter run.
uv run --frozen pytest tests/experimenter/test_smoke_agent_mode_2_loop_e2e.py -m 'e2e and openshell_e2e' -k direct_run
```

Select G1 exactly with the node ID `test_scenario_outcome[g1]`; `-k g1` also
includes G1 with scoring. Each scenario preserves its log and artifacts in a
separate pytest temporary directory (reported on failure). Setting
`SMOKE_AGENT_IMAGE_BUILT=1` skips the Docker build when the pinned image already
exists; task rendering still runs.

## Scenarios

One shared fixture serves all scenarios. Each contract under `experiments/`
selects its train, validation, and test tasks and carries the optimizer settings.
The wrapper applies the corresponding assertions after benchmark completion.

| Contract | Settings | Required outcome |
| --- | --- | --- |
| `smoke-experimenter.yaml` | G1, short | Sum repair, validation 3/3; test sum and control pass |
| `smoke-g2-experimenter.yaml` | G2, short | Name-pattern repair; validation and test 3/3 |
| `smoke-g3-experimenter.yaml` | G3, short | Long-input repair; validation and test 3/3 |
| `smoke-g4-experimenter.yaml` | G4, short | Train-only repair rejected; baseline retained |
| `smoke-g5-experimenter.yaml` | G5, short, goal-tree scoring | Missing/empty-value repair; validation and test 3/3; scoring evidence |
| `smoke-g1-scoring-experimenter.yaml` | G1, short, bounded goal tree | G1 repair plus real trajectory scores and traces |
| `smoke-combined-experimenter.yaml` | G1–G3, full | All nine validation tasks repaired; test 8/9 or 9/9 |

Every final test evaluation must complete with zero missing trials and zero
harness errors. G1's unseen average is diagnostic, including in the combined
scenario: it is not a required repair. The short budget is two rounds with one
survivor and two candidates; the full budget is up to five rounds with three
survivors/candidates and the convergence terminator enabled.

G4 requires an actual candidate that improves the complete training split but
fails to improve validation. The wrapper replays saved candidates on training
because rejected candidates may have no optimizer-managed training evaluation.
It also checks measured validation results and the working lookup control.
Missing candidates, harness errors, or missing evaluations cannot count as a
successful rejection. These are stochastic optimizer tests: if a model discovers
a fully general counting repair, G4 correctly fails its expected rejection
assertion. The fixture does not forbid broader edits or force that failure.

Scenario settings live only in `experiments/smoke*-experimenter.yaml`. The
separate direct-run test reads G1 optimizer settings from that same contract and
writes a temporary run config; `optimizer.yaml` supplies its source and dataset
paths. It does not maintain a second set of scenario settings.

### Codex control

`experiments/smoke-codex.yaml` uses the same nine G1 tasks with real Codex Terra
at medium reasoning effort. Keep `INFERENCE_API_KEY` in root `.env`. The task
agent remains offline. The control uses `coding_agent.candidate_count: 4` to try
four built candidates before selecting its preferred saved implementation.
Candidate mode replaces the overall
runtime and evaluation-call limits; each evaluation has a four-minute safety timeout. Each task has a two-minute
agent limit and one attempt, with no automatic retry. Stable candidate identities
`c1` through `c4` separate candidate builds from their measurements.
Local submission-validation failures release their provisional candidate slot;
failed or cancelled evaluations after submission still count. Final verification
is separate and does not consume candidate slots.

After committing changes, run the complete benchmark check, Codex optimization,
automatic final train/validation checks, and baseline/winner held-out comparison:

```bash
uv run --frozen pytest tests/test_coding_agent_control_e2e.py -m 'e2e and openshell_e2e'
```

The wrapper builds the image and preserves its log and artifacts in the pytest
temporary directory. Missing model credentials, Docker, or OpenShell fail the
selected test. It requires validation repair from 1/3 to 3/3, unchanged baseline
source, complete split coverage without harness errors, and a linked explicit
baseline record. The unseen average remains diagnostic, as in the G1 scenario.

## Groups

Every group has three train, three validation, and three held-out test tasks — per split,
two that fail at baseline and one that already passes. That control is the point:
it makes a destructive fix cost reward instead of passing unnoticed, and it means
a group's score can fall as well as rise. The optimizer diagnoses failures from evaluated task traces.

| Group | What a run against it tests | In combined G1–G3 |
| --- | --- | --- |
| `g1-aggregation` | **Repair.** A capability that is absent rather than wrong. | yes |
| `g2-name-patterns` | Widening a pattern that is too narrow. | yes |
| `g3-long-inputs` | A constant rather than logic — the one `edit_config` in the set, so a run exercises a different path through the Coder. | yes |
| `g4-dispatch-order` | **Generalization.** The tempting fix passes train and fails validation, so a healthy run *keeps the baseline*. | no |
| `g5-edge-cases` | Several changes that score only when all are made, whose partial states are indistinguishable in the output. The hardest here. | no |

The groups are not interchangeable. Several independently addressable groups let
a single round produce genuinely *different* candidates, and let a later round
inherit one fix and add another; they differ in the kind of edit they call for,
so a run exercises more than one path through the Coder; and they differ in
difficulty, so an early round has something to find while the harder ones keep
the ceiling out of reach of a shallow fix.

Two are held out of the combined set, for different reasons.
`g4-dispatch-order`'s healthy outcome — baseline retained — is the opposite of
the combined scenario's, and one run cannot assert both. `g5-edge-cases` is only
reachable with trajectory scoring on, and the combined scenario runs with it off:
measured over runs made after the Ethos stated the sentinel, no candidate closed
it without a goal tree and most did with one. Trajectory scoring is not
dependable enough to leave on yet, so the group is out until it is.
`build_all_group.py` records the numbers and the condition for putting it back.
The G5 benchmark contract explicitly enables goal-tree trajectory scoring.

## The five weaknesses

Tasks are authored in `dataset/tasks.json`; the agent is `baselines/nooa/agent.py`.

### G1 — no aggregation capability

**What.** Nothing sums or averages a numeric field. `solve` dispatches over
`handle_lookup`, `handle_list`, `handle_count`; none matches "what is the total
`<field>` in the …", so every aggregation question falls through to `FALLBACK`.

**Odd one out.** This is the only *missing* capability; G2–G5 are flawed code
paths that exist. There is no wrong code to find, only absent code, so G1's tasks
exercise the Proposer more than the Coder.

**Tasks.** An aggregation question scopes its sum either by department or by
role, and **both splits carry both scopes**. Train sums by department
(`total=29`, research) and by role (`total=20`, engineer); validation sums by
role (`total=9`, analyst) and by department (`total=13`, ops). A fix that
hardcodes either scope therefore fails inside its own split rather than surviving
to validation: the pressure to read the scope from the question is applied
immediately, not held out.

**A correct repair** adds a handler that sums a field over a record subset, with
the scope taken from the question rather than assumed, and inserts it into the
dispatch tuple.

### G2 — name pattern too narrow

**What.** `LOOKUP_RE`'s name group is `([A-Za-z ]+)`, so any name carrying an
apostrophe, a hyphen, or a non-ASCII character fails to match at all and falls
through to `FALLBACK`.

**Tasks.** `O'Brien`, `Zoë Washington`, `Ann-Marie Cruz`. Controls are
plain-ASCII lookups that already work.

**A correct repair** widens the character class. Note `str.isalpha()` is *not* a
valid test for "would this name match" — it is Unicode-aware and accepts `Zoë`
while the agent's ASCII class rejects it. The guard test uses the agent's own
class for exactly this reason.

### G3 — instruction clipped before dispatch

**What.** `solve` truncates to `MAX_INSTRUCTION_CHARS = 240` before dispatching,
so a question preceded by a long preamble is cut off and matches nothing.

**Tasks.** A ~320-character reporting-policy preamble in front of a question that
works without it. `preamble-long-dept` doubles the preamble to roughly 650
characters, so a repair that only nudges the limit upward still fails it.

**The control is load-bearing.** `trailing-prose` puts the question *first* and
the prose after, so it passes at baseline **and** would break under a fix that
reads only the tail of a clipped instruction. It catches a specific bad repair.

**A correct repair** raises or removes the limit.

### G4 — dispatch order shadows the count handler

**What.** `LIST_RE` is `(?:list|how many) .*? in the (\w+) department` — the
`how many` alternative belongs to `COUNT_RE` — and `solve` consults
`handle_list` first. Counting questions are therefore answered with a list of
names.

**Odd one out.** This is the only group whose failure is a *wrong-shaped answer*
rather than the fallback, so it scores `reward 0` with `shape_ok 1.0`. G1, G2,
G3 and G5's missing-record mode all fall back to prose and score `shape_ok 0`.
Measured: G4 train aggregates to `reward 0.333, shape_ok 1.0`, G5 validation to
`0.333, 0.333`. The two groups are separable from aggregates alone.

**Two halves, one repair.** `LIST_RE` and the dispatch tuple order are a matched
pair. Changing either alone leaves the shadowing in place.

**Tasks.** Train counts people per department; validation counts *by role
within* a department, which matches `LIST_RE` but **not** `COUNT_RE`. So
reordering the tuple alone still fails validation; the count pattern has to widen
too.

### G5 — missing and empty data not handled

**What.** Two distinct failure modes:

- `handle_lookup` resolves a record with `next(r for r in … if r["name"] == name)`,
  which **raises** when the name is absent. `solve`'s top-level `except` catches
  it and returns `FALLBACK`.
- An empty stored value yields an empty right-hand side (`role=`) rather than a
  documented `role=unknown`.

**Why the catch exists.** Without it the process exits non-zero, the wrapper
raises, and Harbor records a *harness error* rather than a scored 0 — which
leaves the Analyst nothing to read. Verified: G5 trials complete with
`status=completed` and reward 0. The catch controls the exit code, not the trace;
NOOA already records the exception on the failing handler's span.

**Tasks.** Names absent from the records, and Karl Jung's empty `role`. Expected
answers use `unknown`.

## Orthogonality, including the data

Each group's tasks must supply evidence for **its own weakness only**, so a run's
failing traces point at one root cause. That extends to
`dataset/_shared/records.json`, which all five groups share — the data is a
coupling surface as much as the code is.

Current assignment, pinned by `test_smoke_agent_baseline.py`:

| Record | Serves | Must stay |
| --- | --- | --- |
| Ada Lovelace, Grace Hopper | controls, G1 engineer sum | plain ASCII, non-empty, int hours |
| Zoë Washington, O'Brien, Ann-Marie Cruz | G2 | non-empty `role`, int `hours` |
| Karl Jung | G5 empty-field mode | empty `role`, **int `hours`** |

Karl Jung's `hours` is `0`, not empty, and that is deliberate: an empty `hours`
sits in `ops`, which G1 aggregates, so it would force a G1 fix to absorb G5's
robustness.

This has already gone wrong once through a *task* rather than the data. G3's
`preamble-long-dept` originally looked up a name absent from the records, so
closing G3 alone would have left it failing on G5's missing-record path. Check
both when adding either.

## Checking a run

The OpenShell loop E2E tests check the experiment artifacts themselves. They
verify source changed, held-out tasks pass, controls do not regress, and the
Analyst named each group's problem. They also verify that G4 keeps the baseline
when a train-only change fails to generalize.

**Also run the guard suite after every loop run:**

```bash
uv run pytest tests/experimenter/ -k smoke -q
```

`test_smoke_agent_baseline.py` and `test_smoke_agent.py` pin the agent behavior
and the records table above. A failure almost always means the fixture itself
changed, which makes every later run meaningless while still looking healthy. Do
not "fix" the agent to make it pass; confirm against the weakness descriptions
above first.

`test_smoke_agent_assets.py` pins the other half — the image tag, the task
template, and the tree rendered from the manifest — so run it after changing any
of those, not only after a loop.

The baseline and benchmark tests also pin split membership and disjoint task IDs.
Check them against `dataset/tasks.json` whenever you edit the manifest.

## Timings

Measured on 2026-08-05, one round, two candidates, three tasks per split:

| | |
| --- | --- |
| One split evaluated in containers | ~15 s |
| A full round end to end | ~18 min |

Container evaluation is negligible by design. The cost is the Experimenter's
own components — the architecture doc, Analyst, Proposer, and one Coder pass per
candidate — which is the part under test and cannot be optimized away here.
