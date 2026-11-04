<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Run the Experimenter loop in your own Codex session

The Experimenter normally runs its evolutionary loop in code, written in NOOA, with
its own optimizer model endpoints and OpenShell. `experimenter codex` is an
alternative for users who have neither: the same loop runs as a Codex skill in a
Codex CLI session you start and watch yourself, on your own Codex login.

| | NOOA-based loop (`experimenter run`) | Codex loop (`experimenter codex`) |
|---|---|---|
| Drives the loop | NOOA code | Codex, following the `experimenter-codex` skill |
| Optimizer models | Your inference endpoints (default and fast roles) | Your Codex login (ChatGPT or API key) |
| Sandbox | OpenShell | Codex's own sandbox and permission profile |
| Evaluations | Harbor tasks through the bridge | The same bridge, behind a local MCP server you start (`experimenter codex serve`) |
| Supervision | Unattended | You watch the session and step in when it stops |
| Step order | Guaranteed: code calls each step | Followed by the model; checked afterwards |

Both read the same `optimizer.yaml` and its run config, with the same loop settings
and defaults, and write the same kind of records, so the two can be compared on one
profile. This is not the Codex control in the [Results](../README.md#results): that
one lets a coding agent edit the agent freely, while here Codex runs the
Experimenter's loop step by step.

To try it first on the bundled smoke agent, follow the
[README's Codex quick start](../README.md#alternative-run-the-loop-in-your-own-codex-session).

**Know the trade-off before you choose it.** A skill describes each step, but the
model decides what to run next. In long runs it can skip a step, reorder steps or
cut one short. The harness and the record checks catch much of this, and
[Check the run](#7-check-the-run) shows what to look for, but they cannot make a
skipped step impossible, and the same run repeated can take different steps. Its
results may therefore be worse than the NOOA-based loop's. Use the NOOA-based loop
when you need that guarantee, and for results you report or compare.

## How a run works

![The sandboxed Codex session, the run driver, spawns a fresh round agent for each round and keeps only its summary. The round agent dispatches focused work to role subagents, each with a fresh context, one responsibility and parallel instances where a role has many inputs. Run state, evidence and artifacts, and the skill library are durable files shared across rounds. Evaluations, build reviews and training-task shells go through MCP tool calls to the Experimenter harness on the trusted host, outside the Codex sandbox, which runs the agent under test through Harbor and returns measured rewards and traces.](assets/experimenter-codex-architecture.png)

**Figure 1.** *The Codex session you start is the run driver: it follows the
`experimenter-codex` skill under a persistent Goal and hands each round to a fresh
round agent (the skill's round runner). The round agent starts one subagent per role
(analyzers, proposer, builders, selector) and checks the files each one writes. Every
agent reads its inputs from the run's files and writes its results there, so the
driver keeps only round summaries and a stopped run resumes from its records. The
harness on the trusted host owns Docker, the held-out validation tasks and the
agent's credentials; Codex reaches it only through MCP tool calls.*

[Maintaining the Codex loop](experimenter-codex-maintenance.md) maps each step to the
standard loop's code and lists where the two deliberately differ.

### Why a separate, sandboxed session

The loop does not run in the Codex session you already have open. `start` opens a
new one with the run's own `CODEX_HOME` and permission profile, for four reasons:

- **Validation scores must stay honest.** They decide which candidates survive and
  which one wins. A session that can read the validation tasks, with their expected
  answers and verifier tests, can tune the agent toward those answers, even without
  meaning to. Over a long run that becomes likely, and the scores then rise without
  the agent improving. So the validation split stays with the harness, out of
  Codex's reach.
- **The evidence must not be editable by the agent it judges.** Evaluation results,
  build-review passes and the agent's credentials sit in the harness's directory,
  which the sandbox denies. `finalize` audits the run from these records and from
  Codex's own session logs, which Codex cannot write.
- **Candidate code is model-written.** The loop runs code Codex wrote. Without
  network access, and able to read only system files and the run's own
  directories, that code cannot reach your other files, credentials or services.
- **The run's setup must not touch yours.** The run needs its own MCP server, skills,
  permission profile and subagent limit. A running session cannot gain an MCP
  server, and putting these into your `~/.codex` would change every other session.
  The run's private `CODEX_HOME` keeps them apart, and leaves your own Codex
  configuration unchanged.

A run in an unconfined session would still produce candidates, but its validation
scores, and with them the winner, could not be trusted. `finalize` records every turn
that ran outside the permission profile in `audit.json`.

## What you need

- The Experimenter installed, with its environment active in every terminal you
  use ([Install](../README.md#install)). In a new terminal, run
  `source .venv/bin/activate` from the repository root.
- Docker running: the harness runs Harbor task containers.
- A Codex login, ChatGPT or API key. The run uses its own private `CODEX_HOME`, so
  your `~/.codex` is never read or changed.
- The agent under test, its `ETHOS.md`, and Harbor train and validation tasks.
- The credentials the agent under test needs for its own model calls.

No OpenShell and no optimizer endpoints are needed. For the profile, the agent's
contract and Harbor tasks, see
[Bring your own agent and benchmark](bring-your-own-agent-and-benchmark.md).

## 1. Describe the run

Write `optimizer.yaml` beside your agent, the same profile the NOOA-based loop uses.
Its `experiment_config` is the run config of both loops:

```yaml
agent: my-agent
agent_source: .
ethos: ETHOS.md
datasets:
  train: ./datasets/train
  validation: ./datasets/validation
  allowed_hosts: [inference.example.com]   # hosts the agent under test may reach
experiment_config:
  max_rounds: 15
  max_proposals: 3                         # new candidates per round
  max_survivors: 3
  min_rounds_before_stopping: 3
  trajectory_scorer: goal-tree             # null skips scoring validation traces
  builder_config:
    max_fix_attempts: 3
  outcome_evaluator_config:
    n_attempts: 1
    n_concurrent_trials: 8
    agent_env:
      AUT_MODEL_NAME: example/model          # non-secret settings only
```

The loop settings shown are the defaults; [Search strategies](components/search-strategies.md)
describes each. The Codex loop reads them by the NOOA loop's names, so one run config
describes the same search for both, including a candidate limit (`max_candidates` with
`max_rounds: null`), no early stopping (`terminator: null`) and per-round train batches
(`max_train_batch_tasks`, `train_batch_seed`, drawn exactly as NOOA draws them). It runs the
default strategy and components, and `prepare` refuses a run config it cannot honour
(another strategy or component, neither a round nor a candidate limit, ranking on anything
but validation), naming each setting. It warns about settings that only tune the NOOA
loop's own model calls, such as `max_summary_tokens`, which Codex makes in their place.

Add a `codex:` section to the same file for what only a Codex run needs; the
NOOA-based loop ignores it. Every field is optional; these are the defaults:

```yaml
codex:
  max_concurrent_evaluations: 3
  max_evaluations: null          # no cap; the loop stops itself
  agent_env_from_host: []        # further host variables for the agent; see below
  codex:                         # how Codex itself runs
    model: null                  # your Codex login's default model
    reasoning_effort: null
    approval_policy: never       # see "Approval policy" below
    max_concurrent_subagents: 12
```

The agent's credentials reach its trials as in the standard loop: `prepare` and
`serve` load the `.env` files `experimenter run` loads (the checkout's and the one
beside the profile), and each trial takes `INFERENCE_API_KEY` and the variables its
task declares (`[environment.env]` in `task.toml`) from that environment. Never
write a secret into the profile. List a variable under `agent_env_from_host` only
when the agent reads one neither path carries; `prepare` stores its value where the
sandbox cannot read it.

You can also ask any coding-agent session to run the `experimenter-codex-setup`
skill. It writes the profile with you and runs step 2, showing each command first.

## 2. Check and prepare

```bash
experimenter codex doctor --profile optimizer.yaml
experimenter codex prepare --profile optimizer.yaml --run-dir <RUN_DIR>
```

`doctor` checks the profile, the datasets, Docker and the bundled Codex; fix every
failed required check first. `--config` names another run config, as it does for
`experimenter run`, and `--codex-config` a file with the `codex:` section's settings,
used instead of the section. `prepare` lays out a new run directory `<RUN_DIR>`: a copy of
the agent and the train tasks, the validation split and the agent's credentials
where the sandbox cannot read them, the `experimenter-codex` skill, and the
harness's and Codex's configuration. It refuses an existing directory, and it prints
the next three commands with your run directory filled in.

## 3. Log Codex in for this run, once

```bash
CODEX_HOME=<RUN_DIR>/codex-home <codex> login     # prepare printed the exact command
```

Add `--device-auth` on a machine without a browser. To check the login and the
harness later: `experimenter codex doctor --profile optimizer.yaml --run-dir <RUN_DIR>`.

## 4. Start the harness (terminal A)

```bash
experimenter codex serve --run-dir <RUN_DIR>
```

The harness is a local MCP server behind a bearer token. It runs every evaluation,
build review and task shell, and keeps the evaluation results Codex may not see out
of its reach. It runs in the foreground and prints one line per evaluation, review
and shell; the same lines go to `<RUN_DIR>/evaluator/harness.log`. Leave it running for the
whole run.

## 5. Start Codex and the loop (terminal B)

```bash
experimenter codex start --run-dir <RUN_DIR>
```

This opens Codex in the terminal with a clean environment (no credentials), the
run's `CODEX_HOME` and its permission profile. Before anything else, type `/status`
and check it shows `Permissions: Profile experimenter (custom permissions, never)`.
Then type:

```text
$experimenter-codex
```

Codex reads the run's inputs, checks the harness and sets a Goal: run the loop until
its own stop decision. It then baselines the agent and runs one round after another,
each in a fresh round-runner subagent that starts its own role subagents (analyzers,
proposer, builders, selector). It continues between rounds without asking you.

If you start Codex yourself, `start --print` prints the launch command instead of
running it.

## 6. Watch and keep it moving

You can follow the run in three places:

- **The Codex session:** the main thread reports each round; `/agent` switches to a
  subagent's thread.
- **The harness terminal:** every evaluation, review and task shell as it starts and
  ends.
- **`status`**, from any terminal:

  ```bash
  experimenter codex status --run-dir <RUN_DIR>
  ```

  It shows whether the harness answers, the loop's state and stop reason, how many
  rounds are summarized, the evaluations used and running, and each candidate's
  validation reward.

The round's working files are under `<RUN_DIR>/workspace/run/eval-and-optimize/`:
`analysis/round-N.md` (the round's analysis), `analysis/round-N-summary.md`,
`candidates/agent-N.json` and the candidates' source under `<RUN_DIR>/workspace/agents/`.

A long run usually needs you at least once. What to do when it stops:

| You see | Do this |
|---|---|
| `Goal blocked (/goal resume)`, often while an evaluation is still running | Type `/goal resume`. Codex cannot reactivate its own Goal; it continues from its records. |
| Codex ends its turn and waits, the Goal still active | Type `continue the loop from where you stopped`. |
| The Codex session closed or the terminal was lost | `experimenter codex start --run-dir <RUN_DIR> --resume` |
| The harness stopped (Ctrl-C, reboot) | Start `serve` again. It marks evaluations that were running as cancelled and removes leftover task containers. Then tell Codex the harness restarted, so it starts those evaluations again. |
| `status` shows the same running evaluation for hours | Check the harness terminal. One slow task can hold a whole evaluation until its timeout. |

## 7. Check the run

Because the model chooses the next step, check that each round did what the loop
requires, not just that it finished. In `eval-and-optimize/`, for every round:

- `analysis/round-N-select.json`, `analysis/round-N.md` and
  `analysis/round-N-summary.md` exist;
- every candidate the round built has a validation reward in `status`;
- the round built new candidates, unless its summary gives the reason it did not.

A round that is missing a step can usually be repaired by telling Codex which step
to redo, as long as the harness is still running.

## 8. Finalize

When the loop has stopped (`status` shows a stop reason):

```bash
experimenter codex finalize --run-dir <RUN_DIR>
```

It writes the final records, picks the winner if the loop did not, and writes
`audit.json` from records Codex cannot write:

- `recorded_passes_without_a_harness_run` must be empty: every build review the
  loop recorded was actually run by the harness;
- `unconfined_turns` must be empty: every Codex turn ran inside the permission
  profile;
- `escalation_requests` lists commands Codex asked to run outside the sandbox.

The winner's source is `<RUN_DIR>/workspace/agents/<label>/`. Evaluating it on a held-out
test split, and copying it over your own agent, are separate steps you decide on.

## Approval policy

`approval_policy: never` is the default and the only setting under which no command
can leave the sandbox. If your organization's Codex policy does not allow it, use
`on-request`. Every command you, or Codex's auto-reviewer with
`approvals_reviewer: auto_review`, approve then runs outside the sandbox and can
read the held-out split, which invalidates the validation scores of that run.
`finalize` lists such requests in `audit.json`.

## Unattended and benchmark runs

`experimenter codex run --run-dir <RUN_DIR>` drives a prepared run without a
person: it starts the harness, runs Codex as an app-server, refuses a thread the
permission profile does not confine, resumes a Goal that ended blocked while an
evaluation or review was still running, and finalizes. Nobody can log in for an
unattended run, so it uses an inference endpoint instead of a Codex login, set
as `codex.codex.provider` in the profile (with `codex.codex.model`). The
provider's `base_url` is required; there is no default endpoint. Its key is
read from the host environment at prepare time and kept where the sandbox cannot
read it. Without a provider, Codex uses your own login, as in the steps above.

Benchmark configurations select this path with `improver: experimenter-codex`.
The loop's settings are in `profile.optimizer`, the run config the NOOA-based loop
reads there too, and a `codex:` block holds what a profile's `codex:` section does; see
[`dabstep-langchain-experimenter-codex.yaml`](../experiments/dabstep-langchain-experimenter-codex.yaml).
These runs are unattended, so `codex.codex.provider` must name an endpoint whose
key is in `envs_from_host`, and
`codex.codex.approval_policy` must be `never`. `benchmark check` verifies
Docker, the bundled Codex and the endpoint key instead of the OpenShell gateway.
The rest of [Run a benchmark](run-a-benchmark.md) applies unchanged.
