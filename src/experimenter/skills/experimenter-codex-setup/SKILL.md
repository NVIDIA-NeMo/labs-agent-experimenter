---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
name: experimenter-codex-setup
description: Set up an Experimenter run that the user's own Codex session drives - check prerequisites, write the profile and run settings, prepare the run directory, and hand the user the commands that start the harness and the sandboxed Codex session.
triggers:
  - set up experimenter codex
  - prepare an experimenter run for codex
  - improve my agent with codex and the experimenter
  - run the experimenter without inference endpoints
not-for:
  - running the optimization loop itself (that is experimenter-codex, inside the session this skill prepares)
  - the standard Experimenter loop with its own model endpoints (use the experimenter skill)
compatibility: requires the experimenter package (uv), Docker for Harbor tasks, and a Codex login (ChatGPT or API key). No OpenShell and no optimizer model endpoints.
maturity: draft
license: Apache-2.0
user-invocable: true
allowed-tools: [Bash, Read, Write]
---

# Experimenter on Codex: setup

This skill prepares one run. It does not run the optimization: the user starts the
harness and a sandboxed Codex session themselves, and runs the `experimenter-codex`
skill there. If the user asks to run the loop in this session instead, explain why it
needs its own: this session can read the validation tasks and the harness's records,
so its validation scores, and the winner they pick, could not be trusted; see "Why a
separate, sandboxed session" in `docs/experimenter-codex.md`. Keep every step visible: run each command yourself only when the user
agrees, show its output, and never start the harness or the Codex session in the
background for them.

The run needs three things from the user's machine: Docker (the harness runs Harbor
task containers), the credentials the agent under test needs for its own model calls,
and a Codex login. The optimization itself runs on the user's Codex login; it needs no
OpenShell and no optimizer model endpoints. These are the steps of the README's
"Alternative: run the loop in your own Codex session"; follow them in the same order.

## 0. Environment

Work from the Experimenter checkout's root. The Experimenter must be installed as the
README's Install section describes (`uv venv`, `source .venv/bin/activate`,
`uv sync --all-packages`); if `.venv` is missing, offer to run those three commands.
Run the commands below yourself with `uv run` from the root. In the steps you hand the
user, use the README's form instead: each terminal activates the environment first
(`source .venv/bin/activate` from the root), then runs plain `experimenter ...`.

## 1. Choose the agent

Ask whether this is a first try on the bundled smoke agent or a run on the user's own
agent.

**Smoke agent.** Everything is in the repository; skip to step 3 with these values:

```bash
uv run python benchmarks/smoke/scripts/build_image.py   # the smoke tasks' image, once
PROFILE=benchmarks/smoke/optimizer.yaml
CONFIG=benchmarks/smoke/short-run.yaml             # the smoke contract's two-round run config
RUN_DIR=$HOME/experimenter-runs/codex-smoke        # a new directory
```

The smoke agent makes no model calls, so it needs no credentials. Pass
`--config "$CONFIG"` to `prepare`.

**The user's own agent.** Obtain, from the user or the repository:

- The agent source: a directory with `main.py`, `pyproject.toml` and `uv.lock`, the
  Experimenter's candidate contract (the harness runs `python -m main --prompt-file ...`).
- `ETHOS.md`: what the agent is for and what must not change. Ask for it if missing.
- Harbor-compatible train and validation task directories (or Harbor registry refs). The
  validation split is held out from the loop. Keep any test split out of the run entirely:
  the user evaluates the winner on it afterwards.
- The variables the agent under test needs at runtime (model endpoint, API key) and the
  hosts it must reach.

## 2. Profile and run settings (own agent)

Write `optimizer.yaml` next to the agent, the same profile the standard Experimenter loop
uses. Its `experiment_config` is the run config for both loops: the Codex loop reads the
loop settings from it, with the same names, meanings and defaults:

```yaml
agent: my-agent
agent_source: .
ethos: ETHOS.md
datasets:
  train: ./datasets/train
  validation: ./datasets/validation
  allowed_hosts: [inference.example.com]   # hosts the agent under test may reach
experiment_config:
  max_rounds: 5
  max_proposals: 3                         # new candidates per round
  max_survivors: 3
  min_rounds_before_stopping: 2
  trajectory_scorer: goal-tree             # or null to skip trace scoring
  builder_config:
    max_fix_attempts: 2
  outcome_evaluator_config:
    n_attempts: 1
    n_concurrent_trials: 8
    agent_env:
      AUT_MODEL_NAME: example/model          # non-secret settings only
```

The Codex loop also honours a candidate limit (`max_candidates` with `max_rounds: null`),
`terminator: null` and per-round train batches (`max_train_batch_tasks`). `prepare`
refuses a run config it cannot honour, such as another strategy or component, or neither a
round nor a candidate limit, and names each such setting. It warns about settings that only
tune the standard loop's own model calls.

Add a `codex:` section to the same profile for what only a Codex run needs (all
optional; the standard loop ignores it):

```yaml
codex:
  max_concurrent_evaluations: 3
  max_evaluations: null          # no cap; the loop stops itself
  agent_env_from_host: []        # further host variables for the agent; see below
  codex:                         # how Codex itself runs
    model: null                  # the default model of the user's Codex login
    reasoning_effort: null
    approval_policy: never       # nothing leaves the sandbox; see below
    max_concurrent_subagents: 12
```

Never write a secret into the profile. The agent's credentials belong in the user's
environment or `.env` (the checkout's or the one beside the profile), which `prepare`
and `serve` load; each trial takes `INFERENCE_API_KEY` and the variables its task
declares (`[environment.env]` in `task.toml`) from there, as in the standard loop. Name
a variable under `agent_env_from_host` only when the agent reads one neither path
carries; `prepare` stores its value where the sandbox cannot read it.

`approval_policy: never` is the default and the only setting under which no command can
leave the sandbox. If the user's Codex policy rules it out, `on-request` works, but every
escalation the user (or Codex's auto-reviewer, with `approvals_reviewer: auto_review`)
approves runs unsandboxed and can read the held-out split; `finalize` reports escalation
requests in its audit. Tell the user this before they choose it.

Then set `PROFILE` to this `optimizer.yaml` and `RUN_DIR` to a new directory, for example
`$HOME/experimenter-runs/<agent>`.

## 3. Check (from here on, both)

```bash
uv run experimenter codex doctor --profile "$PROFILE"
```

Fix every failed required check before preparing. Docker must be running.

## 4. Prepare

```bash
uv run experimenter codex prepare --profile "$PROFILE" --run-dir "$RUN_DIR"   # smoke: add --config "$CONFIG"
```

`--config` names another run config, as for `experimenter run`, and `--codex-config` a
file with the `codex:` section's settings, used instead of the section. It copies the
agent and the selected tasks, keeps the validation split and the agent's credentials
where the sandbox cannot read them, installs the `experimenter-codex` skill, and writes
the harness's and Codex's configuration. It refuses an existing run directory.
Show the user what it printed, including any warning (a failed uv cache warm-up means the
loop cannot run candidates inside its own shell).

## 5. Hand over

Give the user these steps, in order, with the run directory filled in. Each terminal
first activates the environment (`source .venv/bin/activate` from the checkout root):

1. **Log Codex in for this run, once.** The run has its own private `CODEX_HOME`, so the
   user's own `~/.codex` is never used or changed:
   `CODEX_HOME=<run>/codex-home <codex> login` (prepare printed the exact command; add
   `--device-auth` on a machine without a browser).
2. **Terminal A, the harness:** `experimenter codex serve --run-dir <run>`. It runs in
   the foreground and logs every evaluation, build review and task shell. Ctrl-C stops it
   and removes its task containers; starting it again resumes the run.
3. **Terminal B, Codex:** `experimenter codex start --run-dir <run>`. It opens the
   Codex session in that terminal with a clean environment (no credentials), the run's
   `CODEX_HOME` and its permission profile. In the session, `/status` must show
   `Permissions: Profile experimenter (custom permissions, never)`. Then type
   `$experimenter-codex`. `--print` shows the launch command instead, for users who start
   Codex by hand; `--resume` continues the run's last session after an interruption.
4. **Any time:** `experimenter codex status --run-dir <run>` shows the rounds, the
   evaluations used and every candidate's validation score. If the session shows
   `Goal blocked (/goal resume)`, type `/goal resume`: Codex cannot reactivate its own Goal,
   and the loop does not continue until it is active again. If Codex ends its turn with the
   Goal still active, tell it to continue the loop from where it stopped.
5. **When the loop has stopped:** `experimenter codex finalize --run-dir <run>` writes
   the final records, picks the winner if the loop did not, and writes `audit.json`
   (review passes the harness ran, whether every Codex turn ran confined, escalation
   requests).

The winner is `<run>/workspace/agents/<label>/`. Copying it over the user's own agent, and
evaluating it on a held-out test split, are separate steps the user decides on.
