<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Configuration

For a first integration, follow [Bring your own agent and benchmark](bring-your-own-agent-and-benchmark.md).
This page covers optional model and component configuration.

## Shared baseline policy

Benchmark contracts can require a saved baseline for optimization with a top-level
boolean setting:

```yaml
require_shared_baseline: true
```

When enabled, both background submissions and foreground benchmark launches must
receive `--reuse-baseline-from <baseline-family>`. A missing path fails before
creating run artifacts or preparing the runtime. Baseline-only scoring and static
validation are exempt, so the baseline can be created before optimization.
The policy is preserved in saved submission contracts and pinned worker runs.

The default is `false`: reuse remains optional and omitting it logs a warning.
Supplied baselines always undergo compatibility checks. See
[Run a benchmark](run-a-benchmark.md#3-check-and-launch) for creation and reuse commands.

## Harbor trial retries

Direct Harbor evaluations and the standard Harbor bridge share a default of
`max_retries: 2`: one initial execution plus at most two retries for a failed
trial. Agent timeouts (`AgentTimeoutError`) are retryable. Harbor's other default
exclusions remain in place, including verifier timeouts, authentication/safety
errors, usage limits, unknown models, and missing or invalid verifier output.
A completed low-reward trial is not retried by this policy.

Partial `outcome_evaluator_config.retry` overrides merge with these defaults.
Explicit `exclude_exceptions` replaces the exclusion set; exclusions take
precedence over `include_exceptions`, so adding `AgentTimeoutError` to an include
list cannot override its presence in an exclusion list. Set `max_retries: 0` to
disable retries. The bridge's smoke profile still disables retries.

`coding_agent.evaluation_retries` overrides the retry count for Codex control
search evaluations. Baseline and final reporting evaluations use the shared
default. `n_attempts` / `evaluation_attempts` separately control planned repeats
per task; retries do not increase the number of planned measurements or candidates.
Retries can increase elapsed time and token usage; record actual retries and
failures alongside scores. Existing saved configurations and completed results
are not rewritten; use a fresh baseline when changing evaluation policy.

## Model connections

For benchmark runs, select connections in the experiment YAML's nested
`model_connections` mapping. These optimizer settings are separate from the
agent under test's `environment`. YAML connections take precedence over ambient
model settings. All benchmark model connections use this nested form.
The old `experimenter_default_*` and `experimenter_fast_*` fields are rejected
with migration guidance. Saved submissions also contain their original config;
resume old flat-format submissions using their original Experimenter revision.
Do not edit saved submission snapshots: resume verifies their checksum.

Keep credentials in the repository root's untracked `.env`. Commands load it
automatically, and file values override matching shell variables. Use
`--env-file /path/to/credentials.env` on benchmark commands to select another file.
Outside a Git checkout, commands use `.env` in the current directory.

For direct `experimenter run` usage, configure model connections in `.env`:

```dotenv
INFERENCE_API_KEY='<your-api-key>'
EXPERIMENTER_DEFAULT_ENDPOINT=https://your-model-server/v1
EXPERIMENTER_DEFAULT_MODEL='<served-model-name>'
EXPERIMENTER_DEFAULT_CLIENT=completions
EXPERIMENTER_DEFAULT_API_KEY_ENV=INFERENCE_API_KEY
```

All agents use the default connection unless their snake-case class name has an
override, for example `EXPERIMENTER_CODE_CHANGE_PROPOSER_MODEL` and
`EXPERIMENTER_CODE_CHANGE_PROPOSER_ENDPOINT`. There is no global fast tier.

Each direct-run role accepts `MODEL`, `ENDPOINT`, `CLIENT`, `BACKEND_FORMAT`,
`REASONING_EFFORT`, and `API_KEY_ENV` with an `EXPERIMENTER_<ROLE>_` prefix.
`API_KEY_ENV` names a host credential variable. Every benchmark YAML connection
must explicitly state `client`; direct Python clients retain their completions
default. `CLIENT` selects `completions`
or `responses`; `BACKEND_FORMAT` defaults to `OPENAI_CHAT`. Supplying an override requires its
own model and endpoint; credentials and endpoint settings are never inherited.
Unknown agent prefixes on model settings and misspelled settings under known
agent prefixes fail validation; coding-agent SDK settings,
provider transport settings, and opt-in E2E test settings have separate namespaces.
Reasoning effort accepts `none`, `minimal`, `low`, `medium`, `high`, or `xhigh`;
omit it to preserve the provider default.

For example, add these Rationalizer and Proposer entries alongside the required
`default` connection in your existing mapping:

```yaml
model_connections:
  rationalizer:
    model: openai/gpt-6-astra
    endpoint: https://your-model-server/v1
    client: responses
    reasoning_effort: high
    api_key_env: INFERENCE_API_KEY
  code_change_proposer:
    model: your-proposer-model
    endpoint: https://your-model-server/v1
    client: completions
    api_key_env: INFERENCE_API_KEY
```

`default` is required for optimizer runs. Every optional agent override uses the
same connection fields. All methods of an agent use its one selected model.
Baseline-only, validation-only, and coding-agent runs omit `model_connections`.
The optional built-in override keys are:

| Agent class key | Work controlled |
| --- | --- |
| `evolutionary_strategy` | Evolutionary strategy's model calls |
| `trace_root_cause_analyzer` | Root-cause analysis, trial selection, and failure classification |
| `trace_analyzer` | Per-trace diagnosis |
| `rationalizer` | Reference rationale generation |
| `code_change_proposer` | Change proposals |
| `code_edit_builder` | Code editing and architecture extraction |
| `pareto_diversity_selector` | Survivor selection |
| `convergence_terminator` | Convergence checks |
| `goal_tree_generator` | Goal-tree generation |
| `goal_tree_trajectory_scorer` | Trajectory scoring |

Omitted agent overrides use `default`. There are no method-level overrides or
`fast` connection. To preserve earlier Luna assignments, the checked-in configs
explicitly select Luna for `convergence_terminator`, `goal_tree_generator`, and
`goal_tree_trajectory_scorer`. Root-cause analysis now uses its selected model for
all methods; its formerly fast helper calls intentionally move to the same model.

An explicit Python `llm` argument takes precedence over connection overrides.
Third-party components can opt in through `get_component_model`; overrides do
not change a component that uses its own model client. AutoSaddler and coding-agent
SDK model settings remain part of their respective strategy configurations.

Use each provider's exact served model name. The model, endpoint, protocol,
reasoning effort, wire format, and credential variable reference are retained in
`resolved-config.yaml`, sandbox manifests, and published model metadata. Keep
immutable `experimenter_sha` and `registry_sha` pins alongside these settings.
Credentials stay on the host. For direct runs, use equivalent settings such as
`EXPERIMENTER_RATIONALIZER_MODEL` and `EXPERIMENTER_CODE_CHANGE_PROPOSER_ENDPOINT`.

Unknown role names, unknown connection fields, flat declarations, and
incomplete connections are rejected. Use a fresh experiment directory when
changing models: existing checkpoint and rationale-cache behavior is preserved.

## Framework skills

Framework skills provide the builder with instructions for the framework the agent uses. The bundled [langchain-framework skill](../framework-skills/langchain-framework/) covers LangChain, LangGraph, and Deep Agents. For direct `experimenter run` usage, pass its directory with `--framework-skills`, or list it under `framework_skills` in the profile. Other frameworks can supply their own skill directory. For local `benchmark` runs, declare skills in the baseline’s `baseline.yaml`; see [Bring your own agent](bring-your-own-agent-and-benchmark.md#1-prepare-the-agent). Supplied NOOA benchmarks already declare their skills, including native Codex skill installation.

Without a matching skill the optimizer still runs; it just has less framework guidance to draw on when writing changes.

## Configuration

Model connections are deployment settings described above. The default connection applies to every agent unless its class-specific override is configured. For direct runs, a profile-adjacent `.env` supplies additional values not already set by the shell or repository file.

For `experimenter benchmark`, `--config` selects the complete benchmark contract.
Its `profile.optimizer` section configures rounds, survivor budgets, storage,
strategy, objectives, and per-component tuning.

`profile.evaluation_attempts` controls baseline and held-out test attempts per
task. Search evaluations can use a different count: set
`profile.optimizer.outcome_evaluator_config.n_attempts` for Experimenter and
AutoSaddler, or `coding_agent.evaluation_attempts` for the Codex control. For
example, use one search attempt and three baseline/test attempts to limit search
cost while repeating the reported evaluations. Omitting the Codex setting keeps
its existing behavior of inheriting `profile.evaluation_attempts`.
`coding_agent.evaluation_retries` controls infrastructure retries separately from
attempts per task.

`profile.evaluation_concurrency` likewise sets the parallel trials for baseline
and held-out test evaluations. Search evaluations use
`profile.optimizer.outcome_evaluator_config.n_concurrent_trials` for Experimenter
and AutoSaddler, or `coding_agent.evaluation_concurrency` for the Codex control,
which inherits `profile.evaluation_concurrency` when omitted. A shared baseline
is reusable only by contracts with the same `profile.evaluation_concurrency`, so
raise it to speed up baseline and test evaluations without changing the load of
each search evaluation.

Set `bridge_max_concurrent_evaluations: 1` at the top level of a benchmark
contract to run one bridge evaluation job at a time. This host-only setting
accepts integers from 1 to 8 and overrides the corresponding host environment
variable. It must stay outside `environment`, which supplies task-agent settings.
The blog suite sets this limit to 3, matching `max_proposals`, so a candidate
cohort can evaluate concurrently. Per-job trial concurrency remains controlled
by `profile.evaluation_concurrency`.

Set the objective to a metric your verifier emits. The default maximizes the metric named `reward`; change the name and direction if your verifier uses a different metric. Declare regression metrics for behavior that must be preserved. The [run configuration](../src/experimenter/config.py) defines objective directions, regression guardrails, search budgets, and storage defaults. Use an existing [run contract](../experiments/digbench-experimenter.yaml) as a starting point rather than reproducing every setting.

The agent under test receives the environment declared by each Harbor task, separately from optimizer model connections. See the task's `task.toml` and the selected benchmark contract when changing its model or credentials.

## Choose components

Component choices belong under `profile.optimizer` in a benchmark contract.
For `experimenter run`, they belong under `experiment_config` in its profile,
or at the top level of a separate `--config` file. Use `experimenter components`
to list available implementations. Component settings are defined in the
[run configuration](../src/experimenter/config.py).


| Role                 | Guide                                                      |
| -------------------- | ---------------------------------------------------------- |
| Search strategy      | [Search strategies](components/search-strategies.md)  |
| Diagnosis            | [Trace analyzer](components/trace-analyzer.md)       |
| Proposals            | [Proposer](components/proposer.md)                   |
| Source changes       | [Builder](components/builder.md)                     |
| Task scores          | [Evaluator](components/evaluator.md)       |
| Survivors and winner | [Selector](components/selector.md)                   |
| Process scores       | [Trajectory scorer](components/trajectory-scorer.md) |
| Early stopping       | [Terminator](components/terminator.md)               |




## Write a component

A separate package can provide an alternative component, such as a search strategy or selector. The [role definitions](../src/experimenter/experimenter/roles.py) describe the required interface; the [external strategy example](../examples/acme-strategies/acme_strategies/random_search.py) and its [package definition](../examples/acme-strategies/pyproject.toml) demonstrate implementation and registration.

After installation with uv, confirm the component appears in `experimenter components`, select it in the experiment configuration, and run `doctor`. Related components must remain compatible: a replacement proposer needs a builder that can implement its proposals, and a replacement strategy must preserve the experiment record and correctly support resume.

Check a replacement with deterministic fixtures for its inputs, artifact outputs, failure handling, and resume behavior before spending a live-model budget. Changing an objective, evaluator, model, or selection policy changes the experiment; record it explicitly and measure it on a separate test split.

Implementation contracts: [roles](../src/experimenter/experimenter/roles.py), [registry](../src/experimenter/experimenter/registry.py), [run configuration](../src/experimenter/config.py).
