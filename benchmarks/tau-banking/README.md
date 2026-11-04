<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Tau Banking

These commands assume you have [installed Experimenter](../../README.md#install)
and activated its virtual environment. Run them from the repository root.

This setup uses 97 banking scenarios, offline BM25 retrieval, and GPT-5.2 for
its simulated user and assertion judge.

1. **Use Harbor tasks.** Experimenter evaluates [Harbor task folders](https://docs.harborframework.com/tasks/overview);
   each banking scenario is a task, and the collection is a dataset.
2. **Prepare the dataset.** Fetch the [official Tau repository](https://github.com/sierra-research/tau2-bench)
   at `fc0055dc4e0a316c3f83133267fbd6faaa770992` and use [task-template/](task-template/)
   to create `tau2-banking-knowledge-NNN/` folders for all 97 scenarios.
   Place them in `datasets/`, beside this README.
3. **Choose a contract.** [baselines/nooa/](baselines/nooa/) contains the baseline, its
   [Harbor wrapper](baselines/nooa/harbor_wrapper.py), and locked dependencies. The named
   contracts below use the prepared local dataset and current Git revision.

## Contracts and workflow

| Contract | Purpose | Profile / optimizer concurrency | Optimizer budget |
| --- | --- | --- | --- |
| [Baseline](../../experiments/tau-banking-baseline.yaml) | Evaluate the supplied agent | 30 / — | None |
| [Experimenter](../../experiments/tau-banking-experimenter.yaml) | Diagnose, propose, and select changes | 30 / 10 | 15 rounds; 5 candidates; 3 survivors; train batch 10 |
| [AutoSaddler](../../experiments/tau-banking-autosaddler.yaml) | Codex-backed AutoSaddler comparison | 50 / 50 | 1,010 metric calls; 23 proposals; train batch 10 |
| [Codex control](../../experiments/tau-banking-codex.yaml) | One persistent coding-agent session | 140 / 140 | 8 hours; 100 evaluation requests |

All four use the ordered **41/28/28** split, hosted DeepSeek V4 Flash/high,
GPT-5.2 for the simulated user and judge, low user reasoning, and one attempt per
task. Experimenter uses Terra/Luna Responses clients. AutoSaddler uses
Terra/medium through Codex and Terra/Luna medium/low Responses clients. Codex
control uses Terra/medium with parallel tool calls disabled. The objective is `reward`.

The baseline matches Experimenter's profile concurrency. Strict baseline reuse
rejects it for the AutoSaddler and Codex contracts because their concurrency differs.
For those comparisons, copy `experiments/tau-banking-baseline.yaml` beside the
original, choose a distinct `profile_name`, and set `profile.evaluation_concurrency`
to 50 for AutoSaddler or 140 for Codex. Keep every other setting identical and
commit the copied contract before running. Its `baseline_only: true` field selects
baseline evaluation; no `--baseline-only` CLI flag exists. Do not bypass
compatibility checks.

Reference host runtime limits are three active bridge evaluations for
Experimenter, one for AutoSaddler, and five for Codex control, with a
1,800-second output-sync interval. AutoSaddler allows 50 concurrent agent setups.
Set `EXPERIMENTER_BRIDGE_MAX_CONCURRENT_EVALUATIONS`,
`EXPERIMENTER_BRIDGE_MAX_CONCURRENT_AGENT_SETUPS`, and
`EXPERIMENTER_OUTPUT_SYNC_INTERVAL` in the root `.env` file. The optional
`EXPERIMENTER_HARBOR_BRIDGE_SETUP_CACHE` names a host cache directory.
Keep these host scheduling settings out of the agent environment.

After preparing the dataset, follow [Run a benchmark](../../docs/run-a-benchmark.md).
Complete [OpenShell setup](../../docs/sandboxing.md#openshell-setup) for optimization;
baseline evaluation requires Docker. Put credentials in the repository root’s untracked `.env`; commands load it
automatically. File values override matching shell variables.

From the repository root:

```bash
experimenter benchmark check --config experiments/tau-banking-experimenter.yaml
experimenter benchmark submit --config experiments/tau-banking-experimenter.yaml
```

Submission prints a run ID for `benchmark status`, `benchmark watch`,
`benchmark artifacts`, and `benchmark record`. Use `--reuse-baseline-from` only
with a completed compatible baseline family. Set the output root with
`benchmark configure --output-root`; foreground execution also supports
`experimenter-benchmark --config ... --output ... --env-file ...`.
`benchmark record` exports local results; `benchmark dashboard` builds the
static dashboard. Neither command publishes results.

## Preparation details

Read `data/tau2/domains/banking_knowledge/tasks.json` from the pinned checkout
(not the individual `tasks/task_*.json` files). For `task_NNN`, copy the template,
rename `task.toml.template` to `task.toml`, and replace `@@NUMBER@@` with `NNN`
and `@@SOURCE_TASK_ID@@` with `task_NNN`.

Populate `instruction.md.template`'s `@@UPSTREAM_POLICY@@` from
`data/tau2/domains/banking_knowledge/prompts/classic_rag_bm25_no_grep.md`, expanding
its `{{component:NAME}}` markers from `prompts/components/NAME.md`. Rename it to
`instruction.md`, and copy the upstream `LICENSE` to `datasets/UPSTREAM-LICENSE.txt`.

Write the following object to `environment/runtime-server/task_config.json`,
`environment/runtime-server/verifier_config.json`, and `tests/config.json`:

```text
domain                    = "banking_knowledge"
source_task_id            = original task.id
retrieval_variant         = "bm25"
task                      = complete original task object
expected_actions          = evaluation_criteria.actions, or []
expected_communicate_info = evaluation_criteria.communicate_info, or []
reward_basis              = evaluation_criteria.reward_basis, or []
```

Keep the remaining template files unchanged; make `tests/test.sh` and
`solution/solve.sh` executable. Set `INFERENCE_API_KEY` for the agent, simulated
user, and judge. The contract allows the inference endpoint; update its model
and host settings if using another provider. User reasoning defaults to low.

Before running, generate a token for the sidecar's verifier endpoint:

```bash
export TAU_VERIFIER_TOKEN="$(python -c 'import secrets; print(secrets.token_hex(32))')"
```

Harbor injects it into the verifier after the agent finishes, and into the
reference solution for oracle smoke tests. The agent under test does not receive
it. Keep it out of files and profiles. This protects `/exec` during the agent
phase; verification still uses Harbor's shared container.

Check payloads against the original JSON and smoke-test task
`tau2-banking-knowledge-001` before optimizing. The experiment contract owns the
**41/28/28** split; preparation is the same for any split. To try another agent,
replace `baselines/nooa/`, update `baselines/nooa/ETHOS.md`, and adjust the contract's wrapper `import_path`
if needed. Commit source/config changes before running; the contract uses the
current Git revision. See
[custom Harbor agents](https://docs.harborframework.com/agents/custom-agents).
