<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DiG-bench

These commands assume you have [installed Experimenter](../../README.md#install)
and activated its virtual environment. Run them from the repository root.

1. **Use Harbor tasks.** Experimenter evaluates [Harbor task folders](https://docs.harborframework.com/tasks/overview);
   each public game is a task, and the collection is a dataset.
2. **Prepare the dataset.** Copy [task-template/](task-template/) for games `P-1`
   through `P-21`, naming the folders `digbench__p-1/` through `digbench__p-21/`.
   Place all 21 tasks in `datasets/`, beside this README.
3. **Choose a contract.** [baselines/nooa/](baselines/nooa/) contains the baseline, its
   [Harbor wrapper](baselines/nooa/harbor_wrapper.py), and locked dependencies. The named
   contracts below use the prepared local dataset and current Git revision.

## Contracts and workflow

| Contract | Purpose | Evaluation concurrency | Optimizer budget |
| --- | --- | --- | --- |
| [Baseline](../../experiments/digbench-baseline.yaml) | Evaluate the supplied agent | 6 | None |
| [Experimenter](../../experiments/digbench-experimenter.yaml) | Diagnose, propose, and select changes | 6 | 15 rounds; 5 candidates; 3 survivors; train batch 9 |
| [AutoSaddler](../../experiments/digbench-autosaddler.yaml) | Codex-backed AutoSaddler comparison | 6 | 271 metric calls; 22 proposals; train batch 9 |

All three use the ordered **9/6/6** split, DeepSeek V4 Flash with high reasoning,
and one attempt per task. Experimenter uses Terra/Luna Responses clients;
AutoSaddler uses Terra/medium through Codex and Terra/Luna medium/low Responses
clients. The objective is `progress`. Optimizer model settings use one default plus explicit agent-class overrides;
Luna is assigned to convergence checking, goal-tree generation, and trajectory scoring.

Optimizer comparisons use mean per-task `progress` for both the baseline and
winner. Standalone baseline dashboard rows retain the weighted levels-solved
ratio (total solved levels / total available levels). These aggregations differ
when games have different level counts; the dashboard displays them separately.

The baseline matches both optimizers' evaluation settings. Supply its completed
family directory with `--reuse-baseline-from`; compatibility and evidence checks
remain strict.

For AutoSaddler, the reference host runtime settings are one active bridge
evaluation, six concurrent agent setups, and a 1,800-second output-sync interval.
For Experimenter, use one active bridge evaluation and the same sync interval.
Set `EXPERIMENTER_BRIDGE_MAX_CONCURRENT_EVALUATIONS`,
`EXPERIMENTER_BRIDGE_MAX_CONCURRENT_AGENT_SETUPS`, and
`EXPERIMENTER_OUTPUT_SYNC_INTERVAL` in the root `.env` file. The optional
`EXPERIMENTER_HARBOR_BRIDGE_SETUP_CACHE` names a host cache directory.
These control the host runtime; keep them out of the contract's agent environment.

After preparing the dataset, follow [Run a benchmark](../../docs/run-a-benchmark.md).
Complete [OpenShell setup](../../docs/sandboxing.md#openshell-setup) for optimization;
baseline evaluation requires Docker. Put credentials in the repository root’s untracked `.env`; commands load it
automatically. File values override matching shell variables.

From the repository root:

```bash
experimenter benchmark check --config experiments/digbench-experimenter.yaml
experimenter benchmark submit --config experiments/digbench-experimenter.yaml
```

Submission prints a run ID for `benchmark status`, `benchmark watch`,
`benchmark artifacts`, and `benchmark record`. Use `--reuse-baseline-from` only
with a completed compatible baseline family. Set the output root with
`benchmark configure --output-root`; foreground execution also supports
`experimenter-benchmark --config ... --output ... --env-file ...`.
`benchmark record` exports local results; `benchmark dashboard` builds the
static dashboard. Neither command publishes results.

## Preparation details

For game number `N`, rename `task.toml.template` to `task.toml` and replace
`@@GAME@@` with `P-N`, `@@GAME_LOWER@@` with `p-N`, and `@@TIER@@` with
`1 + floor((N - 1) / 3)`. Keep the supplied instruction, runtime, and verifier;
make `tests/test.sh` executable.

Set `DIGBENCH_API_TOKEN` from the [official token page](https://digbench.ai/account/tokens)
and `INFERENCE_API_KEY`. The contract allows `api.digbench.ai` and the inference
endpoint; update its model and host settings if using another provider. The
wrapper passes the instruction to the agent and connects it to the task's
`digbench-runtime` MCP service; the game itself stays on the hosted service.

Smoke-test task `digbench__p-1` before optimizing. The experiment contract owns
the **9/6/6** split; preparation is the same for any split. Game sessions are
randomized. To try another agent, replace `baselines/nooa/`, update `baselines/nooa/ETHOS.md`, and adjust
the contract's wrapper `import_path` if needed. Commit source/config changes before
running; the contract uses the current Git revision. See
[custom Harbor agents](https://docs.harborframework.com/agents/custom-agents).
