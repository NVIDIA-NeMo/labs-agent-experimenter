<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Results and dashboards

Use [Run a benchmark](run-a-benchmark.md) to launch an experiment. This guide
covers inspecting its output, saving results, and viewing them in a dashboard.
Commands assume an [activated environment](../README.md#install) and run from
the repository root.

## Inspect a run

```bash
experimenter benchmark status "$RUN_ID"
experimenter benchmark evaluations "$RUN_ID" --tasks
experimenter benchmark artifacts "$RUN_ID"
```

`status` shows worker state and output paths. `evaluations` compares baseline and
candidate scores; `--tasks` adds individual task results. Use `artifacts` to find
`OPTIMIZATION.md`, candidate source, evaluation outputs, and traces.

Compare the selected agent's test results with the baseline. Validation guides
selection; test scores assess the selected agent afterward. A completed run may
select the unchanged baseline.

## Record and view results

Record a completed run and build a local dashboard:

```bash
experimenter benchmark record "$RUN_ID" --results-dir artifacts/results
experimenter benchmark dashboard \
  --results-dir artifacts/results --output artifacts/dashboard
python -m http.server 8000 --directory artifacts/dashboard
```

Open <http://localhost:8000>. Serve the dashboard over HTTP; opening its HTML file
directly cannot load the result data.

Recording reads saved artifacts and makes no model calls. It saves scores,
configuration, candidate history, and any existing trace-analysis report.
Keep the original artifacts for later evaluation or trace analysis.

`summary.json` includes each split's full evaluation in the same `RewardRecord`
format as optimizer candidate evaluations. Recording uses the shared candidate
evaluation serializer, so standalone baselines retain trial rewards, attempt
indices, outcomes, and coverage directly from the saved evaluation.
Candidate, baseline, and held-out evaluations use the same serializer and trial
fields. Recording requires the current runner's `evaluation` payload; summaries
without that payload are rejected instead of reconstructed during upload.
Each exported evaluation includes the metric, recorded score, trial counts, errors,
and the same per-trial evidence fields. Unknown planned counts and unavailable
timing, token, or provenance measurements are `null`; they are never filled with
guessed values. Splits that were not evaluated have no evaluation entry.
DiG-bench keeps its weighted levels-solved ratio and labels it separately from
mean reward. Mean-reward attempt statistics do not apply to that ratio.

To contribute results to the repository dashboard, omit `--results-dir`:

```bash
experimenter benchmark record "$RUN_ID"
experimenter benchmark results validate
```

Review and commit the printed files under `experiments/results/`. `record` itself
does not commit or push files. Incomplete runs are rejected by default;
`--include-incomplete` records a partial snapshot with missing results identified
explicitly.

## Published dashboard

The dashboard built from committed records on `main` is published with GitHub Pages.
A public site is served at <https://nvidia-nemo.github.io/labs-agent-experimenter/>.

A private repository does not make its Pages site private. While the repository is
private, set **Settings → Pages → GitHub Pages visibility** to private. That option
requires GitHub Enterprise Cloud. A privately published site is visible only to
people with read access to the repository and has a different, generated address,
which **Settings → Pages** shows. The deploy job checks this setting: while the
repository is private, it stops before publishing if the Pages site is public.

The [Results dashboard workflow](../.github/workflows/dashboard.yaml) runs
`experimenter benchmark results validate` and `experimenter benchmark dashboard` on
every pull request and on every push to `main`; an invalid record or a failed build
fails the check. Only runs on `main` deploy. GitHub Pages has no per-pull-request
preview, so each run uploads the built site as the `dashboard` artifact. Download it
from the workflow run's summary page, unzip it, and serve it locally:

```bash
python -m http.server 8000 --directory dashboard
```

## Navigate the dashboard

Select a benchmark, task split, and run to inspect:

- **Scores and candidate history:** baseline, selected candidate, validation
  progress, and the source lineage of proposed changes.
- **Task results:** successes, regressions, errors, and repeated attempts for
  each candidate. Missing results are distinct from measured failures.
- **Token usage and efficiency:** recorded token usage and estimated
  costs of evaluation and optimization.
  Coverage can be incomplete; the dashboard labels missing measurements.
- **Trace analysis:** findings and supporting evidence, when a report was recorded.

Use the test view for final comparisons. Runs with different task sets, models,
judges, or evaluation settings may not be directly comparable. The overview shows
curated runs; other saved runs remain available in benchmark detail pages.

The optimization overview shows one mean starting baseline and mean result per
method, with equal weight per optimization run. Improvement is the mean of each
run's result minus its own baseline, in percentage points. Reused baselines count
once per paired run. Missing baselines are excluded from baseline and improvement
means; the number of available pairs is shown when incomplete. Method, baseline
family, and Rationalizer study groups remain separate. Expand **Show runs and
evaluation variance** beneath a benchmark to reveal each run with its evaluation
spread, on the same score axis as the averages. Hover over bars for SD, variance,
and sample counts. Click an individual run's point to inspect its full results.

Bars around method averages show mean ± one sample standard deviation across
optimization runs, using denominator `n - 1`. Baseline bars use the starting
scores paired with those runs, including reused baselines. A single run cannot
estimate variation across optimization runs. This observed spread includes
evaluation noise; it is not an isolated estimate of optimizer variance or a
confidence interval. Within-run evaluation variability is shown separately and
is not added to the across-run variance.

In the individual-run plots, a lighter capped line around a point shows the
mean ± one sample standard deviation of complete attempts over the same task
manifest. Variance uses the attempt means with denominator `n - 1`; individual
attempts are not plotted. Hover over a bar for the count, standard deviation,
and variance. Single, incomplete, or noncomparable attempts have no bar.
Errors count as zero only when the recorded aggregation explicitly uses that
policy; missing trials are not filled in. Bars are clipped to the displayed axis.
Hash-verified `verified-test-repeats.json` evidence supplies separate test-repeat
means when available. Original submitted scores remain in the result records
and detail tables. Bar overlap describes variability, not statistical significance.

Every benchmark in **Latest baseline evaluations** has a full-width plot with
the same point style and shared score axis. Matching repetitions add lighter
capped ±1 sample SD bars around the mean. The score, SD, and sample count appear
together in the row. A single evaluation has a point and `n=1`, with no estimated
spread. **Zoom to results** tightens the shared axis around the plotted scores
and intervals without changing their values or proportions.
Open the row's **Details** for the latest individual score and underlying runs.
Repetitions must have matching configurations and source revisions. This does not change any
optimization run's starting baseline.

For baseline or optimization evaluations with repeated per-task rewards but no shared
attempt indices, the overview shows bars by default, labelled **estimated repeat SD**
with repeats per task.
The estimated variance of a complete run is the sum of the per-task sample
variances divided by the squared task count, assuming independent task repeats.
The recorded score is unchanged. Incomplete repeats do not produce a bar.

## Analyze traces

Trace analysis uses models to investigate execution problems in saved traces.
It is separate from recording results. Locate the run's artifact directory with
`benchmark artifacts`, then run:

```bash
python experiments/trace_analysis.py /path/to/artifact-root
```

The script reads `INFERENCE_API_KEY` from the process environment; unlike the
benchmark CLI, it does not load `.env` automatically. Supply that variable through
your credential manager or shell before running. It writes `trace_analysis.json`
under the artifact directory. Review the findings and cited evidence. Use `--model` and
`--final-model` to choose analysis models, or `--max-traces` to limit the analysis.
See `python experiments/trace_analysis.py --help` for options.

Record the run again after analysis to include the report in the dashboard.
If a report exceeds the export size limit, `record --skip-trace-analysis` keeps
the benchmark scores and history without the analysis report.

To check whether traces were collected before spending an analysis budget:

```bash
python experiments/verify_trace_collection.py /path/to/output
```

## Reuse a baseline

Shared baseline reuse is optional and strongly recommended for method comparisons.
Contracts can require it with [`require_shared_baseline: true`](configuration.md#shared-baseline-policy).
Pass the same completed baseline family to each method being compared:

```mermaid
flowchart LR
    R[Optimization run] --> S{Shared baseline supplied?}
    S -->|No| P{Contract requires reuse?}
    P -->|Yes| F[Stop before optimization]
    P -->|No| W[Warn and evaluate agent-0 within the run]
    W --> A[Initialize agent-0]
    S -->|Yes| B[Shared baseline family]
    B --> V[Train and validation results and traces]
    V --> C{Complete and compatible?}
    C -->|Yes| A
    A --> T[Train and evaluate candidates]
    C -->|No| F
```

```bash
experimenter benchmark submit --config experiments/example.yaml \
  --reuse-baseline-from /path/to/baseline-family
```

The optimizer takes agent-0's train and validation scores and traces directly from that
baseline. It keeps every recorded attempt, including harness errors, and records
the baseline's evaluation policy. Training minibatches select only the saved
results and traces for the requested tasks, in request order. Unchanged agent-0
training evaluations, including smoke checks, reuse this evidence. Changed
candidates use each method's configured evaluation settings. Training diagnostics
and collected train artifacts are retained; private validation logs and held-out
trial artifacts are excluded.

When a baseline is supplied, source, task selections, model settings, baseline
attempts, concurrency, and environment must match its contract. Missing or
incompatible supplied results fail the run instead of triggering recomputation.
The recorded dataset inputs must remain available and unchanged so staged task
contents can be verified. For registry-backed benchmarks, the pinned registry
commit and registry-file digests must also match. Direct `experimenter run`
resolves the recorded registry at its pinned commit before staging its results.
Prepared local datasets may select fewer cases from the same original splits
when the historical dataset digest and retained task files can be verified.
See [subset reuse](run-a-benchmark.md#3-check-and-launch) for the input requirements.

To create the shared baseline, copy the experiment YAML beside the original, set
`baseline_only: true`, remove `profile.optimizer`, `coding_agent`, and any
`model_connections` settings, and use a
distinct `profile_name`. Keep baseline evaluation settings unchanged. Submit this
baseline-only configuration once, then reuse its completed output family for
every method. It does not run an optimizer or require a previous optimization run.

Baseline-only scoring and static validation do not require a shared-baseline path.
`experimenter run` accepts the same `--reuse-baseline-from` option when reuse is
wanted. Without it, direct runs evaluate agent-0 themselves. Use the benchmark
workflow with the same saved baseline when comparing methods so their starting
validation and test scores are shared. Omitting the option logs a recommendation
to use it and evaluates agent-0 within the run.

## Local storage and progress

Default outputs use `~/.local/share/experimenter/experiments`; caches use
`~/.cache/experimenter/benchmarks`. To choose other locations:

```bash
experimenter benchmark configure \
  --output-root /path/to/outputs --cache-root /path/to/cache
```

Settings are saved in `~/.config/experimenter/settings.yaml`. XDG locations are
respected. `EXPERIMENTER_EXPERIMENTS_DIR` and `EXPERIMENTER_BENCHMARK_CACHE_DIR`
override the output and cache roots. Commands do not move existing data.

`watch` follows progress; Ctrl+C stops watching without cancelling the run.
`evaluations` counts attempts: three tasks with five attempts show `15/15`.
Reward averages the configured attempts; harness errors contribute zero and are
listed separately. An incomplete evaluation has no final reward.

## CLI output

Commands show readable summaries by default. Add `--verbose` for more detail or
`--format plain` for unstyled text. Report commands such as `status`, `evaluations`,
`artifacts`, and `check` support `--format json` for scripts. Use `--help` on a
command to see its supported options.
