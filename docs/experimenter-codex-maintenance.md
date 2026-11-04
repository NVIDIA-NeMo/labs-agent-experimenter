<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Maintaining the Experimenter Codex loop

The `experimenter-codex` skill follows the standard Experimenter loop, which is written
in NOOA (`src/experimenter/experimenter/`), step by step. This page is for whoever keeps
the two in step. It lives outside the skill on purpose: `experimenter codex prepare`
copies the whole skill directory into every run, where Codex reads it, so the skill
describes what to do and never where a rule came from. The skill's text does not name
NOOA; `tests/codex/test_package.py` checks it.

## Where each step comes from

| Standard loop (NOOA) | Codex loop |
|---|---|
| `EvolutionaryStrategy` across rounds | run driver (the session's main thread) |
| `EvolutionaryStrategy` for one round | round runner subagent per round (`SKILL.md`, "Round") |
| `ConvergenceTerminator`: objective reached, convergence | `scripts/terminate.py` |
| `ConvergenceTerminator.qualitative_stop_check` | terminator subagent (`roles/terminate.md`) |
| `ParetoDiversitySelector.rank` | `scripts/pareto_rank.py` |
| `ParetoDiversitySelector.survivors` | selector subagent (`roles/select.md`) |
| `OutcomeEvaluator` | the round runner, through the harness (`roles/evaluate.md`) |
| `ExperimentContext.record_reward`; `_evaluate_agent`'s empty result after a failed evaluation | `scripts/state_io.py` (`--evaluation-result`, `--failed`) |
| `Rationalizer` (inside the analyzer) | rationalizer subagent per failing train task (`roles/rationalize.md`) |
| `CandidateAnalyzer` / `TraceAnalyzer` | analyzer subagent per survivor (`roles/analyze.md`) |
| `EvolutionaryStrategy.merge_analysis`, `AnalysisSkill` | round-analysis subagent (`references/round-analysis.md`, generated) |
| `CodeChangeProposer` | proposer subagent (`roles/propose.md`) |
| `CodeChangeProposer._usable_improvements` / `_validate_improvements` | `scripts/check_records.py proposals` |
| `CodeEditBuilder`, `ArchitectureSkill` | builder subagent per proposal (`roles/build.md`, `references/architecture.md`, generated) |
| `ExperimentContext.fork` (`_ignore_forked`) | `roles/build.md` step 1 |
| `CodeEditBuilder._verification_tasks_for_change`, `verify_change` | the harness's `review` tool |
| `GoalTreeGenerator._generate` / `._update` | goal-tree subagent (`roles/goal-tree.md`, `references/goal-tree.md`, generated) |
| `GoalTreeTrajectoryScorer` grouping and aggregation | `scripts/goal_tree.py groups` / `record` |
| `GoalTreeTrajectoryScorer.score_group` | trajectory-scorer subagent (`references/trajectory-scoring.md`, generated) |
| `ParetoDiversitySelector.winner` | `scripts/pareto_rank.py --winner` |
| `EvolutionaryStrategy.write_final_report` | report subagent (`SKILL.md`, "Final report") |
| `_ensure_baseline` | `scripts/baseline.py` (`roles/baseline.md`) |
| `EvolutionTree.from_candidates` | `scripts/evolution_tree.py` |
| the `max_candidates` check per round | `scripts/candidate_budget.py` |
| `_evaluate_train_candidates` batch mode | `scripts/train_batch.py` |

## How the two stay in step

The skill's prose makes no claim about the standard loop; these tests do:

- `tests/codex_skill/test_role_texts.py` regenerates the round-analysis, architecture,
  goal-tree and trajectory-scoring references from the standard loop's own instructions
  and fails when they drift. Where those instructions name the standard loop's own objects
  (`self.shell`, `self._load_trace`, "the call retries"), its replacement tables name the
  Codex subagent's operations instead; a replacement whose source text changed fails the
  test. Regenerate with `uv run python tests/codex_skill/test_role_texts.py`.
- `tests/codex_skill/test_role_scripts.py` compares the ranking, winner and stop check
  with the standard loop's selector and terminator, including `ConvergenceTerminator.run`'s
  round gate.
- `tests/codex_skill/test_goal_tree.py` compares `goal_tree.py`'s tree validation and
  trajectory aggregation with the standard loop's goal tree and trajectory scorer.
- `tests/codex_skill/test_loop_limits.py` compares the train batch with the standard
  loop's own draw, and checks the candidate limit.
- `tests/codex_skill/test_check_records.py` checks the record shapes against the
  standard loop's models (`CandidateAnalysis`, `CodeChange`, `Candidate`, `ExperimentRun`).
- `tests/codex/test_loop.py` checks that the Codex loop reads the standard loop's run
  config with its names and defaults (`builder_config.max_fix_attempts`,
  `analyzer_config.max_trials`, ...), and refuses what it cannot honour.

When the standard loop changes a step, change the matching skill file and script, and
run these tests.

## Deliberate deviations

- **Empty proposal rounds.** The standard proposer cannot return no proposals while an
  unresolved root cause exists, and its loop stops on the first empty round. The skill
  enforces that rule with `check_records.py unresolved` and one re-proposal per round,
  then stops with `no_proposals`.
- **A hard limit is required.** The standard loop accepts neither `max_rounds` nor
  `max_candidates`; the Codex loop refuses that, since a session should not run unbounded.
- **Build reviews run in the harness.** The standard builder picks the review tasks and
  runs them as code; here the harness's `review` tool does both, so a builder cannot skip
  or fake a pass.
- **Builders record contract coverage.** `contract_coverage` in the build record is an
  added reliability rule against fitting code to the visible tasks.
- **Extra record keys.** Proposals carry `evidence`, and analyses carry two extra
  cluster keys; the standard loop's models ignore them.
- **Settings the loop refuses.** A `trajectory_scorer_config` that differs from
  `GoalTreeConfig()` (the skill's `goal_tree.py` and the generated goal-tree reference use
  its defaults) and a non-null `model_catalog_path` (builds use the packaged
  `levers/models.yaml`) are refused at prepare rather than ignored.
- **Evaluation budget.** `max_evaluations` is a Codex run setting with no counterpart in
  the standard loop; with it, step 0 of a round shrinks the round to fit the remaining
  calls, or stops with `budget_exhausted`.
- **Resume finishes the started round.** The standard loop resumes by rolling back
  everything newer than the last round with an analysis and re-running that round. The
  Codex loop counts a round complete only when its round summary exists, and a fresh round
  runner finishes a started round from its files (scratch proposals, builds, rejections)
  instead of discarding them.
- **Every failing trial is analyzed.** The standard analyzer picks between one and
  `max_trials` trials; the `analysis` check additionally requires every failing train
  trial, up to `max_trials`, so the triage cannot skip a failure.
- **Proposal checks send work back instead of dropping it.** The standard proposer drops
  proposals with an unknown ancestor or optimization type and duplicate descriptions, and
  truncates to `max_proposals`. `check_records.py proposals` refuses the same cases (a
  description repeats when it matches after stripping, as there), so the proposer fixes its files;
  a file that still fails after two fix attempts is dropped and the rest are built.
- **A failed goal-tree update skips trajectory scoring.** The standard scorer raises when
  the update still fails validation after `validation_attempts`; the Codex loop skips
  trajectory scoring for that round, as both loops do for a failed `generate`.
- **Build gates the standard builder does not have.** `check_records.py implementation`
  fails a code-level optimization type that changed only prompt-text functions; every
  target in a `ready` pass must record `unit_executed` and `result_used`, and a repair
  after a bypassed unit must be `repair_kind: wiring`; a defect found while repair budget
  remains must be repaired (`check_records.py build`); a build that reached review is
  never rejected (`check_records.py rejection`), whereas the standard builder turns any
  exception into a `BuildRejection`; and the harness's `review` retries a failed review
  task once.

## Still NOOA-specific

The lever cards under `references/levers/` show code examples in the NOOA framework.
Builders read them for every agent, including agents written in other frameworks such as
LangChain, so they should become framework-neutral, with framework specifics left to the
framework skills a profile lists (`framework_skills`). The no-NOOA test skips them until
then.
