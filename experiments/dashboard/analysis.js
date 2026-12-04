// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
'use strict';
const dashboardAnalysis = (() => {
  const finite = value => typeof value === 'number' && Number.isFinite(value);
  const scored = trial => finite(trial.reward) && !['errored', 'missing'].includes(trial.outcome);
  function median(values) {
    if (!values.length) return null;
    const ordered = [...values].sort((a, b) => a - b), middle = Math.floor(ordered.length / 2);
    return ordered.length % 2 ? ordered[middle] : (ordered[middle - 1] + ordered[middle]) / 2;
  }
  function efficiency(candidate, split) {
    const evaluation = candidate.evaluations[split], trials = evaluation?.tasks || [];
    const times = trials.map(t => t.seconds).filter(t => finite(t) && t >= 0);
    return {id: candidate.id, score: finite(evaluation?.score) ? evaluation.score : null,
      median: median(times), timed: times.length, recorded: trials.length,
      scored: trials.filter(scored).length, errors: trials.filter(t => t.outcome === 'errored').length};
  }
  function generations(candidates) {
    let incumbent = null;
    return [...new Set(candidates.map(c => c.round))].sort((a, b) => a - b).map(round => {
      const members = candidates.filter(c => c.round === round);
      const evaluated = members.filter(c => finite(c.evaluations.validation?.score));
      const leader = evaluated.reduce((a, b) => !a || b.evaluations.validation.score > a.evaluations.validation.score ? b : a, null);
      const previous = incumbent;
      if (leader && (!incumbent || leader.evaluations.validation.score > incumbent.evaluations.validation.score)) incumbent = leader;
      return {round, count: members.length, evaluated: evaluated.length, leader: leader?.id || null,
        score: leader?.evaluations.validation.score ?? null, incumbent: incumbent?.id || null,
        best: incumbent?.evaluations.validation.score ?? null,
        gain: leader && previous ? incumbent.evaluations.validation.score - previous.evaluations.validation.score : null};
    });
  }
  function comparableAttemptMeans(tasks = []) {
    if (!tasks.length || tasks.some(t => t.attempt == null)) return [];
    const groups = new Map();
    for (const task of tasks) {
      if (!groups.has(task.attempt)) groups.set(task.attempt, []);
      groups.get(task.attempt).push(task);
    }
    if (groups.size < 2) return [];
    const manifest = [...groups.values()][0].map(t => t.id).sort().join('\n');
    if ([...groups.values()].some(group => group.some(t => !scored(t)) ||
      new Set(group.map(t => t.id)).size !== group.length || group.map(t => t.id).sort().join('\n') !== manifest)) return null;
    return [...groups.values()].map(group => group.reduce((sum, t) => sum + t.reward, 0) / group.length);
  }
  function taskCells(candidate, split) {
    const groups = new Map();
    for (const trial of candidate.evaluations[split]?.tasks || []) {
      if (!groups.has(trial.id)) groups.set(trial.id, []);
      groups.get(trial.id).push(trial);
    }
    return new Map([...groups].map(([id, trials]) => {
      const scores = trials.filter(scored), errors = trials.filter(t => t.outcome === 'errored').length;
      const reward = scores.length ? scores.reduce((sum, t) => sum + t.reward, 0) / scores.length : null;
      return [id, {reward, scored: scores.length, total: trials.length, errors,
        missing: trials.length - scores.length - errors,
        state: scores.length ? 'scored' : errors ? 'errored' : 'missing', mixed: scores.length > 0 && scores.length < trials.length}];
    }));
  }
  function ancestry(candidates, end) {
    const byId = new Map(candidates.map(c => [c.id, c])), seen = new Set(), chain = [];
    for (let candidate = byId.get(end); candidate && !seen.has(candidate.id); candidate = byId.get(candidate.parent)) {
      seen.add(candidate.id); chain.unshift(candidate);
    }
    return chain;
  }
  function heatmap(candidates, split, manifest = []) {
    const cells = new Map(candidates.map(c => [c.id, taskCells(c, split)]));
    const ids = new Set([...manifest, ...[...cells.values()].flatMap(group => [...group.keys()])]);
    const rows = [...ids].map(id => {
      const observed = candidates.map(c => cells.get(c.id).get(id)).filter(Boolean);
      const rewards = observed.filter(c => c.reward !== null).map(c => c.reward);
      const regressed = candidates.some(c => {
        const current = cells.get(c.id).get(id)?.reward, parent = cells.get(c.parent)?.get(id)?.reward;
        return finite(current) && finite(parent) && current < parent - 1e-9;
      });
      return {id, mean: rewards.length ? rewards.reduce((a, b) => a + b, 0) / rewards.length : null,
        spread: rewards.length > 1 ? Math.max(...rewards) - Math.min(...rewards) : null,
        neverRewarded: rewards.length > 0 && rewards.every(r => r === 0), regressed,
        incomplete: observed.length < candidates.length || observed.some(c => c.state !== 'scored' || c.mixed)};
    });
    return {cells, rows};
  }
  function runTabs(record) {
    const optimization = Boolean(record.optimization);
    const visible = optimization ? ['history', 'efficiency', 'budget', 'heatmap', 'candidates', 'lineage', 'trace'] : ['history'];
    if (!optimization && record.results?.trace_analysis) visible.push('trace');
    visible.push('usage');
    return {historyLabel: optimization ? 'Optimization history' : 'Baseline evaluation', visible};
  }
  // Method order within a benchmark: Experimenter, AutoSaddler, Experimenter Codex, Codex only.
  const methodOrder = ['experimenter', 'autosaddler', 'experimenter-codex', 'coding-agent-control'];
  const methodLabels = {experimenter: 'Experimenter', autosaddler: 'AutoSaddler', 'experimenter-codex': 'Experimenter Skill', 'coding-agent-control': 'Codex Plain'};
  const methodRank = kind => { const index = methodOrder.indexOf(kind); return index < 0 ? methodOrder.length : index; };
  const optimizationKind = record => record.optimization?.kind === 'evolutionary' ? 'experimenter' : record.optimization?.kind || (record.optimization ? 'experimenter' : 'baseline-only');
  const family = record => record.run.benchmark.split('@')[0];
  const model = record => record.run.model || 'Model not recorded';
  function optimizationOutcome(record, split) {
    if (!record.optimization) return null;
    const baseline = record.optimization.candidates.find(candidate => candidate.id === record.optimization.baseline);
    const winner = record.optimization.candidates.find(candidate => candidate.id === record.optimization.winner);
    const selection = record.optimization.holdout_selection;
    const manualCandidate = !winner && split === 'test' && selection?.basis === 'validation'
      ? record.optimization.candidates.find(candidate => candidate.id === selection.candidate) : null;
    const manual = Boolean(manualCandidate);
    const observed = !winner && (split === 'validation' || manual);
    const candidate = winner || manualCandidate || (observed ? record.optimization.candidates
      .filter(candidate => finite(candidate.evaluations[split]?.score))
      .reduce((best, candidate) => !best || candidate.evaluations[split].score > best.evaluations[split].score ? candidate : best, null) : null);
    const evaluation = winner && record.optimization.selected_evaluations
      ? record.optimization.selected_evaluations[split] : candidate?.evaluations[split];
    return finite(evaluation?.score) ? {record, candidate, evaluation, observed, manual} : null;
  }
  function baselineEvidence(record, split) {
    if (!record) return null;
    const candidate = record.optimization?.candidates.find(candidate => candidate.id === record.optimization.baseline);
    const evaluation = record.optimization?.baseline_evaluations?.[split] || candidate?.evaluations[split];
    return finite(evaluation?.score) ? {record, candidate, evaluation} : null;
  }
  function evidenceRank(evidence) {
    const evaluation = evidence.evaluation, tasks = evaluation.tasks || [];
    const scoredTasks = evaluation.task_coverage?.scored ?? tasks.filter(scored).length;
    const explicitCoverage = Number.isInteger(evaluation.expected_trials) && Number.isInteger(evaluation.observed_trials);
    const complete = explicitCoverage && evaluation.expected_trials === evaluation.observed_trials;
    const taskCount = evaluation.task_coverage?.total ?? tasks.length;
    const completeTasks = taskCount > 0 && scoredTasks === taskCount;
    const timestamp = Date.parse(evidence.record.run.recorded_at || '') || 0;
    const coverage = complete ? 2 : completeTasks ? 1 : 0;
    return [coverage, evidence.record.run.status === 'completed', explicitCoverage, scoredTasks, timestamp];
  }
  function preferEvidence(left, right) {
    if (!left) return right;
    if (!right) return left;
    const a = evidenceRank(left), b = evidenceRank(right);
    for (let index = 0; index < a.length; index++) {
      if (a[index] !== b[index]) return a[index] > b[index] ? left : right;
    }
    return left;
  }
  function comparisonIdentity(record, overrides) {
    const override = overrides.get(record.run.id);
    if (override) return JSON.stringify([family(record), record.subbenchmark.id, override.id]);
    const verifier = record.optimization?.models?.verifier || record.experiment?.resolved_config?.environment?.JUDGE_MODEL;
    return JSON.stringify([family(record), record.subbenchmark.id, model(record), record.run.baseline,
      record.source.baseline_commit, record.source.registry_commit, record.subbenchmark.protocol?.benchmark,
      record.subbenchmark.protocol?.metric, verifier,
      record.experiment?.resolved_config?.environment?.AUT_REASONING_EFFORT,
      record.experiment?.resolved_config?.environment?.TAU2_USER_MODEL,
      record.experiment?.resolved_config?.environment?.TAU2_NL_ASSERTIONS_MODEL]);
  }
  function sharedOptimizationComparisons(records, split, overrides = new Map()) {
    const grouped = new Map();
    for (const record of records.filter(record => record.optimization)) {
      const key = comparisonIdentity(record, overrides);
      if (!grouped.has(key)) grouped.set(key, []);
      grouped.get(key).push(record);
    }
    return [...grouped].map(([key, members]) => {
      const byApproach = new Map();
      const baselineMode = overrides.get(members[0].run.id)?.baselineMode || 'shared';
      const preferredBaseline = overrides.get(members[0].run.id)?.baseline;
      const preferredBaselineRecord = preferredBaseline
        ? members.find(record => record.run.id === preferredBaseline)
        : null;
      let baseline = baselineEvidence(preferredBaselineRecord, split);
      const baselineLocked = Boolean(preferredBaselineRecord);
      for (const record of members) {
        if (!baselineLocked || baselineMode === 'per-run') baseline = preferEvidence(baseline, baselineEvidence(record, split));
        const outcome = optimizationOutcome(record, split), kind = optimizationKind(record);
        const approachKey = JSON.stringify([kind, record.run.baseline, record.optimization.models?.smart,
          record.optimization.models?.rationalizer]);
        const prior = byApproach.get(approachKey);
        const approachBaseline = preferEvidence(prior?.baseline, baselineEvidence(record, split));
        const preferredOutcome = outcome && (!prior?.outcome || outcome.evaluation.score > prior.outcome.evaluation.score)
          ? outcome : prior?.outcome;
        if (preferredOutcome) byApproach.set(approachKey, {kind, outcome: preferredOutcome, baseline: approachBaseline});
      }
      const approaches = [...byApproach.values()].map(({kind, outcome}) => {
        const ownBaseline = baselineEvidence(outcome.record, split);
        return {kind, ...outcome, ownBaseline, baseline: ownBaseline,
          delta: ownBaseline ? (outcome.evaluation.score - ownBaseline.evaluation.score) * 100 : null};
      })
        .sort((a, b) => methodRank(a.kind) - methodRank(b.kind) || a.kind.localeCompare(b.kind));
      return {key, members, baseline, baselineMode, approaches,
        representative: preferredBaselineRecord || baseline?.record || members[0]};
    });
  }
  function measurementSeries(records, group, split) {
    const byId = new Map(records.map(record => [record.run.id, record]));
    const optimizationGroups = new Map();
    for (const id of group.optimization) {
      const record = byId.get(id);
      if (!record) continue;
      const kind = optimizationKind(record);
      const baselineFamily = record.run.baseline || null;
      const key = JSON.stringify([kind, baselineFamily, record.optimization?.models?.rationalizer]);
      if (!optimizationGroups.has(key)) optimizationGroups.set(key, {kind, baselineFamily, ids: []});
      optimizationGroups.get(key).ids.push(id);
    }
    const groups = [{role: 'baseline', kind: 'baseline-only', baselineFamily: null, ids: group.baseline},
      ...[...optimizationGroups.values()].sort((a, b) => methodRank(a.kind) - methodRank(b.kind))
        .map(value => ({role: 'optimization', ...value}))];
    return groups.map(({role, kind, baselineFamily, ids}) => {
      const seen = new Set(), points = [];
      for (const id of ids) {
        const record = byId.get(id);
        if (!record) continue;
        const metric = record.results?.splits?.[split]?.primary_metric;
        const outcome = role === 'optimization' ? optimizationOutcome(record, split) : null;
        const repeats = outcome ? record.repeat_evaluations?.[split] : null;
        const resultStats = repeats?.winner || outcome?.evaluation.attempt_statistics || outcome?.evaluation.task_repeat_statistics || null;
        const baselineEvaluation = baselineEvidence(record, split)?.evaluation;
        const baselineStats = repeats?.baseline || baselineEvaluation?.attempt_statistics || baselineEvaluation?.task_repeat_statistics || null;
        const score = role === 'baseline' ? metric?.value : resultStats?.mean ?? outcome?.evaluation.score;
        const identity = role === 'baseline' ? metric?.inputs_digest || record.artifacts?.summary_sha256 || id : record.optimization?.run_id || id;
        if (!finite(score) || seen.has(identity)) continue;
        seen.add(identity);
        const baseline = role === 'optimization' ? baselineStats?.mean ?? baselineEvidence(record, split)?.evaluation.score : null;
        points.push({id, score, baseline: finite(baseline) ? baseline : null,
          baselineFamily: role === 'optimization' ? record.run.baseline || null : null,
          observed: outcome?.observed ?? false, manual: outcome?.manual ?? false,
          resultStats, baselineStats});
      }
      return {role, kind, baselineFamily, points, min: points.length ? Math.min(...points.map(p => p.score)) : null,
        max: points.length ? Math.max(...points.map(p => p.score)) : null};
    });
  }
  function meanMeasurement(points) {
    const mean = values => values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
    const statistics = values => {
      if (values.length < 2) return null;
      const average = mean(values);
      const variance = values.reduce((sum, value) => sum + (value - average) ** 2, 0) / (values.length - 1);
      return {n: values.length, mean: average, variance, sd: Math.sqrt(variance), method: 'optimization-runs'};
    };
    const paired = points.filter(point => finite(point.baseline));
    return {score: mean(points.map(point => point.score)), baseline: mean(paired.map(point => point.baseline)),
      delta: mean(paired.map(point => (point.score - point.baseline) * 100)), n: points.length, pairs: paired.length,
      resultStats: statistics(points.map(point => point.score)), baselineStats: statistics(paired.map(point => point.baseline))};
  }
  return {median, efficiency, generations, comparableAttemptMeans, taskCells, ancestry, heatmap, runTabs, optimizationOutcome, baselineEvidence, sharedOptimizationComparisons, measurementSeries, meanMeasurement, methodRank, methodLabels};
})();
if (typeof module !== 'undefined') module.exports = dashboardAnalysis;
