// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '../..');
const analysis = require(path.join(root, 'experiments/dashboard/analysis.js'));
const results = path.join(root, 'experiments/results');
const overview = JSON.parse(fs.readFileSync(path.join(results, 'overview.json')));
const benchmarks = ['dabstep', 'tau-banking', 'gaia2'];
const methods = {'coding-agent-control': 'Codex Plain', autosaddler: 'AutoSaddler', experimenter: 'Experimenter'};
const records = benchmarks.flatMap(benchmark => fs.readdirSync(path.join(results, benchmark))
  .map(run => JSON.parse(fs.readFileSync(path.join(results, benchmark, run, 'result.json')))));
const overrides = new Map(overview.comparisons.flatMap(comparison => comparison.runs.map(run =>
  [run, {id: comparison.id, baseline: comparison.baseline, baselineMode: comparison.baseline_mode}])));
const comparisons = analysis.sharedOptimizationComparisons(records, 'test', overrides);
const output = benchmarks.map(benchmark => {
  const promoted = new Set(overview.runs.filter(run => run.promoted).map(run => run.id));
  const comparison = comparisons.find(item => item.representative.run.benchmark.split('@')[0] === benchmark
    && item.members.some(record => promoted.has(record.run.id)));
  const group = overview.measurement_groups.find(item => item.anchor === comparison.representative.run.id);
  const selection = group || {baseline: [], optimization: comparison.members.map(record => record.run.id)};
  const optimization = [...new Set([...selection.optimization, ...comparison.approaches.map(item => item.record.run.id)])];
  const series = analysis.measurementSeries(records, {...selection, optimization}, 'test')
    .filter(item => item.role === 'optimization' && item.points.length && Object.hasOwn(methods, item.kind))
    .sort((a, b) => Object.keys(methods).indexOf(a.kind) - Object.keys(methods).indexOf(b.kind))
    .map(item => ({label: methods[item.kind], ...analysis.meanMeasurement(item.points)}));
  return {benchmark, series};
});
process.stdout.write(JSON.stringify(output));
