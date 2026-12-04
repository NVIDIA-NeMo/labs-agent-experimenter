// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const assert = require('node:assert/strict');
const analysis = require('../experiments/dashboard/analysis.js');
const candidate = (id, round, score, tasks = [], parent = null) => ({id, round, parent, evaluations: {validation: {score, tasks}}});
test('DataSpace AutoSaddler publishes its own holdout result without borrowing a missing selected test', () => {
 const fs=require('node:fs'), path=require('node:path');
 const root=path.join(__dirname,'../experiments/results');
 const overview=JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/dashboard/legacy-overview.json'),'utf8'));
 const group=overview.comparisons.find(c=>c.id==='dataspace-qwen3-5-397b-a17b-autosaddler-experimenter');
 const records=fs.readdirSync(path.join(root,'dataspace'))
  .map(dir=>JSON.parse(fs.readFileSync(path.join(root,'dataspace',dir,'result.json'),'utf8')));
 const byId=new Map(records.map(record=>[record.run.id,record]));
 const autosaddler=byId.get('20261003T073842Z-eaa26f96');
 const donor=byId.get('20260913T174827Z-4f2afad7');
 assert.equal(autosaddler.run.status,'partial');
 assert.equal(autosaddler.optimization.recorded_status,'failed');
 assert.equal(autosaddler.optimization.winner,'agent-17');
 assert.equal(autosaddler.optimization.selected_evaluations.validation.score,11/17);
 assert.equal(autosaddler.optimization.selected_evaluations.test.score,10/16);
 assert.equal(autosaddler.optimization.baseline_evaluations.test.score,5/16);
 for(const split of ['train','validation','test']) {
  assert.deepEqual([...autosaddler.subbenchmark.task_ids[split]].sort(),[...donor.subbenchmark.task_ids[split]].sort());
 }
 // Mirror the loader's task-based identity for this historical protocol-hash record.
 donor.subbenchmark.id=autosaddler.subbenchmark.id;
 const overrides=new Map(group.runs.map(id=>[id,{id:group.id,baseline:group.baseline,baselineMode:group.baseline_mode}]));
 const comparisons=split=>analysis.sharedOptimizationComparisons(group.runs.map(id=>byId.get(id)),split,overrides)[0];
 const validation=comparisons('validation').approaches.find(approach=>approach.record===autosaddler);
 assert.equal(validation.baseline.evaluation.score,7/17);
 assert.equal(validation.evaluation.score,11/17);
 const holdout=comparisons('test').approaches.find(approach=>approach.record===autosaddler);
 assert.equal(holdout.baseline.evaluation.score,5/16);
 assert.equal(holdout.evaluation.score,10/16);
 assert.equal(holdout.delta,31.25);
 delete autosaddler.optimization.selected_evaluations.test;
 assert.equal(comparisons('test').approaches.some(approach=>approach.record===autosaddler),false);
});
test('DABstep uses one overview comparison without collapsing Sol and Terra results', () => {
 const fs=require('node:fs'), path=require('node:path');
 const root=path.join(__dirname,'../experiments/results');
 const overview=JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/dashboard/legacy-overview.json'),'utf8'));
 const promoted=new Set(overview.runs.filter(r=>r.promoted).map(r=>r.id));
 assert.equal(promoted.has('20260918T153856Z-83d823f9'),false);
 assert.ok(fs.readdirSync(path.join(root,'dabstep')).some(dir=>dir.includes('83d823f9')),'older run remains available on the benchmark page');
 const records=fs.readdirSync(path.join(root,'dabstep'))
  .map(dir=>JSON.parse(fs.readFileSync(path.join(root,'dabstep',dir,'result.json'),'utf8')))
  .filter(r=>r.optimization&&promoted.has(r.run.id));
 const overrides=new Map(overview.comparisons.flatMap(c=>c.runs.map(id=>[id,{id:c.id,baseline:c.baseline}])));
 const added=['20261001T085830Z-fc9b95f9','20261001T153753Z-e61ecb92'];
 const previous=new Map([...overrides].filter(([id])=>!added.includes(id)));
 for(const split of ['validation','test']) {
  const before=analysis.sharedOptimizationComparisons(records,split,previous);
  const after=analysis.sharedOptimizationComparisons(records,split,overrides);
  assert.equal(before.length,2);
  assert.equal(after.length,1);
  assert.equal(after[0].members.length,records.length);
  const values=comparisons=>comparisons.flatMap(c=>c.approaches.map(a=>({
   run:a.record.run.id,baseline:a.baseline?.evaluation.score,score:a.evaluation.score,delta:a.delta,
  }))).sort((a,b)=>a.run.localeCompare(b.run));
  assert.deepEqual(values(after),values(before));
  if(split==='validation') {
   assert.equal(after[0].approaches.length,4);
   for(const id of added) assert.ok(after[0].approaches.some(a=>a.record.run.id===id));
  }
 }
});
test('LangChain completed run shares the GAIA2 diagram and retains its own baseline', () => {
 const fs=require('node:fs'), path=require('node:path');
 const root=path.join(__dirname,'../experiments/results');
 const overview=JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/dashboard/legacy-overview.json'),'utf8'));
 const records=fs.readdirSync(path.join(root,'gaia2')).map(dir=>JSON.parse(fs.readFileSync(path.join(root,'gaia2',dir,'result.json'),'utf8')));
 const promoted=new Set(overview.runs.filter(r=>r.promoted).map(r=>r.id));
 const id='20260928T210804Z-d7b12cfa', record=records.find(r=>r.run.id===id);
 const overrides=new Map(overview.comparisons.flatMap(c=>c.runs.map(run=>[run,{id:c.id,baseline:c.baseline}])));
 const comparisons=analysis.sharedOptimizationComparisons(records.filter(r=>r.optimization&&r.subbenchmark&&promoted.has(r.run.id)),'validation',overrides);
 const comparison=comparisons.find(c=>c.members.some(r=>r.run.id===id));
 assert.equal(record.run.status,'completed');
 assert.equal(record.run.baseline,'gaia2-langchain');
 assert.equal(record.optimization.winner,'agent-18');
 assert.equal(comparison.members.some(r=>r.run.baseline==='gaia2-nooa'),true);
 assert.equal(comparison.members.some(r=>r.run.id===id),true);
 const approach=comparison.approaches.find(item=>item.record.run.id===id);
 assert.equal(approach.baseline.candidate.id,'agent-0');
 assert.equal(approach.baseline.evaluation.score,0.3853907230769231);
 assert.equal(approach.candidate.id,'agent-18');
 assert.equal(approach.evaluation.score,0.49072647692307697);
 assert.ok(Math.abs(approach.delta-10.533575384615384)<1e-12);
 const group=overview.measurement_groups.find(item=>item.anchor==='20260922T061228Z-42450b08');
 const series=analysis.measurementSeries(records,group,'validation').find(item=>item.baselineFamily==='gaia2-langchain');
 assert.deepEqual(series.points.map(point=>point.id),[id]);
 assert.equal(series.points[0].baselineFamily,'gaia2-langchain');
});
test('GAIA2 overview keeps only the newer NOOA Experimenter run and preserves historical data', () => {
 const fs=require('node:fs'), path=require('node:path');
 const root=path.join(__dirname,'../experiments/results');
 const overview=JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/dashboard/legacy-overview.json'),'utf8'));
 const records=fs.readdirSync(path.join(root,'gaia2')).map(dir=>JSON.parse(fs.readFileSync(path.join(root,'gaia2',dir,'result.json'),'utf8')));
 const promoted=new Set(overview.runs.filter(r=>r.promoted).map(r=>r.id));
 const completed='20261001T083213Z-6c44aece', previous='20260920T200704Z-89c755c4', anchor='20260922T061228Z-42450b08';
 assert.ok(records.some(r=>r.run.id===previous));
 assert.equal(promoted.has(previous),false);
 const overrides=new Map(overview.comparisons.flatMap(c=>c.runs.map(id=>[id,{id:c.id,baseline:c.baseline}])));
 for(const split of ['validation','test']) {
  const comparisons=analysis.sharedOptimizationComparisons(records.filter(r=>r.optimization&&r.subbenchmark&&promoted.has(r.run.id)),split,overrides);
  const matching=comparisons.filter(c=>c.members.some(r=>r.run.id===completed||r.run.id===anchor));
  assert.equal(matching.length,1);
  assert.equal(matching[0].representative.run.id,anchor);
  const group=overview.measurement_groups.find(g=>g.anchor===matching[0].representative.run.id);
  assert.equal(matching[0].approaches.some(a=>a.record.run.id===previous),false);
  const series=analysis.measurementSeries(records,group,split).find(s=>s.kind==='experimenter'&&s.baselineFamily==='gaia2-nooa');
  assert.deepEqual(series.points.map(p=>p.id),[completed]);
  assert.equal(series.points[0].manual,false);
  assert.equal(series.points[0].observed,false);
 }
});
test('manual holdout selection preserves partial status and never selects by test score', () => {
 const chosen=candidate('chosen',1,.5), other=candidate('other',2,.4);
 chosen.evaluations.test={score:.3,tasks:[]};
 other.evaluations.test={score:.9,tasks:[]};
 const record={run:{id:'partial',benchmark:'gaia2',status:'partial'},source:{},subbenchmark:{id:'split'},
  optimization:{baseline:'base',winner:null,candidates:[candidate('base',0,.2),chosen,other]}};
 assert.equal(analysis.sharedOptimizationComparisons([record],'test')[0].approaches.length,0);
 record.optimization.holdout_selection={candidate:'chosen',basis:'validation',reason:'Selected before holdout'};
 const result=analysis.sharedOptimizationComparisons([record],'test')[0].approaches[0];
 assert.equal(result.candidate.id,'chosen');
 assert.equal(result.evaluation.score,.3);
 assert.equal(result.manual,true);
 assert.equal(result.observed,true);
 assert.equal(record.optimization.winner,null);
 assert.equal(record.run.status,'partial');
 record.optimization.holdout_selection.basis='test';
 assert.equal(analysis.sharedOptimizationComparisons([record],'test')[0].approaches.length,0);
});
test('compact task coverage preserves comparison baseline selection', () => {
 const records=['older','newer'].map((id,index)=>({
  run:{id,benchmark:'gaia2',model:'model',status:'completed',recorded_at:`2026-09-${20+index}`},
  source:{baseline_commit:'same',registry_commit:'same'},subbenchmark:{id:'split'},
  optimization:{baseline:'base',winner:'winner',candidates:[
   candidate('base',0,.2+index*.1,[{reward:1,outcome:'successful'},{reward:index?null:0,outcome:index?'missing':'failed'}]),
   candidate('winner',1,.5),
  ]},
 }));
 const compact=structuredClone(records);
 for(const record of compact)for(const candidate of record.optimization.candidates){
  const evaluation=candidate.evaluations.validation;
  evaluation.task_coverage={total:evaluation.tasks.length,scored:evaluation.tasks.filter(task=>typeof task.reward==='number'&&!['errored','missing'].includes(task.outcome)).length};
  delete evaluation.tasks;
 }
 const fullResult=analysis.sharedOptimizationComparisons(records,'validation')[0];
 const compactResult=analysis.sharedOptimizationComparisons(compact,'validation')[0];
 assert.equal(fullResult.baseline.record.run.id,'older');
 assert.equal(compactResult.baseline.record.run.id,fullResult.baseline.record.run.id);
 assert.equal(compactResult.approaches[0].delta,fullResult.approaches[0].delta);
});
test('measurement ranges deduplicate reused baselines and exclude missing split evidence', () => {
 const baseline = (id, value, digest) => ({run:{id}, results:{splits:{validation:{primary_metric:{value,inputs_digest:digest}}}}});
 const optimization = (id, score) => ({run:{id}, optimization:{run_id:id,baseline:'base',winner:'winner',candidates:[candidate('base',0,.2),candidate('winner',1,score)]}});
 const records = [baseline('a',.2,'same'),baseline('copy',.2,'same'),baseline('b',.3,'other'),optimization('x',.4),optimization('y',.5)];
 const group = {baseline:['a','copy','b'],optimization:['x','y']};
 const series = analysis.measurementSeries(records,group,'validation');
 assert.deepEqual(series.map(s=>[s.points.length,s.min,s.max]),[[2,.2,.3],[2,.4,.5]]);
 assert.deepEqual(series[1].points.map(p=>p.baseline),[.2,.2]);
 assert.deepEqual(series[1].points.map(p=>p.baselineFamily),[null,null]);
 assert.deepEqual(analysis.measurementSeries(records,group,'test').map(s=>[s.points.length,s.min,s.max]),[[0,null,null],[0,null,null]]);
});
test('method averages weight runs equally and compute improvement against each paired baseline', () => {
 const points=[{score:.3,baseline:.1},{score:.7,baseline:.5},{score:.2,baseline:.5}];
 const original=JSON.stringify(points),mean=analysis.meanMeasurement(points);
 assert.ok(Math.abs(mean.score-.4)<1e-12);
 assert.ok(Math.abs(mean.baseline-1.1/3)<1e-12);
 assert.ok(Math.abs(mean.delta-10/3)<1e-12);
 assert.equal(mean.n,3);assert.equal(mean.pairs,3);
 assert.ok(Math.abs(mean.resultStats.variance-.07)<1e-12);
 assert.ok(Math.abs(mean.resultStats.sd-Math.sqrt(.07))<1e-12);
 assert.ok(Math.abs(mean.baselineStats.variance-4/75)<1e-12);
 assert.equal(mean.resultStats.method,'optimization-runs');
 assert.equal(mean.resultStats.n,3);assert.equal(mean.baselineStats.n,3);
 const shared=analysis.meanMeasurement(points.map(point=>({...point,baseline:.2})));
 assert.ok(shared.baselineStats.sd<1e-12);
 assert.equal(JSON.stringify(points),original);
 assert.deepEqual(analysis.meanMeasurement([{score:0,baseline:0}]),{score:0,baseline:0,delta:0,n:1,pairs:1,resultStats:null,baselineStats:null});
 assert.deepEqual(analysis.meanMeasurement([]),{score:null,baseline:null,delta:null,n:0,pairs:0,resultStats:null,baselineStats:null});
 const missing=analysis.meanMeasurement([{score:.4,baseline:.2},{score:.8,baseline:null}]);
 assert.ok(Math.abs(missing.score-.6)<1e-12);
 assert.equal(missing.baseline,.2);assert.equal(missing.delta,20);assert.equal(missing.pairs,1);
 assert.equal(missing.baselineStats,null);
 assert.ok(Math.abs(missing.resultStats.variance-.08)<1e-12);
 assert.deepEqual(analysis.meanMeasurement([{score:.4,baseline:null}]),{score:.4,baseline:null,delta:null,n:1,pairs:0,resultStats:null,baselineStats:null});
});
test('measurement ranges keep distinct optimization approaches separate', () => {
 const run = (id, kind, score) => ({run:{id},optimization:{kind,run_id:id,baseline:'base',winner:'winner',candidates:[candidate('base',0,.2),candidate('winner',1,score)]}});
 const records = [run('codex-1','coding-agent-control',.3),run('codex-2','coding-agent-control',.4),run('experimenter','experimenter',.5),run('autosaddler','autosaddler',.6)];
 const group = {baseline:[],optimization:records.map(r=>r.run.id)};
 const series = analysis.measurementSeries(records,group,'validation');
 assert.deepEqual(series.map(s=>[s.kind,s.points.length,s.min,s.max]),[
  ['baseline-only',0,null,null],['coding-agent-control',2,.3,.4],['experimenter',1,.5,.5],['autosaddler',1,.6,.6],
 ]);
 assert.equal(analysis.measurementSeries(records,group,'test').every(s=>s.points.length===0),true);
});
test('evolutionary runs share the historical Experimenter approach', () => {
 const run = (id, kind) => ({run:{id,benchmark:'demo@1',model:'model',baseline:'shared'},subbenchmark:{id:'suite'},source:{},optimization:{kind,run_id:id,baseline:'base',winner:'winner',candidates:[candidate('base',0,.2),candidate('winner',1,.4)]}});
 const records = [run('old','experimenter'),run('new','evolutionary')];
 const group = {baseline:[],optimization:records.map(record=>record.run.id)};
 const series = analysis.measurementSeries(records,group,'validation');
 assert.deepEqual(series.map(item=>[item.kind,item.points.length]),[['baseline-only',0],['experimenter',2]]);
 assert.deepEqual(analysis.sharedOptimizationComparisons(records,'validation')[0].approaches.map(item=>item.kind),['experimenter']);
});
test('measurement points attach their own baseline without borrowing another run or split', () => {
 const run = (id, baseline) => ({run:{id},optimization:{kind:'coding-agent-control',baseline:'base',winner:'winner',candidates:[candidate('base',0,baseline),candidate('winner',1,.4)]}});
 const records=[run('a',0),run('b',.3),run('c',null)];
 const series=analysis.measurementSeries(records,{baseline:[],optimization:['a','b','c']},'validation');
 assert.deepEqual(series[1].points.map(p=>p.baseline),[0,.3,null]);
 assert.equal(analysis.measurementSeries(records,{baseline:[],optimization:['a','b','c']},'test')[1].points.length,0);
});
test('verified repeat means affect only their own plot and leave submitted aggregates intact',()=>{
 const record={run:{id:'repeat'},optimization:{kind:'experimenter',baseline:'base',winner:'winner',candidates:[candidate('base',0,.2),candidate('winner',1,.8)]},
  repeat_evaluations:{validation:{baseline:{n:3,mean:.3,variance:.01,sd:.1},winner:{n:3,mean:.7,variance:.0025,sd:.05}}}};
 const original=JSON.stringify(record),group={baseline:[],optimization:['repeat']};
 const point=analysis.measurementSeries([record],group,'validation')[1].points[0];
 assert.equal(point.score,.7);assert.equal(point.baseline,.3);
 assert.equal(point.resultStats.n,3);assert.equal(point.baselineStats.n,3);
 assert.equal(analysis.optimizationOutcome(record,'validation').evaluation.score,.8);
 assert.equal(analysis.baselineEvidence(record,'validation').evaluation.score,.2);
 assert.equal(analysis.measurementSeries([record],group,'test')[1].points.length,0);
 assert.equal(JSON.stringify(record),original);
 record.optimization.candidates[1].evaluations.validation.score=null;
 assert.equal(analysis.measurementSeries([record],group,'validation')[1].points.length,0);
});
test('duration includes timed errors, excludes missing times, and preserves zero scores', () => {
 const result = analysis.efficiency(candidate('a', 0, 0, [{reward: 0, seconds: 2}, {outcome: 'errored', seconds: 8}, {reward: 1, seconds: null}]), 'validation');
 assert.deepEqual(result, {id: 'a', score: 0, median: 5, timed: 2, recorded: 3, scored: 2, errors: 1});
 assert.equal(analysis.efficiency(candidate('b', 0, null), 'test').median, null);
});
test('generations preserve gaps, negative scores, missing scores and improvements', () => {
 const rows = analysis.generations([candidate('a', 0, null), candidate('b', 2, -.2), candidate('c', 3, -.1), candidate('d', 6, null), candidate('e', 7, -.3)]);
 assert.deepEqual(rows.map(r => r.round), [0, 2, 3, 6, 7]);
 assert.deepEqual(rows.map(r => r.best), [null, -.2, -.1, -.1, -.1]);
 assert.deepEqual(rows.map(r => r.gain), [null, null, .1, null, 0]);
});
test('attempt means require complete repeated evaluations over identical tasks', () => {
 const complete = [
  {id: 'x', attempt: 0, reward: 0}, {id: 'y', attempt: 0, reward: 1},
  {id: 'x', attempt: 1, reward: 1}, {id: 'y', attempt: 1, reward: 1},
 ];
 assert.deepEqual(analysis.comparableAttemptMeans(complete), [.5, 1]);
 assert.deepEqual(analysis.comparableAttemptMeans(complete.slice(0, 2)), []);
 assert.deepEqual(analysis.comparableAttemptMeans([{id: 'x', reward: 1}]), []);
 assert.equal(analysis.comparableAttemptMeans(complete.slice(0, 3)), null);
 assert.equal(analysis.comparableAttemptMeans([...complete.slice(0, 3), {id: 'z', attempt: 1, reward: 1}]), null);
 assert.equal(analysis.comparableAttemptMeans([...complete.slice(0, 3), {id: 'y', attempt: 1, outcome: 'errored'}]), null);
});
test('heatmap averages repeats and separates errors, missing tasks, and parent regressions', () => {
 const base = candidate('base', 0, .5, [{id: 'x', reward: 1}, {id: 'z', reward: 0}]);
 const child = candidate('child', 1, .3, [{id: 'x', reward: 0}, {id: 'x', reward: 1}, {id: 'x', reward: 0, outcome: 'errored'}, {id: 'y', outcome: 'errored'}], 'base');
 const map = analysis.heatmap([base, child], 'validation', ['x', 'y', 'z', 'absent']);
 assert.equal(map.cells.get('child').get('x').reward, .5);
 assert.equal(map.cells.get('child').get('x').mixed, true);
 assert.equal(map.cells.get('child').get('y').reward, null);
 assert.equal(map.rows.find(r => r.id === 'x').regressed, true);
 assert.equal(map.rows.find(r => r.id === 'z').neverRewarded, true);
 assert.equal(map.rows.find(r => r.id === 'absent').neverRewarded, false);
 assert.equal(map.rows.find(r => r.id === 'absent').incomplete, true);
 assert.equal(map.rows.find(r => r.id === 'y').spread, null);
});
test('ancestry tolerates missing parents and cycles', () => {
 const a = candidate('a', 0, 0, [], 'b'), b = candidate('b', 1, 1, [], 'a');
 assert.deepEqual(analysis.ancestry([a,b], 'b').map(c => c.id), ['a','b']);
 assert.deepEqual(analysis.ancestry([b], 'b').map(c => c.id), ['b']);
});
test('run tabs distinguish baseline evidence from optimization analysis', () => {
 assert.deepEqual(analysis.runTabs({results: {}}), {historyLabel: 'Baseline evaluation', visible: ['history','usage']});
 assert.deepEqual(analysis.runTabs({results: {trace_analysis: {status: 'completed'}}}), {historyLabel: 'Baseline evaluation', visible: ['history', 'trace','usage']});
 assert.deepEqual(analysis.runTabs({optimization: {}, results: {}}), {
  historyLabel: 'Optimization history',
  visible: ['history', 'efficiency', 'budget', 'heatmap', 'candidates', 'lineage', 'trace','usage'],
 });
});
test('overview combines optimization approaches around one complete baseline', () => {
 const record = (id, kind, status, baselineScore, resultScore, winner = null, baselineCommit = 'baseline-sha') => ({
  run: {id, benchmark: 'gaia2', baseline: 'gaia2-nooa', model: 'deepseek', status, recorded_at: id},
  source: {baseline_commit: baselineCommit, registry_commit: 'registry-sha'},
  subbenchmark: {id: 'shared-tasks', protocol: {benchmark: {id: 'gaia2', version: '1.0'}, metric: 'mean_reward'}},
  optimization: {kind, baseline: 'agent-0', winner, models: {verifier: 'judge'}, candidates: [
   candidate('agent-0', 0, baselineScore),
   candidate('agent-1', 1, resultScore),
  ]},
 });
 const experimenter = record('2026-09-11', 'experimenter', 'partial', .218, .687);
 experimenter.optimization.candidates[0].evaluations.validation.tasks = [{reward: 0}, {reward: 1}];
 const codex = record('2026-09-16', 'coding-agent-control', 'completed', .271, .332, 'agent-1');
 Object.assign(codex.optimization.candidates[0].evaluations.validation, {expected_trials: 30, observed_trials: 30});

 const comparisons = analysis.sharedOptimizationComparisons([experimenter, codex], 'validation');

 assert.equal(comparisons.length, 1);
 assert.equal(comparisons[0].baseline.record.run.id, '2026-09-16');
 assert.equal(comparisons[0].baseline.evaluation.score, .271);
 assert.deepEqual(comparisons[0].approaches.map(result => [result.kind, result.evaluation.score, result.observed]), [
  ['coding-agent-control', .332, false],
  ['experimenter', .687, true],
 ]);
 assert.ok(Math.abs(comparisons[0].approaches[0].delta - 6.1) < 1e-9);
 assert.ok(Math.abs(comparisons[0].approaches[1].delta - 46.9) < 1e-9);
 assert.equal(analysis.sharedOptimizationComparisons([experimenter, codex], 'test')[0].approaches.length, 0);
 assert.equal(analysis.sharedOptimizationComparisons([
  experimenter,
  record('2026-09-17', 'coding-agent-control', 'completed', .3, .4, 'agent-1', 'different-baseline'),
 ], 'validation').length, 2);
 const differentJudge = record('2026-09-18', 'coding-agent-control', 'completed', .3, .4, 'agent-1');
 differentJudge.optimization.models.verifier = 'different-judge';
 assert.equal(analysis.sharedOptimizationComparisons([experimenter, differentJudge], 'validation').length, 2);
});
test('overview comparison overrides can select a shared baseline across run revisions', () => {
 const record = (id, kind, model, baselineCommit, baselineScore, resultScore) => ({
  run: {id, benchmark: 'tau2-bench', baseline: 'tau2-nooa', model, status: 'completed', recorded_at: id},
  source: {baseline_commit: baselineCommit, registry_commit: baselineCommit},
  subbenchmark: {id: 'shared-tasks', protocol: {benchmark: {id: 'tau2-bench'}, metric: 'mean_reward'}},
  optimization: {kind, baseline: 'agent-0', winner: 'agent-1', candidates: [
   candidate('agent-0', 0, baselineScore), candidate('agent-1', 1, resultScore),
  ]},
 });
 const experimenter = record('local', 'experimenter', 'local-model', 'local-sha', .28, .40);
 const codex = record('hosted', 'coding-agent-control', 'hosted-model', 'hosted-sha', .25, .18);
 const autosaddler = record('autosaddler', 'autosaddler', 'hosted-model', 'new-sha', .18, .18);
 autosaddler.optimization.winner = 'agent-0';
 const overrides = new Map([
  ['local', {id: 'initial-demo', baseline: 'local'}],
  ['hosted', {id: 'initial-demo', baseline: 'local'}],
  ['autosaddler', {id: 'initial-demo', baseline: 'local'}],
 ]);

 const comparisons = analysis.sharedOptimizationComparisons([experimenter, codex, autosaddler], 'validation', overrides);

 assert.equal(comparisons.length, 1);
 assert.equal(comparisons[0].baseline.record.run.id, 'local');
 assert.equal(comparisons[0].baseline.evaluation.score, .28);
 assert.deepEqual(comparisons[0].approaches.map(result => result.kind), ['coding-agent-control', 'experimenter', 'autosaddler']);
 assert.equal(comparisons[0].approaches[2].candidate.id, 'agent-0');
 assert.equal(comparisons[0].approaches[2].delta, 0);
 assert.equal(analysis.sharedOptimizationComparisons([codex], 'validation', overrides)[0].baseline.record.run.id, 'hosted');

 experimenter.optimization.candidates[1].evaluations.test = {score: .4, tasks: []};
 codex.optimization.candidates[0].evaluations.test = {score: .25, tasks: []};
 codex.optimization.candidates[1].evaluations.test = {score: .18, tasks: []};
 autosaddler.optimization.candidates[0].evaluations.test = {score: .35, tasks: []};
 const testComparison = analysis.sharedOptimizationComparisons([experimenter, codex, autosaddler], 'test', overrides)[0];

 assert.equal(testComparison.baseline, null);
 assert.equal(testComparison.representative.run.id, 'local');
 assert.deepEqual(testComparison.approaches.map(result => [result.kind, result.delta]), [
  ['coding-agent-control', (.18-.25)*100],
  ['experimenter', null],
  ['autosaddler', 0],
 ]);
});
test('per-run comparison keeps the selected outcome baseline and never borrows missing split evidence', () => {
 const record = (id, kind, before, after) => ({
  run: {id, benchmark: 'tau2-bench', baseline: 'tau2-nooa', model: 'model', status: 'completed'},
  source: {baseline_commit: id, registry_commit: id}, subbenchmark: {id: 'tasks'},
  optimization: {kind, baseline: 'agent-0', winner: 'agent-1', candidates: [
   candidate('agent-0', 0, before), candidate('agent-1', 1, after),
  ]},
 });
 const older = record('older', 'experimenter', .1, .3);
 const selected = record('selected', 'experimenter', .2, .4);
 const control = record('control', 'coding-agent-control', .25, .35);
 const overrides = new Map([older, selected, control].map(record => [record.run.id,
  {id: 'group', baseline: 'control', baselineMode: 'per-run'}]));
 const comparison = analysis.sharedOptimizationComparisons([older, selected, control], 'validation', overrides)[0];
 const approach = comparison.approaches.find(approach => approach.kind === 'experimenter');
 assert.equal(approach.record, selected);
 assert.equal(approach.baseline.record, selected);
 assert.equal(approach.delta, 20);
 delete selected.optimization.candidates[0].evaluations.validation;
 const missing = analysis.sharedOptimizationComparisons([older, selected, control], 'validation', overrides)[0];
 const unavailable = missing.approaches.find(approach => approach.kind === 'experimenter');
 assert.equal(unavailable.baseline, null);
 assert.equal(unavailable.delta, null);
 assert.equal(missing.approaches.find(approach => approach.kind === 'coding-agent-control').baseline.record, control);
});

test('overview tolerates a newer record without evidence for the selected split', () => {
 const complete = {
  run: {id: 'old', benchmark: 'gaia2', baseline: 'gaia2-nooa', model: 'model', status: 'completed', recorded_at: '2026-09-16'},
  source: {baseline_commit: 'baseline', registry_commit: 'registry'},
  subbenchmark: {id: 'tasks', protocol: {benchmark: {id: 'gaia2'}, metric: 'mean_reward'}},
  optimization: {kind: 'coding-agent-control', baseline: 'agent-0', winner: 'agent-1', candidates: [
   candidate('agent-0', 0, .2), candidate('agent-1', 1, .3),
  ]},
 };
 const incomplete = JSON.parse(JSON.stringify(complete));
 incomplete.run.id = 'new';
 incomplete.run.recorded_at = '2026-09-17';
 incomplete.optimization.candidates.forEach(entry => { entry.evaluations = {}; });

 const comparison = analysis.sharedOptimizationComparisons([complete, incomplete], 'validation')[0];

 assert.equal(comparison.baseline.record.run.id, 'old');
 assert.equal(comparison.approaches.length, 1);
});
test('a retained baseline has independent baseline and selected test evidence', () => {
 const record = {run:{id:'repeat',benchmark:'tau2-bench'},source:{},subbenchmark:{id:'split'},optimization:{
  baseline:'base',winner:'base',kind:'autosaddler',candidates:[candidate('base',0,.18)],
  baseline_evaluations:{test:{score:6/28,tasks:[]}},selected_evaluations:{test:{score:10/28,tasks:[]}},
 }};
 const comparison=analysis.sharedOptimizationComparisons([record],'test')[0];
 assert.equal(comparison.baseline.evaluation.score,6/28);
 assert.equal(comparison.approaches[0].evaluation.score,10/28);
 assert.equal(comparison.approaches[0].candidate.id,'base');
 const point=analysis.measurementSeries([record],{baseline:[],optimization:['repeat']},'test')[1].points[0];
 assert.equal(point.baseline,6/28);
 assert.equal(point.score,10/28);
 record.optimization.selected_evaluations={};
 assert.equal(analysis.optimizationOutcome(record,'test'),null);
});
test('best observed includes a stronger baseline consistently', () => {
 const record={optimization:{baseline:'base',winner:null,candidates:[candidate('base',0,.3),candidate('worse',1,.1)]}};
 assert.equal(analysis.optimizationOutcome(record,'validation').candidate.id,'base');
 assert.equal(analysis.optimizationOutcome(record,'test'),null);
});
test('effective reasoning and Tau simulator conditions separate default comparison groups', () => {
 const original={run:{id:'one',benchmark:'tau2-bench',model:'model'},source:{},subbenchmark:{id:'split'},
  optimization:{baseline:'base',winner:'base',candidates:[candidate('base',0,.3)]},experiment:{resolved_config:{environment:{}}}};
 for(const key of ['AUT_REASONING_EFFORT','TAU2_USER_MODEL','TAU2_NL_ASSERTIONS_MODEL']){
  const changed=structuredClone(original);changed.run.id='two';changed.experiment.resolved_config.environment[key]='different';
  assert.equal(analysis.sharedOptimizationComparisons([original,changed],'validation').length,2);
 }
});
