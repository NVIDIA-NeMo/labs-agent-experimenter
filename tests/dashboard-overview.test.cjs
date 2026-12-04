// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const analysis = require('../experiments/dashboard/analysis.js');
const script = fs.readFileSync(require.resolve('../experiments/dashboard/dashboard.js'), 'utf8');
const graphSource = script.slice(script.indexOf('function approachMarker('), script.indexOf('function renderProgress('));
const performanceSource = script.slice(script.indexOf('function performance('), script.indexOf('function attemptVariation('));
const normalizationSource = script.slice(script.indexOf('const normalizedEvaluation='), script.indexOf('const family='));
test('run navigation scrolls loaded details into view but ignores stale or failed selections',()=>{
 const source=script.slice(script.indexOf('function revealRunDetails('),script.indexOf('async function navigate('));
 let frame;const scrolls=[];
 const context=vm.createContext({navigationTicket:1,activeRecord:{run:{id:'selected'}},requestAnimationFrame:callback=>{frame=callback;},$:id=>{assert.equal(id,'run-details');return {scrollIntoView:options=>scrolls.push(options)};}});
 vm.runInContext(source,context);
 context.revealRunDetails('selected',1);assert.equal(scrolls.length,0);frame();
 assert.equal(scrolls.length,1);assert.equal(scrolls[0].block,'start');
 context.revealRunDetails('selected',1);context.navigationTicket=2;frame();
 context.revealRunDetails('other',2);frame();
 context.activeRecord=null;context.revealRunDetails('selected',2);frame();
 assert.equal(scrolls.length,1);
});
test('overview uses curated benchmark order with newest-first ties and unknown benchmarks last', () => {
 const source=script.slice(script.indexOf('function submissionDate('),script.indexOf('function approachMarker('));
 const context={family:record=>record.run.benchmark};
 vm.createContext(context);
 vm.runInContext(source,context);
 const comparison=(benchmark,date='2026-10-01')=>{
  const record={run:{id:benchmark+date,benchmark,recorded_at:date}};
  return {representative:record,members:[record]};
 };
 const comparisons=['dataspace','terminal-bench-ii','tau2-bench','digbench','gaia2','dabstep','future-benchmark'].map(id=>comparison(id));
 comparisons.push(comparison('gaia2','2026-10-02'));
 comparisons.sort(context.overviewComparisonOrder);
 assert.deepEqual(comparisons.map(c=>c.representative.run.benchmark),['dabstep','gaia2','gaia2','digbench','tau2-bench','terminal-bench-ii','dataspace','future-benchmark']);
 assert.equal(comparisons[1].representative.run.recorded_at,'2026-10-02');
 // Latest baseline evaluations use the same benchmark order, keeping newest-first ties.
 const group=(benchmark,id)=>[{run:{id,benchmark}}];
 const groups=[group('tau-banking','t'),group('gaia2','g-new'),group('future-benchmark','f'),group('dabstep','d'),group('gaia2','g-old'),group('digbench','dig')];
 assert.deepEqual(Array.from(context.overviewBaselineGroupOrder(groups),g=>g[0].run.id),['d','g-new','g-old','dig','t','f']);
});
const record = (id, kind, baseline, score, winner = 'result') => ({run:{id},optimization:{kind,baseline:'base',winner,candidates:[
 {id:'base',evaluations:{validation:{score:baseline}}}, {id:'result',evaluations:{validation:{score}}},
]}});
test('live overview averages Tau runs while preserving individual baseline pairs in Details', () => {
 const path=require('node:path'),root=path.join(__dirname,'../experiments/results');
 const overview=JSON.parse(fs.readFileSync(path.join(root,'overview.json')));
 const records=fs.readdirSync(path.join(root,'tau-banking')).map(name=>JSON.parse(fs.readFileSync(path.join(root,'tau-banking',name,'result.json'))));
 const promoted=new Set(overview.runs.filter(entry=>entry.promoted).map(entry=>entry.id));
 const selected=records.filter(record=>record.optimization&&promoted.has(record.run.id));
 const expected=['20261030T091808Z-d325ad76','20261103T105217Z-5a092706','20261110T184413Z-359bb860','20261118T130341Z-509ccf0a'];
 assert.deepEqual(selected.map(record=>record.run.id).sort(),expected);
 for(const record of selected)assert.ok(overview.subbenchmarks.some(entry=>entry.promoted&&entry.benchmark===record.run.benchmark&&entry.id===record.subbenchmark.id));
 const overrides=new Map(overview.comparisons.flatMap(group=>group.runs.map(id=>[id,{id:group.id,baseline:group.baseline,baselineMode:group.baseline_mode}])));
 for(const split of ['test','validation']){
  const comparisons=analysis.sharedOptimizationComparisons(selected,split,overrides);
  assert.equal(comparisons.length,1);
  assert.equal(comparisons[0].baselineMode,'per-run');
  const context=vm.createContext({records,overviewConfig:overview,dashboardAnalysis:analysis,scoreSplit:()=>split,esc:String,pct:value=>(value*100).toFixed(2)+'%'});
  vm.runInContext(performanceSource,context);vm.runInContext(graphSource,context);
  const plot=context.overviewGraph(comparisons[0],value=>value*100);
  const points=plot.series.flatMap(series=>series.points);
  assert.deepEqual(Array.from(points,point=>point.id).sort(),expected);
  assert.equal(plot.series.find(series=>series.kind==='autosaddler').points.length,3);
  assert.equal(plot.series.find(series=>series.kind==='experimenter').points.length,1);
  for(const point of points){
   const record=records.find(record=>record.run.id===point.id);
   const baseline=analysis.baselineEvidence(record,split).evaluation;
   assert.equal(point.baseline,baseline.attempt_statistics?.mean??baseline.task_repeat_statistics?.mean??baseline.score);
   assert.ok(plot.marks.includes(`href="#run=${point.id}"`));
  }
  assert.equal((plot.marks.match(/attached-baseline/g)||[]).length,4);
  const labels=context.compactOverviewLabels(plot);
  assert.match(labels,/AutoSaddler · NOOA · n=3/);
  assert.match(labels,/Experimenter · NOOA · n=1/);
  if(split==='test'){
   assert.match(labels,/23\.81% → 28\.97%/);
   assert.match(labels,/\+5\.16 pp/);
  }
  const compact=context.overviewGraph(comparisons[0],value=>value*100,{...context.overviewMeasurements(comparisons[0]),compact:true});
  assert.equal((compact.marks.match(/attached-baseline/g)||[]).length,2);
  assert.match(compact.marks,/Mean result/);
  assert.match(plot.note,/baseline differences cannot be attributed to variance alone/);
 }
});
test('Tau starting baselines retain correct task coverage, reward aggregates and reuse identity', () => {
 const path=require('node:path'),root=path.join(__dirname,'../experiments/results/tau-banking');
 const records=fs.readdirSync(root).map(name=>JSON.parse(fs.readFileSync(path.join(root,name,'result.json'))));
 const byId=new Map(records.map(record=>[record.run.id,record]));
 const ids=['20261030T091808Z-d325ad76','20261103T105217Z-5a092706','20261110T184413Z-359bb860','20261118T130341Z-509ccf0a'];
 const runs=ids.map(id=>byId.get(id)),testIds=runs[0].experiment.resolved_config.task_ids.test;
 for(const [index,record] of runs.entries()){
  const config=record.experiment.resolved_config,evaluation=analysis.baselineEvidence(record,'test').evaluation;
  assert.deepEqual(config.task_ids.test,testIds);
  for(const key of ['AUT_MODEL_NAME','AUT_REASONING_EFFORT','TAU2_USER_MODEL','TAU2_USER_REASONING_EFFORT','TAU2_NL_ASSERTIONS_MODEL']){
   assert.equal(config.environment[key],runs[0].experiment.resolved_config.environment[key]);
  }
  assert.equal(evaluation.tasks.length,84);
  for(const id of testIds)assert.equal(evaluation.tasks.filter(task=>task.id===id).length,3);
  assert.ok(evaluation.tasks.every(task=>typeof task.reward==='number'&&!['errored','missing'].includes(task.outcome)));
  const total=evaluation.tasks.reduce((sum,task)=>sum+task.reward,0);
  assert.equal(total,[21,26,17,17][index]);
  assert.equal(evaluation.score,total/84);
 }
 for(const [runId,baselineId] of [['20261103T105217Z-5a092706','20261103T105005Z-9b6a315b'],['20261110T184413Z-359bb860','20261110T164021Z-daa0cef8'],['20261118T130341Z-509ccf0a','20261110T164021Z-daa0cef8']]){
  const reused=analysis.baselineEvidence(byId.get(runId),'test').evaluation;
  const evidence=tasks=>tasks.map(({id,trial_id,reward,outcome,source_result_sha256})=>({id,trial_id,reward,outcome,source_result_sha256}));
  assert.deepEqual(evidence(reused.tasks),evidence(byId.get(baselineId).results.splits.test.tasks));
 }
 assert.equal(runs[0].experiment.resolved_config.baseline.sha256,runs[1].experiment.resolved_config.baseline.sha256);
 assert.notEqual(runs[1].experiment.resolved_config.baseline.sha256,runs[2].experiment.resolved_config.baseline.sha256);
 assert.notEqual(runs[1].experiment.resolved_config.registry.digests.local_dataset,runs[2].experiment.resolved_config.registry.digests.local_dataset);
});
test('live overview keeps Terra and Astra Rationalizer studies distinct with their own baselines', () => {
 const path=require('node:path'),root=path.join(__dirname,'../experiments/results');
 const overview=JSON.parse(fs.readFileSync(path.join(root,'overview.json')));
 const records=fs.readdirSync(path.join(root,'digbench')).map(name=>JSON.parse(fs.readFileSync(path.join(root,'digbench',name,'result.json'))));
 const promoted=new Set(overview.runs.filter(entry=>entry.promoted).map(entry=>entry.id));
 const selected=records.filter(record=>promoted.has(record.run.id));
 assert.deepEqual(selected.map(record=>record.run.id).sort(),['20261110T184148Z-47046b4a','20261110T184412Z-09a4681a','20261118T190314Z-39176354','20261125T103910Z-61a63baa']);
 const overrides=new Map(overview.comparisons.flatMap(group=>group.runs.map(id=>[id,{id:group.id,baseline:group.baseline,baselineMode:group.baseline_mode}])));
 for(const split of ['test','validation']){
  const comparisons=analysis.sharedOptimizationComparisons(selected,split,overrides);
  assert.equal(comparisons.length,1);
  const comparison=comparisons[0];
  assert.equal(comparison.baselineMode,'per-run');
  assert.equal(comparison.approaches.length,2,'same improver must not collapse different Rationalizers');
  const context=vm.createContext({records,overviewConfig:overview,dashboardAnalysis:analysis,scoreSplit:()=>split,esc:String,pct:value=>(value*100).toFixed(2)+'%',optimizationLabel:()=> 'Experimenter'});
  vm.runInContext(performanceSource,context);vm.runInContext(graphSource,context);
  const plot=context.overviewGraph(comparison,value=>value*100);
  assert.equal(plot.series.length,2);
  assert.ok(plot.series.every(series=>series.points.length===1));
  assert.equal((plot.marks.match(/attached-baseline/g)||[]).length,2);
  for(const approach of comparison.approaches){
   const point=plot.series.flatMap(series=>series.points).find(point=>point.id===approach.record.run.id);
   const baseline=analysis.baselineEvidence(approach.record,split).evaluation;
   assert.equal(point.baseline,baseline.attempt_statistics?.mean??baseline.task_repeat_statistics?.mean??baseline.score);
   assert.ok(plot.marks.includes(`href="#run=${approach.record.run.id}"`));
   assert.match(context.comparisonApproachLabel(comparison,approach),/Rationalizer/);
   if(split==='test')assert.ok(approach.delta<0);
  }
  const labels=context.compactOverviewLabels(plot);
  assert.match(labels,/Terra Rationalizer · n=1/);
  assert.match(labels,/Astra Rationalizer · n=1/);
  if(split==='test'){
   assert.match(labels,/36\.31% → 19\.96%/);
   assert.match(labels,/27\.78% → 24\.25%/);
  }
  assert.match(plot.note,/not a controlled comparison/);
 }
});
test('published Tau baseline repeats stay recorded but are excluded from overview graphs', () => {
 const path=require('node:path'),crypto=require('node:crypto');
 const results=path.join(__dirname,'../experiments/results');
 const overview=JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/dashboard/legacy-overview.json')));
 const tau=overview.comparisons.find(group=>group.id==='tau2-deepseek-v4-flash-initial');
 const group=overview.measurement_groups.find(group=>group.anchor===tau.baseline);
 const records=fs.readdirSync(path.join(results,'tau2-bench')).map(name=>JSON.parse(fs.readFileSync(path.join(results,'tau2-bench',name,'result.json'))));
 // Mirror the loader's task-based identity for historical protocol-hash records.
 for(const record of records){
  const ids=record.subbenchmark?.task_ids||record.experiment.resolved_config.task_ids;
  const taskIds=Object.fromEntries(Object.keys(ids).sort().map(split=>[split,[...ids[split]].sort()]));
  record.subbenchmark={...record.subbenchmark,id:crypto.createHash('sha256').update(JSON.stringify({task_ids:taskIds})).digest('hex'),task_ids:taskIds};
 }
 const byId=new Map(records.map(record=>[record.run.id,record]));
 const repeats=group.baseline.map(id=>byId.get(id));
 assert.equal(repeats.length,6);
 assert.equal(new Set(repeats.map(record=>record.results.splits.test.primary_metric.inputs_digest)).size,6);
 assert.deepEqual(repeats.map(record=>record.results.splits.test.passes),[8,9,9,8,8,7]);
 for(const record of repeats){
  assert.equal(record.optimization,undefined);
  assert.equal(record.run.quality_status,'complete');
  assert.deepEqual(Object.keys(record.results.splits),['test']);
  assert.ok(!overview.runs.some(entry=>entry.id===record.run.id&&entry.promoted));
  const directory=fs.readdirSync(path.join(results,'tau2-bench')).find(name=>name.endsWith(record.run.id.slice(-8)));
  const bytes=fs.readFileSync(path.join(results,'tau2-bench',directory,'verified-test.json'));
  assert.equal(crypto.createHash('sha256').update(bytes).digest('hex'),record.artifacts.additive_evidence_sha256['verified-test.json']);
  const evidence=JSON.parse(bytes);
  assert.equal(evidence.tasks.length,28);
  assert.equal(evidence.tasks.reduce((sum,task)=>sum+task.reward,0),record.results.splits.test.passes);
  assert.equal(evidence.infrastructure_errors,0);
  assert.equal(evidence.provenance.baseline_sha,byId.get('20260930T210251Z-26a540a0').source.baseline_commit);
 }
 const overrides=new Map(tau.runs.map(id=>[id,{id:tau.id,baseline:tau.baseline,baselineMode:tau.baseline_mode}]));
 const comparisons=analysis.sharedOptimizationComparisons(tau.runs.map(id=>byId.get(id)),'test',overrides);
 assert.equal(comparisons.length,1);
 const context=vm.createContext({records,overviewConfig:overview,dashboardAnalysis:analysis,scoreSplit:()=> 'test',esc:String,pct:v=>(v*100).toFixed(2)+'%'});
 vm.runInContext(performanceSource,context);vm.runInContext(graphSource,context);
 const plot=context.overviewGraph(comparisons[0],v=>v*100);
 assert.equal(plot.approachCount,3,'all historical approaches remain visible');
 assert.doesNotMatch(plot.marks,/independent-baseline/);
 assert.equal((plot.marks.match(/attached-baseline/g)||[]).length,3);
 assert.equal((plot.marks.match(/progress-connector /g)||[]).length,3,'repeats have no optimization connectors');
 assert.doesNotMatch(plot.description,/Baseline · n=6/);
 const baselineCards=context.overviewScoreCards({...plot,series:plot.series.filter(series=>series.role==='baseline')},comparisons[0]);
 assert.equal(baselineCards,'');
 assert.equal(analysis.measurementSeries(records,group,'test').find(series=>series.role==='baseline').points.length,6,'underlying baseline evidence remains available');
 assert.equal(analysis.measurementSeries(records,group,'validation').find(series=>series.role==='baseline').points.length,0);
 assert.equal(analysis.measurementSeries(records,group,'train').find(series=>series.role==='baseline').points.length,0);
});
test('model labels accept current connection objects and historical provider references',()=>{
 const source=script.slice(script.indexOf('const modelName='),script.indexOf('const optimizationKind='));
 const context=vm.createContext({esc:String});
 vm.runInContext(source,context);
 context.value={model:'openai/openai/gpt-5.6-terra',reasoning_effort:'medium',api_key_env:'MODEL_KEY'};
 assert.equal(vm.runInContext('modelLabel(value)',context),'gpt-5.6-terra');
 assert.match(vm.runInContext('modelCell(value)',context),/title="openai\/openai\/gpt-5.6-terra"/);
 assert.doesNotMatch(vm.runInContext('modelCell(value)',context),/object Object|MODEL_KEY/);
 context.value='default/openai-openai-gpt-5-6-terra';
 assert.equal(vm.runInContext('modelLabel(value)',context),'openai-openai-gpt-5-6-terra');
 context.value=null;
 assert.equal(vm.runInContext('modelLabel(value)',context),'Model not recorded');
});
test('evolutionary kind retains the Experimenter dashboard label', () => {
 const source=script.slice(script.indexOf('const optimizationKind='),script.indexOf('const scoreSplit='));
 const context=vm.createContext({});
 vm.runInContext(source+'; globalThis.label=optimizationLabel({optimization:{kind:"evolutionary"}});',context);
 assert.equal(context.label,'Experimenter');
});
function graph(records, overviewConfig = {}, split = 'validation') {
 const context = vm.createContext({records,overviewConfig,dashboardAnalysis:analysis,scoreSplit:()=>split,esc:String,pct:v=>(v*100).toFixed(2)+'%'});
 vm.runInContext(performanceSource,context);
 vm.runInContext(graphSource,context);
 return context.overviewGraph({representative:records[0],approaches:records.map(record=>({record}))},v=>v*100);
}
test('optimization per-task repeats show estimated variation without inventing full-run attempts',()=>{
 const r=record('task-repeats','experimenter',.25,1/3);
 r.optimization.candidates[0].evaluations.validation.task_repeat_statistics={n:3,mean:.25,variance:.0025,sd:.05,method:'independent-task-repeats'};
 r.optimization.candidates[1].evaluations.validation.task_repeat_statistics={n:3,mean:1/3,variance:.0036,sd:.06,method:'independent-task-repeats'};
 const result=graph([r]);
 assert.equal((result.marks.match(/class="attempt-range /g)||[]).length,2);
 assert.match(result.marks,/estimated repeat SD · 3 repeats\/task/);
 assert.match(result.marks,/assumes independent task repeats; not a confidence interval/);
 assert.equal(result.series[0].points[0].score,1/3);
 assert.equal(result.series[0].points[0].baseline,.25);
 const context=vm.createContext({records:[r],dashboardAnalysis:analysis,scoreSplit:()=> 'validation',esc:String,pct:v=>(v*100).toFixed(2)+'%'});
 vm.runInContext(graphSource,context);
 assert.match(context.compactOverviewLabels(result),/Task-repeat means · bars ±1 estimated SD/);
 assert.doesNotMatch(context.compactOverviewLabels(result),/sample SD/);
});
test('attempt bars show pale capped intervals around a single mean for baseline and result',()=>{
 const r=record('repeats','experimenter',.2,.8);
 r.optimization.candidates[0].evaluations.validation.attempt_statistics={n:3,mean:.3,variance:.01,sd:.1};
 r.optimization.candidates[1].evaluations.validation.attempt_statistics={n:3,mean:.7,variance:.0025,sd:.05};
 const result=graph([r]);
 assert.equal((result.marks.match(/class="attempt-range /g)||[]).length,2);
 assert.match(result.marks,/attempt-range baseline-marker/);
 assert.match(result.marks,/attempt-range experimenter-marker/);
 const baselineBar=result.marks.match(/attempt-range baseline-marker[^>]*left:([\d.]+)%;width:([\d.]+)%/);
 assert.ok(Math.abs(Number(baselineBar[1])-20)<1e-10);
 assert.ok(Math.abs(Number(baselineBar[2])-20)<1e-10);
 assert.match(result.marks,/sample SD · n=3 · sample variance 100.0000 pp²/);
 assert.match(result.marks,/not a confidence interval/);
 assert.equal((result.marks.match(/attached-baseline/g)||[]).length,1);
 assert.equal((result.marks.match(/progress-point experimenter-marker/g)||[]).length,1);
 assert.equal(result.series[0].points[0].baseline,.3);
 assert.equal(result.series[0].points[0].score,.7);
 r.run.status='completed';
 const context=vm.createContext({records:[r],dashboardAnalysis:analysis,scoreSplit:()=> 'validation',esc:String,pct:v=>(v*100).toFixed(2)+'%'});
 vm.runInContext(graphSource,context);
 assert.match(context.compactOverviewLabels(result),/Attempt means · bars ±1 sample SD/);
 const css=fs.readFileSync(require.resolve('../experiments/dashboard/styles.css'),'utf8');
 assert.match(css,/\.attempt-range\{[^}]*opacity:\.35/);
 assert.match(css,/\.attempt-range\{[^}]*border-left:2px solid currentColor;border-right:2px solid currentColor/);
});
test('attempt bars clip to the axis and preserve zero spread and regression connectors',()=>{
 const r=record('regression','autosaddler',.8,.2);
 r.repeat_evaluations={validation:{
  baseline:{n:2,mean:.9,variance:.04,sd:.2},winner:{n:2,mean:.1,variance:.04,sd:.2},
 }};
 const result=graph([r]);
 assert.match(result.marks,/attempt-range baseline-marker[^>]*left:70%;width:30%/);
 assert.match(result.marks,/attempt-range autosaddler-marker[^>]*left:0%;width:30\.000000000000004%/);
 assert.match(result.marks,/progress-connector autosaddler-marker-connector/);
 r.repeat_evaluations.validation.winner={n:2,mean:0,variance:0,sd:0};
 assert.match(graph([r]).marks,/attempt-range autosaddler-marker[^>]*left:0%;width:0%/);
 assert.doesNotMatch(graph([r],{},'test').marks,/attempt-range/);
});
test('score cards distinguish plotted attempt means from original submitted aggregates',()=>{
 const r=record('repeats','experimenter',.2,.8);
 r.run.status='completed';
 r.repeat_evaluations={test:{baseline:{n:3,mean:.3,variance:.01,sd:.1},winner:{n:3,mean:.7,variance:.0025,sd:.05}}};
 for(const c of r.optimization.candidates)c.evaluations.test=c.evaluations.validation;
 const context=performanceContext(r);
 Object.assign(context,{records:[r],overviewConfig:{},optimizationLabel:()=> 'Experimenter'});
 vm.runInContext(graphSource,context);
 const comparison={representative:r,approaches:[{record:r}]};
 const result=context.overviewScoreCards(context.overviewGraph(comparison,v=>v*100),comparison);
 assert.match(result,/80.00%/);
 assert.match(result,/Run baseline <span[^>]*>20.00%/);
 assert.match(result,/\+60.00 pp/);
 assert.match(result,/Plotted attempt means 30.00% → 70.00% · bars ±1 sample SD/);
});
test('every plotted measurement links its result, baseline and connector to its own run',()=>{
 const records=[record('first','coding-agent-control',.2,.4),record('second','coding-agent-control',.3,.5),record('third','autosaddler',.1,.6)];
 for(const r of records)for(const c of r.optimization.candidates)c.evaluations.test=c.evaluations.validation;
 const config={measurement_groups:[{anchor:'first',baseline:[],optimization:records.map(r=>r.run.id)}]};
 for(const split of ['test','validation']){
  const result=graph(records,config,split);
  const links=[...result.marks.matchAll(/<a class="progress-measurement" href="#run=([^"]+)" aria-label="([^"]+)">([\s\S]*?)<\/a>/g)];
  assert.deepEqual(links.map(link=>link[1]),['first','second','third']);
  for(const link of links){
   assert.ok(link[2].includes(link[1]));assert.ok(link[2].includes(split));
   assert.match(link[3],/progress-connector/);assert.match(link[3],/attached-baseline/);
   assert.equal((link[3].match(/class="progress-point /g)||[]).length,2);
  }
 }
});
test('GAIA2 AutoSaddler test pairs its result with the attributed reused baseline', () => {
 const path=require('node:path'),crypto=require('node:crypto');
 const root=path.join(__dirname,'../experiments/results/gaia2');
 const load=id=>fs.readFileSync(path.join(root,fs.readdirSync(root).find(dir=>dir.includes(id)),'result.json'));
 const r=JSON.parse(load('6fbf580b')),bytes=load('a8215f21'),donor=JSON.parse(bytes);
 assert.equal(crypto.createHash('sha256').update(bytes).digest('hex'),r.source.baseline_test_record_sha256);
 assert.equal(r.source.baseline_test_reused_from,donor.run.id);
 for(const key of ['baseline_commit','registry_commit']) assert.equal(r.source[key],donor.source[key]);
 assert.deepEqual(r.subbenchmark.task_ids.test,donor.subbenchmark.task_ids.test);
 const evaluation=analysis.baselineEvidence(r,'test').evaluation;
 assert.equal(evaluation.score,analysis.baselineEvidence(donor,'test').evaluation.score);
 assert.equal(evaluation.error_count,11);
 assert.match(evaluation.source,/not measured within this AutoSaddler run/);
 const result=graph([r],{},'test');
 assert.match(result.marks,/reused from 20260928T085208Z-a8215f21/);
 assert.match(result.marks,/28\.64%/);
 assert.match(result.marks,/47\.37%/);
 assert.match(result.marks,/attached-baseline/);
 assert.match(result.marks,/progress-connector autosaddler-marker-connector/);
 assert.doesNotMatch(graph([r]).marks,/reused from/);
});
test('GAIA2 error-retry test result preserves and labels its original measurement', () => {
 const path=require('node:path'),crypto=require('node:crypto');
 const root=path.join(__dirname,'../experiments/results/gaia2');
 const folder=path.join(root,fs.readdirSync(root).find(dir=>dir.endsWith('6c44aece')));
 const r=JSON.parse(fs.readFileSync(path.join(folder,'result.json')));
 const winner=r.optimization.candidates.find(c=>c.id==='agent-76');
 assert.equal(winner.evaluations.test.score,.41136087);
 assert.equal(winner.evaluation_history.test[0].score,.39136087);
 assert.equal(r.source.test_retry_evidence_sha256,crypto.createHash('sha256').update(fs.readFileSync(path.join(folder,'holdout-error-retry.json'))).digest('hex'));
 const result=graph([r],{},'test');
 assert.match(result.marks,/41\.14%/);
 assert.match(result.marks,/Includes one retry of 17 errored tasks/);
 assert.match(result.marks,/Baseline not retried/);
 assert.doesNotMatch(graph([r]).marks,/Includes one retry/);
});
test('compact plots show method means and disclose test caveats while Details retain every run', () => {
 const records=[record('a','experimenter',.2,.4),record('b','experimenter',.3,.5)];
 for(const r of records){r.run.baseline='gaia2-nooa';r.run.status='completed';for(const c of r.optimization.candidates)c.evaluations.test=c.evaluations.validation;}
 records[0].source={test_retry_protocol:'One retry',baseline_test_reused_from:'donor'};
 records[1].run.status='partial';
 const overviewConfig={measurement_groups:[{anchor:'a',baseline:[],optimization:['a','b']}]};
 let split='test';
 const context=vm.createContext({records,overviewConfig,dashboardAnalysis:analysis,scoreSplit:()=>split,esc:String,pct:v=>(v*100).toFixed(2)+'%'});
 vm.runInContext(performanceSource,context);vm.runInContext(graphSource,context);
 const comparison={representative:records[0],approaches:records.map(record=>({record}))};
 const normal=context.overviewGraph(comparison,v=>100*v);
 const compact=context.overviewGraph(comparison,v=>100*v,{...context.overviewMeasurements(comparison),compact:true});
 assert.deepEqual(compact.series,normal.series);
 assert.equal((compact.marks.match(/attached-baseline/g)||[]).length,1);
 assert.equal((normal.marks.match(/attached-baseline/g)||[]).length,2);
 assert.match(compact.marks,/left:25%/);
 assert.match(compact.marks,/left:45%/);
 assert.doesNotMatch(compact.marks,/href="#run=/);
 assert.match(compact.description,/Mean 45\.00%/);
 assert.equal((compact.marks.match(/class="attempt-range /g)||[]).length,2);
 assert.match(compact.marks,/sample SD across runs · n=2/);
 assert.match(compact.marks,/sample variance 50\.0000 pp²/);
 assert.match(compact.marks,/descriptive spread, not a confidence interval/);
 const labels=context.compactOverviewLabels(compact);
 assert.match(labels,/Experimenter · NOOA · n=2/);
 assert.match(labels,/25\.00% → 45\.00%/);
 assert.match(labels,/\+20\.00 pp/);
 assert.match(labels,/Mean paired change/);
 assert.match(labels,/bars ±1 sample SD across runs/);
 for(const badge of ['retried','reused baseline','partial'])assert.ok(labels.includes(badge));
 split='validation';
 const validation=context.compactOverviewLabels(context.overviewGraph(comparison,v=>100*v));
 assert.doesNotMatch(validation,/retried|reused baseline/);
});
test('variance views distinguish across-run spread from within-run evaluation spread', () => {
 const records=[record('a','experimenter',.2,.4),record('b','experimenter',.3,.6)];
 for(const r of records){
  r.run.status='completed';
  r.optimization.candidates[0].evaluations.validation.attempt_statistics={n:3,mean:r.optimization.candidates[0].evaluations.validation.score,variance:.01,sd:.1};
  r.optimization.candidates[1].evaluations.validation.attempt_statistics={n:3,mean:r.optimization.candidates[1].evaluations.validation.score,variance:.0025,sd:.05};
 }
 const context=vm.createContext({records,overviewConfig:{},dashboardAnalysis:analysis,scoreSplit:()=> 'validation',esc:String,pct:v=>(v*100).toFixed(2)+'%'});
 vm.runInContext(performanceSource,context);vm.runInContext(graphSource,context);
 const comparison={representative:records[0],members:records,approaches:[{record:records[0]}]};
 const measurements=context.overviewMeasurements(comparison);
 const across=context.overviewGraph(comparison,v=>v*100,{...measurements,compact:true,acrossRuns:true});
 assert.equal((across.marks.match(/class="attempt-range /g)||[]).length,2);
 assert.match(across.marks,/14\.14 pp sample SD across runs · n=2/);
 assert.doesNotMatch(across.marks,/attempt mean/);
 const withinSeries=measurements.series.flatMap(series=>series.points.map(point=>({...series,points:[point]})));
 const within=context.overviewGraph(comparison,v=>v*100,{series:withinSeries,compact:true});
 assert.equal((within.marks.match(/class="attempt-range /g)||[]).length,4);
 assert.match(within.marks,/10\.00 pp sample SD · n=3/);
 assert.match(within.marks,/5\.00 pp sample SD · n=3/);
 assert.doesNotMatch(within.marks,/sample SD across runs/);
 assert.match(context.varianceView(across,'Across optimization runs'),/<h4>Across optimization runs<\/h4>/);
 assert.match(context.varianceView(within,'Within-run evaluations','reference'),/reference/);
 const single=context.overviewGraph(comparison,v=>v*100,{series:withinSeries.slice(0,1),compact:true,acrossRuns:true});
 assert.doesNotMatch(single.marks,/attempt-range/);
 assert.match(context.compactOverviewLabels(single),/Across-run SD unavailable · n=1/);
 assert.doesNotMatch(context.compactOverviewLabels(single),/bars ±1/);
 records[0].optimization.candidates.forEach(candidate=>delete candidate.evaluations.validation.attempt_statistics);
 const noRepeats=context.overviewGraph(comparison,v=>v*100,{...context.overviewMeasurements(comparison),series:analysis.measurementSeries([records[0]],{baseline:[],optimization:['a']},'validation').filter(series=>series.points.length),compact:true});
 assert.match(context.compactOverviewLabels(noRepeats),/Evaluation SD unavailable/);
});
test('method means include comparison members and disclose missing baselines without inventing pairs', () => {
 const records=[record('a','experimenter',.2,.4),record('b','experimenter',null,.8)];
 const context=vm.createContext({records,overviewConfig:{},dashboardAnalysis:analysis,scoreSplit:()=> 'validation',esc:String,pct:v=>(v*100).toFixed(2)+'%'});
 vm.runInContext(performanceSource,context);vm.runInContext(graphSource,context);
 const comparison={representative:records[0],members:records,approaches:[{record:records[0]}]};
 const measurements=context.overviewMeasurements(comparison);
 assert.equal(measurements.series[0].points.length,2);
 const compact=()=>context.overviewGraph(comparison,v=>100*v,{...context.overviewMeasurements(comparison),compact:true});
 assert.equal((compact().marks.match(/attached-baseline/g)||[]).length,1);
 assert.match(context.compactOverviewLabels(compact()),/20\.00% → 60\.00%/);
 assert.match(context.compactOverviewLabels(compact()),/\+20\.00 pp/);
 assert.match(context.compactOverviewLabels(compact()),/1\/2 pairs/);
 records[0].optimization.candidates[0].evaluations.validation.score=null;
 const missing=compact();
 assert.doesNotMatch(missing.marks,/attached-baseline|progress-connector/);
 assert.match(missing.marks,/Mean baseline not recorded/);
 assert.match(context.compactOverviewLabels(missing),/60\.00%/);
 assert.doesNotMatch(context.compactOverviewLabels(missing),/NaN|pp<\/span>/);
});
test('overview ranges use only plotted repetitions and preserve paired deltas', () => {
 for(const split of ['test','validation']) {
  const records=[record('first','coding-agent-control',.4,.2),record('second','coding-agent-control',.4,.5),record('unplotted','coding-agent-control',.1,.9)];
  for(const r of records)for(const candidate of r.optimization.candidates)candidate.evaluations.test=candidate.evaluations.validation;
  const overviewConfig={measurement_groups:[{anchor:'first',baseline:[],optimization:['first','second']}]};
  const context=vm.createContext({records,overviewConfig,dashboardAnalysis:analysis,scoreSplit:()=>split,esc:String,pct:v=>(v*100).toFixed(2)+'%',optimizationLabel:()=> 'Codex'});
  vm.runInContext(performanceSource,context);
  vm.runInContext(graphSource,context);
  const comparison={representative:records[0],approaches:[{record:records[0]}]};
  const plot=context.overviewGraph(comparison,v=>v*100);
  const cards=context.overviewScoreCards(plot,comparison);
  assert.match(cards,/2 measurements/);
  assert.match(cards,/20\.00%–50\.00%/);
  assert.match(cards,/Run baselines 40\.00%/);
  assert.match(cards,/-20\.00 to \+10\.00 pp/);
  assert.match(cards,/Observed min–max/);
  assert.doesNotMatch(cards,/90\.00%|unplotted/);
  assert.match(plot.marks,/result 20\.00%/);
  assert.match(plot.marks,/result 50\.00%/);
  assert.doesNotMatch(plot.marks,/90\.00%/);
  comparison.approaches.push({record:records[2]});
  const expanded=context.overviewGraph(comparison,v=>v*100);
  assert.match(expanded.marks,/result 90\.00%/);
  assert.match(context.overviewScoreCards(expanded,comparison),/20\.00%–90\.00%/);
  comparison.approaches.pop();
  records[1].optimization.candidates[0].evaluations={};
  const missing=context.overviewScoreCards(context.overviewGraph(comparison,v=>v*100),comparison);
  assert.match(missing,/1\/2 recorded/);
  assert.match(missing,/1\/2 pairs/);
 }
});
test('all overview approaches retain baseline pairs without range shading', () => {
 const result=graph([record('a','coding-agent-control',.2,.4),record('b','experimenter',.3,.5),record('c','autosaddler',.25,.45)]);
 assert.equal(result.approachCount,3);
 assert.equal((result.marks.match(/baseline-marker attached-baseline/g)||[]).length,3);
 assert.equal((result.marks.match(/class="progress-connector /g)||[]).length,3);
 assert.doesNotMatch(result.marks,/baseline-range-band/);
 assert.doesNotMatch(result.marks,/measurement-range/);
});
function performanceContext(record,split='test'){
 const context=vm.createContext({dashboardAnalysis:analysis,normalized:new Map(),scoreSplit:()=>split,esc:String,pct:v=>typeof v==='number'?(v*100).toFixed(2)+'%':'Not recorded',scored:t=>typeof t.reward==='number'&&!['errored','missing'].includes(t.outcome),unavailable:'Not recorded',activeRecord:record});
 vm.runInContext(normalizationSource,context);
 vm.runInContext(performanceSource,context);
 return context;
}
function retainedBaseline(){
 const r=record('repeat','autosaddler',5/28,4/28,'base');
 r.optimization.candidates[0].evaluations.test={score:6/28,tasks:[],expected_trials:28,observed_trials:28};
 r.optimization.baseline_evaluations={test:r.optimization.candidates[0].evaluations.test};
 r.optimization.selected_evaluations={validation:r.optimization.candidates[0].evaluations.validation,test:{score:10/28,tasks:[],expected_trials:28,observed_trials:28}};
 return r;
}
test('task diagnostics never replace a committed score or turn missing scores into results',()=>{
 const r=record('aggregate','experimenter',.5,.8),ctx=performanceContext(r,'validation');
 const evaluation={score:.8,metric:'mean_reward',tasks:[{id:'a',reward:1,outcome:'successful'},{id:'b',reward:null,outcome:'errored'}]};
 r.optimization.candidates[1].evaluations.validation=evaluation;
 const p=ctx.performance(r);
 assert.equal(p.after.score,.8);
 assert.equal(p.after.score_including_errors,.5);
 assert.equal(p.after.score_excluding_errors,1);
 assert.ok(Math.abs(p.delta-30)<1e-9);
 assert.match(ctx.evaluationCell(p.after),/>80.00%<\/span>/);
 assert.match(ctx.evaluationCell(p.after),/50.00% including errors/);
 ctx.evaluation={...evaluation,score:null};
 assert.equal(vm.runInContext('normalizedEvaluation(evaluation).score',ctx),null);
});
test('all published candidate and selected scores remain identical in summary and detailed views',()=>{
 const path=require('node:path'),root=path.join(__dirname,'../experiments/results');
 const ctx=performanceContext(record('audit','experimenter',0,1));
 for(const file of fs.readdirSync(root,{recursive:true}).filter(file=>file.endsWith('/result.json'))){
  const r=JSON.parse(fs.readFileSync(path.join(root,file),'utf8'));
  for(const evaluations of [...(r.optimization?.candidates||[]).map(c=>c.evaluations),r.optimization?.selected_evaluations||{},r.optimization?.baseline_evaluations||{}]){
   for(const [split,evaluation] of Object.entries(evaluations)){
    ctx.evaluation=evaluation;
    assert.equal(vm.runInContext('normalizedEvaluation(evaluation).score',ctx),evaluation.score,`${r.run.id}: ${split}`);
   }
  }
 }
});
test('retaining baseline preserves original score and labels held-out repeat variation',()=>{
 const r=retainedBaseline(),ctx=performanceContext(r),p=ctx.performance(r);
 assert.equal(p.before.score,6/28);
 assert.equal(p.after.score,10/28);
 assert.ok(Math.abs(p.delta-100*4/28)<1e-9);
 assert.equal(p.repeatedBaseline,true);
 assert.match(ctx.changeCell(p),/Repeat evaluation difference · unchanged code/);
 assert.match(ctx.resultCell(p),/Selected baseline repeat/);
 assert.match(ctx.runScoreNote(r),/baseline 21.43%; selected evaluation 35.71%/);
 assert.match(ctx.runScoreNote(r),/not a code improvement/);
 const validation=performanceContext(r,'validation');
 assert.match(validation.runScoreNote(r),/Test: baseline 21.43%; selected evaluation 35.71%/);
 assert.match(validation.changeCell(validation.performance(r)),/Baseline retained · no code improvement/);
 const cells=ctx.candidateScoreCell(r.optimization.candidates[0],'test');
 assert.match(cells,/21.43%/);assert.match(cells,/35.71%/);
 assert.match(cells,/Original baseline evaluation/);
 assert.equal(r.optimization.candidates[0].evaluations.test.score,6/28);
 const chart=graph([r],{},'test');
 assert.match(chart.marks,/Baseline 21.43%/);
 assert.match(chart.marks,/selected baseline repeat · unchanged code 35.71%/);
});
test('post-hoc DABstep repeats are shown separately from the selected evaluation',()=>{
 const r=retainedBaseline(),ctx=performanceContext(r);
 r.results={repeated_test:{baseline_mean:.5186125211505922,winner_mean:.81,mean_reward_delta:.81-.5186125211505922}};
 const note=ctx.runScoreNote(r);
 assert.match(note,/Post-hoc held-out test, three attempts per task/);
 assert.match(note,/baseline 51.86%; winner 81.00%; difference \+29.14 pp/);
 assert.match(note,/candidate selection was unchanged/);
});
test('run artifacts link to the verified repeat evidence when published',()=>{
 const source=script.slice(script.indexOf('function artifactLinks('),script.indexOf('function linkedConfig('));
 const context=vm.createContext({
  repositoryContext:{records:{repeat:'experiments/results/dabstep/repeat/result.json'}},
  commitRepository:()=>null,repositoryFileLink:()=>null,buildFileLink:path=>`<a>${path}</a>`,esc:String,
 });
 vm.runInContext(source,context);
 const run={run:{id:'repeat'},source:{},experiment:{resolved_config:{baseline:{}}},artifacts:{additive_evidence_sha256:{'verified-test-repeats.json':'a'.repeat(64)}}};
 assert.match(context.artifactLinks(run),/Verified held-out repeats.*verified-test-repeats\.json/);
 delete run.artifacts.additive_evidence_sha256;
 assert.doesNotMatch(context.artifactLinks(run),/Verified held-out repeats/);
});
test('repository links use the hosting service route format',()=>{
 const source=script.slice(script.indexOf('function gitlabRepository('),script.indexOf('function artifactLinks('));
 const context=vm.createContext({esc:String,URL,unavailable:'',initialData:{repository:{paths:[]}}});
 vm.runInContext(source,context);
 const sha='a'.repeat(40);
 assert.match(context.repositoryFileLink('https://github.com/NVIDIA-NeMo/labs-agent-experimenter.git',sha,'a/b.yaml'),new RegExp(`href="https://github.com/NVIDIA-NeMo/labs-agent-experimenter/blob/${sha}/a/b.yaml"`));
 assert.match(context.repositoryFileLink('git@gitlab.example:team/project.git',sha,'a',undefined,'tree'),new RegExp(`href="https://gitlab.example/team/project/-/tree/${sha}/a"`));
 const record={source:{experimenter_commit:sha,experimenter_repository:'https://github.com/org/repo'},experiment:{resolved_config:{}}};
 assert.match(context.commitLink(record,'experimenter_commit'),new RegExp(`href="https://github.com/org/repo/commit/${sha}"`));
});
test('records without a registry repository render unlinked registry commits',()=>{
 const source=script.slice(script.indexOf('function gitlabRepository('),script.indexOf('function artifactLinks('));
 const context=vm.createContext({esc:String,URL,unavailable:'',initialData:{repository:{paths:[]}}});
 vm.runInContext(source,context);
 const sha='b'.repeat(40);
 const record={source:{registry_commit:sha,baseline_commit:sha,registry_repository:null},experiment:{resolved_config:{registry:{repository:null}}}};
 assert.equal(context.commitRepository(record,'registry_commit'),null);
 assert.equal(context.commitRepository(record,'baseline_commit'),null);
 assert.doesNotMatch(context.commitLink(record,'registry_commit'),/href=/);
 assert.equal(context.repositoryFileLink(null,sha,'registry.json'),null);
});
test('configuration links use published repository paths',()=>{
 const source=script.slice(script.indexOf('function buildFileLink('),script.indexOf('function artifactLinks('));
 const current='experiments/example.yaml';
 const context=vm.createContext({repositoryContext:{paths:[current]},repositoryFileLink:(_repo,_rev,path,label)=>({path,label})});
 vm.runInContext(source,context);
 assert.equal(context.buildFileLink(current).path,current);
 assert.equal(context.buildFileLink(current).label,current);
 assert.equal(context.buildFileLink('benchmarks/configs/retired.yaml'),null);
});
test('run performance agrees with shared outcome when no proposal beats baseline',()=>{
 const r=record('partial','experimenter',.2,.1,null),ctx=performanceContext(r,'validation');
 const p=ctx.performance(r),outcome=analysis.optimizationOutcome(r,'validation');
 assert.equal(p.candidate.id,outcome.candidate.id);
 assert.equal(p.after.score,.2);assert.equal(p.delta,0);assert.equal(p.observed,true);
});
test('selected evaluation split absence never borrows the original candidate score',()=>{
 const r=retainedBaseline();delete r.optimization.selected_evaluations.test;
 const p=performanceContext(r).performance(r);
 assert.equal(p.before.score,6/28);assert.equal(p.after,undefined);assert.equal(p.delta,null);
});
test('manual validation-selected test keeps recorded scores and labels error-adjusted diagnostics',()=>{
 const r=record('manual','experimenter',.2,.8,null);
 r.optimization.holdout_selection={candidate:'result',basis:'validation',reason:'Selected before test'};
 r.optimization.candidates[1].evaluations.test={score:1,metric:'reward',tasks:[{reward:1,outcome:'successful'},{reward:null,outcome:'errored'}]};
 const ctx=performanceContext(r),p=ctx.performance(r);
 assert.equal(p.candidate.id,'result');
 assert.equal(p.after.score,1);
 assert.equal(p.after.score_including_errors,.5);
 assert.equal(p.after.score_excluding_errors,1);
 assert.equal(p.manual,true);
 assert.match(ctx.resultCell(p),/Best observed \(validation-selected\)/);
 assert.match(ctx.resultCell(p),/50.00% including errors.*100.00% excluding errors.*1\/2 errors/);
});
test('summary coverage stays aggregate-only and differing scored means are labeled',()=>{
 const ctx=performanceContext(retainedBaseline());
 const compact=ctx.evaluationCell({score:.5,tasks:[],expected_trials:28,observed_trials:28});
 assert.match(compact,/28\/28 recorded trials/);assert.doesNotMatch(compact,/scored trials|scored trial mean/);
 const differing=ctx.evaluationCell({score:.5,aggregation:'mean over expected trials',tasks:[{reward:1,outcome:'successful'},{reward:null,outcome:'errored'}]});
 assert.match(differing,/Recorded aggregate · scored trial mean 100.00%/);
 assert.match(differing,/mean over expected trials/);
 const same=ctx.evaluationCell({score:1,tasks:[{reward:1,outcome:'successful'},{reward:null,outcome:'errored'}]});
 assert.doesNotMatch(same,/scored trial mean/);
});
test('coverage comparison uses selected repeat tasks against original baseline tasks',()=>{
 const r=retainedBaseline(),taskIds=Array.from({length:28},(_,i)=>'task-'+i);
 const trials=passing=>taskIds.map((id,i)=>({id,reward:i<passing?1:0,outcome:i<passing?'successful':'failed'}));
 r.optimization.baseline_evaluations.test.tasks=trials(6);
 r.optimization.selected_evaluations.test.tasks=trials(10);
 r.subbenchmark={task_ids:{validation:taskIds,test:taskIds}};
 const panel={hidden:false,innerHTML:'',querySelectorAll:()=>[]},ctx=performanceContext(r);
 Object.assign(ctx,{$:()=>panel,candidates:r.optimization.candidates,baselineId:'base',best:r.optimization.candidates[0]});
 vm.runInContext(script.slice(script.indexOf('function taskComparison('),script.indexOf('function reliabilityDetails(')),ctx);
 ctx.renderCoverageComparison();
 assert.match(panel.innerHTML,/35.71%/);
 assert.match(panel.innerHTML,/Selected baseline repeat · unchanged code/);
 assert.match(panel.innerHTML,/28\/28/);
 assert.match(panel.innerHTML,/\+14.29 pp/);
 r.optimization.selected_evaluations.test.tasks=[];
 ctx.renderCoverageComparison();
 assert.match(panel.innerHTML,/Not recorded/);
 assert.doesNotMatch(panel.innerHTML,/0\/28|\+14.29 pp/);
});
test('a single baseline has no range band and best-observed markers remain distinct', () => {
 const result=graph([record('partial','experimenter',.2,.4,null)]);
 assert.doesNotMatch(result.marks,/baseline-range-band/);
 assert.match(result.marks,/experimenter-marker observed-marker/);
 assert.match(result.marks,/best observed/);
});
test('missing split data never borrows baseline or results from validation', () => {
 const result=graph([record('a','experimenter',.2,.4)],{},'test');
 assert.equal(result.approachCount,0);
 assert.doesNotMatch(result.marks,/baseline-range-band|attached-baseline|progress-point/);
});
test('AutoSaddler best-observed validation keeps its purple marker and connector', () => {
 const result=graph([record('partial-autosaddler','autosaddler',.2,.4,null)]);
 assert.match(result.marks,/autosaddler-marker observed-marker/);
 assert.match(result.marks,/progress-connector autosaddler-marker-connector/);
 assert.match(result.marks,/AutoSaddler best observed/);
 const css=fs.readFileSync(require.resolve('../experiments/dashboard/styles.css'),'utf8');
 const color=css.match(/\.autosaddler-marker\{background:([^;]+);/)[1];
 const observed=css.match(/\.autosaddler-marker\.observed-marker\{border-color:([^;}]+)[;}]/);
 const connector=css.match(/\.progress-connector\.autosaddler-marker-connector\{background:([^;}]+)[;}]/);
 assert.equal(observed?.[1],color,'hollow AutoSaddler markers must match the legend color');
 assert.equal(connector?.[1],color,'AutoSaddler connectors must match the legend color');
});

test('Tau retrospective test uses its own verified baseline and preserves the Codex control baseline', () => {
 const path = require('node:path');
 const crypto = require('node:crypto');
 const results = path.resolve(__dirname, '../experiments/results');
 const directory = path.join(results, 'tau2-bench/20260912T105638Z-tau2-banking-knowledge-nooa-deepseek-v4-flash-local-experimenter-0cb90298');
 const experimenter = JSON.parse(fs.readFileSync(path.join(directory, 'result.json')));
 const controlDirectory = fs.readdirSync(path.join(results, 'tau2-bench')).find(name => name.startsWith('20260915T095221Z-'));
 const control = JSON.parse(fs.readFileSync(path.join(results, 'tau2-bench', controlDirectory, 'result.json')));
 const overview = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures/dashboard/legacy-overview.json')));
 const overrides = new Map(overview.comparisons.flatMap(group => group.runs.map(id => [id, {id: group.id, baseline: group.baseline, baselineMode: group.baseline_mode}])));
 const comparisons = analysis.sharedOptimizationComparisons([experimenter, control], 'test', overrides);
 assert.equal(comparisons.length, 1);
 assert.equal(comparisons[0].approaches.length, 2);
 const own = comparisons[0].approaches.find(approach => approach.record === experimenter);
 assert.equal(own.baseline.record, experimenter);
 assert.equal(own.baseline.evaluation.score, .25);
 assert.equal(own.evaluation.score, 10 / 28);
 assert.ok(Math.abs(own.delta - 100 * (10 / 28 - .25)) < 1e-10);
 const separate = comparisons[0].approaches.find(approach => approach.record === control);
 assert.equal(separate.baseline.record, control);
 assert.equal(separate.baseline.evaluation.score, 4 / 28);
 const context = vm.createContext({records: [experimenter, control], overviewConfig: overview,
  dashboardAnalysis: analysis, scoreSplit: () => 'test', esc: String,
  pct: value => (value * 100).toFixed(2) + '%',
  evaluationCell: evaluation => evaluation ? (evaluation.score * 100).toFixed(2) + '%' : 'Unavailable',
  optimizationLabel: record => record.optimization.kind || 'experimenter'});
 vm.runInContext(script.slice(script.indexOf('function repeatedBaseline('), script.indexOf('function evaluationCell(')), context);
 vm.runInContext(graphSource, context);
 const baselineCells = context.comparisonBaselineCell(comparisons[0]);
 assert.match(baselineCells, /experimenter · Baseline.*25\.00%/);
 assert.match(baselineCells, /coding-agent-control · Baseline.*14\.29%/);
 const plot = context.overviewGraph(comparisons[0], value => value * 100);
 assert.equal(plot.approachCount, 2);
 assert.match(plot.marks, /NOOA baseline 25\.00%/);
 assert.match(plot.marks, /NOOA baseline 14\.29%/);
 const evidenceBytes = fs.readFileSync(path.join(directory, 'baseline-test-20261002.json'));
 assert.equal(crypto.createHash('sha256').update(evidenceBytes).digest('hex'), experimenter.artifacts.additive_evidence_sha256['baseline-test-20261002.json']);
 const evidence = JSON.parse(evidenceBytes);
 const testEvaluation = experimenter.optimization.candidates.find(candidate => candidate.id === 'agent-0').evaluations.test;
 assert.deepEqual(testEvaluation.tasks.map(task => task.id), experimenter.subbenchmark.task_ids.test);
 assert.equal(testEvaluation.tasks.length, 28);
 assert.equal(testEvaluation.tasks.reduce((total, task) => total + task.reward, 0) / 28, testEvaluation.score);
 assert.equal(evidence.infrastructure_errors, 0);
 assert.equal(evidence.tasks.length, 28);
 assert.ok(evidence.tasks.every(task => task.traces.length > 0 && task.traces.every(trace => /^[a-f0-9]{64}$/.test(trace.sha256) && trace.bytes > 0)));
 assert.equal(experimenter.source.baseline_commit, evidence.provenance.baseline_sha);
 assert.equal(experimenter.source.registry_commit, evidence.provenance.registry_sha);
 assert.equal(evidence.provenance.environment.AUT_MODEL_NAME, 'openai/nvidia/deepseek-ai/deepseek-v4-flash');
 assert.match(experimenter.source.baseline_test_note, /not an exact serving reproduction/);
});
