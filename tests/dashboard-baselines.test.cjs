// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const script=fs.readFileSync(require.resolve('../experiments/dashboard/dashboard.js'),'utf8');
const markers=script.slice(script.indexOf('function approachMarker('),script.indexOf('function comparisonApproachLabel('));
const ranges=script.slice(script.indexOf('function attemptRange('),script.indexOf('function overviewGraph('));
const source=script.slice(script.indexOf('function baselineRepetitionDetails('),script.indexOf('function renderOverview('));
const run=(id,score)=>({run:{id,benchmark:'tau2-bench@2',model:'provider/model'},source:{baseline_commit:'revision'},subbenchmark:{id:'suite'},score});
const repetition=(runs,split='test')=>({benchmark:'tau2-bench',subbenchmark:'suite',model:'provider/model',baseline:'nooa@1',split,
 stats:{n:runs.length,mean:.3,variance:.02,sd:Math.sqrt(.02)},runs:runs.map(r=>r.run.id)});

function render(records,overviewRecords,overviewConfig={},split='test',zoom=false){
 const nodes={'overview-baselines':{},'baseline-chart-note':{},'baseline-zoom':{checked:zoom}};
 const context=vm.createContext({records,overviewRecords,overviewConfig,scoreSplit:()=>split,$:id=>nodes[id],
  family:r=>r.run.benchmark.split('@')[0],model:r=>r.run.model,modelLabel:value=>value.split('/').at(-1),
  subName:()=> 'Suite',subLabel:()=> '28 test tasks',esc:String,pct:v=>(100*v).toFixed(2)+'%',
  performance:r=>({before:r.score===null?null:{score:r.score,observed_trials:28,expected_trials:28,tasks:r.tasks||[]}}),
  scored:task=>Number.isFinite(task.reward),reliabilityCell:()=>'',submissionDate:r=>r.date||null,
  newestSubmissionFirst:(a,b)=>b.run.id.localeCompare(a.run.id),
  // Group order is covered by the overview order test; keep insertion order here.
  overviewBaselineGroupOrder:groups=>[...groups]});
 const labels=script.slice(script.indexOf('const benchmarkNames='),script.indexOf('const model='));
 vm.runInContext(labels+markers+ranges+source,context);
 context.renderBaselineChart();
 return {html:nodes['overview-baselines'].innerHTML,note:nodes['baseline-chart-note'].textContent,context};
}

test('published CVE baseline is promoted and displayed as CVE Analysis in the overview',()=>{
 const path=require('node:path'),crypto=require('node:crypto');
 const results=path.join(__dirname,'../experiments/results');
 const overview=JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/dashboard/legacy-overview.json')));
 const directory=path.join(results,'cve-analysis');
 const records=fs.readdirSync(directory).map(name=>JSON.parse(fs.readFileSync(path.join(directory,name,'result.json'))));
 const promoted=records.filter(record=>!record.optimization&&overview.runs.some(entry=>entry.id===record.run.id&&entry.promoted));
 assert.equal(promoted.length,1);
 const record=promoted[0],ids=record.experiment.resolved_config.task_ids;
 const normalized=new Map();
 const context=vm.createContext({normalized,normalizedEvaluation:evaluation=>evaluation});
 vm.runInContext(script.slice(script.indexOf('function normalizeRecord('),script.indexOf('records.forEach(normalizeRecord)')),context);
 context.normalizeRecord(record);
 assert.equal(normalized.get(record.run.id)[0].evaluations.test.tasks.length,72);
 const taskIds=Object.fromEntries(Object.keys(ids).sort().map(split=>[split,[...ids[split]].sort()]));
 const id=crypto.createHash('sha256').update(JSON.stringify({task_ids:taskIds})).digest('hex');
 assert.ok(overview.subbenchmarks.some(entry=>entry.benchmark==='cve-analysis'&&entry.id===id&&entry.promoted));
 const names=JSON.parse(fs.readFileSync(path.join(__dirname,'../experiments/subbenchmarks.json')));
 assert.equal(names['cve-analysis'][id],'Original 85-case split');
 record.subbenchmark={id};
 for(const split of ['validation','test']){
  record.score=record.results.splits[split].primary_metric.value;
  const result=render([record],[record],overview,split);
  const html=result.html;
  assert.match(html,/<h3>CVE Analysis /);
  assert.ok(html.includes(`data-baseline-run="${record.run.id}"`));
  assert.ok(html.includes((record.score*100).toFixed(2)+'%'));
 }
});

test('baseline row shows the mean, spread and count in its existing plot without extra repetition rows',()=>{
 const records=[run('run-1',.2),run('run-2',.4)];
 const result=render(records,[],{baseline_repetitions:[repetition(records)]});
 assert.match(result.html,/data-baseline-run="run-2"/);
 assert.doesNotMatch(result.html,/data-baseline-run="run-1"/);
 assert.match(result.html,/class="baseline-score">30.00%/);
 assert.match(result.html,/±14.14 pp/);
 assert.match(result.html,/class="baseline-count"> · n=2<\/span>/);
 assert.doesNotMatch(result.html,/<small>/);
 assert.equal((result.html.match(/data-baseline-run=/g)||[]).length,1);
 assert.doesNotMatch(result.html,/baseline-repeat-row|baseline-repeat-track/);
 assert.equal((result.html.match(/class="attempt-range /g)||[]).length,1);
 assert.equal((result.html.match(/class="progress-point /g)||[]).length,1);
 assert.match(result.html,/Details · 2 runs/);
 assert.match(result.html,/Latest evaluation 40.00%/);
 for(const r of records)assert.ok(result.html.includes(`href="#tau2-bench/suite/${r.run.id}"`));
 assert.match(result.html,/not a confidence interval or an optimization gain/);
});

test('baseline candidate evaluations use the optimizer evaluation format directly',()=>{
 const evaluation={score:.5,score_including_errors:.5,score_excluding_errors:1,error_count:1,total_trials:2,metric:'reward',aggregation:'mean over expected trials',tasks:[{id:'x',reward:1,outcome:'successful'},{id:'y',reward:null,outcome:'errored'}]};
 const input={run:{id:'baseline'},results:{splits:{test:evaluation}}};
 const normalized=new Map(),context=vm.createContext({normalized,normalizedEvaluation:value=>value});
 vm.runInContext(script.slice(script.indexOf('function normalizeRecord('),script.indexOf('records.forEach(normalizeRecord)')),context);
 context.normalizeRecord(input);
 assert.equal(normalized.get('baseline')[0].evaluations.test,evaluation);
 const baseline=run('recorded',.5);
 baseline.results={splits:{test:{attempt_statistics:{n:2,mean:.5,variance:.25,sd:.5}}}};
 assert.match(render([baseline],[baseline],{},'test').html,/sample variance 2500.0000 pp²/);
});

test('historical baseline rewards retain standard outcome labels without changing the record',()=>{
 const input={run:{id:'legacy'},results:{splits:{test:{tasks:[0,.5,1].map(reward=>({id:String(reward),reward,outcome:'scored'}))}}}};
 const before=JSON.stringify(input),normalized=new Map(),context=vm.createContext({normalized,normalizedEvaluation:value=>value});
 vm.runInContext(script.slice(script.indexOf('function normalizeRecord('),script.indexOf('records.forEach(normalizeRecord)')),context);
 context.normalizeRecord(input);
 assert.deepEqual(Array.from(normalized.get('legacy')[0].evaluations.test.tasks,task=>task.outcome),['failed','partial','successful']);
 assert.equal(JSON.stringify(input),before);
});

test('baseline repetitions respect the selected split and preserve the ordinary latest row',()=>{
 const records=[run('run-1',.2),run('run-2',.4)];
 const overview={baseline_repetitions:[repetition(records)]};
 assert.doesNotMatch(render(records,records,overview,'validation').html,/has-variance|attempt-range/);
 assert.match(render(records,records,{},'validation').html,/data-baseline-run="run-2"/);
 assert.match(render(records,[],overview,'validation').html,/No baseline-only submissions/);
 assert.equal((render(records,records,overview).html.match(/data-baseline-run=/g)||[]).length,1);
});

test('per-task reward repeats show estimated variability and remain distinct from repeated runs',()=>{
 const baseline=run('task-repeats',.3);
 baseline.results={splits:{test:{task_repeat_statistics:{n:3,mean:.3,variance:.01,sd:.1,method:'independent-task-repeats'}}}};
 const result=render([baseline],[baseline],{},'test',true);
 assert.match(result.html,/estimated repeat SD/);
 assert.match(result.html,/assumes independent task repeats/);
 assert.match(result.html,/estimated variance 100.0000 pp²/);
 assert.match(result.html,/±10.00 pp est./);
 assert.match(result.html,/n=3\/task/);
 assert.doesNotMatch(result.html,/Details · 3 runs/);
 assert.match(result.note,/18.40%–41.60%/);
 assert.doesNotMatch(render([baseline],[baseline],{},'validation').html,/attempt-range/);
});

test('single and repeated baseline evaluations share the same point style and score axis',()=>{
 const repeated=[run('run-1',.2),run('run-2',.4)],single=run('single',.6);
 single.run.model='provider/other-model';
 const result=render([...repeated,single],[single],{baseline_repetitions:[repetition(repeated)]});
 assert.equal((result.html.match(/class="baseline-row"/g)||[]).length,2);
 assert.equal((result.html.match(/class="baseline-track"/g)||[]).length,2);
 assert.equal((result.html.match(/class="progress-point baseline-marker"/g)||[]).length,2);
 assert.equal((result.html.match(/class="attempt-range /g)||[]).length,1);
 assert.match(result.html,/class="baseline-count"> · n=1<\/span>/);
 assert.match(result.html,/Sample SD unavailable/);
 assert.match(result.html,/class="baseline-axis-track"[^]*left:0%[^]*left:50%[^]*left:100%/);
 assert.doesNotMatch(result.html,/has-variance|<i /);
 const css=fs.readFileSync(require.resolve('../experiments/dashboard/styles.css'),'utf8');
 assert.doesNotMatch(css,/\.baseline-row\.has-variance/);
 assert.match(css,/\.baseline-track \.progress-point\{/);
});

test('zoom preserves scores and includes complete intervals on one shared axis',()=>{
 const records=[run('run-1',.2),run('run-2',.4)];
 const config={baseline_repetitions:[repetition(records)]};
 const normal=render(records,records,config),zoomed=render(records,records,config,'test',true);
 assert.match(normal.note,/0.00%–100.00%/);
 assert.match(zoomed.note,/Zoomed/);
 assert.match(zoomed.html,/class="baseline-score">30.00%/);
 assert.match(zoomed.html,/±14.14 pp/);
 const interval=html=>html.match(/attempt-range[^>]*left:([\d.]+)%;width:([\d.]+)%/).slice(1).map(Number);
 const before=interval(normal.html),after=interval(zoomed.html);
 assert.ok(after[1]>before[1]);
 assert.ok(after[0]>0&&after[0]+after[1]<100);
 const domain=zoomed.context.baselinePlotDomain([.3,.3],true);
 assert.ok(domain.low<.3&&domain.high>.3);
 assert.equal(domain.high-domain.low>0,true);
 const empty=zoomed.context.baselinePlotDomain([],true);
 assert.equal(empty.low,0);assert.equal(empty.high,1);
 const single=render([run('only',.3)],[run('only',.3)],{},'test',true);
 assert.match(single.html,/left:50%/);
 assert.doesNotMatch(single.html,/attempt-range/);
});

test('latest row never borrows variance from a different baseline configuration',()=>{
 const records=[run('run-1',.2),run('run-2',.4),run('run-3',.6)];
 const result=render(records,records,{baseline_repetitions:[repetition(records.slice(0,2))]});
 assert.match(result.html,/data-baseline-run="run-3"/);
 assert.match(result.html,/class="baseline-score">60.00%/);
 assert.doesNotMatch(result.html,/has-variance|attempt-range/);
});

test('baseline plots handle absent scores, trial coverage, dates, and nonstandard score axes',()=>{
 const missing=run('unknown',null),known=run('known',2);
 missing.run.model='provider/unknown';
 known.tasks=[{reward:1},{reward:null}];
 known.date={label:'Submitted',text:'2026-10-29'};
 const result=render([missing,known],[missing,known]);
 assert.match(result.html,/class="baseline-score">—/);
 assert.match(result.html,/class="baseline-coverage"[^>]*>1\/2/);
 assert.match(result.html,/Submitted 2026-10-29 UTC/);
 assert.match(result.note,/0.00%–200.00%/);
 const negative=run('negative',-1),group=repetition([negative,known]);
 group.stats={n:2,mean:-.5,variance:1,sd:1};
 assert.match(render([negative,known],[negative,known],{baseline_repetitions:[group]}).html,/attempt-range[^>]*left:0%/);
});
