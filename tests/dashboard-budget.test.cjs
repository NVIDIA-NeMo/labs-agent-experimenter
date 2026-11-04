// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {analyze}=require('../experiments/dashboard/budget.js');
const candidate=(id,round,score)=>({id,round,evaluations:{validation:{score}}});
const row=(id,candidate,generation,extra={})=>({id,trial_id:id,candidate,generation,stage:'validation',input_tokens:100,output_tokens:10,cache_tokens:20,model:'openai/nvidia/deepseek-ai/deepseek-v4-flash',...extra});
const fixture=()=>({optimization:{baseline:'base',candidates:[candidate('base',0,.2),candidate('a',1,.5),candidate('b',2,.3)]},usage:{rows:[row('zero','base',0),row('one','a',1),row('two','b',2)]}});
const evaluate=(record,metric='tokens')=>analyze(record,{metric,scope:'evaluation'});
test('GAIA2 AutoSaddler recovers the published nineteen rounds while excluding DAG continuation',()=>{
 const fs=require('node:fs'),path=require('node:path');
 const record=JSON.parse(fs.readFileSync(path.join(__dirname,'../experiments/results/gaia2/20260928T175451Z-gaia2-nooa-deepseek-v4-flash-autosaddler-6fbf580b/result.json')));
 const d=analyze(record,{scope:'all'});
 assert.equal(d.mode,'curve');assert.equal(d.points.length,19);assert.equal(d.unattributed,0);
 assert.deepEqual(d.points.map(p=>p.round),Array.from({length:19},(_,i)=>i));
 assert.equal(d.points.at(-1).candidate,'agent-18');
 assert.equal(d.points.at(-1).tokens,d.optimization.tokens);
 assert.equal(record.usage.rows.filter(r=>r.stage==='validation').length,13*65);
 assert.ok(record.usage.rows.every(r=>r.budget_generation===undefined||r.budget_generation<=18));
 assert.equal(d.heldout.entries,300);
});
const timelineFixture=()=>{
 const r=fixture();
 r.usage.checkpoint_provenance={kind:'reconstructed-completion-times',note:'Baseline re-evaluated after the first candidate.'};
 r.usage.rows.push(row('optimizer',null,null,{stage:'optimizer'}));
 r.usage.budget_checkpoints=[
  {candidate:'a',round:1,observed_at:'2026-10-01T01:00:00Z',tasks:1,rows:[row('eval',null,null),row('optimizer',null,null,{stage:'optimizer'})]},
  {candidate:'base',round:0,observed_at:'2026-10-01T02:00:00Z',tasks:2,rows:[row('eval',null,null,{input_tokens:200}),row('optimizer',null,null,{stage:'optimizer',input_tokens:200})]},
  {candidate:'b',round:2,observed_at:'2026-10-01T03:00:00Z',tasks:3,rows:[row('eval',null,null,{input_tokens:300}),row('optimizer',null,null,{stage:'optimizer',input_tokens:300})]},
 ];return r;
};
test('completion-time checkpoints respect actual observation order and keep a later baseline out of earlier incumbents',()=>{
 const r=timelineFixture();r.optimization.candidates[0].evaluations.validation.score=.8;
 const d=analyze(r,{scope:'all'});
 assert.equal(d.mode,'reconstructed');
 assert.deepEqual(d.points.map(p=>[p.round,p.candidate,p.x]),[[1,'a',220],[0,'base',420],[2,'base',620]]);
 assert.equal(d.unattributed,1);assert.match(d.warnings.join(' '),/Baseline re-evaluated/);
 assert.deepEqual(analyze(r,{scope:'evaluation'}).points.map(p=>p.x),[110,210,310]);
 assert.deepEqual(analyze(r,{metric:'tasks'}).points.map(p=>p.x),[1,2,3]);
 assert.ok(analyze(r,{metric:'cost',scope:'all'}).points.every(p=>p.x>0));
});
test('incomplete or decreasing checkpoint evidence preserves the endpoint fallback',()=>{
 for(const change of [
  r=>r.usage.budget_checkpoints.pop(),
  r=>r.usage.budget_checkpoints[1].candidate='unknown',
  r=>r.usage.budget_checkpoints[1].observed_at='invalid',
  r=>r.usage.budget_checkpoints[1].rows=[],
 ]){
  const r=timelineFixture();change(r);
  assert.equal(analyze(r,{scope:'all'}).mode,'endpoint');
 }
});
test('Terra consolidation reconstructs its validation timeline and reconciles the final checkpoint to the run budget',()=>{
 const fs=require('node:fs'),path=require('node:path');
 const record=JSON.parse(fs.readFileSync(path.join(__dirname,'../experiments/results/dabstep/20261001T085830Z-dabstep-langchain-deepseek-v4-flash-terra-consolidation-fc9b95f9/result.json')));
 for(const metric of ['tokens','cost','tasks']){
  const d=analyze(record,{scope:'all',metric});
  assert.equal(d.mode,'reconstructed');assert.equal(d.points.length,49);
  assert.ok(d.points.every((p,i)=>!i||p.x>=d.points[i-1].x));
  const final=metric==='cost'?d.optimization.cost.low:metric==='tokens'?d.optimization.tokens:d.optimization.tasks;
  assert.ok(Math.abs(d.points.at(-1).x-final)<1e-6);
  assert.notEqual(d.points[0].candidate,record.optimization.baseline);
  assert.ok(d.points.findIndex(p=>p.round===0)>20);
  assert.equal(d.uncertain,0);
  assert.doesNotMatch(d.warnings.join(' '),/no comparable generation checkpoint|no matching execution ledger/);
 }
});
test('verified optimizer rounds join the curve without inferring rounds from optimizer iteration alone',()=>{
 const r=fixture();r.usage.rows.push(row('optimizer',null,1,{stage:'optimizer',budget_generation:1}));
 assert.equal(analyze(r,{scope:'all'}).mode,'endpoint');
 r.usage.budget_attribution={source:'pinned DAG'};
 const result=analyze(r,{scope:'all'});
 assert.equal(result.mode,'curve');
 assert.deepEqual(result.points.map(p=>p.x),[110,330,440]);
});
test('published DABStep AutoSaddler has round checkpoints and separate held-out trial usage',()=>{
 const fs=require('node:fs'),path=require('node:path');
 const record=JSON.parse(fs.readFileSync(path.join(__dirname,'../experiments/results/dabstep/20261002T142142Z-dabstep-langchain-deepseek-v4-flash-autosaddler-b98aad9b/result.json')));
 const result=analyze(record,{scope:'all'});
 assert.equal(result.mode,'curve');
 assert.equal(result.points.length,100);
 assert.equal(result.unattributed,0);
 assert.equal(result.heldout.entries,394);
 assert.equal(result.heldout.cost.priced,393);
 assert.ok(Math.abs(result.heldout.cost.low-5.06521343)<1e-8);
 assert.ok(result.points.every((p,i)=>!i||p.x>=result.points[i-1].x));
 assert.doesNotMatch(result.warnings.join(' '),/no matching execution ledger|no comparable generation/);
});
test('optimization costs include optimizer phases and keep held-out costs separate in either scope',()=>{
 const fs=require('node:fs'),path=require('node:path');
 const record=JSON.parse(fs.readFileSync(path.join(__dirname,'../experiments/results/gaia2/20260928T175451Z-gaia2-nooa-deepseek-v4-flash-autosaddler-6fbf580b/result.json')));
 for(const scope of ['evaluation','all']){
  const result=analyze(record,{metric:'cost',scope});
  assert.ok(Math.abs(result.optimization.cost.low-162.54048151)<1e-8);
  assert.ok(Math.abs(result.heldout.cost.low-24.99919177)<1e-8);
  assert.equal(result.optimization.cost.priced,1421);
  assert.equal(result.heldout.cost.priced,300);
 }
});
test('efficiency panel opens with optimizer included and labels separate optimization and test costs',()=>{
 const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
 const nodes=new Map();
 const document={getElementById(id){
  if(!nodes.has(id))nodes.set(id,{value:id==='budget-metric'?'tokens':id==='budget-score'?'score':'evaluation',innerHTML:'',insertAdjacentHTML(position,html){this.innerHTML+=html;}});
  return nodes.get(id);
 }};
 const usage=require('../experiments/dashboard/usage.js');
 const context={document,usageCost:usage.usageCost,usageDollars:usage.usageDollars,esc:String,pct:String,analysisButton:String,bindAnalysis(){}};
 vm.createContext(context);
 const script=path.resolve(__dirname,'../experiments/dashboard/budget.js');
 vm.runInContext(fs.readFileSync(script,'utf8'),context,{filename:`file://${script}`});
 context.record=JSON.parse(fs.readFileSync(path.join(__dirname,'../experiments/results/gaia2/20260928T175451Z-gaia2-nooa-deepseek-v4-flash-autosaddler-6fbf580b/result.json')));
 vm.runInContext('renderOptimizationBudget(record)',context);
 assert.equal(nodes.get('budget-scope').value,'all');
 assert.match(nodes.get('budget-summary').innerHTML,/optimization cost \(evaluations \+ optimizer\): <strong>\$162\.54/);
 assert.match(nodes.get('budget-summary').innerHTML,/Held-out testing: <strong>\$25\.00/);
 context.record=JSON.parse(fs.readFileSync(path.join(__dirname,'../experiments/results/dabstep/20261002T142142Z-dabstep-langchain-deepseek-v4-flash-autosaddler-b98aad9b/result.json')));
 vm.runInContext('renderOptimizationBudget(record)',context);
 assert.equal(nodes.get('budget-metric').value,'tokens');
 assert.match(nodes.get('budget-summary').innerHTML,/46 timed-out evaluations have no saved token counts/);
 assert.match(nodes.get('budget-summary').innerHTML,/Held-out testing: <strong>\$5\.07/);
 context.record=JSON.parse(fs.readFileSync(path.join(__dirname,'../experiments/results/dabstep/20261001T085830Z-dabstep-langchain-deepseek-v4-flash-terra-consolidation-fc9b95f9/result.json')));
 vm.runInContext('renderOptimizationBudget(record)',context);
 assert.match(nodes.get('budget-plot').innerHTML,/Checkpoints reconstructed from recorded trial and optimizer completion times/);
 assert.match(nodes.get('budget-plot').innerHTML,/Observed 2026-09-28/);
 for(const suffix of ['d7b12cfa','6c44aece']){
  const root=path.join(__dirname,'../experiments/results/gaia2');
  const folder=fs.readdirSync(root).find(name=>name.endsWith(suffix));
  context.record=JSON.parse(fs.readFileSync(path.join(root,folder,'result.json')));
  vm.runInContext('renderOptimizationBudget(record)',context);
  assert.equal(nodes.get('budget-scope').value,'evaluation');
  assert.match(nodes.get('budget-summary').innerHTML,/Opened on recorded evaluation checkpoints/);
  assert.match(nodes.get('budget-summary').innerHTML,/Optimizer spending is included in the optimization cost above/);
  assert.match(nodes.get('budget-plot').innerHTML,/Checkpoint values \((7|16)\)/);
 }
});
test('budget checkpoints retain best-so-far validation and include losing evaluations',()=>{
 const r=fixture();r.usage.budget_attribution={source:'original cycles'};r.usage.rows.push(row('smoke','b',2,{stage:'smoke/subset',budget_generation:2}));
 const d=evaluate(r);
 assert.deepEqual(d.reasons,[]);
 assert.deepEqual(d.points.map(p=>[p.round,p.candidate,p.score,p.x]),[[0,'base',.2,110],[1,'a',.5,220],[2,'a',.5,440]]);
 assert.equal(d.baseline,.2);
});
test('cached input and reasoning tokens are not double counted',()=>{
 const r=fixture();r.usage.rows[0].reasoning_tokens=8;
 assert.equal(evaluate(r).summary.tokens,330);
 const cost=evaluate(r,'cost');assert.deepEqual(cost.reasons,[]);
 assert.ok(Math.abs(cost.points.at(-1).x-3*(80*.15+20*.003+10*.6)/1e6)<1e-12);
});
test('holdouts and shared references never enter the optimization budget',()=>{
 const r=fixture();r.usage.rows.push(row('test','a',1,{stage:'submitted test'}),row('baseline-test','base',0,{stage:'baseline test'}),row('reference','base',0,{reference:true}));
 assert.equal(evaluate(r).summary.tokens,330);assert.equal(evaluate(r).excluded,2);
 r.optimization.candidates[2].evaluations.test={score:1};
 assert.equal(evaluate(r).points.at(-1).score,.5);
});
test('deduplicate ledger rows and count repeated executions rather than task IDs',()=>{
 const r=fixture();r.usage.rows.push({...r.usage.rows[1]},row('retry','a',1));
 assert.equal(evaluate(r,'tasks').summary.tasks,4);
 assert.equal(evaluate(r).summary.tokens,440);
});
test('distinct execution IDs remain distinct even when a legacy trial name repeats',()=>{
 const r=fixture();r.usage.rows.push(row('retry','a',1,{trial_id:'one'}));
 assert.equal(analyze(r,{metric:'tasks'}).summary.tasks,4);
});
test('committed trial recovery cannot reintroduce explicitly referenced baseline usage',()=>{
 const r=fixture();r.usage.rows[0].reference=true;
 r.optimization.candidates[0].evaluations.validation.tasks=[{trial_id:'zero',usage:{input_tokens:100,output_tokens:10}}];
 const d=analyze(r);assert.equal(d.recovered,0);assert.equal(d.summary.tokens,220);
});
test('unallocated optimizer spend gives an endpoint, evaluation-only is the default curve',()=>{
 const r=fixture();r.usage.rows.push(row('optimizer',null,1,{stage:'autosaddler optimizer',trial_id:null}));
 const combined=analyze(r,{scope:'all'});assert.equal(combined.points.length,1);assert.equal(combined.unattributed,1);assert.equal(combined.mode,'endpoint');assert.equal(combined.points[0].x,440);
 assert.equal(evaluate(r).points.length,3);assert.equal(analyze(r,{metric:'tasks'}).points.length,3);
 assert.equal(analyze(fixture()).points.length,3);
});
test('missing tokens, prices and cache counts produce labeled partial budgets',()=>{
 const r=fixture();r.usage.rows[0].output_tokens=null;
 assert.equal(evaluate(r).points.length,2);assert.equal(evaluate(r).summary.tokens,220);assert.match(evaluate(r).warnings.join(' '),/lower bound/);
 assert.equal(evaluate(r,'tasks').points.length,3);
 r.usage.rows[0].output_tokens=10;r.usage.rows[0].model='unknown';
 assert.equal(evaluate(r,'cost').points.length,2);assert.equal(evaluate(r).points.length,3);
 r.usage.rows[0].model=r.usage.rows[1].model;r.usage.rows[0].cache_tokens=null;
 assert.equal(evaluate(r,'cost').points.length,3);assert.ok(evaluate(r,'cost').summary.cost.high>evaluate(r,'cost').summary.cost.low);
});
test('unknown chronology produces a final score point rather than a fabricated trajectory',()=>{
 for(const change of [{generation:null},{candidate:'missing'},{generation:99},{stage:'unattributed evaluation'},{stage:'train'}]){
  const r=fixture();Object.assign(r.usage.rows[1],change);
  assert.equal(evaluate(r).points.length,1,JSON.stringify(change));assert.equal(evaluate(r).mode,'endpoint');assert.equal(evaluate(r).points[0].score,.5);
 }
});
test('empty ledgers report unavailable totals, not zero budget',()=>{
 const r=fixture();delete r.usage;
 const d=evaluate(r);assert.equal(d.summary.tokens,null);assert.equal(d.summary.tasks,null);assert.equal(d.summary.cost.low,null);assert.equal(d.points.length,0);
});
test('zero validation scores and zero-price models remain valid',()=>{
 const {rates}=require('../experiments/dashboard/usage.js').usagePricing;
 rates['example/free-model']=[0,0,0];
 try{
  const r=fixture();r.optimization.candidates.forEach(c=>c.evaluations.validation.score=0);
  r.usage.rows.forEach(row=>row.model='example/free-model');
  const d=evaluate(r,'cost');assert.deepEqual(d.reasons,[]);assert.equal(d.points.length,3);assert.ok(d.points.every(p=>p.x===0&&p.score===0));
 }finally{delete rates['example/free-model'];}
});
test('published AutoSaddler iteration accounting is not mistaken for candidate generations',()=>{
 const fs=require('node:fs'),path=require('node:path'),root=path.join(__dirname,'../experiments/results/dataspace');
 const folder=fs.readdirSync(root).find(f=>f.endsWith('eaa26f96'));
 const r=JSON.parse(fs.readFileSync(path.join(root,folder,'result.json')));
 const d=analyze(r,{scope:'all'});assert.equal(d.points.length,1);assert.equal(d.mode,'endpoint');assert.ok(d.unattributed>0);assert.ok(d.optimizer.tokens>0);assert.ok(d.evaluation.tokens>0);
});
test('reused baseline score does not require a new execution or invent a zero-cost trial',()=>{
 const r=fixture();r.usage.rows.shift();
 const d=analyze(r);assert.equal(d.mode,'curve');assert.equal(d.baseline,.2);assert.deepEqual(d.points.map(p=>p.x),[110,220]);
});
test('committed validation trial identities recover executions, not absent token counts',()=>{
 const r=fixture();r.usage.rows.splice(1,1);
 r.optimization.candidates[1].evaluations.validation.tasks=[{trial_id:'one'}];
 const d=analyze(r,{metric:'tasks'});assert.equal(d.recovered,1);assert.equal(d.mode,'curve');assert.equal(d.points.at(-1).x,3);
 assert.equal(analyze(r).summary.tokens,220);
 assert.equal(r.usage.rows.length,2,'analysis must not mutate the committed record');
});
test('explicit legacy trial token counts can be recovered without manufacturing cache counts',()=>{
 const r=fixture();r.run={model:r.usage.rows[0].model};r.usage.rows.splice(1,1);
 r.optimization.candidates[1].evaluations.validation.tasks=[{trial_id:'one',input_tokens:100,output_tokens:10}];
 const d=analyze(r);assert.equal(d.summary.tokens,330);assert.equal(d.summary.covered,3);assert.ok(d.summary.cost.unknownCache);
});
test('unknown splits are excluded from budget, not silently treated as optimization work',()=>{
 const r=fixture();r.usage.rows.push(row('unknown',null,null,{stage:'unattributed evaluation',input_tokens:999}));
 const d=analyze(r);assert.equal(d.uncertain,1);assert.equal(d.summary.tokens,330);assert.equal(d.points.length,3);
});
test('explicit historical budget coordinates do not conflate parent generation and execution time',()=>{
 const r=fixture();r.usage.budget_attribution={source:'original cycles'};
 r.usage.rows.push(row('later-training','base',0,{stage:'train',budget_generation:2}));
 assert.deepEqual(analyze(r).points.map(p=>p.x),[110,220,440]);
});
test('parent training cannot be dated from the parent creation generation',()=>{
 const r=fixture();r.usage.rows.push(row('later-training','base',0,{stage:'train'}));
 const d=analyze(r);assert.equal(d.mode,'curve');assert.equal(d.summary.tokens,440);assert.equal(d.points.at(-1).x,330);assert.match(d.warnings.join(' '),/Undated training/);
});
test('validation-time cumulative snapshots include optimizer without spreading final totals',()=>{
 const r=fixture();r.run={model:r.usage.rows[0].model};
 r.usage.rows.push(row('optimizer',null,null,{stage:'optimizer',trial_id:null,input_tokens:10000}));
 r.optimization.candidates.forEach((c,i)=>c.evaluations.validation.budget_checkpoint={version:1,captured_at:`2026-10-08T0${i}:00:00Z`,evaluation:{input_tokens:100*(i+1),output_tokens:10*(i+1),cache_tokens:0,entries:i+1},optimizer_models:{model:{input_tokens:1000*i,output_tokens:10*i}}});
 const d=analyze(r,{scope:'all'});assert.equal(d.mode,'snapshots');assert.deepEqual(d.points.map(p=>p.x),[110,1230,2350]);assert.equal(d.points.at(-1).score,.5);
});
