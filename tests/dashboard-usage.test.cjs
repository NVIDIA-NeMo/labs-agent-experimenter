// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {usageTotal,usageCost,usageDollars,usageAtSelection}=require('../experiments/dashboard/usage.js');
const selectionFixture=()=>({run:{model:'openai/openai/gpt-5.6-terra'},optimization:{winner:'a',candidates:[
 {id:'base',round:0,evaluations:{validation:{score:.2}}},
 {id:'a',round:1,evaluations:{validation:{score:.6}}},
 {id:'b',round:2,evaluations:{validation:{score:.5},test:{score:1}}},
]},usage:{rows:[
 {id:'baseline',candidate:'base',generation:0,stage:'validation',input_tokens:100,output_tokens:10},
 {id:'winner',candidate:'a',generation:1,stage:'validation',input_tokens:200,output_tokens:20},
 {id:'later',candidate:'b',generation:2,stage:'validation',input_tokens:300,output_tokens:30},
 {id:'parent-train',candidate:'base',generation:0,stage:'train',input_tokens:400,output_tokens:40},
 {id:'optimizer',generation:1,stage:'autosaddler optimizer',input_tokens:500,output_tokens:50},
 {id:'test',candidate:'a',generation:1,stage:'winner test',input_tokens:600,output_tokens:60},
 {id:'reference',stage:'validation',reference:true,input_tokens:700,output_tokens:70},
]}});
test('selected-agent usage partitions the ledger without dating optimizer or parent training',()=>{
 const record=selectionFixture(),original=JSON.stringify(record),d=usageAtSelection(record);
 assert.equal(d.candidate.id,'a');assert.equal(usageTotal(d.through).total_tokens,330);
 assert.deepEqual(d.after.map(r=>r.id),['later']);assert.deepEqual(d.unattributed.map(r=>r.id),['parent-train','optimizer']);
 assert.deepEqual(d.excluded.map(r=>r.id),['test']);assert.equal(d.full.length,6);
 assert.equal(JSON.stringify(record),original);
});
test('recorded winner takes precedence over best score; fallback never uses test',()=>{
 const r=selectionFixture();r.optimization.winner='base';assert.equal(usageAtSelection(r).candidate.id,'base');
 delete r.optimization.winner;assert.equal(usageAtSelection(r).candidate.id,'a');
 r.optimization.candidates[2].evaluations.validation.score=.6;assert.equal(usageAtSelection(r).candidate.id,'a');
});
test('recovered execution coordinates override candidate creation generations',()=>{
 const r=selectionFixture();r.usage.budget_attribution={source:'verified cycles'};
 r.usage.rows[3].budget_generation=2;
 const d=usageAtSelection(r);assert.deepEqual(d.after.map(r=>r.id),['later','parent-train']);
 assert.equal(d.unattributed.length,1);
});
test('selected validation snapshots replace, not add to, reconstructed ledger usage',()=>{
 const r=selectionFixture();r.optimization.candidates[1].evaluations.validation.budget_checkpoint={version:1,captured_at:'2026-10-08T01:00:00Z',evaluation:{entries:2,covered:2,input_tokens:300,output_tokens:30},optimizer_models:{model:{input_tokens:1000,output_tokens:100}}};
 const d=usageAtSelection(r);assert.equal(d.snapshot,true);assert.equal(d.through.length,2);assert.equal(usageTotal(d.through).total_tokens,1430);
});
test('missing selected usage is unavailable rather than zero, and baseline-only runs have no target',()=>{
 const r=selectionFixture();delete r.usage;const d=usageAtSelection(r);assert.equal(d.through.length,0);assert.equal(usageTotal(d.through).total_tokens,null);
 assert.equal(usageAtSelection({}).candidate,undefined);
});
test('selection accounting deduplicates ledger identities',()=>{
 const r=selectionFixture();r.usage.rows.push({...r.usage.rows[0]});assert.equal(usageAtSelection(r).through.length,2);
});
test('dollar amounts round only for display and preserve missing values',()=>{
 assert.equal(usageDollars(926.71314185),'$926.71');
 assert.equal(usageDollars(136.49),'$136.49');
 assert.equal(usageDollars(136.5),'$136.50');
 assert.equal(usageDollars(0),'$0.00');
 assert.equal(usageDollars(null),'—');
});
test('cost estimates use listed rates and count cached input only once',()=>{
 const row={id:'deepseek',model:'openai/nvidia/deepseek-ai/deepseek-v4-flash',input_tokens:1e6,cache_tokens:250000,output_tokens:1e6};
 const result=usageCost([row,row,{...row,id:'reference',reference:true}]);
 assert.ok(Math.abs(result.low-.71325)<1e-12);
 assert.equal(result.low,result.high);assert.equal(result.priced,1);assert.equal(result.observed,1);
});
test('unknown or invalid cache counts produce bounds rather than assuming free or uncached input',()=>{
 for(const cache_tokens of [undefined,null,-1,2e6]){
  const result=usageCost([{id:'x',model:'openai/openai/gpt-5.6-terra',input_tokens:1e6,output_tokens:1e6,cache_tokens}]);
  assert.ok(Math.abs(result.low-12.2)<1e-12);assert.ok(Math.abs(result.high-14)<1e-12);
  assert.equal(result.unknownCache,1);
 }
});
test('Azure Terra uses the OpenAI list price because Azure publishes no matching rate',()=>{
 const row={id:'terra',input_tokens:1e6,cache_tokens:250000,output_tokens:1e6};
 const azure=usageCost([{...row,model:'openai/azure/openai/gpt-5.6-terra'}]);
 const openai=usageCost([{...row,model:'openai/openai/openai/gpt-5.6-terra'}]);
 assert.ok(Math.abs(azure.low-13.55)<1e-12);
 assert.equal(azure.low,azure.high);assert.equal(azure.priced,1);
 assert.deepEqual(azure.unpricedModels,[]);
 assert.ok(Math.abs(openai.low-13.55)<1e-12);
});
test('Platform references and native Codex model names resolve to their provider rates',()=>{
 for(const [alias,canonical] of [
  ['default/openai-openai-gpt-5-6-terra','openai/openai/gpt-5.6-terra'],
  ['default/openai-openai-gpt-5-6-luna','openai/openai/gpt-5.6-luna'],
  ['default/openai-openai-gpt-5-6-sol','openai/openai/gpt-5.6-sol'],
  ['default/openai-openai-gpt-6-astra','openai/openai/gpt-6-astra'],
  ['openai/openai/openai/gpt-5.6-sol','openai/openai/gpt-5.6-sol'],
  ['openai/openai/openai/gpt-6-astra','openai/openai/gpt-6-astra'],
  ['default/azure-openai-gpt-5-6-terra','azure/openai/gpt-5.6-terra'],
  ['default/azure-openai-gpt-5-6-sol','azure/openai/gpt-5.6-sol'],
  ['gpt-5.6-terra','openai/openai/gpt-5.6-terra'],
 ]){
  const row={id:'phase',input_tokens:75552981,cache_tokens:69561344,output_tokens:418552};
  assert.deepEqual(usageCost([{...row,model:alias}]),usageCost([{...row,model:canonical}]),alias);
 }
});
test('GAIA2 recorded optimizer phases are included in the cost estimate',()=>{
 const fs=require('node:fs');
 const record=JSON.parse(fs.readFileSync(require('node:path').join(__dirname,'../experiments/results/gaia2/20260928T175451Z-gaia2-nooa-deepseek-v4-flash-autosaddler-6fbf580b/result.json')));
 const rows=record.usage.rows.filter(row=>row.source==='AutoSaddler Codex phase JSON');
 const cost=usageCost(rows);
 assert.equal(rows.length,52);
 assert.equal(cost.priced,52);
 assert.deepEqual(cost.unpricedModels,[]);
 assert.ok(Math.abs(cost.low-30.9181668)<1e-8);
});
test('published DABStep Codex control includes the native app-server cumulative usage',()=>{
 const fs=require('node:fs'),path=require('node:path');
 const record=JSON.parse(fs.readFileSync(path.join(__dirname,'../experiments/results/dabstep/20261001T153753Z-dabstep-langchain-deepseek-codex-e61ecb92/result.json')));
 const rows=record.usage.rows.filter(row=>row.stage==='coding-agent');
 assert.equal(rows.length,1);
 assert.equal(rows[0].total_tokens,199396455);
 assert.equal(rows[0].cache_tokens,199049385);
 assert.equal(usageCost(rows).priced,1);
 assert.ok(usageCost(rows).low>30);
 assert.ok(!record.usage.rows.some(row=>row.stage==='unattributed evaluation'));
});
test('OpenAI Sol and Astra use OpenAI list prices, which Azure Sol reuses',()=>{
 const row={id:'phase',input_tokens:1e6,cache_tokens:250000,output_tokens:1e6};
 assert.equal(usageCost([{...row,model:'default/openai-openai-gpt-5-6-sol'}]).low,23.1);
 assert.equal(usageCost([{...row,model:'default/openai-openai-gpt-6-astra'}]).low,57.75);
 assert.ok(Math.abs(usageCost([{...row,model:'azure/openai/gpt-5.6-sol'}]).low-23.1)<1e-12);
});
test('every published ledger model is priced or has an explicit reason for unavailable pricing',()=>{
 const fs=require('node:fs'),path=require('node:path');
 const root=path.join(__dirname,'../experiments/results');
 for(const benchmark of fs.readdirSync(root,{withFileTypes:true}).filter(entry=>entry.isDirectory())){
  for(const run of fs.readdirSync(path.join(root,benchmark.name),{withFileTypes:true}).filter(entry=>entry.isDirectory())){
   const file=path.join(root,benchmark.name,run.name,'result.json');
   if(!fs.existsSync(file))continue;
   const record=JSON.parse(fs.readFileSync(file));
   const reasons=record.usage?.unpriced_model_reasons||{};
   const result=usageCost(record.usage?.rows||[]);
   assert.deepEqual(result.unpricedModels,Object.keys(reasons).sort(),file);
   for(const [model,reason] of Object.entries(reasons)){
    assert.ok(typeof reason==='string'&&reason.trim().length>10,file);
    assert.equal(usageCost((record.usage?.rows||[]).filter(row=>row.model===model)).priced,0,file);
   }
  }
 }
});
test('baseline split summaries show costs without inventing a unique run total',()=>{
 const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
 const nodes=new Map();
 const document={querySelector(){return {insertAdjacentHTML(){}};},getElementById(id){
  if(!nodes.has(id))nodes.set(id,{innerHTML:'',insertAdjacentHTML(){}});
  return nodes.get(id);
 }};
 const context={document,esc:String};vm.createContext(context);
 const script=path.resolve(__dirname,'../experiments/dashboard/usage.js');
 vm.runInContext(fs.readFileSync(script,'utf8'),context,{filename:`file://${script}`});
 context.record={run:{model:'openai/openai/gpt-5.6-terra'},results:{splits:{validation:{tokens:{input_tokens:1e6,cache_tokens:250000,output_tokens:1e6}},test:{tokens:{input_tokens:1e6,cache_tokens:250000,output_tokens:1e6}}}}};
 vm.runInContext('renderUsage(record)',context);
 const html=nodes.get('usage').innerHTML;
 assert.match(html,/costs below are per split and must not be summed/);
 assert.equal((html.match(/\$13\.55/g)||[]).length,2);
 assert.match(html,/2026-10-30/);
 assert.doesNotMatch(html,/Estimated cost of recorded, priced usage/);
 context.record.optimization={winner:'a',candidates:[{id:'a',round:1,evaluations:{validation:{score:.5}}}]};
 context.record.usage={rows:[{id:'phase',candidate:'a',generation:1,stage:'validation',model:'gpt-5.6-terra',input_tokens:1e6,cache_tokens:250000,output_tokens:1e6}]};
 vm.runInContext('renderUsage(record)',context);
 assert.match(nodes.get('usage').innerHTML,/Estimated cost of recorded, priced usage: <strong>\$13\.55/);
});
test('Azure Sol uses listed rates and cached-input discounts for both route spellings',()=>{
 for(const model of ['azure/openai/gpt-5.6-sol','openai/azure/openai/gpt-5.6-sol']){
  const result=usageCost([{id:'sol',model,input_tokens:1e6,cache_tokens:250000,output_tokens:1e6}]);
  assert.ok(Math.abs(result.low-23.1)<1e-12);
  assert.equal(result.low,result.high);assert.equal(result.priced,1);assert.deepEqual(result.unpricedModels,[]);
 }
});
test('DataSpace selected run prices every recorded usage entry',()=>{
 const fs=require('node:fs'),path=require('node:path');
 const record=JSON.parse(fs.readFileSync(path.join(__dirname,'../experiments/results/dataspace/20260913T174827Z-dataspace-nooa-experimenter-qwen3-5-397b-a17b-v1-4f2afad7/result.json')));
 const cost=usageCost(record.usage.rows);
 assert.equal(cost.priced,cost.observed);assert.deepEqual(cost.unpricedModels,[]);assert.ok(cost.low>7);
 const qwen=usageCost(record.usage.rows.filter(r=>r.model==='openai/nvidia/qwen/qwen3-5-397b-a17b'));
 assert.equal(qwen.priced,583);assert.ok(Math.abs(qwen.low-247.9482747)<1e-7);assert.equal(qwen.low,qwen.high);
});
test('unpriced providers and model versions are not silently mapped to other rates',()=>{
 for(const model of ['openai/azure/openai/gpt-5.6-luna','openai/deepseek-ai/DeepSeek-V4-Flash-0731']){
  const result=usageCost([{id:'x',model,input_tokens:1e6,output_tokens:1e6}]);
  assert.equal(result.low,null);assert.equal(result.priced,0);assert.deepEqual(result.unpricedModels,[model]);
 }
});
test('known zero rates remain zero while missing usage stays unavailable',()=>{
 const {rates}=require('../experiments/dashboard/usage.js').usagePricing;
 rates['example/free-model']=[0,0,0];
 try{
  const row={id:'free',model:'example/free-model',input_tokens:1e6,output_tokens:1e6};
  assert.equal(usageCost([row]).low,0);assert.equal(usageCost([row]).high,0);
  assert.equal(usageCost([{...row,output_tokens:null}]).low,null);
  const partial=usageCost([row,{id:'missing',model:row.model}]);
  assert.equal(partial.low,0);assert.equal(partial.priced,1);assert.equal(partial.observed,2);
 }finally{delete rates['example/free-model'];}
});
test('costs aggregate OpenAI aliases but exclude shared baseline references',()=>{
 const rows=['openai/openai/gpt-5.6-luna','openai/openai/openai/gpt-5.6-luna'].map((model,id)=>({id,model,input_tokens:1e6,cache_tokens:1e6,output_tokens:1e6}));
 assert.ok(Math.abs(usageCost(rows).low-2.44)<1e-12);
 assert.equal(usageCost(rows.map(row=>({...row,reference:true}))).low,null);
});
test('duplicate executions and cached input do not inflate totals',()=>{
 const trial={id:'same',input_tokens:100,output_tokens:10,cache_tokens:50};
 assert.deepEqual(usageTotal([trial,trial]),{input_tokens:100,output_tokens:10,cache_tokens:50,total_tokens:110,cache_covered:1,cache_percent:50,cached_input:50,uncached_input:50,unknown_cache_input:0,covered:1,observed:1});
});
test('missing usage stays unknown and reduces coverage',()=>{
 assert.equal(usageTotal([{id:'unknown'}]).total_tokens,null);
 const result=usageTotal([{id:'known',input_tokens:0,output_tokens:0},{id:'unknown'}]);
 assert.equal(result.total_tokens,0);assert.equal(result.covered,1);assert.equal(result.observed,2);
});
test('cache percentage uses matched counts and bars partition input without double counting',()=>{
 const result=usageTotal([
  {id:'cached',input_tokens:100,output_tokens:10,cache_tokens:40},
  {id:'zero',input_tokens:100,output_tokens:10,cache_tokens:0},
  {id:'missing',input_tokens:800,output_tokens:10},
 ]);
 assert.equal(result.cache_percent,20);
 assert.equal(result.cache_covered,2);
 assert.equal(result.observed,3);
 assert.equal(result.cached_input,40);
 assert.equal(result.uncached_input,160);
 assert.equal(result.unknown_cache_input,800);
 assert.equal(result.cached_input+result.uncached_input+result.unknown_cache_input,result.input_tokens);
 assert.equal(result.total_tokens,1030);
});
test('unknown, zero input and invalid cache counts do not invent a cache percentage',()=>{
 for(const row of [{id:'unknown'},{id:'zero',input_tokens:0,cache_tokens:0},{id:'invalid',input_tokens:10,cache_tokens:20}]){
  assert.equal(usageTotal([row]).cache_percent,null);
 }
 assert.equal(usageTotal([{id:'zero',input_tokens:0,cache_tokens:0}]).cache_covered,1);
 assert.equal(usageTotal([{id:'invalid',input_tokens:10,cache_tokens:20}]).unknown_cache_input,10);
});
