// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const script = fs.readFileSync(require.resolve('../experiments/dashboard/dashboard.js'), 'utf8');
const source = script.slice(script.indexOf('function candidateHasErrors('), script.indexOf('function selectLineageCandidate('));

function dashboard(candidates) {
 const graph = {style:{}};
 const context = vm.createContext({candidates,best:candidates[0],$:()=>graph,esc:String,pct:score=>String(score),document:{querySelectorAll:()=>[]},selectLineageCandidate:()=>{}});
 vm.runInContext(source,context);
 return {context,graph};
}

const cases = [
 ['no saved evaluations',{},false],
 ['zero reward is not an error',{evaluations:{train:{tasks:[{outcome:'failed',reward:0}]}}},false],
 ['missing score is not an error',{evaluations:{validation:{tasks:[{outcome:'missing'}]}}},false],
 ['successful trials',{evaluations:{validation:{error_count:0,tasks:[{outcome:'successful'}]}}},false],
 ['aggregate training errors',{evaluations:{train:{error_count:2}}},true],
 ['validation trial errors',{evaluations:{validation:{tasks:[{outcome:'errored'}]}}},true],
 ['test errors despite zero aggregate count',{evaluations:{test:{error_count:0,tasks:[{outcome:'errored'}]}}},true],
 ['saved subset trial errors',{smoke:[{tasks:[{outcome:'errored'}]}]},true],
 ['saved subset aggregate errors',{smoke:[{error_count:1}]},true],
];
for(const [name,candidate,expected] of cases) {
 test(name,()=>assert.equal(dashboard([]).context.candidateHasErrors(candidate),expected));
}

test('lineage marks errors without changing scores, elimination, or selection',()=>{
 const candidates = [
  {id:'base',round:0,evaluations:{validation:{score:0}}},
  {id:'child',parent:'base',round:1,killed_generation:2,evaluations:{validation:{score:.75,error_count:1}}},
  {id:'subset',parent:'base',round:1,evaluations:{validation:{score:null}},smoke:[{error_count:1}]},
 ];
 const before=JSON.stringify(candidates),{context,graph}=dashboard(candidates);
 let selected;
 const buttons=[];
 context.document.querySelectorAll=()=>[{dataset:{graphCandidate:'child'},addEventListener:(event,callback)=>buttons.push(callback)}];
 context.selectLineageCandidate=id=>{selected=id;};
 context.renderLineageGraph();
 const cards=graph.innerHTML.match(/<button\b.*?<\/button>/g);
 assert.equal(cards.length,3);
 assert.doesNotMatch(cards[0],/has-errors|Errors/);
 assert.match(cards[1],/class="graph-node eliminated has-errors"/);
 assert.match(cards[1],/Errors · Eliminated gen 2/);
 assert.match(cards[1],/Validation 0.75/);
 assert.match(cards[2],/has-errors/);
 assert.match(cards[2],/<small>Errors<\/small>/);
 assert.equal(selected,'base');
 buttons[0]();
 assert.equal(selected,'child');
 assert.equal(JSON.stringify(candidates),before);
});
