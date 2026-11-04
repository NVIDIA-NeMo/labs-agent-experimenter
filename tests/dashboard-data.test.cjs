// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const {createDashboardData}=require('../experiments/dashboard/data.js');

test('data requests are relative, deduplicate in flight, and cache successful responses',async()=>{
 const calls=[];let resolve;
 const store=createDashboardData(path=>{calls.push(path);return new Promise(done=>resolve=done);});
 const first=store.get('data/run-hash.json'),second=store.get('data/run-hash.json');
 assert.equal(first,second);
 await Promise.resolve();assert.deepEqual(calls,['./data/run-hash.json']);
 resolve({ok:true,json:async()=>({run:{id:'a'}})});
 assert.deepEqual(await first,{run:{id:'a'}});
 assert.equal(store.get('data/run-hash.json'),first);
 assert.equal(calls.length,1);
});

test('HTTP and malformed JSON failures can be retried',async()=>{
 for(const response of [{ok:false,status:404},{ok:true,json:async()=>{throw new Error('Invalid JSON');}}]){
  let attempts=0;
  const store=createDashboardData(async()=>++attempts===1?response:{ok:true,json:async()=>[]});
  await assert.rejects(store.get('data/benchmark.json'));
  assert.deepEqual(await store.get('data/benchmark.json'),[]);
  assert.equal(attempts,2);
 }
});

function runHarness(){
 const script=fs.readFileSync(require.resolve('../experiments/dashboard/dashboard.js'),'utf8');
 const source=script.slice(script.indexOf('function stashDetail('),script.indexOf('function renderRuns('));
 const pending=new Map(),rendered=[],nodes=new Map();
 const node=()=>({children:[],append(child){this.children.push(child);},replaceChildren(){this.children=[];},setAttribute(key,value){this[key]=value;},remove(){},after(){},classList:{toggle(){}},querySelector(){return node();}});
 const context=vm.createContext({
  $:id=>{if(!nodes.has(id))nodes.set(id,node());return nodes.get(id);},
  activeRecord:null,
  document:{createElement:node,querySelector:node,querySelectorAll:()=>[]},
  currentRuns:()=>['a','b'].map(id=>({run:{id},detail_path:id})),
  dataStore:{get:id=>new Promise((resolve,reject)=>pending.set(id,{resolve,reject}))},
  renderRun:record=>rendered.push(record.run.id),
  console:{error(){}},
 });
 vm.runInContext(source,context);
 return {context,pending,rendered,nodes};
}

test('a slow run response cannot replace a newer selection',async()=>{
 const app=runHarness();
 const first=app.context.showRun('a'),second=app.context.showRun('b');
 app.pending.get('b').resolve({run:{id:'b'}});await second;
 app.pending.get('a').resolve({run:{id:'a'}});await first;
 assert.deepEqual(app.rendered,['b']);
});

test('leaving a run while loading suppresses late successes and errors',async()=>{
 for(const failed of [false,true]){
  const app=runHarness();const request=app.context.showRun('a');
  app.context.cancelRun();
  if(failed)app.pending.get('a').reject(new Error('Unavailable'));
  else app.pending.get('a').resolve({run:{id:'a'}});
  await request;assert.deepEqual(app.rendered,[]);
 }
});
