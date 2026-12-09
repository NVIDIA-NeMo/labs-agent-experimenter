// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const script=fs.readFileSync(require.resolve('../experiments/dashboard/dashboard.js'),'utf8');


test('baseline candidate evaluations use the optimizer evaluation format directly',()=>{
 const evaluation={score:.5,score_including_errors:.5,score_excluding_errors:1,error_count:1,total_trials:2,metric:'reward',aggregation:'mean over expected trials',tasks:[{id:'x',reward:1,outcome:'successful'},{id:'y',reward:null,outcome:'errored'}]};
 const input={run:{id:'baseline'},results:{splits:{test:evaluation}}};
 const normalized=new Map(),context=vm.createContext({normalized,normalizedEvaluation:value=>value});
 vm.runInContext(script.slice(script.indexOf('function normalizeRecord('),script.indexOf('records.forEach(normalizeRecord)')),context);
 context.normalizeRecord(input);
 assert.equal(normalized.get('baseline')[0].evaluations.test,evaluation);
});

test('historical baseline rewards retain standard outcome labels without changing the record',()=>{
 const input={run:{id:'legacy'},results:{splits:{test:{tasks:[0,.5,1].map(reward=>({id:String(reward),reward,outcome:'scored'}))}}}};
 const before=JSON.stringify(input),normalized=new Map(),context=vm.createContext({normalized,normalizedEvaluation:value=>value});
 vm.runInContext(script.slice(script.indexOf('function normalizeRecord('),script.indexOf('records.forEach(normalizeRecord)')),context);
 context.normalizeRecord(input);
 assert.deepEqual(Array.from(normalized.get('legacy')[0].evaluations.test.tasks,task=>task.outcome),['failed','partial','successful']);
 assert.equal(JSON.stringify(input),before);
});
