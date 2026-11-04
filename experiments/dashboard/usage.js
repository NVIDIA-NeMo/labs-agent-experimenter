// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
'use strict';
// Public provider list prices retrieved on 2026-10-30; not the rates paid for these runs.
// OpenAI: standard tier, <=272K context. Azure publishes no matching rate, so Azure routes use OpenAI list prices.
// DeepSeek: first-party off-peak rate (the model is now listed as deepseek-flash).
// Gemini: Vertex AI introductory rate until 2026-12-31; cached input assumed at 10% of input, as for Gemini 3.8 Flash.
// Nemotron and Qwen have no first-party list price; their rates are OpenRouter listings (openrouter.ai/api/v1/models).
// USD per million tokens: input, cache-read input, output. Provider routes are distinct.
const usagePricing={date:'2026-10-30',sources:[
 ['OpenAI','https://developers.openai.com/api/docs/pricing'],
 ['DeepSeek','https://api-docs.deepseek.com/quick_start/pricing'],
 ['Vertex AI','https://cloud.google.com/vertex-ai/generative-ai/pricing'],
 ['OpenRouter','https://openrouter.ai/models'],
],rates:{
 'nvidia/nvidia/nemotron-3-super-v3':[.30,.15,2.40],
 'nvidia/qwen/qwen3-5-397b-a17b':[.50,.30,3.60],
 'nvidia/deepseek-ai/deepseek-v4-flash':[.15,.003,.60],
 'openai/openai/gpt-5.6-terra':[2.00,.20,12.00],
 'azure/openai/gpt-5.6-terra':[2.00,.20,12.00],
 'azure/openai/gpt-5.6-sol':[4.00,.40,20.00],
 'openai/openai/gpt-5.6-luna':[.20,.02,1.20],
 'openai/openai/gpt-5.6-sol':[4.00,.40,20.00],
 'openai/openai/gpt-6-astra':[10.00,1.00,50.00],
 'nvidia/nvidia/nemotron-3.5-lightning':[.07,.04,.20],
 'nvidia/nvidia/nemotron-3-ultra':[.60,.12,2.40],
 'gcp/google/gemini-3.7-flash':[.75,.075,3.75],
}};
const usagePriceAliases={
 // Platform entity references retain their provider in the registered model name.
 'default/openai-openai-gpt-5-6-terra':'openai/openai/gpt-5.6-terra',
 'default/openai-openai-gpt-5-6-luna':'openai/openai/gpt-5.6-luna',
 'default/openai-openai-gpt-5-6-sol':'openai/openai/gpt-5.6-sol',
 'default/openai-openai-gpt-6-astra':'openai/openai/gpt-6-astra',
 'default/azure-openai-gpt-5-6-terra':'azure/openai/gpt-5.6-terra',
 'default/azure-openai-gpt-5-6-sol':'azure/openai/gpt-5.6-sol',
 // Native Codex phases use the SDK model name rather than a Platform reference.
 'gpt-5.6-terra':'openai/openai/gpt-5.6-terra',
 'openai/nvidia/nvidia/nemotron-3-super-v3':'nvidia/nvidia/nemotron-3-super-v3',
 'openai/nvidia/qwen/qwen3-5-397b-a17b':'nvidia/qwen/qwen3-5-397b-a17b',
 'openai/nvidia/deepseek-ai/deepseek-v4-flash':'nvidia/deepseek-ai/deepseek-v4-flash',
 'openai/openai/gpt-5.6-terra':'openai/openai/gpt-5.6-terra',
 'openai/openai/openai/gpt-5.6-terra':'openai/openai/gpt-5.6-terra',
 'openai/azure/openai/gpt-5.6-terra':'azure/openai/gpt-5.6-terra',
 'openai/azure/openai/gpt-5.6-sol':'azure/openai/gpt-5.6-sol',
 'openai/openai/gpt-5.6-luna':'openai/openai/gpt-5.6-luna',
 'openai/openai/openai/gpt-5.6-luna':'openai/openai/gpt-5.6-luna',
 'openai/openai/openai/gpt-5.6-sol':'openai/openai/gpt-5.6-sol',
 'openai/openai/openai/gpt-6-astra':'openai/openai/gpt-6-astra',
 'openai/nvidia/nvidia/nemotron-3.5-lightning':'nvidia/nvidia/nemotron-3.5-lightning',
 'openai/nvidia/nvidia/nemotron-3-ultra':'nvidia/nvidia/nemotron-3-ultra',
 'openai/gcp/google/gemini-3.7-flash':'gcp/google/gemini-3.7-flash',
};
function usageCost(rows){
 const unique=[...new Map(rows.filter(row=>!row.reference).map(row=>[row.id,row])).values()];
 const valid=value=>typeof value==='number'&&Number.isFinite(value)&&value>=0;
 let low=0,high=0,priced=0,unknownCache=0;
 const unpricedModels=new Set();
 for(const row of unique){
  const rates=usagePricing.rates[usagePriceAliases[row.model]||row.model];
  if(!rates){unpricedModels.add(row.model||'Unattributed');continue;}
  if(!valid(row.input_tokens)||!valid(row.output_tokens))continue;
  const [input,cached,output]=rates;
  const cacheKnown=valid(row.cache_tokens)&&row.cache_tokens<=row.input_tokens;
  const outputCost=row.output_tokens*output;
  if(cacheKnown){
   const cost=((row.input_tokens-row.cache_tokens)*input+row.cache_tokens*cached+outputCost)/1e6;
   low+=cost;high+=cost;
  }else{
   low+=(row.input_tokens*Math.min(input,cached)+outputCost)/1e6;
   high+=(row.input_tokens*Math.max(input,cached)+outputCost)/1e6;
   if(row.input_tokens>0&&input!==cached)unknownCache++;
  }
  priced++;
 }
 return {low:priced?low:null,high:priced?high:null,priced,observed:unique.length,unknownCache,unpricedModels:[...unpricedModels].sort()};
}
function usageTotal(rows) {
 const unique=[...new Map(rows.map(row=>[row.id,row])).values()];
 const finite=value=>typeof value==='number'&&Number.isFinite(value)&&value>=0;
 const sum=key=>{const values=unique.map(row=>row[key]).filter(finite);return values.length?values.reduce((left,right)=>left+right,0):null;};
 const input=sum('input_tokens'),output=sum('output_tokens');
 const cacheRows=unique.filter(row=>finite(row.input_tokens)&&finite(row.cache_tokens)&&row.cache_tokens<=row.input_tokens);
 const cacheInput=cacheRows.reduce((sum,row)=>sum+row.input_tokens,0),cached=cacheRows.reduce((sum,row)=>sum+row.cache_tokens,0);
 return {input_tokens:input,output_tokens:output,cache_tokens:sum('cache_tokens'),total_tokens:input===null||output===null?null:input+output,
  cache_covered:cacheRows.length,cache_percent:cacheInput>0?100*cached/cacheInput:null,
  cached_input:cached,uncached_input:cacheInput-cached,unknown_cache_input:input===null?null:input-cacheInput,
  covered:unique.filter(row=>finite(row.input_tokens)&&finite(row.output_tokens)).length,observed:unique.length};
}
function usageDollars(value){
 return value===null?'—':new Intl.NumberFormat('en-US',{style:'currency',currency:'USD',minimumFractionDigits:2,maximumFractionDigits:2}).format(value);
}
function usageAtSelection(record){
 const candidates=record.optimization?.candidates||[];
 const candidate=candidates.find(c=>c.id===record.optimization?.winner)||candidates
  .filter(c=>Number.isFinite(c.evaluations?.validation?.score)&&Number.isInteger(c.round))
  .slice().sort((a,b)=>b.evaluations.validation.score-a.evaluations.validation.score||a.round-b.round||a.id.localeCompare(b.id))[0];
 const full=[...new Map((record.usage?.rows||[]).filter(r=>!r.reference).map(r=>[r.id,r])).values()];
 const through=[],after=[],unattributed=[],excluded=[];
 const byId=new Map(candidates.map(c=>[c.id,c]));
 for(const row of full){
  if(['test','winner test','baseline test','submitted test'].includes(row.stage)){excluded.push(row);continue;}
  // Creation generations do not date parent training or whole-run optimizer totals.
  const round=record.usage?.budget_attribution&&Number.isInteger(row.budget_generation)?row.budget_generation:
   row.stage==='validation'&&byId.get(row.candidate)?.round===row.generation?row.generation:null;
  if(!candidate||!Number.isInteger(candidate.round)||!Number.isInteger(round)||round<0){unattributed.push(row);continue;}
  (round<=candidate.round?through:after).push({...row,generation:round});
 }
 const checkpoint=candidate?.evaluations?.validation?.budget_checkpoint;
 const snapshot=checkpoint?.version===1&&checkpoint.evaluation&&typeof checkpoint.captured_at==='string'&&Number.isFinite(Date.parse(checkpoint.captured_at));
 if(snapshot){
  through.splice(0,through.length,
   {id:'checkpoint-evaluations',stage:'recorded evaluations',model:record.run?.model,...checkpoint.evaluation,source:'Cumulative validation checkpoint'},
   ...Object.entries(checkpoint.optimizer_models||{}).map(([model,counts])=>({id:`checkpoint-optimizer:${model}`,stage:'optimizer',model,...counts,source:'Cumulative validation checkpoint'})));
 }
 return {candidate,full,through,after,unattributed,excluded,snapshot:!!snapshot,checkpoint};
}
function renderUsage(record,view='full'){
 const selection=usageAtSelection(record),selected=view==='selected'&&!!selection.candidate;
 const ledger=record.usage||(selected?{note:'Recorded cumulative checkpoint; partial accounting.'}:null);
 const rows=selected?selection.through:ledger?.rows||Object.entries(record.results.splits||{}).map(([stage,evaluation])=>({id:stage,stage,model:record.run?.model,...evaluation.tokens}));
 if(!rows.length&&!selection.candidate){document.getElementById('usage').innerHTML='<h3>Token usage</h3><p>No token usage is recorded for this submission. Original evaluation results or traces are needed to extract it. Missing usage is not zero.</p>';return;}
 const format=value=>value==null?'—':Number(value).toLocaleString('en-US');
 const percent=value=>value==null?'—':`${value.toFixed(1)}%`;
 const total=usageTotal(rows.filter(row=>!row.reference)),cost=ledger?usageCost(rows):null;
 const costLabel=value=>!value||value.low===null?'Unavailable':usageDollars(value.low)+(usageDollars(value.high)!==usageDollars(value.low)?'–'+usageDollars(value.high):'');
 const target=selection.candidate;
 const controls=target?`<div class="budget-controls"><label>Usage scope<select id="usage-scope"><option value="full" ${selected?'':'selected'}>Full run</option><option value="selected" ${selected?'selected':''}>Through selected agent · ${esc(target.id)} · round ${target.round}</option></select></label></div>`:'';
 const selectionNote=!selected?'':`<p class="chartcaption">${selection.snapshot?`Cumulative snapshot captured at validation (${esc(selection.checkpoint.captured_at)}). Evaluation token coverage: ${selection.checkpoint.evaluation.covered}/${selection.checkpoint.evaluation.entries} trials. Unobserved smoke calls are excluded. Snapshot totals cannot be subtracted from the differently scoped final ledger to infer later spend.`:`Through the end of round ${target.round}, including attributable work on other candidates—not just ${esc(target.id)}. Undated usage is shown separately, never assigned to the selected agent’s round. Held-out tests are excluded.`} ${record.optimization.winner===target.id?'Using the recorded selected winner.':'No recorded winner; using the earliest best observed validation candidate, never test scores.'} ${rows.length?'':'No attributable usage is available at this checkpoint; missing usage is not zero.'}</p>`;
 const buckets=selection.snapshot?[['Full run (different coverage)',selection.full]]:[['Through selected round',selection.through],['After selected round',selection.after],['Not attributable to rounds',selection.unattributed],['Held-out testing (excluded)',selection.excluded]];
 const comparison=!selected?'':`<div class="table-scroll"><table><caption>Recorded budget comparison · partial accounting</caption><thead><tr><th>Scope</th><th>Tokens</th><th>Estimated USD</th></tr></thead><tbody>${buckets.map(([label,entries])=>`<tr><td>${label}</td><td>${format(usageTotal(entries).total_tokens)}</td><td>${costLabel(usageCost(entries))}</td></tr>`).join('')}</tbody></table></div>`;
 const groupsBy=(key,selected=rows.filter(row=>!['candidate','generation'].includes(key)||!['optimizer','autosaddler optimizer'].includes(row.stage)))=>[...new Set(selected.filter(row=>!row.reference).map(row=>row[key]??'Unattributed'))].sort((left,right)=>String(left).localeCompare(String(right),'en',{numeric:true})).map(label=>({label,...usageTotal(selected.filter(row=>(row[key]??'Unattributed')===label&&!row.reference)),cost:usageCost(selected.filter(row=>(row[key]??'Unattributed')===label))}));
 const table=(values,label)=>`<div class="table-scroll"><table><caption>${esc(label)}</caption><thead><tr><th>${esc(label)}</th><th>Input</th><th>Cached input¹</th><th>Cached input %¹</th><th>Output</th><th>Recorded total</th><th>Token coverage²</th><th>Cache coverage³</th><th>Estimated USD⁴</th><th>Priced entries⁴</th></tr></thead><tbody>${values.map(row=>`<tr><td>${esc(row.label)}</td><td class="numeric">${format(row.input_tokens)}</td><td class="numeric">${format(row.cache_tokens)}</td><td class="numeric">${percent(row.cache_percent)}</td><td class="numeric">${format(row.output_tokens)}</td><td class="numeric">${format(row.total_tokens)}</td><td>${row.covered}/${row.observed}</td><td>${row.cache_covered}/${row.observed}</td><td class="numeric">${costLabel(row.cost)}</td><td>${row.cost.priced}/${row.cost.observed}</td></tr>`).join('')}</tbody></table></div>`;
 const segments=[['uncached_input','Uncached input','uncached'],['cached_input','Cached input','cached'],['unknown_cache_input','Input: cache status unknown','unknown'],['output_tokens','Output','output']];
 const stageOrder=['baseline evaluation','baseline test','smoke/subset','train','validation','winner test','submitted test','optimizer','autosaddler optimizer','experimenter','coding-agent','diagnosis','patch','selection','reflection','unattributed evaluation'];
 const stages=groupsBy('stage').sort((left,right)=>stageOrder.indexOf(left.label)-stageOrder.indexOf(right.label)),maximum=Math.max(1,...stages.map(row=>(row.input_tokens||0)+(row.output_tokens||0)));
 document.getElementById('usage').innerHTML=`<h3>Token usage</h3>${controls}${selectionNote}<p>${ledger?`${selected?'Recorded tokens through selection':'Recorded run tokens'}: <strong>${format(total.total_tokens)}</strong> · Partial accounting`:'Split summaries only · A unique run total is unavailable; costs below are per split and must not be summed'}</p><p class="chartcaption">${esc(ledger?.note||'Split roles may share executions. These values must not be summed into a run total. Re-extract the original artifacts for execution-level accounting.')}</p>${ledger?`<div class="usage-bars">${stages.map(row=>`<div><span>${esc(row.label)}</span><div class="usage-track" role="img" aria-label="${segments.map(([key,label])=>`${label}: ${format(row[key])}`).join('; ')}">${segments.map(([key,label,style])=>`<span class="usage-${style}" style="width:${100*(row[key]||0)/maximum}%" title="${label}: ${format(row[key])}"></span>`).join('')}</div><strong>${format(row.total_tokens)}</strong></div>`).join('')}</div><p class="chartcaption"><span class="usage-legend">${segments.map(([,label,style])=>`<span><i class="usage-${style}"></i>${label}</span>`).join('')}</span></p>`:''}${ledger?`<p>Estimated cost of recorded, priced usage: <strong>${costLabel(cost)}</strong> · ${cost.priced}/${cost.observed} entries priced${cost.priced<cost.observed?' · Partial subtotal':''}</p>${cost.unpricedModels.length?`<p class="chartcaption">Rates unavailable: ${cost.unpricedModels.map(esc).join(', ')}.</p>`:''}`:''}${comparison}${table(stages,'Stage')}${ledger?table(groupsBy('model'),'Model')+(selected&&selection.snapshot?'':table(groupsBy('generation'),'Generation'))+`<details><summary>Candidate usage</summary>${selected&&selection.snapshot?'Candidate breakdown unavailable for aggregated snapshots.':table(groupsBy('candidate'),'Candidate')}</details><details><summary>Executed trials and model calls (${rows.length} entries)</summary><div class="table-scroll"><table><thead><tr><th>Execution</th><th>Stage</th><th>Input</th><th>Cached input</th><th>Output</th><th>Source / coverage</th></tr></thead><tbody>${rows.map(row=>`<tr><td>${esc(row.trial_id||row.model)}</td><td>${esc(row.stage)}${row.reference?' (reference only)':''}</td><td>${format(row.input_tokens)}</td><td>${format(row.cache_tokens)}</td><td>${format(row.output_tokens)}</td><td>${esc(row.source)}${row.calls?` · ${row.calls.covered}/${row.calls.observed} calls`:''}${row.trace_errors?' · trace errors':''}</td></tr>`).join('')}</tbody></table></div></details>`:''}<p class="chartcaption">¹ Cached input is included in input. Cached input % uses only entries with both input and valid cache counts; it is unavailable when their input is zero. ² Entries with both input and output counts / recorded entries. ³ Entries with input and valid cache counts / recorded entries; zero cache counts are included. Coverage is at ledger-entry level (including model aggregates), not individual-call coverage, and does not establish complete run coverage. Missing values are not zero. Shared baseline references are excluded from aggregates. Verifier usage is not established. ${`⁴ Estimates use public provider list prices retrieved on ${usagePricing.date} (USD per million tokens; ${usagePricing.sources.map(([name,url])=>`<a href="${url}" target="_blank" rel="noreferrer">${name}</a>`).join(', ')}), not historical invoices or the rates paid for these runs. Azure routes use OpenAI list prices because Azure publishes no matching rate. Gemini 3.7 Flash cached input is assumed at 10% of input, as for Gemini 3.8 Flash. Nemotron and Qwen use OpenRouter listings because no first-party list price exists. Ranges reflect unknown cache usage, not statistical uncertainty. Missing rates or input/output counts are excluded, never treated as zero. Totals cover recorded usage only, not the full run bill.`}</p>`;
 const control=document.getElementById('usage-scope');
 if(control)control.onchange=()=>{renderUsage(record,control.value);document.getElementById('usage-scope').focus({preventScroll:true});};
}
if(typeof document!=='undefined'){
 document.querySelector('.tabs').insertAdjacentHTML('beforeend','<button data-tab="usage" id="tab-usage" role="tab" aria-controls="usage" aria-selected="false" tabindex="-1">Token usage</button>');
 document.getElementById('history').insertAdjacentHTML('afterend','<div id="usage" role="tabpanel" aria-labelledby="tab-usage" hidden></div>');
}
if(typeof module!=='undefined')module.exports={usageTotal,usageCost,usagePricing,usageDollars,usageAtSelection};
