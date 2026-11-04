// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
'use strict';
const optimizationBudget=(()=>{
 const cost=typeof module!=='undefined'?require('./usage.js').usageCost:usageCost;
 const valid=n=>Number.isFinite(n)&&n>=0;
 const optimizer=row=>['optimizer','autosaddler optimizer','experimenter','coding-agent','diagnosis','patch','selection','reflection'].includes(row.stage);
 const holdout=row=>['submitted test','winner test','baseline test','test'].includes(row.stage);
 function totals(rows){
  const known=rows.filter(r=>valid(r.input_tokens)&&valid(r.output_tokens));
  return {entries:rows.length,covered:known.length,tokens:known.length?known.reduce((n,r)=>n+r.input_tokens+r.output_tokens,0):null,
   tasks:rows.some(r=>!optimizer(r)&&r.trial_id)?new Set(rows.filter(r=>!optimizer(r)&&r.trial_id).map(r=>r.id)).size:null,cost:cost(rows)};
 }
 function analyze(record,{metric='tokens',scope='evaluation'}={}){
  const candidates=record.optimization?.candidates||[],byId=new Map(candidates.map(c=>[c.id,c]));
  const unique=[...new Map((record.usage?.rows||[]).filter(r=>!r.reference).map(r=>[r.id,{...r}])).values()];
  const references=new Set((record.usage?.rows||[]).filter(r=>r.reference&&r.trial_id).map(r=>r.trial_id));
  // Recover execution identity and split only from explicit committed trial evidence.
  // Never turn expected trial counts or a summary score into fabricated executions.
  const trials=new Map(unique.filter(r=>r.trial_id).map(r=>[r.trial_id,r]));
  let recovered=0;
  for(const c of candidates)for(const [stage,evaluation] of Object.entries(c.evaluations||{})){
   if(!['train','validation','test'].includes(stage)||/reused|separate run/i.test(evaluation.source||''))continue;
   for(const task of evaluation.tasks||[]){
    if(!task.trial_id||references.has(task.trial_id))continue;
    let row=trials.get(task.trial_id);
    if(!row){row={id:`trial:${task.trial_id}`,trial_id:task.trial_id,input_tokens:task.input_tokens,output_tokens:task.output_tokens,...task.usage,model:record.run?.model};unique.push(row);trials.set(task.trial_id,row);recovered++;}
    if(!row.stage||row.stage==='unattributed evaluation')row.stage=stage;
    if(!row.candidate){row.candidate=c.id;row.generation=c.round;}
   }
  }
  const unknown=unique.filter(r=>!optimizer(r)&&!holdout(r)&&!['train','validation','smoke/subset','baseline evaluation'].includes(r.stage));
  const search=unique.filter(r=>!holdout(r)&&!unknown.includes(r)),evaluation=search.filter(r=>!optimizer(r)),overhead=search.filter(optimizer);
  const uncertain=unknown.length;
  const rows=scope==='evaluation'||metric==='tasks'?evaluation:search;
  const summary=totals(rows),reasons=[],warnings=[];
  // Optimizer iteration numbers and end-of-run subtotals are not candidate generations.
  const generation=row=>record.usage?.budget_attribution&&Number.isInteger(row.budget_generation)?row.budget_generation:row.generation;
  const attributed=row=>Number.isInteger(generation(row))&&generation(row)>=0&&
   ((record.usage?.budget_attribution&&Number.isInteger(row.budget_generation))||
    (!optimizer(row)&&row.stage==='validation'&&byId.get(row.candidate)?.round===row.generation));
  let relevant=metric==='tasks'?rows.filter(r=>r.trial_id):rows;
  const unattributed=relevant.filter(r=>!attributed(r)).length;
  if(!rows.length)reasons.push('No optimization-budget ledger is recorded for this scope.');
  if(scope==='all'&&metric!=='tasks'&&!overhead.length)warnings.push('Optimizer usage is unavailable; this budget includes recorded evaluations only.');
  if(uncertain)warnings.push(`${uncertain} unknown-split entries excluded (they may contain held-out usage).`);
  if(unattributed)warnings.push(`${unattributed} entries have no comparable generation checkpoint; they remain in the totals but cannot be placed on a curve.`);
  if(evaluation.some(r=>['train','smoke/subset'].includes(r.stage)&&!attributed(r)))warnings.push('A parent candidate’s creation generation does not date later training or smoke executions.');
  if(metric==='tokens'&&summary.covered<rows.length)warnings.push(`${rows.length-summary.covered} entries lack input or output counts. The token axis is a recorded lower bound; missing usage is not zero.`);
  if(metric==='cost'&&(summary.cost.priced<rows.length||summary.cost.unknownCache))warnings.push('The cost axis is a lower-bound priced subtotal; missing prices/counts and unknown cache usage are not exact costs.');
  const missingTelemetry=rows.filter(r=>r.usage_missing_reason).length;
  if(missingTelemetry)warnings.push(`${missingTelemetry} timed-out evaluations have no saved token counts or durable traces. Their spend is unavailable, not zero.`);
  if(metric==='tasks'&&evaluation.some(r=>!r.trial_id))warnings.push('Some evaluations have no execution ID; execution counts are a lower bound.');
  const scored=candidates.filter(c=>Number.isFinite(c.evaluations.validation?.score)&&Number.isInteger(c.round));
  const baseline=byId.get(record.optimization?.baseline)?.evaluations.validation?.score;
  // A reused baseline is a score reference, not a new zero-cost execution.
  const validationCandidates=new Set(evaluation.filter(r=>r.stage==='validation'&&attributed(r)).map(r=>r.candidate));
  const missing=scored.filter(c=>c.id!==record.optimization?.baseline&&!validationCandidates.has(c.id));
  if(missing.length)warnings.push(`${missing.length} validation scores have no matching execution ledger; only the final score is plotted against the recorded budget.`);
  if(!scored.length)reasons.push('No recorded validation scores are available.');
  let points=[],mode='curve';
  const axis=t=>metric==='tasks'?t.tasks:metric==='cost'?t.cost.low:t.tokens;
  // A useful evaluation-only lower-bound curve can exclude undated work. The
  // excluded spend stays visible in the totals; it is never silently assigned
  // to a parent's creation generation or spread across validation checkpoints.
  const partial=(scope==='evaluation'||metric==='tasks')&&unattributed>0&&!missing.length;
  if(partial){
   relevant=relevant.filter(attributed);
   warnings.push('Partial curve: only generation-attributed evaluations are on the axis. Undated training/smoke usage is excluded from the curve, not treated as free; totals above include that additional recorded work.');
  }
  const endpoint=(unattributed>0&&!partial)||missing.length>0;
  if(!reasons.length){
   let incumbent=Number.isFinite(baseline)?byId.get(record.optimization.baseline):null;
   if(endpoint){
    mode='endpoint';
    for(const c of scored)if(!incumbent||c.evaluations.validation.score>incumbent.evaluations.validation.score)incumbent=c;
    const x=axis(summary);
    if(incumbent&&x!==null)points.push({round:'Final',candidate:incumbent.id,score:incumbent.evaluations.validation.score,x,...summary});
   }else{
   const rounds=[...new Set(relevant.map(generation))].sort((a,b)=>a-b);
   for(const round of rounds){
    for(const c of scored.filter(c=>c.round===round))if(!incumbent||c.evaluations.validation.score>incumbent.evaluations.validation.score)incumbent=c;
    if(!incumbent)continue;
    const cumulative=totals(relevant.filter(r=>generation(r)<=round));
    const x=axis(cumulative);
    if(x!==null)points.push({round,candidate:incumbent.id,score:incumbent.evaluations.validation.score,x,...cumulative});
   }
   }
  }
  // Future validation rewards carry contemporaneous cumulative observations.
  // Use them only as a complete checkpoint series, not mixed with reconstructed
  // generation budgets (which may cover different smoke/training executions).
  const snapshots=scored.filter(c=>{const cp=c.evaluations.validation.budget_checkpoint;return cp?.version===1&&cp.evaluation&&typeof cp.captured_at==='string'&&Number.isFinite(Date.parse(cp.captured_at));});
  if(scope==='all'&&metric!=='tasks'&&snapshots.length&&scored.every(c=>c.id===record.optimization.baseline||snapshots.includes(c))){
   let incumbent=Number.isFinite(baseline)?byId.get(record.optimization.baseline):null;
   const measured=[];
   for(const c of snapshots.sort((a,b)=>a.evaluations.validation.budget_checkpoint.captured_at.localeCompare(b.evaluations.validation.budget_checkpoint.captured_at))){
    const cp=c.evaluations.validation.budget_checkpoint;
    const entries=[{...cp.evaluation,model:record.run?.model},...Object.entries(cp.optimizer_models||{}).map(([model,counts])=>({model,...counts}))];
    const cumulative=totals(entries),x=axis(cumulative);
    if(!incumbent||c.evaluations.validation.score>incumbent.evaluations.validation.score)incumbent=c;
    if(x!==null)measured.push({round:c.round,candidate:incumbent.id,score:incumbent.evaluations.validation.score,x,...cumulative,tasks:cp.evaluation.entries});
   }
   if(measured.length===snapshots.length&&measured.every((p,i)=>!i||p.x>=measured[i-1].x)){
    points=measured;mode='snapshots';reasons.length=0;
    warnings.length=0;
    warnings.push('Contemporaneous partial snapshots: context train/validation trials and observed optimizer usage only. Unobserved smoke calls are excluded; final ledger totals may be larger.');
   }
  }
  const recorded=record.usage?.budget_checkpoints||[];
  const timed=record.usage?.checkpoint_provenance?.kind==='reconstructed-completion-times'&&recorded.length&&
   recorded.every(cp=>Number.isFinite(byId.get(cp.candidate)?.evaluations.validation?.score)&&Number.isFinite(Date.parse(cp.observed_at))&&Array.isArray(cp.rows))&&
   scored.every(c=>recorded.some(cp=>cp.candidate===c.id));
  if(timed){
   const chronological=recorded.slice().sort((a,b)=>Date.parse(a.observed_at)-Date.parse(b.observed_at));
   let incumbent=null;
   const measured=chronological.map(cp=>{
    const c=byId.get(cp.candidate);
    if(!incumbent||c.evaluations.validation.score>incumbent.evaluations.validation.score)incumbent=c;
    const selected=cp.rows.filter(r=>scope==='all'&&metric!=='tasks'||!optimizer(r));
    const cumulative=totals(selected),x=metric==='tasks'?cp.tasks:axis(cumulative);
    return {round:cp.round,candidate:incumbent.id,score:incumbent.evaluations.validation.score,x,...cumulative,tasks:cp.tasks,observed_at:cp.observed_at};
   });
   if(measured.every((p,i)=>p.x!==null&&(!i||p.x>=measured[i-1].x))){
    points=measured;mode='reconstructed';reasons.length=0;
    warnings.splice(0,warnings.length,...warnings.filter(w=>!w.includes('generation checkpoint')&&!w.includes('creation generation')&&!w.includes('matching execution ledger')&&!w.includes('Partial curve:')));
    warnings.push(record.usage.checkpoint_provenance.note);
   }
  }
  if(!points.length&&!reasons.length)reasons.push(`No recorded ${metric} budget is available. Try Task executions if trial IDs are recorded.`);
  return {summary,evaluation:totals(evaluation),optimizer:totals(overhead),heldout:totals(unique.filter(holdout)),optimization:totals(search),excluded:unique.filter(holdout).length,
   baseline:Number.isFinite(baseline)?baseline:null,points,reasons,warnings,mode,recovered,unattributed,uncertain,scope:metric==='tasks'?'evaluation':scope};
 }
 return {analyze};
})();
function renderOptimizationBudget(record){
 const panel=document.getElementById('budget');
 if(!record.optimization){panel.innerHTML='';return;}
 panel.innerHTML=`<h3>Optimization efficiency</h3><p class="chartcaption">Best validation score versus cumulative recorded optimization budget. Validation is used regardless of the dashboard’s Test / Validation selection.</p>
 <div class="budget-controls"><label>Budget axis<select id="budget-metric"><option value="tokens">Tokens</option><option value="tasks">Task executions</option><option value="cost">Estimated USD</option></select></label><label>Accounting scope<select id="budget-scope"><option value="evaluation">Evaluations only</option><option value="all">Evaluations + optimizer</option></select></label><label>Performance<select id="budget-score"><option value="score">Best validation score</option><option value="gain">Improvement vs baseline (pp)</option></select></label></div>
 <div id="budget-summary"></div><div id="budget-plot"></div><details><summary>Accounting and comparison rules</summary><p class="chartcaption">Counts include recorded training, smoke/subset and validation executions, including rejected proposals and retries. Final held-out tests and reused baseline references are excluded. Tokens = input + output; cached input and reasoning output are already included. Costs use the same public list prices and cache discounts as Token usage, not invoices. Missing usage is not zero. These are partial artifact-based accounts, not certified complete run budgets.</p><p class="chartcaption">Curves use end-of-generation checkpoints, not inferred timestamps or within-generation order. Baseline measurement cost is included when recorded. Compare runs only with matching task splits and scoring policies; token counts are not equivalent compute across models. Task executions exclude optimizer calls. No held-out test score is used to select the best-so-far curve.</p></details>`;
 const metric=document.getElementById('budget-metric'),scope=document.getElementById('budget-scope'),score=document.getElementById('budget-score');
 scope.value='all';
 const initial=optimizationBudget.analyze(record,{scope:'all'}),executions=optimizationBudget.analyze(record,{metric:'tasks'});
 const evaluations=optimizationBudget.analyze(record,{scope:'evaluation'});
 const evaluationFallback=initial.mode==='endpoint'&&evaluations.mode!=='endpoint'&&evaluations.points.length>1;
 if(evaluationFallback)scope.value='evaluation';
 const fallback=!initial.points.length&&executions.points.length;
 if(fallback)metric.value='tasks';
 const render=()=>{
  scope.disabled=metric.value==='tasks';
  const data=optimizationBudget.analyze(record,{metric:metric.value,scope:scope.value});
  const integer=n=>n===null?'Unavailable':n.toLocaleString('en-US');
  const dollars=c=>c.low===null?'Unavailable':usageDollars(c.low)+(usageDollars(c.low)!==usageDollars(c.high)?'–'+usageDollars(c.high):'');
  const budget=t=>metric.value==='tokens'?integer(t.tokens):metric.value==='tasks'?integer(t.tasks):dollars(t.cost);
  const summary=document.getElementById('budget-summary');
  summary.innerHTML=`<p class="budget-total">Recorded ${metric.value==='cost'?'priced cost':metric.value==='tasks'?'task executions':'tokens'}: <strong>${budget(data.summary)}</strong> <span class="pill">Partial accounting</span></p><p class="chartcaption">${data.scope==='all'?'Evaluations + optimizer':'Evaluations only'} · ${data.summary.covered}/${data.summary.entries} entries have input and output counts · ${data.summary.cost.priced}/${data.summary.entries} entries priced · ${data.excluded} held-out ledger entries excluded.</p><div class="table-scroll"><table><thead><tr><th>Recorded scope</th><th>Tokens</th><th>Task executions</th><th>Estimated USD</th></tr></thead><tbody>${[['Evaluations',data.evaluation],['Optimizer',data.optimizer]].map(([label,t])=>`<tr><td>${label}</td><td>${integer(t.tokens)}</td><td>${label==='Optimizer'?'Not applicable':t.entries?integer(t.tasks):'Unavailable'}</td><td>${dollars(t.cost)}${t.cost.priced<t.entries?' (partial)':''}</td></tr>`).join('')}</tbody></table></div>`;
  summary.insertAdjacentHTML('beforeend',`<p>Recorded optimization cost (evaluations + optimizer): <strong>${dollars(data.optimization.cost)}</strong> · ${data.optimization.cost.priced}/${data.optimization.entries} entries priced.</p><p>Held-out testing: <strong>${dollars(data.heldout.cost)}</strong> · excluded from optimization cost.</p><p class="chartcaption">Optimizer totals are shown separately; unallocated optimizer usage is never spread across generations. ${evaluationFallback?'Opened on recorded evaluation checkpoints. Optimizer spending is included in the optimization cost above; its checkpoint timing is unavailable for this curve. ':''}${fallback?'Opened on task executions because token coverage is incomplete. ':''}${data.recovered?`${data.recovered} execution records recovered from committed trial details. `:''}${data.warnings.map(esc).join(' ')}</p>`);
  const plot=document.getElementById('budget-plot'),gain=score.value==='gain';
  const reasons=[...data.reasons];if(gain&&data.baseline===null)reasons.push('The validation baseline is not recorded, so improvement cannot be calculated.');
  if(reasons.length){plot.innerHTML=`<div class="budget-unavailable"><strong>Cumulative curve unavailable</strong><ul>${reasons.map(reason=>`<li>${esc(reason)}</li>`).join('')}</ul><p>Recorded totals are shown above. No budget has been assigned to a checkpoint by estimation.${data.scope==='all'?' Try Evaluations only to inspect attributable evaluation usage.':''}</p></div>`;return;}
  const points=data.points,value=p=>gain?100*(p.score-data.baseline):100*p.score;
  const maxX=Math.max(1,...points.map(p=>p.x)),low=Math.min(0,...points.map(value)),high=Math.max(gain?1:100,...points.map(value));
  const x=n=>65+650*n/maxX,y=n=>245-205*(n-low)/(high-low);
  const axis=n=>metric.value==='cost'?usageDollars(n):new Intl.NumberFormat('en-US',{notation:'compact',maximumFractionDigits:1}).format(n);
  const budgetName=metric.value==='cost'?'Estimated USD':metric.value==='tasks'?'Task executions':'Tokens';
  const desc=p=>`${p.observed_at?`Observed ${p.observed_at} · `:''}Generation ${p.round} · ${p.candidate} · validation ${pct(p.score)} · ${budgetName}: ${metric.value==='cost'?usageDollars(p.x):integer(p.x)} · ${integer(p.tokens)} recorded tokens · ${integer(p.tasks)} executions`;
  let path='';if(data.mode!=='endpoint')points.forEach((p,i)=>{path+=i?` H${x(p.x)} V${y(value(p))}`:`M${x(p.x)},${y(value(p))}`;});
  const baselineY=data.baseline===null?null:y(gain?0:100*data.baseline);
  plot.innerHTML=`<svg class="chart analysis-chart budget-chart" viewBox="0 0 760 310" role="group" aria-label="Best validation performance versus cumulative recorded budget">${[0,.25,.5,.75,1].map(t=>`<line x1="65" x2="715" y1="${y(low+t*(high-low))}" y2="${y(low+t*(high-low))}" class="analysis-grid"/><text x="55" y="${y(low+t*(high-low))+4}" text-anchor="end">${(low+t*(high-low)).toFixed(1)}${gain?' pp':'%'}</text><text x="${x(t*maxX)}" y="268" text-anchor="middle">${axis(t*maxX)}</text>`).join('')}${baselineY===null?'':`<line x1="65" x2="715" y1="${baselineY}" y2="${baselineY}" class="budget-baseline"><title>Validation baseline ${pct(data.baseline)}</title></line>`}<path d="${path}" class="history-best-path"/>${points.map(p=>`<g role="button" tabindex="0" class="analysis-point" data-analysis-candidate="${esc(p.candidate)}" aria-label="${esc(desc(p))}"><title>${esc(desc(p))}</title><circle cx="${x(p.x)}" cy="${y(value(p))}" r="5" fill="#167b67"/></g>`).join('')}<text x="390" y="298" text-anchor="middle">Recorded ${budgetName.toLowerCase()} · ${data.scope==='all'?'evaluations + optimizer':'evaluations only'}</text></svg><p class="chartcaption">${data.mode==='endpoint'?'Final best validation score at the recorded budget; no trajectory inferred':data.mode==='snapshots'?'Recorded validation-time checkpoints':data.mode==='reconstructed'?'Checkpoints reconstructed from recorded trial and optimizer completion times':'End-of-generation checkpoints'} · dashed line: validation baseline. Click a point to inspect the incumbent candidate. Coverage remains partial even when every recorded entry is attributable.</p><details><summary>Checkpoint values (${points.length})</summary><div class="table-scroll"><table><thead><tr><th>Generation</th><th>Best candidate</th><th>Validation</th><th>Gain (pp)</th><th>Recorded ${budgetName}</th></tr></thead><tbody>${points.map(p=>`<tr><td>${p.round}</td><td>${analysisButton(p.candidate)}</td><td>${pct(p.score)}</td><td>${data.baseline===null?'Unavailable':(100*(p.score-data.baseline)).toFixed(2)}</td><td>${metric.value==='cost'?usageDollars(p.x):integer(p.x)}</td></tr>`).join('')}</tbody></table></div></details>`;
  bindAnalysis(plot,'validation');
 };
 for(const control of [metric,scope,score])control.onchange=render;
 render();
}
if(typeof document!=='undefined'){
 document.getElementById('tab-usage').insertAdjacentHTML('afterend','<button data-tab="budget" id="tab-budget" role="tab" aria-controls="budget" aria-selected="false" tabindex="-1">Optimization efficiency</button>');
 document.getElementById('usage').insertAdjacentHTML('afterend','<div id="budget" role="tabpanel" aria-labelledby="tab-budget" hidden></div>');
}
if(typeof module!=='undefined')module.exports=optimizationBudget;
