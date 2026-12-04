// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
'use strict';
const $=id=>document.getElementById(id);
const esc=value=>String(value??'').replace(/[&<>"']/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
const pct=value=>typeof value==='number'?(value*100).toFixed(2)+'%':'Not recorded';
const number=value=>typeof value==='number'?value.toFixed(4):'—';
const seconds=value=>typeof value==='number'?value.toFixed(1)+'s':'Not recorded';
const unavailable='<span class="unavailable">Not recorded</span>';
const outcomeLabels={failed:'Zero reward',partial:'Partial reward',successful:'Full reward',errored:'Runtime / evaluation error',missing:'Unscored / missing'};
const scored=t=>typeof t.reward==='number'&&!['errored','missing'].includes(t.outcome);
const counts=tasks=>tasks.reduce((r,t)=>{r[t.outcome]++;return r;},{failed:0,partial:0,successful:0,errored:0,missing:0});
const dataStore=createDashboardData();
const initialData=await dataStore.get(JSON.parse($('dashboard-manifest').textContent).overview);
const overviewConfig=initialData.overview;
const records=[...initialData.records];
const officialResults=initialData.official.references||[];
const normalizedEvaluation=e=>{
 const tasks=e?.tasks||[];
 if(!tasks.length||!['reward','mean_reward',undefined].includes(e.metric))return e;
 const values=tasks.filter(scored).map(task=>task.reward),errors=tasks.filter(task=>task.outcome==='errored').length;
 const including=values.reduce((sum,value)=>sum+value,0)/tasks.length,excluding=values.length?values.reduce((sum,value)=>sum+value,0)/values.length:null;
 // Task-derived means are diagnostics, not replacements for the committed metric.
 return {...e,score_including_errors:e.score_including_errors??including,score_excluding_errors:e.score_excluding_errors??excluding,error_count:e.error_count??errors,total_trials:e.total_trials??tasks.length};
};
const family=record=>record.run.benchmark.split('@')[0];
const promotedRuns=new Set((overviewConfig.runs||[]).filter(entry=>entry.promoted).map(entry=>entry.id));
const promotedSubbenchmarks=new Set((overviewConfig.subbenchmarks||[]).filter(entry=>entry.promoted).map(entry=>entry.benchmark+'/'+entry.id));
const comparisonOverrides=new Map((overviewConfig.comparisons||[]).flatMap(comparison=>comparison.runs.map(run=>[run,{id:comparison.id,baseline:comparison.baseline,baselineMode:comparison.baseline_mode}])));
const overviewRecords=records.filter(record=>promotedRuns.has(record.run.id)&&promotedSubbenchmarks.has(family(record)+'/'+record.subbenchmark.id));
const benchmarkNames={'gaia2':'GAIA2','digbench':'DiG-bench','tau2-bench':'Tau-bench','tau-banking':'Tau Banking','dabstep':'DABstep','dataspace':'Dataspace','terminal-bench-ii':'Terminal Bench II','cve-analysis':'CVE Analysis'};
const name=id=>benchmarkNames[id]||id;
const model=record=>record.run.model||'Model not recorded';
const modelName=value=>typeof value==='string'?value:typeof value?.model==='string'?value.model:'Model not recorded';
const modelLabel=value=>modelName(value).split('/').filter(Boolean).at(-1)||modelName(value);
const modelCell=value=>`<span class="model-label" title="${esc(modelName(value))}">${esc(modelLabel(value))}</span>`;
const optimizationKind=record=>record.optimization?.kind==='evolutionary'?'experimenter':record.optimization?.kind||(record.optimization?'experimenter':'baseline-only');
const optimizationLabel=record=>({'coding-agent-control':'Codex control','experimenter-codex':'Experimenter (Codex)',experimenter:'Experimenter',autosaddler:'AutoSaddler','baseline-only':'Baseline only'}[optimizationKind(record)]||optimizationKind(record));
const runLabel=record=>(family(record)==='tau2-bench'?'Tau':name(family(record)))+' '+optimizationLabel(record);
const scoreSplit=()=>$('report-split').value;
let activeBenchmark,activeSub,activeRecord,candidates=[],baselineId,best,selectedLineageCandidate;
const normalized=new Map();
function normalizeRecord(record){
 let population=record.optimization?.candidates;
 if(!population){
  const evaluations={};
  for(const [split,value] of Object.entries(record.results.splits)){
   if(Object.hasOwn(value,'score')){evaluations[split]=value;continue;}
   const including=value.primary_metric?.value??value.mean_reward_over_expected??null,errors=value.harness_error_count,total=value.expected_trials,completed=typeof total==='number'&&typeof errors==='number'?total-errors:null;
   const excluding=value.mean_reward_excluding_errors??(typeof value.reward_sum==='number'&&completed>0?value.reward_sum/completed:value.aggregate_metrics?.reward??including);
   const tasks=(value.tasks||[]).map(task=>task.outcome==='scored'?{...task,outcome:task.reward===0?'failed':task.reward===1?'successful':'partial'}:task);
   evaluations[split]={score:including,score_including_errors:including,score_excluding_errors:excluding,error_count:errors,total_trials:total,tasks,expected_trials:value.primary_metric?.expected_trials??total,observed_trials:value.primary_metric?.measured_trials??value.observed_trials,metric:value.primary_metric?.label||'Mean reward',aggregation:value.primary_metric?.source||'runner summary'};
  }
  population=[{id:'baseline',parent:null,round:0,evaluations,smoke:[],description:'Baseline evaluation; optimization history was not recorded.'}];
 }
 population=population.map(c=>({...c,smoke:c.smoke||[],evaluations:Object.fromEntries(Object.entries({validation:{score:null,tasks:[]},...c.evaluations}).map(([split,evaluation])=>[split,normalizedEvaluation(evaluation)]))}));
 normalized.set(record.run.id,population);
}
records.forEach(normalizeRecord);
function registerSummaries(summaries){
 for(const record of summaries){
  const index=records.findIndex(prior=>prior.run.id===record.run.id);
  if(index<0)records.push(record);else records[index]=record;
  normalizeRecord(record);
 }
}
// Records without a source repository show unlinked commits. Baselines are
// exported from the registry repository, not the Experimenter checkout.
function gitlabRepository(value){
 if(typeof value!=='string')return null;
 const scp=value.match(/^[^@/:]+@([^/:]+):(.+)$/);
 if(scp)value='https://'+scp[1]+'/'+scp[2];
 try{
  const url=new URL(value);
  if(!['https:','http:','ssh:'].includes(url.protocol))return null;
  const path=url.pathname.replace(/\/+$/,'').replace(/\.git$/,'');
  if(!path||path==='/'||/[<>]/.test(value))return null;
  return (url.protocol==='ssh:'?'https://'+url.hostname:url.protocol+'//'+url.host)+path;
 }catch{return null;}
}
// GitHub routes have no GitLab-style /-/ segment.
function repositoryRoute(base,kind){
 return base+(new URL(base).hostname==='github.com'?'/':'/-/')+kind+'/';
}
function commitRepository(record,field){
 const config=record.experiment.resolved_config,source=record.source;
 const registry=source.registry_repository??config.registry?.repository;
 const repository=field==='experimenter_commit'?(source.experimenter_repository??config.experimenter_repository??config.experimenter_checkout?.repository):field==='baseline_commit'?(source.baseline_repository??config.baseline?.source?.repository??registry):field==='registry_commit'?registry:null;
 return gitlabRepository(repository);
}
function commitLink(record,field,short=false){
 const sha=record.source[field],repository=commitRepository(record,field);
 if(typeof sha!=='string'||!sha)return unavailable;
 const label=short?sha.slice(0,8):sha;
 if(!repository||!/^[0-9a-f]{40}$/i.test(sha))return `<span title="Repository URL or full commit SHA unavailable">${esc(label)}</span>`;
 return `<a class="commit-link" href="${esc(repositoryRoute(repository,'commit')+sha)}" target="_blank" rel="noopener noreferrer" title="${esc(sha)}">${esc(label)}</a>`;
}
const repositoryContext=initialData.repository;
function repositoryFileLink(repository,revision,path,label=path,kind='blob'){
 const base=gitlabRepository(repository);
 if(!base||!/^[0-9a-f]{40}$/i.test(revision||'')||typeof path!=='string'||!path||path.startsWith('/')||path.includes('\\')||path.split('/').some(p=>!p||p==='.'||p==='..')||/[<>]/.test(path))return null;
 const encoded=path.split('/').map(encodeURIComponent).join('/');
 return `<a class="artifact-link" href="${esc(repositoryRoute(base,kind)+revision+'/'+encoded)}" target="_blank" rel="noopener noreferrer">${esc(label)}</a>`;
}
function buildFileLink(path,label=path){
 return repositoryContext.paths.includes(path)?repositoryFileLink(repositoryContext.repository,repositoryContext.revision,path,label):null;
}
function artifactLinks(record){
 const config=record.experiment.resolved_config,baseline=config.baseline||{};
 const baselineRepository=commitRepository(record,'baseline_commit'),registryRepository=commitRepository(record,'registry_commit');
 const links=[];
 const add=(label,link)=>{if(link)links.push(`<dt>${esc(label)}</dt><dd class="source-path">${link}</dd>`);};
 add('Baseline agent source',repositoryFileLink(baselineRepository,record.source.baseline_commit,baseline.source?.path,baseline.source?.path,'tree'));
 add('Agent specification',repositoryFileLink(baselineRepository,record.source.baseline_commit,baseline.agent_spec_path));
 for(const [path,label] of Object.entries({'benchmark-registry.yaml':'Benchmark definitions','baseline-registry.yaml':'Baseline definitions','registry.json':'Dataset / task registry'})){
  if(Object.hasOwn(config.registry?.digests||{},path))add(label,repositoryFileLink(registryRepository,record.source.registry_commit,path));
 }
 for(const path of baseline.framework_skills||[])add('Framework skill',repositoryFileLink(registryRepository,record.source.registry_commit,path,path,'tree'));
 add('Experiment configuration',buildFileLink(record.source.config_path));
 add('Committed result JSON',buildFileLink(repositoryContext.records[record.run.id]));
 if(record.artifacts.additive_evidence_sha256?.['verified-test-repeats.json']){
  const resultPath=repositoryContext.records[record.run.id];
  if(resultPath?.endsWith('/result.json'))add('Verified held-out repeats',buildFileLink(resultPath.replace(/result\.json$/,'verified-test-repeats.json')));
 }
 return links.join('')||'<dt>Repository files</dt><dd>No linkable paths recorded.</dd>';
}
function linkedConfig(record){
 const links=new Map(['experimenter_commit','baseline_commit','registry_commit'].filter(field=>/^[0-9a-f]{40}$/i.test(record.source[field]||'')).map(field=>[record.source[field],commitLink(record,field)]));
 return esc(JSON.stringify(record.experiment.resolved_config,null,2)).replace(/\b[0-9a-f]{40}\b/gi,sha=>links.get(sha)||sha);
}
function performance(record){
 const split=scoreSplit(),population=normalized.get(record.run.id)||record.optimization?.candidates;
 const evaluationRecord=record.optimization?{...record,optimization:{...record.optimization,candidates:population}}:record;
 const outcome=dashboardAnalysis.optimizationOutcome(evaluationRecord,split);
 const before=normalizedEvaluation(record.optimization?dashboardAnalysis.baselineEvidence(evaluationRecord,split)?.evaluation:population?.[0]?.evaluations[split]),after=normalizedEvaluation(outcome?.evaluation);
 const candidate=outcome?.candidate,observed=outcome?.observed??false,manual=outcome?.manual??false;
 const delta=typeof before?.score==='number'&&typeof after?.score==='number'?(after.score-before.score)*100:null;
 return {before,after,candidate,observed,manual,delta,repeatedBaseline:repeatedBaseline(record,split),baselineRetained:Boolean(record.optimization&&record.optimization.winner===record.optimization.baseline),ranking:after?.score??before?.score??-Infinity};
}
function repeatedBaseline(record,split){return Boolean(split==='test'&&record.optimization?.winner===record.optimization?.baseline&&record.optimization?.selected_evaluations?.[split]&&record.optimization?.baseline_evaluations?.[split]);}
function evaluationCell(e){
 if(typeof e?.score!=='number')return unavailable;
 const tasks=e.tasks||[];
 const taskCount=e.task_coverage?.total??tasks.length,scoredCount=e.task_coverage?.scored??tasks.filter(scored).length;
 const coverage=taskCount?`${scoredCount}/${taskCount} scored trials`:e.observed_trials!=null?`${e.observed_trials}/${e.expected_trials??'?'} recorded trials`:'Trial coverage not recorded';
 const rewards=tasks.filter(scored),taskMean=rewards.length?rewards.reduce((sum,t)=>sum+t.reward,0)/rewards.length:null;
 const discrepancy=taskMean!==null&&Math.abs(taskMean-e.score)>1e-9?`<div class="run-date">Recorded aggregate · scored trial mean ${pct(taskMean)}</div>`:'';
 const excluding=typeof e.score_excluding_errors==='number'?` · ${pct(e.score_excluding_errors)} excluding errors`:'';
 const errors=typeof e.error_count==='number'?` · ${e.error_count}/${e.total_trials??e.observed_trials??taskCount} errors`:'';
 const including=typeof e.score_including_errors==='number'?(Math.abs(e.score-e.score_including_errors)<1e-9?'Including errors':`${pct(e.score_including_errors)} including errors`):'';
 const errorNote=including?`<div class="run-date">${including}${excluding}${errors}</div>`:'';
 return `<span title="${esc([e.metric,e.aggregation,e.source].filter(Boolean).join(' · ')||'Recorded evaluation score')}">${pct(e.score)}</span>${errorNote}<div class="run-date">${esc(coverage)}</div>${discrepancy}`;
}
function candidateScoreCell(candidate,split){
 const repeat=candidate.id===activeRecord.optimization?.winner&&repeatedBaseline(activeRecord,split);
 return evaluationCell(candidate.evaluations[split])+(repeat?`<div class="run-date">Original baseline evaluation</div><div class="run-date">Selected baseline repeat · unchanged code</div>${evaluationCell(dashboardAnalysis.optimizationOutcome(activeRecord,split)?.evaluation)}`:'');
}
function changeCell(p){
 if(p.delta===null)return unavailable;
 const signed=n=>(n>0?'+':'')+n.toFixed(2);
 return `${signed(p.delta)} pp<div class="run-date">${p.repeatedBaseline?'Repeat evaluation difference · unchanged code':p.baselineRetained?'Baseline retained · no code improvement':p.before.score===0?'Relative undefined':signed(p.delta/p.before.score)+'% relative'}</div>`;
}
function resultCell(p){return p.after?`${evaluationCell(p.after)}<div class="run-date">${p.repeatedBaseline?'Selected baseline repeat':p.baselineRetained?'Baseline retained':p.manual?'Best observed (validation-selected)':p.observed?'Best observed':'Winner'} · ${esc(p.candidate.id)}</div>`:unavailable;}
function comparisonChange(approach){return changeCell({before:approach.ownBaseline?.evaluation,after:approach.evaluation,delta:approach.delta,repeatedBaseline:repeatedBaseline(approach.record,scoreSplit()),baselineRetained:approach.record.optimization.winner===approach.record.optimization.baseline});}
function runScoreNote(record){
 if(!record.optimization)return 'Baseline-only record. Candidate history and winner comparisons are unavailable.';
 const p=performance(record),split=scoreSplit(),comparison=p.before&&p.after?` ${split}: baseline ${pct(p.before.score)}; selected evaluation ${pct(p.after.score)}.`:'';
 const testBaseline=dashboardAnalysis.baselineEvidence(record,'test'),testOutcome=dashboardAnalysis.optimizationOutcome(record,'test');
 const test=split!=='test'&&testBaseline&&testOutcome?` Test: baseline ${pct(testBaseline.evaluation.score)}; selected evaluation ${pct(testOutcome.evaluation.score)}.`:'';
 const repeats=record.results?.repeated_test;
 const repeatedTest=Number.isFinite(repeats?.baseline_mean)&&Number.isFinite(repeats?.winner_mean)&&Number.isFinite(repeats?.mean_reward_delta)
  ?` Post-hoc held-out test, three attempts per task: baseline ${pct(repeats.baseline_mean)}; winner ${pct(repeats.winner_mean)}; difference ${repeats.mean_reward_delta>0?'+':''}${(repeats.mean_reward_delta*100).toFixed(2)} pp. The original attempt and two later attempts were combined; candidate selection was unchanged.`:'';
 return `Winner: ${record.optimization.winner||'not recorded'}.${comparison}${test}${repeatedBaseline(record,'test')?' The selected agent is the unchanged baseline; the test score difference is repeat evaluation variation, not a code improvement.':p.baselineRetained?' Baseline retained; no code improvement.':''}${repeatedTest} History and task evidence are fixed at recording time.`;
}
function attemptVariation(tasks){
 const means=dashboardAnalysis.comparableAttemptMeans(tasks);
 if(means===null)return '<p class="chartcaption">Attempt variation unavailable: incomplete scores or different task coverage.</p>';
 if(!means.length)return '';
 const mean=means.reduce((a,b)=>a+b,0)/means.length;
 const sd=Math.sqrt(means.reduce((sum,v)=>sum+(v-mean)**2,0)/(means.length-1));
 return `<p class="chartcaption">Derived complete-attempt mean ${pct(mean)} ± ${(sd*100).toFixed(2)} pp sample SD · n = ${means.length}. Same task IDs per attempt; this is not a confidence interval. The recorded aggregate above is retained.</p>`;
}
function outcomeBar(tasks,compact=false){
 if(!tasks?.length)return unavailable;
 const totals=counts(tasks),description=Object.entries(totals).map(([k,n])=>`${n} ${outcomeLabels[k]}`).join(', ');
 return `<div class="outcome-bar${compact?' compact':''}" role="img" aria-label="${esc(description)}">${Object.entries(totals).filter(([,n])=>n).map(([k,n])=>`<span class="outcome-segment ${k}" style="width:${n/tasks.length*100}%" title="${esc(outcomeLabels[k])}: ${n}">${compact?'':n}</span>`).join('')}</div>`;
}
function selection(c){return c.id===baselineId?'Baseline reference':c.id===activeRecord.optimization?.winner?'Selected winner':c.killed_generation==null?'No elimination recorded':'Eliminated · gen '+c.killed_generation;}
function openTab(tab,focus=false){document.querySelectorAll('[data-tab]').forEach(b=>{const active=b.dataset.tab===tab;b.setAttribute('aria-selected',String(active));b.tabIndex=active?0:-1;$(b.dataset.tab).hidden=!active;if(active&&focus)b.focus({preventScroll:true});});}
function configureRunTabs(){
 const config=dashboardAnalysis.runTabs(activeRecord),selected=document.querySelector('[data-tab][aria-selected="true"]')?.dataset.tab;
 $('tab-history').textContent=config.historyLabel;
 document.querySelectorAll('[data-tab]').forEach(button=>button.hidden=!config.visible.includes(button.dataset.tab));
 if(!activeRecord.optimization||!config.visible.includes(selected))openTab('history');
}
function groups(source=records){
 const result=new Map();for(const record of source){const key=family(record)+'/'+record.subbenchmark.id;if(!result.has(key))result.set(key,[]);result.get(key).push(record);}return result;
}
function bestByModel(runs){
 const result=new Map();
 for(const record of runs){const key=model(record),prior=result.get(key);const p=performance(record),q=prior?performance(prior):null;const hasResult=typeof p.after?.score==='number',priorHasResult=typeof q?.after?.score==='number';if(!prior||(hasResult&&!priorHasResult)||(hasResult===priorHasResult&&p.ranking>q.ranking))result.set(key,record);}return result;
}
function bestByApproach(runs){
 const result=new Map();
 for(const record of runs){const key=model(record)+'\u0000'+optimizationKind(record),prior=result.get(key);const p=performance(record),q=prior?performance(prior):null;const hasResult=typeof p.after?.score==='number',priorHasResult=typeof q?.after?.score==='number';if(!prior||(hasResult&&!priorHasResult)||(hasResult===priorHasResult&&p.ranking>q.ranking))result.set(key,record);}return result;
}
function subLabel(record){const counts=record.subbenchmark.task_counts||Object.fromEntries(Object.entries(record.subbenchmark.task_ids).map(([k,v])=>[k,v.length]));return Object.entries(counts).map(([k,v])=>`${v} ${k}`).join(' / ')||'Task manifest not recorded';}
function subName(record){return record.subbenchmark.name||`Task split ${record.subbenchmark.id.slice(0,8)}`;}
function submissionDate(record){
 // Historical records have recorder timestamps, not Git submission dates.
 for(const [field,label] of [['submitted_at','Submitted'],['recorded_at','Recorded']]){
  const value=record.run[field],time=typeof value==='string'?Date.parse(value):NaN;
  if(Number.isFinite(time))return {time,label,text:new Date(time).toISOString().slice(0,19).replace('T',' ')};
 }
 return null;
}
function newestSubmissionFirst(a,b){
 const first=submissionDate(a)?.time??-Infinity,second=submissionDate(b)?.time??-Infinity;
 return first===second?a.run.id.localeCompare(b.run.id):first>second?-1:1;
}
function comparisonRecord(comparison){return [...comparison.members].sort(newestSubmissionFirst)[0]||comparison.representative;}
const overviewFamilyOrder=['dabstep','gaia2','digbench','tau2-bench','tau-banking','terminal-bench-ii','dataspace'];
function overviewFamilyRank(name){const index=overviewFamilyOrder.indexOf(name);return index<0?overviewFamilyOrder.length:index;}
function overviewComparisonOrder(a,b){
 return overviewFamilyRank(family(a.representative))-overviewFamilyRank(family(b.representative))||newestSubmissionFirst(comparisonRecord(a),comparisonRecord(b));
}
// Baseline groups follow the optimization comparisons' benchmark order; the stable sort
// keeps their existing newest-first order within one benchmark.
function overviewBaselineGroupOrder(groups){return [...groups].sort((a,b)=>overviewFamilyRank(family(a[0]))-overviewFamilyRank(family(b[0])));}
function approachMarker(kind){return kind==='coding-agent-control'?'codex-marker':kind==='experimenter-codex'?'experimenter-codex-marker':kind==='experimenter'?'experimenter-marker':kind==='autosaddler'?'autosaddler-marker':'winner-marker';}
function baselineMarker(family){return family?.includes('langchain')?'langchain-baseline-marker':family?.includes('nooa')?'nooa-baseline-marker':'baseline-marker';}
function baselineFamilyLabel(family){return family?.includes('langchain')?'LangChain':family?.includes('nooa')?'NOOA':family||'baseline';}
function rationalizerLabel(record){
 const models=record.optimization?.models,reference=models?.rationalizer||models?.smart;
 const model=typeof reference==='string'?reference:reference?.model;
 const label=model?.split('/').at(-1)||'Unknown';
 const short=label.match(/(?:^|-)(terra|astra)$/i)?.[1];
 return (short?short[0].toUpperCase()+short.slice(1):label)+' Rationalizer';
}
function comparisonApproachLabel(comparison,approach){
 if(comparison.members?.some(record=>record.optimization?.models?.rationalizer))return optimizationLabel(approach.record)+' · '+rationalizerLabel(approach.record);
 const record=approach.record,duplicate=comparison.approaches.filter(item=>item.kind===approach.kind).length>1;
 const smart=record.optimization?.models?.smart;
 return optimizationLabel(record)+(duplicate?' · '+baselineFamilyLabel(record.run.baseline):'')+(duplicate&&smart?' · '+modelLabel(smart):'');
}
function comparisonBaselineCell(comparison,className='comparison-value'){
 if(comparison.baselineMode!=='per-run')return evaluationCell(comparison.baseline?.evaluation);
 return comparison.approaches.map(approach=>`<div class="${className}"><span class="muted">${esc(comparisonApproachLabel(comparison,approach))} · Baseline</span><strong>${evaluationCell(approach.baseline?.evaluation)}</strong></div>`).join('');
}
function overviewMeasurements(comparison){
 const group=(overviewConfig.measurement_groups||[]).find(group=>group.anchor===comparison.representative.run.id)
  ||null;
 const selection=group||{baseline:[],optimization:(comparison.members||comparison.approaches.map(approach=>approach.record)).map(record=>record.run.id)};
 const optimization=[...new Set([...selection.optimization,...comparison.approaches.map(approach=>approach.record.run.id)])];
 let series=dashboardAnalysis.measurementSeries(records,{...selection,optimization},scoreSplit()).filter(s=>s.role==='optimization'&&s.points.length);
 const distinguishRationalizers=comparison.members?.some(record=>record.optimization?.models?.rationalizer);
 if(distinguishRationalizers)series=series.map(series=>{
  const record=records.find(record=>record.run.id===series.points[0].id);
  return {...series,label:optimizationLabel(record)+' · '+rationalizerLabel(record)};
 });
 return {series,grouped:!!group,note:group?.note};
}
function attemptRange(stats,position,top,marker,label,height=10){
 if(!stats)return '';
 const left=Math.max(0,Math.min(100,position(stats.mean-stats.sd))),right=Math.max(0,Math.min(100,position(stats.mean+stats.sd)));
 const estimated=stats.method==='independent-task-repeats';
 const description=stats.method==='optimization-runs'?`${label} run mean ${pct(stats.mean)} ± ${(stats.sd*100).toFixed(2)} pp sample SD across runs · n=${stats.n} · sample variance ${(stats.variance*10000).toFixed(4)} pp² · reused baselines count per paired run; descriptive spread, not a confidence interval`:estimated?`${label} mean ${pct(stats.mean)} ± ${(stats.sd*100).toFixed(2)} pp estimated repeat SD · ${stats.n} repeats/task · estimated variance ${(stats.variance*10000).toFixed(4)} pp² · assumes independent task repeats; not a confidence interval`:`${label} attempt mean ${pct(stats.mean)} ± ${(stats.sd*100).toFixed(2)} pp sample SD · n=${stats.n} · sample variance ${(stats.variance*10000).toFixed(4)} pp² · not a confidence interval`;
 return `<span class="attempt-range ${marker}" role="img" aria-label="${esc(description)}" title="${esc(description)}" style="left:${left}%;width:${right-left}%;top:${top-height/2}px;height:${height}px"></span>`;
}
function overviewGraph(comparison,position,measurements=overviewMeasurements(comparison)){
 const {series}=measurements;
 const labels={'baseline-only':'Baseline','coding-agent-control':'Codex optimization','experimenter-codex':'Experimenter (Codex)',experimenter:'Experimenter',autosaddler:'AutoSaddler'};
 const rowHeight=measurements.rowHeight||64;
 let y=measurements.compact?rowHeight/2:14;
 const rows=[];
 const marks=series.map(series=>{
  rows.push({series,top:y+(measurements.compact?0:7*(series.points.length-1))});
  const marker=approachMarker(series.kind);
  const label=series.label||(labels[series.kind]||series.kind)+(series.baselineFamily?' · '+baselineFamilyLabel(series.baselineFamily):'');
  if(measurements.compact&&series.points.length>1){
   const mean=dashboardAnalysis.meanMeasurement(series.points),top=y;
   y+=rowHeight;
   const after=position(mean.score),before=mean.baseline===null?null:position(mean.baseline);
   const description=`${label} · ${mean.n} runs · Mean result ${pct(mean.score)} · Mean baseline ${mean.baseline===null?'not recorded':pct(mean.baseline)} · ${mean.pairs}/${mean.n} baseline pairs · Equal weight per run; reused baselines count once per paired run. Individual runs are shown below.`;
   const baseline=before===null?'':`<span class="progress-connector ${marker}-connector" style="top:${top-1}px;left:${Math.min(before,after)}%;width:${Math.abs(after-before)}%;opacity:.45"></span><i class="progress-point ${baselineMarker(series.baselineFamily)} attached-baseline" style="left:${before}%;top:${top-5}px"></i>`;
   return `<span class="progress-measurement" role="img" aria-label="${esc(description)}" title="${esc(description)}">${baseline}${attemptRange(mean.baselineStats,position,top,baselineMarker(series.baselineFamily),label+' baseline')}${attemptRange(mean.resultStats,position,top,marker,label+' result')}<i class="progress-point ${marker}" style="left:${after}%;top:${top-5}px"></i></span>`;
  }
  const dots=series.points.map(point=>{
   const top=y;y+=14;
   if(series.role==='baseline')return `<i class="progress-point ${baselineMarker(records.find(record=>record.run.id===point.id)?.run.baseline)} independent-baseline" style="left:${position(point.score)}%;top:${top-5}px" title="${esc('Independent baseline evaluation '+pct(point.score)+' · '+point.id)}"></i>`;
   const after=position(point.score),before=point.baseline===null?null:position(point.baseline);
   const baselineStats=measurements.acrossRuns?null:point.baselineStats,resultStats=measurements.acrossRuns?null:point.resultStats;
   const baselineClass=baselineMarker(point.baselineFamily);
   const reused=scoreSplit()==='test'&&records.find(record=>record.run.id===point.id)?.source?.baseline_test_reused_from;
   const baselineLabel=(baselineClass==='langchain-baseline-marker'?'LangChain baseline':baselineClass==='nooa-baseline-marker'?'NOOA baseline':'Baseline')+(reused?' (reused from '+reused+')':'');
   const baseline=before===null?'':`<span class="progress-connector ${marker}-connector" style="top:${top-1}px;left:${Math.min(before,after)}%;width:${Math.abs(after-before)}%;opacity:.45"></span>`+attemptRange(baselineStats,position,top,baselineClass,baselineLabel)+`<i class="progress-point ${baselineClass} attached-baseline" style="left:${before}%;top:${top-5}px" title="${esc(baselineLabel+' '+pct(point.baseline)+' · '+point.id)}"></i>`;
   const repeat=repeatedBaseline(records.find(record=>record.run.id===point.id),scoreSplit());
   const retry=scoreSplit()==='test'&&records.find(record=>record.run.id===point.id)?.source?.test_retry_protocol;
   return `<a class="progress-measurement" href="#run=${encodeURIComponent(point.id)}" aria-label="${esc('Open '+label+' run '+point.id+' · '+scoreSplit()+' '+pct(point.score))}">`+baseline+attemptRange(resultStats,position,top,marker,label)+`<i class="progress-point ${marker}${point.observed?' observed-marker':''}" style="left:${after}%;top:${top-5}px" title="${esc(label+(repeat?' selected baseline repeat · unchanged code ':point.manual?' best observed (validation-selected) ':point.observed?' best observed ':' result ')+pct(point.score)+(point.resultStats?' · attempt mean':'')+' · '+point.id+(retry?' · '+retry:'')+(before===null?' · baseline not recorded':''))}"></i></a>`;
  }).join('');
  y+=measurements.compact?Math.max(18,rowHeight-14*series.points.length):18;
  return dots;
 }).join('');
 const description=series.map(s=>`${s.label||labels[s.kind]||s.kind} · n=${s.points.length} · ${measurements.compact?'Mean '+pct(dashboardAnalysis.meanMeasurement(s.points).score):pct(s.min)+(s.points.length>1?'–'+pct(s.max):'')}`).join('; ');
 return {marks,height:y,description,rows,approachCount:series.filter(s=>s.role==='optimization').length,...measurements};
}
function variationLabels(points){
 const stats=points.flatMap(point=>[point.resultStats,point.baselineStats]).filter(Boolean);
 if(!stats.length)return null;
 const estimated=stats.filter(stat=>stat.method==='independent-task-repeats').length;
 return estimated===stats.length?{mean:'task-repeat means',spread:'estimated SD'}:estimated?{mean:'mean rewards',spread:'SD (sample or estimated; see tooltips)'}:{mean:'attempt means',spread:'sample SD'};
}
function compactOverviewLabels(graph){
 const labels={'baseline-only':'Baseline','coding-agent-control':'Codex','experimenter-codex':'Experimenter (Codex)',experimenter:'Experimenter',autosaddler:'AutoSaddler'};
 return graph.rows.map(({series,top})=>{
  const points=series.points,runs=points.map(point=>records.find(record=>record.run.id===point.id));
  const repeated=points.length>1;
  const mean=dashboardAnalysis.meanMeasurement(points);
  const score=(Number.isFinite(mean.baseline)?pct(mean.baseline)+' → ':'')+pct(mean.score);
  const delta=mean.delta;
  const badges=[];
  if(scoreSplit()==='test'&&runs.some(run=>run.source?.test_retry_protocol))badges.push('retried');
  if(scoreSplit()==='test'&&runs.some(run=>run.source?.baseline_test_reused_from))badges.push('reused baseline');
  if(runs.some(run=>run.run.status!=='completed'))badges.push('partial');
  if(points.some(point=>point.manual))badges.push('validation-selected');
  if(series.role==='optimization'&&points.some(point=>point.baseline===null))badges.push('baseline missing');
  const label=(series.label||(labels[series.kind]||series.kind)+(series.baselineFamily?' · '+baselineFamilyLabel(series.baselineFamily):''))+(repeated||graph.grouped?' · n='+points.length:'');
  const variationLabel=repeated?{mean:'run means',spread:'sample SD across runs'}:graph.acrossRuns?null:variationLabels(points);
  const variation=repeated?'<small>bars ±1 sample SD across runs</small>':variationLabel?`<small>${variationLabel.mean[0].toUpperCase()+variationLabel.mean.slice(1)} · bars ±1 ${variationLabel.spread}</small>`:graph.acrossRuns?'<small>Across-run SD unavailable · n=1</small>':'<small>Evaluation SD unavailable</small>';
  return `<div class="compact-score" style="top:${top}px" title="${esc(points.map(point=>point.id).join('\n'))}"><div>${esc(label)}</div><strong>${score}</strong>${delta===null?'':` <span title="Mean paired change">${delta>0?'+':''}${delta.toFixed(2)} pp</span>`}${mean.pairs<mean.n?`<small>${mean.pairs}/${mean.n} pairs</small>`:''}${variation}${badges.length?`<div class="compact-badges">${badges.map(badge=>`<span>${esc(badge)}</span>`).join('')}</div>`:''}</div>`;
 }).join('');
}
function overviewScoreCards(graph,comparison){
 const groups=graph.grouped?graph.series:graph.series.flatMap(series=>series.points.map(point=>({...series,points:[point]})));
 const range=values=>{if(!values.length)return 'Not recorded';const low=pct(Math.min(...values)),high=pct(Math.max(...values));return low+(low!==high?'–'+high:'');};
 return groups.map(series=>{
  const points=series.points;
  if(series.role==='baseline')return `<div class="progress-score" title="${esc(points.map(point=>point.id).join('\n'))}"><div class="muted">Independent baseline · ${points.length} measurements</div><strong>${range(points.map(point=>point.score))}</strong>${points.length>1?'<div class="muted">Observed min–max</div>':''}</div>`;
  if(points.length>1){
   const baselines=points.map(point=>point.baseline).filter(Number.isFinite);
   const deltas=points.filter(point=>Number.isFinite(point.baseline)).map(point=>100*(point.score-point.baseline));
   const delta=value=>(value>0?'+':'')+value.toFixed(2);
   const change=deltas.length?delta(Math.min(...deltas))+(Math.min(...deltas)!==Math.max(...deltas)?' to '+delta(Math.max(...deltas)):'')+' pp':'Not recorded';
   const label=optimizationLabel(records.find(record=>record.run.id===points[0].id))+' · '+baselineFamilyLabel(series.baselineFamily);
   return `<div class="progress-score" title="${esc(points.map(point=>point.id).join('\n'))}"><div class="muted">${esc(label)} · ${points.length} measurements</div><div class="muted">Run baselines ${range(baselines)}${baselines.length<points.length?' · '+baselines.length+'/'+points.length+' recorded':''}</div><strong>${range(points.map(point=>point.score))}</strong><div class="muted">Observed min–max</div><div>${change}</div><div class="muted">Paired change range${deltas.length<points.length?' · '+deltas.length+'/'+points.length+' pairs':''}</div></div>`;
  }
  const record=records.find(record=>record.run.id===points[0].id);
  const outcome=dashboardAnalysis.optimizationOutcome(record,scoreSplit());
  const ownBaseline=dashboardAnalysis.baselineEvidence(record,scoreSplit());
  const approach={...outcome,kind:series.kind,ownBaseline,delta:ownBaseline?100*(outcome.evaluation.score-ownBaseline.evaluation.score):null};
  const repeat=repeatedBaseline(record,scoreSplit()),result=repeat?'Selected baseline repeat':approach.manual?'Best observed (validation-selected)':approach.observed?'Best observed':'Selected winner';
  const point=points[0],variationLabel=variationLabels(points),variation=variationLabel?`<span class="muted">Plotted ${variationLabel.mean} ${pct(point.baseline)} → ${pct(point.score)} · bars ±1 ${variationLabel.spread}</span>`:'';
  return `<div class="progress-score" title="${esc(record.run.id)}"><span class="muted">${esc(comparisonApproachLabel(comparison,approach))} · ${result}</span><span class="muted">Run baseline ${evaluationCell(ownBaseline?.evaluation)}</span><strong>${evaluationCell(approach.evaluation)}</strong><span class="${approach.delta<0?'negative':'positive'}">${comparisonChange(approach)}</span>${variation}<span class="muted">${esc(approach.candidate.id)}${record.run.status==='completed'?'':' · '+esc(record.run.status)}</span></div>`;
 }).join('');
}
function varianceView(graph,title,reference=''){
 return `<section class="variance-view" aria-label="${esc(title)}"><h4>${esc(title)}</h4><div class="progress-track" style="height:${graph.height}px" role="group" aria-label="${esc(graph.description)}">${graph.marks}${reference}</div><div class="compact-labels" style="height:${graph.height}px">${compactOverviewLabels(graph)}</div></section>`;
}
function renderProgress(){
 const optimizationRuns=overviewRecords.filter(r=>r.optimization);
 const stats=[[new Set(overviewRecords.map(family)).size,'Benchmarks represented'],[optimizationRuns.length,'Submitted optimization runs'],[new Set(optimizationRuns.map(r=>family(r)+'/'+r.subbenchmark.id)).size,'Task splits with optimization results']];
 $('overview-counts').innerHTML=stats.map(([count,label])=>`<div><strong>${count}</strong><span>${label}</span></div>`).join('');
 const selected=dashboardAnalysis.sharedOptimizationComparisons(optimizationRuns,scoreSplit(),comparisonOverrides);
 const comparisons=selected.filter(comparison=>comparison.baseline&&comparison.approaches.length).sort(overviewComparisonOrder);
 const missing=selected.length-comparisons.length;
 $('progress-note').textContent=`${scoreSplit()==='validation'?'Validation':'Test'} scores · Averages use equal weight per run. Bars show ±1 sample SD across runs. Expand a benchmark to see its individual runs and evaluation-variance bars. Each result uses its own baseline; reused baselines count per paired run. Missing baselines are excluded from baseline and improvement means. The two spreads are never added and are not confidence intervals.`+(missing?` ${missing} comparison ${missing===1?'group lacks':'groups lack'} a baseline or approach result on this split.`:'');
 if(!comparisons.length){$('overview-progress').innerHTML=`<p class="progress-empty">No ${esc(scoreSplit())} baseline-to-result comparisons recorded.</p>`;return;}
 const measurements=new Map(comparisons.map(comparison=>[comparison,overviewMeasurements(comparison)]));
 const values=comparisons.flatMap(comparison=>measurements.get(comparison).series.flatMap(series=>series.points.flatMap(point=>[point.score,point.baseline]).filter(Number.isFinite)));
 const low=Math.min(0,...values),high=Math.max(1,...values),position=value=>(value-low)/(high-low)*100;
 const ticks=Array.from({length:5},(_,i)=>pct(low+(high-low)*i/4));
 $('overview-progress').innerHTML=`<div class="progress-axis" aria-hidden="true"><span></span><div>${ticks.map(t=>`<span>${t}</span>`).join('')}</div><span></span></div>`+comparisons.map(comparison=>{
  const r=comparison.representative;
  const official=officialResults.find(reference=>reference.benchmark===family(r)&&typeof reference.score==='number');
  const officialMarker=official?`<i class="official-progress-marker" style="left:${position(official.score)}%" title="${esc('External SOTA reference '+pct(official.score)+' · '+official.scope+' · not directly comparable')}"></i>`:'';
  const href=`#${encodeURIComponent(family(r))}/${r.subbenchmark.id}/${encodeURIComponent(r.run.id)}`;
  const selectedMeasurements=measurements.get(comparison);
  const series=selectedMeasurements.series;
  const rowHeight=window.innerWidth<=800?112:72;
  const individualSeries=series.flatMap(series=>series.points.map((point,index)=>({...series,label:(series.label||optimizationLabel(records.find(record=>record.run.id===point.id))+' · '+baselineFamilyLabel(series.baselineFamily))+' · Run '+(index+1),points:[point],min:point.score,max:point.score})));
  const graph=overviewGraph(comparison,position,{...selectedMeasurements,series,compact:true,acrossRuns:true,rowHeight});
  const individual=overviewGraph(comparison,position,{...selectedMeasurements,series:individualSeries,compact:true,grouped:false,rowHeight});
   return `<article class="progress-row compact-overview" data-progress-run="${esc(r.run.id)}"><div class="progress-label"><a href="${href}"><strong>${esc(name(family(r)))}</strong></a><span>${esc(subName(r))} · ${esc(subLabel(r))}</span><span>${esc(modelLabel(model(r)))}</span>${official?`<span title="${esc(official.scope+' · not directly comparable')}">External SOTA ${pct(official.score)} · reference only</span>`:''}</div>${varianceView(graph,"Across optimization runs · method averages",officialMarker)}<details class="compact-details"><summary>Show runs and evaluation variance</summary>${varianceView(individual,"Within-run evaluations · individual runs",officialMarker)}${graph.note?`<p class="measurement-caption">${esc(graph.note)}</p>`:''}</details></article>`;
 }).join('');
}
function renderOfficialFrontiers(){
 const represented=new Set(Object.keys(initialData.benchmarks));
 const references=officialResults.filter(reference=>represented.has(reference.benchmark));
 $('official-frontiers').innerHTML=references.map(reference=>{
  const known=typeof reference.score==='number',score=known?pct(reference.score):'Reference pending';
  const position=known?Math.max(0,Math.min(100,reference.score*100)):0;
  const visual=known?`<div class="official-track" aria-hidden="true"><span style="width:${position}%"></span><i style="left:${position}%"></i></div>`:'<div class="official-track unavailable-track" aria-hidden="true"></div>';
  const description=known?`${reference.leader} · ${reference.metric} · ${reference.scope}`:reference.note;
  return `<article class="official-row"><div class="official-heading"><div><strong>${esc(reference.benchmark_label)}</strong><span>Official version ${esc(reference.version)}</span></div><b>${esc(score)}</b></div>${visual}<p>${esc(description)}</p><div class="official-source"><span>${esc(reference.snapshot)}</span><a href="${esc(reference.source_url)}" target="_blank" rel="noreferrer">${esc(reference.source_label)} ↗</a></div></article>`;
 }).join('')||'<p class="chartcaption">No curated official benchmark references are recorded.</p>';
}
function baselineRepetitionDetails(group,latestScore){
 const links=group.runs.map(id=>`<li><a href="#${encodeURIComponent(group.benchmark)}/${group.subbenchmark}/${encodeURIComponent(id)}">${esc(id)}</a></li>`).join('');
 return `<details class="baseline-details"><summary>Details · ${group.stats.n} runs</summary><p>Latest evaluation ${pct(latestScore)}. Same baseline configuration · ${esc(group.baseline)}. Mean ±1 sample SD; not a confidence interval or an optimization gain.</p><ul>${links}</ul></details>`;
}
function baselinePlotDomain(values,zoom){
 if(!values.length)return {low:0,high:1};
 const minimum=Math.min(...values),maximum=Math.max(...values);
 if(!zoom)return {low:Math.min(0,minimum),high:Math.max(1,maximum)};
 const padding=Math.max((maximum-minimum)*.08,.01);
 return {low:minimum-padding,high:maximum+padding};
}
function renderBaselineChart(){
 const repetitions=(overviewConfig.baseline_repetitions||[]).filter(group=>group.split===scoreSplit());
 const repeatedIds=new Set(repetitions.flatMap(group=>group.runs));
 const baselineRecords=[...new Map([...overviewRecords,...records.filter(r=>repeatedIds.has(r.run.id))].map(r=>[r.run.id,r])).values()];
 const latest=new Map();
 for(const r of baselineRecords.filter(r=>!r.optimization).sort(newestSubmissionFirst)){
  const key=family(r)+'/'+r.subbenchmark.id+'/'+model(r);
  if(!latest.has(key))latest.set(key,r);
 }
 const grouped=new Map();
 for(const r of latest.values()){
  const key=family(r)+'/'+r.subbenchmark.id;
  if(!grouped.has(key))grouped.set(key,[]);
  grouped.get(key).push(r);
 }
 const zoom=$('baseline-zoom')?.checked||false;
 const values=[...latest.values()].flatMap(r=>{
  const stats=repetitions.find(group=>group.runs.includes(r.run.id))?.stats??r.results?.splits?.[scoreSplit()]?.attempt_statistics??r.results?.splits?.[scoreSplit()]?.task_repeat_statistics;
  const score=stats?.mean??performance(r).before?.score;
  return stats&&zoom?[score-stats.sd,score+stats.sd]:[score];
 }).filter(Number.isFinite);
 const {low,high}=baselinePlotDomain(values,zoom);
 const position=value=>(value-low)/(high-low)*100;
 const axis=Array.from({length:5},(_,index)=>`<span style="left:${index*25}%">${pct(low+(high-low)*index/4).replace(/\.00%$/,'%')}</span>`).join('');
 $('baseline-chart-note').textContent=`${scoreSplit()==='validation'?'Validation':'Test'} · ${zoom?'Zoomed · ':''}${pct(low)}–${pct(high)} · recorded / expected trials`;
 $('overview-baselines').innerHTML=overviewBaselineGroupOrder(grouped.values()).map(runs=>{
  const first=runs[0];
  return `<section class="baseline-group"><h3>${esc(name(family(first)))} <span>${esc(subName(first))}</span></h3><p>${esc(subLabel(first))} · ${esc(first.subbenchmark.id.slice(0,8))}</p><div class="baseline-axis" aria-hidden="true"><span>Model</span><span class="baseline-axis-track">${axis}</span><span>Score</span><span>Trials</span></div>`+runs.map(r=>{
   const e=performance(r).before,score=e?.score,date=submissionDate(r),tasks=e?.tasks||[];
   const repetition=repetitions.find(group=>group.runs.includes(r.run.id)),stats=repetition?.stats??r.results?.splits?.[scoreSplit()]?.attempt_statistics??r.results?.splits?.[scoreSplit()]?.task_repeat_statistics;
   const estimated=stats?.method==='independent-task-repeats';
   const coverage=tasks.length?`${tasks.filter(scored).length}/${tasks.length}`:e?.observed_trials!=null?`${e.observed_trials}/${e.expected_trials??'?'}`:'—';
   const displayedScore=stats?.mean??score,known=Number.isFinite(displayedScore);
   const title=`${model(r)} · ${date?date.label+' '+date.text+' UTC':'Date unavailable'} · Baseline revision ${r.source.baseline_commit||'not recorded'}`+(stats?` · Mean ${pct(stats.mean)} ±${(stats.sd*100).toFixed(2)} pp ${estimated?'estimated repeat':'sample'} SD · n=${stats.n}${estimated?'/task':''} · latest ${pct(score)}`:known?' · n=1 · Sample SD unavailable':'');
   const plot=known?attemptRange(stats,position,10,'baseline-marker',model(r),16)+`<span class="progress-point baseline-marker" style="left:${position(displayedScore)}%;top:8px" aria-hidden="true"></span>`:'';
   const value=known?pct(displayedScore)+(stats?`<span class="baseline-sd"> ±${(stats.sd*100).toFixed(2)} pp${estimated?' est.':''}</span>`:'')+`<span class="baseline-count"> · n=${stats?.n??1}${estimated?'/task':''}</span>`:'—';
   return `<div class="baseline-entry"><a class="baseline-row" data-baseline-run="${esc(r.run.id)}" href="#${encodeURIComponent(family(r))}/${r.subbenchmark.id}/${encodeURIComponent(r.run.id)}" title="${esc(title)}"><span class="baseline-model">${esc(modelLabel(model(r)))}</span><span class="baseline-track">${plot}</span><span class="baseline-score">${value}</span><span class="baseline-coverage" aria-label="${esc((repetition?'Latest run: ':'')+coverage+' recorded / expected trials')}">${coverage}</span><span class="baseline-reliability">${reliabilityCell(r)}</span></a>${repetition?baselineRepetitionDetails(repetition,score):''}</div>`;
  }).join('')+'</section>';
 }).join('')||'<p class="chartcaption">No baseline-only submissions recorded.</p>';
}
function renderOverview(){
 renderOfficialFrontiers();
 renderProgress();
 renderBaselineChart();
 const optimizationEntries=dashboardAnalysis.sharedOptimizationComparisons(overviewRecords.filter(r=>r.optimization),scoreSplit(),comparisonOverrides).map(comparison=>({comparison,record:comparisonRecord(comparison)}));
 const baselineEntries=[...groups(overviewRecords.filter(r=>!r.optimization)).values()].flatMap(runs=>[...bestByApproach(runs).values()]).map(record=>({record}));
 const entries=[...optimizationEntries,...baselineEntries].sort((a,b)=>newestSubmissionFirst(a.record,b.record));
 $('overview-rows').innerHTML=entries.map(entry=>{
  const r=entry.record,date=submissionDate(r);
  if(!entry.comparison){const p=performance(r);return `<tr data-date="${date?.time??''}"><td><a href="#${encodeURIComponent(family(r))}/${r.subbenchmark.id}">${esc(name(family(r)))} / ${esc(subName(r))}<div class="run-date">${esc(subLabel(r))} · ${r.subbenchmark.id.slice(0,8)}</div></a></td><td>${modelCell(model(r))}</td><td>${evaluationCell(p.before)}${reliabilityCell(r)}</td><td>${resultCell(p)}</td><td>${changeCell(p)}</td><td>${esc(optimizationLabel(r))} · ${esc(r.run.status)}</td><td>${date?`<time>${date.text}</time><div class="run-date">${date.label}</div>`:unavailable}</td></tr>`;}
  const comparison=entry.comparison,baseline=comparison.baseline?.evaluation,results=comparison.approaches.map(approach=>`<div class="comparison-value"><span>${esc(comparisonApproachLabel(comparison,approach))} · ${repeatedBaseline(approach.record,scoreSplit())?'Selected baseline repeat':approach.manual?'Best observed (validation-selected)':approach.observed?'Best observed':'Selected winner'}</span><div class="run-date">Run baseline ${pct(approach.ownBaseline?.evaluation.score)}</div>${evaluationCell(approach.evaluation)}</div>`).join('')||unavailable;
  const changes=comparison.approaches.map(approach=>`<div class="comparison-value"><span>${esc(comparisonApproachLabel(comparison,approach))} · vs run baseline</span>${comparisonChange(approach)}</div>`).join('')||unavailable;
  const methods=comparison.approaches.map(approach=>`<div>${esc(comparisonApproachLabel(comparison,approach))} · ${esc(approach.record.run.status)}</div>`).join('')||unavailable;
  return `<tr data-date="${date?.time??''}"><td><a href="#${encodeURIComponent(family(r))}/${r.subbenchmark.id}">${esc(name(family(r)))} / ${esc(subName(r))}<div class="run-date">${esc(subLabel(r))} · ${r.subbenchmark.id.slice(0,8)}</div></a></td><td>${modelCell(model(r))}</td><td>${comparison.baselineMode==='per-run'?comparisonBaselineCell(comparison):`<div class="run-date">Shared reference</div>${evaluationCell(baseline)}`}</td><td>${results}</td><td>${changes}</td><td>${methods}</td><td>${date?`<time>${date.text}</time><div class="run-date">${date.label}</div>`:unavailable}</td></tr>`;
 }).join('');
}
function currentRuns(){return records.filter(r=>family(r)===activeBenchmark&&r.subbenchmark.id===activeSub);}
function renderBenchmark(){
 const benchmarkRecords=records.filter(r=>family(r)===activeBenchmark),subs=[...new Map(benchmarkRecords.map(r=>[r.subbenchmark.id,r])).values()];
 if(!subs.length)return;
 if(!subs.some(r=>r.subbenchmark.id===activeSub))activeSub=subs.find(r=>r.optimization)?.subbenchmark.id||subs[0].subbenchmark.id;
 $('benchmark-name').textContent=name(activeBenchmark);
 $('sub-picker').innerHTML=subs.map(r=>`<button class="subbenchmark-card" data-sub="${r.subbenchmark.id}" aria-pressed="${r.subbenchmark.id===activeSub}"><strong>${esc(subName(r))}</strong><div class="sub-card-meta">${esc(subLabel(r))} · ${r.subbenchmark.id.slice(0,8)}</div></button>`).join('');
 document.querySelectorAll('[data-sub]').forEach(b=>b.onclick=()=>{location.hash=encodeURIComponent(activeBenchmark)+'/'+b.dataset.sub;});
 const runs=currentRuns();$('sub-title').textContent=subName(runs[0]);$('split-counts').textContent=subLabel(runs[0])+' · '+activeSub.slice(0,8);
 $('model-summary-rows').innerHTML=[...bestByModel(runs)].map(([m,r])=>{const p=performance(r);return `<tr><td><button class="model-filter-link" data-model="${esc(m)}" data-best="${r.run.id}" title="${esc(m)}">${esc(modelLabel(m))}</button></td><td>${evaluationCell(p.before)}${r.optimization?'':reliabilityCell(r)}</td><td><button class="model-winner-link" data-best="${r.run.id}">${resultCell(p)}</button></td><td>${changeCell(p)}</td><td>${runs.filter(x=>model(x)===m).length}</td></tr>`;}).join('');
 const prior=$('model-filter').value;$('model-filter').innerHTML='<option value="">All models</option>'+[...bestByModel(runs).keys()].map(m=>`<option value="${esc(m)}" title="${esc(m)}">${esc(modelLabel(m))}</option>`).join('');
 if(runs.some(r=>model(r)===prior))$('model-filter').value=prior;
 document.querySelectorAll('[data-best]').forEach(b=>b.onclick=()=>{$('model-filter').value=model(records.find(r=>r.run.id===b.dataset.best));renderRuns(b.dataset.best);});
 renderRuns();
}
function stashDetail(){$('detail-storage').append($('run-details'));}
let navigationTicket=0,runTicket=0,pendingRun=null;
function cancelRun(){runTicket++;pendingRun=null;stashDetail();$('run-expansion')?.remove();activeRecord=null;}
function loadingMessage(container,message,retry){
 container.replaceChildren();container.setAttribute('role','status');container.setAttribute('aria-live','polite');
 if(!retry){const spinner=document.createElement('span');spinner.className='loading-spinner';spinner.setAttribute('aria-hidden','true');container.append(spinner);}
 const text=document.createElement('p');text.textContent=message;container.append(text);
 if(retry){const button=document.createElement('button');button.className='rowbutton';button.textContent='Retry';button.onclick=retry;container.append(button);}
}
async function showRun(id,view){
 const summary=currentRuns().find(record=>record.run.id===id);
 if(!summary)return;
 cancelRun();pendingRun=id;const ticket=runTicket;
 document.querySelectorAll('[data-run]').forEach(row=>{const selected=row.dataset.run===id;row.classList.toggle('selected',selected);row.querySelector('button').setAttribute('aria-expanded',String(selected));});
 const expansion=document.createElement('tr');expansion.id='run-expansion';const cell=document.createElement('td');cell.colSpan=8;expansion.append(cell);
 document.querySelector(`[data-run="${id}"]`).after(expansion);
 loadingMessage(cell,'Loading run details…');cell.setAttribute('aria-busy','true');
 try{
  const record=await dataStore.get(summary.detail_path);
  if(ticket!==runTicket)return;
  if(record.run?.id!==id)throw new Error('Run payload does not match the selection');
  pendingRun=null;renderRun(record);
  if(view==='trace'){openTab('trace');openTraceAnalysis(record);}
  if(view==='budget'&&record.optimization)openTab('budget');
 }catch(error){
  if(ticket!==runTicket)return;
  cell.setAttribute('aria-busy','false');loadingMessage(cell,'Unable to load run details.',()=>showRun(id,view));
  console.error('Run loading failed',error);
 }
}
function renderRuns(preferredId=activeRecord?.run.id){
 cancelRun();
 const runs=currentRuns().filter(r=>!$('model-filter').value||model(r)===$('model-filter').value).sort((a,b)=>(b.run.recorded_at||'').localeCompare(a.run.recorded_at||''));
 $('run-rows').innerHTML=runs.map(r=>{const p=performance(r);return `<tr data-run="${r.run.id}"><td><button class="run-select" title="${esc(r.optimization?.name||r.optimization?.run_id||r.run.id)}" aria-expanded="false" aria-controls="run-details">${esc(runLabel(r))}</button><div class="run-date">Recorded ${esc(r.run.recorded_at||'date unavailable')} · ${esc(r.run.status)}</div></td><td>${modelCell(model(r))}</td><td class="mono">${commitLink(r,'baseline_commit',true)}</td><td>${evaluationCell(p.before)}${r.optimization?'':reliabilityCell(r)}</td><td>${resultCell(p)}</td><td>${changeCell(p)}</td><td>${r.optimization?r.optimization.max_round+' / '+r.optimization.candidate_count:'Baseline only'}</td><td class="mono">${commitLink(r,'experimenter_commit',true)}</td></tr>`;}).join('');
 document.querySelectorAll('[data-run]').forEach(row=>row.onclick=event=>{if(!event.target.closest('a'))selectRun(row);});
 const selected=runs.find(r=>r.run.id===preferredId);
 if(selected)showRun(selected.run.id);else activeRecord=null;
}
function selectRun(row){
 const section=document.querySelector('.runsection'),top=row.getBoundingClientRect().top;
 section.style.minHeight=section.clientHeight+'px';
 if((activeRecord?.run.id||pendingRun)===row.dataset.run){cancelRun();row.querySelector('button').setAttribute('aria-expanded','false');row.classList.remove('selected');}else showRun(row.dataset.run);
 section.style.minHeight='0px';
 const restore=()=>{const target=scrollY+row.getBoundingClientRect().top-top;section.style.minHeight=Math.max(section.clientHeight,target+innerHeight-(section.getBoundingClientRect().top+scrollY))+'px';scrollTo({top:target,behavior:'instant'});};restore();requestAnimationFrame(restore);
}
function renderRun(record){
 const id=record.run.id;
 const openTasks=activeRecord?.run.id===id?[...document.querySelectorAll('[data-candidate][aria-expanded="true"]')].map(b=>b.dataset.candidate):[];
 stashDetail();$('run-expansion')?.remove();activeRecord=record;
 configureRunTabs();
 normalizeRecord(record);candidates=normalized.get(id);baselineId=activeRecord.optimization?.baseline||'baseline';
 best=candidates.reduce((a,b)=>(b.evaluations.validation?.score??-Infinity)>(a.evaluations.validation?.score??-Infinity)?b:a,candidates[0]);
 document.querySelectorAll('[data-run]').forEach(row=>{const selected=row.dataset.run===id;row.classList.toggle('selected',selected);row.querySelector('button').setAttribute('aria-expanded',String(selected));});
 const expansion=document.createElement('tr');expansion.id='run-expansion';const cell=document.createElement('td');cell.colSpan=8;cell.append($('run-details'));expansion.append(cell);document.querySelector(`[data-run="${id}"]`).after(expansion);
 $('run-detail-title').textContent=runLabel(activeRecord);
 $('run-status').textContent=activeRecord.run.status;
 $('run-score-note').textContent=runScoreNote(activeRecord);
 const roles={agent:model(activeRecord),...activeRecord.optimization?.models};$('model-config').innerHTML=Object.entries({agent:'Agent under test',smart:['coding-agent-control','experimenter-codex'].includes(optimizationKind(activeRecord))?'Coding agent':'Experimenter · smart',fast:'Experimenter · fast',verifier:'Verifier'}).map(([k,v])=>`<dt>${v}</dt><dd class="mono source-path">${esc(roles[k]??'Not recorded')}</dd>`).join('');
 $('run-provenance').innerHTML=Object.entries({'Run ID':id,'Native run ID':activeRecord.optimization?.run_id??id,'Recorded name':activeRecord.optimization?.name||activeRecord.run.profile,...activeRecord.source,'Record digest':activeRecord.artifacts.record_digest,'Metric / protocol':activeRecord.subbenchmark.protocol.metric,'Task manifest':JSON.stringify(activeRecord.subbenchmark.task_ids)}).map(([k,v])=>`<dt>${esc(k)}</dt><dd class="mono source-path">${['experimenter_commit','baseline_commit','registry_commit'].includes(k)?commitLink(activeRecord,k):k==='config_path'?(buildFileLink(v)||esc(v??'Not recorded')):esc(v??'Not recorded')}</dd>`).join('');
 $('repository-artifacts').innerHTML=artifactLinks(activeRecord);
 $('resolved-config').innerHTML=linkedConfig(activeRecord);
 renderHistory();renderCandidateRows();renderCoverageComparison();renderLineageGraph();renderTraceSummary();renderEfficiency();resetHeatmap();renderUsage(activeRecord);renderOptimizationBudget(activeRecord);
 for(const id of openTasks){const b=[...document.querySelectorAll('[data-candidate]')].find(b=>b.dataset.candidate===id);if(b)b.click();}
 sizeDetails();
}
const reportCache=new Map();
function renderTraceSummary(){
 const analysis=activeRecord.results.trace_analysis;
 $('trace-analysis-content').innerHTML='';
 $('trace-analysis-summary').innerHTML=analysis?`<h3>Trace issues · ${analysis.finding_count??'Not recorded'}</h3><p>${esc(analysis.headline||'')}</p><p class="chartcaption">Categories: ${esc(Object.entries(analysis.category_counts||{}).map(([key,n])=>key+': '+n).join(' · ')||'None recorded')}</p><button class="rowbutton" id="trace-analysis-open">Open detailed analysis</button>`:'<p>No trace analysis recorded for this run.</p>';
 $('trace-analysis-open')?.addEventListener('click',()=>openTraceAnalysis(activeRecord));
}
async function openTraceAnalysis(item){
 const analysis=item.results.trace_analysis;
 if(!analysis?.report_path)return;
 history.replaceState(null,'',`#${encodeURIComponent(family(item))}/${item.subbenchmark.id}/${encodeURIComponent(item.run.id)}/trace`);
 const container=$('trace-analysis-content');container.textContent='Loading the detailed report…';
 try{
  let report=reportCache.get(analysis.report_path);
  if(!report){const response=await fetch(`./${analysis.report_path}`);if(!response.ok)throw new Error(`HTTP ${response.status}`);report=await response.json();reportCache.set(analysis.report_path,report);}
  if(activeRecord?.run.id===item.run.id)renderTraceAnalysis(item,report);
 }catch(error){if(activeRecord?.run.id===item.run.id)container.textContent='Detailed report unavailable: '+error.message;}
}
    function renderEvidence(evidence) {
      const humanize=value=>String(value||'unknown').replaceAll('_',' ');
      const number=value=>value==null?'—':String(value);
      return (evidence || []).map(item => {
        const origin = item.agent_name ? `${item.agent_name}.${item.method_name || 'unknown'}()` : 'origin unavailable';
        return `<div class="evidence-card"><div class="meta">${esc(origin)} · ${esc(humanize(item.content_type))} · ${esc(item.trace)} · session ${esc(item.session_id)} · turn ${number(item.turn_index)} · ${esc(item.location)}</div><p>${esc(item.excerpt)}</p></div>`;
      }).join('');
    }
    function renderTraceAnalysis(item, report) {
      const analysis = item.results.trace_analysis;
      const number=value=>value==null?'—':String(value);
      const percent=pct, duration=seconds, humanize=value=>String(value||'unknown').replaceAll('_',' ').replaceAll('-',' ');
      const catalog = new Map((report.evidence_catalog || []).map(candidate => [candidate.ref,candidate]));
      const findings = (report.findings || []).filter(finding => finding.is_issue === true);
      const categories = Object.entries(report.summary?.category_counts || {}).sort((a,b) => Number(b[1])-Number(a[1])).map(([name,count]) => `<span class="category-chip">${esc(humanize(name))}<strong>${number(count)}</strong></span>`).join('');
      const agentCards = (report.reviewers || []).map(agent => {
        const finalAgent = agent.id === 'final-reviewer';
        const agentFindings = finalAgent ? findings : findings.filter(finding => (finding.evidence_refs || []).some(ref => catalog.get(ref)?.extractor === agent.id));
        const timing = report.timing?.agents?.[agent.id] || {};
        const model = finalAgent ? report.configuration?.final_model : report.configuration?.batch_model;
        const batches = agent.successful_batch_count == null ? '—' : `${number(agent.successful_batch_count)} completed / ${number(agent.failed_batch_count)} failed`;
        return `<article class="agent-card"><h4>${esc(humanize(agent.id))}</h4><div class="meta">${esc(agent.kind)} · ${esc(model || 'model not recorded')}</div><div class="agent-metrics">
          <span>Candidates</span><strong>${number(agent.candidate_count)}</strong><span>Supported findings</span><strong>${number(agentFindings.length)}</strong>
          <span>Batches</span><strong>${esc(batches)}</strong>
          <span>Extraction</span><strong>${duration(timing.extraction_seconds)}</strong><span>Review</span><strong>${finalAgent ? duration(report.timing?.final_review_seconds) : duration(timing.review_seconds)}</strong>
        </div>${(agent.errors || []).length ? `<details><summary>Agent errors (${number(agent.errors.length)})</summary><pre>${esc(agent.errors.join('\n\n'))}</pre></details>` : ''}</article>`;
      }).join('');
      const findingCard = finding => {
        const evidence = finding.evidence || [];
        const traces = new Set(evidence.map(item => item.trace));
        const contributors = [...new Set((finding.evidence_refs || []).map(ref => catalog.get(ref)?.extractor).filter(Boolean))];
        const severity = ['critical','high','medium','low','info'].includes(finding.severity) ? finding.severity : 'info';
        return `<article class="finding-card"><div class="finding-head"><h4>${esc(finding.summary)}</h4><span class="severity-chip ${severity}">${esc(severity)}</span></div>
          <p>${esc(finding.explanation)}</p><div class="finding-meta"><span>${percent(finding.confidence)} confidence</span><span>${number(finding.occurrences)} occurrences</span><span>${number(finding.evidence_refs?.length || 0)} evidence groups</span><span>${number(traces.size)} affected traces</span></div>
          <div class="agent-tags"><span class="agent-tag">Subject: ${esc(humanize(finding.subject))}</span><span class="agent-tag">Basis: ${esc(humanize(finding.evidence_basis))}</span>${contributors.map(id => `<span class="agent-tag">${esc(humanize(id))}</span>`).join('')}</div>
          <details><summary>Evidence (${number(evidence.length)})</summary>${renderEvidence(evidence)}</details></article>`;
      };
      const subjectOrder = ['analyzed_agent','agent_under_test','experimenter','harness','infrastructure','unknown'];
      const subjectLabels = {analyzed_agent:'Analyzed agent',agent_under_test:'Agent under test',experimenter:'Experimenter',harness:'Harness',infrastructure:'Infrastructure',unknown:'Unknown attribution'};
      const subjects = [...new Set(findings.map(finding => finding.subject || 'unknown'))].sort((a,b) => {
        const left = subjectOrder.indexOf(a), right = subjectOrder.indexOf(b);
        return (left < 0 ? subjectOrder.length : left) - (right < 0 ? subjectOrder.length : right);
      });
      const findingSections = subjects.map(subject => {
        const matching = findings.filter(finding => (finding.subject || 'unknown') === subject);
        return `<section class="finding-subject"><h4>${esc(subjectLabels[subject] || humanize(subject))} (${number(matching.length)})</h4>${matching.map(findingCard).join('')}</section>`;
      }).join('');
      const unresolved = [...(report.summary?.unresolved_refs || report.unresolved_refs || [])];
      const unresolvedCount = Number(report.summary?.unresolved_candidate_group_count ?? unresolved.length);
      const analyzedAgents = report.source?.analyzed_agent_names || [];
      const unresolvedEvidence = unresolved.map(ref => catalog.get(ref)?.evidence).filter(Boolean);
      const batchReviews = (report.batch_reviews || []).map(review => `<details><summary>${esc(humanize(review.reviewer))} · batch ${number(review.batch)} · ${number(review.evidence_refs?.length || 0)} candidates${review.error ? ' · failed' : ''}</summary><pre>${esc(review.error || review.summary || 'No summary returned.')}</pre></details>`).join('');
      const traceRows = (report.trace_overviews || []).map(trace => `<tr><td>${esc(trace.trace)}</td><td class="num">${number(trace.turn_count)}</td><td class="num">${number(trace.runtime_errors)}</td><td class="num">${duration(Number(trace.duration_ms || 0)/1000)}</td><td class="num">${number(trace.prompt_tokens)}</td><td class="num">${number(trace.completion_tokens)}</td></tr>`).join('');
      const drawer = $('trace-analysis-content');
      drawer.innerHTML = `<div class="detail"><div class="detail-head"><div><div class="eyebrow">Trace analysis</div><h2>${esc(name(family(item)))} · ${esc(modelLabel(item.run.model))}</h2><div class="meta">${esc(item.run.id)}</div></div></div>
        <div class="action-row"><a class="text-link" href="./${esc(analysis.report_path)}" download>Download full JSON</a></div>
        <div class="analysis-summary"><p><strong>${esc(report.summary?.headline || 'Trace analysis')}</strong></p><p>${esc(report.summary?.overall_assessment || '')}</p></div>
        <div class="analysis-grid"><div class="analysis-stat"><span>Analyzed agent</span><strong>${esc(analyzedAgents.join(', ') || 'Unknown')}</strong></div><div class="analysis-stat"><span>Issue groups</span><strong>${number(findings.length)}</strong></div><div class="analysis-stat"><span>Affected traces</span><strong>${number(report.summary?.affected_trace_count)}</strong></div><div class="analysis-stat"><span>Candidates reviewed</span><strong>${number(report.coverage?.model_reviewed_candidate_count)}</strong></div><div class="analysis-stat"><span>Unresolved</span><strong>${number(unresolvedCount)}</strong></div></div>
        <section class="detail-section"><h3>Issue categories</h3><div class="category-list">${categories || '<span class="meta">No issue categories identified.</span>'}</div></section>
        <section class="detail-section"><h3>Analysis agents</h3><div class="agent-list">${agentCards}</div></section>
        <section class="detail-section"><h3>Main findings for the analyzed agent</h3>${findingSections || '<div class="empty">No actionable trace issues identified.</div>'}</section>
        <details class="detail-section"><summary>Unresolved evidence (${number(unresolvedCount)})</summary>${unresolvedEvidence.length ? renderEvidence(unresolvedEvidence) : unresolvedCount ? '<p class="section-copy">Reference-level unresolved evidence was not persisted for this report.</p>' : '<p class="section-copy">Every extracted candidate received a final disposition.</p>'}</details>
        <details class="detail-section"><summary>Reviewer handoffs (${number(report.batch_reviews?.length || 0)})</summary>${batchReviews || '<p class="section-copy">No batch handoffs were recorded.</p>'}</details>
        <details class="detail-section"><summary>Per-trace statistics (${number(report.trace_overviews?.length || 0)})</summary><div class="analysis-table-wrap"><table class="analysis-table"><thead><tr><th>Trace</th><th class="num">Turns</th><th class="num">Errors</th><th class="num">Duration</th><th class="num">Prompt tokens</th><th class="num">Completion tokens</th></tr></thead><tbody>${traceRows}</tbody></table></div></details>
        <details class="detail-section"><summary>Technical metadata and timings</summary><pre>${esc(JSON.stringify({configuration:report.configuration,timing:report.timing,coverage:report.coverage,source:report.source},null,2))}</pre></details></div>`;
    }

function sizeDetails(){const width=document.querySelector('.runsection').clientWidth-2;if(width<1)return;$('run-details').style.width=width+'px';document.querySelectorAll('.candidate-tasks').forEach(el=>el.style.width=Math.max(200,width-(innerWidth<=650?32:44))+'px');}
function renderHistory(){
 const valid=candidates.filter(c=>typeof c.evaluations.validation?.score==='number');
 const tested=candidates.filter(c=>typeof c.evaluations.test?.score==='number');
 $('history-note').textContent=activeRecord.optimization?`${candidates.length} candidate records. Validation by generation; ${tested.length} submitted test evaluation${tested.length===1?'':'s'}. Round completion and stop reason are not inferred.`:'No optimization history recorded.';
 $('baseline-metrics').innerHTML=activeRecord.optimization?'':`<table><thead><tr><th>Split / primary metric</th><th>Score</th><th>Recorded / expected trials</th><th>Harness errors</th><th>Input / output tokens</th><th>Duration</th></tr></thead><tbody>${Object.entries(activeRecord.results.splits).map(([split,e])=>`<tr><td>${esc(split)}<div class="run-date">${esc(e.primary_metric?.label||'Mean reward')}</div></td><td>${pct(e.primary_metric?.value??e.mean_reward_over_expected)}</td><td>${e.observed_trials??'—'} / ${e.expected_trials??'—'}</td><td>${reliabilityCell(activeRecord,split)}</td><td>${e.tokens?.input_tokens??'—'} / ${e.tokens?.output_tokens??'—'}</td><td>${seconds(e.elapsed_seconds)}</td></tr>`).join('')}</tbody></table>${reliabilityDetails(activeRecord)}`;
 $('history-chart').toggleAttribute('hidden',!activeRecord.optimization||!valid.length);
 $('history-legend').toggleAttribute('hidden',!activeRecord.optimization||!valid.length);
 renderGenerationProgress();
}
function taskComparison(tasks,referenceTasks,manifest=[]){
 const means=trials=>{
  const values=new Map();
  for(const t of trials){if(!scored(t))continue;const v=values.get(t.id)||{sum:0,n:0};v.sum+=t.reward;v.n++;values.set(t.id,v);}
  return new Map([...values].map(([id,v])=>[id,v.sum/v.n]));
 };
 const current=means(tasks),reference=means(referenceTasks);
 const ids=[...new Set([...manifest,...tasks.map(t=>t.id),...referenceTasks.map(t=>t.id)])];
 const rows=ids.map(id=>{const before=reference.get(id),after=current.get(id),delta=before!=null&&after!=null?after-before:null;return {id,before,after,delta,change:delta===null?'unavailable':Math.abs(delta)<1e-9?'unchanged':delta>0?'improved':'regressed'};});
 const matched=rows.filter(r=>r.delta!==null),mean=key=>matched.length?matched.reduce((sum,r)=>sum+r[key],0)/matched.length:null;
 return {rows,matched:matched.length,before:mean('before'),after:mean('after'),delta:mean('delta')};
}
function signedPoints(value){return value==null?'Not available':(value>0?'+':'')+(value*100).toFixed(2)+' pp';}
function matchedDetails(comparison,reference){
 const labels={improved:'Improved',unchanged:'Unchanged',regressed:'Regressed',unavailable:'Unavailable'};
 return `<section class="matched-comparison"><h3>Matched-task comparison · ${esc(reference)}</h3><p class="chartcaption">${comparison.matched}/${comparison.rows.length} tasks scored by both candidates. Each task has equal weight; repeated scored trials are averaged per task. Candidate means follow the selected attempt view; reference means use all saved scored trials. Errors and missing scores are excluded, never filled with zero.</p><p class="matched-score">${pct(comparison.before)} → ${pct(comparison.after)} <strong>${signedPoints(comparison.delta)}</strong></p><div class="matched-groups">${Object.entries(labels).map(([key,label])=>{
  const rows=comparison.rows.filter(r=>r.change===key);
  return `<details class="matched-group ${key}"><summary>${rows.length} ${label}</summary>${rows.length?`<div class="table-scroll"><table><thead><tr><th>Task</th><th>Reference mean</th><th>Candidate mean</th><th>Δ reward</th></tr></thead><tbody>${rows.map(r=>`<tr><td class="source-path">${esc(r.id)}</td><td>${number(r.before)}</td><td>${number(r.after)}</td><td>${r.delta==null?'—':number(r.delta)}</td></tr>`).join('')}</tbody></table></div>`:'<p>No tasks in this category.</p>'}</details>`;
 }).join('')}</div></section>`;
}
function renderCoverageComparison(){
 const panel=$('coverage-comparison');panel.hidden=!activeRecord.optimization;
 if(panel.hidden)return;
 const split=scoreSplit(),baseline=dashboardAnalysis.baselineEvidence(activeRecord,split),manifest=activeRecord.subbenchmark.task_ids.validation||[];
 const complete=candidates.filter(c=>c.id!==baselineId&&typeof c.evaluations.validation?.score==='number').filter(c=>{
  const tasks=c.evaluations.validation.tasks||[],ids=new Set(tasks.map(t=>t.id));
  return tasks.length>0&&tasks.every(scored)&&manifest.length>0&&manifest.every(id=>ids.has(id));
 }).reduce((a,c)=>!a||c.evaluations.validation.score>a.evaluations.validation.score?c:a,null);
 const outcome=dashboardAnalysis.optimizationOutcome(activeRecord,split),original=candidates.find(c=>c.id===outcome?.candidate.id)||best;
 const chosen={...original,evaluations:{...original.evaluations,[split]:outcome?.evaluation}};
 const entries=[[chosen,repeatedBaseline(activeRecord,split)?'Selected baseline repeat · unchanged code':activeRecord.optimization.winner?'Recorded winner':'Best observed validation'],...(complete&&complete.id!==chosen.id?[[complete,'Highest validation score with complete task coverage']]:[])];
 panel.innerHTML=`<h3>Score and coverage · ${esc(split)}</h3><p class="chartcaption">Candidate choices use validation, never test. Complete task coverage means every manifest task has a score and every recorded trial is scored; it does not establish that all planned repetitions ran. Recorded scores and winner selection are unchanged.</p><div class="table-scroll"><table class="coverage-comparison-table"><thead><tr><th>Candidate</th><th>Recorded score</th><th>Scored / recorded trials</th><th>Matched tasks</th><th>Matched Δ vs baseline</th></tr></thead><tbody>${entries.map(([c,label])=>{
  const e=c.evaluations[split],tasks=e?.tasks||[],paired=taskComparison(tasks,baseline?.evaluation.tasks||[],activeRecord.subbenchmark.task_ids[split]||[]);
  return `<tr><td><button class="textbutton" data-coverage-candidate="${esc(c.id)}">${esc(c.id)}</button><div class="run-date">${label}</div></td><td>${pct(e?.score)}</td><td>${tasks.length?tasks.filter(scored).length+'/'+tasks.length:'Not recorded'}</td><td>${tasks.length&&baseline?.evaluation.tasks?.length?paired.matched+'/'+paired.rows.length:'Not recorded'}</td><td>${signedPoints(paired.delta)}</td></tr>`;
 }).join('')}</tbody></table></div>${complete?'':'<p class="chartcaption">No non-baseline candidate has complete validation task coverage in this snapshot.</p>'}`;
 panel.querySelectorAll('[data-coverage-candidate]').forEach(b=>b.onclick=()=>{const toggle=[...document.querySelectorAll('[data-candidate]')].find(t=>t.dataset.candidate===b.dataset.coverageCandidate);if(toggle.getAttribute('aria-expanded')!=='true')toggle.click();renderCandidateTasks(b.dataset.coverageCandidate,split);$('task-content-'+b.dataset.coverageCandidate).scrollIntoView({block:'nearest'});});
}
function reliabilityDetails(record){
 const split=scoreSplit(),failures=(record.results.failures||[]).filter(f=>f.split===split),types=new Map();
 for(const f of failures){const type=f.type||'Unspecified';if(!types.has(type))types.set(type,[]);types.get(type).push(f);}
 return `<section class="reliability-details"><h3>Evaluation reliability · ${esc(split)}</h3>${reliabilityCell(record)}<p class="chartcaption">Error rate uses observed trials as the denominator. Recorded error types describe harness/evaluation failures, not necessarily infrastructure faults. ${failures.length} saved error summaries; these may not cover every counted error.</p>${[...types].map(([type,items])=>`<details><summary>${esc(type)} · ${items.length} saved summaries</summary><ul>${items.map(f=>`<li><span class="mono">${esc(f.task_id||f.trial||'Task not recorded')}</span><p class="source-path">${esc(f.message||'Message not recorded')}</p></li>`).join('')}</ul></details>`).join('')}</section>`;
}
function reliabilityCell(record,split=scoreSplit()){
 const e=record.results.splits[split],errors=e?.harness_error_count,total=e?.observed_trials;
 if(typeof errors!=='number'||typeof total!=='number'||total<=0)return '<span class="run-date">Error rate unavailable</span>';
 return `<span class="reliability ${errors?'has-errors':''}" title="${errors} recorded harness errors / ${total} observed trials. Errors are not equivalent to zero-reward task failures.">${errors}/${total} errors · ${pct(errors/total)}</span>`;
}
function renderCandidateRows() {
 $('candidate-rows').innerHTML=candidates.map(c=>{
 const smoke=c.smoke.flatMap(e=>e.tasks), clean=smoke.filter(t=>t.status==='completed'&&t.outcome!=='errored').length;
 return `<tr class="candidate-summary"><td><button class="candidate-toggle" data-candidate="${esc(c.id)}" aria-expanded="false" aria-controls="tasks-${esc(c.id)}">${esc(c.id)} <span>+</span></button></td><td>${c.round}</td><td>${esc(c.parent||'—')}</td><td>${c.parent?(smoke.length?`${clean}/${smoke.length} clean trials<div class="run-date">Completion evidence only</div>`:unavailable):'Not applicable'}</td>${['train','validation','test'].map(split=>`<td class="numeric">${candidateScoreCell(c,split)}</td>`).join('')}<td>${outcomeBar(c.evaluations.validation.tasks,true)}<div class="run-date">${Object.entries(counts(c.evaluations.validation.tasks)).filter(([,n])=>n).map(([k,n])=>`${n} ${outcomeLabels[k]}`).join(' · ')}</div></td><td>${selection(c)}</td></tr><tr id="tasks-${esc(c.id)}" class="candidate-tasks-row" hidden><td colspan="9"><div class="candidate-tasks" id="task-content-${esc(c.id)}"></div></td></tr>`;
 }).join('');
 document.querySelectorAll('[data-candidate]').forEach(button=>button.addEventListener('click',()=>{
  const expanded=button.getAttribute('aria-expanded')!=='true'; button.setAttribute('aria-expanded',String(expanded)); button.querySelector('span').textContent=expanded?'−':'+';
  $('tasks-'+button.dataset.candidate).hidden=!expanded;
  if(expanded)renderCandidateTasks(button.dataset.candidate);
 }));
}
function renderCandidateTasks(id, split='validation', reference=baselineId, filter='all', attempt='all') {
 const c=candidates.find(c=>c.id===id), ref=candidates.find(c=>c.id===reference);
 const evaluation=c.evaluations[split],referenceEvaluation=reference===baselineId?dashboardAnalysis.baselineEvidence(activeRecord,split)?.evaluation:ref?.evaluations[split],allTasks=split==='smoke'?c.smoke.flatMap(e=>e.tasks):evaluation?.tasks;
 const attempts=[...new Set((allTasks||[]).map(t=>t.attempt).filter(a=>a!=null))];
 const tasks=attempt==='all'?allTasks:allTasks?.filter(t=>String(t.attempt)===attempt);
 const prior=new Map();
 for(const t of referenceEvaluation?.tasks||[]){if(!scored(t))continue;const old=prior.get(t.id)||{sum:0,n:0};old.sum+=t.reward;old.n++;prior.set(t.id,old);}
 for(const [key,t] of prior)prior.set(key,{reward:t.sum/t.n,outcome:'partial'});
 const content=$('task-content-'+id);
 content.innerHTML=`<div class="task-detail-head"><h3>${esc(id)} · task outcomes</h3><div class="task-controls"><label>Evaluation split<select data-control="split">${['train','validation','test','smoke'].map(key=>`<option value="${key}"${key===split?' selected':''}>${key==='smoke'?'Smoke / other training subsets':key}</option>`).join('')}</select></label>${c.parent&&split!=='smoke'?`<label>Compare with<select data-control="reference"><option value="${esc(baselineId)}"${reference===baselineId?' selected':''}>Baseline · ${esc(baselineId)}</option>${c.parent!==baselineId?`<option value="${esc(c.parent)}"${reference===c.parent?' selected':''}>Parent · ${esc(c.parent)}</option>`:''}</select></label>`:''}</div></div>`;
 if(!tasks?.length){content.insertAdjacentHTML('beforeend',`<p class="no-task-eval">${evaluation?.score!=null?'Aggregate score '+pct(evaluation.score)+' is recorded; task-level trials are unavailable.':'No evaluation recorded for this candidate and split.'}</p>`);}
 else {
  const taskCounts=counts(tasks);
  content.insertAdjacentHTML('beforeend',`<div class="evaluation-history"><strong>${split==='smoke'?'Saved training-subset evidence':`Recorded score ${pct(evaluation.score)}`}</strong><p class="chartcaption">${tasks.filter(scored).length}/${tasks.length} scored trials · ${split==='smoke'?c.smoke.length+' saved smoke/subset scope(s). Different scope from full training; excluded from training score.':'Saved evaluation record. Aggregate uses its recorded scoring policy; attempt-level variation is shown only with complete comparable scores.'}</p></div><label class="evaluation-choice">Task outcomes for <select data-control="attempt" aria-label="Task outcomes for"><option value="all">All saved trials · ${split}</option>${attempts.map(a=>`<option value="${esc(a)}"${String(a)===attempt?' selected':''}>Attempt ${esc(a)}</option>`).join('')}</select></label><div class="task-bar-caption"><span>${tasks.length} recorded trials</span><span>Bar width = trial count</span></div>${outcomeBar(tasks)}<div class="outcome-legend">${Object.entries(taskCounts).map(([key,n])=>`<span><i class="outcome-key ${key}"></i>${outcomeLabels[key]} <strong>${n}</strong></span>`).join('')}</div>`);
  if(split!=='smoke')content.insertAdjacentHTML('beforeend',attemptVariation(allTasks));
  if(c.parent&&split!=='smoke')content.insertAdjacentHTML('beforeend',matchedDetails(taskComparison(tasks,referenceEvaluation?.tasks||[],activeRecord.subbenchmark.task_ids[split]||[]),reference));
  content.insertAdjacentHTML('beforeend',`<label class="outcome-filter">Show tasks<select data-control="filter">${['all',...Object.keys(taskCounts)].map(key=>`<option value="${key}"${key===filter?' selected':''}>${key==='all'?'All tasks':outcomeLabels[key]}</option>`).join('')}</select></label><div class="task-list-scroll"><table class="task-result-table"><caption>Task scores · ${esc(id)} · ${split} · saved evaluation</caption><thead><tr><th>Task ID / attempt</th><th>Outcome</th><th class="numeric">Reward</th>${c.parent&&split!=='smoke'?`<th class="numeric">${esc(reference)}</th><th class="numeric">Δ reward</th>`:''}<th class="numeric">Trial duration</th><th class="numeric">Input / output tokens</th></tr></thead><tbody>${tasks.filter(t=>filter==='all'||t.outcome===filter).map(t=>{
   const r=prior.get(t.id), delta=scored(t)&&r&&scored(r)?t.reward-r.reward:null;
   t={...t,input_tokens:t.usage?.input_tokens??t.input_tokens,output_tokens:t.usage?.output_tokens??t.output_tokens};
   return `<tr data-task-id="${esc(t.id)}"><td class="mono" title="${esc(t.trial_id||'Trial ID unavailable')}">${esc(t.id)}<div class="run-date">Attempt ${esc(t.attempt??'not recorded')}</div></td><td><i class="outcome-key ${t.outcome}"></i>${outcomeLabels[t.outcome]}</td><td class="numeric">${number(t.reward)}</td>${c.parent&&split!=='smoke'?`<td class="numeric">${r?number(r.reward):'—'}</td><td class="numeric ${delta>0?'positive':delta<0?'negative':''}">${delta===null?'—':(delta>0?'+':'')+number(delta)}</td>`:''}<td class="numeric">${seconds(t.seconds)}</td><td class="numeric">${t.input_tokens==null&&t.output_tokens==null?'Not recorded':`${t.input_tokens??'—'} / ${t.output_tokens??'—'}`}</td></tr>`;
  }).join('')}</tbody></table></div><p class="chartcaption">Rewards use a 0–1 scale. Errors and unscored trials are separate from zero reward. Duration is trial finished_at − started_at, including setup and verification. Hover a task ID for its recorded trial identifier. Reference scores average scored trials per exact task ID.</p>`);
 }
 sizeDetails();
 content.querySelectorAll('[data-control]').forEach(control=>control.addEventListener('change',()=>{
  const nextSplit=content.querySelector('[data-control="split"]').value;
  renderCandidateTasks(id,nextSplit,content.querySelector('[data-control="reference"]')?.value||baselineId,control.dataset.control==='filter'?control.value:'all',control.dataset.control==='split'?'all':content.querySelector('[data-control="attempt"]')?.value||'all');
  content.querySelector(`[data-control="${control.dataset.control}"]`)?.focus({preventScroll:true});
 }));
}
function candidateHasErrors(candidate) {
 return [...Object.values(candidate.evaluations||{}),...(candidate.smoke||[])].some(evaluation=>
  evaluation.error_count>0||(evaluation.tasks||[]).some(task=>task.outcome==='errored')
 );
}
function renderLineageGraph() {
 const positions=new Map(), maxRound=Math.max(...candidates.map(c=>c.round));
 const maxRows=Math.max(...candidates.map(c=>candidates.filter(p=>p.round===c.round).length));
 const width=48+(maxRound+1)*270,height=70+maxRows*110;
 $('lineage-graph').style.width=width+'px';$('lineage-graph').style.height=height+'px';
 for(let round=0;round<=maxRound;round++){
  const group=candidates.filter(c=>c.round===round);
  group.forEach((c,i)=>positions.set(c.id,{x:24+round*270,y:50+(maxRows-group.length)*55+i*110}));
 }
 const edges=candidates.filter(c=>c.parent).map(c=>{
  const from=positions.get(c.parent),to=positions.get(c.id);
  return `<path data-parent="${esc(c.parent)}" data-child="${esc(c.id)}" d="M ${from.x+212} ${from.y+42} C ${from.x+240} ${from.y+42}, ${to.x-30} ${to.y+42}, ${to.x} ${to.y+42}" marker-end="url(#lineage-arrow)"/>`;
 }).join('');
 $('lineage-graph').innerHTML=`<svg class="lineage-edges" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" aria-hidden="true"><defs><marker id="lineage-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#87919b"/></marker><marker id="lineage-active-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#426d39"/></marker></defs><g class="lineage-links">${edges}</g></svg>`+[...new Set(candidates.map(c=>c.round))].map(r=>`<div class="graph-round" style="left:${24+r*270}px">${r?'Generation '+r:'Baseline'}</div>`).join('')+candidates.map(c=>{
  const p=positions.get(c.id),hasErrors=candidateHasErrors(c);
  const status=[hasErrors?'Errors':'',c.killed_generation==null?'':'Eliminated gen '+c.killed_generation].filter(Boolean).join(' · ');
  return `<button class="graph-node ${c.killed_generation==null?'':'eliminated'}${hasErrors?' has-errors':''}" data-graph-candidate="${esc(c.id)}" aria-pressed="false" style="left:${p.x}px;top:${p.y}px"><span class="graph-node-title">${esc(c.id)}<small>${status}</small></span><span class="graph-node-parent">Parent: ${esc(c.parent||'none · baseline')}</span><span class="graph-node-score">Validation ${pct(c.evaluations.validation.score)}</span></button>`;
 }).join('');
 document.querySelectorAll('[data-graph-candidate]').forEach(button=>button.addEventListener('click',()=>selectLineageCandidate(button.dataset.graphCandidate)));
 selectLineageCandidate(best.id);
}
function selectLineageCandidate(id) {
 selectedLineageCandidate=id;
 const candidate=candidates.find(c=>c.id===id), chain=[];
 let current=candidate;
 while(current&&!chain.includes(current.id)){chain.unshift(current.id);current=candidates.find(c=>c.id===current.parent);}
 document.querySelectorAll('[data-graph-candidate]').forEach(button=>{
  const selected=button.dataset.graphCandidate===id; button.setAttribute('aria-pressed',String(selected));button.classList.toggle('ancestor',!selected&&chain.includes(button.dataset.graphCandidate));
 });
 document.querySelectorAll('.lineage-links [data-child]').forEach(edge=>{
  const active=chain.includes(edge.dataset.child)&&chain.includes(edge.dataset.parent);edge.classList.toggle('ancestry-edge',active);edge.setAttribute('marker-end',active?'url(#lineage-active-arrow)':'url(#lineage-arrow)');
 });
 $('lineage-selection-title').textContent=id+' · '+selection(candidate);
 $('lineage-selection-metadata').innerHTML=`<dt>Parent</dt><dd>${esc(candidate.parent||'None · baseline')}</dd><dt>Generation</dt><dd>${candidate.round}</dd><dt>Validation</dt><dd>${pct(candidate.evaluations.validation.score)}</dd><dt>Children</dt><dd>${candidates.filter(c=>c.parent===id).map(c=>esc(c.id)).join(', ')||'None recorded'}</dd>`;
 $('node-description').textContent=candidate.description||'Not recorded';
 $('lineage-path').textContent='Ancestry: '+chain.join(' → ');
}
function revealRunDetails(id,ticket){
 requestAnimationFrame(()=>{
  if(ticket!==navigationTicket||activeRecord?.run.id!==id)return;
  $('run-details').scrollIntoView({block:'start',behavior:'instant'});
 });
}
async function navigate(){
 const ticket=++navigationTicket;cancelRun();
 const status=$('route-status');status.hidden=true;
 $('benchmark').setAttribute('aria-busy','false');
 if(location.hash.startsWith('#run=')){const legacy=new URLSearchParams(location.hash.slice(1)),route=initialData.routes[legacy.get('run')];if(route)history.replaceState(null,'',`#${encodeURIComponent(route[0])}/${route[1]}/${encodeURIComponent(legacy.get('run'))}${legacy.get('view')==='trace'?'/trace':''}`);}
 const [benchmark,requestedSub,runId,view]=(location.hash.slice(1)||'overview').split('/').map(decodeURIComponent);
 const overview=benchmark==='overview'||!Object.hasOwn(initialData.benchmarks,benchmark);
 $('overview').hidden=!overview;$('benchmark').hidden=true;
 document.querySelectorAll('[data-page]').forEach(a=>{if(a.dataset.page===(overview?'overview':benchmark))a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});
 if(overview)return;
 status.hidden=false;loadingMessage(status,'Loading benchmark results…');$('benchmark').setAttribute('aria-busy','true');
 try{
  const summaries=await dataStore.get(initialData.benchmarks[benchmark]);
  if(ticket!==navigationTicket)return;
  registerSummaries(summaries);activeBenchmark=benchmark;
  const aliased=summaries.find(r=>r.subbenchmark.id===requestedSub||r.subbenchmark.aliases?.includes(requestedSub));
  activeSub=aliased?.subbenchmark.id||requestedSub;renderBenchmark();
  status.hidden=true;$('benchmark').hidden=false;$('benchmark').setAttribute('aria-busy','false');
  const run=currentRuns().find(r=>r.run.id===runId);
  if(run){$('model-filter').value=model(run);renderRuns(null);await showRun(runId,view);revealRunDetails(runId,ticket);}
 }catch(error){
  if(ticket!==navigationTicket)return;
  $('benchmark').setAttribute('aria-busy','false');loadingMessage(status,'Unable to load benchmark results.',navigate);
  console.error('Benchmark loading failed',error);
 }
}
$('benchmark-nav').innerHTML='<a href="#overview" data-page="overview">Overview</a>'+Object.keys(initialData.benchmarks).sort().map(id=>`<a href="#${encodeURIComponent(id)}" data-page="${esc(id)}">${esc(name(id))}</a>`).join('');
$('empty').hidden=Object.keys(initialData.benchmarks).length>0;
$('baseline-zoom').onchange=renderBaselineChart;
$('report-split').onchange=()=>{if(activeRecord)$('run-score-note').textContent=runScoreNote(activeRecord);$('report-note').textContent=scoreSplit()==='validation'?'Validation: selection-set performance':'Test: held-out performance';renderOverview();if(!$('benchmark').hidden)renderBenchmark();};
$('model-filter').onchange=()=>renderRuns();
const tabs=[...document.querySelectorAll('[data-tab]')];tabs.forEach(b=>{b.onclick=()=>openTab(b.dataset.tab);b.onkeydown=e=>{const available=tabs.filter(tab=>!tab.hidden),i=available.indexOf(b),next=e.key==='ArrowRight'?(i+1)%available.length:e.key==='ArrowLeft'?(i+available.length-1)%available.length:e.key==='Home'?0:e.key==='End'?available.length-1:null;if(next!==null){e.preventDefault();openTab(available[next].dataset.tab,true);}};});
$('lineage-best').onclick=()=>selectLineageCandidate(best.id);
$('lineage-evaluations').onclick=()=>{openTab('candidates');const b=[...document.querySelectorAll('[data-candidate]')].find(b=>b.dataset.candidate===selectedLineageCandidate);if(b.getAttribute('aria-expanded')!=='true')b.click();b.scrollIntoView({block:'center'});b.focus({preventScroll:true});};
new ResizeObserver(sizeDetails).observe(document.querySelector('.runsection'));
window.addEventListener('hashchange',navigate);$('report-split').onchange();navigate();

function analysisButton(id,label=id){return `<button class="analysis-link" data-analysis-candidate="${esc(id)}">${esc(label)}</button>`;}
function bindAnalysis(container,split){
 container.querySelectorAll('[data-analysis-candidate]').forEach(el=>{
  const activate=()=>openAnalysisCandidate(el.dataset.analysisCandidate,el.dataset.analysisSplit||split,el.dataset.analysisTask);
  el.onclick=activate;
  if(el.tagName.toLowerCase()==='g')el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();activate();}};
 });
}
function openAnalysisCandidate(id,split,taskId){
 openTab('candidates');
 const toggle=[...document.querySelectorAll('[data-candidate]')].find(el=>el.dataset.candidate===id);
 if(!toggle)return;
 if(toggle.getAttribute('aria-expanded')!=='true')toggle.click();
 renderCandidateTasks(id,split);
 const matches=[...$('task-content-'+id).querySelectorAll('[data-task-id]')].filter(row=>row.dataset.taskId===taskId);
 matches.forEach(row=>row.classList.add('analysis-task-highlight'));
 const target=matches[0]||toggle;
 target.setAttribute('tabindex','0');target.scrollIntoView({block:'center'});target.focus({preventScroll:true});
}
function renderGenerationProgress(){
 const container=$('generation-summary');
 if(!activeRecord.optimization){container.innerHTML='';return;}
 const rows=dashboardAnalysis.generations(candidates),available=rows.filter(r=>r.best!==null);
 const validation=candidates.filter(c=>typeof c.evaluations.validation?.score==='number'),tests=candidates.filter(c=>typeof c.evaluations.test?.score==='number');
 const maxRound=Math.max(1,...rows.map(r=>r.round)),lo=Math.min(0,...validation.map(c=>c.evaluations.validation.score),...tests.map(c=>c.evaluations.test.score)),hi=Math.max(1,...validation.map(c=>c.evaluations.validation.score),...tests.map(c=>c.evaluations.test.score));
 const x=r=>58+r/maxRound*650,y=s=>225-(s-lo)/(hi-lo)*190;
 const positions=new Map();
 for(const round of rows.map(r=>r.round)){
  const members=candidates.filter(c=>c.round===round).sort((a,b)=>a.id.localeCompare(b.id)),step=members.length>1?Math.min(8,30/(members.length-1)):0,spread=step*(members.length-1);
  const start=Math.max(58,Math.min(x(round)-spread/2,708-spread));
  members.forEach((candidate,index)=>positions.set(candidate.id,start+index*step));
 }
 let path='';available.forEach((r,i)=>{path+=i?` H${x(r.round)} V${y(r.best)}`:`M${x(r.round)},${y(r.best)}`;});
 const testPath=tests.sort((a,b)=>a.round-b.round||positions.get(a.id)-positions.get(b.id)).map(c=>`${positions.get(c.id)},${y(c.evaluations.test.score)}`).join(' ');
 const candidatePoints=validation.map(c=>{const label=`${c.id}: validation ${pct(c.evaluations.validation.score)}`;return `<g role="button" tabindex="0" data-analysis-candidate="${esc(c.id)}" aria-label="${esc(label)}" class="analysis-point history-candidate"><title>${esc(label)}</title><circle cx="${positions.get(c.id)}" cy="${y(c.evaluations.validation.score)}" r="4"/></g>`;}).join('');
 const testPoints=tests.map(c=>{const evaluation=c.evaluations.test,means=dashboardAnalysis.comparableAttemptMeans(evaluation.tasks||[]),range=means?.length>1?{min:Math.min(...means),max:Math.max(...means),n:means.length}:null,coverage=evaluation.tasks?.length?`${evaluation.tasks.filter(scored).length}/${evaluation.tasks.length} scored trials`:evaluation.observed_trials!=null?`${evaluation.observed_trials}/${evaluation.expected_trials??'?'} recorded trials`:'trial coverage not recorded',label=`${c.id}: test ${pct(evaluation.score)}; ${coverage}${range?`; ${range.n} complete comparable attempts, range ${pct(range.min)}–${pct(range.max)}`:''}`,cx=positions.get(c.id),cy=y(evaluation.score);return `<g role="button" tabindex="0" data-analysis-candidate="${esc(c.id)}" data-analysis-split="test" aria-label="${esc(label)}" class="analysis-point history-test"><title>${esc(label)}</title>${range?`<line x1="${cx}" x2="${cx}" y1="${y(range.max)}" y2="${y(range.min)}"/><line x1="${cx-4}" x2="${cx+4}" y1="${y(range.max)}" y2="${y(range.max)}"/><line x1="${cx-4}" x2="${cx+4}" y1="${y(range.min)}" y2="${y(range.min)}"/>`:''}<rect x="${cx-4.5}" y="${cy-4.5}" width="9" height="9" transform="rotate(45 ${cx} ${cy})"/></g>`;}).join('');
 $('history-chart').setAttribute('viewBox','0 0 760 280');
 $('history-chart').innerHTML=`${[0,.25,.5,.75,1].map(t=>{const v=lo+t*(hi-lo);return `<line x1="58" x2="708" y1="${y(v)}" y2="${y(v)}" class="analysis-grid"/><text x="50" y="${y(v)+4}" text-anchor="end">${(v*100).toFixed(0)}%</text>`;}).join('')}${tests.length>1?`<polyline points="${testPath}" class="history-test-path"/>`:''}<path d="${path}" class="history-best-path"/>${candidatePoints}${available.map(r=>`<circle cx="${x(r.round)}" cy="${y(r.best)}" r="${r.gain>0?6:3}" class="history-best-point"/>`).join('')}${testPoints}${rows.map(r=>`<text x="${x(r.round)}" y="246" text-anchor="middle">${r.round}</text>`).join('')}<text x="380" y="274" text-anchor="middle">Generation</text>`;
 $('history-legend').innerHTML=`<span><i class="history-key candidate-key"></i>Candidate validation</span><span><i class="history-key best-key"></i>Best validation so far</span>${tests.length?'<span><i class="history-key test-key"></i>Submitted test eval</span>':''}`;
 container.innerHTML=`<p class="chartcaption">Faint points show every recorded candidate validation score; horizontal offsets only separate candidates in the same generation. The step line shows the best validation score observed so far. ${tests.length?`Diamonds show ${tests.length} submitted test evaluation${tests.length===1?'':'s'}${tests.length>1?'; the dashed line only connects their recorded sequence':''}. Test ranges appear only when complete attempts cover identical tasks.`:'No test evaluation was submitted for these candidates.'} Flat segments show no observed improvement, not a convergence decision. Generation gaps are preserved.</p><div class="table-scroll"><table><thead><tr><th>Generation</th><th>Scored / candidates</th><th>Generation best</th><th>Best so far</th><th>Gain</th></tr></thead><tbody>${rows.map(r=>`<tr><td>${r.round}</td><td>${r.evaluated} / ${r.count}</td><td>${r.leader?analysisButton(r.leader)+ ' · '+pct(r.score):'Not recorded'}</td><td>${pct(r.best)}</td><td>${r.gain===null?'—':signedPoints(r.gain)}${r.gain>0?`<div class="generation-gain" style="width:${Math.max(2,r.gain/Math.max(...rows.map(row=>row.gain||0))*100)}px"></div>`:''}</td></tr>`).join('')}</tbody></table></div>`;
 bindAnalysis($('history-chart'),'validation');
 bindAnalysis(container,'validation');
}
function renderEfficiency(){
 const split=scoreSplit(),rows=candidates.map(c=>dashboardAnalysis.efficiency(c,split)),points=rows.filter(r=>r.score!==null&&r.median!==null);
 $('efficiency-title').textContent=`${split==='test'?'Test':'Validation'} score versus evaluation duration`;
 $('efficiency-note').textContent=`${points.length} of ${rows.length} candidates plotted. ${rows.length-points.length} omitted because a score or trial timing is unavailable. Duration is median seconds per trial, not total run time.`;
 const svg=$('efficiency-chart');svg.toggleAttribute('hidden',!points.length);
 const maxX=Math.max(1,...points.map(p=>p.median))*1.08,minY=Math.min(0,...points.map(p=>p.score)),maxY=Math.max(1,...points.map(p=>p.score));
 const x=v=>65+v/maxX*650,y=v=>260-(v-minY)/(maxY-minY)*225;
 const info=p=>`${p.id}: score ${pct(p.score)}; median ${seconds(p.median)}; ${p.scored}/${p.recorded} scored, ${p.timed}/${p.recorded} timed trials; ${p.errors} errors.`;
 svg.innerHTML=`${[0,.25,.5,.75,1].map(t=>`<line class="analysis-grid" x1="65" x2="715" y1="${y(minY+t*(maxY-minY))}" y2="${y(minY+t*(maxY-minY))}"/><text x="55" y="${y(minY+t*(maxY-minY))+4}" text-anchor="end">${((minY+t*(maxY-minY))*100).toFixed(0)}%</text><text x="${x(t*maxX)}" y="281" text-anchor="middle">${(t*maxX).toFixed(0)}</text>`).join('')}<text x="390" y="310" text-anchor="middle">Median trial duration (seconds)</text>${points.map(p=>{const baseline=p.id===baselineId,winner=p.id===activeRecord.optimization?.winner;return `<g role="button" tabindex="0" data-analysis-candidate="${esc(p.id)}" aria-label="${esc(info(p))}" class="analysis-point"><title>${esc(info(p))}</title>${baseline?`<rect x="${x(p.median)-6}" y="${y(p.score)-6}" width="12" height="12" fill="#6d7786"/>`:`<circle cx="${x(p.median)}" cy="${y(p.score)}" r="${winner?7:5}" fill="${winner?'#167b67':'#497bb2'}"/>`}<text x="${x(p.median)+9}" y="${y(p.score)-9}">${esc(p.id)}</text></g>`;}).join('')}`;
 $('efficiency-inspector').textContent='Square: baseline. Circles: candidates. Hover or focus a point for trial coverage.';
 svg.querySelectorAll('[data-analysis-candidate]').forEach(el=>{const inspect=()=>{$('efficiency-inspector').textContent=info(rows.find(r=>r.id===el.dataset.analysisCandidate));};el.onmouseenter=inspect;el.onfocus=inspect;});
 $('efficiency-values').innerHTML=`<table><thead><tr><th>Candidate</th><th>Score</th><th>Median duration</th><th>Scored / recorded</th><th>Timed / recorded</th><th>Errors</th></tr></thead><tbody>${rows.map(r=>`<tr><td>${analysisButton(r.id)}</td><td>${pct(r.score)}</td><td>${seconds(r.median)}</td><td>${r.scored} / ${r.recorded}</td><td>${r.timed} / ${r.recorded}</td><td>${r.errors}</td></tr>`).join('')}</tbody></table>`;
 bindAnalysis($('efficiency'),split);
}
function resetHeatmap(){
 $('heatmap-split').value=scoreSplit();
 $('heatmap-branch').innerHTML='<option value="all">All candidates</option>'+candidates.map(c=>`<option value="${esc(c.id)}">${esc(c.id)}</option>`).join('');
 for(const id of ['heatmap-split','heatmap-branch','heatmap-filter','heatmap-order'])$(id).onchange=renderHeatmap;
 renderHeatmap();
}
function renderHeatmap(){
 const split=$('heatmap-split').value,end=$('heatmap-branch').value,shown=end==='all'?candidates:dashboardAnalysis.ancestry(candidates,end);
 const data=dashboardAnalysis.heatmap(shown,split,activeRecord.subbenchmark.task_ids[split]||[]),filter=$('heatmap-filter').value,order=$('heatmap-order').value;
 const rows=data.rows.filter(r=>filter==='all'||r[filter]);
 rows.sort((a,b)=>{if(order==='id')return a.id.localeCompare(b.id);const key=order==='spread'?'spread':'mean';return a[key]===null?(b[key]===null?a.id.localeCompare(b.id):1):b[key]===null?-1:(order==='spread'?b[key]-a[key]:a[key]-b[key])||a.id.localeCompare(b.id);});
 const hasTrials=shown.some(c=>c.evaluations[split]?.tasks?.length);
 $('heatmap-note').textContent=hasTrials?`${rows.length} of ${data.rows.length} tasks · ${shown.length} candidates. Regressions compare with a parent only when both have scored evidence in this view.`:'No task-level trials recorded for this split and candidate selection.';
 $('heatmap-grid').innerHTML=!hasTrials?'':!rows.length?'<p>No tasks match this filter.</p>':`<table class="task-heatmap"><thead><tr><th>Task ID</th>${shown.map(c=>`<th>${esc(c.id)}<small>Generation ${c.round}</small></th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr><th title="${esc(row.id)}">${esc(row.id)}</th>${shown.map(c=>{const cell=data.cells.get(c.id).get(row.id),reward=cell?.reward??null,label=reward===null?(cell?.state==='errored'?'×':'—'):reward.toFixed(2)+(cell.mixed?'*':'');const detail=`${row.id}, ${c.id}: ${reward===null?'no scored reward':'mean reward '+reward.toFixed(4)}; ${cell?.scored||0}/${cell?.total||0} scored trials, ${cell?.errors||0} errors`;return `<td><button class="heatmap-cell ${reward===null?'hm-missing':reward===0?'hm-zero':reward>=1?'hm-full':'hm-partial'}" data-analysis-candidate="${esc(c.id)}" data-analysis-task="${esc(row.id)}" title="${esc(detail)}" aria-label="${esc(detail)}">${label}</button></td>`;}).join('')}</tr>`).join('')}</tbody></table>`;
 bindAnalysis($('heatmap-grid'),split);
}
