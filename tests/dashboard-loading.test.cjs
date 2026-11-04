// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const template = fs.readFileSync(require.resolve('../experiments/dashboard/index.html'), 'utf8');
const startup = template.slice(template.lastIndexOf('<script>') + 8, template.lastIndexOf('</script>'));

test('report performance defaults to test while keeping validation available', () => {
 const selector=template.match(/<select id="report-split">([\s\S]*?)<\/select>/)[1];
 assert.match(selector, /<option value="test" selected>Test<\/option>/);
 assert.match(selector, /<option value="validation">Validation<\/option>/);
});

function boot(script) {
 const nodes = {
  'dashboard-content': {hidden:true,setAttribute(key,value){this[key]=value;}},
  'dashboard-loading': {hidden:false},
  'benchmark-nav': {hidden:false},
 };
 const frames = [], tasks = [], errors = [];
 const context = {location:{protocol:'https:'},document:{getElementById:id=>nodes[id]},requestAnimationFrame:fn=>frames.push(fn),setTimeout:fn=>tasks.push(fn),console:{error:(...args)=>errors.push(args)}};
 vm.runInNewContext(startup.replace('__SCRIPT__',script),context);
 return {nodes,frames,tasks,errors,context};
}

test('loading state precedes the manifest and respects reduced motion', () => {
 assert.ok(template.indexOf('id="dashboard-loading"') < template.indexOf('id="dashboard-manifest"'));
 assert.match(template, /id="dashboard-content" hidden aria-busy="true"/);
 assert.match(template, /role="status" aria-live="polite"/);
 const css = fs.readFileSync(require.resolve('../experiments/dashboard/styles.css'),'utf8');
 assert.match(css,/prefers-reduced-motion:reduce/);
});

test('the complete dashboard bundle parses inside the startup boundary', () => {
 const bundle = ['data.js','analysis.js','usage.js','dashboard.js'].map(name=>fs.readFileSync(require.resolve('../experiments/dashboard/'+name),'utf8')).join('\n');
 assert.doesNotThrow(()=>new vm.Script(startup.replace('__SCRIPT__',()=>bundle)));
});

test('initialization yields for paint and reveals content only on success', () => {
 const app = boot('globalThis.rendered = true;');
 assert.equal(app.context.rendered,undefined);
 assert.equal(app.nodes['dashboard-loading'].hidden,false);
 app.frames.shift()();
 assert.equal(app.context.rendered,undefined);
 app.tasks.shift()();
 assert.equal(app.context.rendered,true);
 assert.equal(app.nodes['dashboard-content'].hidden,false);
 assert.equal(app.nodes['dashboard-content']['aria-busy'],'false');
 assert.equal(app.nodes['dashboard-loading'].hidden,true);
});

test('initialization errors replace the spinner with a useful message', () => {
 const app = boot('throw new Error("Invalid results");');
 app.frames.shift()();
 app.tasks.shift()();
 assert.equal(app.nodes['dashboard-content'].hidden,true);
 assert.equal(app.nodes['dashboard-content']['aria-busy'],'false');
 assert.equal(app.nodes['dashboard-loading'].hidden,false);
 assert.match(app.nodes['dashboard-loading'].textContent,/Unable to load.*reload/);
 assert.equal(app.nodes['benchmark-nav'].hidden,true);
 assert.equal(app.errors.length,1);
});
