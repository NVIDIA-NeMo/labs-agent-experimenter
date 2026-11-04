// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
function createDashboardData(fetchJSON = fetch) {
 const cache = new Map();
 return {
  get(path) {
   if(!cache.has(path)) {
    const pending = Promise.resolve().then(()=>fetchJSON(`./${path}`)).then(response=>{
     if(!response.ok)throw new Error(`HTTP ${response.status}`);
     return response.json();
    }).catch(error=>{cache.delete(path);throw error;});
    cache.set(path,pending);
   }
   return cache.get(path);
  },
 };
}
if(typeof module !== 'undefined')module.exports = {createDashboardData};
