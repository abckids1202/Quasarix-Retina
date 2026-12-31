'use strict';
const el=id=>document.getElementById(id);
let worker=null,timeout=null,result=null,generation=0;
function stop(){
 if(worker)worker.terminate();worker=null;clearTimeout(timeout);
 el('cancel').disabled=true;el('run').disabled=false;
}
function reset(){
 generation++;stop();result=null;el('results').hidden=true;
 el('lab-charts').replaceChildren();
 el('integrity-result').textContent='Evaluate a CSV to see checks.';
}
function format(v){return v===null?'N/A':(100*v).toFixed(2)+'%'}
function table(title,head,rows){
 const section=document.createElement('section'),h=document.createElement('h3'),wrap=document.createElement('div'),t=document.createElement('table');
 h.textContent=title;wrap.className='table-scroll';
 const th=document.createElement('thead'),tr=document.createElement('tr');
 for(const v of head){const c=document.createElement('th');c.scope='col';c.textContent=v;tr.append(c)}th.append(tr);t.append(th);
 const body=document.createElement('tbody');
 for(const row of rows){const r=document.createElement('tr');for(const v of row){const c=document.createElement('td');c.textContent=v;r.append(c)}body.append(r)}t.append(body);wrap.append(t);section.append(h,wrap);return section;
}
function plot(title,description,points,xLabel,yLabel){
 const section=document.createElement('section'),h=document.createElement('h3'),p=document.createElement('p');
 h.textContent=title;p.textContent=description;section.className='lab-plot';section.append(h,p);
 if(!points.length){const empty=document.createElement('p');empty.textContent='Unavailable for this cohort.';section.append(empty);return section}
 const ns='http://www.w3.org/2000/svg';
 function svgEl(tag,attrs,text){const n=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n}
 const svg=svgEl('svg',{viewBox:'0 0 300 235',role:'img','aria-label':title+'; '+xLabel+' by '+yLabel});
 const x=v=>42+220*v,y=v=>184-160*v;
 for(const v of [0,.25,.5,.75,1]){
  svg.append(svgEl('line',{x1:x(v),y1:24,x2:x(v),y2:184,class:'plot-grid'}),svgEl('line',{x1:42,y1:y(v),x2:262,y2:y(v),class:'plot-grid'}));
  if(v===0||v===.5||v===1){svg.append(svgEl('text',{x:x(v),y:199,'text-anchor':'middle'},String(v)),svgEl('text',{x:35,y:y(v)+4,'text-anchor':'end'},String(v)))}
 }
 const path=points.map(([a,b],i)=>(i?'L':'M')+x(a).toFixed(2)+' '+y(b).toFixed(2)).join(' ');
 svg.append(svgEl('path',{d:path,class:'plot-line'}));
 for(const [a,b] of points)if(points.length<=10)svg.append(svgEl('circle',{cx:x(a),cy:y(b),r:3,class:'plot-dot'}));
 svg.append(svgEl('text',{x:152,y:222,'text-anchor':'middle'},xLabel),svgEl('text',{x:42,y:14},yLabel));section.append(svg);return section;
}
function integrityView(a){
 const target=el('integrity-result');
 target.replaceChildren(table('Metadata checks',['Check','Count'],[
  ['Rows',a.rows],['Missing grades',a.missing_grade],['Missing scores',a.missing_score],
  ['Rows without group',a.rows_without_group],['Rows without split',a.rows_without_split],['Groups crossing splits',a.groups_crossing_splits]]));
 for(const [key,v] of Object.entries(a.declared_hashes)){
  const section=table(key+' · '+v.status,['Check','Count'],[['Rows with hash',v.rows_with_hash],['Repeated hash groups',v.repeated_groups],
   ['Rows in repeated groups',v.rows_in_repeated_groups],['Groups crossing splits',v.groups_crossing_splits],
   ['Grade disagreements',v.groups_conflicting_grades],['Binary disagreements',v.groups_conflicting_binary_labels]]);target.append(section);
 }
 const note=document.createElement('p');note.textContent=a.scope+' Repeated hashes require source review; no labels are changed.';target.append(note);
}
function show(report){
 result=report;const m=report.metrics;
 el('metrics').replaceChildren(...[['Accuracy',format(m.accuracy)],['Sensitivity',format(m.sensitivity)],
  ['Specificity',format(m.specificity)],['ROC-AUC',m.roc_auc===null?'N/A':m.roc_auc.toFixed(4)]].map(([k,v])=>{
   const d=document.createElement('div'),label=document.createElement('span'),value=document.createElement('strong');
   d.className='metric';label.textContent=k;value.textContent=v;d.append(label,value);return d;
  }));
 const summary=document.createElement('p');
 summary.textContent=m.submitted+' submitted · '+m.scored+' scored · '+m.labeled+' labeled · '+m.scored_labeled+' in metrics · '+m.excluded+' excluded';
 const [[tn,fp],[fn,tp]]=m.confusion;
 el('summary').replaceChildren(summary,table('Confusion matrix',['Reference','Predicted 0–1','Predicted 2–4'],
  [['Grades 0–1',tn,fp],['Grades 2–4',fn,tp]]),
  table('Additional metrics',['Metric','Value'],[['Balanced accuracy',format(m.balanced_accuracy)],['Precision',format(m.precision)],
   ['F1',format(m.f1)],['Average precision',m.average_precision??'N/A'],['Brier score',m.brier??'N/A'],['ECE (10 equal-width bins)',m.ece_10_bin??'N/A']]),
  table('Errors by reference grade',['Grade','Scored + labeled','Errors'],Object.entries(m.by_grade).map(([k,v])=>[k,v.n,v.errors])),
  table('Errors by source',['Source','Scored + labeled','Errors'],Object.entries(m.by_source).map(([k,v])=>[k,v.n,v.errors])));
 el('summary').append(table('Errors by source and grade',['Source','Grade','Scored + labeled','Errors'],
  Object.entries(m.by_source_grade).flatMap(([source,grades])=>Object.entries(grades).map(([grade,v])=>[source,grade,v.n,v.errors]))));
 el('lab-charts').replaceChildren(
  plot('ROC curve','True positive rate versus false positive rate.',m.roc,'False positive rate','True positive rate'),
  plot('Precision–recall curve','Average precision uses the stepwise ranking definition.',m.pr,'Recall','Precision'),
  plot('Score reliability','Equal-width bins; raw scores may be uncalibrated.',m.reliability.map(v=>[v.mean_score,v.positive_fraction]),'Mean score','Positive fraction'));
 if(report.model2)el('summary').append(table('Aligned model comparison',['Metric','Model 1','Model 2','Difference'],
  Object.entries(report.paired_differences).map(([k,d])=>[k,m[k]??'N/A',report.model2[k]??'N/A',d??'N/A'])));
 if(report.subgroup_intervals.status==='complete'){
  el('summary').append(table('Subgroup accuracy · 95% group bootstrap',['Type','Subgroup','Rows','Interval'],
   report.subgroup_intervals.groups.map(g=>[g.kind,g.value,g.n,g.interval.status==='complete'?
    g.interval.interval.map(format).join(' – '):g.interval.reason])));
 }else{const note=document.createElement('p');note.textContent=report.subgroup_intervals.reason;el('summary').append(note)}
 const interval=document.createElement('p');interval.textContent='Accuracy interval: '+JSON.stringify(report.accuracy_interval);
 el('summary').append(interval);
 if(report.paired_accuracy_interval){const p=document.createElement('p');p.textContent='Paired accuracy difference interval: '+JSON.stringify(report.paired_accuracy_interval);el('summary').append(p)}
 integrityView(report.integrity);
 el('results').hidden=false;el('status').textContent='Local evaluation complete.';
}
el('file').addEventListener('change',()=>{reset();el('status').textContent=el('file').files.length?'File selected.':'No file selected.'});
el('threshold').addEventListener('change',()=>{reset();el('status').textContent='Threshold changed. Evaluate again.'});
for(const id of ['role','model','model-hash'])el(id).addEventListener('change',()=>{reset();el('status').textContent='Report settings changed. Evaluate again.'});
el('cancel').onclick=()=>{reset();el('status').textContent='Evaluation cancelled.'};
el('run').onclick=async()=>{
 reset();const current=generation,file=el('file').files[0],t=Number(el('threshold').value);
 if(!file||file.size>2097152||!el('threshold').value||!Number.isFinite(t)||t<0||t>1){
  el('status').textContent='Select a CSV up to 2 MiB and a threshold from 0 to 1.';return;
 }
 el('run').disabled=true;el('cancel').disabled=false;el('status').textContent='Evaluating locally…';
 try{
  const bytes=await file.arrayBuffer();
  if(current!==generation)return;
  worker=new Worker('lab-worker.js');
  worker.onmessage=e=>{stop();if(e.data.ok)show(e.data.report);else el('status').textContent=e.data.error};
  worker.onerror=()=>{stop();el('status').textContent='Local evaluation failed.'};
  timeout=setTimeout(()=>{stop();el('status').textContent='Evaluation timed out.'},30000);
  worker.postMessage({bytes,threshold:t,role:el('role').value,model:el('model').value.trim(),modelHash:el('model-hash').value.trim().toLowerCase()},[bytes]);
 }catch(e){stop();el('status').textContent='Unable to read the selected file.'}
};
function download(type){
 if(!result)return;
 const json=JSON.stringify(result,null,2);
 const escape=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
 const m=result.metrics,[[tn,fp],[fn,tp]]=m.confusion;
 const html='<!doctype html><html lang="en"><meta charset="utf-8"><title>Quasarix report</title><h1>Quasarix Benchmark Lab</h1><p>Research only. User-supplied evidence is unverified.</p>'+
  '<h2>Evaluation summary</h2><p>Model: '+escape(result.model)+' · Role: '+escape(result.role)+' · Threshold: '+result.threshold+'</p><p>'+m.submitted+' submitted, '+m.scored_labeled+' scored and labeled, '+m.excluded+' excluded.</p>'+
  '<p>Accuracy '+format(m.accuracy)+' · Sensitivity '+format(m.sensitivity)+' · Specificity '+format(m.specificity)+'</p>'+
  '<h2>Confusion matrix</h2><table border="1"><tr><th>Reference</th><th>Predicted 0–1</th><th>Predicted 2–4</th></tr>'+
  '<tr><th>Grades 0–1</th><td>'+tn+'</td><td>'+fp+'</td></tr><tr><th>Grades 2–4</th><td>'+fn+'</td><td>'+tp+'</td></tr></table>'+
  '<h2>Reproducibility receipt and aggregate detail</h2><pre>'+escape(json)+'</pre></html>';
 const url=URL.createObjectURL(new Blob([type==='json'?json:html],{type:type==='json'?'application/json':'text/html'}));
 const a=document.createElement('a');a.href=url;a.download='quasarix-benchmark.'+type;document.body.append(a);a.click();a.remove();
 setTimeout(()=>URL.revokeObjectURL(url),1000);
}
el('json').onclick=()=>download('json');el('html').onclick=()=>download('html');
