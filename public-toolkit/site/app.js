'use strict';
const $=s=>document.querySelector(s);
const mobileNavigation=$('.mobile-navigation');
if(mobileNavigation){
 const summary=mobileNavigation.querySelector('summary');
 mobileNavigation.addEventListener('click',event=>{
  if(event.target.closest('a'))mobileNavigation.open=false;
 });
 document.addEventListener('click',event=>{
  if(!mobileNavigation.contains(event.target))mobileNavigation.open=false;
 });
 mobileNavigation.addEventListener('keydown',event=>{
  if(event.key==='Escape'&&mobileNavigation.open){
   mobileNavigation.open=false;
   summary.focus();
  }
 });
}
const node=(tag,content,cls)=>{const e=document.createElement(tag);if(content!==undefined)e.textContent=content;if(cls)e.className=cls;return e};
const fmt=n=>Number(n).toLocaleString('en-US');
const pct=n=>n==null?'N/A':(100*n).toFixed(2)+'%';
const safeRate=(a,b)=>b?a/b:null;
let evidence,selected=2;
let guideStep=0,guideCase='normal';
const labels=['True negative','False positive','False negative','True positive'];
const descriptions=['Reference group 0–1 and predicted group 0–1.','Reference group 0–1 but predicted group 2–4.','Reference group 2–4 but predicted group 0–1.','Reference group 2–4 and predicted group 2–4.'];
function check(data){
 if(data.schema!==1||data.role!=='reused_development'||data.test_evaluated!==false||data.frozen_threshold!==.5||data.model!=='D6-B1'||data.counts.development!==6616||data.thresholds.length!==21||data.illustrations.length!==4)throw Error('Invalid evidence schema');
 let prior=-1;
 for(const p of data.thresholds){
  if(p.threshold<=prior||p.confusion.flat().some(n=>!Number.isSafeInteger(n)||n<0)||p.confusion.flat().reduce((a,b)=>a+b,0)!==6616||p.grades.reduce((a,b)=>a+b.n,0)!==6616||p.grades.reduce((a,b)=>a+b.errors,0)!==p.confusion[0][1]+p.confusion[1][0])throw Error('Invalid counts');
  prior=p.threshold;
 }
 const a=data.thresholds.find(p=>p.threshold===.5);if(JSON.stringify(a.confusion)!=='[[4784,204],[347,1281]]')throw Error('Baseline mismatch');
}
function renderThreshold(){
 const t=Number($('#threshold').value)/100,p=evidence.thresholds.find(x=>x.threshold===t);if(!p)return;
 $('#threshold-value').value=t.toFixed(2);
 const [tn,fp,fn,tp]=p.confusion.flat();
 const rates=[['Accuracy',safeRate(tn+tp,tn+fp+fn+tp)],['Sensitivity',safeRate(tp,tp+fn)],['Specificity',safeRate(tn,tn+fp)]];
 $('#rates').replaceChildren(...rates.map(([k,v])=>{const d=node('div');d.append(node('span',k),node('strong',pct(v)));return d}));
 const counts=[tn,fp,fn,tp];
 $('#matrix').replaceChildren(...counts.map((v,i)=>{const b=node('button',undefined,(i===1||i===2)?'error':'');b.type='button';b.setAttribute('aria-pressed',String(selected===i));b.append(node('span',labels[i]),node('strong',fmt(v)));b.onclick=()=>{selected=i;renderThreshold();$('#matrix').children[i].focus()};return b}));
 const detail=$('#cell-detail');detail.replaceChildren(node('strong',labels[selected]+' · '+fmt(counts[selected])+' images'),node('p',descriptions[selected]));
 const matching=p.grades.filter(g=>selected<2?g.grade<2:g.grade>=2).map(g=>'Grade '+g.grade+': '+fmt(selected===1||selected===2?g.errors:g.n-g.errors));
 detail.append(node('p',matching.join(' · '),'muted'));
 $('#grades').replaceChildren(...p.grades.map(g=>{const d=node('div',undefined,'grade'),row=node('div');row.append(node('strong','Grade '+g.grade),node('span',fmt(g.errors)+' / '+fmt(g.n)+' errors ('+pct(safeRate(g.errors,g.n))+')'));const m=node('meter');m.min=0;m.max=g.n;m.value=g.errors;m.setAttribute('aria-label','Grade '+g.grade+' binary errors');d.append(row,m);return d}));
}
function renderSample(){
 const r=evidence.illustrations.find(x=>x.id===$('#case-select').value);if(!r)return;
 $('#case-image').src='illustrations/'+r.file;$('#case-image').alt=r.reference_description;
 $('#case-name').textContent=r.reference_description;
 $('#case-score').textContent=r.onnx_score.toFixed(4);
 $('#case-group').textContent='Saved D6-B1 prediction: grade group '+(r.onnx_score>=.5?'2–4':'0–1')+' (threshold 0.50).';
 $('#case-credit').textContent=r.attribution+' · '+r.license+' · '+r.changes;
 $('#case-source').href=r.source_url;$('#case-license').href=r.license_url;
}
const svgNode=(tag,attrs={},text)=>{const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;return e};
function renderCurve(target,kind){
 const svg=svgNode('svg',{viewBox:'0 0 350 245',role:'img','aria-label':kind==='roc'?'ROC curve at 21 thresholds':'Precision recall curve at 21 thresholds'});
 const X=v=>48+v*280,Y=v=>18+(1-v)*180;
 for(const t of [0,.25,.5,.75,1]){
  svg.append(svgNode('line',{x1:48,x2:328,y1:Y(t),y2:Y(t),class:'curve-grid'}));
  svg.append(svgNode('text',{x:42,y:Y(t)+4,'text-anchor':'end',class:'curve-tick'},t.toFixed(2)));
  svg.append(svgNode('text',{x:X(t),y:215,'text-anchor':'middle',class:'curve-tick'},t.toFixed(2)));
 }
 if(kind==='roc')svg.append(svgNode('line',{x1:X(0),y1:Y(0),x2:X(1),y2:Y(1),class:'curve-guide'}));
 const pts=[...evidence.thresholds].reverse().map(p=>{const [tn,fp,fn,tp]=p.confusion.flat();return kind==='roc'?[safeRate(fp,fp+tn),safeRate(tp,tp+fn)]:[safeRate(tp,tp+fn),safeRate(tp,tp+fp)]}).filter(([x,y])=>x!=null&&y!=null);
 svg.append(svgNode('polyline',{points:pts.map(([x,y])=>X(x)+','+Y(y)).join(' '),class:'curve-line'}));
 for(const [x,y] of pts)svg.append(svgNode('circle',{cx:X(x),cy:Y(y),r:2.5,class:'curve-dot'}));
 svg.append(svgNode('text',{x:188,y:239,'text-anchor':'middle',class:'curve-axis'},kind==='roc'?'False positive rate':'Recall'));
 svg.append(svgNode('text',{x:12,y:108,transform:'rotate(-90 12 108)','text-anchor':'middle',class:'curve-axis'},kind==='roc'?'True positive rate':'Precision'));
 $(target).replaceChildren(svg);
}
function renderRecall(){
 const grades=evidence.thresholds.find(p=>p.threshold===.5).grades;
 $('#recall-grades').replaceChildren(...grades.map(g=>{
  const correct=g.n-g.errors,rate=safeRate(correct,g.n),d=node('div',undefined,'grade'),row=node('div');
  row.append(node('strong','Grade '+g.grade),node('span',pct(rate)+' · '+fmt(correct)+' / '+fmt(g.n)));
  const bar=node('meter');bar.min=0;bar.max=g.n||1;bar.value=correct;bar.setAttribute('aria-label','Grade '+g.grade+' binary recall');d.append(row,bar);return d;
 }));
}
function setGuide(step){
 guideStep=Math.max(0,Math.min(3,step));
 const content=$('#guide-content'),r=evidence.illustrations.find(x=>x.id===guideCase)||evidence.illustrations[0];
 content.replaceChildren();
 for(const b of document.querySelectorAll('[data-step]')){if(Number(b.dataset.step)===guideStep)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current')}
 if(guideStep===0){
  content.append(node('h3','Choose a published illustration'),node('p','These attributed examples have saved model outputs and source captions.'));
  const label=node('label','Illustration'),select=node('select');label.htmlFor='guide-select';select.id='guide-select';
  for(const item of evidence.illustrations){const o=node('option',item.reference_description);o.value=item.id;select.append(o)}
  select.value=r.id;select.onchange=()=>{guideCase=select.value};content.append(label,select);
 }else if(guideStep===1){
  content.append(node('h3','Inspect the saved output'));
  const img=node('img');img.src='illustrations/'+r.file;img.alt=r.reference_description;img.className='guide-image';
  content.append(img,node('p','Raw score '+r.onnx_score.toFixed(4)+' · predicted group '+(r.onnx_score>=.5?'2–4':'0–1')+' at threshold 0.50.'),
   node('p',r.reference_description+'. The caption is not a numeric reference grade, so this example cannot establish correctness.','muted'),
   node('p',r.attribution+' · '+r.license,'muted'));
 }else if(guideStep===2){
  const n=evidence.thresholds[10].confusion[1][0];
  content.append(node('h3','Investigate a missed positive'),node('p',fmt(n)+' reference-positive development images were predicted negative. Explore the aggregate error breakdown below.'),
   node('p','This aggregate cohort is separate from the selected illustration. Individual development images are not published.','muted'));
  const link=node('a','Open error explorer');link.href='#explorer';link.className='button';link.onclick=()=>{selected=2;$('#threshold').value=50;renderThreshold()};content.append(link);
 }else{
  content.append(node('h3','Export the evidence'),node('p','Download a readable report with the frozen model metrics, grade breakdown, provenance and limitations.'));
  const b=node('button','Download HTML report','button primary');b.type='button';b.onclick=downloadReport;content.append(b);
 }
 $('#guide-back').disabled=guideStep===0;$('#guide-next').hidden=guideStep===3;
}
function downloadReport(){
 const p=evidence.thresholds[10],[tn,fp,fn,tp]=p.confusion.flat();
 const doc=document.implementation.createHTMLDocument('Quasarix Retina evidence report');
 doc.documentElement.lang='en';
 const meta=doc.createElement('meta');meta.setAttribute('charset','utf-8');doc.head.prepend(meta);
 const add=(tag,value,parent=doc.body)=>{const el=doc.createElement(tag);el.textContent=value;parent.append(el);return el};
 add('h1','Quasarix Retina evidence report');
 add('p','Research only · Reused development · D6-B1 · threshold 0.50');
 add('h2','Evaluation summary');
 add('p',fmt(tn+fp+fn+tp)+' scored and labeled images. Accuracy '+pct(evidence.metrics.accuracy)+
  ', sensitivity '+pct(evidence.metrics.sensitivity)+', specificity '+pct(evidence.metrics.specificity)+', ROC-AUC '+evidence.metrics.roc_auc.toFixed(4)+'.');
 add('p','True negatives: '+fmt(tn)+' · False positives: '+fmt(fp)+' · False negatives: '+fmt(fn)+' · True positives: '+fmt(tp));
 add('h2','Reference-grade breakdown');
 for(const g of p.grades)add('p','Grade '+g.grade+': '+fmt(g.n-g.errors)+' / '+fmt(g.n)+' correct binary predictions.');
 add('h2','Limitations');
 for(const l of evidence.limitations)add('p',l);
 add('p','264 historical cross-source candidates and 25 binary disagreement pairs remain unresolved. These are not confirmed duplicates or patient matches.');
 add('h2','Evidence fingerprints');
 for(const [label,key] of [['Model','model_sha256'],['Manifest','manifest_sha256'],['Source report','source_report_sha256'],['Development predictions','prediction_file_sha256']])add('p',label+': '+evidence[key]);
 add('p','Generated from the public aggregate evidence snapshot. Use your browser’s Print command to print or save as PDF.');
 const blob=new Blob(['<!doctype html>\n'+doc.documentElement.outerHTML],{type:'text/html;charset=utf-8'});
 const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='quasarix-retina-evidence-report.html';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
async function start(){
 try{
 const res=await fetch('evidence.json',{cache:'no-cache'});if(!res.ok)throw Error('Unavailable');
 evidence=await res.json();check(evidence);
 const details=[['Accuracy',pct(evidence.metrics.accuracy)],['Sensitivity',pct(evidence.metrics.sensitivity)],['Specificity',pct(evidence.metrics.specificity)],['ROC-AUC',evidence.metrics.roc_auc.toFixed(4)]];
 $('#metrics').replaceChildren(...details.map(([k,v])=>{const d=node('div',undefined,'metric');d.append(node('span',k+' · development'),node('strong',v));return d}));
 $('#counts').replaceChildren(...[['Training image rows',evidence.counts.train],['Reused development',evidence.counts.development],['Reserved, not evaluated',evidence.counts.reserved]].map(([k,v])=>{const d=node('div');d.append(node('dt',k),node('dd',fmt(v)));return d}));
 $('#misses').textContent=fmt(evidence.thresholds[10].confusion[1][0]);$('#grade2').textContent=fmt(evidence.thresholds[10].grades[2].errors);
 $('#experiments').replaceChildren(...evidence.comparisons.map(r=>{const tr=node('tr',undefined,r.id==='D6'?'selected':'');const name=node('td',r.id+' · '+r.description);tr.append(name,node('td',pct(r.accuracy)),node('td',pct(r.sensitivity)),node('td',pct(r.specificity)),node('td',r.roc_auc.toFixed(4)));return tr}));
 $('#case-select').replaceChildren(...evidence.illustrations.map(r=>{const o=node('option',r.reference_description);o.value=r.id;return o}));
 $('#limits').replaceChildren(...evidence.limitations.map(s=>node('li',s)));
 $('#hashes').replaceChildren(...[['Source report',evidence.source_report_sha256],['Model',evidence.model_sha256],['Train/development manifest',evidence.manifest_sha256],['Development predictions',evidence.prediction_file_sha256]].flatMap(([k,v])=>[node('dt',k),node('dd',v)]));
 $('#threshold').addEventListener('input',renderThreshold);$('#reset').onclick=()=>{$('#threshold').value=50;renderThreshold()};
 $('#case-select').addEventListener('change',renderSample);renderThreshold();renderSample();
 renderCurve('#roc-plot','roc');renderCurve('#pr-plot','pr');renderRecall();
 for(const b of document.querySelectorAll('[data-step]'))b.onclick=()=>setGuide(Number(b.dataset.step));
 $('#guide-back').onclick=()=>setGuide(guideStep-1);$('#guide-next').onclick=()=>setGuide(guideStep+1);
 $('#download-report').onclick=downloadReport;setGuide(0);
 for(const id of ['guide','passport','explorer','illustrations','report'])$('#'+id).hidden=false;
 }catch(e){$('#failure').hidden=false;console.error('Evidence unavailable:',e.message)}
}
start();
