/* Pure local evaluation functions. No network, storage or model execution. */
(function(root){
 'use strict';
 const ratio=(a,b)=>b?a/b:null;
 function csv(text){
  if(new TextEncoder().encode(text).length>2097152)throw Error('CSV exceeds 2 MiB');
  text=text.replace(/^\uFEFF/,'');
  const lines=[];let row=[],field='',quoted=false,closed=false;
  function finishField(){row.push(field);field='';closed=false}
  function finishRow(){finishField();if(row.length!==1||row[0]!=='')lines.push(row);row=[]}
  for(let i=0;i<text.length;i++){
   const c=text[i];
   if(quoted){
    if(c==='"'){if(text[i+1]==='"'){field+='"';i++}else{quoted=false;closed=true}}
    else field+=c;
   }else if(c==='"'){
    if(field||closed)throw Error('Malformed CSV quoting');quoted=true;
   }else if(c===',')finishField();
   else if(c==='\n'||c==='\r'){if(c==='\r'&&text[i+1]==='\n')i++;finishRow()}
   else{if(closed)throw Error('Malformed CSV quoting');field+=c}
  }
  if(quoted)throw Error('Unclosed CSV quote');
  if(field||closed||row.length)finishRow();
  const header=lines.shift()||[], allowed=['id','grade','score','score2','group','split','source','sha256','pixel_sha256'];
  if(new Set(header).size!==header.length||!['id','grade','score'].every(k=>header.includes(k))||header.some(k=>!allowed.includes(k)))throw Error('Invalid CSV columns');
  if(lines.length>10000)throw Error('Too many rows');
  const ids=new Set();
  return lines.map(values=>{
   if(values.length!==header.length)throw Error('Malformed CSV row');
   const r=Object.fromEntries(header.map((k,i)=>[k,values[i].trim()]));
   if(!r.id||r.id.length>128||ids.has(r.id))throw Error('Missing, long or duplicate id');
   ids.add(r.id);
   if(!['','0','1','2','3','4'].includes(r.grade))throw Error('Invalid grade');
   const out={id:r.id,grade:r.grade===''?null:Number(r.grade)};
   for(const k of ['score','score2']){
    const s=r[k]||'';
    if(s&&!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(s))throw Error('Invalid score');
    const n=s?Number(s):null;
    if(n!==null&&(!Number.isFinite(n)||n<0||n>1))throw Error('Score must be within 0–1');
    out[k]=n;
   }
   for(const k of ['group','split','source']){out[k]=r[k]||'';if(out[k].length>128)throw Error('Metadata too long')}
   for(const k of ['sha256','pixel_sha256']){out[k]=(r[k]||'').toLowerCase();if(out[k]&&!/^[0-9a-f]{64}$/.test(out[k]))throw Error('Invalid declared SHA-256')}
   return out;
  });
 }
 function calculate(rows,t=.5,key='score'){
  if(!Number.isFinite(t)||t<0||t>1||!['score','score2'].includes(key))throw Error('Invalid threshold or score column');
  const cm=[[0,0],[0,0]], grades={},sources={},sourceGrades=Object.create(null),histogram=Array(10).fill(0),bins={},pairs=[];
  for(const r of rows){
   if(r.grade===null||r[key]===null)continue;
   const y=Number(r.grade>=2),s=r[key],p=Number(s>=t),bin=Math.min(Math.floor(s*10),9);
   cm[y][p]++;pairs.push([y,s]);histogram[bin]++;
   (bins[bin]??=[]).push([y,s]);
   for(const [table,k] of [[grades,String(r.grade)],[sources,r.source||'unspecified']]){
    if(!Object.hasOwn(table,k))Object.defineProperty(table,k,{value:{n:0,errors:0},enumerable:true,writable:true});
    table[k].n++;table[k].errors+=Number(y!==p);
   }
   const source=r.source||'unspecified';
   if(!Object.hasOwn(sourceGrades,source))sourceGrades[source]=Object.create(null);
   const cell=sourceGrades[source][r.grade]??={n:0,errors:0};cell.n++;cell.errors+=Number(y!==p);
  }
  const [[tn,fp],[fn,tp]]=cm,n=pairs.length,pos=tp+fn,neg=tn+fp;
  const sensitivity=ratio(tp,pos),specificity=ratio(tn,neg);
  let roc=[],pr=[],roc_auc=null,average_precision=null;
  if(pos&&neg){
   const buckets=new Map();for(const [y,s] of pairs){if(!buckets.has(s))buckets.set(s,[0,0]);buckets.get(s)[y]++}
   let a=0,b=0,auc=0,ap=0;roc=[[0,0]];pr=[[0,1]];
   for(const s of [...buckets.keys()].sort((a,b)=>b-a)){
    const [dn,dp]=buckets.get(s);auc+=dn*(a+dp/2);a+=dp;b+=dn;
    ap+=dp/pos*a/(a+b);roc.push([b/neg,a/pos]);pr.push([a/pos,a/(a+b)]);
   }
   roc_auc=auc/(pos*neg);average_precision=ap;
  }
  return {submitted:rows.length,scored:rows.filter(r=>r[key]!==null).length,labeled:rows.filter(r=>r.grade!==null).length,
   scored_labeled:n,excluded:rows.length-n,
   missing_grade:rows.filter(r=>r.grade===null).length,missing_score:rows.filter(r=>r[key]===null).length,
   coverage:ratio(n,rows.length),threshold:t,confusion:cm,accuracy:ratio(tp+tn,n),
   sensitivity,specificity,balanced_accuracy:sensitivity===null||specificity===null?null:(sensitivity+specificity)/2,
   precision:ratio(tp,tp+fp),f1:ratio(2*tp,2*tp+fp+fn),roc_auc,average_precision,
   brier:n?pairs.reduce((a,[y,s])=>a+(s-y)**2,0)/n:null,by_grade:grades,by_source:sources,by_source_grade:sourceGrades,histogram,
   ece_10_bin:n?Object.values(bins).reduce((a,v)=>a+v.length/n*Math.abs(v.reduce((z,x)=>z+x[1],0)/v.length-v.reduce((z,x)=>z+x[0],0)/v.length),0):null,
   reliability:Object.entries(bins).map(([k,v])=>({bin:Number(k),n:v.length,
    mean_score:v.reduce((a,x)=>a+x[1],0)/v.length,positive_fraction:v.reduce((a,x)=>a+x[0],0)/v.length})),roc,pr};
 }
 function integrity(rows){
  const groups=new Map();for(const r of rows)if(r.group&&r.split){if(!groups.has(r.group))groups.set(r.group,new Set());groups.get(r.group).add(r.split)}
  function hashAudit(key){
   const buckets=new Map();let count=0;
   for(const r of rows)if(r[key]){count++;if(!buckets.has(r[key]))buckets.set(r[key],[]);buckets.get(r[key]).push(r)}
   const repeated=[...buckets.values()].filter(v=>v.length>1);
   const distinct=(v,f)=>new Set(v.map(f).filter(x=>x!==null&&x!=='')).size;
   return {status:count?'available':'unavailable',rows_with_hash:count,repeated_groups:repeated.length,
    rows_in_repeated_groups:repeated.reduce((a,v)=>a+v.length,0),
    groups_crossing_splits:repeated.filter(v=>distinct(v,r=>r.split)>1).length,
    groups_conflicting_grades:repeated.filter(v=>distinct(v,r=>r.grade)>1).length,
    groups_conflicting_binary_labels:repeated.filter(v=>distinct(v,r=>r.grade===null?null:Number(r.grade>=2))>1).length};
  }
  return {rows:rows.length,missing_grade:rows.filter(r=>r.grade===null).length,
   missing_score:rows.filter(r=>r.score===null).length,groups_crossing_splits:[...groups.values()].filter(s=>s.size>1).length,
   rows_without_group:rows.filter(r=>!r.group).length,rows_without_split:rows.filter(r=>!r.split).length,
   declared_hashes:{sha256:hashAudit('sha256'),pixel_sha256:hashAudit('pixel_sha256')},
   duplicate_ids:0,scope:'Declared metadata only; hashes are not computed or verified from images. Similarity and patient identity are not checked.'};
 }
 function interval(rows,t=.5,seed=42,paired=false,draws=500){
  const groups=new Map();
  for(const r of rows){
   if(r.grade===null||r.score===null||(paired&&r.score2===null))continue;
   if(!r.group)return {status:'unavailable',reason:'Incomplete group identifiers'};
   if(!groups.has(r.group))groups.set(r.group,Array(8).fill(0));
   const g=groups.get(r.group),y=Number(r.grade>=2);g[2*y+Number(r.score>=t)]++;
   if(paired)g[4+2*y+Number(r.score2>=t)]++;
  }
  if(groups.size<2)return {status:'unavailable',reason:'Fewer than two groups'};
  const blocks=[...groups.keys()].sort().map(k=>groups.get(k));
  const values={accuracy:[],sensitivity:[],specificity:[],balanced_accuracy:[]};
  const rates=([tn,fp,fn,tp])=>{
   const sensitivity=ratio(tp,tp+fn),specificity=ratio(tn,tn+fp);
   return {accuracy:ratio(tp+tn,tn+fp+fn+tp),sensitivity,specificity,
    balanced_accuracy:sensitivity===null||specificity===null?null:(sensitivity+specificity)/2};
  };
  let state=seed>>>0;
  for(let i=0;i<draws;i++){
   const totals=Array(8).fill(0);
   for(let j=0;j<blocks.length;j++){
    state=(Math.imul(1664525,state)+1013904223)>>>0;
    const g=blocks[Math.floor(state*blocks.length/4294967296)];
    for(let k=0;k<(paired?8:4);k++)totals[k]+=g[k];
   }
   const a=rates(totals.slice(0,4)),b=paired?rates(totals.slice(4)):null;
   for(const k of Object.keys(values)){
    const v=paired?(a[k]===null||b[k]===null?null:b[k]-a[k]):a[k];
    if(v!==null)values[k].push(v);
   }
  }
  const quantile=(vs,p)=>{const i=(vs.length-1)*p,lo=Math.floor(i);return vs[lo]+(vs[Math.min(lo+1,vs.length-1)]-vs[lo])*(i-lo)};
  const intervals={};
  for(const [k,vs] of Object.entries(values)){
   vs.sort((a,b)=>a-b);intervals[k]={interval:vs.length?[quantile(vs,.025),quantile(vs,.975)]:null,valid_draws:vs.length};
  }
  return {status:'complete',metric:paired?'accuracy_difference_model2_minus_model1':'accuracy',
   interval:intervals.accuracy.interval,metric_intervals:intervals,draws,seed,groups:blocks.length,unit:'declared group'};
 }
 function evaluate(text,t=.5){
  const rows=csv(text),result={metrics:calculate(rows,t),integrity:integrity(rows),accuracy_interval:interval(rows,t),
   subgroup_intervals:subgroupIntervals(rows,t)};
  if(rows.some(r=>r.score2!==null)){
   if(rows.some(r=>r.grade!==null&&(r.score===null||r.score2===null)))throw Error('Comparison requires both scores on every labeled row');
   result.model2=calculate(rows,t,'score2');result.paired_accuracy_interval=interval(rows,t,42,true);
   result.paired_differences=Object.fromEntries(['accuracy','balanced_accuracy','sensitivity','specificity','f1','roc_auc','average_precision','brier']
    .map(k=>[k,result.model2[k]===null||result.metrics[k]===null?null:result.model2[k]-result.metrics[k]]));
  }
  return result;
 }
 function subgroupIntervals(rows,t=.5){
  const usable=rows.filter(r=>r.grade!==null&&r.score!==null),sources=[...new Set(usable.map(r=>r.source||'unspecified'))].sort();
  if(sources.length>10)return {status:'unavailable',reason:'More than 10 sources; use a smaller declared cohort'};
  const groups=[];
  function add(kind,value,sub){if(sub.length)groups.push({kind,value,n:sub.length,interval:interval(sub,t,42,false,200)})}
  for(let g=0;g<5;g++)add('grade',String(g),usable.filter(r=>r.grade===g));
  for(const s of sources)add('source',s,usable.filter(r=>(r.source||'unspecified')===s));
  return {status:'complete',groups};
 }
 const api={csv,calculate,integrity,interval,evaluate};root.QuasarixLab=api;if(typeof module!=='undefined'&&module.exports)module.exports=api;
})(typeof self!=='undefined'?self:globalThis);
