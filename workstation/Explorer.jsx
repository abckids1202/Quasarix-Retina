import React,{useEffect,useMemo,useState} from 'react';
import {api,Heading,Matrix,ImageViewer,Icon} from './ui.jsx';
export default function Explorer({context,preset,onResults,report}) {
 const dev=context?.type!=='run', job=context?.job;
 const [kind,K]=useState(preset?.kind||'fn'),[grade,G]=useState(preset?.grade??''),
 [source,S]=useState(''),[low,L]=useState(0),[high,H]=useState(1),[bounds,B]=useState([0,1]),
 [offset,O]=useState(0),[data,D]=useState(null),[selected,Q]=useState(null),[reveal,R]=useState(true),[err,E]=useState('');
 const limit=24;
 const params=new URLSearchParams({kind,low:String(bounds[0]),high:String(bounds[1])});
 if(grade!=='')params.set('grade',grade);if(source)params.set('source',source);
 function matches(r){const y=Number(r.grade>=2),p=r.prediction;return (
   r.status==='scored'&&r.grade!=null&&(grade===''||r.grade===Number(grade))&&(!source||r.source===source)&&r.score>=bounds[0]&&r.score<=bounds[1]&&
   (kind==='all'||kind==='errors'&&y!==p||kind==='fn'&&y===1&&p===0||kind==='fp'&&y===0&&p===1||kind==='cell'+y+p))}
 function exportLocal(){
   const quote=v=>{let s=String(v??'');if(/^[\s]*[=+\-@]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'};
   const rows=[['case_id','reference_grade','source','score','prediction','model','threshold'],
     ...job.cases.filter(matches).map(r=>[r.case_id,r.grade,r.source,r.score,r.prediction,job.model,job.threshold])];
   const url=URL.createObjectURL(new Blob([rows.map(r=>r.map(quote).join(',')).join('\r\n')],{type:'text/csv'}));
   const a=document.createElement('a');a.href=url;a.download='quasarix-filtered-'+job.id+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
 }
 useEffect(()=>{K(preset?.kind||'fn');G(preset?.grade??'');S(preset?.source||'');O(0);Q(null);L(0);H(1);B([0,1])},[context,preset]);
 useEffect(()=>{
   let alive=true;E('');
   const params=new URLSearchParams({kind,low:String(bounds[0]),high:String(bounds[1]),offset:String(offset),limit:String(limit)});
   if(grade!=='')params.set('grade',grade);if(source)params.set('source',source);
   if(dev){setDataLoading();api('development/cases?'+params).then(v=>{if(alive)accept(v)}).catch(e=>{if(alive){E(e.message);D(null)}})}
   else if(job){
     const rows=job.cases.filter(r=>r.status==='scored'&&r.grade!=null);
     const sources=[...new Set(rows.map(r=>r.source))].sort();
     const filtered=rows.filter(matches);
     accept({total:filtered.length,sources,cases:filtered.slice(offset,offset+limit)});
   } else {D(null);Q(null)}
   function setDataLoading(){D(null);Q(null)}
   function accept(v){D(v);Q(v.cases[0]||null)}
   return()=>{alive=false};
 },[dev,job,kind,grade,source,bounds,offset]);
 function change(fn,v){fn(v);O(0);Q(null)}
 const metric=dev?null:job?.metrics;
 const prefix=dev?'/api/development/cases/':'/api/runs/'+job?.id+'/';
 const image=selected?(dev?prefix+selected.case_id+'/image':prefix+'image/'+selected.case_id):null;
 const input=selected?(dev?image+'?view=input':prefix+'input/'+selected.case_id):null;
 const outcome=selected?(Number(selected.grade>=2)===selected.prediction?'Correct':selected.prediction?'False positive':'False negative'):'';
 const matrix=dev?report?.metrics:job?.metrics;
 function selectCell(k){K(k);G('');S('');L(0);H(1);B([0,1]);O(0)}
 function step(delta){const i=data?.cases.findIndex(c=>c.case_id===selected?.case_id);if(i==null||i<0)return;
   if(i+delta>=0&&i+delta<data.cases.length)Q(data.cases[i+delta]);
   else if(delta>0&&offset+limit<data.total)O(offset+limit);
   else if(delta<0&&offset>0)O(Math.max(0,offset-limit));
 }
 return <><Heading eyebrow={dev?'Reused development · D6-B1':'Saved evaluation · '+job?.model} title="Error explorer">Inspect individual predictions alongside their original reference grades.</Heading>
 {matrix&&<section className="surface explorer-matrix"><div><div className="eyebrow">Cohort navigation</div><h2>Prediction outcomes</h2><p className="hint">Select a cell to inspect matching cases. The matrix covers the full cohort.</p></div><Matrix m={matrix} allowPercent onCell={selectCell}/></section>}
 <div className="explorer-layout"><section className="surface explorer-list"><div className="section-title"><h2>Case filters</h2><Icon name="filter"/></div>
 <div className="quick-filters"><button className={kind==='fn'&&grade==='2'?'selected':''} onClick={()=>{K('fn');G('2');O(0)}}>Grade 2 misses</button><button className={kind==='fp'&&grade==='1'?'selected':''} onClick={()=>{K('fp');G('1');O(0)}}>Grade 1 false positives</button></div>
 <label>Error type<select value={kind} onChange={e=>change(K,e.target.value)}>{[['all','All scored cases'],['errors','All errors'],['fn','False negatives'],['fp','False positives'],['cell00','True negatives'],['cell01','False positives · cell'],['cell10','False negatives · cell'],['cell11','True positives']].map(([v,l])=><option key={v} value={v}>{l}</option>)}</select></label>
 <label>Reference grade<select value={grade} onChange={e=>change(G,e.target.value)}><option value="">All grades</option>{[0,1,2,3,4].map(g=><option key={g} value={g}>Grade {g}</option>)}</select></label>
 <label>Dataset source<select value={source} onChange={e=>change(S,e.target.value)}><option value="">All sources</option>{data?.sources?.map(s=><option key={s}>{s}</option>)}</select></label>
 <div className="score-range"><label>Min score<input type="number" min="0" max="1" step=".01" value={low} onChange={e=>L(e.target.value)}/></label><label>Max score<input type="number" min="0" max="1" step=".01" value={high} onChange={e=>H(e.target.value)}/></label></div>
 <button className="secondary full" onClick={()=>{let l=Number(low),h=Number(high);if(l>=0&&h<=1&&l<=h){B([l,h]);O(0);E('')}else E('Score range must be between 0 and 1.')}}>Apply score range</button>
 <div className="list-heading"><strong>{data?data.total.toLocaleString():'…'} cases</strong><button className="text-button" onClick={()=>{K('all');G('');S('');L(0);H(1);B([0,1]);O(0)}}>Reset filters</button></div>
 {data&&(dev?<a className="button secondary export-filter" href={'/api/development/cases/export?'+params}><Icon name="download" size={16}/>Export filtered CSV</a>:<button className="secondary export-filter" onClick={exportLocal}><Icon name="download" size={16}/>Export filtered CSV</button>)}
 {err&&<p role="alert" className="error">{err}</p>}
 <div className="case-list">{data?.cases.map(r=><button className={'case-row '+(selected?.case_id===r.case_id?'selected':'')} key={r.case_id} onClick={()=>{Q(r);R(true)}}><span><strong>Grade {r.grade}</strong><small>{r.source}</small></span><span className={'outcome '+(Number(r.grade>=2)===r.prediction?'ok':'bad')}>{Number(r.grade>=2)===r.prediction?'Correct':r.prediction?'FP':'FN'}</span></button>)}{data?.total===0&&<p>No cases match these filters.</p>}</div>
 <div className="pager"><button className="secondary" disabled={!offset} onClick={()=>O(Math.max(0,offset-limit))}>Previous</button><span>{data?.total?offset+1:0}–{Math.min(offset+limit,data?.total||0)}</span><button className="secondary" disabled={!data||offset+limit>=data.total} onClick={()=>O(offset+limit)}>Next</button></div></section>
 <section className="surface inspector"><div className="section-title"><h2>Case inspection</h2><span className="subtle-tag">{dev?'Development':'Saved run'}</span></div>
 {selected?<><ImageViewer original={image} input={input}/><div className="inspection-facts"><div><small>Reference grade</small><strong>Grade {selected.grade}</strong><span>{selected.source}</span></div><div><small>Model prediction</small><strong>{selected.prediction?'Grades 2–4':'Grades 0–1'}</strong><span className={'outcome '+(outcome==='Correct'?'ok':'bad')}>{outcome}</span></div><div><small>Raw score</small><strong className="mono">{selected.score.toFixed(4)}</strong><span>Threshold 0.5000</span></div></div>
 <p className="hint mono hash">Case {selected.case_id}</p><p className="hint">The reference is supplied by the dataset. The model predicts a binary class and does not assign an exact grade.</p>
 <div className="pager"><button className="secondary" onClick={()=>step(-1)}>Previous case</button><button className="secondary" onClick={()=>step(1)}>Next case</button></div></>:<p>{err?'Evidence unavailable.':'Select a case to inspect its image and reference.'}</p>}</section></div>
 {metric&&<button className="text-button" onClick={onResults}>Back to evaluation results</button>}</>
}


