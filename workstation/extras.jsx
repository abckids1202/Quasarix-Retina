import React,{useState} from 'react';
export function CaseDetail({item,run}) {
 const [reveal,R]=useState(false),[zoom,Z]=useState(false),[input,I]=useState(false);
 return <div className="detail"><div>{item.sha256&&<><button className="imagebutton" onClick={()=>Z(true)}><img src={'/api/runs/'+run+'/image/'+item.case_id} alt="Selected fundus image"/></button><button className="secondary" onClick={()=>I(!input)}>{input?'Show original':'Show model input'}</button>{input&&<img src={'/api/runs/'+run+'/input/'+item.case_id} alt="Resized RGB model input"/>}</>}</div><div><h3>{item.case_id}</h3><p>Score {item.score?.toFixed(4)??'N/A'} · {item.prediction==null?'Not scored':item.prediction?'Grades 2–4':'Grades 0–1'}</p><button className="secondary" onClick={()=>R(!reveal)}>{reveal?'Hide reference':'Reveal reference'}</button>{reveal&&<p>Reference grade {item.grade??'not supplied'} · {item.source}</p>}<p>Raw score is not calibrated confidence.</p>{item.score!=null&&<p>Distance to threshold: {Math.abs(item.score-0.5).toFixed(4)}{Math.abs(item.score-0.5)<0.05?' · Near threshold (heuristic)':''}</p>}</div>{zoom&&<div className="modal" role="dialog" aria-label="Image preview" onClick={()=>Z(false)}><button onClick={()=>Z(false)}>Close preview</button><img src={'/api/runs/'+run+'/image/'+item.case_id} alt="Enlarged fundus image"/></div>}</div>
}
export function EvidenceExtras({m,id}){
 return <><div className="panel"><h2>ROC curve</h2>{m.roc?.length?<svg viewBox="0 0 320 190" className="roc" role="img" aria-label="ROC curve, false positive rate against true positive rate"><path d="M35 10 V155 H305" fill="none" stroke="#52637a"/><path d="M35 155 L305 10" stroke="#a6b5bf" strokeDasharray="4 4"/><polyline points={m.roc.map(([x,y])=>[35+x*270,155-y*145].join(',')).join(' ')} fill="none" stroke="#087e85" strokeWidth="3"/><text x="110" y="180" fontSize="12">False positive rate</text><text x="40" y="14" fontSize="11">True positive rate</text></svg>:<p>ROC requires both reference classes.</p>}<p>Uncertainty: {m.interval_unit}</p>{m.intervals&&Object.entries(m.intervals).map(([k,v])=><div className="line" key={k}>{k}<span>{v?v.map(x=>(x*100).toFixed(1)+'%').join(' – '):'N/A'}</span></div>)}</div><DistributionPlots m={m}/>{id&&<div className="panel"><h2>Export evidence</h2>{['json','csv','html','metrics','manifest'].map(f=><a className="button secondary" key={f} href={'/api/runs/'+id+'/export?format='+f}>{f.toUpperCase()}</a>)}</div>}</>
}
export function DistributionPlots({m}){
 const max=Math.max(1,...(m.score_histogram||[1]));
 return <div className="panel"><h2>Score distribution</h2><p>Scored labeled images in ten score bins.</p>
 <svg viewBox="0 0 320 150" className="roc" role="img" aria-label="Score histogram">{(m.score_histogram||[]).map((n,i)=><rect key={i} x={20+i*29} y={120-n/max*100} width="23" height={n/max*100} fill="#087e85"><title>{i/10}–{(i+1)/10}: {n}</title></rect>)}<text x="20" y="140">0</text><text x="292" y="140">1</text></svg>
 <h3>Precision–recall</h3>{m.pr?.length?<svg viewBox="0 0 320 190" className="roc" role="img" aria-label="Precision recall curve"><path d="M35 10 V155 H305" fill="none" stroke="#52637a"/><polyline points={m.pr.map(([x,y])=>[35+x*270,155-y*145].join(',')).join(' ')} fill="none" stroke="#087e85" strokeWidth="3"/><text x="130" y="180" fontSize="12">Recall</text><text x="40" y="14" fontSize="11">Precision</text></svg>:<p>Requires both classes.</p>}
 <h3>Score reliability</h3><p>Brier score {m.brier==null?'N/A':m.brier.toFixed(4)}. Raw scores are uncalibrated.</p>
 {(m.reliability||[]).map((b,i)=><div className="line" key={i}>Mean {b.mean_score.toFixed(2)} · observed {(100*b.positive_fraction).toFixed(1)}% <span>n={b.n}</span></div>)}</div>
}

export function LocalPreview({file}) {
 const [url,U]=useState(null);
 React.useEffect(()=>{if(!file){U(null);return}const u=URL.createObjectURL(file);U(u);return()=>URL.revokeObjectURL(u)},[file]);
 return url?<div className="detail"><img src={url} alt="Local image preview"/><p>Preview before validation</p></div>:null
}
export function IllustrationPicker({onSelect}) {
 const [items,I]=useState([]),[error,E]=useState('');
 React.useEffect(()=>{fetch('/api/illustrations').then(r=>r.json()).then(I).catch(()=>E('Illustrations unavailable'))},[]);
 async function pick(item){
  try{const r=await fetch('/api/illustrations/'+item.id+'/image');if(!r.ok)throw Error();const b=await r.blob();onSelect(new File([b],item.id+'.png',{type:'image/png'}))}
  catch{E('Could not open illustration')}
 }
 return <div className="panel"><h2>Open illustrations</h2><p>Permission-cleared examples for inference demonstrations. Numerical reference grades are unavailable.</p>
 <div className="gallery">{items.map(item=><section key={item.id}><button className="imagebutton" onClick={()=>pick(item)}><img src={'/api/illustrations/'+item.id+'/image'} alt={item.reference_description}/><span>{item.id}</span></button><small>{item.attribution} · <a href={item.license_url}>{item.license}</a> · <a href={item.source_url}>Source</a></small><small>{item.changes}</small></section>)}</div>{error&&<p role="alert">{error}</p>}</div>
}
export function DevelopmentEvidence() {
 const [report,R]=useState(null);
 React.useEffect(()=>{fetch('/api/development-evidence').then(r=>r.json()).then(R).catch(()=>R({status:'unavailable'}))},[]);
 if(!report)return <p>Loading evidence…</p>;
 if(report.status!=='complete')return <div className="panel">Development evidence is not available.</div>;
 const m=report.metrics;
 const pct=v=>v==null?'N/A':(100*v).toFixed(2)+'%';
 return <><div className="eyebrow">REUSED DEVELOPMENT</div><h1>Development evidence</h1><p>{report.scope}</p>
 <div className="cards">{[['Accuracy',m.accuracy],['Sensitivity',m.sensitivity],['Specificity',m.specificity],['ROC-AUC',m.roc_auc],['Balanced accuracy',m.balanced_accuracy]].map(([k,v])=><section key={k}><small>{k}</small><h2>{k==='ROC-AUC'?(v==null?'N/A':v.toFixed(4)):pct(v)}</h2></section>)}</div>
 <div className="panel"><h2>Confusion matrix</h2><p>{m.labeled_scored} scored labeled images · threshold {report.threshold}</p>
 <div className="matrix"><b>Reference</b><b>0–1</b><b>2–4</b>{m.confusion.map((r,i)=><React.Fragment key={i}><b>{i?'2–4':'0–1'}</b>{r.map((n,j)=><b className="cell" key={j}>{n}</b>)}</React.Fragment>)}</div>
 <p>Grade 2 misses and grade 1 false positives are included in the breakdown below.</p></div>
 <EvidenceExtras m={m}/><div className="panel"><h2>Errors by grade and source</h2>
 {Object.entries(m.by_grade).map(([g,v])=><div className="line" key={g}>Grade {g}<span>{v.errors} / {v.n} errors</span></div>)}
 {Object.entries(m.source_grade||{}).map(([s,gs])=><section key={s}><h3>{s}</h3>{Object.entries(gs).map(([g,v])=><div className="line" key={g}>Grade {g}<span>{v.errors} / {v.n} errors</span></div>)}</section>)}</div></>
}
