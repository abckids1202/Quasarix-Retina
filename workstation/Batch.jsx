import React,{useEffect,useState} from 'react';
import {api,Heading,Icon,ImageViewer,MetricsStrip,Matrix,pct,auc} from './ui.jsx';
import {Curve,GradeChart,SourceChart,Histogram} from './ResearchCharts.jsx';
import {ThresholdPanel,ClassHistogram} from './EvidencePanels.jsx';
import EvidencePassport from './EvidencePassport.jsx';

async function walk(entry,prefix=''){
 if(entry.isFile){return await new Promise((resolve,reject)=>entry.file(f=>{Object.defineProperty(f,'quasarixPath',{value:prefix+f.name});resolve([f])},reject))}
 if(!entry.isDirectory)return [];
 const reader=entry.createReader(), entries=[];
 while(true){const batch=await new Promise((resolve,reject)=>reader.readEntries(resolve,reject));if(!batch.length)break;entries.push(...batch)}
 return (await Promise.all(entries.map(e=>walk(e,prefix+entry.name+'/')))).flat();
}
function filePath(f){return f.webkitRelativePath||f.quasarixPath||f.name}
function seconds(v){if(v==null)return 'Estimating';if(v<60)return Math.ceil(v)+' s';return Math.floor(v/60)+'m '+Math.ceil(v%60)+'s'}
export default function Batch({single=false,job,setJob,onResults,onExplore,onReset,initialFile,onError}) {
 const [files,F]=useState(initialFile?[initialFile]:[]),[csv,C]=useState(''),[csvName,N]=useState(''),
 [grade,G]=useState(''),[role,R]=useState('demo'),[approved,A]=useState(false),[busy,B]=useState(false),[drag,D]=useState(false),[localUrl,U]=useState('');
 useEffect(()=>{if(!single||!files[0]){U('');return}const u=URL.createObjectURL(files[0]);U(u);return()=>URL.revokeObjectURL(u)},[single,files]);
 async function ingest(list){
   onError('');
   const labels=list.filter(f=>/\.csv$/i.test(f.name)), images=list.filter(f=>/\.(jpe?g|png)$/i.test(f.name));
   if(labels.length>1){onError('Select one reference CSV at a time.');return}
   if(labels.length){C(await labels[0].text());N(labels[0].name)}
   if(images.length)F(single?images.slice(0,1):images);
   A(false);
   const unsupported=list.filter(f=>!labels.includes(f)&&!images.includes(f));
   if(unsupported.length){const shown=unsupported.slice(0,3).map(f=>f.name).join(', '),more=unsupported.length>3?` and ${unsupported.length-3} more`:'';
     onError(`Rejected ${unsupported.length} unsupported file${unsupported.length===1?'':'s'}: ${shown}${more}. Choose JPEG or PNG images${single?'':' or one CSV'}.`)}
 }
 async function drop(e){e.preventDefault();D(false);try{
   const items=[...e.dataTransfer.items], entries=items.map(i=>i.webkitGetAsEntry?.()).filter(Boolean);
   const list=entries.length?(await Promise.all(entries.map(x=>walk(x)))).flat():[...e.dataTransfer.files];
   await ingest(list);
 }catch{onError('Could not read the dropped folder. Use the folder picker instead.')}}
 async function validate(){B(true);onError('');try{
   const d=new FormData();files.forEach(f=>d.append('files',f,filePath(f)));d.append('labels',csv);d.append('role',role);
   if(single)d.append('single_grade',grade);
   setJob(await api('validate',{method:'POST',body:d}));onError('');
 }catch(e){onError(e.message)}finally{B(false)}}
 async function start(){onError('');try{setJob(await api('runs/'+job.id+'/start',{method:'POST'}));onError('')}catch(e){onError(e.message)}}
 async function cancel(){onError('');try{await api('runs/'+job.id+'/cancel',{method:'POST'});onError('')}catch(e){onError(e.message)}}
 async function resume(){onError('');try{setJob(await api('runs/'+job.id+'/resume',{method:'POST'}));onError('')}catch(e){onError(e.message)}}
 const p=job?.preflight, prog=job?.progress, finished=job&&['complete','partial','cancelled','failed','interrupted'].includes(job.status);
 const canResume=finished&&job.status!=='complete'&&job.cases.some(c=>['eligible','failed'].includes(c.status));
 return <><Heading eyebrow={single?'Image inference':'Dataset evaluation'} title={single?'Image Studio':'Batch evaluation'}>{single?'Inspect a permission-cleared fundus image using the frozen D6 model.':'Import images and references, review the preflight, then run a reproducible evaluation.'}</Heading>
 {!single&&<div className="workflow-steps" aria-label="Evaluation workflow">{['Import','Preflight','Inference','Report'].map((s,i)=>{const current=!job?0:job.status==='validated'?1:finished?3:2;return <div key={s} className={i===current?'current':i<current?'done':''}><b>{i+1}</b><span>{s}</span></div>})}</div>}
 {!job?<div className="workflow-layout"><section className="surface"><div className="section-title"><h2>Import inputs</h2><span className="step">01 / 03</span></div>
 <div className={'dropzone '+(drag?'dragging':'')} onDragOver={e=>{e.preventDefault();D(true)}} onDragLeave={()=>D(false)} onDrop={drop}>
 <span className="drop-icon"><Icon name="upload" size={26}/></span><strong>{single?'Drop one image here':'Drop images, a folder or a CSV here'}</strong>
 <p>JPEG or PNG · 10 MiB per image · up to 300 images</p>
 <div className="actions"><label className="button secondary file-button">Select {single?'image':'images'}<input type="file" accept="image/jpeg,image/png" multiple={!single} onChange={e=>ingest([...e.target.files])}/></label>
 {!single&&<label className="button secondary file-button">Select folder<input type="file" webkitdirectory="" multiple onChange={e=>ingest([...e.target.files])}/></label>}</div></div>
 {!single&&<><label>Reference CSV <span className="muted">optional</span><input type="file" accept=".csv" onChange={async e=>{onError('');const f=e.target.files[0];C(f?await f.text():'');N(f?.name||'');A(false)}}/></label>
 <p className="hint">Required columns: image_path, reference_grade. Optional: source_id, patient_group. For the clearest exact match, use the full normalized relative path in image_path (for example <code>SelectedFolder/subfolder/case.jpg</code>). A filename-only fallback applies only when that basename is unique among both uploads and CSV rows; ambiguous basenames stay unlabeled. For individually selected files, use the exact filename (for example <code>case.jpg</code>).</p>{csvName&&<p className="subtle-tag">{csvName}</p>}</>}
 {single&&<label>Verified reference grade<select value={grade} onChange={e=>G(e.target.value)}><option value="">Not supplied</option>{[0,1,2,3,4].map(g=><option key={g} value={g}>Grade {g}</option>)}</select></label>}
 <label>Dataset role<select value={role} onChange={e=>{onError('');R(e.target.value);A(false)}}><option value="demo">Curated demo</option><option value="development">Reused development</option><option value="candidate_external">Candidate external · unverified</option></select></label>
 {files.length>0&&<div className="selection-summary"><strong>{files.length} image{files.length===1?'':'s'} selected</strong><span>{(files.reduce((n,f)=>n+f.size,0)/1024/1024).toFixed(1)} MiB</span></div>}
 {single&&localUrl&&<img className="local-preview" src={localUrl} alt="Selected image preview"/>}
 <label className="check-label"><input type="checkbox" checked={approved} onChange={e=>A(e.target.checked)}/>I have permission to use these de-identified images and confirm they are outside the locked test.</label>
 <button disabled={!files.length||!approved||busy} onClick={validate}>{busy?'Validating…':'Validate input'} <Icon name="arrow" size={17}/></button></section>
 <aside className="surface help-panel"><h2>Preflight checks</h2><p>Before inference, the workstation checks image readability, exact duplicates, label matches and known training/development hashes.</p><div className="rule"/><h3>Reference mapping</h3><p>Grades 0–1 map to the lower-severity class. Grades 2–4 map to moderate-or-worse.</p><p className="hint">Clinical gradability and independent provenance require separate review.</p></aside></div>:
 <section className="surface"><div className="section-title"><h2>{job.status==='validated'?'Preflight review':finished?'Run status':'Processing images'}</h2><span className="subtle-tag">{job.status}</span></div>
 {job.status==='validated'&&<><div className="stat-row">{[['Selected',p?.selected],['Eligible',p?.eligible],['Rejected',p?.rejected],['Unlabeled',p?.unlabeled],['Unmatched labels',job.unmatched_labels]].map(([k,v])=><div key={k}><small>{k}</small><strong>{v??0}</strong></div>)}</div>
 <h3>Reference-grade distribution</h3><div className="grade-bars">{[0,1,2,3,4].map(g=>{const n=p?.grade_counts?.[g]||0;return <div key={g}><span>Grade {g}</span><i><b style={{width:(n/Math.max(1,...Object.values(p?.grade_counts||{}))*100)+'%'}}/></i><strong>{n}</strong></div>})}</div>
 <p className="hint">{p?.known_lineage_matches||0} known train/development hash matches. Near-duplicate and patient independence remain unverified.</p>
 <h3>Image preview</h3><div className="preview-grid">{job.cases.filter(c=>c.sha256).slice(0,12).map(c=><div key={c.case_id}><img src={'/api/runs/'+job.id+'/image/'+c.case_id} alt="Preflight preview"/><small>{c.name} · {c.grade==null?'Unlabeled':'Grade '+c.grade}</small></div>)}</div>
 {job.cases.some(c=>c.status==='rejected')&&<details open><summary>Rejected inputs</summary>{job.cases.filter(c=>c.status==='rejected').map(c=><div className="line" key={c.case_id}>{c.case_id}<span>{c.reason}</span></div>)}</details>}
 <div className="actions"><button disabled={!p?.eligible} onClick={start}>Confirm and analyze <Icon name="arrow" size={16}/></button><button className="secondary" onClick={onReset}>Start over</button></div></>}
 {job.status==='running'&&<><progress value={prog?.processed||0} max={prog?.total||1}/><p role="status">{prog?.processed||0} / {prog?.total||0} processed · {prog?.images_per_second?.toFixed(1)??'—'} images/s · Remaining {seconds(prog?.remaining_seconds)}</p><button className="secondary" onClick={cancel}>Cancel run</button></>}
 {finished&&<><p>{job.metrics?.scored??0} scored · {job.cases.filter(c=>c.status==='failed').length} failed · {job.cases.filter(c=>c.status==='rejected').length} rejected</p>
 {job.error&&<p className="error">{job.error}</p>}{job.status==='cancelled'&&<p className="notice">Cancelled runs contain partial results.</p>}
 {job.status==='interrupted'&&<p className="notice">The local server stopped before this run finished. Saved scores are retained.</p>}
 {single&&job.cases[0]?.sha256&&<SingleResult job={job}/>}
 <div className="actions">{canResume&&<button onClick={resume}>Resume remaining images</button>}<button onClick={()=>onResults(job)}>View results</button>{!single&&<button className="secondary" onClick={()=>onExplore(job,{kind:'errors'})}>Explore errors</button>}<button className="secondary" onClick={onReset}>New run</button></div></>}
 </section>}</>
}
function SingleResult({job}){const c=job.cases[0];const [reveal,R]=useState(false);return <div className="single-result"><ImageViewer original={'/api/runs/'+job.id+'/image/'+c.case_id} input={'/api/runs/'+job.id+'/input/'+c.case_id}/><div><h3>Model output</h3><p>{c.prediction==null?'Not scored':c.prediction?'Moderate-or-worse · grades 2–4':'Lower severity · grades 0–1'}</p><p className="mono">Score {c.score?.toFixed(4)??'N/A'} · threshold 0.50</p><p>D6-B1 · raw score is uncalibrated</p><p className="hint">Input {c.width} × {c.height} · {c.quality_flags?.length?c.quality_flags.join(', '):'Technical checks passed'}. Clinical gradability was not assessed.</p>{c.score!=null&&<p className="hint">Distance to threshold {Math.abs(c.score-0.5).toFixed(4)}{Math.abs(c.score-0.5)<0.05?' · Near threshold (heuristic)':''}</p>}<button className="secondary" onClick={()=>R(!reveal)}>{reveal?'Hide reference':'Reveal reference'}</button>{reveal&&<p>Reference grade {c.grade??'not supplied'}</p>}</div></div>}
export function Results({job,onExplore,onBack}){
 const m=job?.metrics;
 if(!m)return <section className="surface"><h2>No completed evaluation</h2><p>Open a saved run from History.</p></section>;
 const labelCoverage=m.scored?m.labeled_scored/m.scored:null;
 return <><Heading eyebrow="Saved evaluation" title="Evaluation results">{job.model} · {job.role} · {job.status}</Heading>
 {job.status!=='complete'&&<div className="notice">This run is {job.status}. Metrics cover scored, labeled cases only.</div>}
 <EvidencePassport job={job} onInspect={()=>onExplore(job,{kind:'all'})} onMiss={()=>onExplore(job,{kind:'fn'})} exportUrl={'/api/runs/'+job.id+'/export?format=html'}/>
 <p className="hint">Scoring coverage: {m.scored} of {m.total} inputs scored ({pct(m.coverage)}). Label coverage: {m.labeled_scored} of {m.scored} scored inputs have reference grades ({pct(labelCoverage)}). Metrics use the labeled, scored inputs.</p>
 <div className="two-col"><section className="surface"><h2>Confusion matrix</h2><p>Select a cell to inspect its cases.</p><Matrix m={m} onCell={kind=>onExplore(job,{kind})}/></section>
 <section className="surface"><h2>Error priorities</h2>{[1,2].map(g=><button key={g} className="priority-row" onClick={()=>onExplore(job,{kind:g===2?'fn':'fp',grade:String(g)})}><span>Grade {g} {g===2?'misses':'false positives'}</span><strong>{m.by_grade?.[g]?.errors??0} / {m.by_grade?.[g]?.n??0}</strong><Icon name="arrow" size={16}/></button>)}<p className="hint">Counts use the original reference grade.</p></section></div>
 <div className="chart-grid"><GradeChart m={m} onGrade={grade=>onExplore(job,{kind:'all',grade})}/><SourceChart m={m} onSource={source=>onExplore(job,{kind:'all',source})}/></div>
 <div className="chart-grid"><Curve kind="roc" points={m.roc}/><Curve kind="pr" points={m.pr}/></div>
 <div className="chart-grid"><Histogram m={m}/><Curve kind="cal" points={(m.reliability||[]).map(b=>[b.mean_score,b.positive_fraction])}/></div>
 <div className="chart-grid"><ThresholdPanel runId={job.id}/><ClassHistogram runId={job.id}/></div>
 <section className="surface"><h2>Export evidence</h2><p className="hint">Brier score {m.brier==null?'N/A':m.brier.toFixed(4)} · {m.interval_unit}</p><div className="actions">{['csv','json','metrics','manifest','html'].map(f=><a className="button secondary" key={f} href={'/api/runs/'+job.id+'/export?format='+f}><Icon name="download" size={16}/>{f.toUpperCase()}</a>)}<button className="secondary" onClick={()=>window.print()}>Print results</button></div></section>
 <button className="text-button" onClick={onBack}>Back to history</button></>
}

