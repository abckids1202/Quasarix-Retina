import React,{useEffect,useState} from 'react';
import {api,Heading,Icon,Orbit,MetricsStrip,Matrix,pct,auc} from './ui.jsx';
import {EvidenceExtras,IllustrationPicker} from './extras.jsx';
import {EvidenceCharts,ExperimentTable,TrainingHistory} from './ResearchCharts.jsx';
import {ThresholdPanel,ClassHistogram} from './EvidencePanels.jsx';
import EvidencePassport from './EvidencePassport.jsx';

export function Overview({report,health,history,go,openRun,explore}){
 const m=report?.metrics;
 return <><div className="hero"><div className="hero-copy"><div className="eyebrow">Local research workstation</div>
 <h1>Retinal intelligence,<br/>made inspectable.</h1><p>Evaluate retinal image predictions, inspect errors and trace results back to their evidence.</p></div><Orbit/></div>
 <div className="two-col overview-actions"><section className="surface action-card"><div className="eyebrow">Workflow</div><h2>Start an evaluation</h2><p>Analyze an image or review a labeled cohort.</p><div className="actions"><button onClick={()=>go('Single image')}><Icon name="image" size={17}/>Analyze image</button><button className="secondary" onClick={()=>go('Batch evaluation')}><Icon name="batch" size={17}/>Evaluate dataset</button></div></section>
 <section className="surface action-card"><div className="eyebrow">Active research model</div><h2>D6-B1 <span className="subtle-tag">EfficientNet-B0</span></h2><p>384 × 384 RGB · binary target · threshold 0.50</p><button className="text-button" onClick={()=>go('Model lab')}>Model details <Icon name="arrow" size={16}/></button></section></div>
 <section className="surface"><div className="section-title"><div><div className="eyebrow">Evidence snapshot</div><h2>Reused validation</h2></div><span className="subtle-tag">{m?.labeled_scored?.toLocaleString()??'—'} images</span></div>
 {m?<MetricsStrip m={m}/>:<p>Development evidence is loading or unavailable.</p>}
 <button className="text-button" onClick={()=>go('Development evidence')}>Review development evidence <Icon name="arrow" size={16}/></button></section>
 <div className="two-col"><section className="surface"><div className="section-title"><h2>Recent evaluations</h2><Icon name="history"/></div>
 {history.length?history.slice(0,4).map(r=><button className="history-row" key={r.id} onClick={()=>openRun(r.id)}><span>{new Date(r.created).toLocaleString()}<small>{r.role} · {r.status}</small></span><Icon name="right" size={17}/></button>):<p>No local runs yet. Your saved evaluations will appear here.</p>}
 <button className="text-button" onClick={()=>go('History')}>Run history <Icon name="arrow" size={16}/></button></section>
 <section className="surface"><div className="section-title"><h2>Explore model evidence</h2><Icon name="target"/></div><p>Inspect grade 2 misses, grade 1 false positives and source-specific errors in the reused development cohort.</p><button className="secondary" onClick={()=>explore({type:'development'},{kind:'fn',grade:'2'})}>Open error explorer <Icon name="arrow" size={16}/></button></section></div></>
}
export function Evidence({report,research,explore}){
 const m=report?.metrics;
 if(!m)return <p>Development evidence is loading or unavailable.</p>;
 return <><Heading eyebrow="D6-B1 · Reused development" title="Development evidence">A fixed, previously used cohort. These results cannot establish independent performance.</Heading>
 <EvidencePassport report={report} onInspect={()=>explore({type:'development'},{kind:'all'})} onMiss={()=>explore({type:'development'},{kind:'fn'})} exportUrl="/api/development/report?format=html"/>
 <div className="two-col"><section className="surface"><h2>Confusion matrix</h2><p>Select a cell to inspect matching images.</p><Matrix m={m} onCell={kind=>explore({type:'development'},{kind})}/></section>
 <section className="surface"><h2>Boundary errors</h2>
 {[1,2].map(g=><button className="priority-row" key={g} onClick={()=>explore({type:'development'},{kind:g===2?'fn':'fp',grade:String(g)})}><span>Grade {g} {g===2?'misses':'false positives'}</span><strong>{m.by_grade[g].errors} / {m.by_grade[g].n}</strong><Icon name="arrow" size={16}/></button>)}
 <p className="hint">Known-group bootstrap intervals do not account for unknown patient links or repeated model selection.</p></section></div>
 <section className="surface"><h2>Data audit and limitations</h2><p>Earlier review flagged 264 MMRDR development rows as heuristic matches to DDR training candidates, including 25 binary disagreements. These findings require human review. Labels remain unchanged.</p>
 <p>Checkpoint and manifest hashes were verified. The reserved test remains locked. Independent evaluation and clinical gradability assessment remain outstanding.</p>
 <details><summary>Evidence identifiers</summary><p className="mono hash">Model {report.model_sha256}</p><p className="mono hash">Manifest {report.manifest_sha256}</p></details></section>
 <section className="surface"><h2>Errors by source and grade</h2><div className="table-scroll"><table><thead><tr><th>Source</th>{[0,1,2,3,4].map(g=><th key={g}>Grade {g}</th>)}</tr></thead><tbody>
 {Object.entries(m.source_grade||{}).map(([s,gs])=><tr key={s}><th>{s}</th>{[0,1,2,3,4].map(g=><td key={g}>{gs[g]?<button className="table-link" onClick={()=>explore({type:'development'},{kind:'errors',grade:String(g),source:s})}>{gs[g].errors} / {gs[g].n}</button>:'—'}</td>)}</tr>)}</tbody></table></div><p className="hint">Cells show binary errors / reference-grade images.</p></section>
 <EvidenceCharts m={m} research={research} explore={filter=>explore({type:'development'},filter)}/>
 <div className="chart-grid"><ThresholdPanel/><ClassHistogram/></div>
 <section className="surface"><h2>Uncertainty intervals</h2><p className="hint">{m.interval_unit}</p>
 <div className="bar-list">{Object.entries(m.intervals||{}).map(([k,v])=><div className="line" key={k}><span>{k}</span><strong>{v?v.map(pct).join(' – '):'N/A'}</strong></div>)}</div></section></>
}
const historyRows=[
 ['D1–D4','Five-grade research','Earlier five-grade and data-intake trials used a different target. Results are documented in the project journey.','Different target'],
 ['D5/B0','Binary conversion','Earlier binary baseline. See the evaluation history for its original protocol.','Baseline'],
 ['D6/B1','EfficientNet-B0 · head-only selected','Selected for ranking and balance on reused development. Recorded metrics appear in the comparison registry.','Active'],
 ['D7','Weighted binary loss','Compared sensitivity and specificity after changing the loss.','Not promoted'],
 ['D8','Grade-boundary sampling','Examined boundary-aware sampling on reused development.','Not promoted'],
 ['D9b / D9c','DINOv2 frozen probes','Feature preprocessing and training budgets differ from the D6 baseline.','Not promoted'],
 ['D10','Global and local features','MIL pilot failed the matched-specificity promotion gates. Small source-biased pilot.','Pilot only'],
 ['D11','384 / 512 fine-tuning','512px pilot did not improve on the matched 384px control.','Pilot only'],
 ['D12','Ordinal boundary head','Paired promotion gates failed.','Not promoted'],
 ['E1 / E2','Boundary objectives','The boundary experiments did not meet the recorded promotion gates.','Not promoted']
];
export function ModelLab({health,research,openDoc,go}){
 return <><Heading eyebrow="Research registry" title="Model lab">Review the experiments behind the frozen D6 candidate.</Heading>
 <section className="surface"><div className="section-title"><h2>D6-B1 · Active model</h2><span className="status-tag">Frozen</span></div>
 <p>EfficientNet-B0 · one binary logit · sigmoid · 384 px RGB · threshold 0.50</p><p className="mono hash">{health?.sha256}</p>
 <div className="actions"><button className="secondary" onClick={()=>go('Development evidence')}>View development evidence</button><button className="text-button" onClick={()=>openDoc('model')}>Model card <Icon name="arrow" size={16}/></button></div></section>
 <ExperimentTable research={research}/><TrainingHistory research={research}/>
 {research?.experiments&&<section className="surface"><h2>Verified comparison registry</h2><p className="hint">Shared development manifest and threshold. Artifact and configuration checksums identify the saved evidence.</p>
 <div className="table-scroll"><table><thead><tr><th>Experiment</th><th>Objective</th><th>Rows</th><th>Threshold</th><th>AUC</th><th>Artifact</th></tr></thead>
 <tbody>{research.experiments.map(r=><tr key={r.id}><th>{r.id}</th><td>{r.description}</td><td>{r.n.toLocaleString()}</td><td>{r.threshold.toFixed(2)}</td><td>{r.roc_auc.toFixed(4)}</td><td><details><summary>Identifiers</summary><p className="mono hash">{r.artifact}</p><p className="mono hash">{r.artifact_sha256}</p><p className="mono hash">{r.config_sha256}</p></details></td></tr>)}</tbody></table></div></section>}
 <section className="surface"><h2>Experiment history</h2><p>Numbers below are historical reports. Pilot budgets and targets differ, so comparisons require their original protocols.</p>
 <div className="timeline">{historyRows.map(([id,name,description,status])=><div key={id}><span className="timeline-id">{id}</span><div><h3>{name}</h3><p>{description}</p></div><span className={'subtle-tag '+(status==='Active'?'active-tag':'')}>{status}</span></div>)}</div>
 <button className="text-button" onClick={()=>openDoc('evaluation')}>Read full evaluation history <Icon name="arrow" size={16}/></button></section></>
}
export function About({openDoc}){
 return <><Heading eyebrow="Project information" title="About Quasarix">A local-first retinal research evaluation workstation.</Heading>
 <section className="surface"><div className="section-title"><h2>Project identity</h2><span className="subtle-tag">V1</span></div><p>Designed and developed by <strong>Arsene Matthew Ezar Naftali</strong>.</p>
 <p>Quasarix brings inference, reference-aware evaluation and error inspection into a reproducible local workflow.</p></section>
 <section className="surface"><h2>Research methodology</h2><p>D6 predicts compatible grades 0–1 versus 2–4. The model score is uncalibrated. Reused development evidence can inform research decisions and cannot establish independent clinical performance.</p>
 <p>Use only permission-cleared, de-identified fundus photographs. This prototype is not for diagnosis, screening or treatment.</p>
 <div className="actions">{[['journey','Development journey'],['model','Model card'],['qa','Verification report']].map(([id,label])=><button className="secondary" key={id} onClick={()=>openDoc(id)}>{label}</button>)}</div></section></>
}
export function History({history,openRun,remove,refresh}){
 const [query,Q]=useState(''),[status,S]=useState('all');
 const filtered=history.filter(r=>(status==='all'||r.status===status)&&(r.id+' '+r.role+' '+r.status+' '+r.created).toLowerCase().includes(query.toLowerCase()));
 return <><Heading eyebrow="Local records" title="Run history" action={<button className="secondary" onClick={refresh}>Refresh</button>}>Saved evaluations on this workstation.</Heading>
 <section className="surface"><div className="filter-row"><label>Search history<input value={query} onChange={e=>Q(e.target.value)} placeholder="Role, date or run ID"/></label><label>Status<select value={status} onChange={e=>S(e.target.value)}>{['all','validated','running','complete','partial','cancelled','interrupted','failed'].map(v=><option key={v} value={v}>{v}</option>)}</select></label></div>
 {filtered.length?filtered.map(r=><div className="history-row" key={r.id}><button className="history-open" onClick={()=>openRun(r.id)}><strong>{new Date(r.created).toLocaleString()}</strong><small>{r.role} · {r.status} · {r.metrics?.scored??0} scored</small></button><button className="secondary" disabled={r.status==='running'} onClick={()=>remove(r.id)}>Delete</button></div>):<p>No matching saved runs.</p>}</section></>
}
export function Gallery({select}){return <IllustrationPicker onSelect={select}/>}

