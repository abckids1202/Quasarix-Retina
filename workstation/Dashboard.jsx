import React from 'react';
import {Icon,Matrix,pct,auc} from './ui.jsx';
import {GradeChart,SourceChart} from './ResearchCharts.jsx';
import EvidencePassport from './EvidencePassport.jsx';

export default function Dashboard({report,health,history,go,openRun,explore}){
 const m=report?.metrics;
 const inspect=filter=>explore({type:'development'},filter);
 return <>
 <div className="dashboard-heading"><div><div className="eyebrow">Research workspace</div>
 <h1>AI That Can Be Audited</h1><p>Evaluate retinal AI against reference labels, inspect mistakes and export the evidence.</p></div>
 <button onClick={()=>go('Batch evaluation')}><Icon name="batch" size={18}/>Evaluate dataset</button></div>
 <div className="model-ribbon"><span className="ribbon-icon"><Icon name="model" size={20}/></span>
 <div><strong>D6-B1</strong><span> · EfficientNet-B0 · 384 px</span></div>
 <span className="ribbon-status">{health?.ready?'Frozen model ready':'Model status pending'}</span>
 <button className="text-button" onClick={()=>go('Model lab')}>Model details <Icon name="arrow" size={15}/></button></div>
 {m?<><EvidencePassport report={report} onInspect={()=>go('Development evidence')} onMiss={()=>inspect({kind:'fn'})} exportUrl="/api/development/report?format=html"/>
 <div className="dashboard-grid">
 <section className="surface matrix-card"><div className="chart-title"><h2>Prediction outcomes</h2><span className="subtle-tag">Interactive</span></div>
 <p className="hint">Select any outcome to inspect its matching cases.</p>
 <Matrix m={m} onCell={kind=>inspect({kind})}/>
 <div className="card-bottom"><span>Binary target · grades 0–1 / 2–4</span><button className="text-button" onClick={()=>inspect({kind:'errors'})}>Explore errors <Icon name="arrow" size={15}/></button></div></section>
 <GradeChart m={m} onGrade={grade=>inspect({kind:'all',grade})}/>
 </div>
 <div className="dashboard-grid">
 <section className="surface"><div className="chart-title"><h2>Research findings</h2><Icon name="target"/></div>
 <button className="finding" onClick={()=>inspect({kind:'fn',grade:'2'})}><span className="finding-count">{m.by_grade['2'].errors}</span><span><strong>Grade 2 misses</strong><small>Of {m.by_grade['2'].n.toLocaleString()} reference cases</small></span><Icon name="right" size={17}/></button>
 <button className="finding" onClick={()=>inspect({kind:'fp',grade:'1'})}><span className="finding-count">{m.by_grade['1'].errors}</span><span><strong>Grade 1 false positives</strong><small>Of {m.by_grade['1'].n.toLocaleString()} reference cases</small></span><Icon name="right" size={17}/></button>
 <p className="hint">Development results may be optimistic. Independent validation remains outstanding.</p></section>
 <section className="surface"><div className="chart-title"><h2>Recent evaluations</h2><button className="text-button" onClick={()=>go('History')}>History <Icon name="arrow" size={15}/></button></div>
 {history.length?history.slice(0,4).map(r=><button className="history-row" key={r.id} onClick={()=>openRun(r.id)}><span>{new Date(r.created).toLocaleString()}<small>{r.role} · {r.status}</small></span><Icon name="right" size={16}/></button>):<div className="empty-state"><Icon name="history" size={22}/><p>No local evaluations saved yet.</p><button className="text-button" onClick={()=>go('Batch evaluation')}>Start an evaluation <Icon name="arrow" size={15}/></button></div>}</section>
 </div>
 <SourceChart m={m} onSource={source=>inspect({kind:'all',source})}/>
 </>:<section className="surface"><p role="status">{report?'Verified development evidence is unavailable.':'Loading verified development evidence…'}</p></section>}
 </>;
}
