import React,{useEffect,useState} from 'react';
import {api,Heading,Icon,pct} from './ui.jsx';

export function ThresholdPanel({runId}){
 const [data,D]=useState(null),[error,E]=useState(''),[index,I]=useState(50),[active,A]=useState(null);
 useEffect(()=>{let live=true;D(null);E('');api(runId?'runs/'+runId+'/analysis':'development/analysis')
   .then(v=>{if(live)D(v)}).catch(e=>{if(live)E(e.message)});return()=>{live=false}},[runId]);
 if(!data)return <section className="surface"><h2>Threshold trade-offs</h2><p>{error||'Loading score analysis…'}</p></section>;
 const p=data.thresholds[index], W=500,H=210,L=50,R=12,T=12,B=50;
 const x=t=>L+t*(W-L-R), y=v=>T+(1-v)*(H-T-B);
 const series=[['Sensitivity','sensitivity','#a34c35'],['Specificity','specificity','#426b61'],['Accuracy','accuracy','#776343']];
 return <section className="surface chart-card"><div className="chart-title"><h2>Threshold trade-offs</h2><span className="subtle-tag">Exploratory</span></div>
 <p className="hint">Move the threshold to inspect saved raw scores. The frozen model and its predictions remain unchanged.</p>
 <svg viewBox={'0 0 '+W+' '+H} role="img" aria-label="Sensitivity, specificity and accuracy across thresholds; horizontal axis decision threshold; vertical axis metric value">
 <g className="plot-axes">{[0,.25,.5,.75,1].map(v=><g key={v}><line x1={L} x2={W-R} y1={y(v)} y2={y(v)}/><text x={L-6} y={y(v)+4} textAnchor="end">{v*100}%</text><text x={x(v)} y={H-B+17} textAnchor="middle">{v.toFixed(2)}</text></g>)}
 <text x={L+(W-L-R)/2} y={H-5} textAnchor="middle" className="axis-title">Decision threshold</text>
 <text x="13" y={T+(H-T-B)/2} textAnchor="middle" transform={'rotate(-90 13 '+(T+(H-T-B)/2)+')'} className="axis-title">Metric value</text></g>
 {series.map(([label,key,color])=><polyline key={key} fill="none" stroke={color} strokeWidth={active&&active!==key?1:2.5}
 opacity={active&&active!==key?0.35:1} points={data.thresholds.filter(v=>v[key]!=null).map(v=>x(v.threshold)+','+y(v[key])).join(' ')}/>)}
 <line x1={x(p.threshold)} x2={x(p.threshold)} y1={T} y2={H-B} stroke="#302c27" strokeDasharray="4 3"/>
 </svg>
 <div className="chart-legend">{series.map(([label,key,color])=><button key={key} onFocus={()=>A(key)} onBlur={()=>A(null)} onMouseEnter={()=>A(key)} onMouseLeave={()=>A(null)} className="legend-item"><i style={{background:color}}/>{label}</button>)}</div>
 <label className="threshold-control">Exploration threshold <strong>{p.threshold.toFixed(2)}</strong><input aria-label="Exploration threshold" type="range" min="0" max="100" value={index} onChange={e=>I(Number(e.target.value))}/></label>
 <div className="analysis-facts">{[['Sensitivity',p.sensitivity],['Specificity',p.specificity],['Accuracy',p.accuracy],['Grade 2 recall',p.grade2_recall],['Grade 1 FPR',p.grade1_fpr]].map(([l,v])=><div key={l}><small>{l}</small><strong>{pct(v)}</strong></div>)}</div>
 <p className="hint">Counts at this threshold · TN {p.confusion[0][0]} · FP {p.confusion[0][1]} · FN {p.confusion[1][0]} · TP {p.confusion[1][1]}</p></section>
}

export function ClassHistogram({runId}){
 const [data,D]=useState(null);useEffect(()=>{let live=true;api(runId?'runs/'+runId+'/analysis':'development/analysis').then(v=>{if(live)D(v)}).catch(()=>{});return()=>{live=false}},[runId]);
 if(!data)return <section className="surface"><h2>Scores by reference class</h2><p>Analysis unavailable or loading.</p></section>;
 const a=data.histogram['0'],b=data.histogram['1'],max=Math.max(1,...a,...b);
 return <section className="surface chart-card"><h2>Scores by reference class</h2><p className="hint">Raw scores in ten equal-width bins. Counts reflect class size.</p>
 <svg viewBox="0 0 500 205" role="img" aria-label="Score histogram by reference class; horizontal axis raw D6 score bin; vertical axis image count">
 {[0,.5,1].map(v=><g className="plot-axes" key={v}><line x1="45" x2="490" y1={145-125*v} y2={145-125*v}/><text x="40" y={149-125*v} textAnchor="end">{Math.round(max*v)}</text></g>)}
 {a.map((n,i)=><g key={i}><rect x={47+i*44} y={145-125*n/max} width="19" height={125*n/max} fill="#426b61"><title>Grades 0–1 · bin {i}: {n}</title></rect>
 <rect x={67+i*44} y={145-125*b[i]/max} width="19" height={125*b[i]/max} fill="#a34c35"><title>Grades 2–4 · bin {i}: {b[i]}</title></rect>
 <text x={65+i*44} y="162" textAnchor="middle" className="plot-tick">{(i/10).toFixed(1)}</text></g>)}
 <text x="267" y="199" textAnchor="middle" className="axis-title">Raw D6 score bin start</text>
 <text x="13" y="82" textAnchor="middle" transform="rotate(-90 13 82)" className="axis-title">Image count</text>
 </svg><div className="chart-legend"><span className="legend-item"><i style={{background:'#426b61'}}/>Grades 0–1</span><span className="legend-item"><i style={{background:'#a34c35'}}/>Grades 2–4</span></div></section>
}

export function DatasetExplorer({explore}){
 const [data,D]=useState(null),[error,E]=useState(''),[query,Q]=useState(''),[split,S]=useState('val');
 useEffect(()=>{api('development/datasets').then(D).catch(e=>E(e.message))},[]);
 const entries=Object.entries(data?.sources||{}).filter(([s])=>s.toLowerCase().includes(query.toLowerCase())).sort((a,b)=>b[1][split].reduce((x,y)=>x+y,0)-a[1][split].reduce((x,y)=>x+y,0));
 return <><Heading eyebrow="Data provenance" title="Dataset explorer">Inspect the pinned training and development composition. Reserved test data is never opened.</Heading>
 <section className="surface"><div className="section-title"><h2>Source inventory</h2><span className="subtle-tag">Binary v2</span></div>
 {error&&<p role="alert">{error}</p>}{data&&<><p className="hint">Manifest {data.manifest_sha256} · {data.locked_test_rows.toLocaleString()} reserved rows (recorded aggregate only).</p>
 <div className="filter-row"><label>Search source<input value={query} onChange={e=>Q(e.target.value)} placeholder="Filter source names"/></label>
 <label>Manifest split<select value={split} onChange={e=>S(e.target.value)}><option value="val">Development</option><option value="train">Training</option></select></label></div>
 <div className="table-scroll"><table><thead><tr><th>Source</th>{[0,1,2,3,4].map(g=><th key={g}>Grade {g}</th>)}<th>Total</th><th>Missing group¹</th><th>Inspect</th></tr></thead>
 <tbody>{entries.map(([s,v])=><tr key={s}><th>{s}</th>{v[split].map((n,i)=><td key={i}>{n.toLocaleString()}</td>)}<td>{v[split].reduce((a,b)=>a+b,0).toLocaleString()}</td><td>{v.missing_group.toLocaleString()}</td>
 <td>{split==='val'?<button className="table-link" onClick={()=>explore({kind:'all',source:s})}>Cases</button>:'—'}</td></tr>)}</tbody></table></div>
 <p className="hint">¹ Missing group count covers both splits. Group identifiers and image paths are withheld. Source labels follow the pinned manifest and do not establish independent provenance.</p></>}</section>
 <section className="surface"><h2>Provenance boundaries</h2><p>Training rows are summarized only. Development cases can be inspected through the error explorer. The reserved test is excluded from all workstation inference and case browsing.</p>
 <p className="hint">Known cross-source overlap and missing patient identifiers limit independence. See the research audit for unresolved label disagreements.</p></section></>
}

export function Reports({history,openRun,go}){
 const [q,Q]=useState('');const rows=history.filter(r=>(r.id+' '+r.role+' '+r.status+' '+r.created).toLowerCase().includes(q.toLowerCase()));
 return <><Heading eyebrow="Evidence library" title="Reports">Export reproducible evidence from the frozen development snapshot or a saved local run.</Heading>
 <section className="surface"><div className="section-title"><h2>D6-B1 development report</h2><span className="subtle-tag">Reused validation</span></div>
 <p>Includes metrics, confusion counts, grade breakdown and evidence identifiers.</p><div className="actions">
 {['json','html'].map(f=><a key={f} className="button secondary" href={'/api/development/report?format='+f}><Icon name="download" size={16}/>{f.toUpperCase()}</a>)}
 <button className="text-button" onClick={()=>go('Development evidence')}>View evidence</button></div></section>
 <section className="surface"><h2>Local run reports</h2><label>Search runs<input value={q} onChange={e=>Q(e.target.value)} placeholder="Role, status or run ID"/></label>
 {rows.length?rows.map(r=><div key={r.id} className="history-row"><button className="history-open" onClick={()=>openRun(r.id)}><strong>{new Date(r.created).toLocaleString()}</strong><small>{r.role} · {r.status}</small></button>
 <div className="actions">{['csv','html','json'].map(f=><a className="button secondary" key={f} href={'/api/runs/'+r.id+'/export?format='+f}>{f.toUpperCase()}</a>)}</div></div>):<p>No matching saved runs.</p>}</section></>
}
