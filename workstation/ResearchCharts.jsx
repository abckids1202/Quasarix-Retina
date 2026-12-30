import React,{useMemo,useState} from 'react';
import {pct,auc} from './ui.jsx';

const W=520,H=254,L=52,R=18,T=18,B=42, PW=W-L-R, PH=H-T-B;
const x=v=>L+v*PW, y=v=>T+(1-v)*PH;
const short=v=>v>=1000?(v/1000).toFixed(1)+'k':String(Math.round(v*100)/100);
function sample(points,max=250){
 if(points.length<=max)return points;
 return Array.from({length:max},(_,i)=>points[Math.round(i*(points.length-1)/(max-1))]);
}
function Axes({xLabel,yLabel,unit=true,max=1}){return <g className="plot-axes">
 {[0,.25,.5,.75,1].map(v=><g key={v}><line x1={L} x2={W-R} y1={y(v)} y2={y(v)}/><text x={L-8} y={y(v)+4} textAnchor="end">{unit?Math.round(v*100)+'%':short(v*max)}</text></g>)}
 {[0,.25,.5,.75,1].map(v=><text key={v} x={x(v)} y={H-23} textAnchor="middle">{unit?Math.round(v*100)+'%':String(v)}</text>)}
 <text x={L+PW/2} y={H-4} textAnchor="middle" className="axis-title">{xLabel}</text>
 <text x="13" y={T+PH/2} textAnchor="middle" transform={'rotate(-90 13 '+(T+PH/2)+')'} className="axis-title">{yLabel}</text></g>}
export function Curve({points,kind,model='D6-B1'}){
 const [hover,U]=useState(null);
 const p=useMemo(()=>sample(points||[]),[points]);
 const title=kind==='roc'?'ROC curve':kind==='pr'?'Precision–recall curve':'Score reliability';
 const labels=kind==='roc'?['False positive rate','True positive rate']:kind==='pr'?['Recall','Precision']:['Mean score','Observed positive rate'];
 if(!p.length)return <section className="surface chart-card"><h2>{title}</h2><p>Evidence unavailable for this cohort.</p></section>;
 function move(e){const rect=e.currentTarget.getBoundingClientRect();const xx=(e.clientX-rect.left)/rect.width*W, yy=(e.clientY-rect.top)/rect.height*H;
  let best=0,d=Infinity;p.forEach(([a,b],i)=>{const z=(x(a)-xx)**2+(y(b)-yy)**2;if(z<d){d=z;best=i}});U(best)}
 return <section className="surface chart-card"><div className="chart-title"><h2>{title}</h2><span className="chart-key"><i/>{model}</span></div>
 <svg viewBox={'0 0 '+W+' '+H} role="img" tabIndex="0" aria-label={title+'; use arrow keys to inspect plotted values'} onPointerMove={move} onPointerLeave={()=>U(null)}
 onBlur={()=>U(null)} onKeyDown={e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();U(i=>Math.max(0,Math.min(p.length-1,(i??0)+(e.key==='ArrowRight'?1:-1))))}}}>
 <Axes xLabel={labels[0]} yLabel={labels[1]}/>
 {kind!=='pr'&&<line className="plot-diagonal" x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)}/>}
 {kind==='cal'?p.map(([a,b],i)=><circle key={i} cx={x(a)} cy={y(b)} r="4.5" className="plot-dot"/>):
 <polyline className="plot-line" points={p.map(([a,b])=>x(a)+','+y(b)).join(' ')}/>}
 {hover!==null&&p[hover]&&<circle cx={x(p[hover][0])} cy={y(p[hover][1])} r="6" className="plot-dot"/>}</svg>
 <p className="chart-readout">{hover!==null&&p[hover]?labels[0]+' '+pct(p[hover][0])+' · '+labels[1]+' '+pct(p[hover][1]):kind==='cal'?'Diagonal indicates ideal calibration. Scores remain uncalibrated.':'Hover or focus the curve and use arrow keys to inspect values.'}</p></section>
}
export function GradeChart({m,onGrade}){
 const rows=Object.entries(m.by_grade||{}).sort(([a],[b])=>a-b);
 return <section className="surface chart-card"><div className="chart-title"><h2>Recall by reference grade</h2><span className="subtle-tag">Binary agreement</span></div>
 <p className="hint">Correct binary predictions within each original grade.</p>
 <div className="bar-list">{rows.map(([g,v])=>{const correct=v.n-v.errors, rate=v.n?correct/v.n:0;
 return <button className="data-bar" key={g} onClick={()=>onGrade?.(g)} disabled={!v.n}><span>Grade {g}</span><i><b style={{width:rate*100+'%'}}/></i><strong>{v.n?pct(rate):'N/A'}</strong><small>{correct}/{v.n}</small></button>})}</div></section>
}
export function SourceChart({m,onSource}){
 const rows=Object.entries(m.by_source||{}).sort((a,b)=>b[1].n-a[1].n), max=Math.max(1,...rows.map(([,v])=>v.n));
 return <section className="surface chart-card"><div className="chart-title"><h2>Dataset distribution</h2><span className="subtle-tag">Images</span></div>
 <div className="bar-list source-bars">{rows.map(([s,v])=><button className="data-bar" key={s} onClick={()=>onSource?.(s)}><span>{s}</span><i><b style={{width:v.n/max*100+'%'}}/></i><strong>{v.n.toLocaleString()}</strong></button>)}</div></section>
}
export function Histogram({m}){
 const bins=m.score_histogram||[],max=Math.max(1,...bins),[active,A]=useState(null);
 return <section className="surface chart-card"><div className="chart-title"><h2>Score distribution</h2><span className="subtle-tag">10 bins</span></div>
 {bins.length?<><svg viewBox={'0 0 '+W+' '+H} role="img" aria-label="Raw model score histogram">
 <Axes xLabel="Raw score" yLabel="Images" unit={false} max={max}/>
 {bins.map((n,i)=><rect key={i} x={x(i/10)+2} y={y(n/max)} width={PW/10-4} height={n/max*PH} className={active===i?'hist-bar active':'hist-bar'} onPointerEnter={()=>A(i)} onPointerLeave={()=>A(null)}><title>{i/10}–{(i+1)/10}: {n}</title></rect>)}</svg>
 <p className="chart-readout">{active==null?'Hover over a bin for its labeled-image count.':(active/10).toFixed(1)+'–'+((active+1)/10).toFixed(1)+' · '+bins[active].toLocaleString()+' images'}</p></>:<p>Score bins unavailable.</p>}</section>
}
export function ExperimentTable({research}){
 const [metric,M]=useState('roc_auc');
 if(!research?.experiments)return <section className="surface"><h2>Experiment comparison</h2><p>Verified summary unavailable.</p></section>;
 const names={roc_auc:'ROC-AUC',accuracy:'Accuracy',sensitivity:'Sensitivity',specificity:'Specificity',balanced_accuracy:'Balanced accuracy'};
 return <section className="surface chart-card"><div className="chart-title"><h2>Experiment comparison</h2>
 <label className="compact-label">Metric <select value={metric} onChange={e=>M(e.target.value)}>{Object.entries(names).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></label></div>
 <p className="hint">Same 6,616-row reused development manifest and 0.50 threshold. Training budgets and methods differ.</p>
 <div className="bar-list">{research.experiments.map(r=><div className="data-bar experiment-bar" key={r.id}><span><b>{r.id}</b> · {r.description}</span><i><b style={{width:r[metric]*100+'%'}}/></i><strong>{metric==='roc_auc'?auc(r[metric]):pct(r[metric])}</strong></div>)}</div></section>
}
export function TrainingHistory({research}){
 const [metric,M]=useState('val_auc');const rows=research?.d6_history||[];
 if(!rows.length)return <section className="surface"><h2>D6 training history</h2><p>History unavailable.</p></section>;
 const vals=rows.map(r=>r[metric]),lo=Math.max(0,Math.min(...vals)-(Math.max(...vals)-Math.min(...vals)||.01)*.2),
       hi=Math.max(...vals)+(Math.max(...vals)-Math.min(...vals)||.01)*.2;
 const px=i=>64+i*390/Math.max(1,rows.length-1),py=v=>170-(v-lo)/(hi-lo)*140;
 const metricLabel=metric==='val_auc'?'Validation AUC':metric==='val_accuracy'?'Validation accuracy':'Training loss';
 return <section className="surface chart-card"><div className="chart-title"><h2>D6 training history</h2>
 <label className="compact-label">Metric <select value={metric} onChange={e=>M(e.target.value)}><option value="val_auc">Validation AUC</option><option value="val_accuracy">Validation accuracy</option><option value="train_loss">Training loss</option></select></label></div>
 <svg className="training-plot" viewBox="0 0 490 225" role="img" aria-label={'D6 recorded training history; horizontal axis epoch; vertical axis '+metricLabel}>
 <g className="plot-axes">{[0,.25,.5,.75,1].map(t=>{const v=lo+t*(hi-lo);return <g key={t}><line x1="64" x2="454" y1={py(v)} y2={py(v)}/><text x="57" y={py(v)+4} textAnchor="end">{v.toFixed(4)}</text></g>})}
 {rows.map((r,i)=><text key={r.epoch} x={px(i)} y="190" textAnchor="middle">{r.epoch}</text>)}
 <text x="259" y="217" textAnchor="middle" className="axis-title">Epoch</text>
 <text x="13" y="100" textAnchor="middle" transform="rotate(-90 13 100)" className="axis-title">{metricLabel}</text></g>
 <polyline className="plot-line" points={rows.map((r,i)=>px(i)+','+py(r[metric])).join(' ')}/>
 {rows.map((r,i)=><circle key={r.epoch} className="plot-dot" cx={px(i)} cy={py(r[metric])} r="5"><title>Epoch {r.epoch}: {r[metric].toFixed(4)}</title></circle>)}</svg>
 <details><summary>Recorded values</summary><div className="bar-list">{rows.map(r=><div className="line" key={r.epoch}><span>Epoch {r.epoch}</span><strong>{r[metric].toFixed(4)}</strong></div>)}</div></details>
 <p className="hint">Recorded epochs from the saved D6 history. The vertical axis is scaled to the observed range.</p></section>
}
export function EvidenceCharts({m,research,explore}){
 return <><div className="chart-grid"><Curve kind="roc" points={m.roc}/><Curve kind="pr" points={m.pr}/></div>
 <div className="chart-grid"><Histogram m={m}/><Curve kind="cal" points={(m.reliability||[]).map(b=>[b.mean_score,b.positive_fraction])}/></div>
 <div className="chart-grid"><GradeChart m={m} onGrade={g=>explore({kind:'all',grade:g})}/><SourceChart m={m} onSource={s=>explore({kind:'all',source:s})}/></div>
 <ExperimentTable research={research}/><TrainingHistory research={research}/></>
}
