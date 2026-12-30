import React,{useState,useRef,useEffect} from 'react';
const paths={
 overview:'M3 10 12 3l9 7v10H3z M9 20v-7h6v7',
 image:'M3 5h18v14H3z M3 16l5-5 4 4 3-3 6 6 M15 9h.01',
 batch:'M3 7h7l2 2h9v11H3z M3 7V4h7l2 3h7v2',
 target:'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18 M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8 M12 1v4 M12 19v4 M1 12h4 M19 12h4',
 model:'M12 3 3 8l9 5 9-5-9-5z M3 12l9 5 9-5 M3 16l9 5 9-5',
 evidence:'M5 3h11l4 4v14H5z M15 3v5h5 M8 12h9 M8 16h9',
 history:'M3 12a9 9 0 1 0 3-7 M3 3v6h6 M12 7v5l4 2',
 about:'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18 M12 11v5 M12 8h.01',
 arrow:'M4 12h15 M14 7l5 5-5 5',
 upload:'M12 16V4 M7 9l5-5 5 5 M4 16v4h16v-4',
 zoom:'M10 3a7 7 0 1 0 0 14 7 7 0 0 0 0-14 M15 15l6 6 M7 10h6 M10 7v6',
 check:'M4 12l5 5L20 6',
 filter:'M3 5h18 M6 12h12 M9 19h6',
 download:'M12 3v13 M7 11l5 5 5-5 M4 18v3h16v-3',
 close:'M5 5l14 14 M19 5 5 19',
 left:'M15 5l-7 7 7 7',right:'M9 5l7 7-7 7'
};
export function Icon({name,size=20}){return <svg className="icon" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[name]||paths.about}/></svg>}
export function Mark(){return <svg className="brand-mark" viewBox="0 0 52 52" aria-hidden="true"><circle cx="24" cy="24" r="19" fill="none" stroke="currentColor" strokeWidth="3"/><ellipse cx="24" cy="24" rx="13" ry="19" transform="rotate(42 24 24)" fill="none" stroke="currentColor" strokeWidth="1.6"/><circle cx="24" cy="24" r="5" fill="currentColor"/><path d="m31 33 14 13" stroke="currentColor" strokeWidth="4" strokeLinecap="round"/></svg>}
export function Orbit(){return <svg className="orbit" viewBox="0 0 360 225" aria-hidden="true"><defs><radialGradient id="orbfill"><stop stopColor="#d99070" stopOpacity=".26"/><stop offset="1" stopColor="#d99070" stopOpacity="0"/></radialGradient></defs><circle cx="190" cy="110" r="101" fill="url(#orbfill)"/><g fill="none" stroke="currentColor">{Array.from({length:13},(_,i)=><ellipse key={i} cx="190" cy="110" rx={22+i*6.1} ry={22+i*6.1} strokeWidth={i%3===0?1.2:.65} opacity={.35+i*.035}/>)}{Array.from({length:12},(_,i)=><ellipse key={i} cx="190" cy="110" rx={15+i*6.5} ry="88" transform={'rotate('+i*15+' 190 110)'} strokeWidth=".7" opacity=".36"/>)}<path d="M75 110h230 M190 9v202" strokeDasharray="3 5" opacity=".55"/></g><circle cx="190" cy="110" r="5" fill="currentColor"/></svg>}
export const pct=v=>v==null?'N/A':(v*100).toFixed(2)+'%';
export const auc=v=>v==null?'N/A':v.toFixed(4);
export async function api(path,opt){const r=await fetch('/api/'+path,opt);if(!r.ok){let d;try{d=await r.json()}catch{}throw Error(typeof d?.detail==='string'?d.detail:r.statusText)}return r.json()}
export function Heading({eyebrow,title,children,action}){return <div className="page-heading"><div>{eyebrow&&<div className="eyebrow">{eyebrow}</div>}<h1>{title}</h1>{children&&<p>{children}</p>}</div>{action}</div>}
export function MetricsStrip({m}){return <div className="metric-strip">{[['Accuracy',pct(m.accuracy)],['Sensitivity',pct(m.sensitivity)],['Specificity',pct(m.specificity)],['ROC-AUC',auc(m.roc_auc)]].map(([k,v])=><div key={k}><span>{k}</span><strong>{v}</strong></div>)}</div>}
export function Matrix({m,onCell,allowPercent=false}){const [mode,M]=useState('count');const total=m.confusion.flat().reduce((a,b)=>a+b,0);
return <div className="confusion">{allowPercent&&<div className="matrix-controls"><span>Display</span><div className="segmented light">{[['count','Count'],['percent','% of cohort']].map(([v,l])=><button key={v} className={mode===v?'chosen':''} onClick={()=>M(v)}>{l}</button>)}</div></div>}<div className="matrix-label">Reference / prediction</div><div className="matrix-grid"><span/><span>0–1</span><span>2–4</span>{m.confusion.map((row,i)=><React.Fragment key={i}><span>{i?'2–4':'0–1'}</span>{row.map((n,j)=><button key={j} className={'matrix-tile '+(i===j?'correct':'mistake')} onClick={()=>onCell('cell'+i+j)} aria-label={['True negative','False positive','False negative','True positive'][i*2+j]+' '+n}><strong>{mode==='count'?n.toLocaleString():pct(total?n/total:null)}</strong><small>{['True negative','False positive','False negative','True positive'][i*2+j]}</small></button>)}</React.Fragment>)}</div></div>}
export function ImageViewer({original,input,alt='Fundus image'}) {
 const [view,V]=useState('original'),[zoom,Z]=useState(1),[pan,P]=useState({x:0,y:0}),[failed,F]=useState(false);const drag=useRef(null);
 useEffect(()=>{F(false);V('original');Z(1);P({x:0,y:0})},[original,input]);
 function scale(n){Z(n);if(n===1)P({x:0,y:0})}
 return <div className="viewer"><div className="viewer-bar"><div className="segmented"><button className={view==='original'?'chosen':''} onClick={()=>{F(false);V('original');scale(1)}}>Original</button><button className={view==='input'?'chosen':''} onClick={()=>{F(false);V('input');scale(1)}}>Model input</button></div><div className="zoom-tools"><button aria-label="Zoom out" onClick={()=>scale(Math.max(1,zoom-.5))}>−</button><span>{Math.round(zoom*100)}%</span><button aria-label="Zoom in" onClick={()=>scale(Math.min(4,zoom+.5))}>+</button><button onClick={()=>scale(1)}>Reset</button></div></div>
 <div className={'viewer-stage '+(zoom>1?'pannable':'')} onPointerDown={e=>{if(zoom<=1)return;e.currentTarget.setPointerCapture(e.pointerId);drag.current={x:e.clientX-pan.x,y:e.clientY-pan.y}}} onPointerMove={e=>{if(drag.current)P({x:e.clientX-drag.current.x,y:e.clientY-drag.current.y})}} onPointerUp={()=>drag.current=null} onPointerCancel={()=>drag.current=null}>
 {failed?<span role="alert">Image preview unavailable. Check the local file and checksum.</span>:original?<img draggable="false" onError={()=>F(true)} src={view==='input'?input:original} alt={view==='input'?'Resized RGB model input':alt} style={{transform:'translate('+pan.x+'px,'+pan.y+'px) scale('+zoom+')'}}/>:<span>No image available</span>}</div></div>
}

