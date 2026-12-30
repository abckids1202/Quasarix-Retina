import React,{useEffect,useRef,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {api,Icon,Mark} from './ui.jsx';
import Batch,{Results} from './Batch.jsx';
import Explorer from './Explorer.jsx';
import {Evidence,ModelLab,About,History,Gallery} from './Research.jsx';
import Dashboard from './Dashboard.jsx';
import {DatasetExplorer,Reports} from './EvidencePanels.jsx';
import './refined.css';
import './v1.css';
import './final-sprint.css';
import './passport.css';
const groups=[
 ['Workspace',[['Overview','overview'],['Single image','image'],['Batch evaluation','batch'],['Error explorer','target']]],
 ['Research',[['Dataset explorer','batch'],['Model lab','model'],['Development evidence','evidence'],['Reports','evidence'],['History','history'],['About','about']]]
];
const label=p=>p==='Single image'?'Image Studio':p;
const pages=groups.flatMap(g=>g[1].map(x=>x[0])).concat('Results');
const route=p=>p.toLowerCase().replaceAll(' ','-');
const fromHash=()=>pages.find(p=>route(p)===location.hash.slice(1))||'Overview';
const DEV={type:'development'};
function App(){
 const [page,P]=useState(fromHash),[health,H]=useState(null),[report,V]=useState(null),[research,A]=useState(null),[runs,T]=useState([]),
 [job,J]=useState(null),[context,C]=useState(DEV),[preset,S]=useState({kind:'fn',grade:'2'}),
 [err,E]=useState(''),[formKey,F]=useState(0),[initial,I]=useState(null),[doc,D]=useState(null),[menu,M]=useState(false),
 [collapsed,U]=useState(()=>localStorage.getItem('quasarix-sidebar')==='collapsed'),[errorFocusKey,focusError]=useState(0);
 const errorRef=useRef(null);
 function reportError(message){E(message);if(message)focusError(v=>v+1)}
 function refresh(){api('history').then(v=>{T(v);E('')}).catch(e=>reportError(e.message))}
 useEffect(()=>{if(!err)return;errorRef.current?.focus({preventScroll:true});errorRef.current?.scrollIntoView({block:'nearest'})},[err,errorFocusKey]);
 useEffect(()=>{api('health').then(H).catch(e=>reportError(e.message));api('development-evidence').then(V).catch(e=>reportError(e.message));api('research-evidence').then(A).catch(e=>reportError(e.message));refresh();
   const back=()=>{P(fromHash());M(false);E('')};window.addEventListener('popstate',back);window.addEventListener('hashchange',back);
   return()=>{window.removeEventListener('popstate',back);window.removeEventListener('hashchange',back)}},[]);
 useEffect(()=>{if(job?.status!=='running')return;
   const timer=setInterval(()=>api('runs/'+job.id).then(j=>{J(j);E('');if(j.status!=='running')refresh()}).catch(e=>reportError(e.message)),1000);
   return()=>clearInterval(timer)},[job?.id,job?.status]);
 useEffect(()=>{if(!doc)return;const key=e=>{if(e.key==='Escape')D(null)};window.addEventListener('keydown',key);return()=>window.removeEventListener('keydown',key)},[doc]);
 useEffect(()=>{localStorage.setItem('quasarix-sidebar',collapsed?'collapsed':'expanded')},[collapsed]);
 function go(p){P(p);E('');M(false);window.history.pushState(null,'','#'+route(p));window.scrollTo(0,0);
   if(p==='History'||p==='Overview')refresh();
   if(p==='Single image'||p==='Batch evaluation'){
     if(job?.status==='running'){P('History');window.history.replaceState(null,'','#history');refresh();return}
     J(null);I(null);F(v=>v+1);
   }
   if(p==='Error explorer'){C(DEV);S({kind:'fn',grade:'2'})}
 }
 function explore(ctx=DEV,filter={kind:'fn',grade:'2'}){C(ctx);S(filter);P('Error explorer');E('');M(false);window.history.pushState(null,'','#error-explorer');window.scrollTo(0,0)}
 function results(j){J(j);P('Results');E('');window.history.pushState(null,'','#results');window.scrollTo(0,0)}
 function openRun(id){api('runs/'+id).then(j=>{E('');J(j);if(['running','validated','interrupted','cancelled','partial','failed'].includes(j.status)){P('Batch evaluation');window.history.pushState(null,'','#batch-evaluation');window.scrollTo(0,0)}else results(j)}).catch(e=>reportError(e.message))}
 function reset(){J(null);I(null);F(v=>v+1)}
 function selectImage(f){J(null);I(f);F(v=>v+1);P('Single image');window.history.pushState(null,'','#single-image');window.scrollTo(0,0)}
 async function remove(id){if(!confirm('Delete this run and its local image copies? Original files remain unchanged.'))return;
   try{await api('runs/'+id+'?confirm='+id,{method:'DELETE'});E('');if(job?.id===id)J(null);refresh()}catch(e){reportError(e.message)}}
 async function openDoc(id){try{const r=await fetch('/api/research-doc/'+id);if(!r.ok)throw Error('Document unavailable');D({id,text:await r.text()});E('')}catch(e){reportError(e.message)}}
 const icons=Object.fromEntries(groups.flatMap(g=>g[1]));
 return <div className={'shell '+(collapsed?'sidebar-collapsed':'')}><aside className={'sidebar '+(menu?'menu-open':'')}>
 <button className="brand" onClick={()=>go('Overview')} aria-label="Quasarix Retina overview"><Mark/><span>Quasarix<small>RETINA</small></span></button>
 {groups.map(([groupLabel,items])=><div className="nav-group" key={groupLabel}><div className="nav-label">{groupLabel}</div>
 {items.map(([p,icon])=><button className={'nav-item '+(page===p?'active':'')} key={p} onClick={()=>go(p)} title={label(p)} aria-label={label(p)} aria-current={page===p?'page':undefined}><Icon name={icon}/><span>{label(p)}</span></button>)}</div>)}
 <div className="sidebar-foot"><span className="status-dot"/>Local workspace<small>Research workstation · V1</small></div></aside>
 <main className="main"><header className="topbar"><div><button className="mobile-menu secondary" onClick={()=>M(!menu)} aria-label="Toggle navigation">Menu</button><button className="desktop-menu secondary" onClick={()=>U(!collapsed)} aria-label={collapsed?'Expand sidebar':'Collapse sidebar'} aria-expanded={!collapsed}>☰</button><span className="breadcrumb">Quasarix Retina <b>/</b> {label(page)}</span></div>
 <span className={'runtime '+(health?.ready?'ready':'')}><i/>{health?.ready?'Local · D6 ready':health?'Model unavailable':'Checking model'}</span></header>
 <article className="content"><div className="scope-notice"><Icon name="about" size={16}/>Research only · Not for diagnosis or clinical screening</div>
 {err&&<div ref={errorRef} className="error" role="alert" aria-live="assertive" tabIndex="-1">{err}<button className="text-button" onClick={()=>E('')}>Dismiss</button></div>}
 {page==='Overview'&&<Dashboard report={report} health={health} history={runs} go={go} openRun={openRun} explore={explore}/>}
 {(page==='Single image'||page==='Batch evaluation')&&<><Batch key={page+formKey} single={page==='Single image'} job={job} setJob={J} initialFile={initial} onError={reportError} onResults={results} onExplore={(j,f)=>explore({type:'run',job:j},f)} onReset={reset}/>
 {page==='Single image'&&!job&&<Gallery select={selectImage}/>}</>}
 {page==='Results'&&<Results job={job} onExplore={(j,f)=>explore({type:'run',job:j},f)} onBack={()=>go('History')}/>}
 {page==='Error explorer'&&<Explorer context={context} preset={preset} report={report} onResults={()=>results(context.job)}/>}
 {page==='Development evidence'&&<Evidence report={report} research={research} explore={explore}/>}
 {page==='Model lab'&&<ModelLab health={health} research={research} openDoc={openDoc} go={go}/>}
 {page==='Dataset explorer'&&<DatasetExplorer explore={f=>explore(DEV,f)}/>}
 {page==='Reports'&&<Reports history={runs} openRun={openRun} go={go}/>}
 {page==='History'&&<History history={runs} openRun={openRun} remove={remove} refresh={refresh}/>}
 {page==='About'&&<About openDoc={openDoc}/>}
 <footer className="content-foot">Quasarix Retina <span>Local research environment</span></footer></article></main>
 {doc&&<div className="dialog-backdrop" onMouseDown={e=>{if(e.target===e.currentTarget)D(null)}}><section className="doc-dialog" role="dialog" aria-modal="true" aria-label="Research document"><div className="section-title"><h2>Research document</h2><button className="secondary" onClick={()=>D(null)} autoFocus>Close</button></div><pre>{doc.text}</pre></section></div>}
 </div>
}
createRoot(document.getElementById('root')).render(<App/>);

