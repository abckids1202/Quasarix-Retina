import React from 'react';
import {Icon,pct,auc} from './ui.jsx';

const roleNames={
 reused_development:'Reused development',development:'Reused development',
 demo:'Curated demonstration',candidate_external:'Candidate external · unverified'
};
const count=n=>n==null?'Not recorded':Number(n).toLocaleString();

export default function EvidencePassport({report,job,onInspect,onMiss,exportUrl,compact=false}){
 const m=job?.metrics||report?.metrics, role=job?.role||report?.role;
 const submitted=job?.cases?.length??m?.total;
 const eligible=job?.preflight?.eligible;
 const scored=m?.scored??(job?.cases?.filter(c=>c.status==='scored').length);
 const labeled=job?job.cases.filter(c=>c.grade!=null).length:m?.labeled_total??m?.labeled_scored;
 const metricLabeled=m?.labeled_scored;
 const excluded=submitted!=null&&metricLabeled!=null?submitted-metricLabeled:null;
 const sources=job?[...new Set(job.cases.map(c=>c.source).filter(Boolean))]:Object.keys(m?.by_source||{});
 const model=job?.model||report?.model, threshold=job?.threshold??report?.threshold;
 const fn=metricLabeled>0?m?.confusion?.[1]?.[0]:null;
 const measures=[['Accuracy',pct(m?.accuracy)],['Sensitivity',pct(m?.sensitivity)],
   ['Specificity',pct(m?.specificity)],['ROC-AUC',auc(m?.roc_auc)]];
 return <section className={'surface evidence-passport '+(compact?'passport-compact':'')} aria-label="Evidence Passport">
  <div className="passport-header"><div><div className="eyebrow">Evaluation record</div><h2>Evidence Passport</h2></div>
   <span className="passport-role">{roleNames[role]||'Role not recorded'}</span></div>
  <div className="passport-body"><div className="passport-main">
   <div className="passport-identity"><strong>{model||'Model not recorded'}</strong><span>Threshold {threshold==null?'not recorded':Number(threshold).toFixed(2)}</span>
    <span>{sources.length===1?sources[0]:sources.length?sources.length+' sources':'Source not recorded'}</span></div>
   <div className="passport-measures">{measures.map(([label,value])=><div key={label}><small>{label}</small><strong>{value}</strong></div>)}</div>
   <div className="passport-counts">{[['Submitted',submitted],['Eligible',eligible],['Scored',scored],['Labeled',labeled],
      ['Scored + labeled',metricLabeled],['Excluded from metrics',excluded]].map(([label,n])=><div key={label}><small>{label}</small><strong>{count(n)}</strong></div>)}</div>
  </div>
  <aside className="passport-alert"><small>False negatives</small><strong>{count(fn)}</strong>
   <span>Reference grades 2–4 predicted as 0–1</span>
   {onMiss&&fn!=null&&<button className="text-button" onClick={onMiss}>Inspect misses <Icon name="arrow" size={15}/></button>}</aside></div>
  <div className="passport-footer"><div><strong>Independent evaluation: not verified</strong>
   <p>Research only. Scores are uncalibrated. {role==='reused_development'||role==='development'?'This cohort informed development. ':role==='demo'?'Curated samples do not establish performance. ':''}
   Excluded from metrics includes unlabeled and unscored inputs.</p>
   <details><summary>Source and model identifiers</summary><p>{sources.length?sources.join(' · '):'Source not recorded'}</p>
   <p className="mono hash">{job?.model_sha256||report?.model_sha256||'Model hash not recorded'}</p>
   <p className="mono hash">{job?.dataset_sha256||report?.manifest_sha256||'Dataset hash not recorded'}</p></details></div>
   <div className="actions">{onInspect&&<button className="secondary" onClick={onInspect}>Inspect results <Icon name="arrow" size={15}/></button>}
    {exportUrl&&<a className="button secondary" href={exportUrl}><Icon name="download" size={15}/>Export report</a>}</div>
  </div>
 </section>
}
