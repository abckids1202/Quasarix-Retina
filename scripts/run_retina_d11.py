"""Bounded, resumable resolution fine-tune and paired development evaluation."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

import retina_binary as b
import retina_d10_common as c
from run_retina_d10 import atomic_json, bootstrap
from run_retina_d10a import model_optimizer, settings
from experiment_retina_binary_cheap import read_scores, split_groups

DIRECT={'APTOS_2019','EyePACS','MMRDR_CFP'}


def prepare(a):
    record,train,val=b.load_rows(a)
    if a.output.exists(): raise FileExistsError('Preserve the previous plan.')
    reviewed=json.loads((Path(__file__).resolve().parents[1]/'artifacts/audits/binary-d10-20261226/primary-plan-summary.json').read_text())
    if b.d1.sha(a.index)!=reviewed['index_sha256']:
        raise ValueError('Native index differs from reviewed audit.')
    index=c.read_csv(a.index); lookup={r['relative_path']:r for r in index}
    if len(lookup)!=len(index): raise ValueError('Duplicate native index paths.')
    eligible=[]
    for r in train:
        item=lookup[r['relative_path']]
        if (item['split']!='train' or item['grade']!=r['grade'] or item['group_id']!=r['group_id']):
            raise ValueError('Native index mismatch.')
        if r['source_dataset'] in DIRECT and min(int(item['width']),int(item['height']))>=512:
            eligible.append(r)
    chosen=c.grouped_sample(eligible,2048,42)
    if {r['group_id'] for r in chosen} & {r['group_id'] for r in val}: raise ValueError('Group overlap.')
    # Verify the actual reviewed source file and the standardized cache for each selected row.
    import collections
    for r in chosen:
        raw=lookup[r['relative_path']]
        if b.d1.sha(Path(raw['raw_path']))!=raw['raw_sha256']: raise ValueError('Original checksum mismatch.')
        with Image.open(raw['raw_path']) as im:
            if min(im.size)<512: raise ValueError('Native header changed.')
        if b.d1.sha(a.cache/r['relative_path'])!=r['sha256']: raise ValueError('Cache checksum mismatch.')
    for r in val:
        if b.d1.sha(a.cache/r['relative_path'])!=r['sha256']: raise ValueError('Development cache mismatch.')
    a.output.mkdir(parents=True)
    paths=[r['relative_path'] for r in chosen]
    info={'manifest_sha256':record['train_val_sha256'],'index_sha256':b.d1.sha(a.index),
          'paths':paths,'seed':42,'source_grade_counts':dict(collections.Counter(r['source_dataset']+'|'+r['grade'] for r in chosen)),
          'train_n':len(chosen),'validation_n':len(val),'test_evaluated':False,
          'note':'Direct-source candidates with native headers >=512; optical detail and upstream resizing remain unverified.'}
    atomic_json(a.output/'plan.json',info); print('Prepared',len(chosen),'training rows and',len(val),'development rows.')


def load(a):
    record,train,val=b.load_rows(a); plan=json.loads((a.plan/'plan.json').read_text())
    if plan['manifest_sha256']!=record['train_val_sha256']: raise ValueError('Manifest changed.')
    lookup={r['relative_path']:r for r in train}
    if len(set(plan['paths']))!=len(plan['paths']): raise ValueError('Repeated training row.')
    selected=[lookup[p] for p in plan['paths']]
    if {r['group_id'] for r in selected}&{r['group_id'] for r in val}: raise ValueError('Group overlap.')
    return record,selected,val


def train(a,record,tr,val):
    args=settings(a,a.size); b.setup(args); model,opt=model_optimizer(a,record['train_val_sha256'])
    sig={'experiment':'d11-resolution-finetune-v1','runner':b.d1.sha(__file__),
         'plan':b.d1.sha(a.plan/'plan.json'),'manifest':record['train_val_sha256'],'checkpoint':c.D6_SHA,
         'size':a.size,'batch':2,'accumulate':4,'seed':42,'head_lr':1e-4,'fine_lr':1e-5}
    a.output.mkdir(parents=True,exist_ok=True); latest=a.output/'latest.pt'
    if not latest.exists() and any(a.output.iterdir()): raise ValueError('Preserve existing output.')
    seen=0
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=True)
        if state['signature']!=sig: raise ValueError('Resume signature mismatch.')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); seen=state['seen']; b.d1.restore_rng(state['rng'],True)
    if seen%8 and seen!=len(tr): raise ValueError('Invalid optimizer boundary.')
    def save():
        b.d1.save(latest,{'signature':sig,'model':model.state_dict(),'optimizer':opt.state_dict(),
                          'seen':seen,'rng':b.d1.rng_state(True)})
    if not latest.exists(): save()
    opt.zero_grad(set_to_none=True); start=time.monotonic()
    print(f'D11 {a.size} resume {seen:,}/{len(tr):,}',flush=True)
    if seen<len(tr):
        for x,y,_ in b.loader(tr,args,True,0,seen):
            group_size=min(8,len(tr)-(seen//8)*8)
            loss=F.binary_cross_entropy_with_logits(model(x.cuda()).reshape(-1).float(),y.cuda().float())
            if not torch.isfinite(loss): raise ValueError('Non-finite loss.')
            (loss*len(y)/group_size).backward(); seen+=len(y)
            if seen%8==0 or seen==len(tr):
                opt.step(); opt.zero_grad(set_to_none=True)
                if seen%64==0 or seen==len(tr): save()
                if seen%256==0: print(f'D11 {a.size} {seen:,}/{len(tr):,}',flush=True)
    result=b.evaluate(model,val,args,predictions=a.output/'predictions.csv')
    atomic_json(a.output/'metrics.json',{'signature':sig,'validation':result,'seconds':time.monotonic()-start,'test_evaluated':False})
    print(f"D11 {a.size} development AUC={result['roc_auc']:.5f}",flush=True)


def compare(a,val):
    if a.report.exists(): raise FileExistsError('Preserve previous comparison.')
    scores={k:read_scores(p,val) for k,p in [('D6',a.d6),('fine384',a.run384/'predictions.csv'),('fine512',a.run512/'predictions.csv')]}
    y=np.array([int(r['label']) for r in val]); g=np.array([int(r['grade']) for r in val]); groups=np.array([r['group_id'] for r in val])
    cal=split_groups(val); check=~cal
    if set(groups[cal])&set(groups[check]) or set(g[check])!={0,1,2,3,4}: raise ValueError('Invalid check split.')
    thresholds={k:c.specificity_threshold(y[cal],s[cal]) for k,s in scores.items()}
    metrics={k:c.metrics(y[check],g[check],s[check],thresholds[k]) for k,s in scores.items()}
    matched={k:c.metrics(y[check],g[check],s[check],c.specificity_threshold(y[check],s[check])) for k,s in scores.items()}
    ci=bootstrap(y[check],g[check],groups[check],{k:s[check] for k,s in scores.items()},thresholds,
                 {'fine512_vs_D6':('D6','fine512'),'fine512_vs_fine384':('fine384','fine512')})
    x,z=metrics['fine512'],metrics['fine384']; delta=ci['fine512_vs_fine384']['grade2_recall']
    gates={'grade2_gain_2pp_vs_fine384':x['grade2_recall']-z['grade2_recall']>=.02,
           'grade2_ci_lower_positive':delta[0]>0,'specificity_drop_at_most_1pp':x['specificity']>=z['specificity']-.01,
           'grade1_fpr_increase_at_most_2pp':x['grade1_fpr']<=z['grade1_fpr']+.02,
           'auc_not_below_fine384':x['roc_auc']>=z['roc_auc'],'auc_not_below_D6':x['roc_auc']>=metrics['D6']['roc_auc']}
    out={'decision':'GO_FOR_REVIEW' if all(gates.values()) else 'NO_GO','gates':gates,'calibration_n':int(cal.sum()),
         'check_n':int(check.sum()),'metrics_on_check':metrics,'descriptive_matched_specificity':matched,
         'thresholds_calibration_only':thresholds,'paired_group_bootstrap_95':ci,'test_evaluated':False,
         'limitations':['Reused development data; bootstrap fixes thresholds and omits selection and unknown-patient uncertainty.',
          'Descriptive matched specificity uses check labels. No threshold is approved for deployment.',
          'The short pilot is exploratory and uses a source-selected training sample.']}
    a.report.parent.mkdir(parents=True,exist_ok=True); atomic_json(a.report,out)
    print(json.dumps({'decision':out['decision'],'gates':gates,'metrics_on_check':metrics,'paired_group_bootstrap_95':ci},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='stage',required=True)
    for stage in ('prepare','train','compare'):
        q=sub.add_parser(stage); q.add_argument('--manifests',type=Path,required=True)
        if stage=='prepare':
            for n in ('index','cache','output'): q.add_argument('--'+n,type=Path,required=True)
        else: q.add_argument('--plan',type=Path,required=True)
        if stage=='train':
            for n in ('cache','checkpoint','output'): q.add_argument('--'+n,type=Path,required=True)
            q.add_argument('--size',type=int,choices=[384,512],required=True)
        if stage=='compare':
            for n in ('d6','run384','run512','report'): q.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    if a.stage=='prepare': return prepare(a)
    record,tr,val=load(a)
    if a.stage=='train':
        if not torch.cuda.is_available(): raise RuntimeError('CUDA required.')
        return train(a,record,tr,val)
    compare(a,val)


if __name__=='__main__': main()
