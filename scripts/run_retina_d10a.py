"""Optional bounded resolution fine-tune. Manual stages only; no locked test access."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import retina_binary as b
import retina_d10_common as c
from run_retina_d10 import load_plan, bootstrap, atomic_json
from experiment_retina_binary_cheap import read_scores, split_groups


def prepare(a):
    info, rows, _ = load_plan(a)
    if a.output.exists(): raise FileExistsError('Preserve the previous resolution plan.')
    selected=[]
    for split, count in [('train',512),('val',256)]:
        selected += c.grouped_sample([r for r in rows if r['split']==split], count, 42)
    bad=set()
    for i,r in enumerate(selected):
        if c.native_frame(r) is None: bad.add(r['group_id'])
    kept=[r['relative_path'] for r in selected if r['group_id'] not in bad]
    counts={s:sum(r['split']==s and r['relative_path'] in set(kept) for r in selected) for s in ('train','val')}
    if counts['train']<350 or counts['val']<150: raise ValueError('Insufficient verified native coverage.')
    a.output.mkdir(parents=True); atomic_json(a.output/'plan.json', {'parent_cohort':info['cohort_sha256'],
        'paths':kept,'counts':counts,'excluded_groups':len(bad),'test_evaluated':False})
    print(json.dumps(counts))


def rows_for(a):
    info, rows, full_val=load_plan(a)
    plan=json.loads((a.resolution_plan/'plan.json').read_text(encoding='utf-8'))
    if plan['parent_cohort']!=info['cohort_sha256']: raise ValueError('Parent cohort changed.')
    lookup={r['relative_path']:r for r in rows}; selected=[lookup[p] for p in plan['paths']]
    if len(set(plan['paths']))!=len(selected): raise ValueError('Duplicate resolution rows.')
    return [r for r in selected if r['split']=='train'], [r for r in selected if r['split']=='val']


def model_optimizer(a, manifest_sha):
    if b.d1.sha(a.checkpoint)!=c.D6_SHA: raise ValueError('D6 checkpoint mismatch.')
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if state['signature']['manifest_sha256']!=manifest_sha or state['signature']['init_sha256']!=b.INIT_SHA:
        raise ValueError('D6 provenance mismatch.')
    model=b.Model(1); model.load_state_dict(state['model']); model.to('cuda')
    for p in model.backbone.features.parameters(): p.requires_grad=False
    last=[p for block in list(model.backbone.features.children())[-2:] for p in block.parameters()]
    for p in last: p.requires_grad=True
    b.stage_mode(model,True)
    opt=torch.optim.AdamW([{'params':model.backbone.classifier.parameters(),'lr':1e-4},
                            {'params':last,'lr':1e-5}],weight_decay=1e-4)
    return model,opt


def settings(a, size):
    return argparse.Namespace(cache=a.cache,size=size,seed=42,batch=2,workers=1,device='cuda',allow_cpu=False)


def benchmark(a, train, manifest_sha):
    if a.report.exists(): raise FileExistsError('Preserve the previous benchmark.')
    out={}
    for size in (384,512):
        args=settings(a,size); b.setup(args); model,opt=model_optimizer(a,manifest_sha)
        if len(train)<24: raise ValueError('Benchmark requires 24 training rows.')
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); startup=time.monotonic(); start=None
        opt.zero_grad(set_to_none=True)
        for step,(x,y,_) in enumerate(b.loader(train[:24],args,False),1):
            x=x.cuda(); y=y.cuda().float()
            loss=F.binary_cross_entropy_with_logits(model(x).reshape(-1).float(),y)
            if not torch.isfinite(loss): raise ValueError('Non-finite benchmark loss.')
            (loss/4).backward()
            if step%4==0: opt.step(); opt.zero_grad(set_to_none=True)
            if step==4:
                torch.cuda.synchronize(); start=time.monotonic(); startup=start-startup
        torch.cuda.synchronize(); elapsed=time.monotonic()-start; rate=16/elapsed
        out[str(size)]={'warmup_images':8,'timed_images':16,'startup_and_warmup_seconds':startup,
                        'seconds_timed':elapsed,'images_per_second':rate,
                        'estimated_training_seconds':len(train)/rate,
                        'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20}
        del model,opt,x,y,loss
    report={'device':torch.cuda.get_device_name(0),'batch':2,'precision':'fp32','sizes':out,
        'scope':'Disposable 24-training-image forward/backward/AdamW probe per size, 8 warmup and 16 timed. Training estimate excludes startup, validation and checkpoint I/O; short sample varies.',
        'test_evaluated':False}
    a.report.parent.mkdir(parents=True,exist_ok=True); atomic_json(a.report,report); print(json.dumps(report,indent=2))


def train(a, tr, val, manifest_sha):
    args=settings(a,a.size); b.setup(args); model,opt=model_optimizer(a,manifest_sha)
    sig={'experiment':'d10a-one-epoch-v1','runner':b.d1.sha(__file__),'common':b.d1.sha(c.__file__),
         'plan':b.d1.sha(a.resolution_plan/'plan.json'),'manifest':manifest_sha,'checkpoint':c.D6_SHA,
         'size':a.size,'batch':2,'accumulate':4,'seed':42,'head_lr':1e-4,'fine_lr':1e-5}
    a.output.mkdir(parents=True,exist_ok=True); latest=a.output/'latest.pt'
    if not latest.exists() and any(a.output.iterdir()): raise ValueError('Preserve existing output.')
    seen=0
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=True)
        if state['signature']!=sig: raise ValueError('Resume signature mismatch.')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        seen=state['seen']; b.d1.restore_rng(state['rng'],True)
    if seen%8 and seen!=len(tr): raise ValueError('Invalid optimizer boundary.')
    def save():
        b.d1.save(latest,{'signature':sig,'model':model.state_dict(),'optimizer':opt.state_dict(),
                          'seen':seen,'rng':b.d1.rng_state(True)})
    if not latest.exists(): save()
    opt.zero_grad(set_to_none=True)
    if seen<len(tr):
        for x,y,_ in b.loader(tr,args,True,0,seen):
            group_size=min(8,len(tr)-(seen//8)*8)
            loss=F.binary_cross_entropy_with_logits(model(x.cuda()).reshape(-1).float(),y.cuda().float())
            if not torch.isfinite(loss): raise ValueError('Non-finite training loss.')
            (loss*len(y)/group_size).backward(); seen+=len(y)
            if seen%8==0 or seen==len(tr):
                opt.step(); opt.zero_grad(set_to_none=True)
                if seen%64==0 or seen==len(tr): save()
    result=b.evaluate(model,val,args,predictions=a.output/'predictions.csv')
    atomic_json(a.output/'metrics.json',{'signature':sig,'validation':result,'test_evaluated':False})
    print(f"D10-A {a.size}: val AUC={result['roc_auc']:.4f}")


def compare(a, val):
    if a.report.exists(): raise FileExistsError('Preserve previous comparison.')
    scores={str(size):read_scores(path/'predictions.csv',val) for size,path in [(384,a.run384),(512,a.run512)]}
    y=np.array([int(r['label']) for r in val]); grade=np.array([int(r['grade']) for r in val]); groups=np.array([r['group_id'] for r in val])
    cal=split_groups(val); check=~cal
    if set(grade[check])!={0,1,2,3,4} or set(y[cal])!={0,1}: raise ValueError('Insufficient evaluation strata.')
    thresholds={k:c.specificity_threshold(y[cal],s[cal]) for k,s in scores.items()}
    metrics={k:c.metrics(y[check],grade[check],s[check],thresholds[k]) for k,s in scores.items()}
    ci=bootstrap(y[check],grade[check],groups[check],{k:s[check] for k,s in scores.items()},thresholds,{'512_vs_384':('384','512')})
    out={'metrics_on_check':metrics,'thresholds_calibration_only':thresholds,'paired_group_bootstrap_95':ci,
         'calibration_n':int(cal.sum()),'check_n':int(check.sum()),'test_evaluated':False,
         'limitations':'One short fine-tune on standardized 512 cache; reused development and small grade counts limit inference.'}
    a.report.parent.mkdir(parents=True,exist_ok=True); atomic_json(a.report,out); print(json.dumps(out,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='stage',required=True)
    for stage in ('prepare','benchmark','train','compare'):
        q=sub.add_parser(stage)
        for n in ('manifests','plan'): q.add_argument('--'+n,type=Path,required=True)
        if stage=='prepare': q.add_argument('--output',type=Path,required=True)
        else: q.add_argument('--resolution-plan',type=Path,required=True)
        if stage in ('benchmark','train'):
            for n in ('cache','checkpoint'): q.add_argument('--'+n,type=Path,required=True)
        if stage=='benchmark': q.add_argument('--report',type=Path,required=True)
        if stage=='train':
            q.add_argument('--size',type=int,choices=[384,512],required=True); q.add_argument('--output',type=Path,required=True)
        if stage=='compare':
            for n in ('run384','run512','report'): q.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    if a.stage=='prepare': return prepare(a)
    info,_,_=load_plan(a); tr,val=rows_for(a)
    if a.stage in ('benchmark','train') and not torch.cuda.is_available(): raise RuntimeError('CUDA required.')
    if a.stage=='benchmark': benchmark(a,tr,info['manifest_sha256'])
    elif a.stage=='train': train(a,tr,val,info['manifest_sha256'])
    else: compare(a,val)


if __name__=='__main__': main()
