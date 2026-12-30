"""D10 pilot stages: plan, benchmark, extract, train. No locked-test entry point."""
import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import retina_binary as b
import retina_d10_common as c
from experiment_retina_binary_cheap import read_scores, split_groups

VIEWS = ('global384', 'patch00', 'patch01', 'patch10', 'patch11', 'global512')
PRIMARY_SOURCES = {'APTOS_2019','EyePACS','MMRDR_CFP'}


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    c.write_json(tmp, value); os.replace(tmp, path)


def plan(a):
    if a.output.exists():
        raise FileExistsError('Preserve the previous plan; use a new output directory.')
    rows = c.read_csv(a.index)
    record, train, val = b.load_rows(a)
    expected = {r['relative_path']: r for r in train + val}
    lineage = {r['image_id']: r for r in b.pq.read_table(b.LINEAGE, columns=['image_id','raw_path','sha256'],
                filters=[('split','in',['train','val'])]).to_pylist()}
    if len(rows) != len(expected) or len({r['relative_path'] for r in rows}) != len(rows):
        raise ValueError('Native index membership mismatch.')
    for r in rows:
        orig = expected.get(r['relative_path'])
        if not orig or any(r[k] != str(orig[k]) for k in ('split','grade','label','source_dataset','group_id')):
            raise ValueError('Native index differs from the reviewed manifest.')
        if r['status'] == 'native_ge_768':
            source = lineage.get(Path(r['relative_path']).stem)
            if not source or r['raw_path'] != source['raw_path'] or r['raw_sha256'] != source['sha256']:
                raise ValueError('Native index differs from reviewed raw lineage.')
    eligible = [r for r in rows if r['status'] == 'native_ge_768' and min(int(r['width']),int(r['height'])) >= a.min_edge]
    if a.primary_only:
        eligible = [r for r in eligible if r['source_dataset'] in PRIMARY_SOURCES]
    chosen = []
    for split, target in [('train', a.train_count), ('val', a.val_count)]:
        chosen += c.grouped_sample([r for r in eligible if r['split'] == split], target, a.seed)
    if {r['group_id'] for r in chosen if r['split']=='train'} & {r['group_id'] for r in chosen if r['split']=='val'}:
        raise ValueError('Group overlap.')
    a.output.mkdir(parents=True)
    with (a.output/'cohort.csv').open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(chosen)
    info = {'manifest_sha256': record['train_val_sha256'], 'index_sha256': b.d1.sha(a.index),
        'cohort_sha256': b.d1.sha(a.output/'cohort.csv'), 'seed': a.seed, 'min_edge': a.min_edge,
        'requested': {'train': a.train_count, 'val': a.val_count},
        'source_policy': 'direct_source_candidates' if a.primary_only else 'all_reviewed_sources',
        'actual': {s: sum(r['split']==s for r in chosen) for s in ('train','val')},
        'strata': dict(__import__('collections').Counter(r['split']+'|'+r['source_dataset']+'|'+r['grade'] for r in chosen)),
        'test_evaluated': False, 'note': 'Only eligible members of each known group are sampled together.'}
    c.write_json(a.output/'plan.json', info); print(json.dumps(info['actual']))


def load_plan(a):
    info = json.loads((a.plan/'plan.json').read_text(encoding='utf-8'))
    if b.d1.sha(a.plan/'cohort.csv') != info['cohort_sha256']:
        raise ValueError('Cohort checksum mismatch.')
    record, train, val = b.load_rows(a)
    if record['train_val_sha256'] != info['manifest_sha256']:
        raise ValueError('Manifest changed.')
    rows = c.read_csv(a.plan/'cohort.csv')
    expected = {r['relative_path']: r for r in train+val}
    for r in rows:
        o = expected.get(r['relative_path'])
        if not o or any(r[k] != str(o[k]) for k in ('split','grade','label','source_dataset','group_id')):
            raise ValueError('Invalid cohort membership.')
        r['_cache_sha256'] = o['sha256']
    return info, rows, val


@torch.inference_mode()
def views(row, a, features):
    if b.d1.sha(a.cache/row['relative_path']) != row['_cache_sha256']:
        raise ValueError('Standardized cache SHA-256 mismatch.')
    frame = c.native_frame(row)
    if frame is None:
        return None
    from PIL import Image
    with Image.open(a.cache/row['relative_path']) as im:
        global_image = im.convert('RGB')
    parts = [frame.crop((x,y,x+384,y+384)) for y in (0,384) for x in (0,384)]
    return np.stack([c.feature(features, global_image, 384, 'cuda'),
        *(c.feature(features, p, 384, 'cuda') for p in parts),
        c.feature(features, global_image, 512, 'cuda')])


def benchmark(a):
    if a.report.exists():
        raise FileExistsError('Preserve benchmark report.')
    info, rows, _ = load_plan(a)
    features = c.encoder(a.checkpoint, info['manifest_sha256'], 'cuda')
    train = [r for r in rows if r['split']=='train']
    # Stable shuffled order avoids timing only the first source.
    train.sort(key=lambda r: hashlib.sha256(('bench|'+r['relative_path']).encode()).digest())
    torch.cuda.reset_peak_memory_stats(); times, rejected = [], 0
    for r in train[:a.limit]:
        torch.cuda.synchronize(); start = time.monotonic()
        v = views(r, a, features); torch.cuda.synchronize()
        if v is None: rejected += 1
        else: times.append(time.monotonic()-start)
    if not times:
        raise ValueError('No usable benchmark frames.')
    per = float(np.mean(times[1:] if len(times)>1 else times))
    report = {'batch': 1, 'device': torch.cuda.get_device_name(0), 'valid': len(times), 'rejected': rejected,
        'seconds_per_image': per, 'p90_seconds': float(np.quantile(times, .9)),
        'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
        'estimated_extraction_hours': per*len(rows)/3600, 'planned_rows': len(rows),
        'estimated_feature_mib': len(rows)*len(VIEWS)*1280*4/2**20,
        'scope': 'Training originals only; includes checksum, decode, preprocessing and all six views. Excludes head training and evaluation. Short sample estimate.',
        'cohort_sha256': info['cohort_sha256'], 'test_evaluated': False}
    if report['estimated_feature_mib'] <= 0: raise ValueError('Invalid estimate.')
    a.report.parent.mkdir(parents=True, exist_ok=True)
    with a.report.open('x', encoding='utf-8') as f: json.dump(report, f, indent=2); f.write('\n')
    print(json.dumps(report, indent=2))


def extract(a):
    info, rows, _ = load_plan(a)
    signature = {'cohort': info['cohort_sha256'], 'manifest': info['manifest_sha256'], 'encoder': c.D6_SHA,
        'runner': b.d1.sha(__file__), 'common': b.d1.sha(c.__file__), 'views': list(VIEWS)}
    a.output.mkdir(parents=True, exist_ok=True)
    state_path = a.output/'progress.json'; array_path = a.output/'features.npy'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['signature'] != signature: raise ValueError('Extraction signature mismatch.')
        arr = np.lib.format.open_memmap(array_path, mode='r+')
    else:
        if any(a.output.iterdir()): raise ValueError('Incomplete extraction directory; preserve it.')
        arr = np.lib.format.open_memmap(array_path, mode='w+', dtype='float32', shape=(len(rows),len(VIEWS),1280))
        state = {'signature': signature, 'cursor': 0, 'invalid_groups': [], 'invalid_rows': 0}
        arr.flush(); atomic_json(state_path, state)
    features = c.encoder(a.checkpoint, info['manifest_sha256'], 'cuda')
    bad = set(state['invalid_groups'])
    for i in range(state['cursor'], len(rows)):
        try:
            v = views(rows[i], a, features)
        except (OSError, ValueError) as e:
            # Changed originals are never silently quarantined.
            raise RuntimeError(f'Original verification or decode failed at cohort index {i}') from e
        if v is None:
            bad.add(rows[i]['group_id']); state['invalid_rows'] += 1; arr[i] = 0
        else:
            if v.shape != (6,1280) or not np.isfinite(v).all(): raise ValueError('Invalid feature shape/value.')
            arr[i] = v
        if (i+1) % 16 == 0 or i+1 == len(rows):
            arr.flush(); state.update(cursor=i+1, invalid_groups=sorted(bad)); atomic_json(state_path,state)
            if (i+1) % 256 == 0 or i+1 == len(rows): print(f'Extracted {i+1:,}/{len(rows):,}', flush=True)
    kept = [i for i,r in enumerate(rows) if r['group_id'] not in bad]
    counts = {s: sum(rows[i]['split']==s for i in kept) for s in ('train','val')}
    if counts['train'] < 2000 or counts['val'] < 1000:
        raise ValueError(f'Insufficient native-crop coverage {counts}; preserve extraction for review.')
    summary = {'signature': signature, 'kept_indices': kept, 'counts': counts,
        'excluded_groups': len(bad), 'invalid_rows': state['invalid_rows'],
        'feature_sha256': b.d1.sha(array_path), 'test_evaluated': False}
    atomic_json(a.output/'complete.json', summary)


class GlobalHead(nn.Module):
    def __init__(self):
        super().__init__(); self.net = nn.Sequential(nn.Linear(1280,256),nn.ReLU(),nn.Linear(256,1))
    def forward(self, x): return self.net(x).reshape(-1)


class MilHead(nn.Module):
    def __init__(self):
        super().__init__(); self.global_proj=nn.Linear(1280,128); self.local_proj=nn.Linear(1280,128)
        self.attention=nn.Sequential(nn.Linear(128,64),nn.Tanh(),nn.Linear(64,1))
        self.classifier=nn.Linear(256,1)
    def forward(self, x):
        g=F.relu(self.global_proj(x[:,0])); local=F.relu(self.local_proj(x[:,1:5]))
        w=self.attention(local).softmax(1); pooled=(w*local).sum(1)
        return self.classifier(torch.cat((g,pooled),1)).reshape(-1)


def fit_head(kind, x, y, train_idx, seed):
    torch.manual_seed(seed); model = MilHead() if kind=='mil' else GlobalHead()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    rng = np.random.default_rng(seed)
    for _ in range(20):
        for ids in np.array_split(rng.permutation(train_idx), max(1,math.ceil(len(train_idx)/64))):
            opt.zero_grad(set_to_none=True)
            loss=F.binary_cross_entropy_with_logits(model(x[ids]), y[ids]); loss.backward(); opt.step()
    return model.eval()


def weighted_auc(y, s, weight):
    order=np.argsort(s, kind='stable'); ys=y[order]; ss=s[order]; w=weight[order]
    starts=np.r_[0,np.flatnonzero(np.diff(ss))+1]
    pos=np.add.reduceat(w*ys,starts); neg=np.add.reduceat(w*(1-ys),starts)
    return float(np.sum(pos*(np.cumsum(neg)-.5*neg))/(pos.sum()*neg.sum()))


def bootstrap(y, grade, groups, scores, thresholds, pairs, draws=1000):
    _, inv=np.unique(groups,return_inverse=True); n=int(inv.max())+1; rng=np.random.default_rng(42)
    result={name:[] for name in pairs}
    def values(s,t,w):
        pred=s>=t; p=w[y==1].sum(); neg=w[y==0].sum()
        g1=w[grade==1].sum(); g2=w[grade==2].sum()
        if min(p,neg,g1,g2)<=0: return None
        sens=w[(y==1)&pred].sum()/p; spec=w[(y==0)&~pred].sum()/neg
        return np.array([(w[pred==y]).sum()/w.sum(),sens,spec,(sens+spec)/2,
            weighted_auc(y,s,w),w[(grade==1)&pred].sum()/g1,w[(grade==2)&pred].sum()/g2])
    for _ in range(draws):
        w=np.bincount(rng.integers(n,size=n),minlength=n)[inv]
        vals={k:values(s,thresholds[k],w) for k,s in scores.items()}
        if any(v is None for v in vals.values()): continue
        for name,(base,cand) in pairs.items(): result[name].append(vals[cand]-vals[base])
    names=('accuracy','sensitivity','specificity','balanced_accuracy','roc_auc','grade1_fpr','grade2_recall')
    return {k:{m: np.quantile(np.asarray(v)[:,j],[.025,.975]).tolist() for j,m in enumerate(names)}
            for k,v in result.items() if v}


def train(a):
    info, rows, full_val=load_plan(a)
    done=json.loads((a.features/'complete.json').read_text(encoding='utf-8'))
    if done['signature']['cohort'] != info['cohort_sha256'] or b.d1.sha(a.features/'features.npy') != done['feature_sha256']:
        raise ValueError('Feature cache checksum mismatch.')
    if a.output.exists(): raise FileExistsError('Preserve prior pilot output.')
    ids=done['kept_indices']; kept=[rows[i] for i in ids]
    if len({r['group_id'] for r in kept if r['split']=='train'} & {r['group_id'] for r in kept if r['split']=='val'}):
        raise ValueError('Group overlap.')
    torch.set_num_threads(1)
    arr=np.array(np.load(a.features/'features.npy',mmap_mode='r')[ids],copy=True)
    if not np.isfinite(arr).all(): raise ValueError('Invalid cached features.')
    x=torch.from_numpy(arr); y=torch.tensor([float(r['label']) for r in kept]); tr=np.array([i for i,r in enumerate(kept) if r['split']=='train'])
    vi=np.array([i for i,r in enumerate(kept) if r['split']=='val']); val=[kept[i] for i in vi]
    if len(set(y[tr].tolist())) != 2: raise ValueError('Both training classes required.')
    scores={}; heads={}
    for name,kind,features in [('global384','global',x[:,0]),('mil','mil',x[:,:5]),('global512','global',x[:,5])]:
        model=fit_head(kind,features,y,tr,a.seed)
        with torch.inference_mode(): scores[name]=model(features[vi]).sigmoid().numpy()
        heads[name]=model.state_dict()
    full_scores=read_scores(a.predictions,full_val); lookup={r['relative_path']:s for r,s in zip(full_val,full_scores)}
    scores['D6']=np.array([lookup[r['relative_path']] for r in val])
    truth=np.array([int(r['label']) for r in val]); grade=np.array([int(r['grade']) for r in val]); groups=np.array([r['group_id'] for r in val])
    cal=split_groups(val); check=~cal
    if set(groups[cal]) & set(groups[check]) or set(truth[cal]) != {0,1} or set(truth[check]) != {0,1}:
        raise ValueError('Invalid development calibration/check split.')
    if set(grade[check]) != {0,1,2,3,4}: raise ValueError('Check partition requires all five grades.')
    scores={k:np.asarray(s,dtype=np.float64) for k,s in scores.items()}
    thresholds={k:c.specificity_threshold(truth[cal],s[cal],.95) for k,s in scores.items()}
    result={k:c.metrics(truth[check],grade[check],s[check],thresholds[k]) for k,s in scores.items()}
    matched={k:c.metrics(truth[check],grade[check],s[check],
                         c.specificity_threshold(truth[check],s[check],.95)) for k,s in scores.items()}
    by_source_grade={}
    check_rows=[r for r,ok in zip(val,check) if ok]
    for name,s in scores.items():
        cells={}
        for r,score in zip(check_rows,s[check]):
            key=r['source_dataset']+'|'+r['grade']
            cell=cells.setdefault(key,{'n':0,'tp':0,'tn':0,'fp':0,'fn':0})
            pred=score>=thresholds[name]; target=int(r['label']); cell['n']+=1
            cell['tp' if pred and target else 'fp' if pred else 'fn' if target else 'tn']+=1
        by_source_grade[name]=cells
    pairs={'mil_vs_global384':('global384','mil'),'global512_vs_global384':('global384','global512'), 'mil_vs_D6':('D6','mil')}
    ci=bootstrap(truth[check],grade[check],groups[check],{k:s[check] for k,s in scores.items()},thresholds,pairs)
    base, candidate=result['global384'],result['mil']; delta=ci.get('mil_vs_global384',{}).get('grade2_recall',[None,None])
    gates={'grade2_gain_at_least_2pp': candidate['grade2_recall']-base['grade2_recall'] >= .02,
        'grade2_ci_lower_above_zero': delta[0] is not None and delta[0]>0,
        'specificity_drop_at_most_1pp': candidate['specificity'] >= base['specificity']-.01,
        'grade1_fpr_increase_at_most_2pp': candidate['grade1_fpr'] <= base['grade1_fpr']+.02,
        'auc_non_decreasing': candidate['roc_auc'] >= base['roc_auc'],
        'grade2_not_below_D6': candidate['grade2_recall'] >= result['D6']['grade2_recall'],
        'auc_not_below_D6': candidate['roc_auc'] >= result['D6']['roc_auc']}
    report={'decision': 'GO_FOR_REVIEW' if all(gates.values()) else 'NO_GO', 'gates':gates,
        'head_config':{'seed':a.seed,'epochs':20,'batch':64,'optimizer':'AdamW','lr':.001,'weight_decay':.01},
        'runner_sha256':b.d1.sha(__file__),'common_sha256':b.d1.sha(c.__file__),'D6_checkpoint_sha256':c.D6_SHA,
        'counts':done['counts'], 'calibration_n':int(cal.sum()), 'check_n':int(check.sum()),
        'target_specificity':.95, 'metrics_on_check':result,
        'descriptive_check_matched_specificity':matched, 'source_grade_counts_on_check':by_source_grade,
        'paired_group_bootstrap_95':ci,
        'thresholds_calibration_only':thresholds, 'feature_sha256':done['feature_sha256'],
        'cohort_sha256':info['cohort_sha256'], 'D6_prediction_sha256':b.d1.sha(a.predictions),
        'test_evaluated':False, 'limitations':['Reused development; thresholds fixed on calibration, actual check specificity may differ.',
          'Bootstrap omits threshold uncertainty and unknown patient links.','Native-eligible subset is source-biased; D6 was trained on these training rows.',
          'Descriptive matched-specificity thresholds use check labels and cannot be deployed; promotion uses calibration-only thresholds.',
          'GO_FOR_REVIEW permits human review of a fine-tune proposal only. No fine-tuning is launched.']}
    a.output.mkdir(parents=True); torch.save(heads,a.output/'heads.pt'); c.write_json(a.output/'report.json',report)
    print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='stage',required=True)
    q=sub.add_parser('plan')
    for n in ('manifests','index','output'): q.add_argument('--'+n,type=Path,required=True)
    q.add_argument('--train-count',type=int,default=3000); q.add_argument('--val-count',type=int,default=1500)
    q.add_argument('--min-edge',type=int,default=1024); q.add_argument('--seed',type=int,default=42)
    q.add_argument('--primary-only',action='store_true',help='Exclude derived and alias sources from native-resolution candidates.')
    for stage in ('benchmark','extract','train'):
        q=sub.add_parser(stage)
        for n in ('manifests','plan'): q.add_argument('--'+n,type=Path,required=True)
        if stage in ('benchmark','extract'):
            for n in ('cache','checkpoint'): q.add_argument('--'+n,type=Path,required=True)
            q.add_argument('--'+('report' if stage=='benchmark' else 'output'),type=Path,required=True)
            if stage=='benchmark': q.add_argument('--limit',type=int,default=12)
        else:
            for n in ('features','predictions','output'): q.add_argument('--'+n,type=Path,required=True)
            q.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.stage in ('benchmark','extract') and not torch.cuda.is_available(): raise RuntimeError('CUDA required.')
    if a.stage=='benchmark' and not 2 <= a.limit <= 32: raise ValueError('Benchmark limit must be 2-32.')
    if a.stage=='plan' and (a.min_edge<768 or not 2000<=a.train_count<=5000 or not 1000<=a.val_count<=2500):
        raise ValueError('Pilot count or native size outside allowed bounds.')
    {'plan':plan,'benchmark':benchmark,'extract':extract,'train':train}[a.stage](a)


if __name__=='__main__': main()
