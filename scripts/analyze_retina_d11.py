"""CPU-only D11 evidence review. Uses train/development data, never locked test images."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

import retina_binary as b
import retina_d10_common as c
from run_retina_d10 import GlobalHead, bootstrap, load_plan
from experiment_retina_binary_cheap import read_scores, split_groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('manifests','plan','features','heads','predictions','index','cache','private-output','report'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    if a.private_output.exists() or a.report.exists(): raise FileExistsError('Preserve previous analyses.')
    torch.set_num_threads(1)
    info,rows,full_val=load_plan(a); done=json.loads((a.features/'complete.json').read_text())
    if b.d1.sha(a.index)!=info['index_sha256'] or b.d1.sha(a.heads)!='24979a273ce0793dbed12cc32c9bb65a2a3bc55cb69a6cc650a123fec51480c3':
        raise ValueError('Reviewed native index or D10 heads changed.')
    if done['signature']['cohort']!=info['cohort_sha256'] or b.d1.sha(a.features/'features.npy')!=done['feature_sha256']:
        raise ValueError('Feature provenance mismatch.')
    heads=torch.load(a.heads,map_location='cpu',weights_only=True)
    head=GlobalHead().eval(); head.load_state_dict(heads['global512'],strict=True)
    ids=done['kept_indices']; kept=[rows[i] for i in ids]
    vi=[i for i,r in enumerate(kept) if r['split']=='val']; val=[kept[i] for i in vi]
    features=np.load(a.features/'features.npy',mmap_mode='r')
    with torch.inference_mode():
        scores512=head(torch.from_numpy(np.array(features[[ids[i] for i in vi],5],copy=True))).sigmoid().numpy().astype('float64')
    full_d6=read_scores(a.predictions,full_val); lookup={r['relative_path']:s for r,s in zip(full_val,full_d6)}
    d6=np.array([lookup[r['relative_path']] for r in val]); y=np.array([int(r['label']) for r in val]); grade=np.array([int(r['grade']) for r in val]); groups=np.array([r['group_id'] for r in val])
    cal=split_groups(val); check=~cal
    if set(groups[cal]) & set(groups[check]) or set(grade[check])!={0,1,2,3,4} or set(y[cal])!={0,1}:
        raise ValueError('Invalid development partition.')
    scores={'D6':d6,'global512':scores512}
    thresholds={k:c.specificity_threshold(y[cal],s[cal]) for k,s in scores.items()}
    metrics={k:c.metrics(y[check],grade[check],s[check],thresholds[k]) for k,s in scores.items()}
    matched={k:c.metrics(y[check],grade[check],s[check],c.specificity_threshold(y[check],s[check])) for k,s in scores.items()}
    old=json.loads((a.heads.parent/'report.json').read_text())
    for k in scores:
        for metric in ('accuracy','specificity','roc_auc','grade2_recall'):
            if abs(metrics[k][metric]-old['metrics_on_check'][k][metric])>1e-6:
                raise ValueError('Reconstructed scores do not reproduce the saved pilot.')
    ci=bootstrap(y[check],grade[check],groups[check],{k:s[check] for k,s in scores.items()},thresholds,
                 {'global512_vs_D6':('D6','global512')})
    index=c.read_csv(a.index); expected={r['relative_path'] for r in full_val}
    # Native dimensions are header evidence, not proof of optical resolution.
    counts=defaultdict(Counter)
    for r in index:
        key=(r['split'],r['source_dataset'],r['grade']); cell=counts[key]; cell['n']+=1
        w,h=int(r['width']),int(r['height'])
        cell['header_ge_512' if min(w,h)>=512 else 'header_lt_512' if min(w,h)>0 else 'unavailable']+=1
    # Raw and cached quality proxies for all MMRDR and APTOS development images.
    quality=defaultdict(list); quality_counts=defaultdict(Counter); raw_status=Counter()
    def proxy(im):
        g=np.asarray(ImageOps.grayscale(im).resize((256,256),Image.Resampling.BILINEAR),dtype=np.float32)
        lap=4*g[1:-1,1:-1]-g[:-2,1:-1]-g[2:,1:-1]-g[1:-1,:-2]-g[1:-1,2:]
        return [float(g.mean()),float(g.std()),float(lap.var()),float((g<12).mean())]
    import io
    for r in index:
        if r['split']!='val' or r['source_dataset'] not in ('MMRDR_CFP','APTOS_2019'): continue
        if r['relative_path'] not in expected: raise ValueError('Unexpected development row.')
        source=r['source_dataset']; grade_s=r['grade']; target=int(r['label']); pred=lookup[r['relative_path']]>=.5
        try:
            data=Path(r['raw_path']).read_bytes()
            if hashlib.sha256(data).hexdigest()!=r['raw_sha256']:
                raw_status[(source,'sha_mismatch')]+=1; continue
            with Image.open(io.BytesIO(data)) as im:
                w,h=im.size; im.draft('RGB',(512,512)); raw=ImageOps.exif_transpose(im).convert('RGB'); raw_p=proxy(raw)
            if b.d1.sha(a.cache/r['relative_path']) != next_row_sha[r['relative_path']]:
                raise ValueError('Cache checksum mismatch')
            with Image.open(a.cache/r['relative_path']) as im: cache_p=proxy(im)
        except (OSError,ValueError,Image.DecompressionBombError):
            raw_status[(source,'read_or_cache_error')]+=1; continue
        raw_status[(source,'verified')]+=1
        outcome='correct' if bool(pred)==bool(target) else 'error'
        key=(source,grade_s,outcome); quality[key].append([min(w,h),*raw_p,*cache_p]); quality_counts[(source,grade_s)]['n']+=1
        quality_counts[(source,grade_s)]['errors']+=int(outcome=='error')
    qreport=[]
    for (source,g,outcome),values in sorted(quality.items()):
        med=np.median(np.asarray(values),axis=0)
        names=['native_short_edge','raw_mean','raw_std','raw_laplacian_variance','raw_dark_fraction',
               'cache_mean','cache_std','cache_laplacian_variance','cache_dark_fraction']
        qreport.append({'source':source,'grade':g,'outcome':outcome,'n':len(values),**dict(zip(names,map(float,med)))})
    report={'cohort_sha256':info['cohort_sha256'],'feature_sha256':done['feature_sha256'],
        'heads_sha256':b.d1.sha(a.heads),'D6_predictions_sha256':b.d1.sha(a.predictions),
        'calibration_n':int(cal.sum()),'check_n':int(check.sum()),'metrics_on_check':metrics,
        'descriptive_matched_specificity':matched,'paired_group_bootstrap_95':ci,
        'native_header_counts':[{'split':s,'source':src,'grade':g,**dict(v)} for (s,src,g),v in sorted(counts.items())],
        'raw_quality_status':[{'source':s,'status':st,'n':n} for (s,st),n in sorted(raw_status.items())],
        'quality_medians':qreport,'quality_grade_errors_at_D6_0_5':[{'source':s,'grade':g,**dict(v)} for (s,g),v in sorted(quality_counts.items())],
        'test_evaluated':False,'limitations':['Native file dimensions and SHA identity cannot prove optical detail or absence of upstream resizing.',
          'Header counts include derived sources and missing lineage separately; only direct-source candidates suggest native availability.',
          'Quality proxies are nonclinical, confounded by source and grade, and do not verify labels.',
          'Paired intervals fix calibration thresholds and omit selection and unknown-patient uncertainty.',
          'Check-matched thresholds use check labels for description only.']}
    a.private_output.mkdir(parents=True)
    np.savez_compressed(a.private_output/'development_scores.npz',D6=d6,global512=scores512)
    a.report.parent.mkdir(parents=True,exist_ok=True)
    with a.report.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps({'metrics_on_check':metrics,'paired_group_bootstrap_95':ci,'raw_quality_status':report['raw_quality_status']},indent=2))


if __name__=='__main__':
    # Cache hashes are taken from the pinned train/development manifest.
    import sys
    manifest=Path(sys.argv[sys.argv.index('--manifests')+1])
    with (manifest/'train_val.csv').open(encoding='utf-8',newline='') as f:
        import csv
        next_row_sha={r['relative_path']:r['sha256'] for r in csv.DictReader(f)}
    main()
