"""Find higher-resolution source-ID candidates within train/dev only. No automatic replacement."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import retina_binary as b
from retina_d10_common import read_csv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('manifests','index','report'): p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    if a.report.exists(): raise FileExistsError('Preserve previous report.')
    _,tr,va=b.load_rows(a); allowed={Path(r['relative_path']).stem for r in tr+va}
    lineage=b.pq.read_table(b.LINEAGE,columns=['image_id','origin_group','origin_group_evidence'],
                           filters=[('split','in',['train','val'])]).to_pylist()
    origin={r['image_id']:r['origin_group'] for r in lineage if r['image_id'] in allowed and
            r['origin_group_evidence'] in ('source_annotation_id','source_id_and_aligned_image','exact_sha256_anchor')}
    rows=read_csv(a.index); groups=defaultdict(list)
    for r in rows:
        group=origin.get(Path(r['relative_path']).stem)
        if group and int(r['width']) and int(r['height']): groups[(r['split'],group)].append(r)
    counts=Counter()
    for members in groups.values():
        for r in members:
            edge=min(int(r['width']),int(r['height']))
            if edge>=768: continue
            candidates=[v for v in members if v['source_dataset']!=r['source_dataset'] and v['grade']==r['grade']
                        and min(int(v['width']),int(v['height']))>=768]
            if candidates:
                best=max(candidates,key=lambda v:min(int(v['width']),int(v['height'])))
                counts[(r['split'],r['source_dataset'],best['source_dataset'])]+=1
    result={'candidate_counts':[{'split':s,'source':src,'candidate_source':other,'n':n}
             for (s,src,other),n in sorted(counts.items())], 'test_evaluated':False,
            'note':'Same reviewed origin ID and grade within the same split; candidates require visual and checksum review. No files or labels changed.'}
    a.report.parent.mkdir(parents=True,exist_ok=True)
    with a.report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
