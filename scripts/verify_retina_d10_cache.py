"""Verify standardized cache bytes for the planned train/development cohort only."""
import argparse
import json
from pathlib import Path
import retina_binary as b
from run_retina_d10 import load_plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('manifests','plan','cache','report'): p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    if a.report.exists(): raise FileExistsError('Preserve previous verification.')
    info,rows,_=load_plan(a)
    for r in rows:
        if b.d1.sha(a.cache/r['relative_path'])!=r['_cache_sha256']:
            raise ValueError('Standardized cache SHA-256 mismatch.')
    result={'status':'passed','rows':len(rows),'cohort_sha256':info['cohort_sha256'],
            'manifest_sha256':info['manifest_sha256'],'test_evaluated':False}
    a.report.parent.mkdir(parents=True,exist_ok=True)
    with a.report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
