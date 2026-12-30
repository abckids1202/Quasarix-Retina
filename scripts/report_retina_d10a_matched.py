"""Descriptive check-set matched specificity for saved D10-A predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
import retina_d10_common as c
from run_retina_d10a import rows_for
from experiment_retina_binary_cheap import read_scores, split_groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('manifests','plan','resolution-plan','run384','run512','report'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    if a.report.exists(): raise FileExistsError('Preserve previous report.')
    _,val=rows_for(a); check=~split_groups(val)
    y=np.array([int(r['label']) for r in val])[check]
    grade=np.array([int(r['grade']) for r in val])[check]
    if set(y)!={0,1} or not {1,2}.issubset(set(grade)): raise ValueError('Insufficient check strata.')
    result={}
    for size,path in [(384,a.run384),(512,a.run512)]:
        score=read_scores(path/'predictions.csv',val)[check]
        result[str(size)]=c.metrics(y,grade,score,c.specificity_threshold(y,score,.95))
    out={'descriptive_check_matched_specificity':result,'target_specificity':.95,'test_evaluated':False,
         'note':'Thresholds use check labels for descriptive comparison only. Use the calibration-only comparison for operating-point decisions.'}
    a.report.parent.mkdir(parents=True,exist_ok=True)
    with a.report.open('x',encoding='utf-8') as f: json.dump(out,f,indent=2); f.write('\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__': main()
