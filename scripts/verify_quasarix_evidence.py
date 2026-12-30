"""Recompute displayed aggregate metrics from the pinned private development predictions."""
import json
import os
from pathlib import Path
from quasarix.development import index
from quasarix.engine import ROOT, ASSETS, MODEL_HASH, digest, metrics

def main():
    rows=index()
    report=json.loads((ROOT/'docs/evidence/quasarix-development-20261227.json').read_text(encoding='utf-8'))
    if report['test_evaluated']: raise AssertionError('Unexpected test exposure')
    if digest((ASSETS/'d6.onnx').read_bytes())!=MODEL_HASH: raise AssertionError('ONNX hash mismatch')
    checkpoint=Path(os.environ['LOCALAPPDATA'])/'RetinaBench/binary-d6-b1-e6-h1-m4-a4-p3-seed42/best_auc.pt'
    if digest(checkpoint.read_bytes())!='996305c63ebd57baa35dcb78c42e639f4241b8912301d3a54651c7b788992431':
        raise AssertionError('Checkpoint hash mismatch')
    if any(r['prediction']!=int(r['score']>=report['threshold']) for r in rows):
        raise AssertionError('Threshold mismatch')
    actual=metrics(rows)
    expected=report['metrics']
    for key in ('confusion','by_grade','by_source','source_grade','score_histogram'):
        if actual[key]!=expected[key]: raise AssertionError(f'{key} mismatch')
    for key in ('accuracy','sensitivity','specificity','balanced_accuracy','precision','npv','f1','roc_auc','average_precision','brier'):
        if abs(actual[key]-expected[key])>1e-9: raise AssertionError(f'{key} mismatch')
    for key in ('roc','pr','reliability'):
        if len(actual[key])!=len(expected[key]): raise AssertionError(f'{key} length mismatch')
        if key=='reliability':
            for a,b in zip(actual[key],expected[key]):
                if any(abs(a[k]-b[k])>1e-9 for k in a): raise AssertionError(f'{key} mismatch')
        else:
            if any(abs(a-b)>1e-9 for pair,other in zip(actual[key],expected[key]) for a,b in zip(pair,other)):
                raise AssertionError(f'{key} mismatch')
    result={'status':'passed','scope':'Recomputed saved reused-development predictions; no test access',
            'n':len(rows),'confusion':actual['confusion'],'accuracy':actual['accuracy'],
            'roc_auc':actual['roc_auc'],'average_precision':actual['average_precision'],
            'brier':actual['brier'],'onnx_sha256':MODEL_HASH,'checkpoint_sha256':digest(checkpoint.read_bytes()),
            'test_evaluated':False}
    target=ROOT/'docs/evidence/quasarix-metric-qa-20261228.json'
    target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
