import hashlib
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score

import retina_d10_common as c
from run_retina_d10 import MilHead, fit_head, bootstrap, weighted_auc
import run_retina_d10 as runner


class D10Tests(unittest.TestCase):
    def test_group_sampling(self):
        rows=[{'group_id':str(i//2),'source_dataset':'s','grade':str((i//2)%5),
               'relative_path':str(i)} for i in range(200)]
        selected=c.grouped_sample(rows,50,42)
        self.assertEqual(selected,c.grouped_sample(rows,50,42))
        self.assertTrue(all(sum(r['group_id']==g for r in selected)==2 for g in {r['group_id'] for r in selected}))

    def test_native_frame_and_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'synthetic.png'; im=Image.new('RGB',(1024,1024));
            ImageDraw.Draw(im).ellipse((20,20,1004,1004),fill=(130,75,40)); im.save(path)
            row={'raw_path':str(path),'raw_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            self.assertEqual(c.native_frame(row).size,(768,768))
            with self.assertRaises(ValueError): c.native_frame({**row,'raw_sha256':'bad'})

    def test_specificity_ties(self):
        y=np.array([0,0,0,0,1]); s=np.array([.2,.5,.5,.8,.9],dtype=np.float32)
        t=c.specificity_threshold(y,s,.75)
        self.assertLessEqual(np.sum(s.astype('float64')[y==0]>=t),1)

    def test_mil_and_weighted_auc(self):
        torch.set_num_threads(1); torch.manual_seed(1)
        x=torch.randn(32,5,1280); model=MilHead().eval()
        perm=x[:,[0,4,2,1,3]]
        self.assertTrue(torch.allclose(model(x),model(perm),atol=1e-6))
        y=torch.tensor([float(i%2) for i in range(32)])
        self.assertEqual(fit_head('mil',x,y,np.arange(32),42)(x).shape,(32,))
        truth=np.array([0,1,1,0]); scores=np.array([.1,.5,.5,.8]); weights=np.array([2.,3.,1.,4.])
        self.assertAlmostEqual(weighted_auc(truth,scores,weights),roc_auc_score(truth,scores,sample_weight=weights))

    def test_paired_bootstrap_identity(self):
        y=np.array([0,0,1,1,0,1]); grade=np.array([0,1,2,3,1,2]); s=np.array([.1,.4,.6,.8,.2,.7])
        ci=bootstrap(y,grade,np.arange(6),{'a':s,'b':s},{'a':.5,'b':.5},{'b-a':('a','b')},draws=50)
        self.assertTrue(all(v==[0.,0.] for v in ci['b-a'].values()))

    def test_synthetic_report_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); features=root/'features'; features.mkdir()
            rows=[]
            for split,n in [('train',50),('val',150)]:
                for i in range(n):
                    g=i%5
                    rows.append({'split':split,'grade':str(g),'label':str(int(g>=2)),
                        'group_id':split+str(i),'source_dataset':'synthetic','relative_path':split+str(i)})
            np.save(features/'features.npy',np.random.default_rng(42).normal(size=(len(rows),6,1280)).astype('float32'))
            (features/'complete.json').write_text(json.dumps({'signature':{'cohort':'test'},
                'feature_sha256':runner.b.d1.sha(features/'features.npy'),'kept_indices':list(range(len(rows))),
                'counts':{'train':50,'val':150}}))
            a=SimpleNamespace(features=features,output=root/'out',predictions=root/'unused.csv',seed=42)
            (root/'unused.csv').write_text('synthetic')
            with patch.object(runner,'load_plan',return_value=({'cohort_sha256':'test'},rows,rows[50:])), \
                 patch.object(runner,'read_scores',return_value=np.linspace(0,1,150)), \
                 contextlib.redirect_stdout(io.StringIO()):
                runner.train(a)
            report=json.loads((root/'out'/'report.json').read_text())
            self.assertFalse(report['test_evaluated'])
            self.assertEqual(set(report['metrics_on_check']),{'global384','mil','global512','D6'})


if __name__=='__main__': unittest.main()
