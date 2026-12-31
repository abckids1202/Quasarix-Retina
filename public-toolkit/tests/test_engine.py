import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quasarix_eval.engine import calculate, parse_csv, report


class EngineTests(unittest.TestCase):
    def test_known_answer_and_sklearn(self):
        from sklearn.metrics import (accuracy_score, balanced_accuracy_score, roc_auc_score,
                                     average_precision_score, brier_score_loss, f1_score,
                                     precision_score, recall_score, confusion_matrix)
        data = b"id,grade,score,group\na,0,.1,a\nb,1,.5,b\nc,2,.5,c\nd,4,.9,d\n"
        m = calculate(parse_csv(data))
        y, s, p = [0, 0, 1, 1], [.1, .5, .5, .9], [0, 1, 1, 1]
        self.assertEqual(m["confusion"], [[1, 1], [0, 2]])
        self.assertEqual(m["confusion"], confusion_matrix(y, p, labels=[0, 1]).tolist())
        for key, expected in (("accuracy", accuracy_score(y, p)), ("balanced_accuracy", balanced_accuracy_score(y, p)),
                              ("roc_auc", roc_auc_score(y, s)), ("average_precision", average_precision_score(y, s)),
                              ("brier", brier_score_loss(y, s)), ("f1", f1_score(y, p)),
                              ("precision", precision_score(y, p)), ("sensitivity", recall_score(y, p)),
                              ("specificity", recall_score([1-v for v in y], [1-v for v in p]))):
            self.assertAlmostEqual(m[key], expected)

    def test_empty_single_and_missing(self):
        empty = report(b"id,grade,score\n")
        self.assertIsNone(empty["metrics"]["accuracy"])
        one = report(b"id,grade,score\na,0,.1\nb,,.3\nc,2,\n")
        self.assertIsNone(one["metrics"]["roc_auc"])
        self.assertEqual(one["metrics"]["excluded"], 2)
        self.assertEqual(one["accuracy_interval"]["status"], "unavailable")

    def test_invalid(self):
        for data in (b"id,grade,score\na,2,nan", b"id,grade,score\na,5,.3",
                     b"id,grade,score\na,2,1.1", b"id,grade,score\na,2,.2\na,3,.3",
                     b'id,grade,score\n"a,2,.2', b"id,grade,score\na,2,.2,extra",
                     b"id,grade,score,score\na,2,.2,.3", b"id,grade,score\n\xff",
                     b'id,grade,score\na"b,2,.3', b"id,grade,score\na,2,0_1"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                report(data)
        with self.assertRaises(ValueError):
            report(b"id,grade,score,score2\na,2,.2,\nb,1,.3,.4")
        with self.assertRaises(ValueError):
            report(b"id,grade,score\n", draws=0)

    def test_group_intervals_single_class(self):
        r = report(b"id,grade,score,group\na,0,.1,a\nb,1,.9,b\n", draws=100)
        intervals = r["accuracy_interval"]["metric_intervals"]
        self.assertEqual(intervals["accuracy"]["valid_draws"], 100)
        self.assertIsNone(intervals["sensitivity"]["interval"])
        self.assertEqual(intervals["sensitivity"]["valid_draws"], 0)

    def test_declared_hashes_and_calibration(self):
        h = b"a" * 64
        data = (b"id,grade,score,group,split,source,sha256,pixel_sha256\n"
                b"a,1,.2,g1,train,S," + h + b",\n" +
                b"b,2,.8,g2,val,S," + h + b",\n")
        r = report(data, draws=20)
        audit = r["integrity"]["declared_hashes"]
        self.assertEqual(audit["sha256"]["repeated_groups"], 1)
        self.assertEqual(audit["sha256"]["groups_crossing_splits"], 1)
        self.assertEqual(audit["sha256"]["groups_conflicting_binary_labels"], 1)
        self.assertEqual(audit["pixel_sha256"]["status"], "unavailable")
        self.assertAlmostEqual(r["metrics"]["ece_10_bin"], .2)
        self.assertEqual(r["metrics"]["by_source_grade"]["S"]["2"]["n"], 1)
        with self.assertRaises(ValueError):
            report(b"id,grade,score,sha256\na,0,.2,not-a-hash\n")

    def test_browser_parity(self):
        examples = [(ROOT/"site/synthetic-example.csv").read_bytes(),
                    b"id,grade,score,group,split,source,sha256\na,1,.2,g1,train,S," + b"a"*64 +
                    b"\nb,2,.8,g2,val,S," + b"a"*64 + b"\n",
                    b"id,grade,score,group,split\na,0,.1,g,train\nb,2,.1,g,val\nc,4,.8,h,val\n",
                    b"id,grade,score\na,0,.2\n", b"id,grade,score\n"]
        script = ("const e=require(process.argv[1]);let s='';process.stdin.setEncoding('utf8');"
                  "process.stdin.on('data',c=>s+=c);process.stdin.on('end',()=>console.log(JSON.stringify(e.evaluate(s))));")
        for data in examples:
            js = json.loads(subprocess.run(["node", "-e", script, str(ROOT/"site/lab-engine.js")],
                                            input=data, stdout=subprocess.PIPE, check=True).stdout)
            py = report(data)
            for key in ("metrics", "integrity", "accuracy_interval", "subgroup_intervals", "model2", "paired_accuracy_interval", "paired_differences"):
                if key in py:
                    self.assertIn(key, js)
                    self.compare(py[key], js[key])

    def compare(self, a, b):
        if isinstance(a, float):
            self.assertTrue(math.isclose(a, b, abs_tol=1e-12), (a, b))
        elif isinstance(a, dict):
            self.assertEqual(set(a), set(b))
            for k in a: self.compare(a[k], b[k])
        elif isinstance(a, list):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b): self.compare(x, y)
        else:
            self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
