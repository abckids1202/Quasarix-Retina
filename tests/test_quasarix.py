import unittest
from quasarix.engine import metrics, decode
from PIL import Image
import io
import csv, json, subprocess, sys, tempfile
from pathlib import Path

class WorkstationTests(unittest.TestCase):
    def test_metrics(self):
        rows=[{"status":"scored","grade":g,"prediction":p,"score":s} for g,p,s in
              [(0,0,.1),(1,1,.7),(2,0,.3),(4,1,.9)]]
        m=metrics(rows)
        self.assertEqual(m["confusion"],[[1,1],[1,1]])
        self.assertEqual(m["accuracy"],.5)
        self.assertEqual(m["sensitivity"],.5)
    def test_unknown(self):
        m=metrics([{"status":"scored","grade":None,"prediction":0,"score":.1}])
        self.assertIsNone(m["accuracy"])
        self.assertIsNone(m["roc_auc"])
    def test_single_class(self):
        m=metrics([{"status":"scored","grade":0,"prediction":0,"score":.1}])
        self.assertIsNone(m["roc_auc"])
        self.assertIsNone(m["sensitivity"])
    def test_blank(self):
        b=io.BytesIO()
        Image.new("RGB",(64,64)).save(b,format="PNG")
        with self.assertRaises(ValueError): decode(b.getvalue())
    def test_local_cli_and_locked_split_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            image=Image.new("RGB",(64,64))
            image.putdata([(x%256,(x*3)%256,(x*7)%256) for x in range(4096)])
            image.save(root/"synthetic.png")
            labels=root/"labels.csv"
            labels.write_text("image_path,reference_grade,split\nsynthetic.png,2,development\n",encoding="utf-8")
            command=[sys.executable,"-m","scripts.evaluate_quasarix_dataset","--root",str(root),
                     "--csv",str(labels),"--output",str(root/"out"),"--role","development",
                     "--confirm-authorized-non-test"]
            subprocess.run(command,check=True,capture_output=True)
            report=json.loads((root/"out/metrics.json").read_text())
            self.assertEqual(report["metrics"]["scored"],1)
            labels.write_text("image_path,reference_grade,split\nmissing.png,2,test\n",encoding="utf-8")
            command[command.index("--output")+1]=str(root/"forbidden")
            self.assertNotEqual(subprocess.run(command,capture_output=True).returncode,0)
            self.assertFalse((root/"forbidden").exists())

if __name__=="__main__": unittest.main()

