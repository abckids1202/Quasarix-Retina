import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from quasarix.development import score_analysis
import quasarix.server as server


class SprintTests(unittest.TestCase):
    def test_threshold_ties_and_class_bins(self):
        rows=[{"status":"scored","grade":g,"score":s} for g,s in [(0,.1),(1,.5),(2,.5),(4,.9)]]
        result=score_analysis(rows)
        self.assertEqual(result["thresholds"][50]["confusion"],[[1,1],[0,2]])
        self.assertEqual(result["thresholds"][50]["grade1_fpr"],1)
        self.assertEqual(result["thresholds"][50]["grade2_recall"],1)
        self.assertEqual(sum(result["histogram"]["0"]),2)
        self.assertEqual(sum(result["histogram"]["1"]),2)

    def test_empty_analysis_has_no_invented_rates(self):
        result=score_analysis([{"status":"rejected"}])
        self.assertIsNone(result["thresholds"][50]["accuracy"])
        self.assertIsNone(result["thresholds"][50]["grade2_recall"])

    def test_restart_marks_running_job_interrupted_without_inference(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(server,"BASE",Path(tmp)), patch.object(server,"jobs",{}):
            job={"id":"a"*32,"status":"running","cancel_requested":True,"cases":[
                {"case_id":"case_0000","status":"scored","grade":2,"prediction":1,"score":.8},
                {"case_id":"case_0001","status":"eligible","grade":0}]}
            server.save(job)
            with patch.object(server,"get_engine",side_effect=AssertionError("Unexpected inference")):
                server.recover_interrupted_runs()
            saved=json.loads((Path(tmp)/job["id"]/"run.json").read_text())
            self.assertEqual(saved["status"],"interrupted")
            self.assertEqual(saved["metrics"]["confusion"],[[0,0],[0,1]])
            self.assertNotIn("cancel_requested",saved)
            self.assertEqual(saved["cases"][0]["score"],.8)
            self.assertIs(server.load(job["id"]),server.load(job["id"]))


if __name__=="__main__":
    unittest.main()
