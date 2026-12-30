"""Verify read-only sprint evidence and record local aggregate timings. No test access."""
import argparse
import csv
import io
import json
import time
from pathlib import Path
from quasarix.development import dataset_summary, development_analysis, export_cases, index
from quasarix.engine import ROOT


def timed(fn):
    start=time.perf_counter()
    value=fn()
    return value,round((time.perf_counter()-start)*1000,2)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"docs/evidence/quasarix-sprint-qa-20261229.json")
    args=parser.parse_args()
    rows,index_ms=timed(index)
    summary,summary_ms=timed(dataset_summary)
    analysis,analysis_ms=timed(development_analysis)
    exported=export_cases(grade=2,source="",kind="fn",low=0,high=1)
    cases=list(csv.DictReader(io.StringIO(exported.body.decode())))
    assert len(rows)==6616 and len(cases)==315
    assert len({r["case_id"] for r in cases})==315
    assert analysis["thresholds"][50]["confusion"]==[[4784,204],[347,1281]]
    assert sum(sum(s["train"]) for s in summary["sources"].values())==56676
    assert sum(sum(s["val"]) for s in summary["sources"].values())==6616
    result={"status":"passed","scope":"Pinned train/development metadata and development predictions only",
      "manifest_sha256":summary["manifest_sha256"],"development_rows":len(rows),
      "grade2_false_negatives":len(cases),"confusion_at_050":analysis["thresholds"][50]["confusion"],
      "source_count":len(summary["sources"]),"training_rows":56676,"reserved_rows_aggregate":summary["locked_test_rows"],
      "cold_index_ms":index_ms,"dataset_summary_ms":summary_ms,"threshold_analysis_ms":analysis_ms,
      "test_evaluated":False}
    out=args.output
    if out.exists(): raise FileExistsError("Preserve the existing sprint evidence; choose a new filename")
    out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
