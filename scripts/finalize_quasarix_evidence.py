"""Build aggregate-only workstation evidence from the completed development run."""
import argparse, csv, json
from pathlib import Path
from quasarix.engine import metrics, digest, ROOT

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    a=p.parse_args()
    report=json.loads((a.run/"metrics.json").read_text(encoding="utf-8"))
    if report["role"]!="reused_development" or report["test_evaluated"]: raise ValueError("Unexpected run role")
    with (a.run/"predictions.csv").open(encoding="utf-8",newline="") as f:
        rows=[{**r,"grade":int(r["grade"]),"prediction":int(r["prediction"]),"score":float(r["score"])}
              for r in csv.DictReader(f)]
    if len(rows)!=6616: raise ValueError("Incomplete development run")
    report["metrics"]=metrics(rows)
    report["prediction_file_sha256"]=digest((a.run/"predictions.csv").read_bytes())
    report["scope"]="Reused development images; possible cross-source overlap. Not independent validation."
    out=ROOT/"docs/evidence/quasarix-development-20261227.json"
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    m=report["metrics"]
    print(json.dumps({k:m[k] for k in ("labeled_scored","accuracy","sensitivity","specificity","roc_auc","confusion","interval_unit")},indent=2))

if __name__=="__main__": main()
