"""Verify the staged private demo pack without exposing its case identifiers."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pack",type=Path,default=Path(os.environ["LOCALAPPDATA"])/"QuasarixRetina/demo-packs/algonova-v1-seed42")
    args=p.parse_args()
    audit=json.loads((args.pack/"selection_private.json").read_text(encoding="utf-8"))
    if audit["test_used"] or audit["predictions_read"] or audit["role"]!="reused_development_demo":
        raise ValueError("Unexpected selection provenance")
    with (args.pack/"labels.csv").open(encoding="utf-8-sig",newline="") as f:
        labels=list(csv.DictReader(f))
    cases=audit["cases"]
    if len(cases)!=25 or len(labels)!=25 or len({c["file"] for c in cases})!=25:
        raise ValueError("Unexpected pack size")
    for c,row in zip(cases,labels):
        name=c["file"]
        if Path(name).name!=name or row["image_path"]!="images/"+name or int(row["reference_grade"])!=c["grade"] or row["source_id"]!=c["source"]:
            raise ValueError("Label or path mismatch")
        actual=hashlib.sha256((args.pack/"images"/name).read_bytes()).hexdigest()
        if actual!=c["sha256"]:
            raise ValueError("Image checksum mismatch")
    counts=Counter(c["grade"] for c in cases)
    if counts!=Counter({g:5 for g in range(5)}):
        raise ValueError("Unexpected grade balance")
    print(json.dumps({"status":"passed","images":len(cases),"grade_counts":dict(sorted(counts.items())),
        "display_rights_verified":audit["display_rights_verified"],"role":audit["role"],
        "locked_test_used":False},indent=2))

if __name__=="__main__":
    main()
