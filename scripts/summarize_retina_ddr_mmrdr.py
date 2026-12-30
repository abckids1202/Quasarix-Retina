"""Summarize verified-pair audit and saved D6 development scores without test access."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import retina_binary as b
from experiment_retina_binary_cheap import read_scores
from audit_retina_ddr_mmrdr import PIN

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("manifests","pairs","predictions","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError("Preserve existing report.")
    record,train,val=b.load_rows(SimpleNamespace(manifests=a.manifests))
    if record["train_val_sha256"]!=PIN:
        raise ValueError("Unexpected manifest.")
    scores=read_scores(a.predictions,val)
    def fingerprint(row):
        return hashlib.sha256(row["relative_path"].encode()).hexdigest()
    mm={fingerprint(r): (r,float(s)) for r,s in zip(val,scores) if r["source_dataset"]=="MMRDR_CFP"}
    with a.pairs.open(encoding="utf-8",newline="") as f:
        pairs=list(csv.DictReader(f))
    cross=[p for p in pairs if p["ddr_split"]!=p["mmrdr_split"]]
    linked={p["mmrdr_row_fingerprint"] for p in cross if p["mmrdr_split"]=="val"}
    if not linked <= set(mm):
        raise ValueError("Pair membership mismatch.")
    errors=Counter()
    for key,(row,score) in mm.items():
        if row["grade"] not in ("1","2"):
            continue
        k=("linked" if key in linked else "unlinked",row["grade"])
        errors[k+("n",)]+=1
        errors[k+("errors",)]+=int((score>=.5)!=bool(int(row["label"])))
    report={"manifest_sha256":PIN,"verified_pair_rows":len(pairs),
        "unique_ddr_rows":len({p["ddr_row_fingerprint"] for p in pairs}),
        "unique_mmrdr_rows":len({p["mmrdr_row_fingerprint"] for p in pairs}),
        "cross_split_pairs":len(cross),"unique_linked_mmrdr_development_rows":len(linked),
        "cross_split_grade_disagreement_pairs":sum(p["ddr_grade"]!=p["mmrdr_grade"] for p in cross),
        "cross_split_binary_disagreement_pairs":sum((int(p["ddr_grade"])>=2)!=(int(p["mmrdr_grade"])>=2) for p in cross),
        "development_errors":[{"link":l,"grade":g,"n":errors[l,g,"n"],"errors":errors[l,g,"errors"]}
            for l in ("linked","unlinked") for g in ("1","2")],
        "limitations":["Pixel verification is heuristic; linked rows require manual review.",
            "D6 was trained on the existing train split. Potential cross-split duplicates compromise independence.",
            "Labels are unchanged. No locked-test data was opened."],"test_evaluated":False}
    a.output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
