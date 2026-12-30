"""Reconcile saved metadata and a private demo pack without opening locked test data."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MANIFEST_PIN="e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2"
ACCOUNTING_PIN="a84419083daacc4d8e8b6cbd8d660579f51f350e71e77d6337318e5e6f8a11fd"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--pack",type=Path)
    p.add_argument("--scan-downloads",type=Path,help="Optional name-only scan; skips test/holdout directories")
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError("Refusing to overwrite audit")
    local=Path(os.environ["LOCALAPPDATA"])
    manifest=local/"RetinaBench/binary-v2-manifests/train_val.csv"
    accounting=ROOT/"artifacts/audits/binary-release-20261225/source-accounting.json"
    if sha(manifest.read_bytes())!=MANIFEST_PIN or sha(accounting.read_bytes())!=ACCOUNTING_PIN:
        raise ValueError("Pinned manifest or source accounting changed")
    counts=Counter()
    with manifest.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] not in ("train","val"): raise ValueError("Unexpected split")
            counts[(row["source_dataset"],row["split"])]+=1
    account=json.loads(accounting.read_text(encoding="utf-8-sig"))
    run_meta=[]
    # Only configuration/status/aggregate metadata; never open image or test manifests.
    for folder in sorted((local/"RetinaBench").iterdir()):
        if not folder.is_dir(): continue
        for name in ("run_config.json","metrics.json","status.json"):
            path=folder/name
            if not path.is_file(): continue
            try:
                raw=path.read_bytes(); data=json.loads(raw.decode("utf-8-sig"))
                if not isinstance(data,dict): continue
                sig=data.get("signature") or {}
                if not isinstance(sig,dict): sig={}
                run_meta.append({"run":folder.name,"metadata":name,"sha256":sha(raw),
                    "manifest_sha256":data.get("manifest_sha256") or sig.get("manifest_sha256") or sig.get("manifest"),
                    "test_evaluated_flag":data.get("test_evaluated")})
            except (OSError,ValueError):
                run_meta.append({"run":folder.name,"metadata":name,"readable":False})
    result={"scope":"Metadata and pinned train/validation rows only; no locked test rows or predictions read",
       "manifest_sha256":MANIFEST_PIN,"source_accounting_sha256":ACCOUNTING_PIN,
       "train_rows":sum(n for (s,t),n in counts.items() if t=="train"),
       "development_rows":sum(n for (s,t),n in counts.items() if t=="val"),
       "sources":{s:{"train":counts[s,"train"],"development":counts[s,"val"],
           "locked_rows_recorded":v["locked_test_rows"]} for s,v in account["sources"].items()},
       "recorded_run_metadata":run_meta,
       "candidate_status":{"IDRiD":"No named source in binary-v2; earlier complete possession unconfirmed",
          "Messidor-2":"No named source in binary-v2; earlier local audit found labels only",
          "mBRSET":"No named source in binary-v2; access and prior exposure unconfirmed"},
       "locked_test_opened":False,"inference_run":False}
    if args.scan_downloads:
        if not args.scan_downloads.is_dir(): raise FileNotFoundError(args.scan_downloads)
        matches=Counter()
        for parent,dirs,files in os.walk(args.scan_downloads):
            dirs[:]=[d for d in dirs if not any(t in d.lower() for t in ("locked","test","holdout"))]
            for name in dirs+files:
                for token in ("idrid","messidor","mbrset"):
                    if token in name.lower():
                        kind="directory" if name in dirs else Path(name).suffix.lower() or "other"
                        matches[token+":"+kind]+=1
        result["download_name_scan"]={"scope":"Names only; test/holdout directories skipped; no file contents read",
                                      "matches":dict(matches)}
    if args.pack:
        selection=json.loads((args.pack/"selection_private.json").read_text(encoding="utf-8"))
        with (args.pack/"labels.csv").open(encoding="utf-8",newline="") as f:
            labels=list(csv.DictReader(f))
        if len(labels)!=25 or Counter(int(r["reference_grade"]) for r in labels)!=Counter({g:5 for g in range(5)}):
            raise ValueError("Unexpected demo distribution")
        for row in selection["cases"]:
            if sha((args.pack/"images"/row["file"]).read_bytes())!=row["sha256"]:
                raise ValueError("Demo checksum mismatch")
        if len({r["sha256"] for r in selection["cases"]})!=25: raise ValueError("Duplicate demo images")
        result["demo"]={"rows":25,"grade_counts":{str(g):5 for g in range(5)},
            "seed":selection["seed"],"all_checksums_verified":True,
            "predictions_used_for_selection":False,"display_rights_verified":False}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as f: json.dump(result,f,indent=2);f.write("\n")
    print(f"Aggregate audit saved to {args.output}")
    print(f"Train {result['train_rows']}; development {result['development_rows']}; run metadata {len(run_meta)}")


if __name__=="__main__":
    main()
