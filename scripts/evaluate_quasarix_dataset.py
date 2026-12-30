"""Local, streaming batch inference for an explicitly authorized non-test CSV."""
import argparse, csv, hashlib, json
from pathlib import Path
from quasarix.engine import Engine, decode, digest, metrics, MODEL_HASH, MODEL_VERSION

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--csv",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--role",choices=["demo","development","candidate_external"],required=True)
    parser.add_argument("--confirm-authorized-non-test",action="store_true",required=True)
    a=parser.parse_args()
    root=a.root.resolve()
    raw=a.csv.read_bytes()
    with a.csv.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if not {"image_path","reference_grade"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV requires image_path and reference_grade")
        entries=list(reader)
    # Check all metadata before opening any images.
    paths=[]
    for row in entries:
        if (row.get("split") or "").strip().lower() not in ("","val","development","demo","candidate_external"):
            raise ValueError("Test or unsupported split is forbidden")
        if (row.get("reference_grade") or "").strip() not in ("","0","1","2","3","4"):
            raise ValueError("Invalid reference grade")
        rel=Path(row["image_path"])
        target=(root/rel).resolve()
        if rel.is_absolute() or not target.is_relative_to(root):
            raise ValueError("Image path escapes the input directory")
        paths.append(target)
    if len(set(paths))!=len(paths): raise ValueError("Duplicate image paths")
    a.output.mkdir(parents=True,exist_ok=False)
    engine=Engine()
    results=[]
    seen=set()
    with (a.output/"predictions.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["case_id","image_sha256","grade","source","group","status","score","prediction","latency_ms","reason"],extrasaction="ignore")
        writer.writeheader()
        for i,(row,path) in enumerate(zip(entries,paths)):
            grade=(row.get("reference_grade") or "").strip()
            group=(row.get("patient_group") or "").strip()
            source=(row.get("source_id") or "unspecified")[:80]
            if source.startswith(("=","+","-","@","\t","\r")): source="'"+source
            r={"case_id":f"case_{i:06d}","grade":int(grade) if grade else None,
               "source":source,
               "group":digest(group.encode()) if group else ""}
            try:
                if path.stat().st_size>10*1024*1024: raise ValueError("Image exceeds 10 MiB")
                data=path.read_bytes()
                h=digest(data)
                r["image_sha256"]=h
                if h in seen: raise ValueError("Exact duplicate image")
                seen.add(h)
                r.update(engine.predict(decode(data)),status="scored")
            except (OSError,ValueError) as exc:
                r.update(status="rejected",reason="Unreadable, missing, duplicate or unsupported image")
            writer.writerow(r)
            results.append(r)
            if (i+1)%500==0: print(f"{i+1}/{len(entries)} processed",flush=True)
    report={"role":a.role,"model":MODEL_VERSION,"model_sha256":MODEL_HASH,"threshold":0.5,
            "preprocess":"rgb-pillow-bilinear-384-scale127.5-v1","csv_sha256":digest(raw),
            "independence_verified":False,"test_evaluated":False,"metrics":metrics(results)}
    (a.output/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(f"Completed {len(results)} rows. Review metrics.json and predictions.csv.",flush=True)

if __name__=="__main__": main()
