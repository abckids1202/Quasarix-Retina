"""Evaluate only the pinned, reused development split. Never opens test rows."""
import argparse, csv, json, os, re, time
from pathlib import Path
from quasarix.engine import Engine, decode, digest, metrics, MODEL_HASH, MODEL_VERSION

PIN = "e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",type=Path,default=Path(os.environ["LOCALAPPDATA"])/"RetinaBench")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    manifest=args.base/"binary-v2-manifests/train_val.csv"
    if digest(manifest.read_bytes())!=PIN: raise ValueError("Pinned manifest checksum mismatch")
    with manifest.open(encoding="utf-8-sig",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["split"]=="val"]
    if len(rows)!=6616: raise ValueError("Unexpected development count")
    for r in rows:
        if not re.fullmatch(r"images/[a-f0-9]{64}\.jpg",r["relative_path"]) or r["grade"] not in "01234":
            raise ValueError("Invalid development row")
    args.output.mkdir(parents=True,exist_ok=False)
    engine=Engine()
    scored=[]
    start=time.perf_counter()
    with (args.output/"predictions.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["case_id","grade","source","group","status","score","prediction","latency_ms"],extrasaction="ignore")
        writer.writeheader()
        for i,r in enumerate(rows):
            data=(args.base/"d1-data/cache"/r["relative_path"]).read_bytes()
            if digest(data)!=r["sha256"]: raise ValueError("Development image checksum mismatch")
            result=engine.predict(decode(data))
            record={"case_id":digest(r["relative_path"].encode()),"grade":int(r["grade"]),
                    "source":r["source_dataset"],"group":digest(r["group_id"].encode()) if r["group_id"] else "",
                    "status":"scored",**result}
            writer.writerow(record)
            scored.append(record)
            if (i+1)%500==0:
                f.flush()
                print(f"{i+1}/{len(rows)} development images",flush=True)
    report={"role":"reused_development","model":MODEL_VERSION,"model_sha256":MODEL_HASH,
            "manifest_sha256":PIN,"threshold":0.5,"test_evaluated":False,
            "elapsed_seconds":time.perf_counter()-start,"metrics":metrics(scored)}
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="metrics"},indent=2),flush=True)

if __name__=="__main__": main()
