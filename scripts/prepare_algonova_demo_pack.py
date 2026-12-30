"""Stage a private, grade-stratified development demo without reading predictions."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

PIN = "e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path,default=None)
    args=p.parse_args()
    local=Path(os.environ["LOCALAPPDATA"])
    manifest=local/"RetinaBench/binary-v2-manifests/train_val.csv"
    cache=local/"RetinaBench/d1-data/cache"
    out=args.output or local/f"QuasarixRetina/demo-packs/algonova-v1-seed{args.seed}"
    if out.exists(): raise FileExistsError(f"Refusing to overwrite {out}")
    if sha(manifest.read_bytes())!=PIN: raise ValueError("Manifest checksum mismatch")
    candidates={g:[] for g in range(5)}
    with manifest.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] not in ("train","val"): raise ValueError("Unexpected split")
            if r["split"]!="val": continue
            g=int(r["grade"])
            if g not in candidates or not re.fullmatch(r"images/[a-f0-9]{64}\.jpg",r["relative_path"]):
                raise ValueError("Invalid development row")
            rank=sha(f"{args.seed}|{r['relative_path']}".encode())
            candidates[g].append((rank,r))
    if sum(map(len,candidates.values()))!=6616: raise ValueError("Unexpected development count")
    selected=[]; hashes=set(); groups=set()
    for grade in range(5):
        count=0
        for rank,r in sorted(candidates[grade],key=lambda pair:pair[0]):
            group=(r["source_dataset"],r["group_id"]) if r["group_id"] else None
            if r["sha256"] in hashes or group and group in groups: continue
            selected.append((rank,r));hashes.add(r["sha256"])
            if group: groups.add(group)
            count+=1
            if count==5: break
        if count!=5: raise ValueError(f"Insufficient unique images for grade {grade}")
    selected.sort(key=lambda pair:pair[0])
    # Verify every selected file before creating the pack.
    for _,r in selected:
        if sha((cache/r["relative_path"]).read_bytes())!=r["sha256"]:
            raise ValueError("Selected image checksum mismatch")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="algonova-stage-",dir=out.parent) as temp:
        stage=Path(temp)/"pack"; (stage/"images").mkdir(parents=True)
        audit=[]
        with (stage/"labels.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.writer(f);writer.writerow(["image_path","reference_grade","source_id","patient_group"])
            for i,(_,r) in enumerate(selected,1):
                name=f"case_{i:03d}.jpg"
                shutil.copyfile(cache/r["relative_path"],stage/"images"/name)
                group=sha((r["source_dataset"]+"|"+r["group_id"]).encode()) if r["group_id"] else ""
                writer.writerow([f"images/{name}",r["grade"],r["source_dataset"],group])
                audit.append({"file":name,"sha256":r["sha256"],"grade":int(r["grade"]),
                              "source":r["source_dataset"],"known_group":bool(group)})
        (stage/"selection_private.json").write_text(json.dumps({"seed":args.seed,"manifest_sha256":PIN,
            "role":"reused_development_demo","predictions_read":False,"test_used":False,
            "display_rights_verified":False,"cases":audit},indent=2)+"\n",encoding="utf-8")
        stage.rename(out)
    print(f"Private demo pack: {out}")
    print("25 reused development images; 5 per grade. Confirm display rights before sharing.")


if __name__=="__main__":
    main()
