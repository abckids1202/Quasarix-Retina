"""Prepare one permission-cleared research case from the pinned train/dev cache.

Never accepts arbitrary live patient input or a locked test row. User must check
source permission and attribution before running. The app receives only a
384x384 RGB PNG and provenance, not original file names or patient IDs.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
from retina_binary import Model
from export_d6 import PIN, MANIFEST, sha
from rgb_contract import tensor_sha256

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--row",required=True)
    p.add_argument("--case-id",required=True)
    p.add_argument("--permission",required=True,help="Verified source terms/permission for this private demo")
    p.add_argument("--attribution",required=True)
    p.add_argument("--assets",type=Path,default=ROOT/"mobile/app/src/main/assets")
    a=p.parse_args()
    import onnxruntime as ort
    if not re.fullmatch(r"[a-z0-9-]{1,40}",a.case_id): raise ValueError("Case ID must be anonymous lowercase letters/numbers/hyphens.")
    if len(a.permission.strip())<10 or len(a.attribution.strip())<5: raise ValueError("Record actual permission and attribution.")
    if sha(a.manifest)!=MANIFEST or sha(a.checkpoint)!=PIN: raise ValueError("Pinned manifest/checkpoint mismatch.")
    with a.manifest.open(encoding="utf-8",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["relative_path"]==a.row and r["split"] in {"train","val"}]
    if len(rows)!=1: raise ValueError("Only exact reviewed training/development rows can be bundled.")
    row=rows[0]; relative=Path(row["relative_path"]); file=(a.cache/relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not file.is_relative_to(a.cache.resolve()): raise ValueError("Invalid path.")
    if sha(file)!=row["sha256"]: raise ValueError("Cached image hash mismatch.")
    metadata=json.loads((a.assets/"model.json").read_text(encoding="utf-8"))
    if metadata["checkpoint_sha256"]!=PIN or sha(a.assets/"d6.onnx")!=metadata["onnx_sha256"]: raise ValueError("ONNX identity mismatch.")
    with Image.open(file) as image:
        processed=image.convert("RGB").resize((384,384),Image.Resampling.BILINEAR)
    # Recreate the image without metadata or original identifiers.
    processed=Image.fromarray(np.array(processed,dtype=np.uint8))
    x=np.array(processed,dtype=np.uint8).transpose(2,0,1).astype(np.float32)[None]/127.5-1
    model=Model(1).eval()
    model.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True)["model"],strict=True)
    torch.set_num_threads(2)
    with torch.inference_mode(): ref=float(model(torch.from_numpy(x)).sigmoid().item())
    session=ort.InferenceSession(str(a.assets/"d6.onnx"),providers=["CPUExecutionProvider"])
    actual=float(session.run(["score"],{"image":x})[0].item())
    if not np.isfinite(actual) or abs(actual-ref)>1e-4 or (actual>=.5)!=(ref>=.5): raise ValueError("Image parity failed.")
    cases=a.assets/"cases"; cases.mkdir(exist_ok=True)
    index=cases/"index.json"
    entries=json.loads(index.read_text(encoding="utf-8")) if index.exists() else []
    target=cases/f"{a.case_id}.png"
    if target.exists() or any(e["id"]==a.case_id for e in entries): raise FileExistsError("Choose a new case ID.")
    processed.save(target,format="PNG")
    entries.append({"id":a.case_id,"file":target.name,"sha256":sha(target),"source":row["source_dataset"],
        "split":row["split"],"reference_grade":int(row["grade"]),"permission":a.permission,"attribution":a.attribution,
        "pytorch_score":ref,"onnx_score":actual,"checkpoint_sha256":PIN,
        "tensor_sha256":tensor_sha256(np.array(processed))})
    index.write_text(json.dumps(entries,indent=2),encoding="utf-8")
    print(f"Added {a.case_id}; desktop real-image score parity passed.")
if __name__=="__main__": main()
