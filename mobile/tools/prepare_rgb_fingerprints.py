"""Add canonical input hashes to existing prepared gallery and RGB parity assets."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from rgb_contract import tensor_sha256, synthetic_rgb

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    a=p.parse_args()
    index=a.assets/"cases/index.json"
    vectors=a.assets/"parity.json"
    cases=json.loads(index.read_text(encoding="utf-8"))
    parity=json.loads(vectors.read_text(encoding="utf-8"))
    for item in cases:
        name=item["file"]
        if Path(name).name!=name:
            raise ValueError("Invalid case file.")
        with Image.open(a.assets/"cases"/name) as im:
            value=tensor_sha256(np.array(im.convert("RGB")))
        if item.get("tensor_sha256",value)!=value:
            raise ValueError("Existing case tensor fingerprint differs.")
        item["tensor_sha256"]=value
    for key,rgb in synthetic_rgb().items():
        value=tensor_sha256(rgb)
        if parity[key].get("tensor_sha256",value)!=value:
            raise ValueError("Existing vector fingerprint differs.")
        parity[key]["tensor_sha256"]=value
    index.write_text(json.dumps(cases,indent=2),encoding="utf-8")
    vectors.write_text(json.dumps(parity,indent=2),encoding="utf-8")
    print("Recorded RGB tensor fingerprints.")

if __name__=="__main__":
    main()
