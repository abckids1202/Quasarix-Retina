"""Export only SHA-pinned D6 for private research and prove CPU ONNX parity.

No image or split input is opened: test tensors are synthetic.
Install optional ONNX export deps in a separate target folder first.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from retina_binary import Model

PIN = "996305c63ebd57baa35dcb78c42e639f4241b8912301d3a54651c7b788992431"
MANIFEST = "e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2"

def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--assets", type=Path, default=ROOT / "mobile/app/src/main/assets")
    a = p.parse_args()
    import onnx
    import onnxruntime as ort

    if sha(a.checkpoint) != PIN:
        raise ValueError("Checkpoint hash does not match reviewed D6.")
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    if state["signature"]["manifest_sha256"] != MANIFEST or state["signature"]["size"] != 384:
        raise ValueError("Unexpected training signature.")
    model = Model(1).eval()
    model.load_state_dict(state["model"], strict=True)
    class Score(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net
        def forward(self, image):
            return self.net(image).sigmoid()
    wrapped = Score(model).eval()
    a.assets.mkdir(parents=True, exist_ok=True)
    out, meta = a.assets / "d6.onnx", a.assets / "model.json"
    if out.exists() or meta.exists():
        raise FileExistsError("Preserve existing export; select a new assets directory.")
    temp = a.assets / "d6.pending.onnx"
    if temp.exists():
        raise FileExistsError("Preserve prior incomplete export.")
    rng = np.random.default_rng(42)
    samples = [np.zeros((1,3,384,384), np.float32),
               np.full((1,3,384,384), -1, np.float32),
               rng.uniform(-1,1,(1,3,384,384)).astype(np.float32)]
    torch.set_num_threads(2)
    torch.onnx.export(wrapped, torch.from_numpy(samples[0]), str(temp),
                      input_names=["image"], output_names=["score"],
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(str(temp))
    session = ort.InferenceSession(str(temp), providers=["CPUExecutionProvider"])
    pairs = []
    with torch.inference_mode():
        for x in samples:
            expected = float(wrapped(torch.from_numpy(x)).item())
            actual = float(session.run(["score"], {"image":x})[0].item())
            if not np.isfinite(actual) or abs(expected-actual)>1e-4:
                raise ValueError("ONNX parity failed; model not promoted.")
            pairs.append({"pytorch":expected,"onnx":actual})
    temp.rename(out)
    meta.write_text(json.dumps({"version":"D6-B1","checkpoint_sha256":PIN,
        "onnx_sha256":sha(out),"manifest_sha256":MANIFEST,
        "input":{"name":"image","shape":[1,3,384,384],"dtype":"float32",
                 "color":"RGB","scale":"uint8 / 127.5 - 1","resize":"Pillow bilinear on prepared cache image"},
        "output":"sigmoid_score","threshold":0.5,"target":"grade 0-1 vs 2-4",
        "calibrated":False,"research_only":True,"test_evaluated":False,
        "parity_scope":"synthetic tensors only; image preprocessing/mobile parity pending",
        "synthetic_pairs":pairs}, indent=2), encoding="utf-8")
    print(f"Exported {out}; synthetic CPU parity passed.")
if __name__ == "__main__":
    main()
