"""Build attributed illustration assets and RGB parity vectors for the private demo.

Downloads only the explicitly pinned open-license Wikimedia files below. These
illustrations have no verified numeric reference grades. Never reads a test split.
"""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from retina_binary import Model
from prepare_retina_phase3 import standardize
from export_d6 import PIN, sha
from rgb_contract import tensor_sha256, synthetic_rgb

FILES = [
    ("normal", "Fundus photograph-normal retina EDA06.JPG", "5045e6d2446bcc72db2f14381025b62e43f4a406",
     "Public domain", "National Eye Institute, NIH · EDA06", "Normal retina, per source caption"),
    ("background", "Fundus retinopathy EDA03.JPG", "caf4f953558966f04f624d5cf40229b897ae52dc",
     "Public domain", "National Eye Institute, NIH · EDA03", "Background retinopathy, per source caption"),
    ("lesions", "Fundus - diabetic retinopathy.png", "6cd826c8716598e51fad0b3a17955e296bbaa663",
     "CC BY 4.0", "Shaofeng Hao et al., PLOS ONE (2022), Fig. 1", "Diabetic retinopathy, per source caption"),
    ("proliferative", "Fundus Proliferative retinopathy EDA01.JPG", "f85da60eaca34053a555bb882c3f2a8afeb805f0",
     "Public domain", "National Eye Institute, NIH · EDA01", "Proliferative retinopathy, per source caption"),
]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--assets", type=Path, default=ROOT / "mobile/app/src/main/assets")
    p.add_argument("--cache", type=Path, required=True)
    a = p.parse_args()
    import onnxruntime as ort
    if sha(a.checkpoint) != PIN:
        raise ValueError("D6 checkpoint checksum mismatch")
    meta = json.loads((a.assets / "model.json").read_text(encoding="utf-8"))
    if meta["checkpoint_sha256"] != PIN or sha(a.assets / "d6.onnx") != meta["onnx_sha256"]:
        raise ValueError("Model identity mismatch")
    cases = a.assets / "cases"
    if (cases / "index.json").exists() or (a.assets / "parity.json").exists():
        raise FileExistsError("Preserve existing gallery and parity vectors; choose a new assets directory.")
    a.cache.mkdir(parents=True, exist_ok=True)
    cases.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model = Model(1).eval()
    model.load_state_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=True)["model"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(a.assets / "d6.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
    def parity(rgb):
        x = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 127.5 - 1
        with torch.inference_mode():
            expected = float(model(torch.from_numpy(x)).sigmoid().item())
        actual = float(session.run(["score"], {"image": x})[0].item())
        if not np.isfinite(actual) or abs(expected - actual) > 1e-4 or (expected >= .5) != (actual >= .5):
            raise ValueError("PyTorch/ONNX parity failed")
        return expected, actual
    entries = []
    headers = {"User-Agent": "RetinaBenchResearch/1.0 (educational research)"}
    for key, title, digest, license_name, credit, description in FILES:
        response = requests.get("https://commons.wikimedia.org/w/api.php", params={
            "action": "query", "format": "json", "prop": "imageinfo",
            "iiprop": "url|sha1|extmetadata", "titles": "File:" + title}, headers=headers, timeout=45)
        response.raise_for_status()
        info = next(iter(response.json()["query"]["pages"].values()))["imageinfo"][0]
        if info["sha1"] != digest or info["extmetadata"]["LicenseShortName"]["value"] != license_name:
            raise ValueError("Source license or file changed: " + title)
        source = a.cache / (digest + ".original")
        if not source.exists():
            response = requests.get(info["url"], headers=headers, timeout=120)
            response.raise_for_status()
            source.write_bytes(response.content)
        data = source.read_bytes()
        if hashlib.sha1(data).hexdigest() != digest:
            raise ValueError("Source checksum mismatch: " + title)
        standardized, _, quality = standardize(data)
        if quality != "standardized":
            raise ValueError("Unusable source image: " + title)
        buffer = io.BytesIO()
        standardized.save(buffer, format="JPEG", quality=92, subsampling=0, optimize=False)
        buffer.seek(0)
        with Image.open(buffer) as im:
            rgb = np.array(im.convert("RGB").resize((384, 384), Image.Resampling.BILINEAR))
        expected, actual = parity(rgb)
        target = cases / (key + ".png")
        if target.exists():
            raise FileExistsError(target)
        Image.fromarray(rgb).save(target)
        entries.append({"id": key, "file": target.name, "sha256": sha(target), "source": "Wikimedia Commons",
            "split": "open-illustration", "reference_grade": None, "reference_description": description,
            "license": license_name, "license_url": "https://creativecommons.org/licenses/by/4.0/" if license_name == "CC BY 4.0" else "https://www.cancer.gov/policies/copyright-reuse",
            "source_url": info["descriptionurl"], "attribution": credit,
            "changes": "Cropped, contrast adjusted, resized and converted to PNG.",
            "original_sha1": digest, "pytorch_score": expected, "onnx_score": actual, "checkpoint_sha256": PIN})
        entries[-1]["tensor_sha256"] = tensor_sha256(rgb)
    patterns = synthetic_rgb()
    vectors = {}
    for key, rgb in patterns.items():
        expected, actual = parity(rgb)
        vectors[key] = {"pytorch": expected, "onnx": actual, "tensor_sha256": tensor_sha256(rgb)}
    (cases / "index.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")
    (a.assets / "parity.json").write_text(json.dumps(vectors, indent=2), encoding="utf-8")
    print(f"Prepared {len(entries)} licensed illustrations and {len(vectors)} RGB parity vectors.")

if __name__ == "__main__":
    main()
