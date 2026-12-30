"""Compare local SRahim images with a pinned public GitHub tree."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

import requests

TREE = "53a2a3aa600cca163d08948fa5ad6ea8ba8ac1b2"
URL = f"https://api.github.com/repos/SRahimDR/DR-image-dataset/git/trees/{TREE}?recursive=1"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Choose a new output path.")
    response = requests.get(URL, timeout=60)
    response.raise_for_status()
    tree = response.json()
    if tree.get("truncated") or tree["sha"] != TREE:
        raise ValueError("Incomplete or unexpected upstream tree.")
    expected = {x["path"]: x["sha"] for x in tree["tree"] if x["type"] == "blob" and x["path"].lower().endswith(".jpg")}
    local = {p.relative_to(a.root).as_posix(): p for p in a.root.rglob("*.jpg")}
    same = 0
    for name in expected.keys() & local.keys():
        data = local[name].read_bytes()
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        same += blob == expected[name]
    report = {"tree": TREE, "upstream_images": len(expected), "local_images": len(local),
              "identical_git_blobs": same, "missing": len(expected.keys() - local.keys()),
              "extra": len(local.keys() - expected.keys()),
              "different": len(expected.keys() & local.keys()) - same,
              "rights": "README permits academic use with attribution; review before deployment."}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
