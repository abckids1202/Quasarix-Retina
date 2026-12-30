"""Prepare private Kaggle checkpoint bundles and fail-closed resume notebooks locally."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ["LOCALAPPDATA"]) / "RetinaBench"
OWNER = "mathwithmatt"


def main():
    for name, size in (("A", 384), ("B", 512)):
        key = f"{name.lower()}-{size}"
        previous = f"retina-scratch-{key}-guarded-3"
        source = BASE / "guarded-3-results" / previous / f"scratch_{name}_{size}"
        bundle = BASE / f"resume-{key}-4"
        dataset = f"retina-scratch-{key}-resume-4"
        if not bundle.exists():
            subprocess.run([sys.executable, str(ROOT / "scripts/package_retina_scratch_checkpoint.py"),
                            "--source", str(source), "--output", str(bundle), "--owner", OWNER], check=True)
        metadata = bundle / "dataset-metadata.json"
        info = json.loads(metadata.read_text(encoding="utf-8"))
        info.update(id=f"{OWNER}/{dataset}", title=f"Retina Scratch {name} {size} Resume 4")
        metadata.write_text(json.dumps(info, indent=2), encoding="utf-8")
        folder = ROOT / "kaggle" / f"scratch_{name.lower()}_resume4"
        folder.mkdir(parents=True, exist_ok=True)
        original = ROOT / "kaggle" / f"scratch_{name.lower()}_guarded" / f"retina_scratch_{name}_{size}_guarded.ipynb"
        notebook = json.loads(original.read_text(encoding="utf-8"))
        changed = 0
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            text = "".join(cell["source"])
            old = "if EXPERIMENT == 'A' and not (OUTPUT / 'latest.pt').exists():"
            if old in text:
                text = text.replace(old, "if not (OUTPUT / 'latest.pt').exists():")
                cell["source"] = text.splitlines(keepends=True)
                changed += 1
        if changed != 1:
            raise RuntimeError(f"Unexpected notebook preflight for {name}")
        filename = f"retina_{name}_resume4.ipynb"
        (folder / filename).write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
        config = {"id": f"{OWNER}/retina-scratch-{key}-resume-4",
                  "title": f"Retina Scratch {name} {size} Resume 4", "code_file": filename,
                  "language": "python", "kernel_type": "notebook", "is_private": "true",
                  "enable_gpu": "true", "enable_internet": "false", "machine_shape": "NvidiaTeslaT4",
                  "dataset_sources": [f"{OWNER}/retina-phase6-private", f"{OWNER}/{dataset}"],
                  "competition_sources": [], "kernel_sources": [], "model_sources": []}
        (folder / "kernel-metadata.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        print(f"{name}: bundle {bundle}; notebook {folder}")


if __name__ == "__main__":
    main()
