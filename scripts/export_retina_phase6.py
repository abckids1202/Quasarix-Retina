"""Build a private-upload Kaggle bundle without exposing local paths or patient IDs."""

import argparse
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import pyarrow.parquet as pq
import torch

from prepare_retina_phase3 import file_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase5", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=32)
    parser.add_argument("--owner", default="replace-with-kaggle-username")
    args = parser.parse_args()
    if args.output.exists() or args.shards < 1:
        raise ValueError("Choose a new output directory and a positive shard count.")
    audit = json.loads((args.phase5 / "phase5_manifest_audit.json").read_text(encoding="utf-8"))
    manifest = args.phase5 / "phase5_manifest.parquet"
    if audit["status"] != "passed" or file_digest(manifest) != audit["manifest_sha256"]:
        raise ValueError("Phase 5 manifest failed validation.")
    if any((args.checkpoint_dir / name).exists() for name in ("test_started.json", "training_complete.json")):
        raise ValueError("This snapshot has completed training or started test evaluation. Review before exporting.")
    rows = pq.read_table(manifest).to_pylist()
    latest = torch.load(args.checkpoint_dir / "latest.pt", map_location="cpu", weights_only=False)
    best = torch.load(args.checkpoint_dir / "best_qwk.pt", map_location="cpu", weights_only=False)
    if any(s["signature"]["manifest_sha256"] != audit["manifest_sha256"] for s in (latest, best)):
        raise ValueError("Checkpoint and source manifest differ.")
    if latest["best_epoch"] != best["epoch"]:
        raise ValueError("Latest and best checkpoints are inconsistent.")
    args.output.mkdir(parents=True)
    portable_rows = []
    for row in rows:
        key = hashlib.sha256(row["image_id"].encode("utf-8")).hexdigest()
        portable_rows.append({"sample_id": key, "relative_path": f"images/{key}.jpg", "label": row["label"],
                              "split": row["split"], "sha256": row["standardized_sha256"], "source_dataset": row["source_dataset"]})
    portable_manifest = args.output / "phase6_manifest.csv"
    with portable_manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(portable_rows[0]))
        writer.writeheader()
        writer.writerows(portable_rows)
    portable_sha = file_digest(portable_manifest)
    archives = []
    for shard in range(args.shards):
        name = f"phase6_images_{shard:03d}.zip"
        target = args.output / name
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as bundle:
            for i in range(shard, len(rows), args.shards):
                source = Path(rows[i]["standardized_path"])
                payload = source.read_bytes()
                if hashlib.sha256(payload).hexdigest() != rows[i]["standardized_sha256"]:
                    raise ValueError(f"Standardized image checksum changed for row {i}.")
                bundle.writestr(portable_rows[i]["relative_path"], payload)
        archives.append({"name": name, "sha256": file_digest(target), "bytes": target.stat().st_size})
        print(f"Packaged shard {shard + 1}/{args.shards}", flush=True)
    for state, name in ((latest, "resume_latest.pt"), (best, "resume_best_qwk.pt")):
        state["portable_manifest_sha256"] = portable_sha
        torch.save(state, args.output / name)
    root = Path(__file__).resolve().parents[1]
    for source, name in ((root / "kaggle" / "retina_phase6_runner.py", "retina_phase6_runner.py"),
                         (root / "scripts" / "retina_phase5_model.py", "retina_phase5_model.py")):
        shutil.copy2(source, args.output / name)
    index = {"rows": len(rows), "split_rows": dict(Counter(r["split"] for r in rows)),
             "source_manifest_sha256": audit["manifest_sha256"], "portable_manifest_sha256": portable_sha,
             "archives": archives, "resume_latest_sha256": file_digest(args.output / "resume_latest.pt"),
             "resume_best_sha256": file_digest(args.output / "resume_best_qwk.pt"),
             "code_sha256": {name: file_digest(args.output / name) for name in ("retina_phase6_runner.py", "retina_phase5_model.py")},
             "completed_epochs": latest["epoch"], "seen_in_current_epoch": latest["seen"], "best_epoch": best["epoch"],
             "test_evaluated": False}
    (args.output / "dataset_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    metadata = {"title": "Retina Phase 6 Private", "subtitle": "Private retinal research training bundle",
                "description": "Private research bundle. Source-specific rights and terms remain applicable. Do not redistribute.",
                "id": f"{args.owner}/retina-phase6-private", "licenses": [{"name": "other"}]}
    (args.output / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in index.items() if k != "archives"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
