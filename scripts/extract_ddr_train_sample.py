"""Extract a bounded random sample of DDR training images and matching labels."""
import argparse
import json
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from extract_ddr_parts import Parts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gib", type=float, default=3.5)
    a = p.parse_args()
    if a.output.exists() or a.gib <= 0:
        raise ValueError("Choose a new output directory and positive budget.")
    paths = [a.parts / f"DDR-dataset.zip.{i:03}" for i in range(1, 11)]
    if not all(p.is_file() for p in paths):
        raise ValueError("Missing archive parts.")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    budget = int(a.gib * 2**30)
    if shutil.disk_usage(a.output.parent).free < budget + 2 * 2**30:
        raise ValueError("Keep at least 2 GiB free after extraction.")
    with Parts(paths) as stream, zipfile.ZipFile(stream) as z:
        labels = {}
        for line in z.read("DDR-dataset/DR_grading/train.txt").decode("utf-8-sig").splitlines():
            name, grade = line.split()
            if grade in "01234" and len(grade) == 1:
                labels[name] = grade
        images = [m for m in z.infolist() if m.filename.startswith("DDR-dataset/DR_grading/train/")
                  and PurePosixPath(m.filename).name in labels and not m.is_dir()]
        random.Random(42).shuffle(images)
        selected, size = [], 0
        for m in images:
            if size + m.file_size <= budget:
                selected.append(m)
                size += m.file_size
        a.output.mkdir()
        dest = a.output / "train"
        dest.mkdir()
        entries = []
        for m in selected:
            name = PurePosixPath(m.filename).name
            with z.open(m) as src, (dest / name).open("xb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            entries.append((name, labels[name]))
        (a.output / "train.txt").write_text("".join(f"{n} {g}\n" for n, g in entries), encoding="utf-8")
        report = {"selection": "random training views only, seed 42", "count": len(entries),
                  "grade_counts": dict(Counter(g for _, g in entries)), "image_bytes": size,
                  "full_archive_extracted": False}
        (a.output / "sample_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
