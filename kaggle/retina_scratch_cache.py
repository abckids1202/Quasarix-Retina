"""Parallel, checksum-verified staging for the scratch experiment."""

import csv
import hashlib
import json
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def monitor_resources(pid, path, stop):
    """Record available cgroup evidence without assuming a particular host limit."""
    def snapshot():
        result = {"time": time.time(), "pid": pid}
        files = {"memory_events": "/sys/fs/cgroup/memory.events",
                 "memory_current": "/sys/fs/cgroup/memory.current",
                 "memory_max": "/sys/fs/cgroup/memory.max",
                 "process_status": f"/proc/{pid}/status"}
        for key, filename in files.items():
            try:
                value = Path(filename).read_text().strip()
                if key == "process_status":
                    value = [line for line in value.splitlines() if line.startswith(("VmRSS:", "VmPeak:"))]
                result[key] = value
            except OSError:
                pass
        return result

    with Path(path).open("w", encoding="utf-8") as stream:
        while True:
            stream.write(json.dumps(snapshot()) + "\n")
            stream.flush()
            if stop.wait(60):
                stream.write(json.dumps(snapshot()) + "\n")
                return


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stage(data, cache, workers=8):
    index = json.loads((data / "dataset_index.json").read_text(encoding="utf-8"))
    manifest = data / "phase6_manifest.csv"
    if digest(manifest) != index["portable_manifest_sha256"]:
        raise ValueError("Manifest checksum mismatch.")
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = {r["relative_path"]: r["sha256"] for r in rows}
    if len(expected) != len(rows) or len(rows) != index["rows"]:
        raise ValueError("Manifest count mismatch.")
    if any(not p.startswith("images/") or ".." in Path(p).parts or Path(p).is_absolute() for p in expected):
        raise ValueError("Unsafe image path.")
    cache.mkdir(parents=True, exist_ok=True)
    marker = cache / "prepared.json"
    if marker.exists() and json.loads(marker.read_text())["manifest"] == index["portable_manifest_sha256"]:
        if all((cache / p).is_file() for p in expected):
            return
        raise ValueError("Incomplete cache. Select a fresh cache directory.")
    (cache / "images").mkdir(exist_ok=True)

    def put(name, payload):
        if name not in expected or hashlib.sha256(payload).hexdigest() != expected[name]:
            raise ValueError(f"Image checksum mismatch: {name}")
        target = cache / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return name

    archives = sorted(data.glob("phase6_images_*.zip"))
    seen = set()
    if archives:
        def unpack(path):
            with zipfile.ZipFile(path) as bundle:
                return [put(item.filename, bundle.read(item)) for item in bundle.infolist()]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for names in pool.map(unpack, archives):
                if seen.intersection(names):
                    raise ValueError("Duplicate archive members.")
                seen.update(names)
                print(f"Staged {len(seen):,}/{len(expected):,}", flush=True)
    if len(seen) < len(expected):
        by_name = {Path(name).name: name for name in expected if name not in seen}
        if len(by_name) != len(expected) - len(seen):
            raise ValueError("Image basenames are not unique.")
        paths = [(p, by_name[p.name]) for p in data.rglob("*.jpg") if p.name in by_name]
        if len(paths) != len(by_name) or len({name for _, name in paths}) != len(by_name):
            raise ValueError("Missing or duplicate mounted images.")

        def copy_chunk(chunk):
            return [put(name, path.read_bytes()) for path, name in chunk]

        chunks = [paths[i:i+256] for i in range(0, len(paths), 256)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for names in pool.map(copy_chunk, chunks):
                seen.update(names)
                if len(seen) % 5120 < 256:
                    print(f"Staged {len(seen):,}/{len(expected):,}", flush=True)
    if seen != set(expected):
        raise ValueError("Incomplete image staging.")
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps({"manifest": index["portable_manifest_sha256"], "rows": len(rows)}), encoding="utf-8")
    os.replace(tmp, marker)
    print("Image cache verified.", flush=True)
