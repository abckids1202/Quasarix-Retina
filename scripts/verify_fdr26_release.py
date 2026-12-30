"""Verify the local FDR26 extraction against the official Zenodo v3 archive.

The optional download is streamed into a temporary directory and removed after
verification. Existing files are never modified.
"""
import argparse
import hashlib
import json
import tempfile
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

URL = "https://zenodo.org/records/23101200/files/Fundus_FDR26.zip?download=1"
MD5 = "be97fb330cb06cadf3926de2ff8be7c9"
SIZE = 1681871182


def download_archive(path):
    # Verify every range and the final published checksum. Each worker writes
    # a disjoint range using its own file handle.
    import requests
    chunk = 16 * 1024**2
    ranges = [(start, min(start + chunk, SIZE) - 1) for start in range(0, SIZE, chunk)]
    with path.open("wb") as f:
        f.truncate(SIZE)

    def fetch(bounds):
        start, end = bounds
        for attempt in range(4):
            try:
                with requests.get(URL, headers={"Range": f"bytes={start}-{end}"},
                                  stream=True, timeout=(20, 90)) as response:
                    expected = f"bytes {start}-{end}/{SIZE}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise RuntimeError("Server did not honor the requested byte range.")
                    written = 0
                    with path.open("r+b") as f:
                        f.seek(start)
                        for block in response.iter_content(1024 * 1024):
                            if written + len(block) > end - start + 1:
                                raise RuntimeError("Range response exceeded requested length.")
                            f.write(block)
                            written += len(block)
                    if written != end - start + 1:
                        raise RuntimeError("Incomplete range response.")
                    return
            except (requests.RequestException, OSError, RuntimeError):
                if attempt == 3:
                    raise

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, bounds) for bounds in ranges]
        for completed, future in enumerate(as_completed(futures), 1):
            future.result()
            if completed % 8 == 0 or completed == len(futures):
                print(f"Downloaded {completed}/{len(futures)} ranges", flush=True)


def stream_hash(stream, algorithm="sha256"):
    h = hashlib.new(algorithm)
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def verify(archive, root):
    with archive.open("rb") as f:
        actual = stream_hash(f, "md5")
    if actual != MD5:
        raise ValueError("Archive checksum differs from Zenodo v3.")
    local = {p.name: p for p in root.glob("*.jpg")}
    counts = Counter()
    hashes = Counter()
    seen = set()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            name = PurePosixPath(member.filename).name
            if member.is_dir() or not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            counts["archive_images"] += 1
            if name in seen:
                raise ValueError("Duplicate basename in official archive.")
            seen.add(name)
            with z.open(member) as f:
                original_hash = stream_hash(f)
            hashes[original_hash] += 1
            if name not in local:
                counts["missing_local_name"] += 1
            else:
                with local[name].open("rb") as f:
                    local_hash = stream_hash(f)
                counts["identical_local" if local_hash == original_hash else "different_local_bytes"] += 1
    counts["extra_local_names"] = len(set(local) - seen)
    counts["archive_distinct_sha256"] = len(hashes)
    counts["archive_duplicate_extra"] = sum(n - 1 for n in hashes.values())
    return {"official_archive_md5": actual, "counts": dict(counts),
            "note": "Byte comparison only; does not validate clinical labels or patient IDs."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--download", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Choose a new report path.")
    if a.archive:
        result = verify(a.archive, a.images)
    else:
        with tempfile.TemporaryDirectory(prefix="retina-fdr26-") as temp:
            archive = Path(temp) / "Fundus_FDR26.zip"
            print("Downloading official FDR26 archive to temporary storage...", flush=True)
            download_archive(archive)
            result = verify(archive, a.images)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
