"""Verify the extracted standalone public package against its manifest."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root/"release-manifest.json").read_text(encoding="utf-8"))
actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
if actual != set(manifest) | {"release-manifest.json"}:
    raise SystemExit("Unexpected or missing package files")
for name, expected in manifest.items():
    path = root/name
    if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
        raise SystemExit("Invalid or missing package file")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit("Checksum mismatch: " + name)
print("Verified", len(manifest), "package files")
