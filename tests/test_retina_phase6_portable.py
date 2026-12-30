"""CPU-only checks for the portable bundle reader. Uses synthetic bytes only."""

import csv
import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "kaggle"), str(ROOT / "scripts")]
from retina_phase6_runner import prepare


def digest(data):
    return hashlib.sha256(data).hexdigest()


class PortableBundleTests(unittest.TestCase):
    def fixture(self, root, zipped=True):
        data = root / "data"
        data.mkdir()
        rows = []
        for i, split in enumerate(("train", "val", "test")):
            payload = f"synthetic-{i}".encode()
            name = f"images/{i}.jpg"
            rows.append({"relative_path": name, "sha256": digest(payload), "label": str(i), "split": split})
            if not zipped:
                path = data / "unpacked" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
        manifest = data / "phase6_manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if zipped:
            with zipfile.ZipFile(data / "phase6_images_000.zip", "w") as bundle:
                for i, row in enumerate(rows):
                    bundle.writestr(row["relative_path"], f"synthetic-{i}".encode())
        index = {"rows": 3, "portable_manifest_sha256": digest(manifest.read_bytes()),
                 "split_rows": {"train": 1, "val": 1, "test": 1}}
        (data / "dataset_index.json").write_text(json.dumps(index), encoding="utf-8")
        return data

    def test_zip_and_unpacked_and_cache(self):
        for zipped in (True, False):
            with self.subTest(zipped=zipped), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                data = self.fixture(root, zipped)
                _, rows = prepare(data, root / "cache")
                self.assertEqual([r["label"] for r in rows], [0, 1, 2])
                self.assertTrue(all(Path(r["standardized_path"]).exists() for r in rows))
                self.assertEqual(len(prepare(data, root / "cache")[1]), 3)

    def test_manifest_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = self.fixture(root)
            with (data / "phase6_manifest.csv").open("a", encoding="utf-8") as stream:
                stream.write("changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare(data, root / "cache")

    def test_corrupt_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = self.fixture(root, zipped=False)
            (data / "unpacked" / "images" / "1.jpg").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare(data, root / "cache")


if __name__ == "__main__":
    unittest.main()
