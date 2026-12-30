"""Synthetic smoke checks for scratch training and test-split isolation."""

import csv
import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
import retina_scratch_runner as runner


class ScratchTests(unittest.TestCase):
    def test_train_resume_without_test_images(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, cache, output = root / "data", root / "cache", root / "output"
            data.mkdir()
            rows = []
            rng = np.random.default_rng(42)
            with zipfile.ZipFile(data / "phase6_images_000.zip", "w") as bundle:
                for split, count in (("train", 15), ("val", 10), ("test", 5)):
                    for i in range(count):
                        image = Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8))
                        buffer = io.BytesIO()
                        image.save(buffer, format="JPEG")
                        payload = buffer.getvalue()
                        name = f"images/{split}-{i}.jpg"
                        bundle.writestr(name, payload)
                        rows.append({"relative_path": name, "label": str(i % 5), "split": split,
                                     "sha256": hashlib.sha256(payload).hexdigest(), "source_dataset": "synthetic"})
            manifest = data / "phase6_manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            index = {"rows": 30, "split_rows": {"train": 15, "val": 10, "test": 5},
                     "portable_manifest_sha256": runner.sha(manifest)}
            (data / "dataset_index.json").write_text(json.dumps(index), encoding="utf-8")
            index, rows = runner.prepare(data, cache)
            for row in rows:
                if row["split"] == "test":
                    (cache / row["relative_path"]).unlink()
            args = SimpleNamespace(cache=cache, output=output, inputs=None, size=32, batch=5, workers=0,
                                   epochs=2, patience=7, lr=3e-4, seed=42, session_hours=8, device="cpu")
            runner.train(index, rows, args)
            status = json.loads((output / "status.json").read_text())
            self.assertEqual(status["status"], "completed")
            self.assertFalse(status["test_evaluated"])
            self.assertTrue((output / "best_validation.json").exists())
            runner.train(index, rows, args)
            self.assertEqual(len(json.loads((output / "history.json").read_text())), 2)


if __name__ == "__main__":
    unittest.main()
