"""Optional CUDA smoke test using synthetic images and a one-epoch toy run."""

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
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "kaggle"), str(ROOT / "scripts")]
import retina_phase6_runner as runner


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
class SyntheticCudaSmoke(unittest.TestCase):
    def test_dry_train_and_no_repeat(self):
        self.addCleanup(torch.backends.cudnn.__setattr__, "enabled", torch.backends.cudnn.enabled)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            output = root / "output"
            output.mkdir()
            rows = []
            rng = np.random.default_rng(42)
            with zipfile.ZipFile(data / "phase6_images_000.zip", "w") as bundle:
                for split, count in (("train", 25), ("val", 10), ("test", 10)):
                    for i in range(count):
                        image = Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
                        buffer = io.BytesIO()
                        image.save(buffer, format="JPEG")
                        payload = buffer.getvalue()
                        name = f"images/{split}-{i}.jpg"
                        bundle.writestr(name, payload)
                        rows.append({"relative_path": name, "sha256": hashlib.sha256(payload).hexdigest(),
                                     "label": i % 5, "split": split})
            manifest = data / "phase6_manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            index = {"rows": len(rows), "portable_manifest_sha256": digest,
                     "source_manifest_sha256": "synthetic", "split_rows": {"train": 25, "val": 10, "test": 10}}
            (data / "dataset_index.json").write_text(json.dumps(index), encoding="utf-8")
            index, rows = runner.prepare(data, root / "cache")
            args = SimpleNamespace(data=data, output=output, batch=10, size=64, workers=0, seed=42,
                                   session_hours=8, require_two_gpus=False)
            original_model = runner.make_model

            def offline_model(state=None):
                if state is None:
                    net = runner.models.resnet18(weights=None, num_classes=5)
                    state = net.state_dict()
                return original_model(state)

            with patch.object(runner, "make_model", offline_model), patch.object(runner, "EPOCHS", 1):
                runner.configure_precision(args)
                runner.dry_run(index, rows, args)
                self.assertFalse((output / "test_started.json").exists())
                runner.train(index, rows, args)
                report = json.loads((output / "final_test_report.json").read_text())
                self.assertEqual(report["test_evaluations"], 1)
                with patch.object(runner, "evaluate", side_effect=AssertionError("Repeated evaluation")):
                    runner.train(index, rows, args)


if __name__ == "__main__":
    unittest.main()
