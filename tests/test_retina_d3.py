import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import train_retina_d3 as d3


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.features = nn.Linear(3, 4)
        self.backbone.classifier = nn.Linear(4, 5)

    def forward(self, x):
        return self.backbone.classifier(self.backbone.features(x.mean((2, 3))).relu())


class D3Tests(unittest.TestCase):
    def test_losses_are_finite_and_weighting_changes_only_control(self):
        logits = torch.randn(5, 5, requires_grad=True)
        labels = torch.arange(5)
        weights = torch.tensor([.5, 1., 1., 2., 2.])
        control = d3.objective(logits, labels, weights, 'weighted_ordinal')
        unweighted = d3.objective(logits, labels, weights, 'unweighted_ordinal')
        expected = d3.d1.objective(logits, labels, torch.ones_like(weights))
        self.assertTrue(torch.allclose(unweighted, expected))
        self.assertFalse(torch.allclose(control, unweighted))
        for kind in ('weighted_ordinal', 'unweighted_ordinal', 'ce'):
            self.assertTrue(torch.isfinite(d3.objective(logits, labels, weights, kind)))

    def test_cpu_training_and_resume_without_test_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for split in ('train', 'val'):
                for label in range(5):
                    name = f'{split}-{label}.jpg'
                    Image.new('RGB', (12, 12), (20 + label * 30, 80, 100)).save(root / name)
                    rows.append({'relative_path': name, 'label': str(label), 'split': split, 'source_dataset': 'synthetic'})
            rows.append({'relative_path': 'missing-test.jpg', 'label': '0', 'split': 'test', 'source_dataset': 'synthetic'})
            init = root / 'init.pt'
            init.write_bytes(b'synthetic init')
            args = argparse.Namespace(trial='A', data=root, cache=root, output=root / 'run', init_checkpoint=init,
                                      epochs=2, batch=2, accumulate=2, workers=0, lr=.0001, seed=42,
                                      session_hours=1, allow_cpu=True, check_only=False)
            with patch.object(torch.cuda, 'is_available', return_value=False), \
                 patch.object(d3.d1, 'prepare', return_value=({'portable_manifest_sha256': 'synthetic'}, rows)), \
                 patch.object(d3, 'make_model', side_effect=lambda *_: TinyModel()):
                self.assertEqual(d3.run(args), 0)
                self.assertEqual(d3.run(args), 0)
            history = json.loads((args.output / 'history.json').read_text())
            self.assertEqual(len(history), 2)
            self.assertTrue((args.output / 'best_accuracy.pt').exists())
            self.assertTrue((args.output / 'best_qwk.pt').exists())
            self.assertFalse(json.loads((args.output / 'status.json').read_text())['test_evaluated'])


if __name__ == '__main__':
    unittest.main()
