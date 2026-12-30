"""Small CPU-only tests for binary contracts and checkpoint continuation."""
import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import retina_binary as b
import torch
from torch import nn


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.features = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 4))
        self.backbone.classifier = nn.Sequential(nn.Linear(4, 1))

    def forward(self, x):
        return self.backbone.classifier(self.backbone.features(x))


class BinaryTests(unittest.TestCase):
    def test_mapping_and_metrics(self):
        self.assertEqual([b.binary_grade(x) for x in range(5)], [0, 0, 1, 1, 1])
        for invalid in ('', -1, 5, 'NaN', None):
            with self.assertRaises(ValueError):
                b.binary_grade(invalid)
        m = b.metrics([0, 0, 1, 1], [.1, .7, .4, .9])
        self.assertEqual(m['confusion'], {'tp': 1, 'tn': 1, 'fp': 1, 'fn': 1})
        self.assertIsNone(b.metrics([0, 0], [.1, .2])['roc_auc'])

    def test_resume(self):
        rows = [{'label': str(i % 2), 'grade': str(2 * (i % 2)), 'source_dataset': 'fixture'} for i in range(8)]

        def batches(data, a, training=False, epoch=0, seen=0):
            for i in range(seen, len(data), a.batch):
                subset = data[i:i+a.batch]
                y = torch.tensor([int(r['label']) for r in subset])
                x = torch.stack([y.float(), 1-y.float(), torch.ones_like(y).float()], 1)
                yield x, y, ['fixture'] * len(y)

        with tempfile.TemporaryDirectory() as tmp, patch.object(b, 'initialized', side_effect=lambda *args, **kw: Tiny()), patch.object(b, 'loader', side_effect=batches):
            a = argparse.Namespace(output=Path(tmp) / 'run', init=Path('unused'), device='cpu', batch=2,
                accumulate=2, size=384, seed=42, epochs=2, head_epochs=1, patience=3, session_hours=1e-12)
            record = {'train_val_sha256': 'fixture'}
            self.assertEqual(b.train(a, record, rows, rows), 3)
            a.session_hours = 1
            self.assertEqual(b.train(a, record, rows, rows), 0)
            state = torch.load(a.output / 'latest.pt', weights_only=True)
            self.assertEqual(state['epoch'], 2)
            self.assertEqual(state['seen'], 0)
            self.assertTrue((a.output / 'best_auc.pt').is_file())


if __name__ == '__main__':
    unittest.main()
