import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_retina_binary import Tiny
import train_retina_binary_d7 as d7
import retina_binary as b
import torch


class WeightedTrialTest(unittest.TestCase):
    def test_pause_resume(self):
        rows = [{'label': str(i % 2), 'grade': str(2*(i % 2)), 'source_dataset': 'fixture'} for i in range(8)]
        def batches(data, a, training=False, epoch=0, seen=0):
            for i in range(seen, len(data), a.batch):
                y = torch.tensor([int(r['label']) for r in data[i:i+a.batch]])
                yield torch.stack([y.float(), 1-y.float(), torch.ones_like(y).float()], 1), y, ['fixture']*len(y)
        with tempfile.TemporaryDirectory() as tmp, patch.object(d7, 'initialized', side_effect=lambda *a, **k: Tiny()), \
                patch.object(d7, 'loader', side_effect=batches), patch.object(b, 'loader', side_effect=batches):
            a = argparse.Namespace(output=Path(tmp)/'run', init=Path('unused'), device='cpu', batch=2,
                accumulate=2, size=384, seed=42, epochs=2, head_epochs=1, patience=3, session_hours=1e-12)
            record = {'train_val_sha256': 'fixture'}
            self.assertEqual(d7.train(a, record, rows, rows), 3)
            a.session_hours = 1
            self.assertEqual(d7.train(a, record, rows, rows), 0)
            state = torch.load(a.output/'latest.pt', weights_only=True)
            self.assertEqual(state['epoch'], 2)
            self.assertEqual(state['signature']['loss'], 'sqrt_positive_weight_bce_logits')
            self.assertTrue((a.output/'best_auc.pt').exists())


if __name__ == '__main__':
    unittest.main()
