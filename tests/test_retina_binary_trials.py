import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
import torch
from PIL import Image

from pilot_retina_binary_d8 import select
from train_retina_binary_d8 import select as select_full
from probe_retina_binary_d9 import extract, snapshot_hash
from experiment_retina_binary_cheap import best_accuracy_threshold, sensitivity_threshold, split_groups


class TrialTests(unittest.TestCase):
    def test_full_sampling_is_deterministic_with_replacement(self):
        rows = [{'grade': str(i % 5), 'relative_path': str(i)} for i in range(500)]
        selected = select_full(rows, 500, 42, 'boundary')
        self.assertEqual(selected, select_full(rows, 500, 42, 'boundary'))
        self.assertLess(len({r['relative_path'] for r in selected}), len(rows))
        self.assertEqual(len(selected), len(rows))

    def test_sampling_and_group_split(self):
        rows = [{'grade': str(i % 5), 'group_id': str(i // 2)} for i in range(500)]
        a, c = select(rows, 100, 42, 'boundary'), select(rows, 100, 42, 'boundary')
        self.assertEqual(a, c)
        self.assertEqual(len({id(x) for x in a}), 100)
        groups = split_groups(rows)
        self.assertTrue(np.all(groups[::2] == groups[1::2]))

    def test_thresholds(self):
        y, s = np.array([0, 0, 1, 1]), np.array([.1, .4, .3, .9])
        t = best_accuracy_threshold(y, s)
        self.assertEqual(int(((s >= t) == y).sum()), 3)
        self.assertEqual(sensitivity_threshold(y, s, 1), .3)

    def test_frozen_extraction_interface(self):
        class Inputs(dict):
            def to(self, device):
                return self
        def processor(images, return_tensors):
            return Inputs(pixel_values=torch.zeros(len(images), 3, 2, 2))
        def model(pixel_values):
            return SimpleNamespace(last_hidden_state=torch.ones(len(pixel_values), 2, 8))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new('RGB', (8, 8)).save(root/'a.jpg')
            z = extract([{'relative_path': 'a.jpg'}]*3,
                        argparse.Namespace(cache=root, batch=2, device='cpu'), processor, model)
            self.assertEqual(z.shape, (3, 8))
            with self.assertRaises(ValueError):
                snapshot_hash(root)


if __name__ == '__main__':
    unittest.main()
