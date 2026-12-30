import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
import torch
from torch import nn

from retina_boundary_common import MonotonicHead, ordinal_loss, load_config
from compare_retina_boundary import paired_review


class BoundaryTests(unittest.TestCase):
    def test_monotonic_anchor_and_gradients(self):
        torch.manual_seed(4)
        linear = nn.Linear(8, 1)
        x = torch.randn(12, 8)
        anchor = linear(x).detach().squeeze(1)
        head = MonotonicHead(linear)
        logits = head(x)
        self.assertTrue(torch.allclose(logits[:, 1], anchor))
        self.assertTrue(torch.all(logits[:, :-1] >= logits[:, 1:]))
        loss = ordinal_loss(logits, torch.arange(12) % 5, load_config())
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(head.gaps.weight.grad)
        self.assertIsNotNone(head.at_least_two.weight.grad)

    def test_paired_identity(self):
        cfg = load_config()
        cfg['bootstrap_draws'] = 30
        grade = np.tile(np.arange(5), 20)
        y = (grade >= 2).astype(int)
        score = np.linspace(0.01, .99, len(y))
        result = paired_review(y, grade, np.arange(len(y)), score, score, .5, .5, cfg)
        self.assertEqual(result['errors_corrected'], 0)
        self.assertEqual(result['errors_introduced'], 0)
        self.assertEqual(result['decision'], 'NO_GO')
        self.assertEqual(result['paired_group_bootstrap_95']['matched_grade2_recall'], [0., 0.])


if __name__ == '__main__':
    unittest.main()
