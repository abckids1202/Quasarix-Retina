import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import torch
from run_retina_e1 import source_weights, objective, E_CONFIG


class E1Tests(unittest.TestCase):
    def test_weights_and_loss(self):
        cfg = json.loads(E_CONFIG.read_text())
        rows = [{'source_dataset': s} for s in
                ['EyePACS'] * 10 + ['MMRDR_CFP'] * 5 + ['APTOS_2019'] * 2]
        w = source_weights(rows, cfg)
        self.assertAlmostEqual(sum(w[r['source_dataset']] for r in rows) / len(rows), 1)
        self.assertGreater(w['APTOS_2019'], w['EyePACS'])
        logits = torch.tensor([0.2, -0.4], requires_grad=True)
        loss = objective(logits, torch.tensor([1., 0.]), ['EyePACS', 'APTOS_2019'], w)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == '__main__':
    unittest.main()
