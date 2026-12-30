import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from retry_retina_phase2 import dimensions_match, inverse_orientation, orient, similarity, SIZE


class RetryTests(unittest.TestCase):
    def test_orientation_inverse(self):
        image = np.arange(35).reshape(5, 7)
        for o in range(8):
            np.testing.assert_array_equal(orient(orient(image, o), inverse_orientation(o)), image)

    def test_dimension_filter(self):
        self.assertTrue(dimensions_match((600, 400), (300, 200), 0))
        self.assertFalse(dimensions_match((600, 400), (300, 200), 1))
        self.assertTrue(dimensions_match((600, 400), (400, 600), 2))
        self.assertFalse(dimensions_match((600, 400), (600, 600), 2))

    def test_similarity(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (SIZE, SIZE), dtype=np.uint8)
        score, error = similarity(image, image)
        self.assertAlmostEqual(score, 1.0, places=5)
        self.assertEqual(error, 0)
        score, error = similarity(image, 255 - image)
        self.assertLess(score, 0.97)
        self.assertGreater(error, 0.06)


if __name__ == "__main__":
    unittest.main()
