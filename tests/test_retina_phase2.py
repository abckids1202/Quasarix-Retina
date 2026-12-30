import random
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_retina_phase2 import (  # noqa: E402
    HammingIndex, UnionFind, hash_gray, patient_and_eye, stratified_groups, verify_hash_separation,
)
from retina_hash_index import cluster_fast  # noqa: E402


class Phase2Tests(unittest.TestCase):
    def test_compiled_components_match_brute_force(self):
        rng = random.Random(18)
        values = [[rng.getrandbits(64) for _ in range(8)] for _ in range(80)]
        values[1][3] = values[0][2] ^ 31
        values[2][0] = values[1][3]
        values[3][6] = values[0][2] ^ 63
        fast, brute = UnionFind(len(values)), UnionFind(len(values))
        fast.union(10, 11)
        brute.union(10, 11)
        cluster_fast(values, fast, progress=False)
        for i in range(len(values)):
            for j in range(i):
                if any((a ^ b).bit_count() <= 5 for a in values[i] for b in values[j]):
                    brute.union(i, j)
        for i in range(len(values)):
            for j in range(len(values)):
                self.assertEqual(fast.find(i) == fast.find(j), brute.find(i) == brute.find(j))

    def test_hamming_components_match_brute_force(self):
        rng = random.Random(42)
        values = [rng.getrandbits(64) for _ in range(250)]
        values += [values[0] ^ ((1 << n) - 1) for n in range(1, 8)]
        values += [values[0], values[5] ^ (1 << 63)]
        indexed, brute = UnionFind(len(values)), UnionFind(len(values))
        index = HammingIndex()
        for i, value in enumerate(values):
            index.add(value, i, indexed.union)
            for j in range(i):
                if (value ^ values[j]).bit_count() <= 5:
                    brute.union(i, j)
        for i in range(len(values)):
            for j in range(len(values)):
                self.assertEqual(indexed.find(i) == indexed.find(j), brute.find(i) == brute.find(j))

    def test_cross_split_links_are_detected(self):
        values = [[(0,), (31,), (63,), (0,)]]
        self.assertGreater(verify_hash_separation(values, ["train", "val", "test", "train"]), 0)
        self.assertEqual(verify_hash_separation(values, ["train"] * 4), 0)

    def test_hash_variants(self):
        rng = np.random.default_rng(42)
        image = Image.fromarray(rng.integers(0, 256, (96, 96), dtype=np.uint8))
        ph, dh = hash_gray(image)
        self.assertEqual(len(ph), 8)
        self.assertEqual(len(dh), 8)
        self.assertTrue(all(0 <= value < 2 ** 64 for value in ph + dh))

    def test_patient_ids_and_laterality(self):
        row = {"origin_group": "EyePACS:123_left", "patient_id": "EyePACS:123", "image_id": "example"}
        self.assertEqual(patient_and_eye(row, {})[:2], ("EyePACS:123", "left"))
        row["patient_id"] = "EyePACS:456"
        with self.assertRaises(ValueError):
            patient_and_eye(row, {})
        self.assertEqual(patient_and_eye({"origin_group": "MMRDR_CFP:tr000001", "patient_id": None},
                                         {"tr000001": "right"})[:2], (None, "right"))

    def test_group_split_is_deterministic(self):
        groups = {f"g{i}": [i * 2, i * 2 + 1] for i in range(500)}
        grades = [(i // 2) % 5 for i in range(1000)]
        first, counts = stratified_groups(groups, grades, 42)
        second, _ = stratified_groups(groups, grades, 42)
        self.assertEqual(first, second)
        self.assertEqual(int(counts.sum()), len(grades))
        self.assertTrue(np.all(counts > 0))
        self.assertTrue(np.allclose(counts.sum(axis=1) / len(grades), [0.8, 0.1, 0.1], atol=0.01))


if __name__ == "__main__":
    unittest.main()
