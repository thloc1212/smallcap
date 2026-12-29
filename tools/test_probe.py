"""Offline checks for experimental controls and effect directions."""

import tempfile
import unittest
from pathlib import Path

from probe_cases import annotate, area_cases, conflicts, intervention_cases
from probe_report import analyze, first_step


class ProbeChecks(unittest.TestCase):
    def setUp(self):
        self.vocab = {"dog": "dog", "couch": "couch", "dogs": "dog"}
        self.rows = [
            {
                "id": 1,
                "gt": ["dogs on a couch"] * 5,
                "retrieval": ["dog on couch"] * 4,
                "tiles": {"dog": [500, 400, 200] + [0] * 46, "couch": [70] * 49},
                "areas": {"dog": 0.1, "couch": 0.4},
            },
            {
                "id": 2,
                "gt": ["a couch"] * 5,
                "retrieval": ["a couch"] * 4,
                "tiles": {"couch": [60] * 49},
                "areas": {"couch": 0.6},
            },
        ]
        annotate(self.rows, self.vocab)

    def test_masks(self):
        cases = list(intervention_cases(self.rows))
        self.assertEqual(len(cases), 1)
        _, obj, t, c, _ = cases[0]
        self.assertEqual((obj, t), ("dog", 0))
        self.assertGreater(c, 2)
        _, _, tiles, control, fraction = next(area_cases(self.rows))
        self.assertEqual(tiles, [0, 1])
        self.assertEqual(len(set(control)), len(tiles))
        self.assertGreater(min(control), 2)
        self.assertGreaterEqual(fraction, 0.60)

    def test_report(self):
        self.assertEqual(conflicts(self.rows), [(0, 1, "dog", "couch")])
        self.assertEqual(first_step(["a", " d", "og"], "dog", self.vocab), 1)
        base = [
            {
                "id": 1,
                "i": 0,
                "beams": ["dog", "dog on couch", "dog"],
                "tokens": ["dog"],
                "maps": [[0.0, 1.0] + [0.0] * 48],
            }
        ]
        masks = [
            {
                "i": 0,
                "id": 1,
                "target": "dog",
                "tile": 0,
                "control": 48,
                "fraction": 0.45,
                "masked": "couch",
                "placebo": "dog on couch",
            }
        ]
        swaps = [
            {
                "i": 0,
                "j": 1,
                "id": 1,
                "target": "dog",
                "AA": "dog",
                "AB": "couch",
                "BA": "dog",
                "BB": "couch",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            res = analyze(Path(tmp), self.rows, self.vocab, base, masks, swaps)
        self.assertEqual(res["beam"]["found_in_any_alternative"], 1)
        self.assertEqual(res["mask_all"]["excess_drop"]["pp"], 100)
        self.assertEqual(res["mask_all"]["peak_on_target"], 1)
        self.assertEqual(res["swap"]["image"]["pp"], 0)
        self.assertEqual(res["swap"]["retrieval"]["pp"], 100)
        self.assertEqual(res["swap"]["introduced_B"], 1)


if __name__ == "__main__":
    unittest.main()
