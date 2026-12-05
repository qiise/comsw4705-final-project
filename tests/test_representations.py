"""Only the three lightweight CKA protocol checks; no model imports."""
import unittest

import numpy as np

from src.representations.compute_cka import linear_cka
from src.representations.prepare_analysis_data import DEFAULT_SELECTION, validate_selection
from src.training.config import ROOT
from src.training.prepare_data import load_pairs


class RepresentationTests(unittest.TestCase):
    def test_selected_ids_and_human_references(self):
        selection = DEFAULT_SELECTION
        if not selection.exists():
            selection = ROOT / "src/data/raw/analysis/cka_selected_ids.csv"
        rows = validate_selection(selection)
        original = load_pairs(ROOT / "data/raw/dev.tsv")
        self.assertGreater(len(rows), 0)
        self.assertEqual(len(rows), len({r["example_id"] for r in rows}))
        for row in rows:
            expected = original[int(row["example_id"].split(":")[1])]
            self.assertEqual(row["reference_cs"], expected["CS"])
            self.assertEqual(row["source_en"], expected["EN"])

    def test_identical(self):
        x = np.random.default_rng(42).normal(size=(20, 35))
        self.assertAlmostEqual(linear_cka(x, x), 1.0, places=12)

    def test_orthogonal_rotation(self):
        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(20, 35)), rng.normal(size=(20, 35))
        q, _ = np.linalg.qr(rng.normal(size=(35, 35)))
        self.assertAlmostEqual(linear_cka(x, y), linear_cka(x, y @ q), places=12)


if __name__ == "__main__":
    unittest.main()
