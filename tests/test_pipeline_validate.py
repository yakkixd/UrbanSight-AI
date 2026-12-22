import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from helpers import BANDS, SIGNATURES, class_map
from pipeline import COLUMNS, _flush, district_row_from_scan
from validate import validate_district_stats, write_validation_report


def fake_scan(size=64):
    truth = class_map(size)
    bands = {b: np.vectorize(lambda c: SIGNATURES[c][i])(truth).astype(np.float32) for i, b in enumerate(BANDS)}
    valid = np.ones((size, size), bool)
    valid[:, :8] = False
    for b in bands.values():
        b[~valid] = np.nan
    return {"bands": bands, "valid_mask": valid, "valid_fraction": 0.875, "scene_date": "2023-02-01"}, truth


class PipelineRowTest(unittest.TestCase):
    def test_statistics_cover_valid_pixels_only(self):
        scan, truth = fake_scan()
        row = district_row_from_scan(scan)
        self.assertAlmostEqual(row["valid_fraction"], 0.875)
        # rule flags built-up AND bare stripes (both NDBI>0.05, NDVI<0.3): 2 of 4 stripes of valid px
        valid_cols = np.arange(64) >= 8
        expected = np.isin(truth[:, valid_cols], [0, 2]).mean()
        self.assertAlmostEqual(row["sprawl_fraction"], expected, places=6)
        self.assertAlmostEqual(row["sprawl_risk"], 100 * expected, places=4)
        self.assertTrue(np.isnan(row["builtup_fraction_ml"]))

    def test_worldcover_fraction_uses_same_valid_pixels(self):
        scan, truth = fake_scan()
        wc = truth.copy()  # class ids; 0 == built-up
        row = district_row_from_scan(scan, worldcover=wc)
        valid_cols = np.arange(64) >= 8
        self.assertAlmostEqual(row["wc_builtup_fraction"], (truth[:, valid_cols] == 0).mean())

    def test_all_invalid_gives_nan_not_crash(self):
        scan, _ = fake_scan()
        scan["valid_mask"][:] = False
        row = district_row_from_scan(scan)
        self.assertTrue(np.isnan(row["mean_ndvi"]))
        self.assertTrue(np.isnan(row["sprawl_risk"]))

    def test_flush_merges_and_replaces_rerun_districts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "s.csv")
            base = {"pc11_s_id": "24", "pc11_d_id": "468", "d_name": "Kachchh"}
            _flush([{**base, "status": "failed: X"}, {"pc11_s_id": "09", "pc11_d_id": "146", "d_name": "Agra", "status": "ok"}], out)
            _flush([{**base, "status": "ok", "sprawl_risk": 12.0}], out)
            df = pd.read_csv(out, dtype={"pc11_s_id": str, "pc11_d_id": str})
        self.assertEqual(len(df), 2)
        self.assertEqual(df.loc[df.d_name == "Kachchh", "status"].iloc[0], "ok")
        self.assertEqual(list(df.columns), COLUMNS)
        self.assertEqual(df.loc[df.d_name == "Agra", "pc11_s_id"].iloc[0], "09")  # leading zero kept


class ValidationTest(unittest.TestCase):
    def frame(self):
        rng = np.random.default_rng(0)
        wc = rng.uniform(0, 0.3, 60)
        return pd.DataFrame(
            {
                "wc_builtup_fraction": wc,
                "sprawl_fraction": wc + rng.normal(0, 0.02, 60) + 0.1,  # biased but well ranked
                "builtup_fraction_ml": wc + rng.normal(0, 0.01, 60),
                "valid_fraction": 0.9,
                "status": "ok",
            }
        )

    def test_scores(self):
        r = validate_district_stats(self.frame())
        rule = r["methods"]["Threshold rule (sprawl_fraction)"]
        ml = r["methods"]["Random Forest (builtup_fraction_ml)"]
        self.assertGreater(rule["spearman"], 0.8)
        self.assertGreater(ml["mean_abs_error"], 0)
        self.assertLess(ml["mean_abs_error"], rule["mean_abs_error"])

    def test_low_coverage_and_failed_rows_are_dropped(self):
        df = self.frame()
        df.loc[:29, "valid_fraction"] = 0.2
        df.loc[30:39, "status"] = "failed: X"
        r = validate_district_stats(df)
        self.assertEqual(r["methods"]["Random Forest (builtup_fraction_ml)"]["n_districts"], 20)

    def test_missing_reference_column(self):
        with self.assertRaises(ValueError):
            validate_district_stats(pd.DataFrame({"sprawl_fraction": [0.1]}))

    def test_report_files(self):
        df = self.frame()
        with tempfile.TemporaryDirectory() as tmp:
            write_validation_report(df, validate_district_stats(df), tmp)
            self.assertTrue(os.path.exists(os.path.join(tmp, "district_validation.md")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "district_validation.png")))


if __name__ == "__main__":
    unittest.main()
