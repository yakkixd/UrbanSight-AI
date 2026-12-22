import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from analysis import summarize_scan
from config import LEGACY_STATS_PATH, get_shapefile_path
from data_loader import add_identifiers, clean_district_stats, select_district
from indices import calculate_ndbi, calculate_ndvi, normalize, sprawl_mask
from ranking import rank_summary
from reporting import generate_pdf


class IndicesTest(unittest.TestCase):
    def test_ndvi_known_values(self):
        red = np.array([0.1, 0.2])
        nir = np.array([0.3, 0.3])
        np.testing.assert_allclose(calculate_ndvi(red, nir), [0.5, 0.2])

    def test_ndbi_known_values(self):
        swir = np.array([0.3, 0.2])
        nir = np.array([0.1, 0.2])
        np.testing.assert_allclose(calculate_ndbi(swir, nir), [0.5, 0.0])

    def test_zero_denominator_is_nan(self):
        out = calculate_ndvi(np.array([0.0, 0.1]), np.array([0.0, 0.3]))
        self.assertTrue(np.isnan(out[0]))
        self.assertFalse(np.isnan(out[1]))

    def test_normalize_constant_input(self):
        np.testing.assert_allclose(normalize(np.array([2.0, 2.0])), [0.0, 0.0])

    def test_normalize_keeps_nan(self):
        out = normalize(np.array([0.0, 2.0, np.nan]))
        self.assertAlmostEqual(out[1], 1.0)
        self.assertTrue(np.isnan(out[2]))

    def test_sprawl_mask(self):
        ndvi = np.array([0.1, 0.4, 0.1, np.nan])
        ndbi = np.array([0.2, 0.2, -0.2, 0.2])
        np.testing.assert_array_equal(sprawl_mask(ndvi, ndbi), [True, False, False, False])


class StatsTest(unittest.TestCase):
    def test_clean_stats_drops_blank_and_averages_duplicates(self):
        raw = pd.DataFrame(
            {
                "d_name": ["A", "A", "B", None, "  C "],
                "mean_ndvi": [0.2, 0.4, 0.1, 0.9, 0.5],
                "mean_ndbi": [0.0, 0.2, 0.1, 0.0, 0.0],
                "sprawl_risk": [10, 30, 150, 5, -4],
            }
        )
        out = clean_district_stats(raw).set_index("d_name")
        self.assertEqual(sorted(out.index), ["A", "B", "C"])
        self.assertAlmostEqual(out.loc["A", "mean_ndvi"], 0.3)
        self.assertAlmostEqual(out.loc["A", "sprawl_risk"], 20)
        self.assertEqual(out.loc["B", "sprawl_risk"], 100)
        self.assertEqual(out.loc["C", "sprawl_risk"], 0)

    def test_clean_stats_rejects_missing_columns(self):
        with self.assertRaises(ValueError):
            clean_district_stats(pd.DataFrame({"d_name": ["A"], "mean_ndvi": [0.1]}))

    def test_shipped_csv_is_clean(self):
        out = clean_district_stats(pd.read_csv(LEGACY_STATS_PATH))
        self.assertFalse(out["district_id"].duplicated().any())
        self.assertFalse(out["d_name"].isna().any())
        self.assertTrue(out["sprawl_risk"].between(0, 100).all())
        # every district is kept: shared names are no longer merged
        self.assertEqual(len(out), 640)

    def test_shared_names_stay_separate_with_state_in_label(self):
        out = clean_district_stats(pd.read_csv(LEGACY_STATS_PATH))
        self.assertEqual(int((out["d_name"] == "Bilaspur").sum()), 2)
        labels = set(out.loc[out["d_name"] == "Bilaspur", "label"])
        self.assertEqual(labels, {"Bilaspur (Chhattisgarh)", "Bilaspur (Himachal Pradesh)"})
        self.assertIn("Agra", set(out["label"]))  # unique names are left alone

    def test_ids_keep_duplicates_apart(self):
        raw = pd.DataFrame(
            {
                "pc11_s_id": ["22", "02"],
                "pc11_d_id": ["001", "002"],
                "d_name": ["Bilaspur", "Bilaspur"],
                "mean_ndvi": [0.2, 0.6],
                "mean_ndbi": [0.1, -0.2],
                "sprawl_risk": [30, 2],
            }
        )
        out = clean_district_stats(raw)
        self.assertEqual(len(out), 2)
        hp = select_district(add_identifiers(raw), label="Bilaspur (Himachal Pradesh)")
        self.assertEqual(float(hp["mean_ndvi"].iloc[0]), 0.6)


class RankingTest(unittest.TestCase):
    def test_top_district_exceeds_everyone_else(self):
        values = pd.Series([5.0, 10.0, 20.0, 40.0])
        r = rank_summary(values, 40.0)
        self.assertEqual(r["rank"], 1)
        self.assertAlmostEqual(r["percent_lower"], 75.0)  # was reported as 0% before the fix

    def test_lowest_district(self):
        r = rank_summary(pd.Series([5.0, 10.0, 20.0]), 5.0)
        self.assertEqual(r["rank"], 3)
        self.assertEqual(r["percent_lower"], 0.0)

    def test_ignores_missing_and_handles_nan_value(self):
        values = pd.Series([1.0, np.nan, 3.0])
        self.assertEqual(rank_summary(values, 3.0)["total"], 2)
        self.assertIsNone(rank_summary(values, np.nan))


class ScanSummaryTest(unittest.TestCase):
    def test_summary_ignores_nan(self):
        ndvi = np.array([[0.2, np.nan], [0.4, np.nan]])
        ndbi = np.array([[0.1, np.nan], [0.3, np.nan]])
        slums = np.array([[True, False], [True, False]])
        stats = summarize_scan(ndvi, ndbi, slums)
        self.assertAlmostEqual(stats["mean_ndvi"], 0.3)
        self.assertAlmostEqual(stats["mean_ndbi"], 0.2)
        # fraction is taken over valid pixels only (NaN/cloud pixels are not "not sprawl")
        self.assertAlmostEqual(stats["sprawl_fraction"], 1.0)

    def test_summary_all_nan(self):
        ndvi = np.full((2, 2), np.nan)
        stats = summarize_scan(ndvi, ndvi, np.zeros((2, 2), dtype=bool))
        self.assertIsNone(stats["mean_ndvi"])


class ReportTest(unittest.TestCase):
    def test_pdf_is_generated_with_unicode_fallback(self):
        pdf = generate_pdf(
            "Bengaluru (Urban)",
            {"mean_ndvi": 0.2, "mean_ndbi": 0.3, "sprawl_risk": 55.5},
            ["High risk \u2014 vegetation loss"],
            metadata={"Date range": "2023-01-01/2023-05-30"},
        )
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 1000)

    def test_pdf_handles_missing_stats(self):
        pdf = generate_pdf("Unknown", {}, [])
        self.assertTrue(pdf.startswith(b"%PDF"))


class ConfigTest(unittest.TestCase):
    def test_shapefile_env_override(self):
        old = os.environ.get("URBANSIGHT_SHAPEFILE")
        try:
            os.environ["URBANSIGHT_SHAPEFILE"] = os.path.join(ROOT, "README.md")
            self.assertTrue(get_shapefile_path().endswith("README.md"))
        finally:
            if old is None:
                os.environ.pop("URBANSIGHT_SHAPEFILE", None)
            else:
                os.environ["URBANSIGHT_SHAPEFILE"] = old


if __name__ == "__main__":
    unittest.main()
