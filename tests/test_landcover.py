import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from shapely.geometry import box

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from helpers import SIGNATURES, make_scene
from landcover.features import BAND_NAMES, FEATURE_NAMES, build_features
from landcover.labels import CLASS_NAMES, remap_worldcover
from landcover.model import (
    class_fractions, evaluate, load_model, predict_classes, rule_predict_builtup, save_model,
    split_by_district, train_and_evaluate, write_report,
)
from landcover.windows import sample_window, window_origins_in_polygon
from rasterio.transform import from_origin


class LabelsFeaturesTest(unittest.TestCase):
    def test_remap_worldcover(self):
        codes = np.array([50, 10, 40, 60, 80, 90, 70, 0, 100], dtype=np.uint8)
        np.testing.assert_array_equal(remap_worldcover(codes), [0, 1, 1, 2, 3, 1, -1, -1, -1])

    def test_feature_stack_shape_and_values(self):
        refl = {b: np.full((3, 4), SIGNATURES[1][i], np.float32) for i, b in enumerate(BAND_NAMES)}
        feats = build_features(refl)
        self.assertEqual(feats.shape, (3, 4, len(FEATURE_NAMES)))
        ndvi = feats[0, 0, FEATURE_NAMES.index("ndvi")]
        self.assertAlmostEqual(float(ndvi), (0.40 - 0.04) / (0.40 + 0.04), places=4)

    def test_missing_band_is_reported(self):
        with self.assertRaises(ValueError):
            build_features({"B02": np.zeros(2)})


class WindowsTest(unittest.TestCase):
    def test_origins_stay_inside_polygon_and_raster(self):
        t = from_origin(500000, 2500000, 10, 10)
        poly = box(500000, 2500000 - 2560, 500000 + 2560, 2500000)
        rng = np.random.default_rng(1)
        origins = window_origins_in_polygon(poly, t, (256, 256), 64, 4, rng)
        self.assertGreaterEqual(len(origins), 1)
        for r, c in origins:
            self.assertTrue(0 <= r <= 256 - 64 and 0 <= c <= 256 - 64)

    def test_raster_smaller_than_window_gives_nothing(self):
        t = from_origin(0, 0, 10, 10)
        self.assertEqual(window_origins_in_polygon(box(0, -50, 50, 0), t, (30, 30), 64, 2, np.random.default_rng(0)), [])

    def test_sample_window_labels_match_truth_across_crs(self):
        """WorldCover is on a lon/lat grid, Sentinel-2 on UTM: labels must still line up."""
        with tempfile.TemporaryDirectory() as tmp:
            hrefs, scl, wc, truth = make_scene(tmp, size=256, cloud=True)
            rng = np.random.default_rng(0)
            X, y = sample_window(hrefs, scl, [wc], (0, 0), 256, True, 5000, rng)
        self.assertGreater(len(y), 2000)
        self.assertEqual(X.shape[1], len(FEATURE_NAMES))
        # each class's spectral signature should agree with its WorldCover label
        ndvi = X[:, FEATURE_NAMES.index("ndvi")]
        self.assertGreater(float(np.median(ndvi[y == 1])), 0.7)   # vegetation
        self.assertLess(float(np.median(ndvi[y == 3])), 0.0)      # water
        self.assertEqual(set(np.unique(y)), {0, 1, 2, 3})

    def test_cloudy_pixels_are_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            hrefs, scl, wc, _ = make_scene(tmp, size=256, cloud=True)
            rng = np.random.default_rng(0)
            # the 40x40 cloud patch sits in the built-up stripe; sample everything in that corner
            X, y = sample_window(hrefs, scl, [wc], (0, 0), 64, True, 10_000, rng)
        # 64x64 window has 4096 px; 1600 are cloudy
        self.assertLess(len(y), 4096 - 1500)


def synthetic_dataset(n_districts=8, seed=0):
    Xs, ys, gs = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for d in range(n_districts):
            hrefs, scl, wc, _ = make_scene(os.path.join(tmp, str(d)), seed=d, cloud=False)
            X, y = sample_window(hrefs, scl, [wc], (0, 0), 256, True, 800, np.random.default_rng(d))
            Xs.append(X); ys.append(y); gs.append(np.full(len(y), f"D{d}"))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, cls.g = synthetic_dataset()

    def test_split_never_shares_a_district(self):
        tr, te = split_by_district(self.g, test_size=0.25, seed=1)
        self.assertEqual(set(self.g[tr]) & set(self.g[te]), set())
        self.assertGreater(len(te), 0)

    def test_train_evaluate_save_predict_roundtrip(self):
        model, metrics = train_and_evaluate(self.X, self.y, self.g, n_estimators=30, cv_folds=3)
        self.assertGreater(metrics["macro_f1"], 0.9)  # synthetic classes are separable
        b = metrics["builtup_vs_rest"]
        # bare soil also satisfies the old threshold rule, so the rule must lose on precision
        self.assertGreater(b["random_forest"]["precision"], b["threshold_rule"]["precision"])
        self.assertEqual(
            metrics["data"]["n_train_districts"] + metrics["data"]["n_test_districts"], 8
        )
        self.assertIsNotNone(metrics["cross_validation"]["macro_f1_mean"])

        with tempfile.TemporaryDirectory() as tmp:
            save_model(model, os.path.join(tmp, "m.joblib"), metrics)
            bundle = load_model(os.path.join(tmp, "m.joblib"))
            write_report(metrics, os.path.join(tmp, "rep"))
            self.assertTrue(os.path.exists(os.path.join(tmp, "rep", "metrics.md")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "rep", "confusion_matrix.png")))
            hrefs, scl, wc, truth = make_scene(os.path.join(tmp, "new"), seed=99, cloud=False)
            from landcover.windows import read_s2_window

            refl, _, _, _ = read_s2_window(hrefs, scl, (0, 0), 256, True)
        valid = np.ones((256, 256), bool)
        valid[:10] = False
        cmap = predict_classes(bundle, refl, valid)
        self.assertTrue((cmap[:10] == -1).all())
        self.assertGreater(float((cmap[10:] == truth[10:]).mean()), 0.95)
        fr = class_fractions(cmap)
        self.assertAlmostEqual(fr["built_up"], 0.25, delta=0.03)
        self.assertEqual(list(fr), CLASS_NAMES)

    def test_needs_enough_districts(self):
        with self.assertRaises(ValueError):
            train_and_evaluate(self.X[:200], self.y[:200], np.array(["a"] * 100 + ["b"] * 100))

    def test_rule_baseline_flags_bare_soil(self):
        pred = rule_predict_builtup(self.X)
        self.assertTrue(pred[self.y == 0].mean() > 0.9)
        self.assertTrue(pred[self.y == 2].mean() > 0.9)  # the failure mode ML should fix


if __name__ == "__main__":
    unittest.main()
