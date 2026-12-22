import os
import sys
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from preprocessing import (
    harmonize_dn, item_baseline, needs_offset, parse_baseline, scl_valid_mask, to_reflectance,
)


class OffsetTest(unittest.TestCase):
    def test_parse_baseline(self):
        self.assertAlmostEqual(parse_baseline("05.09"), 5.09)
        self.assertIsNone(parse_baseline(None))
        self.assertIsNone(parse_baseline("n/a"))

    def test_needs_offset_uses_baseline_first(self):
        self.assertTrue(needs_offset(4.0))
        self.assertTrue(needs_offset(5.09))
        self.assertFalse(needs_offset(3.0))
        # baseline beats date
        self.assertFalse(needs_offset(2.14, datetime(2023, 1, 1, tzinfo=timezone.utc)))

    def test_needs_offset_falls_back_to_date(self):
        self.assertTrue(needs_offset(None, datetime(2023, 1, 1, tzinfo=timezone.utc)))
        self.assertFalse(needs_offset(None, datetime(2021, 1, 1, tzinfo=timezone.utc)))
        self.assertFalse(needs_offset(None, None))

    def test_item_baseline(self):
        item = SimpleNamespace(properties={"s2:processing_baseline": "05.10"})
        self.assertAlmostEqual(item_baseline(item), 5.10)

    def test_harmonize_subtracts_offset_and_keeps_nodata(self):
        out = harmonize_dn(np.array([0, 1000, 1500, 3000], dtype=np.uint16), True)
        np.testing.assert_allclose(out, [0, 1, 500, 2000])

    def test_harmonize_noop_for_old_baseline(self):
        out = harmonize_dn(np.array([0, 500, 3000]), False)
        np.testing.assert_allclose(out, [0, 500, 3000])

    def test_offset_changes_ndvi_noticeably(self):
        # raw DNs of a vegetated pixel in a post-2022 scene: red 1400, nir 5000
        red_raw, nir_raw = np.array([1400.0]), np.array([5000.0])
        naive = (nir_raw - red_raw) / (nir_raw + red_raw)
        fixed_r, fixed_n = harmonize_dn(red_raw, True), harmonize_dn(nir_raw, True)
        fixed = (fixed_n - fixed_r) / (fixed_n + fixed_r)
        self.assertAlmostEqual(float(naive[0]), 0.5625, places=3)
        self.assertAlmostEqual(float(fixed[0]), 0.818, places=3)

    def test_reflectance_nodata_is_nan(self):
        out = to_reflectance(np.array([0, 2000]))
        self.assertTrue(np.isnan(out[0]))
        self.assertAlmostEqual(float(out[1]), 0.2, places=5)


class SclTest(unittest.TestCase):
    def test_masks_cloud_shadow_cirrus_nodata(self):
        scl = np.array([0, 1, 3, 4, 5, 6, 8, 9, 10, np.nan])
        np.testing.assert_array_equal(
            scl_valid_mask(scl), [False, False, False, True, True, True, False, False, False, False]
        )


if __name__ == "__main__":
    unittest.main()
