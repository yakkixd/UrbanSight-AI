import os
import sys
import tempfile
import unittest

import numpy as np
import geopandas as gpd
from shapely.geometry import box

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import analysis
from helpers import UTM, fake_item, make_scene, write_tif
from rasterio.transform import from_origin
from sentinel_client import get_band


class GetBandTest(unittest.TestCase):
    def test_offset_removed_per_item_and_empty_borders_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            # tile A (new baseline, +1000 offset): DN 2000 -> 1000 after harmonising; its
            # right-hand 40 px are no-data. Tile B (old baseline): DN 3000 stays 3000.
            a = np.full((100, 100), 2000, np.uint16)
            a[:, 60:] = 0
            b = np.full((100, 100), 3000, np.uint16)
            write_tif(os.path.join(tmp, "a.tif"), a, from_origin(500000, 2500000, 10, 10), UTM, nodata=0)
            write_tif(os.path.join(tmp, "b.tif"), b, from_origin(500600, 2500000, 10, 10), UTM, nodata=0)
            items = [
                fake_item({"B04": os.path.join(tmp, "a.tif")}, baseline="05.09"),
                fake_item({"B04": os.path.join(tmp, "b.tif")}, baseline="02.14"),
            ]
            img, prof = get_band(items, "B04", s=1.0)
        self.assertEqual(prof["crs"], UTM)
        self.assertAlmostEqual(float(img[50, 10]), 1000.0)   # from A, offset removed
        self.assertAlmostEqual(float(img[50, 80]), 3000.0)   # from B, untouched
        self.assertAlmostEqual(float(img[50, 150]), 3000.0)  # B only

    def test_missing_band_returns_none(self):
        item = fake_item({"B04": "/nonexistent/file.tif"})
        img, prof = get_band([item], "B04", s=1.0)
        self.assertIsNone(img)
        self.assertIsNone(prof)


class ScanDistrictTest(unittest.TestCase):
    def test_full_scan_removes_offset_and_masks_clouds(self):
        with tempfile.TemporaryDirectory() as tmp:
            hrefs, scl, _, truth = make_scene(tmp, size=256, offset=1000, cloud=True)
            item = fake_item({**hrefs, "SCL": scl}, baseline="05.09")

            boundary = os.path.join(tmp, "districts.gpkg")
            poly = box(500000, 2500000 - 2560, 500000 + 2560, 2500000)
            gdf = gpd.GeoDataFrame(
                {"pc11_s_id": ["24"], "pc11_d_id": ["001"], "d_name": ["Testpur"]},
                geometry=[poly], crs=UTM,
            )
            gdf.to_file(boundary, driver="GPKG")

            original = analysis.find_images
            analysis.find_images = lambda *a, **k: [item]
            try:
                scan = analysis.scan_district("Testpur", boundary, bands=("B04", "B08", "B11"),
                                              scale=1.0, cloud=10)
                res = analysis.do_processing("Testpur", boundary, scale=1.0)
            finally:
                analysis.find_images = original

        self.assertIsNotNone(scan)
        self.assertTrue(scan["cloud_masked"])
        # a 40x40 px cloud patch out of 256x256 pixels is masked
        self.assertAlmostEqual(scan["valid_fraction"], 1 - 1600 / 65536, delta=0.02)

        ndvi, ndbi, slums, prof = res
        h, w = ndvi.shape
        veg = ndvi[:, w // 4 + 5 : w // 2 - 5]
        # signature: red 0.04, nir 0.40 -> NDVI 0.818. Skipping the offset would give ~0.56.
        self.assertAlmostEqual(float(np.nanmedian(veg)), 0.818, delta=0.03)
        self.assertLess(float(np.nanmedian(ndbi[:, w // 4 + 5 : w // 2 - 5])), -0.2)
        self.assertIn("valid_fraction", prof)
        self.assertEqual(prof["scene_date"], "2023-02-01")
        # cloud patch (top-left) is NaN, not a number
        self.assertTrue(np.isnan(ndvi[5, 5]))


if __name__ == "__main__":
    unittest.main()
