"""Tiny synthetic Sentinel-2 / WorldCover scenes written as local GeoTIFFs for offline tests."""
import os
from types import SimpleNamespace
from datetime import datetime, timezone

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject

UTM = CRS.from_epsg(32644)
WGS84 = CRS.from_epsg(4326)

# reflectance signatures (B02, B03, B04, B08, B11, B12) per class: built_up, vegetation, bare, water
SIGNATURES = {
    0: (0.12, 0.13, 0.15, 0.20, 0.28, 0.25),
    1: (0.03, 0.06, 0.04, 0.40, 0.20, 0.10),
    2: (0.15, 0.20, 0.28, 0.32, 0.40, 0.35),
    3: (0.05, 0.06, 0.04, 0.02, 0.01, 0.01),
}
BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
WORLDCOVER_CODE = {0: 50, 1: 10, 2: 60, 3: 80}


def class_map(size=256):
    """Four vertical stripes: built-up | vegetation | bare | water."""
    cm = np.zeros((size, size), dtype=np.int8)
    q = size // 4
    cm[:, q : 2 * q] = 1
    cm[:, 2 * q : 3 * q] = 2
    cm[:, 3 * q :] = 3
    return cm


def write_tif(path, arr, transform, crs, nodata=None):
    with rasterio.open(
        path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
        dtype=arr.dtype, crs=crs, transform=transform, nodata=nodata,
    ) as dst:
        dst.write(arr, 1)


def make_scene(folder, size=256, offset=1000, seed=0, cloud=True, origin=(500000.0, 2500000.0)):
    """Write B02..B12 (+SCL) and a WorldCover raster for one synthetic scene.

    10 m bands are `size` px, 20 m bands `size/2` px. Returns (hrefs dict, scl href, wc href, truth).
    """
    rng = np.random.default_rng(seed)
    os.makedirs(folder, exist_ok=True)
    truth = class_map(size)
    t10 = from_origin(origin[0], origin[1], 10, 10)
    t20 = from_origin(origin[0], origin[1], 20, 20)

    hrefs = {}
    for i, band in enumerate(BANDS):
        refl = np.vectorize(lambda c: SIGNATURES[c][i])(truth).astype(np.float32)
        refl += rng.normal(0, 0.005, refl.shape).astype(np.float32)
        dn = np.clip(np.round(refl * 1e4) + offset, 1, 65535).astype(np.uint16)
        if band in ("B11", "B12"):
            dn = dn[::2, ::2]
            tr = t20
        else:
            tr = t10
        path = os.path.join(folder, f"{band}.tif")
        write_tif(path, dn, tr, UTM, nodata=0)
        hrefs[band] = path

    scl = np.full((size // 2, size // 2), 4, dtype=np.uint8)
    if cloud:
        scl[:20, :20] = 9  # cloud patch in the top-left corner (40 x 40 px at 10 m)
    scl_path = os.path.join(folder, "SCL.tif")
    write_tif(scl_path, scl, t20, UTM, nodata=0)

    # WorldCover on a lon/lat grid, produced by reprojecting the truth map (nearest neighbour)
    codes = np.vectorize(WORLDCOVER_CODE.get)(truth).astype(np.uint8)
    from rasterio.warp import calculate_default_transform

    dst_t, w, h = calculate_default_transform(
        UTM, WGS84, size, size, left=origin[0], bottom=origin[1] - size * 10,
        right=origin[0] + size * 10, top=origin[1],
    )
    wc = np.zeros((h, w), dtype=np.uint8)
    reproject(codes, wc, src_transform=t10, src_crs=UTM, dst_transform=dst_t, dst_crs=WGS84,
              resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
    wc_path = os.path.join(folder, "worldcover.tif")
    write_tif(wc_path, wc, dst_t, WGS84, nodata=0)
    return hrefs, scl_path, wc_path, truth


def fake_item(hrefs, baseline="05.09", when=None):
    return SimpleNamespace(
        assets={k: SimpleNamespace(href=v) for k, v in hrefs.items()},
        properties={"s2:processing_baseline": baseline} if baseline else {},
        datetime=when or datetime(2023, 2, 1, 5, 0, tzinfo=timezone.utc),
    )
