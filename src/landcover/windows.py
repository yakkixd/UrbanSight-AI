"""Read training windows from Sentinel-2 + WorldCover rasters and sample labelled pixels.

Everything here works on file paths / URLs, so it can be unit-tested with small local
GeoTIFFs; only `collect.py` talks to the STAC API.
"""
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import rowcol
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, bounds as window_bounds, from_bounds
from rasterio.windows import transform as window_transform
from shapely.geometry import Point

from landcover.features import BAND_NAMES, build_features
from landcover.labels import remap_worldcover
from preprocessing import harmonize_dn, scl_valid_mask, to_reflectance


def window_origins_in_polygon(polygon, ref_transform, ref_shape, window_px, n, rng, max_tries=2000):
    """Random (row, col) window origins whose centre lies inside `polygon` and which fit the raster.

    `polygon` must be in the raster's CRS.
    """
    height, width = ref_shape
    if height < window_px or width < window_px:
        return []
    minx, miny, maxx, maxy = polygon.bounds
    origins, seen = [], set()
    for _ in range(max_tries):
        if len(origins) >= n:
            break
        x = rng.uniform(minx, maxx)
        y = rng.uniform(miny, maxy)
        if not polygon.contains(Point(x, y)):
            continue
        row, col = rowcol(ref_transform, x, y)
        r0, c0 = int(row) - window_px // 2, int(col) - window_px // 2
        if r0 < 0 or c0 < 0 or r0 + window_px > height or c0 + window_px > width:
            continue
        key = (r0 // window_px, c0 // window_px)  # avoid heavily overlapping windows
        if key in seen:
            continue
        seen.add(key)
        origins.append((r0, c0))
    return origins


def read_s2_window(band_hrefs, scl_href, origin, window_px, apply_offset):
    """Read one window of every band on the 10 m grid of B04.

    Returns (reflectance dict, scl array, transform, crs). 20 m bands are bilinearly resampled
    to the 10 m grid, SCL uses nearest neighbour.
    """
    r0, c0 = origin
    with rasterio.open(band_hrefs["B04"]) as ref:
        win = Window(c0, r0, window_px, window_px)
        transform = window_transform(win, ref.transform)
        bounds = window_bounds(win, ref.transform)
        crs = ref.crs

    def read(href, resampling, harmonize):
        with rasterio.open(href) as src:
            w = from_bounds(*bounds, transform=src.transform)
            arr = src.read(1, window=w, out_shape=(window_px, window_px), resampling=resampling)
        return harmonize_dn(arr, apply_offset) if harmonize else arr

    reflectance = {
        band: to_reflectance(read(band_hrefs[band], Resampling.bilinear, True)) for band in BAND_NAMES
    }
    scl = read(scl_href, Resampling.nearest, False) if scl_href else None
    return reflectance, scl, transform, crs


def read_worldcover_aligned(worldcover_hrefs, dst_crs, dst_transform, shape):
    """WorldCover codes warped (nearest neighbour) onto an arbitrary destination grid."""
    height, width = shape
    out = np.zeros(shape, dtype=np.uint8)
    for href in worldcover_hrefs:
        with rasterio.open(href) as src:
            with WarpedVRT(
                src,
                crs=dst_crs,
                transform=dst_transform,
                width=width,
                height=height,
                resampling=Resampling.nearest,
                nodata=0,
            ) as vrt:
                arr = vrt.read(1)
        out = np.where(out == 0, arr, out)
    return out


def sample_window(
    band_hrefs, scl_href, worldcover_hrefs, origin, window_px, apply_offset, n_pixels, rng
):
    """Randomly sample up to `n_pixels` clean, labelled pixels from one window.

    Sampling is uniform over valid pixels (not class-balanced), so class frequencies in the
    sample reflect the real landscape and evaluation stays honest.
    Returns (features [n, 9], labels [n]) - possibly empty.
    """
    reflectance, scl, transform, crs = read_s2_window(
        band_hrefs, scl_href, origin, window_px, apply_offset
    )
    codes = read_worldcover_aligned(worldcover_hrefs, crs, transform, (window_px, window_px))
    labels = remap_worldcover(codes)

    valid = labels >= 0
    for arr in reflectance.values():
        valid &= np.isfinite(arr)
    if scl is not None:
        valid &= scl_valid_mask(scl)

    rows, cols = np.nonzero(valid)
    if rows.size == 0:
        return np.empty((0, len(BAND_NAMES) + 3), np.float32), np.empty(0, np.int8)
    pick = rng.choice(rows.size, size=min(n_pixels, rows.size), replace=False)
    rows, cols = rows[pick], cols[pick]

    feats = build_features({b: arr[rows, cols] for b, arr in reflectance.items()})
    ok = np.isfinite(feats).all(axis=1)
    return feats[ok], labels[rows, cols][ok]
