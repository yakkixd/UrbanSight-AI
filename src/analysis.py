import argparse
import os

import numpy as np
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from scipy.ndimage import zoom

from config import DEFAULT_CLOUD_COVER, DEFAULT_DATE_RANGE, DEFAULT_SCALE, get_shapefile_path
from data_loader import load_districts, select_district
from indices import calculate_ndbi, calculate_ndvi, sprawl_mask
from preprocessing import scl_valid_mask, to_reflectance
from sentinel_client import crop_data, find_images, get_band, sort_images

RULE_BANDS = ("B04", "B08", "B11")
ML_BANDS = ("B02", "B03", "B04", "B08", "B11", "B12")


def _fix_size(arr, target, name, order=0):
    if arr.shape != target:
        print("resizing", name)
        return zoom(arr, (target[0] / arr.shape[0], target[1] / arr.shape[1]), order=order)
    return arr


def scan_district(
    d_name=None,
    shp_path=None,
    bands=RULE_BANDS,
    date_range=None,
    cloud=DEFAULT_CLOUD_COVER,
    scale=DEFAULT_SCALE,
    use_scl=True,
    district_id=None,
    label=None,
    districts=None,
):
    """Download, mosaic, clip and clean the requested bands for one district.

    Returns a dict with:
      bands          {name: 2-D harmonised reflectance, NaN where invalid/cloudy/outside}
      valid_mask     True where every band is usable
      prof           rasterio-style profile of the clipped grid (crs, transform, ...)
      cloud_masked   whether the SCL cloud mask was applied
      valid_fraction share of the district's pixels that are usable (coverage x cloud-free)
      scene_date     acquisition date of the scene used
    or None when nothing could be produced.
    """
    data = districts if districts is not None else load_districts(shp_path)
    if data is None or data.empty:
        print("district boundary data not available")
        return None

    d = select_district(data, name=d_name, district_id=district_id, label=label)
    if d.empty:
        print("district not found:", d_name or label or district_id)
        return None

    print("starting for", d_name or label or district_id)
    b = d.total_bounds
    bbox = [b[0], b[1], b[2], b[3]]

    print("searching images...")
    items = find_images(bbox, date_range=date_range or DEFAULT_DATE_RANGE, cloud=cloud)
    if len(items) == 0:
        print("no images")
        return None

    tiles = sort_images(items)
    if not tiles:
        print("no tiles in matching acquisition")
        return None
    scene_date = tiles[0].datetime.date().isoformat()

    print("getting bands...")
    raw = {}
    first, prof = get_band(tiles, bands[0], s=scale)
    if first is None:
        print("could not read", bands[0])
        return None
    raw[bands[0]] = first
    target = first.shape
    print("shape is:", target)

    for band in bands[1:]:
        arr, _ = get_band(tiles, band, s=scale)
        if arr is None:
            print("could not read", band)
            return None
        raw[band] = _fix_size(arr, target, band)

    scl = None
    if use_scl:
        scl_arr, _ = get_band(tiles, "SCL", s=scale, resampling=Resampling.nearest, harmonize=False)
        if scl_arr is not None:
            scl = _fix_size(scl_arr, target, "SCL")
        else:
            print("SCL unavailable, continuing without cloud masking")

    print("clipping data...")
    crs = prof["crs"]
    geoms = d.to_crs(crs).geometry.values
    trans = prof["transform"]

    cropped = {}
    out_trans = trans
    new_shape = None
    for name, arr in raw.items():
        c, t = crop_data(arr, trans, geoms, crop=True)
        if new_shape is None:
            new_shape, out_trans = c.shape, t
            print("new shape:", new_shape)
        cropped[name] = _fix_size(c, new_shape, name + " masked")
    if scl is not None:
        scl_c, _ = crop_data(scl, trans, geoms, crop=True)
        scl = _fix_size(scl_c, new_shape, "SCL masked")

    inside = geometry_mask(geoms, transform=out_trans, invert=True, out_shape=new_shape)

    valid = inside.copy()
    for arr in cropped.values():
        valid &= np.isfinite(arr) & (arr > 0)
    if scl is not None:
        valid &= scl_valid_mask(scl)

    reflectance = {}
    for name, arr in cropped.items():
        refl = to_reflectance(np.where(valid, arr, 0))
        reflectance[name] = refl

    prof = dict(prof)
    prof["transform"] = out_trans
    prof["height"], prof["width"] = new_shape
    n_inside = int(inside.sum())
    valid_fraction = float(valid.sum() / n_inside) if n_inside else 0.0

    return {
        "bands": reflectance,
        "valid_mask": valid,
        "prof": prof,
        "valid_fraction": valid_fraction,
        "scene_date": scene_date,
        "cloud_masked": scl is not None,
    }


def do_processing(
    d_name=None,
    shp_path=None,
    date_range=None,
    cloud=DEFAULT_CLOUD_COVER,
    scale=DEFAULT_SCALE,
    district_id=None,
    label=None,
):
    """Rule-based scan: returns (ndvi, ndbi, sprawl_mask, profile) or None."""
    scan = scan_district(
        d_name,
        shp_path,
        bands=RULE_BANDS,
        date_range=date_range,
        cloud=cloud,
        scale=scale,
        district_id=district_id,
        label=label,
    )
    if scan is None:
        return None

    b = scan["bands"]
    print("calculating indices...")
    ndvi = calculate_ndvi(b["B04"], b["B08"])
    ndbi = calculate_ndbi(b["B11"], b["B08"])
    slums = sprawl_mask(ndvi, ndbi)
    prof = dict(scan["prof"])
    prof["valid_fraction"] = scan["valid_fraction"]
    prof["scene_date"] = scan["scene_date"]
    prof["cloud_masked"] = scan["cloud_masked"]
    return ndvi, ndbi, slums, prof


def summarize_scan(ndvi, ndbi, slums):
    """Means over valid pixels; sprawl fraction is also over valid pixels only."""
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(ndvi) & np.isfinite(ndbi)
        n_valid = int(valid.sum())
        return {
            "mean_ndvi": float(np.nanmean(ndvi)) if np.isfinite(ndvi).any() else None,
            "mean_ndbi": float(np.nanmean(ndbi)) if np.isfinite(ndbi).any() else None,
            "sprawl_fraction": float(np.asarray(slums)[valid].mean()) if n_valid else None,
        }


def run_main(name, path, out="output", date_range=None, cloud=DEFAULT_CLOUD_COVER, scale=DEFAULT_SCALE):
    import matplotlib.pyplot as plt

    res = do_processing(name, path, date_range=date_range, cloud=cloud, scale=scale)
    if res is None:
        return

    ndvi, ndbi, slums, prof = res
    stats = summarize_scan(ndvi, ndbi, slums)
    print("stats for ndvi:", stats["mean_ndvi"])
    print("stats for ndbi:", stats["mean_ndbi"])
    print("sprawl fraction:", stats["sprawl_fraction"])
    print("usable pixels:", f"{100 * prof['valid_fraction']:.1f}%", "scene:", prof["scene_date"])

    os.makedirs(out, exist_ok=True)

    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.title("NDVI")
    plt.imshow(ndvi, cmap="RdYlGn", vmin=-1, vmax=1)

    plt.subplot(1, 3, 2)
    plt.title("NDBI")
    plt.imshow(ndbi, cmap="gray", vmin=-1, vmax=1)

    plt.subplot(1, 3, 3)
    plt.title("Sprawl")
    plt.imshow(slums, cmap="Reds")

    fname = os.path.join(out, f"{name}_res.png")
    plt.savefig(fname)
    print("saved to", fname)
    plt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Compute NDVI, NDBI and sprawl mask for one district.")
    p.add_argument("--district", type=str, default="Mahesana")
    p.add_argument("--shapefile", type=str, default=get_shapefile_path())
    p.add_argument("--date-range", type=str, default=DEFAULT_DATE_RANGE)
    p.add_argument("--cloud", type=int, default=DEFAULT_CLOUD_COVER)
    p.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    p.add_argument("--out", type=str, default="output")

    a = p.parse_args()
    run_main(a.district, a.shapefile, out=a.out, date_range=a.date_range, cloud=a.cloud, scale=a.scale)
