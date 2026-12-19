import argparse
import os

import numpy as np
from scipy.ndimage import zoom

from config import DEFAULT_CLOUD_COVER, DEFAULT_DATE_RANGE, DEFAULT_SCALE, get_shapefile_path
from data_loader import load_districts
from indices import calculate_ndbi, calculate_ndvi, sprawl_mask
from sentinel_client import crop_data, find_images, get_band, sort_images


def do_processing(
    d_name,
    shp_path,
    date_range=None,
    cloud=DEFAULT_CLOUD_COVER,
    scale=DEFAULT_SCALE,
):
    data = load_districts(shp_path)
    if data is None or data.empty:
        print("district boundary data not available")
        return None

    d = data[data["d_name"] == d_name]
    if d.empty:
        print("district not found:", d_name)
        return None

    print("starting for", d_name)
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

    print("getting bands...")
    red, prof = get_band(tiles, "B04", s=scale)
    if red is None:
        print("could not read red band")
        return None
    nir, _ = get_band(tiles, "B08", s=scale)
    swir, _ = get_band(tiles, "B11", s=scale)
    if nir is None or swir is None:
        print("could not read required bands")
        return None

    target = red.shape
    print("shape is:", target)

    def fix_size(arr, t, name):
        if arr.shape != t:
            print("resizing", name)
            z1 = t[0] / arr.shape[0]
            z2 = t[1] / arr.shape[1]
            return zoom(arr, (z1, z2), order=0)
        return arr

    nir = fix_size(nir, target, "NIR")
    swir = fix_size(swir, target, "SWIR")

    print("clipping data...")
    crs = prof["crs"]
    geoms = d.to_crs(crs).geometry.values

    trans = prof["transform"]
    red, out_trans = crop_data(red, trans, geoms, crop=True)
    prof["transform"] = out_trans

    new_shape = red.shape
    print("new shape:", new_shape)

    nir, _ = crop_data(nir, trans, geoms, crop=True)
    swir, _ = crop_data(swir, trans, geoms, crop=True)
    nir = fix_size(nir, new_shape, "NIR Masked")
    swir = fix_size(swir, new_shape, "SWIR Masked")

    red = red.astype(float)
    nir = nir.astype(float)
    swir = swir.astype(float)

    mask = (red > 0) & (nir > 0) & (~np.isnan(red))
    red[~mask] = np.nan
    nir[~mask] = np.nan
    swir[~mask] = np.nan

    print("calculating indices...")
    ndvi = calculate_ndvi(red, nir)
    ndbi = calculate_ndbi(swir, nir)
    slums = sprawl_mask(ndvi, ndbi)

    return ndvi, ndbi, slums, prof


def summarize_scan(ndvi, ndbi, slums):
    with np.errstate(invalid="ignore"):
        return {
            "mean_ndvi": float(np.nanmean(ndvi)) if np.isfinite(ndvi).any() else None,
            "mean_ndbi": float(np.nanmean(ndbi)) if np.isfinite(ndbi).any() else None,
            "sprawl_fraction": float(np.mean(slums)) if slums.size else None,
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
