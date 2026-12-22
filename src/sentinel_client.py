from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import timedelta

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.merge import merge
from rasterio.vrt import WarpedVRT

from preprocessing import harmonize_dn, item_needs_offset

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_COLLECTION = "sentinel-2-l2a"
WORLDCOVER_COLLECTION = "esa-worldcover"


def _open_catalog():
    import planetary_computer
    from pystac_client import Client

    return Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)


def find_images(bbox, date_range="2023-01-01/2023-12-31", cloud=10):
    catalog = _open_catalog()
    search = catalog.search(
        collections=[S2_COLLECTION],
        bbox=bbox,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": cloud}},
        sortby=[{"field": "eo:cloud_cover", "direction": "asc"}],
    )
    res = search.item_collection()
    print("images found:", len(res))
    return res


def find_worldcover(bbox, date_range="2021-01-01/2021-12-31"):
    """Signed hrefs of the ESA WorldCover map tiles that cover `bbox`."""
    catalog = _open_catalog()
    search = catalog.search(collections=[WORLDCOVER_COLLECTION], bbox=bbox, datetime=date_range)
    return [item.assets["map"].href for item in search.item_collection()]


def sort_images(items):
    """Keep the least cloudy scene plus tiles of the same pass (within 2 hours of it)."""
    if len(items) == 0:
        return []

    best = items[0]
    d = best.datetime
    final_list = [i for i in items if abs(i.datetime - d) < timedelta(hours=2)]
    print("using", len(final_list), "tiles from date", d.date())
    return final_list


def _downscale(ds, s, resampling):
    h = int(ds.height * s)
    w = int(ds.width * s)
    if h == 0 or w == 0:
        return None
    data = ds.read(1, out_shape=(h, w), resampling=resampling)
    trans = ds.transform * ds.transform.scale(ds.width / data.shape[-1], ds.height / data.shape[-2])
    return data, trans


def _read_item_band(item, band, s, resampling, target_crs=None):
    try:
        href = item.assets[band].href
        with rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
            GDAL_HTTP_MULTIPLEX="YES",
        ):
            with rasterio.open(href) as src:
                crs = target_crs or src.crs
                if target_crs is not None and src.crs != target_crs:
                    with WarpedVRT(src, crs=target_crs) as vrt:
                        res = _downscale(vrt, s, resampling)
                else:
                    res = _downscale(src, s, resampling)
                return res, crs
    except Exception as e:  # one bad tile should not kill the scan
        print("error reading", band, ":", e)
        return None, target_crs


def get_band(items, band, s=0.25, resampling=Resampling.bilinear, harmonize=True):
    """Read one band from every item, remove the baseline-04.00 offset, and mosaic.

    Returns (array, profile) or (None, None). 0 is treated as no-data when mosaicking so a
    tile's empty border never overwrites valid pixels from its neighbour.
    Pass harmonize=False and resampling=Resampling.nearest for categorical bands like SCL.
    """
    if not items:
        return None, None

    crs1 = None
    first_idx = None
    first_res = None
    for idx, item in enumerate(items):
        res, crs = _read_item_band(item, band, s, resampling, target_crs=None)
        if res is not None:
            crs1 = crs
            first_idx = idx
            first_res = res
            break

    if first_res is None:
        return None, None

    fetched = [(items[first_idx], first_res)]
    rest = list(items[first_idx + 1 :])
    if len(rest) == 1:
        res, _ = _read_item_band(rest[0], band, s, resampling, target_crs=crs1)
        if res is not None:
            fetched.append((rest[0], res))
    elif len(rest) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(rest))) as pool:
            results = list(pool.map(lambda it: _read_item_band(it, band, s, resampling, crs1), rest))
        for item, (res, _) in zip(rest, results):
            if res is not None:
                fetched.append((item, res))

    with ExitStack() as stack:
        datasets = []
        for item, (data, trans) in fetched:
            if harmonize:
                data = harmonize_dn(data, item_needs_offset(item))

            mf = stack.enter_context(MemoryFile())
            ds = stack.enter_context(
                mf.open(
                    driver="GTiff",
                    height=data.shape[0],
                    width=data.shape[1],
                    count=1,
                    dtype=data.dtype,
                    crs=crs1,
                    transform=trans,
                    nodata=0,
                )
            )
            ds.write(data, 1)
            datasets.append(ds)

        if not datasets:
            return None, None

        print("merging tiles...")
        img, trans = merge(datasets, nodata=0)

    prof = {
        "transform": trans,
        "height": img.shape[1],
        "width": img.shape[2],
        "crs": crs1,
        "count": 1,
    }
    return img[0], prof


def crop_data(arr, trans, shapes, crop=True):
    from rasterio.features import geometry_mask
    from rasterio.mask import mask

    r, c = arr.shape

    m = geometry_mask(shapes, transform=trans, invert=True, out_shape=(r, c))

    arr = arr.astype(float)
    arr[~m] = np.nan

    if crop:
        with MemoryFile() as mf:
            with mf.open(
                driver="GTiff",
                height=r,
                width=c,
                count=1,
                dtype=arr.dtype,
                crs=None,
                transform=trans,
            ) as dst:
                dst.write(arr, 1)

            with mf.open() as src:
                out, out_trans = mask(src, shapes, crop=True, nodata=np.nan)

        return out[0], out_trans

    return arr, trans


if __name__ == "__main__":
    b = [77.10, 28.50, 77.30, 28.70]
    res = find_images(b, date_range="2023-01-01/2023-01-30")

    if len(res) > 0:
        print("got it")
