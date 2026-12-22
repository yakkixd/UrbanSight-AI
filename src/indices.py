import numpy as np


def _normalized_difference(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - b) / denom
    out = np.where(np.isclose(denom, 0), np.nan, out)
    return out


def calculate_ndvi(red, nir):
    return _normalized_difference(nir, red)


def calculate_ndbi(swir, nir):
    return _normalized_difference(swir, nir)


def calculate_mndwi(green, swir):
    """Modified NDWI (water): (Green - SWIR) / (Green + SWIR)."""
    return _normalized_difference(green, swir)


def normalize(arr):
    arr = np.asarray(arr, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.full(arr.shape, np.nan)
    mn = finite.min()
    mx = finite.max()
    if np.isclose(mx, mn):
        return np.where(np.isfinite(arr), 0.0, np.nan)
    return (arr - mn) / (mx - mn)


def sprawl_mask(ndvi, ndbi, ndvi_threshold=0.3, ndbi_threshold=0.05):
    ndvi = np.asarray(ndvi, dtype=float)
    ndbi = np.asarray(ndbi, dtype=float)
    with np.errstate(invalid="ignore"):
        mask = (ndbi > ndbi_threshold) & (ndvi < ndvi_threshold)
    return np.nan_to_num(mask, nan=False).astype(bool)
