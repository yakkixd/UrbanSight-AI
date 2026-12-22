import numpy as np

from indices import calculate_mndwi, calculate_ndbi, calculate_ndvi

BAND_NAMES = ["B02", "B03", "B04", "B08", "B11", "B12"]
FEATURE_NAMES = BAND_NAMES + ["ndvi", "ndbi", "mndwi"]


def build_features(reflectance):
    """Stack six reflectance bands plus NDVI, NDBI, MNDWI along a new last axis.

    `reflectance` maps band name -> array (any shape, all equal). The result has shape
    `array.shape + (9,)` in FEATURE_NAMES order.
    """
    missing = [b for b in BAND_NAMES if b not in reflectance]
    if missing:
        raise ValueError(f"missing bands: {', '.join(missing)}")
    bands = [np.asarray(reflectance[b], dtype=np.float32) for b in BAND_NAMES]
    ndvi = calculate_ndvi(reflectance["B04"], reflectance["B08"])
    ndbi = calculate_ndbi(reflectance["B11"], reflectance["B08"])
    mndwi = calculate_mndwi(reflectance["B03"], reflectance["B11"])
    return np.stack([*bands, ndvi, ndbi, mndwi], axis=-1).astype(np.float32)
