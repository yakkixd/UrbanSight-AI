"""Sentinel-2 L2A pre-processing helpers (pure functions, no network access).

Two things matter for correct spectral indices:

1. Processing baseline >= 04.00 (scenes from 25 Jan 2022) adds +1000 to every digital number.
   Normalised differences are sensitive to an additive offset, so it must be removed before
   NDVI/NDBI are computed. Older scenes are already on the "old" scale and are left alone.
2. The Scene Classification Layer (SCL) flags clouds, shadows and no-data pixels.
"""
from datetime import datetime, timezone

import numpy as np

BASELINE_OFFSET_DN = 1000
OFFSET_BASELINE = 4.0
OFFSET_START_DATE = datetime(2022, 1, 25, tzinfo=timezone.utc)
REFLECTANCE_SCALE = 1e-4

# SCL classes: 0 no data, 1 saturated/defective, 3 cloud shadow, 8 cloud medium prob,
# 9 cloud high prob, 10 thin cirrus. Everything else (vegetation, bare soil, water, ...) is kept.
SCL_INVALID = (0, 1, 3, 8, 9, 10)


def parse_baseline(value):
    """'05.09' -> 5.09. Returns None when the value is missing or unparsable."""
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def item_baseline(item):
    """Processing baseline of a STAC item (float) or None."""
    props = getattr(item, "properties", None) or {}
    return parse_baseline(props.get("s2:processing_baseline"))


def needs_offset(baseline, acquired=None):
    """True when the scene carries the +1000 DN offset.

    The processing baseline is authoritative; the acquisition date is only a fallback for
    items that do not expose it.
    """
    if baseline is not None:
        return baseline >= OFFSET_BASELINE
    if acquired is not None:
        if acquired.tzinfo is None:
            acquired = acquired.replace(tzinfo=timezone.utc)
        return acquired >= OFFSET_START_DATE
    return False


def item_needs_offset(item):
    return needs_offset(item_baseline(item), getattr(item, "datetime", None))


def harmonize_dn(arr, apply_offset):
    """Return float32 digital numbers on the pre-04.00 scale.

    0 means "no data" and stays 0. Valid pixels that fall to <= 0 after the shift (very dark
    water, shadows) are floored at 1 so they are not mistaken for no-data later.
    """
    out = np.asarray(arr, dtype=np.float32).copy()
    if not apply_offset:
        return out
    valid = out > 0
    out[valid] = np.maximum(out[valid] - BASELINE_OFFSET_DN, 1.0)
    return out


def to_reflectance(dn):
    """Harmonised DN -> surface reflectance; no-data (<= 0) becomes NaN."""
    dn = np.asarray(dn, dtype=np.float32)
    return np.where(dn > 0, dn * REFLECTANCE_SCALE, np.nan).astype(np.float32)


def scl_valid_mask(scl, invalid=SCL_INVALID):
    """True where the Scene Classification Layer says the pixel is usable. NaN counts as invalid."""
    scl = np.asarray(scl, dtype=float)
    finite = np.isfinite(scl)
    return finite & ~np.isin(np.where(finite, scl, -1), invalid)
