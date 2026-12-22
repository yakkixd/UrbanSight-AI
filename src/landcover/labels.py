import numpy as np

CLASS_NAMES = ["built_up", "vegetation", "bare", "water"]
BUILT_UP = 0
IGNORE = -1

# ESA WorldCover legend -> our 4 classes. Snow/ice (70), moss/lichen (100) and no-data (0)
# are dropped: they are rare in the study area and not part of the question.
WORLDCOVER_TO_CLASS = {
    10: 1,  # tree cover
    20: 1,  # shrubland
    30: 1,  # grassland
    40: 1,  # cropland
    50: 0,  # built-up
    60: 2,  # bare / sparse vegetation
    80: 3,  # permanent water
    90: 1,  # herbaceous wetland
    95: 1,  # mangroves
}

_LUT = np.full(256, IGNORE, dtype=np.int8)
for _code, _cls in WORLDCOVER_TO_CLASS.items():
    _LUT[_code] = _cls


def remap_worldcover(codes):
    """WorldCover codes -> class ids 0..3, with -1 for ignored pixels."""
    return _LUT[np.asarray(codes, dtype=np.uint8)]
