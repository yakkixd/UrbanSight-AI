import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("URBANSIGHT_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
STATS_PATH = os.environ.get(
    "URBANSIGHT_STATS_PATH", os.path.join(PROJECT_ROOT, "src", "district_stats.csv")
)
DEFAULT_DATE_RANGE = os.environ.get("URBANSIGHT_DATE_RANGE", "2023-01-01/2023-05-30")
DEFAULT_CLOUD_COVER = int(os.environ.get("URBANSIGHT_CLOUD_COVER", "10"))
DEFAULT_SCALE = float(os.environ.get("URBANSIGHT_SCALE", "0.2"))


def get_shapefile_path():
    override = os.environ.get("URBANSIGHT_SHAPEFILE")
    candidates = [override] if override else []
    candidates.append(os.path.join(DATA_DIR, "district.shp"))
    candidates.append(os.path.join(PROJECT_ROOT, "..", "district.shp"))
    for path in candidates:
        if path and os.path.exists(path):
            return os.path.normpath(path)
    return os.path.normpath(candidates[0] if candidates else os.path.join(DATA_DIR, "district.shp"))
