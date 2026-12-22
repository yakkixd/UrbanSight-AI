import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("URBANSIGHT_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))

# Legacy statistics file shipped with the repo (provenance unknown, see README).
LEGACY_STATS_PATH = os.path.join(PROJECT_ROOT, "src", "district_stats.csv")
# Output of the reproducible batch pipeline (src/pipeline.py). Preferred when present.
PIPELINE_STATS_PATH = os.path.join(DATA_DIR, "district_stats_v2.csv")

REPORTS_DIR = os.environ.get("URBANSIGHT_REPORTS_DIR", os.path.join(PROJECT_ROOT, "reports"))
MODEL_PATH = os.environ.get(
    "URBANSIGHT_MODEL_PATH", os.path.join(PROJECT_ROOT, "models", "landcover_rf.joblib")
)

DEFAULT_DATE_RANGE = os.environ.get("URBANSIGHT_DATE_RANGE", "2023-01-01/2023-05-30")
DEFAULT_CLOUD_COVER = int(os.environ.get("URBANSIGHT_CLOUD_COVER", "10"))
DEFAULT_SCALE = float(os.environ.get("URBANSIGHT_SCALE", "0.2"))

# ESA WorldCover v200 describes 2021, so training imagery should come from 2021 too.
TRAINING_DATE_RANGE = os.environ.get("URBANSIGHT_TRAINING_DATE_RANGE", "2021-01-01/2021-12-31")


def get_stats_path():
    """Use the explicit override, else the pipeline output, else the legacy CSV."""
    override = os.environ.get("URBANSIGHT_STATS_PATH")
    if override:
        return override
    if os.path.exists(PIPELINE_STATS_PATH):
        return PIPELINE_STATS_PATH
    return LEGACY_STATS_PATH


STATS_PATH = get_stats_path()


def get_shapefile_path():
    """Full-resolution shapefile first, then the small bundled GeoJSON used for deployment."""
    override = os.environ.get("URBANSIGHT_SHAPEFILE")
    candidates = [override] if override else []
    candidates.append(os.path.join(DATA_DIR, "district.shp"))
    candidates.append(os.path.join(DATA_DIR, "districts_simplified.geojson"))
    candidates.append(os.path.join(PROJECT_ROOT, "..", "district.shp"))
    for path in candidates:
        if path and os.path.exists(path):
            return os.path.normpath(path)
    return os.path.normpath(candidates[0] if candidates else os.path.join(DATA_DIR, "district.shp"))
