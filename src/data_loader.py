import os

import geopandas as gpd
import pandas as pd

STAT_COLUMNS = ["mean_ndvi", "mean_ndbi", "sprawl_risk"]


def load_districts(path):
    if not path or not os.path.exists(path):
        print("file not found:", path)
        return None

    print("reading shapefile...")
    df = gpd.read_file(path)
    print("done, loaded", len(df), "rows")
    return df


def clean_district_stats(df):
    missing = [c for c in ["d_name", *STAT_COLUMNS] if c not in df.columns]
    if missing:
        raise ValueError(f"district stats missing columns: {', '.join(missing)}")

    cleaned = df.dropna(subset=["d_name"]).copy()
    cleaned["d_name"] = cleaned["d_name"].astype(str).str.strip()
    cleaned = cleaned[cleaned["d_name"] != ""]
    for col in STAT_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.groupby("d_name", as_index=False)[STAT_COLUMNS].mean()
    cleaned["sprawl_risk"] = cleaned["sprawl_risk"].clip(lower=0, upper=100)
    return cleaned


if __name__ == "__main__":
    load_districts("data/district.shp")
