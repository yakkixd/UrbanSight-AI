"""Build the training set: Sentinel-2 (2021) pixels labelled with ESA WorldCover (2021).

Needs internet access (Microsoft Planetary Computer). Districts are sampled round-robin
across states so the model sees deserts, plains, hills and coasts.
"""
import numpy as np
import rasterio

from config import TRAINING_DATE_RANGE
from data_loader import load_districts
from landcover.features import BAND_NAMES, FEATURE_NAMES
from landcover.windows import sample_window, window_origins_in_polygon
from preprocessing import item_needs_offset
from sentinel_client import find_images, find_worldcover


def pick_districts(gdf, n, seed):
    """Round-robin over states in random order so no single state dominates."""
    rng = np.random.default_rng(seed)
    pools = {
        s: list(rng.permutation(g.index.to_numpy()))
        for s, g in gdf.groupby("state")
    }
    states = list(rng.permutation(list(pools)))
    chosen = []
    while len(chosen) < n and any(pools.values()):
        for s in states:
            if pools[s] and len(chosen) < n:
                chosen.append(pools[s].pop())
    return gdf.loc[chosen]


def collect_training_data(
    boundary_path,
    out_path,
    n_districts=60,
    windows_per_district=3,
    window_px=256,
    pixels_per_window=1500,
    cloud=10,
    seed=42,
    date_range=TRAINING_DATE_RANGE,
):
    import geopandas as gpd

    gdf = load_districts(boundary_path)
    if gdf is None or gdf.empty:
        raise SystemExit(f"could not read boundaries at {boundary_path}")
    rng = np.random.default_rng(seed)
    chosen = pick_districts(gdf, n_districts, seed)

    X_parts, y_parts, g_parts = [], [], []
    for n, (_, row) in enumerate(chosen.iterrows(), 1):
        name = row["label"]
        print(f"[{n}/{len(chosen)}] {name}")
        try:
            bbox = list(row.geometry.bounds)
            items = list(find_images(bbox, date_range=date_range, cloud=cloud))[:5]
            wc_hrefs = find_worldcover(bbox)
            if not items or not wc_hrefs:
                print("  no imagery or no WorldCover, skipping")
                continue

            got = 0
            for item in items:
                if got >= windows_per_district:
                    break
                hrefs = {b: item.assets[b].href for b in BAND_NAMES}
                scl_href = item.assets["SCL"].href
                with rasterio.open(hrefs["B04"]) as ref:
                    poly = (
                        gpd.GeoSeries([row.geometry], crs=gdf.crs).to_crs(ref.crs).iloc[0]
                    )
                    origins = window_origins_in_polygon(
                        poly, ref.transform, (ref.height, ref.width), window_px,
                        windows_per_district - got, rng,
                    )
                for origin in origins:
                    X, y = sample_window(
                        hrefs, scl_href, wc_hrefs, origin, window_px,
                        item_needs_offset(item), pixels_per_window, rng,
                    )
                    if len(y) == 0:
                        continue
                    X_parts.append(X)
                    y_parts.append(y)
                    g_parts.append(np.full(len(y), row["district_id"]))
                    got += 1
            print(f"  windows used: {got}")
        except Exception as e:  # keep going, one district must not abort a long run
            print("  failed:", e)

    if not X_parts:
        raise SystemExit("no training samples collected")
    np.savez_compressed(
        out_path,
        X=np.concatenate(X_parts),
        y=np.concatenate(y_parts),
        groups=np.concatenate(g_parts),
        feature_names=np.array(FEATURE_NAMES),
    )
    print("saved", out_path)
