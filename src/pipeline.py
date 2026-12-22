"""Reproducible batch pipeline: district statistics straight from Sentinel-2.

    python src/pipeline.py --districts Agra Pune --out data/district_stats_v2.csv
    python src/pipeline.py --all --resume            # long run, safe to interrupt

Score definition (documented, so it can be reproduced and challenged):

    sprawl_fraction = share of usable pixels with NDBI > 0.05 and NDVI < 0.3
    sprawl_risk     = 100 * sprawl_fraction

Usable = inside the district, not cloud/shadow/no-data (SCL), all bands valid.
`valid_fraction` says how much of the district that is; treat rows with a low value with care.
"""
import argparse
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from analysis import ML_BANDS, RULE_BANDS, scan_district
from config import (
    DEFAULT_CLOUD_COVER, DEFAULT_DATE_RANGE, DEFAULT_SCALE, MODEL_PATH, PIPELINE_STATS_PATH,
    get_shapefile_path,
)
from data_loader import load_districts
from indices import calculate_ndbi, calculate_ndvi, sprawl_mask

COLUMNS = [
    "pc11_s_id", "pc11_d_id", "d_name", "mean_ndvi", "mean_ndbi", "sprawl_fraction",
    "sprawl_risk", "builtup_fraction_ml", "wc_builtup_fraction", "valid_fraction",
    "scene_date", "date_range", "status",
]


def district_row_from_scan(scan, model_bundle=None, worldcover=None):
    """Statistics for one scanned district (pure function, easy to test).

    `worldcover` is an array of WorldCover class ids (0..3, -1 ignore) aligned to the scan grid.
    """
    b = scan["bands"]
    valid = scan["valid_mask"]
    ndvi = calculate_ndvi(b["B04"], b["B08"])
    ndbi = calculate_ndbi(b["B11"], b["B08"])
    ok = valid & np.isfinite(ndvi) & np.isfinite(ndbi)
    n = int(ok.sum())
    row = {
        "mean_ndvi": float(np.mean(ndvi[ok])) if n else np.nan,
        "mean_ndbi": float(np.mean(ndbi[ok])) if n else np.nan,
        "sprawl_fraction": float(sprawl_mask(ndvi, ndbi)[ok].mean()) if n else np.nan,
        "valid_fraction": scan["valid_fraction"],
        "scene_date": scan["scene_date"],
        "builtup_fraction_ml": np.nan,
        "wc_builtup_fraction": np.nan,
    }
    row["sprawl_risk"] = 100 * row["sprawl_fraction"] if n else np.nan

    if model_bundle is not None and all(band in b for band in ML_BANDS):
        from landcover.model import class_fractions, predict_classes

        fractions = class_fractions(predict_classes(model_bundle, b, ok))
        row["builtup_fraction_ml"] = fractions["built_up"] if fractions["built_up"] is not None else np.nan

    if worldcover is not None:
        wc_ok = ok & (worldcover >= 0)
        if wc_ok.any():
            row["wc_builtup_fraction"] = float((worldcover[wc_ok] == 0).mean())
    return row


def run(args):
    gdf = load_districts(args.boundaries)
    if gdf is None or gdf.empty:
        raise SystemExit(f"could not read boundaries at {args.boundaries}")
    gdf_all = gdf  # loaded once and reused for every district
    if not args.all:
        wanted = set(args.districts or [])
        gdf = gdf[gdf["d_name"].isin(wanted) | gdf["label"].isin(wanted)]
        if gdf.empty:
            raise SystemExit("none of the requested districts were found")

    done = set()
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        if args.resume:
            old = pd.read_csv(args.out, dtype={"pc11_s_id": str, "pc11_d_id": str})
            ok_rows = old[old["status"] == "ok"]
            done = set(
                ok_rows["pc11_s_id"].str.zfill(2) + "-" + ok_rows["pc11_d_id"].str.zfill(3)
            )
        else:  # never silently destroy earlier results
            os.replace(args.out, args.out + ".bak")
            print("existing file moved to", args.out + ".bak")

    from landcover.model import load_model

    bundle = load_model(args.model) if args.use_model else None
    if args.use_model and bundle is None:
        print("no trained model found, skipping ML column")
    bands = ML_BANDS if bundle is not None else RULE_BANDS

    rows = []
    for n, (_, d) in enumerate(gdf.iterrows(), 1):
        if d["district_id"] in done:
            continue
        print(f"[{n}/{len(gdf)}] {d['label']}")
        base = {"pc11_s_id": d["pc11_s_id"], "pc11_d_id": d["pc11_d_id"], "d_name": d["d_name"],
                "date_range": args.date_range}
        try:
            scan = scan_district(
                districts=gdf_all, bands=bands, date_range=args.date_range,
                cloud=args.cloud, scale=args.scale, district_id=d["district_id"],
            )
            if scan is None:
                rows.append({**base, "status": "no imagery"})
                continue
            wc = None
            if args.worldcover:
                from landcover.labels import remap_worldcover
                from landcover.windows import read_worldcover_aligned
                from sentinel_client import find_worldcover

                prof = scan["prof"]
                hrefs = find_worldcover(list(d.geometry.bounds))
                if hrefs:
                    wc = remap_worldcover(
                        read_worldcover_aligned(
                            hrefs, prof["crs"], prof["transform"], (prof["height"], prof["width"])
                        )
                    )
            rows.append({**base, **district_row_from_scan(scan, bundle, wc), "status": "ok"})
        except Exception as e:
            print("  failed:", e)
            rows.append({**base, "status": f"failed: {type(e).__name__}"})

        if len(rows) % 5 == 0:
            _flush(rows, args.out)
            rows = []
    _flush(rows, args.out)
    print("wrote", args.out, "at", datetime.now(timezone.utc).isoformat(timespec="seconds"))


def _flush(rows, out):
    """Merge new rows into the CSV (a re-run district replaces its old row)."""
    if not rows:
        return
    new = pd.DataFrame(rows).reindex(columns=COLUMNS)
    if os.path.exists(out):
        old = pd.read_csv(out, dtype={"pc11_s_id": str, "pc11_d_id": str})
        key = ["pc11_s_id", "pc11_d_id"]
        old = old.merge(new[key], on=key, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(out, index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--boundaries", default=get_shapefile_path())
    p.add_argument("--out", default=PIPELINE_STATS_PATH)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--districts", nargs="+", help="district names or labels")
    g.add_argument("--all", action="store_true")
    p.add_argument("--resume", action="store_true", help="skip districts already done, keep their rows")
    p.add_argument("--date-range", default=DEFAULT_DATE_RANGE)
    p.add_argument("--cloud", type=int, default=DEFAULT_CLOUD_COVER)
    p.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    p.add_argument("--use-model", action="store_true", help="add ML built-up fraction")
    p.add_argument("--model", default=MODEL_PATH)
    p.add_argument("--worldcover", action="store_true", help="add WorldCover built-up fraction for validation")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
