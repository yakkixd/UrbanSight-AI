import os

import geopandas as gpd
import pandas as pd

STAT_COLUMNS = ["mean_ndvi", "mean_ndbi", "sprawl_risk"]
ID_COLUMNS = ["pc11_s_id", "pc11_d_id"]

# 2011 Census state / UT codes used by the boundary file.
STATE_NAMES = {
    "01": "Jammu & Kashmir", "02": "Himachal Pradesh", "03": "Punjab", "04": "Chandigarh",
    "05": "Uttarakhand", "06": "Haryana", "07": "Delhi", "08": "Rajasthan",
    "09": "Uttar Pradesh", "10": "Bihar", "11": "Sikkim", "12": "Arunachal Pradesh",
    "13": "Nagaland", "14": "Manipur", "15": "Mizoram", "16": "Tripura",
    "17": "Meghalaya", "18": "Assam", "19": "West Bengal", "20": "Jharkhand",
    "21": "Odisha", "22": "Chhattisgarh", "23": "Madhya Pradesh", "24": "Gujarat",
    "25": "Daman & Diu", "26": "Dadra & Nagar Haveli", "27": "Maharashtra",
    "28": "Andhra Pradesh", "29": "Karnataka", "30": "Goa", "31": "Lakshadweep",
    "32": "Kerala", "33": "Tamil Nadu", "34": "Puducherry", "35": "Andaman & Nicobar",
}


def add_identifiers(df):
    """Add `district_id` ('24-468'), `state` and a unique display `label`.

    District names are not unique in India (two Bilaspurs, two Aurangabads, ...). The label
    equals the plain name unless the name is shared, in which case the state is appended.
    """
    out = df.copy()
    if not set(ID_COLUMNS).issubset(out.columns):
        out["district_id"] = out["d_name"]
        out["state"] = ""
        out["label"] = out["d_name"]
        return out
    sid = out["pc11_s_id"].astype(str).str.strip().str.zfill(2)
    did = out["pc11_d_id"].astype(str).str.strip().str.zfill(3)
    out["district_id"] = sid + "-" + did
    out["state"] = sid.map(STATE_NAMES).fillna("Unknown")
    shared = out["d_name"].duplicated(keep=False)
    out["label"] = out["d_name"].where(~shared, out["d_name"] + " (" + out["state"] + ")")
    return out


def load_districts(path):
    if not path or not os.path.exists(path):
        print("file not found:", path)
        return None

    print("reading boundaries...")
    df = gpd.read_file(path)
    if "d_name" in df.columns:
        df = df[df["d_name"].notna() & (df["d_name"].astype(str).str.strip() != "")]
        df = df[df.geometry.notna() & ~df.geometry.is_empty]
        df = add_identifiers(df)
    print("done, loaded", len(df), "rows")
    return df


def select_district(df, name=None, district_id=None, label=None):
    """Rows for one district, matched by id, label or (as a last resort) plain name."""
    if district_id is not None and "district_id" in df.columns:
        return df[df["district_id"] == district_id]
    if label is not None and "label" in df.columns:
        match = df[df["label"] == label]
        if not match.empty:
            return match
    return df[df["d_name"] == (name if name is not None else label)]


def clean_district_stats(df):
    """Validate and tidy a statistics table.

    Rows are keyed by `district_id` when the table carries census ids, otherwise by name
    (names are then averaged, which is lossy for shared names).
    """
    missing = [c for c in ["d_name", *STAT_COLUMNS] if c not in df.columns]
    if missing:
        raise ValueError(f"district stats missing columns: {', '.join(missing)}")

    cleaned = df.dropna(subset=["d_name"]).copy()
    cleaned["d_name"] = cleaned["d_name"].astype(str).str.strip()
    cleaned = cleaned[cleaned["d_name"] != ""]
    for col in STAT_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    extra = [
        c for c in cleaned.columns
        if c not in {"d_name", *STAT_COLUMNS, *ID_COLUMNS, "district_id", "state", "label"}
    ]
    if set(ID_COLUMNS).issubset(cleaned.columns):
        cleaned = add_identifiers(cleaned)
        keys = ["district_id"]
        agg = {c: "first" for c in ["d_name", "state", "label", *ID_COLUMNS]}
        agg.update({c: "mean" for c in STAT_COLUMNS})
        for col in extra:
            agg[col] = "first"
        cleaned = cleaned.groupby(keys, as_index=False).agg(agg)
    else:
        agg = {c: "mean" for c in STAT_COLUMNS}
        for col in extra:
            agg[col] = "first"
        cleaned = cleaned.groupby("d_name", as_index=False).agg(agg)

    cleaned["sprawl_risk"] = cleaned["sprawl_risk"].clip(lower=0, upper=100)
    return cleaned


if __name__ == "__main__":
    load_districts("data/district.shp")
