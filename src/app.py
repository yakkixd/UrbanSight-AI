import json
import os
import sys

import altair as alt
import branca.colormap as cm
import folium
import folium.plugins
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from matplotlib.colors import ListedColormap
from rasterio.transform import array_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely.geometry import Point
from streamlit_folium import st_folium

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analysis import ML_BANDS, RULE_BANDS, scan_district, summarize_scan
from config import (
    DEFAULT_CLOUD_COVER, DEFAULT_DATE_RANGE, DEFAULT_SCALE, LEGACY_STATS_PATH, MODEL_PATH,
    REPORTS_DIR, STATS_PATH, get_shapefile_path,
)
from data_loader import ID_COLUMNS, STAT_COLUMNS, clean_district_stats, load_districts
from indices import calculate_ndbi, calculate_ndvi, sprawl_mask
from ranking import rank_summary
from reporting import generate_pdf

st.set_page_config(
    page_title="UrbanSight AI",
    layout="wide",
    initial_sidebar_state="auto",
)


def load_css(file_name):
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.error(f"CSS file not found: {file_name}")


load_css(os.path.join(os.path.dirname(os.path.abspath(__file__)), "style.css"))

SHAPEFILE_PATH = get_shapefile_path()
USING_LEGACY_STATS = os.path.abspath(STATS_PATH) == os.path.abspath(LEGACY_STATS_PATH)


@st.cache_data
def get_table(boundary_path, stats_path):
    """District table: statistics joined to (simplified) boundaries when those are available."""
    stats = None
    if os.path.exists(stats_path):
        stats = clean_district_stats(
            pd.read_csv(stats_path, dtype={c: str for c in ID_COLUMNS})
        )

    bounds = load_districts(boundary_path) if os.path.exists(boundary_path) else None
    if bounds is None or bounds.empty or "d_name" not in bounds.columns:
        return stats, False
    bounds = bounds.copy()
    bounds["geometry"] = bounds["geometry"].simplify(0.01)  # display only; scans reload full detail
    bounds = bounds[["district_id", "d_name", "state", "label", "geometry"]]
    if stats is None:
        for col in STAT_COLUMNS:
            bounds[col] = np.nan
        return bounds, True

    if stats["district_id"].ne(stats["d_name"]).any():  # stats carry census ids
        extra = stats.drop(columns=[c for c in ["d_name", "state", "label", *ID_COLUMNS] if c in stats])
        merged = bounds.merge(extra, on="district_id", how="left")
    else:  # name-only statistics: fall back to name matching
        extra = stats.drop(columns=[c for c in ["district_id", "state", "label", *ID_COLUMNS] if c in stats])
        merged = bounds.merge(extra, on="d_name", how="left")
    return merged, True


table, has_geometry = get_table(SHAPEFILE_PATH, STATS_PATH)
if table is None or len(table) == 0:
    st.error("No district statistics or boundary data available.")
    st.stop()
if not has_geometry:
    st.info(
        f"District boundary file not found at `{SHAPEFILE_PATH}`, so the map is hidden. "
        "Place `district.shp` (with `.shx`, `.dbf`, `.prj`) in `data/`, or set `URBANSIGHT_SHAPEFILE`."
    )
if not table["sprawl_risk"].notna().any():
    st.warning("Boundaries loaded but no statistics matched; check the statistics file.")

gdf = table.dropna(subset=["d_name"]).reset_index(drop=True)
label_list = sorted(gdf["label"].unique())


def interpret_ndvi(val):
    if pd.isna(val):
        return "No data", "#86868b"
    if val > 0.4:
        return "Very Green (Healthy)", "#30d158"
    if val > 0.2:
        return "Moderate Greenery", "#ff9f0a"
    return "Sparse Vegetation", "#ff453a"


def interpret_ndbi(val):
    if pd.isna(val):
        return "No data", "#86868b"
    if val > 0.1:
        return "High Urban Density", "#ff453a"
    if val > -0.1:
        return "Moderate Built-up", "#ff9f0a"
    return "Low Urbanization", "#30d158"


def interpret_risk(val):
    if pd.isna(val):
        return "No data", "#86868b"
    if val > 50:
        return "Critical Sprawl", "#ff453a"
    if val > 20:
        return "Warning Level", "#ff9f0a"
    return "Stable", "#30d158"


def fmt_num(value, decimals=2):
    return "N/A" if pd.isna(value) else f"{value:.{decimals}f}"


AXIS_STYLE = dict(
    labelColor="#f5f5f7",
    titleColor="#f5f5f7",
    gridColor="rgba(255, 255, 255, 0.1)",
    domainColor="rgba(255, 255, 255, 0.25)",
    tickColor="rgba(255, 255, 255, 0.25)",
)


CLASS_COLORS = ["#ff453a", "#30d158", "#d9b26f", "#2997ff"]  # built-up, vegetation, bare, water
CLASS_LABELS = ["Built-up", "Vegetation", "Bare / sparse", "Water"]
model_bundle = None
if os.path.exists(MODEL_PATH):
    try:
        from landcover.model import load_model

        model_bundle = load_model(MODEL_PATH)
    except Exception as e:  # a broken model file should not take the dashboard down
        st.warning(f"Land-cover model could not be loaded: {e}")


@st.cache_data
def get_district_geometry(boundary_path, district_id):
    """Return a single district's geometry at higher detail for zoomed-in display."""
    bounds = load_districts(boundary_path)
    match = bounds.loc[bounds["district_id"] == district_id, ["geometry"]]
    if match.empty:
        return None
    return match.iloc[0]["geometry"].simplify(0.001)


def _round_coords(obj, ndigits=4):
    if isinstance(obj, list):
        return [_round_coords(item, ndigits) for item in obj]
    if isinstance(obj, float):
        return round(obj, ndigits)
    return obj


def _rounded_geojson(frame, ndigits=4):
    gj = json.loads(frame.to_json())
    for f in gj["features"]:
        if f.get("geometry") is not None:
            f["geometry"]["coordinates"] = _round_coords(f["geometry"]["coordinates"], ndigits)
    return gj


@st.cache_data
def get_india_folium_geojson(boundary_path, stats_path):
    """Pre-serialized GeoJSON FeatureCollection for the zoomable India Folium map."""
    frame, has_geom = get_table(boundary_path, stats_path)
    if not has_geom or frame is None:
        return None
    clean = frame.dropna(subset=["d_name"])[
        ["label", "state", "sprawl_risk", "mean_ndvi", "mean_ndbi", "geometry"]
    ].copy()
    clean["sprawl_risk_str"] = clean["sprawl_risk"].map(lambda v: "N/A" if pd.isna(v) else f"{v:.1f} / 100")
    clean["ndvi_str"] = clean["mean_ndvi"].map(lambda v: "N/A" if pd.isna(v) else f"{v:.2f}")
    clean["ndbi_str"] = clean["mean_ndbi"].map(lambda v: "N/A" if pd.isna(v) else f"{v:.2f}")
    return _rounded_geojson(clean, ndigits=4)


def _extract_clicked_point(map_state):
    if not isinstance(map_state, dict):
        return None
    pt = map_state.get("last_object_clicked")
    if isinstance(pt, dict) and pt.get("lat") is not None and pt.get("lng") is not None:
        return float(pt["lat"]), float(pt["lng"])
    return None


def _find_district_at_point(frame, lat, lng):
    pt = Point(lng, lat)
    hits = frame[frame.geometry.contains(pt)]
    if hits.empty:
        hits = frame[frame.geometry.intersects(pt)]
    if hits.empty:
        dists = frame.geometry.distance(pt)
        if not dists.empty and dists.min() < 0.03:
            return frame.loc[dists.idxmin(), "label"]
        return None
    return hits.iloc[0]["label"]


def _clear_selected_district():
    st.session_state.selected_district = None
    st.session_state.map_version += 1


def _add_base_layers(m):
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Dark Map",
        control=True,
    ).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Dark Map Labels",
        overlay=True,
        control=True,
    ).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Street Map", control=True).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Satellite",
        control=True,
    ).add_to(m)
    folium.plugins.Fullscreen(position="topleft").add_to(m)


def build_india_map(geojson_data):
    m = folium.Map(location=[22.5, 80.5], zoom_start=5, tiles=None, control_scale=True)
    _add_base_layers(m)

    colormap = cm.LinearColormap(
        colors=["#fee5d9", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"],
        vmin=0,
        vmax=60,
        caption="Sprawl Risk (0–100; grey = no data)",
    )

    def _style(feature):
        val = feature["properties"].get("sprawl_risk")
        fill = "#6e6e73" if val is None or pd.isna(val) else colormap(max(0, min(60, float(val))))
        return {
            "fillColor": fill,
            "color": "#3a3a3c",
            "weight": 0.7,
            "fillOpacity": 0.68,
        }

    def _highlight(_feature):
        return {
            "weight": 2.5,
            "color": "#ffffff",
            "fillOpacity": 0.88,
        }

    districts_layer = folium.GeoJson(
        geojson_data,
        name="Districts",
        style_function=_style,
        highlight_function=_highlight,
        tooltip=folium.GeoJsonTooltip(
            fields=["label", "state", "sprawl_risk_str", "ndvi_str", "ndbi_str"],
            aliases=["District:", "State:", "Sprawl risk:", "NDVI:", "NDBI:"],
            sticky=True,
        ),
    ).add_to(m)

    folium.plugins.Search(
        layer=districts_layer,
        geom_type="Polygon",
        placeholder="Search district on map...",
        collapsed=False,
        search_label="label",
        weight=3,
    ).add_to(m)

    folium.LayerControl(position="topright", collapsed=True).add_to(m)
    return m


def _reproject_to_wgs84(arr, prof, max_dim=900):
    src_crs = prof["crs"]
    src_trans = prof["transform"]
    h, w = arr.shape
    left, bottom, right, top = array_bounds(h, w, src_trans)
    dst_trans, dst_w, dst_h = calculate_default_transform(src_crs, "EPSG:4326", w, h, left, bottom, right, top)
    if max(dst_w, dst_h) > max_dim:
        factor = max(dst_w, dst_h) / max_dim
        dst_w = max(1, int(round(dst_w / factor)))
        dst_h = max(1, int(round(dst_h / factor)))
        dst_trans = dst_trans * dst_trans.scale(
            (dst_w * factor) / dst_w, (dst_h * factor) / dst_h
        )
    dst = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
    reproject(
        source=arr.astype(np.float32),
        destination=dst,
        src_transform=src_trans,
        src_crs=src_crs,
        dst_transform=dst_trans,
        dst_crs="EPSG:4326",
        src_nodata=np.nan,
        dst_nodata=np.nan,
        resampling=Resampling.nearest,
    )
    w_lon, s_lat, e_lon, n_lat = array_bounds(dst_h, dst_w, dst_trans)
    return dst, [[s_lat, w_lon], [n_lat, e_lon]]


def _colorize_overlay(scan, layer_name):
    ndvi, ndbi, mask_arr, class_map = scan["ndvi"], scan["ndbi"], scan["mask"], scan["class_map"]
    prof = scan["prof"]

    if layer_name == "Sprawl Intensity (NDBI − NDVI)":
        raw = np.where(np.isfinite(ndvi) & np.isfinite(ndbi), ndbi - ndvi, np.nan)
        warped, bounds = _reproject_to_wgs84(raw, prof)
        valid = np.isfinite(warped)
        norm = np.clip((warped - (-0.6)) / 1.0, 0.0, 1.0)
        rgba = (plt.get_cmap("RdYlGn_r")(np.where(valid, norm, 0.0)) * 255).astype(np.uint8)
        rgba[~valid, 3] = 0
        legend = "Green = vegetated · Yellow = mixed · Red = high built-up / bare pressure"
        return rgba, bounds, legend

    if layer_name == "Sprawl Hotspots (Rule Mask)":
        valid_src = np.isfinite(ndvi) & np.isfinite(ndbi)
        raw = np.where(valid_src, np.where(mask_arr, 1.0, 0.0), np.nan)
        warped, bounds = _reproject_to_wgs84(raw, prof)
        rgba = np.zeros((*warped.shape, 4), dtype=np.uint8)
        is_sprawl = warped > 0.5
        is_clear = np.isfinite(warped) & (~is_sprawl)
        rgba[is_sprawl] = [255, 69, 58, 235]
        rgba[is_clear] = [48, 209, 88, 95]
        legend = "Red = rule-flagged sprawl/bare pixels (NDBI > 0.05 & NDVI < 0.3) · Green = other clear pixels"
        return rgba, bounds, legend

    if layer_name == "Vegetation (NDVI)":
        warped, bounds = _reproject_to_wgs84(ndvi, prof)
        valid = np.isfinite(warped)
        norm = np.clip((warped - (-0.2)) / 1.0, 0.0, 1.0)
        rgba = (plt.get_cmap("RdYlGn")(np.where(valid, norm, 0.0)) * 255).astype(np.uint8)
        rgba[~valid, 3] = 0
        legend = "Red = sparse/built-up (−0.2) · Yellow = moderate · Green = dense vegetation (0.8)"
        return rgba, bounds, legend

    if layer_name == "Built-up (NDBI)":
        warped, bounds = _reproject_to_wgs84(ndbi, prof)
        valid = np.isfinite(warped)
        norm = np.clip((warped - (-0.4)) / 0.8, 0.0, 1.0)
        rgba = (plt.get_cmap("YlOrRd")(np.where(valid, norm, 0.0)) * 255).astype(np.uint8)
        rgba[~valid, 3] = 0
        legend = "Light yellow = low built-up (−0.4) · Deep red = strong built-up / bare signal (+0.4)"
        return rgba, bounds, legend

    # ML Land Cover
    raw = np.where(class_map >= 0, class_map.astype(np.float32), np.nan)
    warped, bounds = _reproject_to_wgs84(raw, prof)
    rgba = np.zeros((*warped.shape, 4), dtype=np.uint8)
    palette = [(255, 69, 58, 230), (48, 209, 88, 200), (217, 178, 111, 210), (41, 151, 255, 220)]
    for cls_idx, color in enumerate(palette):
        rgba[np.isclose(warped, cls_idx, atol=0.3)] = color
    legend = "Red = Built-up · Green = Vegetation · Tan = Bare / sparse · Blue = Water"
    return rgba, bounds, legend


def build_district_map(row_gdf, scan=None, layer_name="Sprawl Intensity (NDBI − NDVI)", opacity=0.75):
    geom = row_gdf.iloc[0]["geometry"]
    minx, miny, maxx, maxy = geom.bounds
    center = [(miny + maxy) / 2, (minx + maxx) / 2]
    m = folium.Map(location=center, zoom_start=9, tiles=None, control_scale=True)
    _add_base_layers(m)
    m.fit_bounds([[miny, minx], [maxy, maxx]])

    legend_text = None
    if scan is not None and scan.get("prof") is not None:
        rgba, overlay_bounds, legend_text = _colorize_overlay(scan, layer_name)
        folium.raster_layers.ImageOverlay(
            image=rgba,
            bounds=overlay_bounds,
            opacity=opacity,
            name=layer_name,
            interactive=False,
            zindex=2,
        ).add_to(m)

    val = row_gdf.iloc[0]["sprawl_risk"]
    colormap = cm.LinearColormap(
        colors=["#fee5d9", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"],
        vmin=0,
        vmax=60,
    )
    summary_fill = "#6e6e73" if pd.isna(val) else colormap(max(0, min(60, float(val))))

    display_df = row_gdf[["label", "state", "sprawl_risk", "mean_ndvi", "mean_ndbi", "geometry"]].copy()
    display_df["sprawl_risk_str"] = display_df["sprawl_risk"].map(
        lambda v: "N/A" if pd.isna(v) else f"{v:.1f} / 100"
    )
    display_df["ndvi_str"] = display_df["mean_ndvi"].map(lambda v: "N/A" if pd.isna(v) else f"{v:.2f}")
    display_df["ndbi_str"] = display_df["mean_ndbi"].map(lambda v: "N/A" if pd.isna(v) else f"{v:.2f}")

    gj = _rounded_geojson(display_df, ndigits=5)
    has_overlay = scan is not None and scan.get("prof") is not None
    folium.GeoJson(
        gj,
        name="District Boundary",
        style_function=lambda _f: {
            "fillColor": summary_fill,
            "color": "#2997ff",
            "weight": 2.5,
            "fillOpacity": 0.0 if has_overlay else 0.35,
        },
        tooltip=None if has_overlay else folium.GeoJsonTooltip(
            fields=["label", "state", "sprawl_risk_str", "ndvi_str", "ndbi_str"],
            aliases=["District:", "State:", "Sprawl risk:", "NDVI:", "NDBI:"],
            sticky=True,
        ),
    ).add_to(m)

    folium.LayerControl(position="topright", collapsed=True).add_to(m)
    return m, legend_text


def _run_and_cache_scan(district_row, district_label, date_range, cloud, use_ml, scale=DEFAULT_SCALE):
    scan = scan_district(
        shp_path=SHAPEFILE_PATH,
        bands=ML_BANDS if use_ml else RULE_BANDS,
        date_range=date_range,
        cloud=cloud,
        scale=scale,
        district_id=district_row["district_id"],
    )
    if scan is None:
        st.session_state.scan_result = None
        return None

    b = scan["bands"]
    ndvi = calculate_ndvi(b["B04"], b["B08"])
    ndbi = calculate_ndbi(b["B11"], b["B08"])
    class_map = None
    if use_ml and model_bundle is not None:
        from landcover.model import predict_classes

        class_map = predict_classes(model_bundle, b, scan["valid_mask"])

    payload = {
        "ndvi": ndvi,
        "ndbi": ndbi,
        "mask": sprawl_mask(ndvi, ndbi),
        "class_map": class_map,
        "prof": scan["prof"],
        "valid_fraction": scan["valid_fraction"],
        "scene_date": scan["scene_date"],
        "cloud_masked": scan["cloud_masked"],
        "label": district_label,
        "district_id": district_row["district_id"],
    }
    st.session_state.scan_result = payload
    st.session_state.scan_cache[district_row["district_id"]] = payload
    return payload


if "map_version" not in st.session_state:
    st.session_state.map_version = 0
if "selected_district" not in st.session_state:
    st.session_state.selected_district = None
if "scan_cache" not in st.session_state:
    st.session_state.scan_cache = {}

map_key = f"india_map_{st.session_state.map_version}"
if st.session_state.selected_district not in label_list:
    st.session_state.selected_district = None
clicked_pt = _extract_clicked_point(st.session_state.get(map_key))
if clicked_pt is not None and st.session_state.selected_district is None:
    clicked_label = _find_district_at_point(gdf, clicked_pt[0], clicked_pt[1])
    if clicked_label in label_list:
        st.session_state.selected_district = clicked_label
        st.session_state.map_version += 1


# --- Sidebar Logic ---
with st.sidebar:
    st.markdown(
        '<div class="brand-text" style="font-size:1.5rem; font-weight:700; margin-bottom:20px;">UrbanSight.</div>',
        unsafe_allow_html=True,
    )

    selected_district = st.selectbox(
        "Target Sector",
        label_list,
        index=None,
        placeholder="Select a district...",
        key="selected_district",
    )

    d_stats = gdf[gdf["label"] == selected_district].iloc[0] if selected_district else None

    st.markdown("---")

    if d_stats is not None:
        ndvi_txt, ndvi_col = interpret_ndvi(d_stats["mean_ndvi"])
        ndvi_val = fmt_num(d_stats["mean_ndvi"])
        ndbi_txt, ndbi_col = interpret_ndbi(d_stats["mean_ndbi"])
        ndbi_val = fmt_num(d_stats["mean_ndbi"])
        risk_txt, risk_col = interpret_risk(d_stats["sprawl_risk"])
        risk_value = "N/A" if pd.isna(d_stats["sprawl_risk"]) else f"{d_stats['sprawl_risk']:.1f} / 100"
    else:
        ndvi_txt, ndvi_col, ndvi_val = "Select a district", "#86868b", "—"
        ndbi_txt, ndbi_col, ndbi_val = "Select a district", "#86868b", "—"
        risk_txt, risk_col, risk_value = "Select a district", "#86868b", "—"

    st.markdown(
        f"""
    <div class="metric-card">
        <div class="metric-label">Vegetation Index (NDVI)</div>
        <div class="metric-value">{ndvi_val}</div>
        <div class="metric-sub" style="color:{ndvi_col}">{ndvi_txt}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
    <div class="metric-card">
        <div class="metric-label">Urban Density (NDBI)</div>
        <div class="metric-value">{ndbi_val}</div>
        <div class="metric-sub" style="color:{ndbi_col}">{ndbi_txt}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
    <div class="metric-card">
        <div class="metric-label">Sprawl Risk Assessment</div>
        <div class="metric-value">{risk_value}</div>
        <div class="metric-sub" style="color:{risk_col}">{risk_txt}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    if USING_LEGACY_STATS:
        st.caption(
            "Statistics come from the legacy precomputed file, whose method is undocumented. "
            "Regenerate them with `python src/pipeline.py` for reproducible numbers."
        )
    else:
        st.caption("Statistics generated by `src/pipeline.py` (see Methodology).")

    st.write("")
    scan_dates = st.date_input("Scan window", value=tuple(
        pd.to_datetime(part).date() for part in DEFAULT_DATE_RANGE.split("/")
    ))
    cloud_options = sorted({0, 10, 20, 30, DEFAULT_CLOUD_COVER})
    cloud_cover = st.selectbox("Max cloud cover (%)", cloud_options, index=cloud_options.index(DEFAULT_CLOUD_COVER))
    use_ml = False
    if model_bundle is not None:
        use_ml = st.checkbox("Add ML land-cover classification", value=True)

    if st.button("Run Satellite Scan", disabled=(d_stats is None)):
        if d_stats is None:
            st.warning("Select a district first.")
        elif not isinstance(scan_dates, (list, tuple)) or len(scan_dates) != 2:
            st.warning("Pick a start and end date for the scan.")
        elif not os.path.exists(SHAPEFILE_PATH):
            st.error("Boundary file not found, cannot run a scan.")
        else:
            date_range = f"{scan_dates[0].isoformat()}/{scan_dates[1].isoformat()}"
            with st.spinner("Acquiring Satellite Feed..."):
                try:
                    res = _run_and_cache_scan(
                        d_stats, selected_district, date_range, cloud_cover, use_ml, scale=DEFAULT_SCALE
                    )
                    if res is None:
                        st.warning("No satellite imagery found for this region and window.")
                    else:
                        st.success("Scan Complete")
                except Exception as e:
                    st.error(f"Scan Failed: {e}")

# --- Shared ranking data ---
ranked = gdf.dropna(subset=["sprawl_risk"]).sort_values("sprawl_risk", ascending=False)
rank_info = rank_summary(gdf["sprawl_risk"], d_stats["sprawl_risk"]) if d_stats is not None else None

# --- Main Interface ---
if selected_district:
    header_title = f"Sector Analysis: {selected_district}"
    header_sub = "Satellite-derived district indicators &amp; sprawl risk"
else:
    header_title = "UrbanSight AI — India Overview"
    header_sub = "Zoom, search, or click any district on the map — or pick one from the sidebar"

st.markdown(
    f"""
    <div style="text-align:center; padding-bottom: 20px;">
        <h1 style="margin:0;">{header_title}</h1>
        <p style="color:#86868b;">{header_sub}</p>
    </div>
""",
    unsafe_allow_html=True,
)

compare_district = None
if selected_district:
    others = [d for d in label_list if d != selected_district]
    if others:
        featured = ["Pune", "Chennai", "Bengaluru", "Agra", "Mumbai", "Delhi"]
        ordered = [d for d in featured if d in others] + [d for d in others if d not in featured]
        choice = st.selectbox("Compare with another district", ["None"] + ordered, index=0)
        if choice != "None":
            compare_district = choice

tab1, tab2, tab3 = st.tabs(["🗺️ Geospatial Map", "📊 Analytics & Ranking", "📚 Methodology"])

# --- Tab 1: Map ---
with tab1:
    col_map, col_details = st.columns([3, 1])

    with col_map:
        if has_geometry and "geometry" in gdf.columns:
            if selected_district is None:
                india_geojson = get_india_folium_geojson(SHAPEFILE_PATH, STATS_PATH)
                india_map = build_india_map(india_geojson)
                st_folium(
                    india_map,
                    key=map_key,
                    height=540,
                    use_container_width=True,
                    returned_objects=["last_object_clicked"],
                )
                st.markdown(
                    """
                    <div style="display:flex; align-items:center; gap:10px; font-size:0.82rem; color:#86868b; margin-top:4px;">
                        <span>Sprawl Risk:</span>
                        <span>0</span>
                        <div style="flex:0 0 180px; height:10px; border-radius:5px; background:linear-gradient(90deg, #fee5d9, #fcae91, #fb6a4a, #de2d26, #a50f15);"></div>
                        <span>60+</span>
                        <span style="margin-left:10px;">■ <span style="color:#6e6e73;">Grey = no data</span></span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                single_row = gdf.loc[gdf["label"] == selected_district].copy()
                if os.path.exists(SHAPEFILE_PATH):
                    hi_geom = get_district_geometry(SHAPEFILE_PATH, d_stats["district_id"])
                    if hi_geom is not None:
                        single_row["geometry"] = [hi_geom]

                district_scan = st.session_state.scan_cache.get(d_stats["district_id"])
                top_bar = st.columns([1, 2])
                with top_bar[0]:
                    st.button("← Back to All India Map", on_click=_clear_selected_district)
                with top_bar[1]:
                    if district_scan is None:
                        if st.button("🛰️ Load Live Satellite Heatmap Inside District", type="primary"):
                            if not isinstance(scan_dates, (list, tuple)) or len(scan_dates) != 2:
                                st.warning("Pick a valid scan window in the sidebar.")
                            elif not os.path.exists(SHAPEFILE_PATH):
                                st.error("Boundary file not found.")
                            else:
                                date_range = f"{scan_dates[0].isoformat()}/{scan_dates[1].isoformat()}"
                                with st.spinner(f"Fetching Sentinel-2 heatmap for {selected_district}..."):
                                    try:
                                        district_scan = _run_and_cache_scan(
                                            d_stats,
                                            selected_district,
                                            date_range,
                                            cloud_cover,
                                            use_ml,
                                            scale=min(DEFAULT_SCALE, 0.08),
                                        )
                                        if district_scan is None:
                                            st.warning("No satellite imagery found for this district and window.")
                                    except Exception as e:
                                        st.error(f"Heatmap load failed: {e}")

                selected_layer = "Sprawl Intensity (NDBI − NDVI)"
                overlay_opacity = 0.75
                if district_scan is not None:
                    layer_options = [
                        "Sprawl Intensity (NDBI − NDVI)",
                        "Sprawl Hotspots (Rule Mask)",
                        "Vegetation (NDVI)",
                        "Built-up (NDBI)",
                    ]
                    if district_scan.get("class_map") is not None:
                        layer_options.append("ML Land Cover")
                    ctrl_cols = st.columns([2, 1])
                    with ctrl_cols[0]:
                        selected_layer = st.selectbox("In-district heatmap layer", layer_options)
                    with ctrl_cols[1]:
                        overlay_opacity = st.slider("Heatmap opacity", 0.2, 1.0, 0.75, 0.05)
                else:
                    st.caption(
                        "Precomputed stats store one district-wide score (solid tint). "
                        "Click **Load Live Satellite Heatmap Inside District** above to overlay pixel-level Sentinel-2 imagery."
                    )

                d_map, legend_text = build_district_map(
                    single_row,
                    scan=district_scan,
                    layer_name=selected_layer,
                    opacity=overlay_opacity,
                )
                st_folium(
                    d_map,
                    key=f"district_map_{d_stats['district_id']}_{selected_layer}_{overlay_opacity:.2f}_{district_scan is not None}",
                    height=520,
                    use_container_width=True,
                    returned_objects=[],
                )
                if legend_text:
                    st.caption(
                        f"**Legend:** {legend_text} · Scene `{district_scan['scene_date']}` "
                        f"({100 * district_scan['valid_fraction']:.0f}% clear pixels)"
                    )
        else:
            st.info(
                "Map unavailable without district boundary geometry. "
                "Add `data/district.shp` (with `.shx`, `.dbf`, `.prj`) to show it."
            )

    with col_details:
        st.markdown('<div class="explained-card">', unsafe_allow_html=True)
        if d_stats is None:
            st.markdown("### India Overview")
            st.write(
                "Hover over any district on the map to preview its indicators, and **click** a district "
                "to zoom into it — or pick one from **Target Sector** in the sidebar."
            )
            st.markdown(f"- **Districts loaded:** {len(gdf)}")
            if not ranked.empty:
                top_row = ranked.iloc[0]
                st.markdown(
                    f"- **Highest risk:** {top_row['label']} ({top_row['sprawl_risk']:.1f} / 100)"
                )
                st.markdown(f"- **Median sprawl risk:** {ranked['sprawl_risk'].median():.1f} / 100")
        else:
            st.markdown(f"### {selected_district} Report")
            st.write("Latest available satellite indicators:")

            if pd.isna(d_stats["mean_ndvi"]):
                st.markdown("ℹ️ **No index data**: this district has no usable row in the statistics file.")
            elif d_stats["mean_ndvi"] > 0.3:
                st.markdown("✅ **Healthy Vegetation**: Good biomass coverage.")
            else:
                st.markdown("⚠️ **Vegetation Warning**: Biomass levels are low.")

            if not pd.isna(d_stats["mean_ndbi"]):
                if d_stats["mean_ndbi"] > 0.0:
                    st.markdown("🏙️ **Urbanized**: Significant built-up signal detected.")
                else:
                    st.markdown("🏡 **Rural/Suburban**: Low built-up signal.")

            if rank_info:
                rank_text = f"{rank_info['rank']} of {rank_info['total']} districts"
                st.markdown(
                    f"**Risk rank**: {rank_text} "
                    f"(higher risk than {rank_info['percent_lower']:.0f}% of districts)"
                )
            else:
                rank_text = "N/A"
                st.markdown("**Risk rank**: not available (no risk score for this district)")
            st.caption("Rank 1 = highest sprawl risk. Based on the 0-100 sprawl risk score in the statistics file.")

            report_bytes = generate_pdf(
                selected_district,
                {
                    **{k: d_stats[k] for k in STAT_COLUMNS},
                    "ndvi_desc": ndvi_txt,
                    "ndbi_desc": ndbi_txt,
                    "risk_desc": risk_txt,
                },
                [
                    f"NDVI status: {ndvi_txt}",
                    f"Urban density: {ndbi_txt}",
                    f"Risk level: {risk_txt}",
                    f"Risk rank: {rank_text}",
                ],
                metadata={
                    "Risk rank": rank_text,
                    "Statistics source": "legacy precomputed file" if USING_LEGACY_STATS else "src/pipeline.py output",
                },
            )
            st.download_button(
                label="📄 Download District Report",
                data=report_bytes,
                file_name=f"{selected_district}_UrbanSight_Report.pdf",
                mime="application/pdf",
            )
        st.markdown("</div>", unsafe_allow_html=True)

# --- Comparison Mode ---
if compare_district:
    st.markdown(f"## ⚔️ Comparative Analysis: {selected_district} vs {compare_district}")
    c_stats = gdf[gdf["label"] == compare_district].iloc[0]
    col1, col2 = st.columns(2)

    def metric_chart(stats_row, color):
        source = pd.DataFrame(
            {
                "Metric": ["NDVI", "NDBI", "Risk/100"],
                "Value": [stats_row["mean_ndvi"], stats_row["mean_ndbi"], stats_row["sprawl_risk"] / 100],
            }
        ).dropna()
        return (
            alt.Chart(source).mark_bar(color=color).encode(x="Metric", y="Value")
            .properties(height=200).configure_axis(**AXIS_STYLE)
        )

    with col1:
        st.markdown(f"### {selected_district}")
        st.metric("Vegetation (NDVI)", fmt_num(d_stats["mean_ndvi"]))
        st.metric("Urban Density (NDBI)", fmt_num(d_stats["mean_ndbi"]))
        st.metric("Sprawl Risk", fmt_num(d_stats["sprawl_risk"], 1))
        st.altair_chart(metric_chart(d_stats, "#2997ff"), width="stretch")

    with col2:
        st.markdown(f"### {compare_district}")
        st.metric("Vegetation (NDVI)", fmt_num(c_stats["mean_ndvi"]))
        st.metric("Urban Density (NDBI)", fmt_num(c_stats["mean_ndbi"]))
        st.metric("Sprawl Risk", fmt_num(c_stats["sprawl_risk"], 1))
        st.markdown(
            f"**Difference vs {selected_district}:** "
            f"NDVI {fmt_num(c_stats['mean_ndvi'] - d_stats['mean_ndvi'])}, "
            f"NDBI {fmt_num(c_stats['mean_ndbi'] - d_stats['mean_ndbi'])}, "
            f"Sprawl Risk {fmt_num(c_stats['sprawl_risk'] - d_stats['sprawl_risk'], 1)}"
        )
        st.altair_chart(metric_chart(c_stats, "#ff9f0a"), width="stretch")

    st.divider()

# --- Tab 2: Analytics & Ranking ---
with tab2:
    scan = st.session_state.get("scan_result")
    if scan:
        st.markdown(f"### 🛰️ Satellite Scan: {scan['label']}")
        st.caption(
            f"Scene date {scan['scene_date']} · "
            f"{'cloud/shadow mask applied (SCL)' if scan['cloud_masked'] else 'no cloud mask'} · "
            f"{100 * scan['valid_fraction']:.0f}% of the district has usable pixels"
        )
        if scan["valid_fraction"] < 0.6:
            st.warning(
                "Less than 60% of this district is covered by clear pixels from this scene, so the "
                "numbers describe only the visible part. Try a longer scan window or a higher cloud limit."
            )
        ndvi, ndbi, mask_arr, class_map = scan["ndvi"], scan["ndbi"], scan["mask"], scan["class_map"]
        scan_stats = summarize_scan(ndvi, ndbi, mask_arr)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Mean NDVI (scan)", fmt_num(scan_stats["mean_ndvi"]))
        m2.metric("Mean NDBI (scan)", fmt_num(scan_stats["mean_ndbi"]))
        m3.metric(
            "Rule-based sprawl mask",
            "N/A" if scan_stats["sprawl_fraction"] is None else f"{100 * scan_stats['sprawl_fraction']:.1f}%",
        )
        if class_map is not None:
            from landcover.model import class_fractions

            frac = class_fractions(class_map)["built_up"]
            m4.metric("ML built-up share", "N/A" if frac is None else f"{100 * frac:.1f}%")

        panels = 4 if class_map is not None else 3
        cols = st.columns(panels)
        with cols[0]:
            st.caption("NDVI (Green density)")
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.set_facecolor("black")
            ax.imshow(ndvi, cmap="RdYlGn", vmin=-1, vmax=1)
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)
        with cols[1]:
            st.caption("NDBI (Built-up Areas)")
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.set_facecolor("black")
            ax.imshow(ndbi, cmap="gray", vmin=-1, vmax=1)
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)
        with cols[2]:
            st.caption("Rule mask (NDBI > 0.05, NDVI < 0.3)")
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.set_facecolor("black")
            ax.imshow(ndbi, cmap="gray", alpha=0.5)
            ax.imshow(np.ma.masked_where(~mask_arr, mask_arr), cmap="Reds", vmin=0, vmax=1)
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)
        if class_map is not None:
            with cols[3]:
                st.caption("ML land cover: " + ", ".join(CLASS_LABELS))
                fig, ax = plt.subplots(figsize=(4, 4))
                ax.set_facecolor("black")
                ax.imshow(
                    np.ma.masked_where(class_map < 0, class_map),
                    cmap=ListedColormap(CLASS_COLORS), vmin=0, vmax=3, interpolation="nearest",
                )
                ax.axis("off")
                st.pyplot(fig)
                plt.close(fig)
            st.caption(
                "The rule mask also flags bare soil and dry fallow land as 'sprawl'; the ML layer "
                "separates those classes. Its labels come from ESA WorldCover, not field surveys."
            )
        st.divider()

    st.markdown("### District Ranking by Sprawl Risk")
    top_n = ranked.head(10).sort_values("sprawl_risk")
    bar = (
        alt.Chart(top_n[["label", "sprawl_risk", "mean_ndvi", "mean_ndbi"]])
        .mark_bar(color="#ff453a")
        .encode(
            x=alt.X("sprawl_risk", title="Sprawl Risk (0-100)"),
            y=alt.Y("label", sort="-x", title="District"),
            tooltip=["label", alt.Tooltip("sprawl_risk", format=".1f"), "mean_ndvi", "mean_ndbi"],
        )
        .properties(height=320, title="Highest 10 districts")
        .configure_axis(**AXIS_STYLE)
    )
    st.altair_chart(bar, width="stretch")

    search = st.text_input("Search districts", placeholder="e.g. Agra, Pune, Chennai")
    ranking_table = ranked[["label", "state", "mean_ndvi", "mean_ndbi", "sprawl_risk"]].rename(
        columns={
            "label": "District",
            "state": "State",
            "mean_ndvi": "Mean NDVI",
            "mean_ndbi": "Mean NDBI",
            "sprawl_risk": "Sprawl Risk (0-100)",
        }
    )
    if search:
        ranking_table = ranking_table[ranking_table["District"].str.contains(search, case=False, na=False)]
    st.dataframe(ranking_table, width="stretch", hide_index=True, height=360)
    st.caption(
        f"{len(ranking_table)} districts match." if search else "Districts with a risk score, highest first."
    )

    st.divider()
    st.markdown("### Historical Trends")
    st.info(
        "Multi-year trend charts are not shown because the statistics file holds one period per "
        "district. Synthetic estimates would be misleading; run the pipeline for several date "
        "windows and store the results to enable real trends."
    )

# --- Tab 3: Methodology ---
with tab3:
    st.markdown("### 🧠 Understanding the Metrics")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
        <div class="explained-card">
            <div class="explained-title">🌱 NDVI (Vegetation)</div>
            <div class="explained-text">
                <b>Normalized Difference Vegetation Index</b><br><br>
                Measures the health and density of vegetation.
                <ul>
                    <li><b>&gt; 0.4</b>: Dense vegetation / crops</li>
                    <li><b>0.2 - 0.4</b>: Shrubs / grassland</li>
                    <li><b>&lt; 0.2</b>: Sparse vegetation, bare ground, built-up</li>
                </ul>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
        <div class="explained-card">
            <div class="explained-title">🏙️ NDBI (Urban)</div>
            <div class="explained-text">
                <b>Normalized Difference Built-up Index</b><br><br>
                Built-up surfaces and bare soil reflect more SWIR than NIR.
                <ul>
                    <li><b>&gt; 0.1</b>: Strong built-up / bare signal</li>
                    <li><b>-0.1 - 0.1</b>: Mixed</li>
                    <li><b>&lt; -0.1</b>: Vegetation or water</li>
                </ul>
                NDBI alone cannot tell concrete from dry bare soil.
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with c3:
        district_risk_line = (
            f"This district: <b>{fmt_num(d_stats['sprawl_risk'], 1)}</b> ({risk_txt})"
            if d_stats is not None
            else "Select a district to see its score."
        )
        st.markdown(
            f"""
        <div class="explained-card">
            <div class="explained-title">🚨 Sprawl Risk</div>
            <div class="explained-text">
                <b>Score 0-100</b><br><br>
                {"Legacy file: method not documented." if USING_LEGACY_STATS else
                 "Percent of usable pixels with NDBI &gt; 0.05 and NDVI &lt; 0.3."}
                <br><br>
                {district_risk_line}
                <ul>
                    <li><b>&gt; 50</b>: Critical</li>
                    <li><b>20 - 50</b>: Warning</li>
                    <li><b>&le; 20</b>: Stable</li>
                </ul>
                These bands are display thresholds, not validated cut-offs.
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("### Current District Breakdown")
    if d_stats is not None:
        st.markdown(
            f"""
- **Vegetation cover (NDVI):** {fmt_num(d_stats['mean_ndvi'])} — {ndvi_txt}
- **Built-up intensity (NDBI):** {fmt_num(d_stats['mean_ndbi'])} — {ndbi_txt}
- **Sprawl risk score:** {fmt_num(d_stats['sprawl_risk'], 1)} — {risk_txt}
- **Risk rank:** {f"{rank_info['rank']} of {rank_info['total']}" if rank_info else "N/A"}
"""
        )
    else:
        st.info("Select a district from the sidebar dropdown or click on the map to view its breakdown.")

    st.markdown("### Data Sources & Limitations")
    st.markdown(
        """
- **Imagery:** Sentinel-2 Level-2A via Microsoft Planetary Computer. The +1000 radiometric offset of
  processing baseline ≥ 04.00 is removed before indices are computed; clouds, shadows and no-data are
  masked with the Scene Classification Layer.
- **Formulas:** NDVI `(NIR - Red) / (NIR + Red)`; NDBI `(SWIR - NIR) / (SWIR + NIR)`.
- **Boundaries:** 2011 Census district polygons (IndiaAI / AIKosh, derived from SHRUG). Districts are matched by
  census state + district id, so shared names (e.g. two Bilaspurs) stay separate.
- **ML layer:** Random Forest on six Sentinel-2 bands + NDVI/NDBI/MNDWI, trained on ESA WorldCover 2021 labels and
  evaluated on districts held out of training. See `reports/` once the model has been trained.
- **Known limits:** one scene per scan (not a composite); a scan covers only the part of a district that the chosen
  scene and mask leave clear; WorldCover is itself a model product; no trend or forecast is provided.
"""
    )
    metrics_md = os.path.join(REPORTS_DIR, "metrics.md")
    if os.path.exists(metrics_md):
        with st.expander("Classifier evaluation (held-out districts)"):
            with open(metrics_md) as fh:
                st.markdown(fh.read())
