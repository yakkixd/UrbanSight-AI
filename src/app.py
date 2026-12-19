import os
import sys

import altair as alt
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analysis import do_processing, summarize_scan
from config import DEFAULT_CLOUD_COVER, DEFAULT_DATE_RANGE, STATS_PATH, get_shapefile_path
from data_loader import STAT_COLUMNS, clean_district_stats, load_districts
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


@st.cache_data
def get_data(shapefile_path, stats_path):
    gdf = load_districts(shapefile_path)
    if gdf is None or gdf.empty:
        raise ValueError(f"Could not load district boundaries from {shapefile_path}")
    if "d_name" not in gdf.columns:
        raise ValueError("Boundary file has no 'd_name' column")

    gdf = gdf.copy()
    gdf["geometry"] = gdf["geometry"].simplify(0.002)

    if os.path.exists(stats_path):
        stats_df = clean_district_stats(pd.read_csv(stats_path))
        gdf = gdf.merge(stats_df, on="d_name", how="left")
    else:
        st.warning(f"District statistics file not found: {stats_path}. Showing boundaries only.")
        for col in STAT_COLUMNS:
            gdf[col] = np.nan
    return gdf


stats_df = (
    clean_district_stats(pd.read_csv(STATS_PATH))
    if os.path.exists(STATS_PATH)
    else pd.DataFrame(columns=["d_name", *STAT_COLUMNS])
)

boundary_gdf = None
if os.path.exists(SHAPEFILE_PATH):
    try:
        loaded = get_data(SHAPEFILE_PATH, STATS_PATH).dropna(subset=["d_name"])
        if not loaded.empty and loaded["sprawl_risk"].notna().any():
            boundary_gdf = loaded.copy()
    except Exception as e:
        st.warning(f"Boundary data could not be loaded: {e}")

if boundary_gdf is not None:
    gdf = boundary_gdf
else:
    gdf = stats_df.copy()
    if not gdf.empty:
        st.info(
            f"District boundary file not found at `{SHAPEFILE_PATH}`, so the map is hidden. "
            "Rankings, metrics and reports use the statistics file. To enable the map, place "
            "`district.shp` with its `.shx`, `.dbf` and `.prj` files in `data/`, or set "
            "`URBANSIGHT_SHAPEFILE`."
        )

if gdf.empty:
    st.error("No district statistics or boundary data available.")
    st.stop()

district_list = sorted(gdf["d_name"].unique())
gdf = gdf.copy()
gdf["sprawl_risk"] = gdf["sprawl_risk"].fillna(0)
gdf["safety_score"] = 100 - gdf["sprawl_risk"]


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


# --- Sidebar Logic ---
with st.sidebar:
    st.markdown(
        '<div class="brand-text" style="font-size:1.5rem; font-weight:700; margin-bottom:20px;">UrbanSight.</div>',
        unsafe_allow_html=True,
    )

    if "selected_district" not in st.session_state:
        st.session_state.selected_district = "Agra" if "Agra" in district_list else district_list[0]

    selected_district = st.selectbox(
        "Target Sector",
        district_list,
        index=district_list.index(st.session_state.selected_district)
        if st.session_state.selected_district in district_list
        else 0,
    )
    st.session_state.selected_district = selected_district

    d_stats = gdf[gdf["d_name"] == selected_district].iloc[0]

    st.markdown("---")

    ndvi_txt, ndvi_col = interpret_ndvi(d_stats["mean_ndvi"])
    st.markdown(
        f"""
    <div class="metric-card">
        <div class="metric-label">Vegetation Index (NDVI)</div>
        <div class="metric-value">{fmt_num(d_stats['mean_ndvi'])}</div>
        <div class="metric-sub" style="color:{ndvi_col}">{ndvi_txt}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    ndbi_txt, ndbi_col = interpret_ndbi(d_stats["mean_ndbi"])
    st.markdown(
        f"""
    <div class="metric-card">
        <div class="metric-label">Urban Density (NDBI)</div>
        <div class="metric-value">{fmt_num(d_stats['mean_ndbi'])}</div>
        <div class="metric-sub" style="color:{ndbi_col}">{ndbi_txt}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    risk_txt, risk_col = interpret_risk(d_stats["sprawl_risk"])
    st.markdown(
        f"""
    <div class="metric-card">
        <div class="metric-label">Sprawl Risk Assessment</div>
        <div class="metric-value">{fmt_num(d_stats['sprawl_risk'], 1)} / 100</div>
        <div class="metric-sub" style="color:{risk_col}">{risk_txt}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.write("")
    scan_dates = st.date_input("Scan window", value=tuple(
        pd.to_datetime(part).date() for part in DEFAULT_DATE_RANGE.split("/")
    ))
    cloud_options = sorted({0, 10, 20, 30, DEFAULT_CLOUD_COVER})
    cloud_cover = st.selectbox("Max cloud cover (%)", cloud_options, index=cloud_options.index(DEFAULT_CLOUD_COVER))

    if st.button("Run Satellite Scan"):
        if not isinstance(scan_dates, (list, tuple)) or len(scan_dates) != 2:
            st.warning("Pick a start and end date for the scan.")
        else:
            date_range = f"{scan_dates[0].isoformat()}/{scan_dates[1].isoformat()}"
            with st.spinner("Acquiring Satellite Feed..."):
                try:
                    res = do_processing(
                        selected_district,
                        SHAPEFILE_PATH,
                        date_range=date_range,
                        cloud=cloud_cover,
                    )
                    if res is None:
                        st.warning("No satellite imagery found for this region.")
                        st.session_state.scan_result = None
                    else:
                        st.session_state.scan_result = res
                        st.session_state.scan_district = selected_district
                        st.success("Scan Complete")
                except Exception as e:
                    st.error(f"Scan Failed: {e}")

# --- Shared ranking data ---
ranked = gdf.dropna(subset=["d_name"]).sort_values("sprawl_risk", ascending=False)
rank_position = int((gdf["sprawl_risk"] > d_stats["sprawl_risk"]).sum()) + 1
risk_percentile = 100 * rank_position / max(len(gdf), 1)

# --- Main Interface ---
st.markdown(
    f"""
    <div style="text-align:center; padding-bottom: 20px;">
        <h1 style="margin:0;">Sector Analysis: {selected_district}</h1>
        <p style="color:#86868b;">Satellite-derived district indicators &amp; sprawl risk</p>
    </div>
""",
    unsafe_allow_html=True,
)

compare_district = None
others = [d for d in district_list if d != selected_district]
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
        if "geometry" in gdf.columns and gdf.geometry.notna().any():
            cents = gdf.geometry.to_crs(4326).centroid
            plot_df = pd.DataFrame(
                {
                    "district": gdf["d_name"].values,
                    "lon": cents.x.values,
                    "lat": cents.y.values,
                    "risk": gdf["sprawl_risk"].values,
                    "ndvi": gdf["mean_ndvi"].values,
                    "ndbi": gdf["mean_ndbi"].values,
                    "selected": (gdf["d_name"] == selected_district).values,
                }
            )
            base = alt.Chart(plot_df).encode(
                x=alt.X("lon:Q", title="Longitude", scale=alt.Scale(zero=False)),
                y=alt.Y("lat:Q", title="Latitude", scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip("district:N", title="District"),
                    alt.Tooltip("risk:Q", title="Sprawl Risk", format=".1f"),
                    alt.Tooltip("ndvi:Q", title="NDVI", format=".2f"),
                    alt.Tooltip("ndbi:Q", title="NDBI", format=".2f"),
                ],
            )
            points = base.mark_circle().encode(
                color=alt.Color("risk:Q", scale=alt.Scale(scheme="reds"), title="Sprawl Risk"),
                size=alt.Size("risk:Q", scale=alt.Scale(range=[25, 400]), legend=None),
            )
            selected_points = (
                alt.Chart(plot_df[plot_df["selected"]])
                .mark_point(shape="diamond", size=300, color="#2997ff", filled=False, strokeWidth=2)
                .encode(x="lon:Q", y="lat:Q")
            )
            chart = (points + selected_points).properties(
                height=460, title="District sprawl risk (centroid map)"
            ).configure_axis(**AXIS_STYLE)
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info(
                "Centroid map unavailable without district boundary geometry. "
                "Add `data/district.shp` (with `.shx`, `.dbf`, `.prj`) to show it."
            )

    with col_details:
        st.markdown('<div class="explained-card">', unsafe_allow_html=True)
        st.markdown(f"### {selected_district} Report")
        st.write("Latest available satellite indicators:")

        if pd.isna(d_stats["mean_ndvi"]):
            st.markdown("ℹ️ **No index data**: this district has no matching row in the statistics file.")
        elif d_stats["mean_ndvi"] > 0.3:
            st.markdown("✅ **Healthy Vegetation**: Good biomass coverage.")
        else:
            st.markdown("⚠️ **Vegetation Warning**: Biomass levels are low.")

        if pd.isna(d_stats["mean_ndbi"]):
            pass
        elif d_stats["mean_ndbi"] > 0.0:
            st.markdown("🏙️ **Urbanized**: Significant built-up signal detected.")
        else:
            st.markdown("🏡 **Rural/Suburban**: Low built-up signal.")

        st.markdown(
            f"**Risk rank**: {rank_position} of {len(gdf)} districts "
            f"(higher risk than {risk_percentile:.0f}% of districts)"
        )
        st.caption("Ranking is based on the 0-100 sprawl risk score supplied in the statistics file.")

        report_bytes = generate_pdf(
            selected_district,
            {
                **d_stats.to_dict(),
                "ndvi_desc": ndvi_txt,
                "ndbi_desc": ndbi_txt,
                "risk_desc": risk_txt,
            },
            [
                f"NDVI status: {ndvi_txt}",
                f"Urban density: {ndbi_txt}",
                f"Risk level: {risk_txt}",
                f"Risk rank: {rank_position} of {len(gdf)} districts",
            ],
            metadata={"Risk rank": f"{rank_position} of {len(gdf)} districts"},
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
    c_stats = gdf[gdf["d_name"] == compare_district].iloc[0]
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"### {selected_district}")
        st.metric("Vegetation (NDVI)", fmt_num(d_stats["mean_ndvi"]))
        st.metric("Urban Density (NDBI)", fmt_num(d_stats["mean_ndbi"]))
        st.metric("Sprawl Risk", fmt_num(d_stats["sprawl_risk"], 1))
        source = pd.DataFrame(
            {
                "Metric": ["NDVI", "NDBI", "Risk/100"],
                "Value": [d_stats["mean_ndvi"], d_stats["mean_ndbi"], d_stats["sprawl_risk"] / 100],
            }
        ).fillna(0)
        chart = alt.Chart(source).mark_bar(color="#2997ff").encode(x="Metric", y="Value").properties(height=200).configure_axis(**AXIS_STYLE)
        st.altair_chart(chart, use_container_width=True)

    with col2:
        st.markdown(f"### {compare_district}")
        delta_ndvi = c_stats["mean_ndvi"] - d_stats["mean_ndvi"]
        delta_ndbi = c_stats["mean_ndbi"] - d_stats["mean_ndbi"]
        delta_risk = c_stats["sprawl_risk"] - d_stats["sprawl_risk"]
        st.metric("Vegetation (NDVI)", fmt_num(c_stats["mean_ndvi"]))
        st.metric("Urban Density (NDBI)", fmt_num(c_stats["mean_ndbi"]))
        st.metric("Sprawl Risk", fmt_num(c_stats["sprawl_risk"], 1))
        st.markdown(
            f"**Difference vs {selected_district}:** "
            f"NDVI {fmt_num(delta_ndvi)}, NDBI {fmt_num(delta_ndbi)}, "
            f"Sprawl Risk {fmt_num(delta_risk, 1)}"
        )
        source_c = pd.DataFrame(
            {
                "Metric": ["NDVI", "NDBI", "Risk/100"],
                "Value": [c_stats["mean_ndvi"], c_stats["mean_ndbi"], c_stats["sprawl_risk"] / 100],
            }
        ).fillna(0)
        chart_c = alt.Chart(source_c).mark_bar(color="#ff9f0a").encode(x="Metric", y="Value").properties(height=200).configure_axis(**AXIS_STYLE)
        st.altair_chart(chart_c, use_container_width=True)

    st.divider()

# --- Tab 2: Analytics & Ranking ---
with tab2:
    if st.session_state.get("scan_result"):
        scanned = st.session_state.get("scan_district", selected_district)
        st.markdown(f"### 🛰️ Live Satellite Imagery Analysis: {scanned}")
        ndvi, ndbi, slums, prof = st.session_state.scan_result
        scan_stats = summarize_scan(ndvi, ndbi, slums)

        m1, m2, m3 = st.columns(3)
        m1.metric("Mean NDVI (scan)", fmt_num(scan_stats["mean_ndvi"]))
        m2.metric("Mean NDBI (scan)", fmt_num(scan_stats["mean_ndbi"]))
        m3.metric(
            "Sprawl mask coverage",
            "N/A" if scan_stats["sprawl_fraction"] is None else f"{100 * scan_stats['sprawl_fraction']:.1f}%",
        )

        s1, s2, s3 = st.columns(3)
        with s1:
            st.caption("NDVI (Green density)")
            fig1, ax1 = plt.subplots(figsize=(4, 4))
            ax1.set_facecolor("black")
            ax1.imshow(ndvi, cmap="RdYlGn", vmin=-1, vmax=1)
            ax1.axis("off")
            st.pyplot(fig1)
            plt.close(fig1)
        with s2:
            st.caption("NDBI (Built-up Areas)")
            fig2, ax2 = plt.subplots(figsize=(4, 4))
            ax2.set_facecolor("black")
            ax2.imshow(ndbi, cmap="gray", vmin=-1, vmax=1)
            ax2.axis("off")
            st.pyplot(fig2)
            plt.close(fig2)
        with s3:
            st.caption("Detected High-Risk Sprawl (NDBI > 0.05, NDVI < 0.3)")
            fig3, ax3 = plt.subplots(figsize=(4, 4))
            ax3.set_facecolor("black")
            ax3.imshow(ndbi, cmap="gray", alpha=0.5)
            mask = np.ma.masked_where(slums == 0, slums)
            ax3.imshow(mask, cmap="Reds", vmin=0, vmax=1)
            ax3.axis("off")
            st.pyplot(fig3)
            plt.close(fig3)
        st.divider()

    st.markdown("### District Ranking by Sprawl Risk")
    top_n = ranked.head(10).sort_values("sprawl_risk")
    bar = (
        alt.Chart(top_n)
        .mark_bar(color="#ff453a")
        .encode(
            x=alt.X("sprawl_risk", title="Sprawl Risk (0-100)"),
            y=alt.Y("d_name", sort="-x", title="District"),
            tooltip=["d_name", alt.Tooltip("sprawl_risk", format=".1f"), "mean_ndvi", "mean_ndbi"],
        )
        .properties(height=320, title="Highest 10 districts")
        .configure_axis(**AXIS_STYLE)
    )
    st.altair_chart(bar, use_container_width=True)

    search = st.text_input("Search districts", placeholder="e.g. Agra, Pune, Chennai")
    table = ranked[["d_name", "mean_ndvi", "mean_ndbi", "sprawl_risk"]].rename(
        columns={
            "d_name": "District",
            "mean_ndvi": "Mean NDVI",
            "mean_ndbi": "Mean NDBI",
            "sprawl_risk": "Sprawl Risk (0-100)",
        }
    )
    if search:
        table = table[table["District"].str.contains(search, case=False, na=False)]
    st.dataframe(table, use_container_width=True, hide_index=True, height=360)
    st.caption(f"Showing {len(table)} of {len(table)} rows." if search else "All districts, sorted by risk.")

    st.divider()
    st.markdown("### Historical Trends")
    st.info(
        "Multi-year trend and projection charts are not shown because the current statistics file "
        "contains a single period per district. Synthetic estimates would be misleading; run the "
        "Satellite Scan across multiple date windows and store the results to enable real trends."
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
                    <li><b>&gt; 0.4</b>: Dense Forest/Agriculture</li>
                    <li><b>0.2 - 0.4</b>: Shrubs/Grassland</li>
                    <li><b>&lt; 0.1</b>: Barren Rock/Concrete</li>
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
                Highlights built-up areas with higher reflectance in SWIR bands.
                <ul>
                    <li><b>&gt; 0.1</b>: High Density Urban</li>
                    <li><b>-0.1 - 0.1</b>: Suburban/Mixed</li>
                    <li><b>&lt; -0.1</b>: Water/Vegetation</li>
                </ul>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
        <div class="explained-card">
            <div class="explained-title">🚨 Sprawl Risk</div>
            <div class="explained-text">
                <b>Composite District Score (0-100)</b><br><br>
                Supplied by the upstream statistics file, where higher values indicate
                stronger built-up pressure on vegetation.
                <br><br>
                This district: <b>{fmt_num(d_stats['sprawl_risk'], 1)}</b> ({risk_txt})
                <ul>
                    <li><b>&gt; 50</b>: Critical</li>
                    <li><b>20 - 50</b>: Warning</li>
                    <li><b>&le; 20</b>: Stable</li>
                </ul>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("### Current District Breakdown")
    st.markdown(
        f"""
- **Vegetation cover (NDVI):** {fmt_num(d_stats['mean_ndvi'])} — {ndvi_txt}
- **Built-up intensity (NDBI):** {fmt_num(d_stats['mean_ndbi'])} — {ndbi_txt}
- **Sprawl risk score:** {fmt_num(d_stats['sprawl_risk'], 1)} — {risk_txt}
- **Risk rank:** {rank_position} of {len(gdf)} districts
"""
    )

    st.markdown("### Data Sources & Limitations")
    st.markdown(
        """
- **Imagery:** Sentinel-2 Level-2A surface reflectance via Microsoft Planetary Computer STAC.
- **NDVI formula:** `(NIR - Red) / (NIR + Red)`
- **NDBI formula:** `(SWIR - NIR) / (SWIR + NIR)`
- **Sprawl mask (scan):** pixels with `NDBI > 0.05` and `NDVI < 0.3`.
- **Boundaries:** 2011 Census district polygons from IndiaAI (AIKosh).
- **Not yet included:** cloud masking with the Sentinel-2 SCL band, multi-year composites, and
  independent validation of the risk score against reference land-cover data. The exact weighting
  of the risk score is not recorded in this repository and should be documented when the scoring
  pipeline is added.
"""
    )
