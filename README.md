# UrbanSight AI

**District-level urban-sprawl screening for India from Sentinel-2 satellite imagery.**
A Streamlit dashboard, a reproducible statistics pipeline, and a land-cover classifier that is
evaluated on districts it has never seen.

![tests](https://github.com/yakkixd/UrbanSight-AI/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/code-MIT-green)

![UrbanSight AI demo](readme_assets/demo.gif)
*Live dashboard walkthrough: zoomable India map, in-map district search, single-district zoom, and live Sentinel-2 heatmap layers.*

![District sprawl-risk map](readme_assets/risk_map.png)
*District map overview (shipped legacy statistics; regenerate with `make pipeline`).*

## What it does

- Starts on an **India Overview** (no district pre-selected) with 640 Indian districts on a zoomable,
  searchable Leaflet map (`folium` + `streamlit-folium`), with Dark / Street / Satellite basemaps,
  in-map district search, hover tooltips, and click-to-select.
- Zooms into any selected district (via the sidebar dropdown or clicking on the map) and overlays
  live pixel-level Sentinel-2 heatmaps directly inside the district boundary (**Sprawl Intensity
  (NDBI − NDVI)**, **Sprawl Hotspots (Rule Mask)**, **Vegetation (NDVI)**, **Built-up (NDBI)**,
  and optional **ML Land Cover**).
- Compares districts side-by-side on vegetation (NDVI), built-up signal (NDBI), and a 0-100 sprawl
  score, with a ranking table and PDF reports per district.
- Includes a Random Forest land-cover classifier (built-up / vegetation / bare / water) trained against ESA
  WorldCover and evaluated on **held-out districts**, plus a district-level validation against WorldCover.

**Intended use:** a first-pass screen to decide which districts deserve a closer look. It is a student
research prototype, not a planning or regulatory tool.

## How it works

```
Census district polygons ──┐
                           ├─> scan_district ─> offset fix ─> SCL cloud mask ─> clip to district
Sentinel-2 L2A (STAC) ─────┘                                                        │
                                                       ┌────────────────────────────┤
                                               NDVI / NDBI / rule mask      ML land-cover (RF)
                                                       └──────────────┬─────────────┘
                                         pipeline.py ─> district_stats_v2.csv ─> validate.py ─> app.py
```

Things done deliberately (each has a unit test):

| Problem | What the code does |
| --- | --- |
| Sentinel-2 baseline ≥ 04.00 adds +1000 to every value, biasing NDVI/NDBI | Subtracts it per scene (decided by `s2:processing_baseline`), keeps 0 as no-data |
| Clouds / shadows | Masks with the Scene Classification Layer; reports `valid_fraction` so low coverage is visible |
| Shared district names (two Bilaspurs, two Aurangabads) | Keys everything on census state + district id; the UI shows "Bilaspur (Chhattisgarh)" |
| "Sprawl" mask also flags bare soil | ML classifier separates bare ground from built-up; the dashboard says so |
| Silent "Stable" for missing data | Missing stays missing; the map shows it grey |

## Quick start

```bash
git clone https://github.com/yakkixd/UrbanSight-AI.git
cd UrbanSight-AI
pip install -r requirements.txt
streamlit run src/app.py        # works immediately: simplified boundaries are bundled
python -m unittest discover -s tests -v
```

For full-resolution scans, download the district shapefile from
[IndiaAI AIKosh](https://aikosh.indiaai.gov.in/home/datasets/details/2011_population_census_district_polygon_geometries.html),
put it in `data/` as `district.shp` (with `.shx`, `.dbf`, `.prj`), or set `URBANSIGHT_SHAPEFILE`.

## Reproducing the analysis (needs internet)

```bash
make collect     # Sentinel-2 (2021) pixels labelled with ESA WorldCover (2021)
make train       # fit; evaluate on unseen districts -> reports/metrics.md, models/landcover_rf.joblib
make pipeline    # district statistics, resumable -> data/district_stats_v2.csv
make validate    # agreement with WorldCover -> reports/district_validation.md
```

**Sprawl score** (as computed by `src/pipeline.py`): `sprawl_risk = 100 × share of usable pixels with
NDBI > 0.05 and NDVI < 0.3`.

### Results

> **Not filled in yet.** The numbers below must come from a real run of the commands above.
> After running them, paste the tables from `reports/metrics.md` and `reports/district_validation.md` here.

| | Threshold rule | Random Forest |
| --- | --- | --- |
| Built-up F1 on held-out districts | _run `make train`_ | _run `make train`_ |
| Spearman vs WorldCover (district level) | _run `make validate`_ | _run `make validate`_ |

## What is and is not verified

| Component | Status |
| --- | --- |
| Offset removal, cloud masking, mosaicking, clipping, indices | Unit-tested on synthetic GeoTIFF scenes (including mixed baselines and tile borders) |
| WorldCover alignment across CRSs, window sampling, district-level split, training, saving, prediction | Unit-tested end to end on synthetic data |
| Dashboard | Headless smoke tests (unselected overview, ranking, duplicate names, comparison mode) + live browser check of zoom/search/click and Sentinel-2 heatmap overlay |
| STAC search / signing against Planetary Computer | Sentinel-2 L2A live scan tested in the dashboard (`Chandigarh`, `Agra`); full 640-district `pipeline.py` & `validate.py` batch runs have not been executed yet |
| Classifier accuracy on real India imagery | **Not yet measured** (see Results) |
| `src/district_stats.csv` (shipped statistics) | Legacy file of unknown method; kept so the app works out of the box, flagged in the UI |

## Limitations

- A scan uses one scene (the least cloudy), not a composite, and covers only the part of the district that scene
  leaves clear. Check `valid_fraction`.
- WorldCover labels are themselves a model product, so classifier scores measure agreement with WorldCover, not
  field truth. The dashboard's "Critical / Warning / Stable" bands are display thresholds, not validated cut-offs.
- Boundaries are 2011 Census polygons with up to ~1 km error; the bundled GeoJSON is further simplified.
- No time series: there are no trend or forecast charts because there is only one period of data.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `URBANSIGHT_SHAPEFILE` | `data/district.shp`, else bundled GeoJSON | District boundaries |
| `URBANSIGHT_STATS_PATH` | `data/district_stats_v2.csv` if present, else legacy CSV | District statistics |
| `URBANSIGHT_MODEL_PATH` | `models/landcover_rf.joblib` | Trained classifier |
| `URBANSIGHT_DATE_RANGE` | `2023-01-01/2023-05-30` | Default scan window |
| `URBANSIGHT_CLOUD_COVER` | `10` | Max scene cloud cover (%) |
| `URBANSIGHT_SCALE` | `0.2` | Downscale factor for raster reads (0.2 ≈ 50 m pixels) |

## Deploying (Streamlit Community Cloud)

1. Push the repo to GitHub (keep `models/landcover_rf.joblib` under 100 MB if you commit it).
2. On share.streamlit.io choose the repo, branch `main`, main file `src/app.py`.
3. The bundled GeoJSON is used automatically. Live scans of very large districts can exceed the free tier's
   memory; lower `URBANSIGHT_SCALE` (e.g. `0.1`) in the app's secrets/environment if that happens.

## Project layout

```
src/app.py             Streamlit dashboard
src/analysis.py        scan_district(): download, mosaic, clip, clean
src/sentinel_client.py STAC access, tile reading and mosaicking
src/preprocessing.py   baseline offset + SCL mask (pure functions)
src/pipeline.py        reproducible district statistics
src/validate.py        district-level validation vs WorldCover
src/landcover/         labels, features, window sampling, model, collection
src/train_landcover.py collect / train CLI
tests/                 unit tests on synthetic data + app smoke tests (run in CI)
```

## Data, licences and citations

- Code: MIT (see `LICENSE`).
- Boundaries: 2011 Census district polygons via IndiaAI AIKosh, derived from SHRUG; **CC BY-NC-SA 4.0**.
  See `data/LICENSE-DATA.md`. Asher, Lunt, Matsuura & Novosad (2021), *The World Bank Economic Review* 35(4).
- Imagery: Copernicus Sentinel-2 L2A via Microsoft Planetary Computer.
- Labels: ESA WorldCover 2021 (v200), CC BY 4.0.
