# 🏙️ UrbanSight AI

### Monitoring Urban Sprawl & Environmental Health in India

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-success)

**UrbanSight AI** is a geospatial analytics platform designed to monitor urbanization trends, assess vegetation loss, and identify potential high-risk sprawl areas across Indian districts. By leveraging satellite imagery (Sentinel-2) and spectral indices (NDVI, NDBI), it provides actionable insights for urban planners and researchers.

---

## 🌟 Key Features

### 1. 🗺️ Interactive Dashboard
- **District-Level Insights**: Explore a centroid risk map of India with district-wise analysis.
- **Risk Assessment**: District risk scoring and ranking from geospatial indicators.
- **Drill-Down Capability**: Pick any district (e.g., *Agra*, *Bangalore*) from the selector to view localized stats and side-by-side comparison.

### 2. 🛰️ Spectral Analysis
- **NDVI (Green Cover)**: Quantifies vegetation density to monitor deforestation and green spaces.
- **NDBI (Urban Build-up)**: Detects concrete structures and urban density.
- **Slum & Sprawl Detection**: Identifies areas with high build-up and low vegetation, indicating unplanned growth.

### 3. 📈 Predictive Modeling
- **Growth Projections**: Simulates urban expansion scenarios over the next 5 years based on current sprawl risk rates.
- **Historic Trends**: (Planned) Analysis of historical changes to predict future patterns.

---

## 📂 Dataset Source

The core geospatial boundaries for this project are sourced from the **IndiaAI Datasets** portal.

- **Dataset Name**: 2011 Population Census District Polygon Geometries
- **Source**: [IndiaAI - AIKosh](https://aikosh.indiaai.gov.in/home/datasets/details/2011_population_census_district_polygon_geometries.html)
- **Description**: Polygon geometries for Indian districts based on the 2011 Census.

> **⚠️ Data Setup Required**: 
> Due to file size limits, the shapefiles are not stored in this repository. 
> 1. Download the shapefile from the link above.
> 2. Extract the files (`.shp`, `.shx`, `.dbf`, etc.).
> 3. Place them in the `data/` directory at the project root.
> 4. Rename the main file to `district.shp`. To use another location, set `URBANSIGHT_SHAPEFILE=/path/to/district.shp`.

---

## 🛠️ Tech Stack

- **Core**: Python 3.9+
- **Geospatial**: `geopandas`, `rasterio`, `shapely`
- **Satellite Data**: `pystac-client`, `planetary-computer` (Microsoft)
- **Visualization**: `streamlit`, `altair`, `matplotlib`
- **Data Processing**: `pandas`, `numpy`, `scipy`

---

## 🚀 Installation & Setup

### Prerequisites
- Python installed (recommended: 3.9 or higher).
- A [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/) account (optional, for fetching live Sentinel data).

### Steps

1. **Clone the Repository**
   ```bash
   git clone https://github.com/yakkixd/UrbanSight-AI.git
   cd UrbanSight-AI
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare Data**
   Ensure your `data/` directory looks like this:
   ```
   UrbanSight-AI/
   ├── data/
   │   ├── district.shp  <-- REQUIRED
   │   ├── district.shx
   │   ├── district.dbf
   │   └── ...
   ```

4. **Run the App**
   ```bash
   streamlit run src/app.py
   ```

### Configuration
All settings are optional environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `URBANSIGHT_SHAPEFILE` | `data/district.shp` | District boundary shapefile |
| `URBANSIGHT_STATS_PATH` | `src/district_stats.csv` | District NDVI/NDBI/risk statistics |
| `URBANSIGHT_DATA_DIR` | `data/` | Default data directory |
| `URBANSIGHT_DATE_RANGE` | `2023-01-01/2023-05-30` | Default Sentinel-2 search window |
| `URBANSIGHT_CLOUD_COVER` | `10` | Maximum cloud cover (%) |
| `URBANSIGHT_SCALE` | `0.2` | Downscale factor for raster reads |

### Command-line scan
```bash
python src/analysis.py --district Mahesana --out output --date-range 2023-01-01/2023-05-30
```

### Tests
```bash
python -m unittest discover -s tests -v
```

### Data notes and limitations
- `src/district_stats.csv` is a single-period snapshot; duplicate district names (for example
  Aurangabad, Bilaspur) are averaged because the file has no state column. Blank rows are dropped.
- The sprawl risk score is a 0-100 composite supplied in the CSV. Its exact component weights are
  not recorded in this repository and should be documented when the batch scoring pipeline is added.
- Satellite scans currently do not mask clouds; add Sentinel-2 SCL cloud masking before relying
  on live scan values for reporting.
- Trend and forecast charts were removed because no historical data exists; the dashboard only
  shows measured values and district rankings.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

*Built with ❤️ for Urban Sustainability.*
