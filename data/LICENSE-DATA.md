# Data licence notice

`districts_simplified.geojson` is a simplified derivative (geometry simplified to ~0.005 degrees,
unneeded columns dropped) of the **2011 Population Census District Polygon Geometries** dataset
published on IndiaAI AIKosh, which is itself derived from the SHRUG open geometries by the
Development Data Lab.

- Source: https://aikosh.indiaai.gov.in/home/datasets/details/2011_population_census_district_polygon_geometries.html
- Licence: **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**
- Attribution: Asher, Lunt, Matsuura & Novosad (2021), "Development research at high geographic
  resolution: an analysis of night-lights, firms, and poverty in India using the SHRUG open data
  platform", *The World Bank Economic Review* 35(4).
- Changes: geometry simplified; only `pc11_s_id`, `pc11_d_id`, `d_name` kept; blank rows removed.
- The source dataset notes boundary errors of up to about 1 km in places.

This file is **not** covered by the repository's MIT licence (which applies to the code). Because of the
NonCommercial and ShareAlike terms, do not use this file commercially, and share any derivative of it
under the same licence.
