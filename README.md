# Chandigarh Urban Heat Mitigation System — Project Report

## 1. Executive Summary
The **Chandigarh Urban Heat Mitigation System** is an end-to-end geospatial AI/ML decision-support web application designed to map urban heat stress at **100 m × 100 m** resolution, diagnose the physical drivers of heat in every block, simulate localized cooling interventions, and allocate a fixed municipal cooling budget for maximum human impact.

Using a physics-constrained **XGBoost** model validated via 5-fold spatial block cross-validation (`RMSE = 1.152 ± 0.039 °C`, `R² = 0.783 ± 0.047`), **SHAP** explainability, and a **Multiple-Choice Knapsack Problem (MCKP)** spatial optimizer, the system demonstrates that a **₹5 Crore (₹500 Lakh)** municipal budget can treat all **200** of Chandigarh's highest-risk populated hotspots—directly cooling **51,777 residents** with a mean joint temperature reduction of **1.07 °C** (and up to **-4.57 °C** in extreme clusters).

---

## 2. Dataset & Spatial Feature Engineering
The study covers **30,595** grid cells across Chandigarh at a **100 m × 100 m** spatial resolution (`data/chandigarh_heat_dataset_100m.csv`).

### 2.1 Base Multi-Source Features
* **Target Variable:** Summer Land Surface Temperature (`LST_C`, derived from Landsat 8/9 thermal imagery).
* **Optical & Surface Indices (Sentinel-2):**
  * `NDVI` — Normalized Difference Vegetation Index (tree canopy and green cover).
  * `NDBI` — Normalized Difference Built-up Index (concrete, asphalt, impervious surfaces).
  * `w_ndwi` — Positive-clipped Normalized Difference Water Index (`NDWI.clip(lower=0.0)`).
  * `Albedo` — Surface solar reflectance.
* **Urban Form & Demographics (GHSL):**
  * `built_surface_frac` — Fraction of the 100 m cell covered by built-up surfaces.
  * `built_height_m` — Average building height.
  * `population` — Estimated resident count per 100 m cell (used exclusively for heat-risk scoring and optimization, not as a temperature predictor).
* **Topography & Hydrology:**
  * `elevation_m` — Surface elevation from DEM.
  * `dist_to_water_m` — Distance to the nearest water body (e.g., Sukhna Lake).

### 2.2 Spatial Neighborhood Context (`300 m` & `500 m`)
Urban heat does not stop at a 100 m pixel boundary; heat advects across adjacent blocks. Using a `scipy.spatial.cKDTree` over projected metric coordinates, the pipeline computes local neighborhood averages for four key surface drivers (`NDVI`, `NDBI`, `Albedo`, `built_surface_frac`):
* **300 m context (`_300`):** Mean of the 9 nearest cells (`k=9`, ~300 m × 300 m block).
* **500 m context (`_500`):** Mean of the 25 nearest cells (`k=25`, ~500 m × 500 m zone).

---

## 3. Physics-Constrained Modeling & Validation
### 3.1 Why Monotonic Constraints?
Unconstrained tree models can learn spurious local correlations (for example, predicting warming when vegetation is added on sparse boundary pixels). To guarantee physically valid counterfactual cooling simulations, the final XGBoost model (`models/chandigarh_xgb_final.json`) enforces strict **monotonicity constraints**:
* **Cooling constraints (`-1`):** `NDVI`, `NDVI_300`, `NDVI_500`, `w_ndwi`
* **Warming constraints (`+1`):** `NDBI`, `NDBI_300`, `NDBI_500`, `built_surface_frac`

### 3.2 Spatial Block Cross-Validation
Standard random train/test splits leak spatial autocorrelation between adjacent 100 m pixels. Instead, the model is evaluated using **5-Fold Geographic Block Cross-Validation** (`GroupKFold` over `0.02° × 0.02°` ≈ `2 km × 2 km` spatial blocks):

| Metric | 5-Fold Spatial CV Score |
| :--- | :--- |
| **RMSE** | `1.152 ± 0.039 °C` |
| **MAE** | `0.872 ± 0.024 °C` |
| **R²** | `0.783 ± 0.047` |

Locking the neighborhood monotonic constraints maintained strong generalization across unseen city sectors while ensuring every UI simulation behaves according to urban thermal physics.

---

## 4. Heat Risk Scoring & Scenario Evaluation
### 4.1 Population-Weighted Heat Risk Index
To prioritize human exposure rather than uninhabited barren land, every cell is assigned a composite `risk_score`:
* `risk_score = 0.65 × normalized(LST_C) + 0.35 × normalized(log1p(population))`

The **top 200 populated hotspots** (`population >= 10`) are selected as candidate intervention zones.

### 4.2 Uniform City-Wide Scenario Comparison
Four intervention packages were evaluated across all 200 hotspots using realistic Indian municipal unit costs (**₹380/m²** for cool-roof reflective coatings capped by built fraction, and **₹60/m²** for urban tree canopy capped by open non-built ground):

| Scenario | Mean Drop | Max Drop | Total Cost (200 Cells) | Efficiency (Pop-Deg / ₹1 Lakh) |
| :--- | :---: | :---: | :---: | :---: |
| `cool_roof` (60% built) | `0.35 °C` | `2.68 °C` | `₹2,394.3 L` | `6.4` |
| `urban_green` (40% open) | `0.57 °C` | `3.59 °C` | `₹242.0 L` | `91.2` |
| `hybrid_light` (30% roof, 20% green) | `0.40 °C` | `3.15 °C` | `₹1,318.1 L` | `10.5` |
| `hybrid_full` (60% roof, 40% green) | `0.86 °C` | `3.47 °C` | `₹2,636.3 L` | `13.7` |

**Key Finding:** `urban_green` delivers **14× higher cooling efficiency per rupee** (`91.2` vs `6.4` person-degrees per lakh) than standalone cool roofs because tree canopy is over 6× cheaper per square meter and simultaneously increases `NDVI` while lowering `NDBI`.

---

## 5. Optimal Spatial Budget Allocation (MCKP)
Given a fixed municipal budget of **₹500 Lakh (₹5 Crore)**, the optimizer solves a **Multiple-Choice Knapsack Problem (MCKP)** using an upper-hull incremental benefit-to-cost algorithm to maximize total person-degrees of cooling ($\sum \text{population}_i \times \Delta T_i$).

### 5.1 ₹5 Crore Plan Summary
* **Budget Utilized:** `₹497.0 Lakh` of `₹500.0 Lakh`
* **Hotspots Treated:** `200 / 200` priority blocks
* **Strategy Breakdown:** `175 urban_green`, `17 hybrid_full`, `8 hybrid_light`, `0 cool_roof`
* **Population Directly Cooled:** `51,777` residents
* **Spatial Spillover Synergy (Solo → Joint Cooling):** Mean cooling increased by **+57%**, rising from `0.68 °C` (isolated blocks) to **`1.07 °C`** (jointly) after recomputing `300 m` and `500 m` neighborhood averages across adjacent treated blocks.

### 5.2 Notable Priority Interventions
* **Peak Extreme-Heat Cluster (`cell_id 9247` at `30.69965, 76.70041`):** Assigned `urban_green` (`₹2.16 L`). Isolated cooling of `3.59 °C` rose to **`4.57 °C`** (`47.39 °C → 42.82 °C`) due to neighboring treated blocks.
* **High-Density Residential Block (`cell_id 10613` at `30.70700, 76.69010`):** Home to **`730.9` residents**. Upgraded to `hybrid_full` (`₹10.81 L`), achieving **`2.93 °C`** joint cooling (`40.51 °C → 37.57 °C`).

---

## 6. System Architecture & Web Application
The project is packaged as a lightweight, full-stack web application with zero external API keys required:

* **Training & Optimization Pipeline (`scripts/build_chandigarh_plan.py`):** Builds spatial features, trains and validates the monotonic XGBoost model, evaluates scenarios, solves the MCKP plan, and exports `models/chandigarh_xgb_final.json`, `data/chandigarh_strategy.csv`, and `data/chandigarh_ready.joblib`.
* **FastAPI Backend (`api/main.py`):** Loads the model, precomputed grid, `cKDTree` neighbor indices, and `shap.TreeExplainer` once at startup via FastAPI lifespan events. Exposes:
  * `GET /` — Serves the interactive frontend.
  * `GET /grid` — Returns all 30,595 cells for WebGL map rendering.
  * `GET /cell/{cell_id}` — Computes live SHAP °C heat drivers for any clicked block.
  * `POST /simulate` — Runs real-time `100 m` block or `300 m` zone counterfactual cooling simulations.
  * `POST /optimize` — Re-solves the MCKP spatial plan and joint spillover cooling for any user-selected budget (`₹50 L – ₹1,500 L`).
* **Interactive Frontend (`web/index.html`):** Built with **MapLibre GL JS**, featuring:
  * Strict Chandigarh map bounds with an outer city mask.
  * Dual real-world basemaps (**OpenStreetMap Street Map** and **Esri World Imagery Satellite**).
  * Semi-transparent **Temperature (°C)** and **Heat Risk** heatmaps with an opacity slider and populated-only filter.
  * Sharp-corner UI with a live **Light / Dark theme toggle**.
  * Click-to-inspect **SHAP driver chart**, **What-If Cooling Simulator**, and interactive **Budget Optimizer** list.