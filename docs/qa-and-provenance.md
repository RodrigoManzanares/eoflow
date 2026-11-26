# Algorithm Specification, Geospatial QA, and Provenance

This document specifies the radiometric calibration, spectral change-screening methodology, automated 15-check Geospatial Quality Assurance (QA) framework, and cryptographic provenance model implemented in **EOFlow**.

---

## 1. Radiometric Calibration & Grid Alignment

EOFlow processes paired Sentinel-2 Level-2A (Bottom-of-Atmosphere reflectance) acquisitions (`B04` Red at 10 m, `B08` NIR at 10 m, and `SCL_20m` Scene Classification Layer at 20 m native GSD):

1. **Reference Grid Construction**: An exact target pixel grid is derived from the validated Area of Interest (AOI) bounding box snapped to `processing.target_resolution` (default `10.0 m`) in the configured projected CRS (e.g., `EPSG:32630`).
2. **Processing Baseline Offset (`BOA_ADD_OFFSET`)**: For Sentinel-2 Processing Baseline `04.00` and newer (detected from STAC metadata or item ID suffix `_N04xx` / `_N05xx`), EOFlow subtracts `1000 DN` prior to applying the `1 / 10000` reflectance scale factor:
   $$\rho = \frac{\text{DN} + \text{offset}}{10000}$$
3. **Type-Safe Resampling Policy**:
    - **Continuous reflectance bands (`B04`, `B08`)**: Resampled onto the reference grid using the configured continuous interpolator (`bilinear` by default).
    - **Categorical cloud mask (`SCL_20m`)**: Strictly hard-coded to **nearest-neighbor (`nearest`)** resampling so integer class labels (`0..11`) are preserved without synthesizing invalid intermediate class values.
4. **Joint Validity Mask**: Pixels flagged in `processing.cloud_masking.invalid_scl_classes` (by default `0` No Data, `1` Saturated/Defective, `3` Cloud Shadows, `8` Cloud Medium Probability, `9` Cloud High Probability, `10` Thin Cirrus, `11` Snow/Ice) or containing non-finite values in either timestamp are excluded from joint analysis.

---

## 2. Spectral Change Screening & Spatial-Support Triage

1. **Normalized Difference Vegetation Index (NDVI)**:
   $$\text{NDVI} = \frac{\rho_{\text{B08}} - \rho_{\text{B04}}}{\rho_{\text{B08}} + \rho_{\text{B04}}}$$
   Pixels with $|\rho_{\text{B08}} + \rho_{\text{B04}}| \le 10^{-6}$ are masked to prevent division instability; valid values are bounded to $[-1.0, 1.0]$.
2. **Signed Change Metric ($\Delta\text{NDVI}$)**:
   $$\Delta\text{NDVI} = \text{NDVI}_{\text{after}} - \text{NDVI}_{\text{before}}$$
   Pixels satisfying $\Delta\text{NDVI} \ge +\tau$ are classified as **increase** candidates, and pixels satisfying $\Delta\text{NDVI} \le -\tau$ as **decrease** candidates (default $\tau = 0.15$).
3. **Sensitivity Sweep**: EOFlow evaluates candidate pixel counts, affected AOI percentages, and polygon counts across `analysis.sensitivity_thresholds` to expose how empirical threshold selection affects results.
4. **Polygonization & Spatial-Support Triage**: Connected pixels of identical change sign (8-connectivity) meeting `analysis.min_change_area_m2` are vectorized to GeoJSON and tiered by pixel support:
    - **Priority review ($\ge 5\text{ px}$)**: Spatially coherent patches prioritized for analyst verification.
    - **Moderate support ($2\text{--}4\text{ px}$)**: Small multi-pixel clusters.
    - **Low confidence ($1\text{ px}$)**: Isolated single-pixel detections ($100\text{ m}^2$ at 10 m GSD), retained for completeness but flagged due to high sensitivity to co-registration jitter and edge mixing.

---

## 3. Geospatial Processing QA Framework (15 Checks)

EOFlow executes **15 independent automated checks** across three pipeline stages. Any `FAIL` on a critical check halts execution immediately while still persisting a failure provenance manifest.

| Stage | Scope | Verified Invariants |
| :--- | :--- | :--- |
| **Inputs & Metadata** | AOI, CRS, STAC acquisitions, ingested chips | Valid non-empty AOI geometry & positive area; valid projected target CRS; positive chronological ordering (`after > before`); minimum AOI footprint coverage; maximum scene cloud-cover threshold; non-empty ingested rasters with valid SHA-256 digests. |
| **Alignment & Masking** | Calibrated rasters & SCL masks | Exact pixel dimensions, affine transform, and CRS parity across `B04`, `B08`, `SCL`, and AOI mask; physical reflectance range checks; SCL integer class preservation (nearest-neighbor verification); minimum jointly unmasked valid-pixel fraction inside the AOI. |
| **Analysis & Outputs** | Derived indices, masks, and exported files | NDVI values within $[-1, 1]$; $\Delta\text{NDVI}$ values within $[-2, 2]$; exact consistency between `change_mask.tif` candidate pixels and vectorized GeoJSON polygons; non-empty readable GeoTIFF/GeoJSON outputs matching target CRS and bounds. |

### Scope Boundary: Technical QA vs. Analytical Validity

Passing `15/15` Geospatial Processing QA checks certifies **geometric, radiometric, and data-engineering integrity**. It does **not** certify semantic land-cover change or threshold optimality—seasonal phenology, harvesting, irrigation, and soil moisture shifts produce genuine $\Delta\text{NDVI}$ signals that require human analyst interpretation.

---

## 4. Cryptographic Provenance Manifest (`provenance_manifest.json`)

Every run writes a deterministic `provenance_manifest.json` recording:
- **Execution identity**: `run_id`, `schema_version`, `execution_mode` (`online` or `offline-fixture`), `execution_status`, start/completion UTC timestamps, and wall-clock duration.
- **Runtime environment**: `eoflow` version, Python version, OS platform, and native geospatial C-library versions (`GDAL`, `PROJ`, `GEOS`).
- **Input lineage**: Canonicalized configuration snapshot, AOI file SHA-256 digest, STAC item metadata, source URIs, and local SHA-256 checksums for every ingested raster band.
- **Output lineage**: File paths, byte sizes, and SHA-256 checksums for all exported GeoTIFFs, GeoJSON candidate layers, and the self-contained HTML report.