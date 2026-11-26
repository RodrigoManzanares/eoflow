# EOFlow

**Reproducible Sentinel-2 Spectral Change Screening and Quality Assurance Pipeline**

[![CI](https://github.com/RodrigoManzanares/eoflow/actions/workflows/ci.yml/badge.svg)](https://github.com/RodrigoManzanares/eoflow/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy](https://img.shields.io/badge/type--checked-mypy-blue.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

EOFlow is a modular, declarative Python pipeline that turns paired Sentinel-2 Level-2A acquisitions from the **Copernicus Data Space Ecosystem (CDSE)** into radiometrically corrected reflectance inputs, signed ΔNDVI spectral-change candidates, an independent **15-check geospatial QA report**, a **SHA-256 provenance manifest**, and a self-contained HTML analyst briefing.

EOFlow is designed to support analyst review. It identifies **spectral-change candidates**; it does not confirm land-cover change, construction, vehicle presence, human activity, or event causality.

---

## What EOFlow does — and does not do

EOFlow produces auditable **spectral-change screening leads** from paired Sentinel-2 L2A acquisitions.

It does **not** determine whether a candidate represents construction, land-use change, crop harvest, irrigation, vehicle activity, or any other semantic event. Those interpretations require human review, contextual information, and, where appropriate, higher-resolution reference imagery.

---

## Example report

Open the generated [Aranjuez Sentinel-2 NDVI screening report](examples/reports/aranjuez-sentinel-ndvi-screening.html) or view the [live rendered demo via GitHub Pages](https://RodrigoManzanares.github.io/eoflow/examples/reports/aranjuez-sentinel-ndvi-screening.html).

The report was generated from real Sentinel-2A Level-2A scenes over Aranjuez, Spain (`2025-06-08` versus `2025-07-18`, tile `30TVK`, Processing Baseline `05.11`). It includes:

- Acquisition metadata, solar and seasonal comparability assessment, and radiometric offset audit (`-1000 DN`).
- Independent geospatial processing QA results: **14 of 15 checks passed, with 1 analytical warning**, explicitly separated from human interpretation.
- Calibrated NDVI maps, signed ΔNDVI maps, pixel distributions, threshold-sensitivity sweep, and spatial-support triage separating multi-pixel priority leads from low-confidence single-pixel detections.
- Self-contained visualizations and SHA-256 input/output checksums.

Heavy GeoTIFF intermediates are intentionally excluded from Git. The HTML report and provenance workflow keep the repository lightweight while preserving auditability.

---

## Key capabilities

- **Declarative YAML configuration with Pydantic v2:** strict validation of AOI geometry, CRS, bands, cloud-masking classes, screening thresholds, and QA gates before data download.
- **STAC discovery and AOI-buffered S3 ingestion:** queries the CDSE STAC API and streams only AOI-buffered raster windows from `s3://eodata` through `rasterio` and `boto3` (`AWSSession`), caching local chips with SHA-256 verification.
- **Radiometric and categorical integrity:**
  - Automatically detects Sentinel-2 Processing Baseline (`>= 04.00`, including fallback parsing from item IDs such as `_N0511_`) and applies the `-1000 DN` `BOA_ADD_OFFSET` correction before scaling.
  - Enforces nearest-neighbour resampling for the 20 m categorical Scene Classification Layer (`SCL_20m`) while applying the configured continuous resampler (`bilinear` or `cubic`) only to reflectance bands (`B04`, `B08`).
- **Explainable spectral-change screening:** signed ΔNDVI (`After - Before`), configurable threshold-sensitivity sweep, connected-component polygonization, and spatial-support triage (`Priority >= 5 px`, `Moderate 2-4 px`, `Low confidence 1 px`).
- **15-check geospatial QA framework:** audits inputs, CRS and grid alignment, valid-pixel fractions, physical reflectance and NDVI bounds, and output-artifact consistency, with configurable fail-fast behaviour for critical errors.
- **Deterministic offline CI mode:** generates synthetic Sentinel-2 L2A GeoTIFF pairs with controlled vegetation-change regions, cloud and shadow masks, and Processing Baseline `05.11` radiometric offsets, allowing the full pipeline to run without network access or credentials.

---

## Quickstart

### 1. Installation

```bash
git clone [https://github.com/RodrigoManzanares/eoflow.git](https://github.com/RodrigoManzanares/eoflow.git)
cd eoflow
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```