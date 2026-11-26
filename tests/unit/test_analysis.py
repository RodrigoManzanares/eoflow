"""Unit tests for NDVI calculation, signed delta-NDVI screening, polygonization, and QA metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio

from eoflow.analysis.models import ChangeDirection
from eoflow.analysis.screening import (
    compute_ndvi,
    export_change_outputs,
    run_change_screening,
)
from eoflow.config.loader import load_pipeline_config
from eoflow.ingestion.downloader import ingest_pair
from eoflow.ingestion.fixtures import generate_synthetic_sentinel2_pair
from eoflow.models.common import ChangeAlgorithm, OutputFormat
from eoflow.models.config import AnalysisConfig, QualityConfig
from eoflow.processing.aoi import load_and_validate_aoi
from eoflow.processing.raster import preprocess_pair


def test_compute_ndvi_handles_zero_denominator_and_masks() -> None:
    b04 = np.array([[0.10, 0.0, 0.25], [0.40, 0.20, 0.15]], dtype=np.float32)
    b08 = np.array([[0.40, 0.0, -0.25], [0.10, 0.20, 0.45]], dtype=np.float32)
    mask = np.array([[True, True, True], [True, True, False]], dtype=np.bool_)

    ndvi = compute_ndvi(b04, b08, mask)

    # (0.40 - 0.10) / (0.40 + 0.10) = 0.60
    assert ndvi[0, 0] == pytest.approx(0.60, abs=1e-5)
    # Zero denominators (0+0 and 0.25-0.25) must yield NaN rather than Inf/ZeroDivision
    assert np.isnan(ndvi[0, 1])
    assert np.isnan(ndvi[0, 2])
    # (0.10 - 0.40) / (0.10 + 0.40) = -0.60
    assert ndvi[1, 0] == pytest.approx(-0.60, abs=1e-5)
    # Equal Red and NIR -> NDVI = 0.0
    assert ndvi[1, 1] == pytest.approx(0.0, abs=1e-5)
    # Masked pixel must remain NaN
    assert np.isnan(ndvi[1, 2])


def test_end_to_end_delta_ndvi_screening_and_exports(tmp_path: Path) -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    pair = generate_synthetic_sentinel2_pair(tmp_path / "fixtures", aoi)
    ingested = ingest_pair(pair=pair, aoi=aoi, cache_dir=tmp_path / "cache")
    preprocessed = preprocess_pair(ingested=ingested, aoi=aoi, config=cfg.processing)

    result = run_change_screening(
        ingested=ingested,
        preprocessed=preprocessed,
        aoi=aoi,
        analysis_config=cfg.analysis,
        quality_config=cfg.quality,
    )

    # Fixture injects 1 large decrease patch and 1 large increase patch inside AOI
    assert result.summary.algorithm == ChangeAlgorithm.DELTA_NDVI
    assert result.summary.total_candidate_polygons == 2
    assert result.summary.increase_polygon_count == 1
    assert result.summary.decrease_polygon_count == 1

    directions = {c.direction: c for c in result.candidates}
    assert directions[ChangeDirection.DECREASE].mean_delta_ndvi < -0.35
    assert directions[ChangeDirection.INCREASE].mean_delta_ndvi > 0.40
    for cand in result.candidates:
        assert cand.classification_label == "Spectral change candidate"
        assert cand.area_m2 >= cfg.analysis.min_change_area_m2

    # Sensitivity table must be sorted and monotonically non-increasing in candidate pixels
    thresholds = [row.threshold for row in result.sensitivity]
    assert thresholds == sorted(thresholds)
    assert any(row.is_primary and row.threshold == 0.15 for row in result.sensitivity)
    areas = [row.candidate_area_m2 for row in result.sensitivity]
    assert areas == sorted(areas, reverse=True)

    # Comparability metrics populated (June 8 vs July 18 -> ~40 days apart)
    assert result.comparability.temporal_separation_days == pytest.approx(40.0, abs=0.1)
    assert result.comparability.seasonal_doy_diff_days == 40
    assert result.comparability.warnings == []

    # Export GeoTIFFs and GeoJSON and verify outputs
    out_dir = tmp_path / "out"
    exported = export_change_outputs(
        result=result,
        grid=preprocessed.grid,
        output_dir=out_dir,
        formats=[OutputFormat.GEOTIFF, OutputFormat.GEOJSON],
    )

    assert exported["delta_ndvi_tif"].is_file()
    assert exported["change_mask_tif"].is_file()
    with rasterio.open(exported["delta_ndvi_tif"]) as src:
        assert str(src.crs) == "EPSG:32630"
        assert src.width == preprocessed.grid.width
        assert src.height == preprocessed.grid.height

    geojson_data = json.loads(exported["change_candidates_geojson"].read_text(encoding="utf-8"))
    assert geojson_data["type"] == "FeatureCollection"
    assert len(geojson_data["features"]) == 2
    assert (
        "does not identify physical land-use events"
        in geojson_data["metadata"]["limitation_notice"]
    )


def test_experimental_normalized_diff_guards_near_zero_denominator(tmp_path: Path) -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    pair = generate_synthetic_sentinel2_pair(tmp_path / "fixtures", aoi)
    ingested = ingest_pair(pair=pair, aoi=aoi, cache_dir=tmp_path / "cache")
    preprocessed = preprocess_pair(ingested=ingested, aoi=aoi, config=cfg.processing)

    # Force a block of pixels where NDVI_before ≈ -NDVI_after (sum ≈ 0)
    preprocessed.before.bands["B04"][10:20, 10:20] = 0.20
    preprocessed.before.bands["B08"][10:20, 10:20] = 0.30  # NDVI = +0.20
    preprocessed.after.bands["B04"][10:20, 10:20] = 0.30
    preprocessed.after.bands["B08"][10:20, 10:20] = 0.20  # NDVI = -0.20 -> sum = 0.0

    exp_analysis = AnalysisConfig(
        algorithm=ChangeAlgorithm.NORMALIZED_NDVI_DIFFERENCE,
        threshold=0.20,
        normalized_diff_epsilon=0.05,
    )
    result = run_change_screening(
        ingested=ingested,
        preprocessed=preprocessed,
        aoi=aoi,
        analysis_config=exp_analysis,
        quality_config=cfg.quality,
    )

    assert result.summary.denominator_excluded_pixels >= 100
    assert np.all(np.isnan(result.change_metric[10:20, 10:20]))
    assert np.all(np.isfinite(result.change_metric[np.isfinite(result.change_metric)]))


def test_comparability_emits_seasonal_warning_on_large_doy_gap(tmp_path: Path) -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    pair = generate_synthetic_sentinel2_pair(tmp_path / "fixtures", aoi)
    ingested = ingest_pair(pair=pair, aoi=aoi, cache_dir=tmp_path / "cache")
    preprocessed = preprocess_pair(ingested=ingested, aoi=aoi, config=cfg.processing)

    strict_qa = QualityConfig(warn_seasonal_doy_diff_days=15)
    result = run_change_screening(
        ingested=ingested,
        preprocessed=preprocessed,
        aoi=aoi,
        analysis_config=cfg.analysis,
        quality_config=strict_qa,
    )

    assert any("Seasonal offset warning" in w for w in result.comparability.warnings)
