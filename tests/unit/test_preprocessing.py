"""Unit tests for raster grid alignment, resampling, L2A scaling, and SCL cloud masking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from eoflow.config.loader import load_pipeline_config
from eoflow.ingestion.downloader import ingest_pair
from eoflow.ingestion.fixtures import generate_synthetic_sentinel2_pair
from eoflow.models.config import ProcessingConfig
from eoflow.processing.aoi import load_and_validate_aoi
from eoflow.processing.raster import (
    build_reference_grid,
    preprocess_pair,
    resolve_radiometric_offset,
)


def test_radiometric_offset_by_processing_baseline() -> None:
    assert resolve_radiometric_offset("05.11", True) == -1000.0
    assert resolve_radiometric_offset("04.00", True) == -1000.0
    assert resolve_radiometric_offset("03.01", True) == 0.0
    assert resolve_radiometric_offset("05.11", False) == 0.0


def test_preprocess_pair_aligns_grids_and_applies_scl_cloud_mask(tmp_path: Path) -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    pair = generate_synthetic_sentinel2_pair(tmp_path / "fixtures", aoi)
    ingested = ingest_pair(pair=pair, aoi=aoi, cache_dir=tmp_path / "cache")

    preprocessed = preprocess_pair(ingested=ingested, aoi=aoi, config=cfg.processing)

    # Both dates must share identical snapped 10 m grid
    assert preprocessed.before.grid == preprocessed.after.grid
    assert preprocessed.grid.crs == "EPSG:32630"
    assert preprocessed.grid.resolution_m == 10.0

    # Before scene has 0% cloud in fixture -> 100% of AOI pixels valid
    assert preprocessed.before.mask_stats.valid_fraction == pytest.approx(1.0)
    assert preprocessed.before.mask_stats.excluded_pixels == 0

    # After scene has a synthetic cloud + shadow patch (~2-5% of AOI) -> masked to NaN
    assert 0.90 < preprocessed.after.mask_stats.valid_fraction < 1.0
    assert preprocessed.after.mask_stats.excluded_pixels > 0
    assert "9_cloud_high_probability" in preprocessed.after.mask_stats.scl_class_pixel_counts
    assert "3_cloud_shadows" in preprocessed.after.mask_stats.scl_class_pixel_counts

    # Masked pixels must be NaN in calibrated reflectance bands
    masked_pixels = ~preprocessed.after.valid_mask
    assert np.all(np.isnan(preprocessed.after.bands["B04"][masked_pixels]))
    assert np.all(np.isnan(preprocessed.after.bands["B08"][masked_pixels]))

    # Valid pixels must have physically plausible surface reflectance [0..1]
    valid_b04 = preprocessed.after.bands["B04"][preprocessed.after.valid_mask]
    assert np.all((valid_b04 >= 0.0) & (valid_b04 <= 1.0))

    # Joint valid fraction equals after valid fraction since before is 100% clear
    assert preprocessed.joint_valid_fraction == pytest.approx(
        preprocessed.after.mask_stats.valid_fraction
    )


def test_scl_uses_nearest_neighbor_without_inventing_classes(tmp_path: Path) -> None:
    """Verify 20 m SCL upsampled to 10 m preserves exact integer classes under cubic reflectance."""
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)
    grid = build_reference_grid(aoi, resolution_m=10.0)

    # Create a 20 m SCL raster containing ONLY class 4 (vegetation) and class 8 (cloud)
    scl_20_path = tmp_path / "scl_20m.tif"
    h20 = math_ceil_div(grid.height, 2) + 4
    w20 = math_ceil_div(grid.width, 2) + 4
    scl_arr = np.full((h20, w20), 4, dtype=np.uint8)
    scl_arr[:, w20 // 2 :] = 8  # Sharp boundary between 4 and 8

    origin_x = grid.bounds.min_x - 20.0
    origin_y = grid.bounds.max_y + 20.0
    with rasterio.open(
        scl_20_path,
        "w",
        driver="GTiff",
        height=h20,
        width=w20,
        count=1,
        dtype="uint8",
        crs=grid.crs,
        transform=from_origin(origin_x, origin_y, 20.0, 20.0),
        nodata=0,
    ) as dst:
        dst.write(scl_arr, 1)

    pair = generate_synthetic_sentinel2_pair(tmp_path / "fixtures", aoi)
    ingested = ingest_pair(pair=pair, aoi=aoi, cache_dir=tmp_path / "cache")

    # Point before's SCL_20m to our sharp 4/8 boundary raster while using cubic for reflectance
    custom_proc = ProcessingConfig(
        target_crs=cfg.processing.target_crs,
        target_resolution=10.0,
        resampling="cubic",
        bands=["B04", "B08"],
    )
    ingested_modified = ingested.model_copy(
        update={
            "before": ingested.before.model_copy(
                update={
                    "assets": {
                        **ingested.before.assets,
                        "SCL_20m": ingested.before.assets["SCL_20m"].model_copy(
                            update={"local_path": scl_20_path}
                        ),
                    }
                }
            )
        }
    )

    preprocessed = preprocess_pair(ingested=ingested_modified, aoi=aoi, config=custom_proc)
    assert preprocessed.before.scl is not None
    unique_classes = set(np.unique(preprocessed.before.scl).tolist())
    # Must contain ONLY 4 and 8 — never interpolated values like 5, 6, or 7
    assert unique_classes.issubset({4, 8})


def math_ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b
