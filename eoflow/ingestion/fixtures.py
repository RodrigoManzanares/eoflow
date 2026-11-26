"""Deterministic synthetic Sentinel-2 L2A fixture generator for offline E2E execution."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
import rasterio
from rasterio.transform import from_origin

from eoflow.discovery.models import (
    CandidateEvaluation,
    DiscoveredAcquisition,
    DiscoveredAsset,
    PairResolutionResult,
)
from eoflow.processing.aoi import AOIContext

_DEFAULT_BEFORE_DT = datetime(2025, 6, 8, 10, 56, 21, tzinfo=UTC)
_DEFAULT_AFTER_DT = datetime(2025, 7, 18, 10, 56, 31, tzinfo=UTC)


def _resolve_fixture_datetime(item_id: str | None, fallback: datetime) -> datetime:
    """Extract YYYYMMDD date from a configured STAC item ID when present."""
    if item_id:
        match = re.search(r"(20\d{2})(\d{2})(\d{2})", item_id)
        if match:
            year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
            try:
                return datetime(
                    year,
                    month,
                    day,
                    fallback.hour,
                    fallback.minute,
                    fallback.second,
                    tzinfo=UTC,
                )
            except ValueError:
                return fallback
    return fallback


def _write_single_band_geotiff(
    path: Path,
    array: npt.NDArray[np.uint16] | npt.NDArray[np.uint8],
    crs: str,
    transform: rasterio.Affine,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=array.dtype,
        crs=crs,
        transform=transform,
        nodata=0,
        compress="deflate",
    ) as dst:
        dst.write(array, 1)


def generate_synthetic_sentinel2_pair(
    output_dir: Path,
    aoi: AOIContext,
    before_item_id: str | None = None,
    after_item_id: str | None = None,
    catalog_url: str = "offline://synthetic-sentinel2-l2a",
    collection: str = "sentinel-2-l2a",
) -> PairResolutionResult:
    """Create a deterministic synthetic Sentinel-2 L2A pair aligned to the AOI."""
    output_dir.mkdir(parents=True, exist_ok=True)

    before_dt = _resolve_fixture_datetime(before_item_id, _DEFAULT_BEFORE_DT)
    after_dt = _resolve_fixture_datetime(after_item_id, _DEFAULT_AFTER_DT)

    before_stamp = before_dt.strftime("%Y%m%dT%H%M%S")
    after_stamp = after_dt.strftime("%Y%m%dT%H%M%S")

    synth_before_id = f"SYNTH_S2B_MSIL2A_{before_stamp}_N0511_R094_T30TVK"
    synth_after_id = f"SYNTH_S2C_MSIL2A_{after_stamp}_N0511_R094_T30TVK"

    pad_m = 150.0
    min_x = aoi.bbox_projected.min_x - pad_m
    min_y = aoi.bbox_projected.min_y - pad_m
    max_x = aoi.bbox_projected.max_x + pad_m
    max_y = aoi.bbox_projected.max_y + pad_m

    res_10 = 10.0
    width_10 = max(32, int(np.ceil((max_x - min_x) / res_10)))
    height_10 = max(32, int(np.ceil((max_y - min_y) / res_10)))
    # Ensure even dimensions so 20 m SCL grid aligns cleanly 2:1
    width_10 += width_10 % 2
    height_10 += height_10 % 2
    transform_10 = from_origin(min_x, max_y, res_10, res_10)

    res_20 = 20.0
    width_20 = width_10 // 2
    height_20 = height_10 // 2
    transform_20 = from_origin(min_x, max_y, res_20, res_20)

    # Spatial coordinates for deterministic synthetic field patterns
    rows, cols = np.meshgrid(
        np.arange(height_10, dtype=np.float32),
        np.arange(width_10, dtype=np.float32),
        indexing="ij",
    )
    rng = np.random.default_rng(seed=42)
    noise_before = rng.normal(0.0, 0.006, size=(height_10, width_10)).astype(np.float32)
    noise_after = rng.normal(0.0, 0.006, size=(height_10, width_10)).astype(np.float32)

    # Baseline reflectance (PB >= 04.00 adds +1000 DN radiometric offset)
    blue_before = np.clip(0.07 + 0.01 * np.cos(cols / 20.0), 0.01, 0.35).astype(np.float32)
    green_before = np.clip(0.10 + 0.015 * np.sin(rows / 20.0), 0.02, 0.40).astype(np.float32)
    red_before = np.clip(0.11 + 0.02 * np.sin(cols / 18.0) + noise_before, 0.02, 0.45).astype(
        np.float32
    )
    nir_before = np.clip(0.38 + 0.05 * np.cos(rows / 16.0) + noise_before, 0.05, 0.85).astype(
        np.float32
    )

    blue_after = np.clip(blue_before + noise_after, 0.01, 0.35).astype(np.float32)
    green_after = np.clip(green_before + noise_after, 0.02, 0.40).astype(np.float32)
    red_after = np.clip(red_before + noise_after, 0.02, 0.45).astype(np.float32)
    nir_after = np.clip(nir_before + noise_after, 0.05, 0.85).astype(np.float32)

    # Patch 1 (Vegetation Increase candidate inside AOI center-left: bare soil -> dense vegetation)
    r1_s, r1_e = int(height_10 * 0.34), int(height_10 * 0.54)
    c1_s, c1_e = int(width_10 * 0.28), int(width_10 * 0.45)
    red_before[r1_s:r1_e, c1_s:c1_e] = 0.22
    nir_before[r1_s:r1_e, c1_s:c1_e] = 0.26
    red_after[r1_s:r1_e, c1_s:c1_e] = 0.055
    nir_after[r1_s:r1_e, c1_s:c1_e] = 0.68

    # Patch 2 (Vegetation Decrease candidate inside AOI center-right: dense vegetation -> bare soil)
    r2_s, r2_e = int(height_10 * 0.46), int(height_10 * 0.66)
    c2_s, c2_e = int(width_10 * 0.56), int(width_10 * 0.74)
    red_before[r2_s:r2_e, c2_s:c2_e] = 0.06
    nir_before[r2_s:r2_e, c2_s:c2_e] = 0.66
    red_after[r2_s:r2_e, c2_s:c2_e] = 0.24
    nir_after[r2_s:r2_e, c2_s:c2_e] = 0.28

    def _to_l2a_dn(reflectance: npt.NDArray[np.float32]) -> npt.NDArray[np.uint16]:
        dn = np.round(reflectance * 10000.0 + 1000.0)
        return np.clip(dn, 1, 65535).astype(np.uint16)

    # SCL 20m categorical mask: 3 = cloud shadow, 4 = vegetation, 5 = bare soil, 9 = high-prob cloud
    scl_before = np.full((height_20, width_20), 4, dtype=np.uint8)
    scl_before[r1_s // 2 : r1_e // 2, c1_s // 2 : c1_e // 2] = 5
    scl_after = np.full((height_20, width_20), 4, dtype=np.uint8)
    scl_after[r2_s // 2 : r2_e // 2, c2_s // 2 : c2_e // 2] = 5

    # Place cloud + adjacent shadow in upper-right AOI (clear of [10:20, 10:20] and change patches)
    cloud_r0, cloud_r1 = int(height_20 * 0.22), int(height_20 * 0.28)
    cloud_c0, cloud_c1 = int(width_20 * 0.66), int(width_20 * 0.74)
    scl_after[cloud_r0:cloud_r1, cloud_c0:cloud_c1] = 9

    shadow_r0, shadow_r1 = cloud_r1, cloud_r1 + max(2, int(height_20 * 0.04))
    scl_after[shadow_r0:shadow_r1, cloud_c0:cloud_c1] = 3

    before_assets: dict[str, DiscoveredAsset] = {}
    after_assets: dict[str, DiscoveredAsset] = {}

    for band_name, arr_b, arr_a in (
        ("B02", _to_l2a_dn(blue_before), _to_l2a_dn(blue_after)),
        ("B03", _to_l2a_dn(green_before), _to_l2a_dn(green_after)),
        ("B04", _to_l2a_dn(red_before), _to_l2a_dn(red_after)),
        ("B08", _to_l2a_dn(nir_before), _to_l2a_dn(nir_after)),
    ):
        asset_key = f"{band_name}_10m"
        path_b = output_dir / synth_before_id / f"{asset_key}.tif"
        path_a = output_dir / synth_after_id / f"{asset_key}.tif"
        _write_single_band_geotiff(path_b, arr_b, aoi.target_crs, transform_10)
        _write_single_band_geotiff(path_a, arr_a, aoi.target_crs, transform_10)
        before_assets[band_name] = DiscoveredAsset(
            logical_name=band_name,
            asset_key=asset_key,
            href=str(path_b.resolve()),
            media_type="image/tiff; application=geotiff",
            gsd_m=10.0,
        )
        after_assets[band_name] = DiscoveredAsset(
            logical_name=band_name,
            asset_key=asset_key,
            href=str(path_a.resolve()),
            media_type="image/tiff; application=geotiff",
            gsd_m=10.0,
        )

    scl_path_b = output_dir / synth_before_id / "SCL_20m.tif"
    scl_path_a = output_dir / synth_after_id / "SCL_20m.tif"
    _write_single_band_geotiff(scl_path_b, scl_before, aoi.target_crs, transform_20)
    _write_single_band_geotiff(scl_path_a, scl_after, aoi.target_crs, transform_20)
    before_assets["SCL_20m"] = DiscoveredAsset(
        logical_name="SCL_20m",
        asset_key="SCL_20m",
        href=str(scl_path_b.resolve()),
        media_type="image/tiff; application=geotiff",
        gsd_m=20.0,
    )
    after_assets["SCL_20m"] = DiscoveredAsset(
        logical_name="SCL_20m",
        asset_key="SCL_20m",
        href=str(scl_path_a.resolve()),
        media_type="image/tiff; application=geotiff",
        gsd_m=20.0,
    )

    asset_keys = ["B02_10m", "B03_10m", "B04_10m", "B08_10m", "SCL_20m"]

    acq_before = DiscoveredAcquisition(
        item_id=synth_before_id,
        collection=collection,
        datetime_utc=before_dt,
        platform="sentinel-2b",
        constellation="sentinel-2",
        mgrs_tile="30TVK",
        processing_baseline="05.11",
        cloud_cover_pct=1.2,
        sun_elevation_deg=66.4,
        aoi_intersects=True,
        aoi_coverage_fraction=1.0,
        resolved_assets=before_assets,
        available_asset_keys=asset_keys,
    )
    acq_after = DiscoveredAcquisition(
        item_id=synth_after_id,
        collection=collection,
        datetime_utc=after_dt,
        platform="sentinel-2c",
        constellation="sentinel-2",
        mgrs_tile="30TVK",
        processing_baseline="05.11",
        cloud_cover_pct=2.8,
        sun_elevation_deg=63.9,
        aoi_intersects=True,
        aoi_coverage_fraction=1.0,
        resolved_assets=after_assets,
        available_asset_keys=asset_keys,
    )

    return PairResolutionResult(
        catalog_url=catalog_url,
        collection=collection,
        before=CandidateEvaluation(
            acquisition=acq_before,
            selected=True,
            reasons=["Deterministic offline synthetic fixture (before)"],
        ),
        after=CandidateEvaluation(
            acquisition=acq_after,
            selected=True,
            reasons=["Deterministic offline synthetic fixture (after)"],
        ),
    )
