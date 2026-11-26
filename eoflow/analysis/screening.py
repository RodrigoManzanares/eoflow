"""Deterministic NDVI calculation, signed delta-NDVI change screening, and polygonization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import rasterio
from rasterio.features import geometry_mask, shapes
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.base import BaseGeometry

from eoflow.analysis.models import (
    AcquisitionComparability,
    CandidatePolygonEvidence,
    ChangeDirection,
    ChangeScreeningResult,
    ChangeSummaryStats,
    NDVIDistributionStats,
    ReviewPriority,
    ThresholdSensitivityRow,
)
from eoflow.exceptions import AnalysisError
from eoflow.ingestion.models import IngestedPair
from eoflow.models.common import BoundingBox, ChangeAlgorithm, OutputFormat
from eoflow.models.config import AnalysisConfig, QualityConfig
from eoflow.processing.aoi import WGS84_EPSG, AOIContext
from eoflow.processing.crs import reproject_geometry
from eoflow.processing.raster import PreprocessedPair, ReferenceGrid

NDVI_DENOMINATOR_EPSILON = 1e-6
AOI_MEDIAN_SHIFT_WARN_THRESHOLD = 0.05
PRIORITY_REVIEW_MIN_PIXELS = 5

ANALYTICAL_LIMITATION_NOTICE = (
    "OBSERVATIONAL LIMITATION: Detected polygons must be interpreted as spectral change "
    "candidates (ΔNDVI) rather than confirmed land-cover changes. A spectral difference "
    "alone does not identify physical land-use events and may reflect crop phenology, "
    "harvesting, irrigation, soil moisture, or illumination effects. Human analyst "
    "verification with contextual imagery is required."
)

COMPARABILITY_SCIENTIFIC_CAVEAT = (
    "Sentinel-2 Level-2A bottom-of-atmosphere (BOA) surface reflectance reduces atmospheric "
    "scattering but does NOT remove seasonal vegetation phenology, agricultural management "
    "(harvesting/irrigation), solar illumination angle (BRDF) variations, surface moisture "
    "differences, or thin unmasked haze."
)


def _classify_review_priority(pixel_count: int) -> ReviewPriority:
    """Assign spatial-support triage tier based on connected pixel count."""
    if pixel_count <= 1:
        return ReviewPriority.LOW_CONFIDENCE_SINGLE_PIXEL
    if pixel_count < PRIORITY_REVIEW_MIN_PIXELS:
        return ReviewPriority.MODERATE_SUPPORT
    return ReviewPriority.PRIORITY_REVIEW


def compute_ndvi(
    red_b04: npt.NDArray[np.float32],
    nir_b08: npt.NDArray[np.float32],
    valid_mask: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float32]:
    """Compute NDVI = (B08 - B04) / (B08 + B04) strictly on valid unmasked pixels."""
    if red_b04.shape != nir_b08.shape or red_b04.shape != valid_mask.shape:
        raise AnalysisError(
            f"Incompatible array shapes for NDVI calculation: "
            f"B04={red_b04.shape}, B08={nir_b08.shape}, mask={valid_mask.shape}."
        )

    ndvi = np.full(red_b04.shape, np.nan, dtype=np.float32)
    numerator = nir_b08.astype(np.float64) - red_b04.astype(np.float64)
    denominator = nir_b08.astype(np.float64) + red_b04.astype(np.float64)

    computable = (
        valid_mask
        & np.isfinite(numerator)
        & np.isfinite(denominator)
        & (np.abs(denominator) > NDVI_DENOMINATOR_EPSILON)
    )
    raw_ndvi = np.divide(
        numerator,
        denominator,
        out=np.full(red_b04.shape, np.nan, dtype=np.float64),
        where=computable,
    )
    # Clip minor radiometric noise outside theoretical [-1, 1] bounds on valid pixels
    ndvi[computable] = np.clip(raw_ndvi[computable], -1.0, 1.0).astype(np.float32)
    return ndvi


def compute_ndvi_distribution(
    ndvi: npt.NDArray[np.float32],
    valid_mask: npt.NDArray[np.bool_],
) -> NDVIDistributionStats:
    """Compute robust summary statistics of valid NDVI values inside the AOI."""
    vals = ndvi[valid_mask & np.isfinite(ndvi)].astype(np.float64)
    if vals.size == 0:
        raise AnalysisError("Cannot compute NDVI distribution: zero valid finite NDVI pixels.")

    p10, median, p90 = np.percentile(vals, [10.0, 50.0, 90.0])
    return NDVIDistributionStats(
        valid_pixel_count=int(vals.size),
        mean=float(np.mean(vals)),
        std=float(np.std(vals)),
        min=float(np.min(vals)),
        p10=float(p10),
        median=float(median),
        p90=float(p90),
        max=float(np.max(vals)),
    )


def _circular_doy_difference(doy_a: int, doy_b: int) -> int:
    """Compute shortest calendar distance in days between two days-of-year (1..366)."""
    raw_diff = abs(doy_a - doy_b)
    return min(raw_diff, 365 - raw_diff)


def assess_acquisition_comparability(
    ingested: IngestedPair,
    preprocessed: PreprocessedPair,
    ndvi_before_stats: NDVIDistributionStats,
    ndvi_after_stats: NDVIDistributionStats,
    quality_config: QualityConfig,
) -> AcquisitionComparability:
    """Evaluate temporal, seasonal, metadata, and radiometric comparability of the pair."""
    dt_before = ingested.before.datetime_utc
    dt_after = ingested.after.datetime_utc

    temporal_sep_days = (dt_after - dt_before).total_seconds() / 86_400.0
    before_doy = dt_before.timetuple().tm_yday
    after_doy = dt_after.timetuple().tm_yday
    seasonal_doy_diff = _circular_doy_difference(before_doy, after_doy)

    same_platform: bool | None = None
    if ingested.before.platform and ingested.after.platform:
        same_platform = ingested.before.platform.lower() == ingested.after.platform.lower()

    same_tile: bool | None = None
    if ingested.before.mgrs_tile and ingested.after.mgrs_tile:
        same_tile = ingested.before.mgrs_tile == ingested.after.mgrs_tile

    same_baseline: bool | None = None
    if ingested.before.processing_baseline and ingested.after.processing_baseline:
        same_baseline = ingested.before.processing_baseline == ingested.after.processing_baseline

    sun_elev_diff: float | None = None
    if (
        ingested.before.sun_elevation_deg is not None
        and ingested.after.sun_elevation_deg is not None
    ):
        sun_elev_diff = abs(ingested.after.sun_elevation_deg - ingested.before.sun_elevation_deg)

    median_shift = ndvi_after_stats.median - ndvi_before_stats.median
    warnings: list[str] = []

    if temporal_sep_days <= 0.0:
        warnings.append(
            f"Chronological order warning: 'after' timestamp ({dt_after.isoformat()}) is not "
            f"later than 'before' ({dt_before.isoformat()})."
        )
    elif temporal_sep_days > quality_config.max_temporal_gap_days:
        warnings.append(
            f"Large temporal separation ({temporal_sep_days:.1f} days) exceeds configured "
            f"guideline ({quality_config.max_temporal_gap_days} days); long-term land-cover "
            "and seasonal cycles may confound interpretation."
        )

    if seasonal_doy_diff > quality_config.warn_seasonal_doy_diff_days:
        warnings.append(
            f"Seasonal offset warning: acquisitions are separated by {seasonal_doy_diff} "
            f"calendar days-of-year (DOY {before_doy} vs. DOY {after_doy}, threshold "
            f"{quality_config.warn_seasonal_doy_diff_days} days). Vegetation phenology may "
            "account for observed ΔNDVI variations."
        )

    if same_baseline is False:
        warnings.append(
            f"Processing baseline mismatch ({ingested.before.processing_baseline} vs. "
            f"{ingested.after.processing_baseline}); verify radiometric offset consistency."
        )

    if same_tile is False:
        warnings.append(
            f"Different Sentinel-2 MGRS tiles ({ingested.before.mgrs_tile} vs. "
            f"{ingested.after.mgrs_tile}); viewing geometry may differ across orbits."
        )

    if sun_elev_diff is not None and sun_elev_diff > 10.0:
        warnings.append(
            f"Sun elevation differs by {sun_elev_diff:.1f}° between acquisitions, which can "
            "introduce bidirectional reflectance (BRDF) and shadow-length differences."
        )

    if abs(median_shift) >= AOI_MEDIAN_SHIFT_WARN_THRESHOLD:
        direction_word = "decrease" if median_shift < 0.0 else "increase"
        warnings.append(
            f"Strong AOI-wide median NDVI {direction_word} ({median_shift:+.4f}, from "
            f"{ndvi_before_stats.median:.4f} to {ndvi_after_stats.median:.4f}) over "
            f"{temporal_sep_days:.1f} days suggests seasonal, phenological, or agricultural "
            "effects (harvesting, irrigation, soil moisture) may explain a substantial "
            "proportion of detected candidates."
        )

    return AcquisitionComparability(
        before_datetime_utc=dt_before.isoformat(),
        after_datetime_utc=dt_after.isoformat(),
        temporal_separation_days=temporal_sep_days,
        before_day_of_year=before_doy,
        after_day_of_year=after_doy,
        seasonal_doy_diff_days=seasonal_doy_diff,
        same_platform=same_platform,
        same_mgrs_tile=same_tile,
        same_processing_baseline=same_baseline,
        sun_elevation_diff_deg=sun_elev_diff,
        before_valid_fraction=preprocessed.before.mask_stats.valid_fraction,
        after_valid_fraction=preprocessed.after.mask_stats.valid_fraction,
        joint_valid_fraction=preprocessed.joint_valid_fraction,
        ndvi_before_stats=ndvi_before_stats,
        ndvi_after_stats=ndvi_after_stats,
        aoi_median_ndvi_shift=median_shift,
        warnings=warnings,
        scientific_caveat=COMPARABILITY_SCIENTIFIC_CAVEAT,
    )


def _extract_candidate_geometries(
    signed_state: npt.NDArray[np.int8],
    grid: ReferenceGrid,
    min_change_area_m2: float,
) -> list[tuple[Polygon | MultiPolygon, ChangeDirection]]:
    """Polygonize signed candidate mask (1=increase, -1=decrease) and filter by area."""
    active_mask = signed_state != 0
    if not np.any(active_mask):
        return []

    extracted: list[tuple[Polygon | MultiPolygon, ChangeDirection]] = []
    for geom_dict, raw_val in shapes(
        signed_state.astype(np.int16),
        mask=active_mask,
        connectivity=8,
        transform=grid.transform,
    ):
        state_code = int(raw_val)
        if state_code not in {-1, 1}:
            continue
        geom: BaseGeometry = shape(geom_dict)
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.is_empty or not isinstance(geom, Polygon | MultiPolygon):
            continue
        if float(geom.area) < min_change_area_m2:
            continue
        direction = ChangeDirection.INCREASE if state_code == 1 else ChangeDirection.DECREASE
        extracted.append((geom, direction))

    extracted.sort(key=lambda item: float(item[0].area), reverse=True)
    return extracted


def _build_signed_state(
    metric: npt.NDArray[np.float32],
    valid_mask: npt.NDArray[np.bool_],
    threshold: float,
) -> npt.NDArray[np.int8]:
    """Classify each valid pixel into -1 (decrease), +1 (increase), or 0 (unchanged/masked)."""
    state = np.zeros(metric.shape, dtype=np.int8)
    computable = valid_mask & np.isfinite(metric)
    state[computable & (metric >= threshold)] = 1
    state[computable & (metric <= -threshold)] = -1
    return state


def run_change_screening(
    ingested: IngestedPair,
    preprocessed: PreprocessedPair,
    aoi: AOIContext,
    analysis_config: AnalysisConfig,
    quality_config: QualityConfig,
) -> ChangeScreeningResult:
    """Execute deterministic ΔNDVI change screening, polygonization, and sensitivity analysis."""
    if preprocessed.joint_valid_pixels == 0:
        raise AnalysisError(
            "Cannot perform change screening: zero jointly valid pixels remain inside the AOI "
            "after cloud and NoData masking."
        )

    ndvi_before = compute_ndvi(
        red_b04=preprocessed.before.bands["B04"],
        nir_b08=preprocessed.before.bands["B08"],
        valid_mask=preprocessed.before.valid_mask,
    )
    ndvi_after = compute_ndvi(
        red_b04=preprocessed.after.bands["B04"],
        nir_b08=preprocessed.after.bands["B08"],
        valid_mask=preprocessed.after.valid_mask,
    )

    joint_finite = (
        preprocessed.joint_valid_mask & np.isfinite(ndvi_before) & np.isfinite(ndvi_after)
    )
    if not np.any(joint_finite):
        raise AnalysisError(
            "Cannot perform change screening: zero pixels have finite NDVI in both acquisitions."
        )

    delta_ndvi = np.full(ndvi_before.shape, np.nan, dtype=np.float32)
    delta_ndvi[joint_finite] = (
        ndvi_after[joint_finite].astype(np.float64) - ndvi_before[joint_finite].astype(np.float64)
    ).astype(np.float32)

    denominator_excluded = 0
    if analysis_config.algorithm == ChangeAlgorithm.DELTA_NDVI:
        change_metric = delta_ndvi.copy()
    else:
        # Experimental optional normalized NDVI difference with explicit zero-denominator guard
        change_metric = np.full(ndvi_before.shape, np.nan, dtype=np.float32)
        ndvi_sum = ndvi_after.astype(np.float64) + ndvi_before.astype(np.float64)
        stable_denom = joint_finite & (np.abs(ndvi_sum) >= analysis_config.normalized_diff_epsilon)
        denominator_excluded = int(np.count_nonzero(joint_finite & ~stable_denom))
        norm_vals = np.divide(
            delta_ndvi.astype(np.float64),
            ndvi_sum,
            out=np.full(ndvi_before.shape, np.nan, dtype=np.float64),
            where=stable_denom,
        )
        change_metric[stable_denom] = norm_vals[stable_denom].astype(np.float32)

    ndvi_before_stats = compute_ndvi_distribution(ndvi_before, preprocessed.before.valid_mask)
    ndvi_after_stats = compute_ndvi_distribution(ndvi_after, preprocessed.after.valid_mask)
    comparability = assess_acquisition_comparability(
        ingested=ingested,
        preprocessed=preprocessed,
        ndvi_before_stats=ndvi_before_stats,
        ndvi_after_stats=ndvi_after_stats,
        quality_config=quality_config,
    )

    grid = preprocessed.grid
    pixel_area_m2 = grid.resolution_m * grid.resolution_m
    aoi_total_pixels = int(np.count_nonzero(preprocessed.aoi_mask))
    aoi_total_area_m2 = float(aoi_total_pixels) * pixel_area_m2
    joint_valid_pixels = int(np.count_nonzero(joint_finite))
    joint_valid_area_m2 = float(joint_valid_pixels) * pixel_area_m2

    # Primary threshold screening & polygonization
    primary_state = _build_signed_state(
        metric=change_metric,
        valid_mask=joint_finite,
        threshold=analysis_config.threshold,
    )
    raw_candidate_pixels = int(np.count_nonzero(primary_state != 0))
    filtered_geoms = _extract_candidate_geometries(
        signed_state=primary_state,
        grid=grid,
        min_change_area_m2=analysis_config.min_change_area_m2,
    )

    # Encode output raster mask: 0=unchanged, 1=decrease candidate, 2=increase candidate, 255=masked
    candidate_mask = np.full((grid.height, grid.width), 255, dtype=np.uint8)
    candidate_mask[joint_finite] = 0

    candidates: list[CandidatePolygonEvidence] = []
    for idx, (geom_proj, direction) in enumerate(filtered_geoms, start=1):
        poly_mask = geometry_mask(
            geometries=[geom_proj],
            out_shape=(grid.height, grid.width),
            transform=grid.transform,
            invert=True,
            all_touched=False,
        )
        # Intersect with active pixels of the same direction so stats reflect exact pixels
        expected_code = 1 if direction == ChangeDirection.INCREASE else -1
        member_pixels = poly_mask & (primary_state == expected_code)
        if not np.any(member_pixels):
            member_pixels = poly_mask & joint_finite

        pixel_count = int(np.count_nonzero(member_pixels))
        if pixel_count == 0:
            continue

        candidate_mask[member_pixels] = 2 if direction == ChangeDirection.INCREASE else 1

        d_vals = delta_ndvi[member_pixels].astype(np.float64)
        b_vals = ndvi_before[member_pixels].astype(np.float64)
        a_vals = ndvi_after[member_pixels].astype(np.float64)

        geom_wgs84 = reproject_geometry(geom_proj, grid.crs, WGS84_EPSG)
        c_proj = geom_proj.centroid
        c_wgs = geom_wgs84.centroid
        p_minx, p_miny, p_maxx, p_maxy = geom_proj.bounds
        w_minx, w_miny, w_maxx, w_maxy = geom_wgs84.bounds
        area_m2 = float(geom_proj.area)

        candidates.append(
            CandidatePolygonEvidence(
                candidate_id=f"CAND-{idx:03d}",
                review_priority=_classify_review_priority(pixel_count),
                direction=direction,
                pixel_count=pixel_count,
                area_m2=area_m2,
                area_hectares=area_m2 / 10_000.0,
                centroid_projected=(float(c_proj.x), float(c_proj.y)),
                centroid_wgs84=(float(c_wgs.x), float(c_wgs.y)),
                bounds_projected=BoundingBox(
                    min_x=p_minx, min_y=p_miny, max_x=p_maxx, max_y=p_maxy
                ),
                bounds_wgs84=BoundingBox(min_x=w_minx, min_y=w_miny, max_x=w_maxx, max_y=w_maxy),
                mean_delta_ndvi=float(np.mean(d_vals)),
                std_delta_ndvi=float(np.std(d_vals)),
                min_delta_ndvi=float(np.min(d_vals)),
                max_delta_ndvi=float(np.max(d_vals)),
                mean_ndvi_before=float(np.mean(b_vals)),
                mean_ndvi_after=float(np.mean(a_vals)),
                geometry_projected_geojson=mapping(geom_proj),
                geometry_wgs84_geojson=mapping(geom_wgs84),
            )
        )

    # Sensitivity analysis across configured thresholds
    all_thresholds = sorted(
        {
            round(float(t), 6)
            for t in [*analysis_config.sensitivity_thresholds, analysis_config.threshold]
        }
    )
    sensitivity_rows: list[ThresholdSensitivityRow] = []
    for tau in all_thresholds:
        is_primary = abs(tau - analysis_config.threshold) < 1e-6
        state_tau = (
            primary_state if is_primary else _build_signed_state(change_metric, joint_finite, tau)
        )
        geoms_tau = (
            filtered_geoms
            if is_primary
            else _extract_candidate_geometries(state_tau, grid, analysis_config.min_change_area_m2)
        )
        cand_pixels = int(np.count_nonzero(state_tau != 0))
        cand_area_m2 = float(cand_pixels) * pixel_area_m2
        aoi_pct = min(100.0, (cand_area_m2 / aoi_total_area_m2) * 100.0)
        valid_pct = min(100.0, (cand_area_m2 / joint_valid_area_m2) * 100.0)

        sensitivity_rows.append(
            ThresholdSensitivityRow(
                threshold=tau,
                is_primary=is_primary,
                candidate_pixels=cand_pixels,
                candidate_area_m2=cand_area_m2,
                aoi_affected_pct=aoi_pct,
                valid_aoi_affected_pct=valid_pct,
                polygon_count=len(geoms_tau),
            )
        )

    filtered_candidate_pixels = sum(c.pixel_count for c in candidates)
    increase_polys = [c for c in candidates if c.direction == ChangeDirection.INCREASE]
    decrease_polys = [c for c in candidates if c.direction == ChangeDirection.DECREASE]
    single_pixel_count = sum(1 for c in candidates if c.pixel_count <= 1)
    multi_pixel_count = len(candidates) - single_pixel_count
    priority_review_count = sum(
        1 for c in candidates if c.review_priority == ReviewPriority.PRIORITY_REVIEW
    )
    increase_area_m2 = sum(c.area_m2 for c in increase_polys)
    decrease_area_m2 = sum(c.area_m2 for c in decrease_polys)
    total_cand_area_m2 = increase_area_m2 + decrease_area_m2

    valid_delta = delta_ndvi[joint_finite].astype(np.float64)
    summary = ChangeSummaryStats(
        algorithm=analysis_config.algorithm,
        primary_threshold=analysis_config.threshold,
        min_change_area_m2=analysis_config.min_change_area_m2,
        aoi_total_area_m2=aoi_total_area_m2,
        aoi_total_pixels=aoi_total_pixels,
        joint_valid_pixels=joint_valid_pixels,
        joint_valid_area_m2=joint_valid_area_m2,
        denominator_excluded_pixels=denominator_excluded,
        raw_candidate_pixels=raw_candidate_pixels,
        filtered_candidate_pixels=filtered_candidate_pixels,
        total_candidate_polygons=len(candidates),
        increase_polygon_count=len(increase_polys),
        decrease_polygon_count=len(decrease_polys),
        single_pixel_polygon_count=single_pixel_count,
        multi_pixel_polygon_count=multi_pixel_count,
        priority_review_polygon_count=priority_review_count,
        total_candidate_area_m2=total_cand_area_m2,
        increase_area_m2=increase_area_m2,
        decrease_area_m2=decrease_area_m2,
        aoi_candidate_pct=min(100.0, (total_cand_area_m2 / aoi_total_area_m2) * 100.0),
        valid_aoi_candidate_pct=min(100.0, (total_cand_area_m2 / joint_valid_area_m2) * 100.0),
        delta_ndvi_mean=float(np.mean(valid_delta)),
        delta_ndvi_std=float(np.std(valid_delta)),
        delta_ndvi_min=float(np.min(valid_delta)),
        delta_ndvi_max=float(np.max(valid_delta)),
        analytical_limitation_notice=ANALYTICAL_LIMITATION_NOTICE,
    )

    return ChangeScreeningResult(
        ndvi_before=ndvi_before,
        ndvi_after=ndvi_after,
        change_metric=change_metric,
        delta_ndvi=delta_ndvi,
        candidate_mask=candidate_mask,
        summary=summary,
        candidates=candidates,
        sensitivity=sensitivity_rows,
        comparability=comparability,
        exported_files={},
    )


def _write_geotiff(
    path: Path,
    array: npt.NDArray[np.float32] | npt.NDArray[np.uint8],
    grid: ReferenceGrid,
    nodata: float | int,
) -> Path:
    """Write a single-band georeferenced GeoTIFF to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=grid.height,
        width=grid.width,
        count=1,
        dtype=str(array.dtype),
        crs=grid.crs,
        transform=grid.transform,
        nodata=nodata,
        compress="DEFLATE",
    ) as dst:
        dst.write(array, 1)
    return path


def export_change_outputs(
    result: ChangeScreeningResult,
    grid: ReferenceGrid,
    output_dir: Path,
    formats: list[OutputFormat],
) -> dict[str, Path]:
    """Export requested GeoTIFF rasters and WGS84 GeoJSON candidate polygons."""
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}

    if OutputFormat.GEOTIFF in formats:
        exported["ndvi_before_tif"] = _write_geotiff(
            output_dir / "ndvi_before.tif", result.ndvi_before, grid, nodata=np.nan
        )
        exported["ndvi_after_tif"] = _write_geotiff(
            output_dir / "ndvi_after.tif", result.ndvi_after, grid, nodata=np.nan
        )
        exported["delta_ndvi_tif"] = _write_geotiff(
            output_dir / "delta_ndvi.tif", result.delta_ndvi, grid, nodata=np.nan
        )
        if result.summary.algorithm == ChangeAlgorithm.NORMALIZED_NDVI_DIFFERENCE:
            exported["normalized_ndvi_diff_tif"] = _write_geotiff(
                output_dir / "normalized_ndvi_diff.tif",
                result.change_metric,
                grid,
                nodata=np.nan,
            )
        exported["change_mask_tif"] = _write_geotiff(
            output_dir / "change_mask.tif", result.candidate_mask, grid, nodata=255
        )

    if OutputFormat.GEOJSON in formats:
        features: list[dict[str, Any]] = []
        for cand in result.candidates:
            features.append(
                {
                    "type": "Feature",
                    "id": cand.candidate_id,
                    "properties": {
                        "candidate_id": cand.candidate_id,
                        "classification_label": cand.classification_label,
                        "review_priority": cand.review_priority.value,
                        "is_single_pixel": cand.pixel_count <= 1,
                        "direction": cand.direction.value,
                        "pixel_count": cand.pixel_count,
                        "area_m2": round(cand.area_m2, 2),
                        "area_hectares": round(cand.area_hectares, 4),
                        "mean_delta_ndvi": round(cand.mean_delta_ndvi, 4),
                        "std_delta_ndvi": round(cand.std_delta_ndvi, 4),
                        "min_delta_ndvi": round(cand.min_delta_ndvi, 4),
                        "max_delta_ndvi": round(cand.max_delta_ndvi, 4),
                        "mean_ndvi_before": round(cand.mean_ndvi_before, 4),
                        "mean_ndvi_after": round(cand.mean_ndvi_after, 4),
                    },
                    "geometry": cand.geometry_wgs84_geojson,
                }
            )

        geojson_payload = {
            "type": "FeatureCollection",
            "name": "eoflow_spectral_change_candidates",
            "metadata": {
                "algorithm": result.summary.algorithm.value,
                "threshold": result.summary.primary_threshold,
                "min_change_area_m2": result.summary.min_change_area_m2,
                "single_pixel_polygon_count": result.summary.single_pixel_polygon_count,
                "multi_pixel_polygon_count": result.summary.multi_pixel_polygon_count,
                "priority_review_polygon_count": result.summary.priority_review_polygon_count,
                "limitation_notice": result.summary.analytical_limitation_notice,
            },
            "features": features,
        }
        geojson_path = output_dir / "change_candidates.geojson"
        geojson_path.write_text(json.dumps(geojson_payload, indent=2), encoding="utf-8")
        exported["change_candidates_geojson"] = geojson_path

    result.exported_files.update(exported)
    return exported
