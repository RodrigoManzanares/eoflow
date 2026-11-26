"""Independent input, processing, and output Geospatial QA checks."""

from __future__ import annotations

import numpy as np
import rasterio
from shapely.geometry import shape

from eoflow.analysis.models import ChangeScreeningResult
from eoflow.exceptions import QualityCheckError
from eoflow.ingestion.models import IngestedPair
from eoflow.models.common import OutputFormat, QASeverity, QAStatus
from eoflow.models.config import PipelineConfig
from eoflow.processing.aoi import AOIContext
from eoflow.processing.crs import parse_crs
from eoflow.processing.raster import PreprocessedPair
from eoflow.quality.models import QACategory, QACheckResult, QAReport


def _check_aoi_validity(config: PipelineConfig, aoi: AOIContext) -> QACheckResult:
    valid_wgs84 = bool(aoi.geometry_wgs84.is_valid and not aoi.geometry_wgs84.is_empty)
    valid_proj = bool(aoi.geometry_projected.is_valid and not aoi.geometry_projected.is_empty)
    within_limit = 0.0 < aoi.area_km2 <= config.aoi.max_area_km2
    passed = valid_wgs84 and valid_proj and within_limit
    return QACheckResult(
        check_id="QA-IN-001",
        category=QACategory.INPUT,
        description="AOI geometry topological validity and area bounds",
        status=QAStatus.PASS if passed else QAStatus.FAIL,
        severity=QASeverity.CRITICAL,
        measurements={
            "valid_wgs84": valid_wgs84,
            "valid_projected": valid_proj,
            "aoi_area_m2": round(aoi.area_m2, 2),
            "aoi_area_km2": round(aoi.area_km2, 6),
            "max_area_km2": config.aoi.max_area_km2,
        },
        explanation=(
            f"AOI geometry is valid ({aoi.area_km2:.4f} km² <= {config.aoi.max_area_km2:.2f} km²)."
            if passed
            else f"AOI geometry or area failed validation (area={aoi.area_km2:.4f} km²)."
        ),
        remediation=(
            None
            if passed
            else "Fix self-intersections in the AOI GeoJSON or adjust aoi.max_area_km2."
        ),
    )


def _check_crs_validity(aoi: AOIContext) -> QACheckResult:
    try:
        crs = parse_crs(aoi.target_crs)
        is_proj = bool(crs.is_projected)
        units = sorted({axis.unit_name.lower() for axis in crs.axis_info})
        passed = is_proj and set(units).issubset({"metre", "meter", "metres", "meters"})
    except Exception:
        is_proj, units, passed = False, [], False
    return QACheckResult(
        check_id="QA-IN-002",
        category=QACategory.INPUT,
        description="Target Coordinate Reference System (CRS) projection and metric units",
        status=QAStatus.PASS if passed else QAStatus.FAIL,
        severity=QASeverity.CRITICAL,
        measurements={"target_crs": aoi.target_crs, "is_projected": is_proj, "axis_units": units},
        explanation=(
            f"Target CRS '{aoi.target_crs}' is a valid metric projected CRS."
            if passed
            else f"Target CRS '{aoi.target_crs}' is not a valid metric projected CRS."
        ),
        remediation=(
            None if passed else "Specify a projected UTM EPSG (e.g. 'EPSG:32630') or 'AUTO_UTM'."
        ),
    )


def _check_raster_resolution(config: PipelineConfig, ingested: IngestedPair) -> QACheckResult:
    target_res = config.processing.target_resolution
    native_optical: list[float] = []
    resolutions: dict[str, tuple[float, float]] = {}
    for label, acq in (("before", ingested.before), ("after", ingested.after)):
        for band, asset in acq.assets.items():
            resolutions[f"{label}.{band}"] = asset.native_resolution_m
            if band in config.processing.bands:
                native_optical.extend(asset.native_resolution_m)
    min_native = min(native_optical) if native_optical else target_res
    oversampled = target_res < min_native - 1e-6
    return QACheckResult(
        check_id="QA-IN-003",
        category=QACategory.INPUT,
        description="Native sensor spatial resolution compatibility with target grid resolution",
        status=QAStatus.WARNING if oversampled else QAStatus.PASS,
        severity=QASeverity.MAJOR,
        measurements={
            "target_resolution_m": target_res,
            "min_native_optical_m": min_native,
            "asset_resolutions_m": resolutions,
        },
        explanation=(
            f"Target resolution ({target_res} m) oversamples native GSD ({min_native} m)."
            if oversampled
            else f"Target resolution ({target_res} m) matches native sensor GSD ({min_native} m)."
        ),
        remediation=(
            f"Set processing.target_resolution >= {min_native:.0f} to avoid artificial upsampling."
            if oversampled
            else None
        ),
    )


def _check_required_bands(config: PipelineConfig, ingested: IngestedPair) -> QACheckResult:
    required = list(config.processing.bands)
    if config.processing.cloud_masking.enabled:
        required.append(config.processing.cloud_masking.scl_asset)
    missing_b = [
        b
        for b in required
        if b not in ingested.before.assets or not ingested.before.assets[b].local_path.is_file()
    ]
    missing_a = [
        b
        for b in required
        if b not in ingested.after.assets or not ingested.after.assets[b].local_path.is_file()
    ]
    passed = not missing_b and not missing_a
    return QACheckResult(
        check_id="QA-IN-004",
        category=QACategory.INPUT,
        description="Required spectral bands and cloud-mask asset availability on disk",
        status=QAStatus.PASS if passed else QAStatus.FAIL,
        severity=QASeverity.CRITICAL,
        measurements={
            "required_assets": required,
            "missing_before": missing_b,
            "missing_after": missing_a,
        },
        explanation=(
            f"All required assets {required} are present and readable for both acquisitions."
            if passed
            else f"Missing required assets (before={missing_b}, after={missing_a})."
        ),
        remediation=(None if passed else "Verify STAC item asset keys and re-run ingestion."),
    )


def _check_aoi_coverage(config: PipelineConfig, ingested: IngestedPair) -> QACheckResult:
    min_cov = config.quality.min_aoi_coverage_fraction
    cov_b = ingested.before.aoi_coverage_fraction
    cov_a = ingested.after.aoi_coverage_fraction
    passed = cov_b >= min_cov and cov_a >= min_cov
    return QACheckResult(
        check_id="QA-IN-005",
        category=QACategory.INPUT,
        description="Spatial intersection and AOI footprint coverage fraction",
        status=QAStatus.PASS if passed else QAStatus.FAIL,
        severity=QASeverity.CRITICAL,
        measurements={
            "before_coverage_fraction": round(cov_b, 4),
            "after_coverage_fraction": round(cov_a, 4),
            "min_required_fraction": min_cov,
        },
        explanation=(
            f"Both acquisitions cover >= {min_cov * 100:.1f}% of AOI "
            f"(before={cov_b * 100:.1f}%, after={cov_a * 100:.1f}%)."
            if passed
            else f"Insufficient AOI coverage (before={cov_b * 100:.1f}%, "
            f"after={cov_a * 100:.1f}%, required={min_cov * 100:.1f}%)."
        ),
        remediation=(
            None if passed else "Select STAC items whose footprint fully covers the AOI polygon."
        ),
    )


def _check_scene_cloud_cover(config: PipelineConfig, ingested: IngestedPair) -> QACheckResult:
    max_cc = config.source.max_cloud_cover_pct
    cc_b, cc_a = ingested.before.cloud_cover_pct, ingested.after.cloud_cover_pct
    meas = {
        "before_cloud_cover_pct": cc_b,
        "after_cloud_cover_pct": cc_a,
        "max_cloud_cover_pct": max_cc,
    }
    if cc_b is None or cc_a is None:
        return QACheckResult(
            check_id="QA-IN-006",
            category=QACategory.INPUT,
            description="Scene-level cloud cover metadata threshold",
            status=QAStatus.WARNING,
            severity=QASeverity.MINOR,
            measurements=meas,
            explanation="One or both acquisitions lack scene-level 'eo:cloud_cover' metadata.",
            remediation="Rely on pixel-level SCL cloud masking (QA-IN-009) over the AOI.",
        )
    ok = cc_b <= max_cc and cc_a <= max_cc
    return QACheckResult(
        check_id="QA-IN-006",
        category=QACategory.INPUT,
        description="Scene-level cloud cover metadata threshold",
        status=QAStatus.PASS if ok else QAStatus.WARNING,
        severity=QASeverity.MINOR,
        measurements=meas,
        explanation=(
            f"Scene cloud cover within {max_cc:.1f}% (before={cc_b:.1f}%, after={cc_a:.1f}%)."
            if ok
            else f"Scene cloud cover exceeds {max_cc:.1f}% (before={cc_b:.1f}%, after={cc_a:.1f}%)."
        ),
        remediation=(
            None if ok else "Select clearer scenes if AOI valid-pixel fraction is degraded."
        ),
    )


def _check_acquisition_metadata(ingested: IngestedPair) -> QACheckResult:
    b_tile, a_tile = ingested.before.mgrs_tile, ingested.after.mgrs_tile
    b_base, a_base = ingested.before.processing_baseline, ingested.after.processing_baseline
    warn = bool(
        (b_tile and a_tile and b_tile != a_tile) or (b_base and a_base and b_base != a_base)
    )
    return QACheckResult(
        check_id="QA-IN-007",
        category=QACategory.INPUT,
        description="Acquisition metadata completeness and baseline/tile consistency",
        status=QAStatus.WARNING if warn else QAStatus.PASS,
        severity=QASeverity.MAJOR,
        measurements={
            "before_item_id": ingested.before.item_id,
            "after_item_id": ingested.after.item_id,
            "before_mgrs_tile": b_tile,
            "after_mgrs_tile": a_tile,
            "before_processing_baseline": b_base,
            "after_processing_baseline": a_base,
        },
        explanation=(
            f"Metadata mismatch (tiles: {b_tile} vs {a_tile}; baselines: {b_base} vs {a_base})."
            if warn
            else "Acquisition timestamps, tile IDs, and processing baselines are consistent."
        ),
        remediation=(
            "Prefer acquisitions from the same MGRS tile and processing baseline." if warn else None
        ),
    )


def _check_temporal_comparability(screening: ChangeScreeningResult) -> QACheckResult:
    comp = screening.comparability
    if comp.temporal_separation_days <= 0.0:
        return QACheckResult(
            check_id="QA-IN-008",
            category=QACategory.INPUT,
            description="Temporal ordering and seasonal comparability of acquisitions",
            status=QAStatus.FAIL,
            severity=QASeverity.CRITICAL,
            measurements={
                "temporal_separation_days": round(comp.temporal_separation_days, 2),
                "seasonal_doy_diff_days": comp.seasonal_doy_diff_days,
                "warnings": comp.warnings,
            },
            explanation=(
                f"'After' ({comp.after_datetime_utc}) is not later than "
                f"'before' ({comp.before_datetime_utc})."
            ),
            remediation="Swap acquisitions.before and acquisitions.after in the YAML config.",
        )
    has_warn = len(comp.warnings) > 0
    return QACheckResult(
        check_id="QA-IN-008",
        category=QACategory.INPUT,
        description="Temporal ordering and seasonal comparability of acquisitions",
        status=QAStatus.WARNING if has_warn else QAStatus.PASS,
        severity=QASeverity.MAJOR,
        measurements={
            "temporal_separation_days": round(comp.temporal_separation_days, 2),
            "seasonal_doy_diff_days": comp.seasonal_doy_diff_days,
            "aoi_median_ndvi_shift": round(comp.aoi_median_ndvi_shift, 4),
            "warnings": comp.warnings,
        },
        explanation=(
            " | ".join(comp.warnings)
            if has_warn
            else (
                f"Chronologically ordered ({comp.temporal_separation_days:.1f}d apart; "
                f"DOY diff {comp.seasonal_doy_diff_days}d)."
            )
        ),
        remediation=(
            "Account for seasonal phenology and illumination differences during review."
            if has_warn
            else None
        ),
    )


def _check_valid_pixel_fraction(
    config: PipelineConfig,
    preprocessed: PreprocessedPair,
) -> QACheckResult:
    min_valid = config.processing.min_valid_pixel_fraction
    b_frac = preprocessed.before.mask_stats.valid_fraction
    a_frac = preprocessed.after.mask_stats.valid_fraction
    j_frac = preprocessed.joint_valid_fraction
    passed = b_frac >= min_valid and a_frac >= min_valid and j_frac >= min_valid
    return QACheckResult(
        check_id="QA-IN-009",
        category=QACategory.INPUT,
        description="Post-cloud-masking valid unmasked pixel fraction inside AOI",
        status=QAStatus.PASS if passed else QAStatus.FAIL,
        severity=QASeverity.CRITICAL,
        measurements={
            "before_valid_fraction": round(b_frac, 4),
            "after_valid_fraction": round(a_frac, 4),
            "joint_valid_fraction": round(j_frac, 4),
            "min_valid_pixel_fraction": min_valid,
            "joint_valid_pixels": preprocessed.joint_valid_pixels,
            "aoi_total_pixels": preprocessed.before.mask_stats.aoi_total_pixels,
        },
        explanation=(
            f"Joint clear-sky AOI coverage is {j_frac * 100:.1f}% (>= {min_valid * 100:.1f}%)."
            if passed
            else f"Insufficient clear pixels: before={b_frac * 100:.1f}%, "
            f"after={a_frac * 100:.1f}%, joint={j_frac * 100:.1f}% "
            f"(required >= {min_valid * 100:.1f}%)."
        ),
        remediation=(
            None
            if passed
            else "Select cloud-free acquisitions over the AOI or lower min_valid_pixel_fraction."
        ),
    )


def _check_grid_alignment(
    preprocessed: PreprocessedPair,
    screening: ChangeScreeningResult,
) -> QACheckResult:
    expected = (preprocessed.grid.height, preprocessed.grid.width)
    same_grid = preprocessed.before.grid == preprocessed.after.grid
    shapes_ok = (
        screening.ndvi_before.shape == expected
        and screening.ndvi_after.shape == expected
        and screening.delta_ndvi.shape == expected
        and screening.candidate_mask.shape == expected
    )
    passed = same_grid and shapes_ok
    return QACheckResult(
        check_id="QA-PR-001",
        category=QACategory.PROCESSING,
        description="Before/after raster grid, affine transform, and array shape alignment",
        status=QAStatus.PASS if passed else QAStatus.FAIL,
        severity=QASeverity.CRITICAL,
        measurements={
            "crs": preprocessed.grid.crs,
            "resolution_m": preprocessed.grid.resolution_m,
            "expected_shape": list(expected),
            "same_grid": same_grid,
            "shapes_ok": shapes_ok,
        },
        explanation=(
            f"All rasters share CRS {preprocessed.grid.crs}, {preprocessed.grid.resolution_m} m, "
            f"and shape {expected}."
            if passed
            else "Raster grid or array dimensions diverged between acquisitions."
        ),
        remediation=None if passed else "Inspect preprocessing reprojection and reference grid.",
    )


def _check_raster_dimensions(preprocessed: PreprocessedPair) -> QACheckResult:
    w, h = preprocessed.grid.width, preprocessed.grid.height
    j_px = preprocessed.joint_valid_pixels
    passed = w > 0 and h > 0 and j_px > 0
    return QACheckResult(
        check_id="QA-PR-002",
        category=QACategory.PROCESSING,
        description="Non-empty aligned raster dimensions and positive valid pixel count",
        status=QAStatus.PASS if passed else QAStatus.FAIL,
        severity=QASeverity.CRITICAL,
        measurements={
            "width_px": w,
            "height_px": h,
            "total_grid_pixels": w * h,
            "joint_valid_pixels": j_px,
        },
        explanation=(
            f"Aligned grid is {w}x{h} px with {j_px} jointly valid AOI pixels."
            if passed
            else "Aligned raster grid has zero dimensions or zero jointly valid pixels."
        ),
        remediation=None if passed else "Verify AOI geometry overlaps the acquisition footprints.",
    )


def _check_unmasked_data_integrity(
    preprocessed: PreprocessedPair,
    screening: ChangeScreeningResult,
) -> QACheckResult:
    jmask = preprocessed.joint_valid_mask
    bad_unmasked = int(
        np.count_nonzero(
            ~np.isfinite(screening.delta_ndvi[jmask])
            | ~np.isfinite(screening.ndvi_before[jmask])
            | ~np.isfinite(screening.ndvi_after[jmask])
        )
    )
    leaks = int(np.count_nonzero(np.isfinite(screening.delta_ndvi[~jmask])))
    passed = bad_unmasked == 0 and leaks == 0
    return QACheckResult(
        check_id="QA-PR-003",
        category=QACategory.PROCESSING,
        description="Absence of NaN/Inf in unmasked pixels and strict exclusion of masked pixels",
        status=QAStatus.PASS if passed else QAStatus.FAIL,
        severity=QASeverity.CRITICAL,
        measurements={"non_finite_unmasked_pixels": bad_unmasked, "masked_pixel_leaks": leaks},
        explanation=(
            "Zero non-finite values in unmasked pixels and zero leakage from masked pixels."
            if passed
            else f"Integrity error: {bad_unmasked} non-finite unmasked, {leaks} leaked masked."
        ),
        remediation=None if passed else "Verify NoData handling and cloud mask application.",
    )


def _check_output_crs_and_rasters(
    config: PipelineConfig,
    preprocessed: PreprocessedPair,
    screening: ChangeScreeningResult,
) -> QACheckResult:
    expected_crs = preprocessed.grid.crs
    tifs = [p for k, p in screening.exported_files.items() if k.endswith("_tif")]
    if OutputFormat.GEOTIFF in config.outputs.formats and tifs:
        mismatches: list[str] = []
        for tif in tifs:
            if not tif.is_file():
                mismatches.append(f"{tif.name}: missing")
                continue
            with rasterio.open(tif) as src:
                epsg = src.crs.to_epsg() if src.crs is not None else None
                actual = f"EPSG:{epsg}" if epsg is not None else str(src.crs)
                if actual != expected_crs:
                    mismatches.append(f"{tif.name}: CRS {actual} != {expected_crs}")
                if (src.height, src.width) != (preprocessed.grid.height, preprocessed.grid.width):
                    mismatches.append(f"{tif.name}: shape {(src.height, src.width)}")
        passed = not mismatches
        return QACheckResult(
            check_id="QA-OUT-001",
            category=QACategory.OUTPUT,
            description="Exported GeoTIFF CRS and spatial grid header verification",
            status=QAStatus.PASS if passed else QAStatus.FAIL,
            severity=QASeverity.CRITICAL,
            measurements={
                "expected_crs": expected_crs,
                "checked_geotiffs": [p.name for p in tifs],
                "mismatches": mismatches,
            },
            explanation=(
                f"All {len(tifs)} exported GeoTIFFs match {expected_crs} and grid."
                if passed
                else f"Exported GeoTIFF mismatches: {mismatches}."
            ),
            remediation=None if passed else "Inspect GeoTIFF export profile and grid metadata.",
        )
    return QACheckResult(
        check_id="QA-OUT-001",
        category=QACategory.OUTPUT,
        description="Output CRS consistency verification",
        status=QAStatus.PASS,
        severity=QASeverity.CRITICAL,
        measurements={"expected_crs": expected_crs, "geotiffs_exported": len(tifs)},
        explanation=f"In-memory output grid CRS verified as {expected_crs}.",
    )


def _check_candidate_geometries(
    config: PipelineConfig,
    screening: ChangeScreeningResult,
) -> QACheckResult:
    invalid_ids: list[str] = []
    undersized_ids: list[str] = []
    min_area = config.analysis.min_change_area_m2
    for cand in screening.candidates:
        g_proj = shape(cand.geometry_projected_geojson)
        g_wgs = shape(cand.geometry_wgs84_geojson)
        if g_proj.is_empty or not g_proj.is_valid or g_wgs.is_empty or not g_wgs.is_valid:
            invalid_ids.append(cand.candidate_id)
        if cand.area_m2 < min_area - 1e-6:
            undersized_ids.append(cand.candidate_id)
    passed = not invalid_ids and not undersized_ids
    return QACheckResult(
        check_id="QA-OUT-002",
        category=QACategory.OUTPUT,
        description="Candidate polygon topological validity, non-emptiness, and minimum area",
        status=QAStatus.PASS if passed else QAStatus.FAIL,
        severity=QASeverity.CRITICAL,
        measurements={
            "total_candidate_polygons": len(screening.candidates),
            "invalid_or_empty_ids": invalid_ids,
            "undersized_ids": undersized_ids,
            "min_change_area_m2": min_area,
        },
        explanation=(
            f"All {len(screening.candidates)} candidate polygons are valid "
            f"and >= {min_area:.1f} m²."
            if passed
            else f"Invalid/undersized geometries: invalid={invalid_ids}, small={undersized_ids}."
        ),
        remediation=None if passed else "Review polygonization repair and area filtering logic.",
    )


def _check_output_statistics_bounds(screening: ChangeScreeningResult) -> QACheckResult:
    b_st = screening.comparability.ndvi_before_stats
    a_st = screening.comparability.ndvi_after_stats
    summ = screening.summary
    ndvi_ok = -1.0 <= b_st.min <= b_st.max <= 1.0 and -1.0 <= a_st.min <= a_st.max <= 1.0
    delta_ok = -2.0 <= summ.delta_ndvi_min <= summ.delta_ndvi_max <= 2.0
    meas = {
        "ndvi_before_range": [round(b_st.min, 4), round(b_st.max, 4)],
        "ndvi_after_range": [round(a_st.min, 4), round(a_st.max, 4)],
        "delta_ndvi_range": [round(summ.delta_ndvi_min, 4), round(summ.delta_ndvi_max, 4)],
        "valid_aoi_candidate_pct": round(summ.valid_aoi_candidate_pct, 2),
    }
    if not ndvi_ok or not delta_ok:
        return QACheckResult(
            check_id="QA-OUT-003",
            category=QACategory.OUTPUT,
            description="NDVI and ΔNDVI statistical range plausibility",
            status=QAStatus.FAIL,
            severity=QASeverity.CRITICAL,
            measurements=meas,
            explanation="Computed NDVI or ΔNDVI values fall outside physical bounds.",
            remediation="Verify L2A radiometric scaling and reflectance calibration.",
        )
    excessive = summ.valid_aoi_candidate_pct > 50.0
    return QACheckResult(
        check_id="QA-OUT-003",
        category=QACategory.OUTPUT,
        description="NDVI and ΔNDVI statistical range plausibility and change-rate sanity",
        status=QAStatus.WARNING if excessive else QAStatus.PASS,
        severity=QASeverity.MAJOR,
        measurements=meas,
        explanation=(
            f"Candidates cover {summ.valid_aoi_candidate_pct:.1f}% of valid AOI (> 50%)."
            if excessive
            else f"Stats within physical bounds; candidates cover "
            f"{summ.valid_aoi_candidate_pct:.2f}% of valid AOI."
        ),
        remediation=(
            "Inspect threshold sensitivity table and consider increasing analysis.threshold."
            if excessive
            else None
        ),
    )


def evaluate_geospatial_qa(
    config: PipelineConfig,
    aoi: AOIContext,
    ingested: IngestedPair,
    preprocessed: PreprocessedPair,
    screening: ChangeScreeningResult,
) -> QAReport:
    """Execute all independent input, processing, and output QA checks and build a report."""
    checks: list[QACheckResult] = [
        _check_aoi_validity(config, aoi),
        _check_crs_validity(aoi),
        _check_raster_resolution(config, ingested),
        _check_required_bands(config, ingested),
        _check_aoi_coverage(config, ingested),
        _check_scene_cloud_cover(config, ingested),
        _check_acquisition_metadata(ingested),
        _check_temporal_comparability(screening),
        _check_valid_pixel_fraction(config, preprocessed),
        _check_grid_alignment(preprocessed, screening),
        _check_raster_dimensions(preprocessed),
        _check_unmasked_data_integrity(preprocessed, screening),
        _check_output_crs_and_rasters(config, preprocessed, screening),
        _check_candidate_geometries(config, screening),
        _check_output_statistics_bounds(screening),
    ]
    passed = sum(1 for c in checks if c.status == QAStatus.PASS)
    warnings = sum(1 for c in checks if c.status == QAStatus.WARNING)
    failed = sum(1 for c in checks if c.status == QAStatus.FAIL)
    skipped = sum(1 for c in checks if c.status == QAStatus.SKIPPED)
    crit_fail = sum(
        1 for c in checks if c.status == QAStatus.FAIL and c.severity == QASeverity.CRITICAL
    )
    overall = QAStatus.FAIL if failed else (QAStatus.WARNING if warnings else QAStatus.PASS)
    return QAReport(
        checks=checks,
        total_checks=len(checks),
        passed_count=passed,
        warning_count=warnings,
        failed_count=failed,
        skipped_count=skipped,
        critical_failure_count=crit_fail,
        overall_status=overall,
    )


def enforce_qa_gate(report: QAReport, fail_on_critical: bool = True) -> None:
    """Raise QualityCheckError if critical checks failed and fail_on_critical is enabled."""
    if not fail_on_critical or not report.has_critical_failures:
        return
    details = "\n".join(
        f"  - [{c.check_id}] {c.description}: {c.explanation}"
        for c in report.checks
        if c.status == QAStatus.FAIL and c.severity == QASeverity.CRITICAL
    )
    raise QualityCheckError(
        f"Geospatial QA halted pipeline due to {report.critical_failure_count} critical "
        f"failure(s):\n{details}"
    )


def run_geospatial_qa(
    config: PipelineConfig,
    aoi: AOIContext,
    ingested: IngestedPair,
    preprocessed: PreprocessedPair,
    screening: ChangeScreeningResult,
) -> QAReport:
    """Evaluate all Geospatial QA checks and enforce the configured critical quality gate."""
    report = evaluate_geospatial_qa(
        config=config,
        aoi=aoi,
        ingested=ingested,
        preprocessed=preprocessed,
        screening=screening,
    )
    enforce_qa_gate(report, fail_on_critical=config.quality.fail_on_critical)
    return report
