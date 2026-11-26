"""Data models for NDVI change screening, candidate evidence, sensitivity, and comparability."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from eoflow.models.common import BoundingBox, ChangeAlgorithm


class ChangeDirection(StrEnum):
    """Sign of observed spectral NDVI variation for a candidate area."""

    INCREASE = "increase"
    DECREASE = "decrease"


class ReviewPriority(StrEnum):
    """Spatial-support triage tier for human analyst review."""

    PRIORITY_REVIEW = "priority_review"
    MODERATE_SUPPORT = "moderate_support"
    LOW_CONFIDENCE_SINGLE_PIXEL = "low_confidence_single_pixel"


class NDVIDistributionStats(BaseModel):
    """Descriptive distribution statistics of valid NDVI pixels inside the AOI."""

    model_config = ConfigDict(frozen=True)

    valid_pixel_count: int = Field(ge=0)
    mean: float
    std: float
    min: float
    p10: float
    median: float
    p90: float
    max: float


class AcquisitionComparability(BaseModel):
    """Assessment of temporal, seasonal, illumination, and radiometric comparability."""

    model_config = ConfigDict(frozen=True)

    before_datetime_utc: str
    after_datetime_utc: str
    temporal_separation_days: float
    before_day_of_year: int = Field(ge=1, le=366)
    after_day_of_year: int = Field(ge=1, le=366)
    seasonal_doy_diff_days: int = Field(
        ge=0,
        le=183,
        description="Circular calendar day-of-year difference accounting for year wrap-around.",
    )
    same_platform: bool | None = None
    same_mgrs_tile: bool | None = None
    same_processing_baseline: bool | None = None
    sun_elevation_diff_deg: float | None = None
    before_valid_fraction: float = Field(ge=0.0, le=1.0)
    after_valid_fraction: float = Field(ge=0.0, le=1.0)
    joint_valid_fraction: float = Field(ge=0.0, le=1.0)
    ndvi_before_stats: NDVIDistributionStats
    ndvi_after_stats: NDVIDistributionStats
    aoi_median_ndvi_shift: float
    warnings: list[str] = Field(default_factory=list)
    scientific_caveat: str


class ThresholdSensitivityRow(BaseModel):
    """Candidate pixel, area, and polygon metrics at a specific change threshold."""

    model_config = ConfigDict(frozen=True)

    threshold: float = Field(gt=0.0)
    is_primary: bool
    candidate_pixels: int = Field(ge=0)
    candidate_area_m2: float = Field(ge=0.0)
    aoi_affected_pct: float = Field(ge=0.0, le=100.0)
    valid_aoi_affected_pct: float = Field(ge=0.0, le=100.0)
    polygon_count: int = Field(ge=0)


class CandidatePolygonEvidence(BaseModel):
    """Analyst-ready spectral and geometric evidence for a single candidate change polygon."""

    model_config = ConfigDict(frozen=True)

    candidate_id: str
    classification_label: str = Field(
        default="Spectral change candidate",
        description="Neutral analytical designation avoiding unsupported semantic claims.",
    )
    review_priority: ReviewPriority = Field(
        default=ReviewPriority.PRIORITY_REVIEW,
        description=(
            "Spatial-support triage tier separating single-pixel noise from larger patches."
        ),
    )
    direction: ChangeDirection
    pixel_count: int = Field(gt=0)
    area_m2: float = Field(gt=0.0)
    area_hectares: float = Field(gt=0.0)
    centroid_projected: tuple[float, float]
    centroid_wgs84: tuple[float, float]
    bounds_projected: BoundingBox
    bounds_wgs84: BoundingBox
    mean_delta_ndvi: float
    std_delta_ndvi: float
    min_delta_ndvi: float
    max_delta_ndvi: float
    mean_ndvi_before: float
    mean_ndvi_after: float
    geometry_projected_geojson: dict[str, Any]
    geometry_wgs84_geojson: dict[str, Any]


class ChangeSummaryStats(BaseModel):
    """Aggregate summary of observed spectral change screening over the AOI."""

    model_config = ConfigDict(frozen=True)

    algorithm: ChangeAlgorithm
    primary_threshold: float
    min_change_area_m2: float
    aoi_total_area_m2: float
    aoi_total_pixels: int
    joint_valid_pixels: int
    joint_valid_area_m2: float
    denominator_excluded_pixels: int = Field(
        default=0,
        description="Pixels masked due to near-zero denominator in experimental normalized diff.",
    )
    raw_candidate_pixels: int
    filtered_candidate_pixels: int
    total_candidate_polygons: int
    increase_polygon_count: int
    decrease_polygon_count: int
    single_pixel_polygon_count: int = Field(default=0, ge=0)
    multi_pixel_polygon_count: int = Field(default=0, ge=0)
    priority_review_polygon_count: int = Field(default=0, ge=0)
    total_candidate_area_m2: float
    increase_area_m2: float
    decrease_area_m2: float
    aoi_candidate_pct: float
    valid_aoi_candidate_pct: float
    delta_ndvi_mean: float
    delta_ndvi_std: float
    delta_ndvi_min: float
    delta_ndvi_max: float
    analytical_limitation_notice: str


@dataclass
class ChangeScreeningResult:
    """Complete raster arrays, candidate polygons, sensitivity sweep, and comparability report."""

    ndvi_before: npt.NDArray[np.float32]
    ndvi_after: npt.NDArray[np.float32]
    change_metric: npt.NDArray[np.float32]
    delta_ndvi: npt.NDArray[np.float32]
    candidate_mask: npt.NDArray[np.uint8]
    summary: ChangeSummaryStats
    candidates: list[CandidatePolygonEvidence]
    sensitivity: list[ThresholdSensitivityRow]
    comparability: AcquisitionComparability
    exported_files: dict[str, Path]
