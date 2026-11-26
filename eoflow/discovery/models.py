"""Data models for STAC discovery, asset resolution, and acquisition screening."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DiscoveredAsset(BaseModel):
    """Resolved STAC asset metadata for a logical Sentinel-2 band or mask layer."""

    model_config = ConfigDict(frozen=True)

    logical_name: str = Field(description="Requested logical band/layer (e.g. 'B04', 'SCL_20m').")
    asset_key: str = Field(description="Exact key in STAC item.assets (e.g. 'B04_10m').")
    href: str = Field(description="Asset download URI from the STAC item.")
    media_type: str | None = Field(default=None, description="Asset MIME media type.")
    gsd_m: float | None = Field(default=None, description="Ground sample distance in meters.")


class DiscoveredAcquisition(BaseModel):
    """Normalized metadata and spatial coverage metrics for a single STAC item."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    collection: str
    datetime_utc: datetime
    platform: str | None = None
    constellation: str | None = None
    mgrs_tile: str | None = None
    processing_baseline: str | None = None
    cloud_cover_pct: float | None = None
    sun_elevation_deg: float | None = None
    sun_azimuth_deg: float | None = None
    aoi_intersects: bool
    aoi_coverage_fraction: float = Field(ge=0.0, le=1.0)
    resolved_assets: dict[str, DiscoveredAsset] = Field(default_factory=dict)
    missing_assets: list[str] = Field(default_factory=list)
    available_asset_keys: list[str] = Field(default_factory=list)


class CandidateEvaluation(BaseModel):
    """Selection or rejection decision with explicit rationale for a candidate acquisition."""

    model_config = ConfigDict(frozen=True)

    acquisition: DiscoveredAcquisition
    selected: bool
    reasons: list[str] = Field(default_factory=list)


class PairResolutionResult(BaseModel):
    """Validated before/after acquisition pair resolved from explicit STAC item IDs."""

    model_config = ConfigDict(frozen=True)

    catalog_url: str
    collection: str
    before: CandidateEvaluation
    after: CandidateEvaluation

    @property
    def is_valid(self) -> bool:
        """Return True if both before and after acquisitions passed discovery checks."""
        return self.before.selected and self.after.selected


class DiscoveryReport(BaseModel):
    """Summary of a temporal-spatial STAC candidate search over an AOI."""

    model_config = ConfigDict(frozen=True)

    catalog_url: str
    collection: str
    start_date: str
    end_date: str
    max_cloud_cover_pct: float
    min_aoi_coverage_fraction: float
    total_found: int
    selected_count: int
    rejected_count: int
    candidates: list[CandidateEvaluation] = Field(default_factory=list)
