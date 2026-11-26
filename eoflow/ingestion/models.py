"""Data models for selectively ingested raster assets and verified local cache records."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class IngestedAsset(BaseModel):
    """Metadata and integrity record for a single locally cached raster asset."""

    model_config = ConfigDict(frozen=True)

    logical_name: str = Field(description="Logical band/layer name (e.g. 'B04', 'B08', 'SCL_20m').")
    asset_key: str = Field(description="Resolved source asset key (e.g. 'B04_10m').")
    source_href: str = Field(description="Original remote or local URI of the asset.")
    local_path: Path = Field(description="Path to the cached local raster file.")
    sha256: str = Field(description="SHA-256 hex digest of the cached local file.")
    size_bytes: int = Field(ge=0)
    from_cache: bool = Field(default=False)
    clipped_to_aoi_buffer: bool = Field(default=False)
    native_crs: str
    native_resolution_m: tuple[float, float]
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    dtype: str
    nodata: float | None = None


class IngestedAcquisition(BaseModel):
    """Collection of ingested assets for a single satellite acquisition."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    collection: str
    datetime_utc: datetime
    platform: str | None = None
    mgrs_tile: str | None = None
    processing_baseline: str | None = None
    cloud_cover_pct: float | None = None
    sun_elevation_deg: float | None = None
    sun_azimuth_deg: float | None = None
    aoi_coverage_fraction: float = Field(ge=0.0, le=1.0)
    assets: dict[str, IngestedAsset] = Field(default_factory=dict)


class IngestedPair(BaseModel):
    """Before and after acquisitions ready for raster preprocessing."""

    model_config = ConfigDict(frozen=True)

    before: IngestedAcquisition
    after: IngestedAcquisition
    cache_directory: Path
