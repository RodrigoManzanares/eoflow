"""Versioned JSON schema models for EOFlow execution provenance manifests."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from eoflow.quality.models import QAReport

PROVENANCE_SCHEMA_VERSION = "1.0.0"

REPRODUCIBILITY_STATEMENT = (
    "Configuration reproducibility and execution traceability: all source STAC item IDs, "
    "selected asset URIs, processing parameters, thresholds, native geospatial library "
    "versions, QA checks, and SHA-256 artifact checksums are recorded for auditability."
)


class ExecutionStatus(StrEnum):
    """Terminal lifecycle status of a pipeline execution."""

    SUCCESS = "SUCCESS"
    FAILED_QA = "FAILED_QA"
    FAILED = "FAILED"


class EnvironmentMetadata(BaseModel):
    """Runtime Python and native geospatial C-library versions active during execution."""

    model_config = ConfigDict(frozen=True)

    eoflow_version: str
    python_version: str
    platform: str
    libraries: dict[str, str] = Field(default_factory=dict)


class ArtifactRecord(BaseModel):
    """Filesystem path, byte size, and SHA-256 digest for an output artifact."""

    model_config = ConfigDict(frozen=True)

    name: str
    path: str
    sha256: str
    size_bytes: int = Field(ge=0)


class AOIProvenanceRecord(BaseModel):
    """Traceable reference and geometric summary of the input AOI file."""

    model_config = ConfigDict(frozen=True)

    file_path: str
    sha256: str
    target_crs: str
    area_m2: float
    area_hectares: float
    bbox_wgs84: tuple[float, float, float, float]
    bbox_projected: tuple[float, float, float, float]


class AcquisitionProvenanceRecord(BaseModel):
    """Provenance record for a single satellite acquisition and its ingested assets."""

    model_config = ConfigDict(frozen=True)

    role: str
    item_id: str
    collection: str
    datetime_utc: str
    platform: str | None = None
    mgrs_tile: str | None = None
    processing_baseline: str | None = None
    radiometric_offset_applied: float | None = None
    cloud_cover_pct: float | None = None
    aoi_coverage_fraction: float
    valid_pixel_fraction: float | None = None
    selected_assets: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ProvenanceManifest(BaseModel):
    """Complete auditable provenance manifest emitted for every EOFlow pipeline run."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = Field(default=PROVENANCE_SCHEMA_VERSION)
    reproducibility_scope: str = Field(default=REPRODUCIBILITY_STATEMENT)
    run_id: str
    execution_mode: str = Field(description="'online' or 'offline-fixture'")
    started_at_utc: str
    completed_at_utc: str
    duration_seconds: float = Field(ge=0.0)
    execution_status: ExecutionStatus
    pipeline_name: str
    pipeline_description: str
    pipeline_config: dict[str, Any] = Field(default_factory=dict)
    source_catalog: dict[str, Any] = Field(default_factory=dict)
    aoi: AOIProvenanceRecord
    acquisitions: list[AcquisitionProvenanceRecord] = Field(default_factory=list)
    processing_summary: dict[str, Any] = Field(default_factory=dict)
    analysis_summary: dict[str, Any] = Field(default_factory=dict)
    qa_report: QAReport | None = None
    environment: EnvironmentMetadata
    outputs: list[ArtifactRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
